//! Generated asset index: GUID -> source path, rebuilt from the `.meta`
//! sidecars a host scans. There is no tracked central manifest; the index is a
//! derived artifact (rebuilt in memory here, cacheable by the host).
//!
//! Rebuild is fail-soft: a bad sidecar is skipped with an error line, a GUID
//! claimed by two paths keeps the path-first entry and reports the conflict.

use std::collections::BTreeMap;

use colina_engine::{AssetGuid, SpriteKeyTable};
use serde::{Deserialize, Serialize};

use crate::meta::{parse_meta, TextureImportSettings, KIND_TEXTURE};

/// Rows one index rebuild may accept. A project of thousands of assets is far
/// below it; the bound keeps a runaway payload from being parsed.
pub const MAX_LOAD_ROWS: usize = 4096;
/// Largest index payload, in bytes.
pub const MAX_LOAD_BYTES: usize = 32 * 1024 * 1024;
/// What a report answers when serialization itself fails.
const INDEX_FALLBACK: &str = r#"{"assets":[],"errors":["asset index report failed to serialize"]}"#;

/// One indexed asset.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IndexedAsset {
    /// Source path relative to the project root, as the host reported it.
    pub path: String,
    pub guid: AssetGuid,
    pub kind: String,
    /// Texture importer settings as the sidecar declared them (filter, grid).
    pub import: Option<TextureImportSettings>,
}

/// Bidirectional asset index. Both maps point at the same entries.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AssetIndex {
    by_guid: BTreeMap<AssetGuid, IndexedAsset>,
    by_path: BTreeMap<String, IndexedAsset>,
}

/// A rebuilt index plus the problems the rebuild skipped.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct IndexRebuild {
    pub index: AssetIndex,
    pub errors: Vec<String>,
}

/// One `rebuild_index` input row: a project-relative path and the `.meta`
/// text found beside it.
#[derive(Deserialize)]
pub struct IndexEntryInput {
    pub path: String,
    pub meta: String,
}

#[derive(Serialize)]
struct AtlasGridReport {
    columns: u32,
    rows: u32,
    /// Names of the grid's cells, in cell order; empty for an unnamed grid.
    names: Vec<String>,
}

/// One indexed asset as the asset browser consumes it.
#[derive(Serialize)]
struct AssetIndexRow<'a> {
    path: &'a str,
    guid: String,
    kind: &'a str,
    filter: Option<&'static str>,
    atlas: Option<AtlasGridReport>,
    pack: Option<&'a str>,
}

#[derive(Serialize)]
struct AssetIndexReport<'a> {
    assets: Vec<AssetIndexRow<'a>>,
    errors: &'a [String],
}

fn asset_index_text(report: &AssetIndexReport<'_>) -> String {
    serde_json::to_string(report).unwrap_or_else(|_| INDEX_FALLBACK.to_owned())
}

/// A rebuilt index as a host keeps it: the index, the sprite key table derived
/// from it, the report text and the report's error lines.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct IndexReport {
    pub index: AssetIndex,
    pub keys: SpriteKeyTable,
    pub text: String,
    pub errors: Vec<String>,
}

/// Rebuild an index from a `[{path, meta}]` JSON payload and serialize the
/// report `{assets:[{path,guid,kind,filter,atlas:{columns,rows,names},pack}],errors:[…]}`.
///
/// A payload over the byte or row cap, or one that is not a JSON array of
/// rows, is refused with the report text a host answers unchanged — an empty
/// `assets` list and the one error line. Bad sidecars, duplicate paths and
/// GUID conflicts are per-row errors in the returned report, not a refusal.
pub fn rebuild_index_report(entries_json: &str) -> Result<IndexReport, String> {
    let refused = |error: String| {
        let errors = [error];
        asset_index_text(&AssetIndexReport {
            assets: Vec::new(),
            errors: &errors,
        })
    };
    if entries_json.len() > MAX_LOAD_BYTES {
        return Err(refused(format!(
            "asset index input is {} bytes (limit {MAX_LOAD_BYTES}); the kept index and key table stay",
            entries_json.len()
        )));
    }
    let entries: Vec<IndexEntryInput> = match serde_json::from_str(entries_json) {
        Ok(entries) => entries,
        Err(error) => {
            return Err(refused(format!(
                "asset index input is not valid JSON: {error}"
            )));
        }
    };
    if entries.len() > MAX_LOAD_ROWS {
        return Err(refused(format!(
            "asset index input has {} rows (limit {MAX_LOAD_ROWS}); the kept index and key table stay",
            entries.len()
        )));
    }
    let rebuild = AssetIndex::rebuild(entries.into_iter().map(|entry| (entry.path, entry.meta)));
    let keys = rebuild.index.sprite_keys();
    let errors = rebuild.errors;
    let text = asset_index_text(&AssetIndexReport {
        assets: rebuild
            .index
            .iter()
            .map(|asset| {
                let import = asset.import.as_ref();
                AssetIndexRow {
                    path: &asset.path,
                    guid: asset.guid.to_string(),
                    kind: &asset.kind,
                    filter: import.map(|import| import.filter.as_str()),
                    atlas: import
                        .and_then(|import| import.atlas.as_ref())
                        .map(|atlas| AtlasGridReport {
                            columns: atlas.grid.columns,
                            rows: atlas.grid.rows,
                            names: atlas.names.clone(),
                        }),
                    pack: import.and_then(|import| import.pack.as_deref()),
                }
            })
            .collect(),
        errors: &errors,
    });
    Ok(IndexReport {
        index: rebuild.index,
        keys,
        text,
        errors,
    })
}

impl AssetIndex {
    /// Rebuild from `(path, .meta text)` pairs. Paths sort first, so the
    /// conflict winner and the error order are deterministic.
    pub fn rebuild<I: IntoIterator<Item = (String, String)>>(sources: I) -> IndexRebuild {
        let mut metas: Vec<(String, String)> = sources.into_iter().collect();
        metas.sort_by(|a, b| a.0.cmp(&b.0));

        let mut index = Self::default();
        let mut errors = Vec::new();
        for (path, text) in metas {
            if index.by_path.contains_key(&path) {
                errors.push(format!("duplicate asset path {path}"));
                continue;
            }
            let meta = match parse_meta(&text) {
                Ok(meta) => meta,
                Err(err) => {
                    errors.push(format!("{path}: {err}"));
                    continue;
                }
            };
            if let Some(kept) = index.by_guid.get(&meta.guid) {
                errors.push(format!(
                    "GUID {} is used by both {} and {}; keeping {}",
                    meta.guid, kept.path, path, kept.path
                ));
                continue;
            }
            let asset = IndexedAsset {
                path: path.clone(),
                guid: meta.guid,
                kind: meta.kind,
                import: meta.import,
            };
            index.by_guid.insert(meta.guid, asset.clone());
            index.by_path.insert(path, asset);
        }
        IndexRebuild { index, errors }
    }

    pub fn get_by_guid(&self, guid: AssetGuid) -> Option<&IndexedAsset> {
        self.by_guid.get(&guid)
    }

    pub fn get_by_path(&self, path: &str) -> Option<&IndexedAsset> {
        self.by_path.get(path)
    }

    pub fn len(&self) -> usize {
        self.by_guid.len()
    }

    pub fn is_empty(&self) -> bool {
        self.by_guid.is_empty()
    }

    /// Entries in path order.
    pub fn iter(&self) -> impl Iterator<Item = &IndexedAsset> + '_ {
        self.by_path.values()
    }

    /// The script key table a host installs: every texture asset keyed by its
    /// project-relative path, with its row-major cell count (`1` without a
    /// grid) and the region names its sidecar declared. A clip or `.ani` row
    /// is not a sprite sheet and is skipped.
    pub fn sprite_keys(&self) -> SpriteKeyTable {
        let mut table = SpriteKeyTable::new();
        for asset in self.iter() {
            if asset.kind != KIND_TEXTURE {
                continue;
            }
            let atlas = asset
                .import
                .as_ref()
                .and_then(|import| import.atlas.as_ref());
            let (cells, names) = match atlas {
                Some(atlas) => (atlas.grid.columns * atlas.grid.rows, atlas.names.clone()),
                None => (1, Vec::new()),
            };
            table.insert(asset.guid, asset.path.clone(), cells, names);
        }
        table
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::meta::{write_meta, AssetMeta, AtlasGrid, AtlasSettings, TextureFilterSetting};
    use colina_engine::SpriteTexture;

    fn meta(guid: u128) -> String {
        write_meta(&AssetMeta::texture(
            AssetGuid::from_u128(guid),
            TextureFilterSetting::Nearest,
        ))
    }

    #[test]
    fn rebuild_indexes_valid_metas_in_path_order() {
        let rebuild = AssetIndex::rebuild([
            ("assets/z.png".to_owned(), meta(2)),
            ("assets/a.png".to_owned(), meta(1)),
        ]);
        assert!(rebuild.errors.is_empty(), "{:?}", rebuild.errors);
        assert_eq!(rebuild.index.len(), 2);
        let paths: Vec<&str> = rebuild.index.iter().map(|a| a.path.as_str()).collect();
        assert_eq!(paths, vec!["assets/a.png", "assets/z.png"]);
        assert_eq!(
            rebuild
                .index
                .get_by_guid(AssetGuid::from_u128(1))
                .map(|a| a.path.as_str()),
            Some("assets/a.png")
        );
        assert_eq!(
            rebuild.index.get_by_path("assets/z.png").map(|a| a.guid),
            Some(AssetGuid::from_u128(2))
        );
    }

    #[test]
    fn rebuild_skips_a_sidecar_with_an_out_of_range_atlas_grid() {
        let mut meta = AssetMeta::texture(AssetGuid::from_u128(9), TextureFilterSetting::Nearest);
        meta.import.as_mut().expect("import settings").atlas = Some(AtlasSettings {
            grid: AtlasGrid {
                columns: 0,
                rows: 1,
            },
            names: Vec::new(),
        });
        let rebuild = AssetIndex::rebuild([("tiles.png".to_owned(), write_meta(&meta))]);
        assert!(rebuild.index.is_empty());
        assert_eq!(rebuild.errors.len(), 1, "{:?}", rebuild.errors);
        assert!(
            rebuild.errors[0].starts_with("tiles.png: "),
            "{:?}",
            rebuild.errors
        );
        assert!(
            rebuild.errors[0].contains("atlas grid"),
            "{:?}",
            rebuild.errors
        );
    }

    #[test]
    fn rebuild_skips_a_sidecar_with_the_nil_guid() {
        let nil = write_meta(&AssetMeta::texture(
            AssetGuid::nil(),
            TextureFilterSetting::Nearest,
        ));
        let rebuild = AssetIndex::rebuild([
            ("assets/nil.png".to_owned(), nil),
            ("assets/ok.png".to_owned(), meta(4)),
        ]);
        assert_eq!(rebuild.index.len(), 1, "the nil entry is not indexed");
        assert!(rebuild.index.get_by_guid(AssetGuid::nil()).is_none());
        assert!(
            rebuild.index.get_by_path("assets/nil.png").is_none(),
            "its path is not indexed either"
        );
        assert_eq!(rebuild.errors.len(), 1, "{:?}", rebuild.errors);
        assert!(
            rebuild.errors[0].starts_with("assets/nil.png: "),
            "{:?}",
            rebuild.errors
        );
        assert!(
            rebuild.errors[0].contains("nil UUID"),
            "{:?}",
            rebuild.errors
        );
    }

    #[test]
    fn sprite_keys_cover_texture_rows_with_their_cells_and_names() {
        let mut named = AssetMeta::texture(AssetGuid::from_u128(3), TextureFilterSetting::Nearest);
        named.import.as_mut().expect("import settings").atlas = Some(AtlasSettings {
            grid: AtlasGrid {
                columns: 2,
                rows: 2,
            },
            names: vec!["gem".to_owned(), String::new(), "coin".to_owned()],
        });
        let mut unnamed =
            AssetMeta::texture(AssetGuid::from_u128(4), TextureFilterSetting::Nearest);
        unnamed.import.as_mut().expect("import settings").atlas = Some(AtlasSettings {
            grid: AtlasGrid {
                columns: 3,
                rows: 1,
            },
            names: Vec::new(),
        });
        let plain = AssetMeta::texture(AssetGuid::from_u128(2), TextureFilterSetting::Nearest);
        let clip = AssetMeta::clip(AssetGuid::from_u128(5));
        let rebuild = AssetIndex::rebuild([
            ("assets/plain.png".to_owned(), write_meta(&plain)),
            ("assets/named.png".to_owned(), write_meta(&named)),
            ("assets/unnamed.png".to_owned(), write_meta(&unnamed)),
            ("anims/walk.clip".to_owned(), write_meta(&clip)),
        ]);
        assert!(rebuild.errors.is_empty(), "{:?}", rebuild.errors);

        let keys = rebuild.index.sprite_keys();
        assert_eq!(keys.len(), 3, "only texture rows become sprite keys");
        assert_eq!(
            keys.resolve("assets/named.png", "coin").unwrap(),
            SpriteTexture {
                guid: AssetGuid::from_u128(3),
                region: 2
            },
            "the region number is the name's position in the list"
        );
        assert_eq!(
            keys.resolve("assets/plain.png", "").unwrap(),
            SpriteTexture {
                guid: AssetGuid::from_u128(2),
                region: 0
            },
            "an unsliced image has one cell and takes the whole image"
        );
        assert!(
            keys.resolve("assets/unnamed.png", "").is_err(),
            "a sliced sheet has no whole-image region"
        );
        assert!(
            keys.resolve("anims/walk.clip", "").is_err(),
            "a clip is not a sprite sheet"
        );
    }

    #[test]
    fn rebuild_index_report_reads_valid_rows_in_path_order() {
        let mut sliced = AssetMeta::texture(AssetGuid::from_u128(1), TextureFilterSetting::Linear);
        sliced.import.as_mut().expect("import settings").atlas = Some(AtlasSettings {
            grid: AtlasGrid {
                columns: 2,
                rows: 2,
            },
            names: vec!["gem".to_owned(), String::new(), "coin".to_owned()],
        });
        let payload = serde_json::json!([
            {"path": "assets/z.png", "meta": meta(2)},
            {"path": "assets/a.png", "meta": write_meta(&sliced)},
        ])
        .to_string();
        let report = rebuild_index_report(&payload).expect("readable rows");
        assert!(report.errors.is_empty(), "{:?}", report.errors);
        let json: serde_json::Value =
            serde_json::from_str(&report.text).expect("the report is JSON");
        assert_eq!(json["errors"], serde_json::json!([]));
        assert_eq!(json["assets"][0]["path"], serde_json::json!("assets/a.png"));
        assert_eq!(json["assets"][0]["filter"], serde_json::json!("linear"));
        assert_eq!(
            json["assets"][0]["atlas"],
            serde_json::json!({"columns": 2, "rows": 2, "names": ["gem", "", "coin"]})
        );
        assert_eq!(report.index.len(), 2);
        assert_eq!(report.keys.len(), 2);
        assert_eq!(
            report
                .keys
                .resolve("assets/a.png", "coin")
                .expect("named cell")
                .region,
            2
        );
    }

    #[test]
    fn rebuild_index_report_keeps_bad_metas_and_guid_conflicts_as_rows() {
        let payload = serde_json::json!([
            {"path": "assets/a.png", "meta": "not json"},
            {"path": "assets/b.png", "meta": meta(5)},
            {"path": "assets/c.png", "meta": meta(5)},
        ])
        .to_string();
        let report = rebuild_index_report(&payload).expect("readable rows");
        assert_eq!(report.index.len(), 1);
        assert_eq!(report.errors.len(), 2, "{:?}", report.errors);
        assert!(
            report.errors[0].starts_with("assets/a.png: "),
            "{:?}",
            report.errors
        );
        assert!(
            report.errors[1].contains("GUID") && report.errors[1].contains("assets/b.png"),
            "{:?}",
            report.errors
        );
        let json: serde_json::Value =
            serde_json::from_str(&report.text).expect("the report is JSON");
        assert_eq!(json["errors"].as_array().map(Vec::len), Some(2));
        assert_eq!(json["assets"].as_array().map(Vec::len), Some(1));
    }

    #[test]
    fn rebuild_index_report_refuses_unreadable_payloads() {
        let refused = rebuild_index_report("not json").expect_err("a refusal");
        let report: serde_json::Value =
            serde_json::from_str(&refused).expect("the refusal is JSON");
        assert_eq!(report["assets"], serde_json::json!([]));
        let line = report["errors"][0].as_str().expect("the error is a string");
        assert!(line.contains("is not valid JSON"), "{line}");

        let over_rows = serde_json::json!(vec![
            serde_json::json!({"path": "assets/hero.png", "meta": ""});
            MAX_LOAD_ROWS + 1
        ])
        .to_string();
        let refused = rebuild_index_report(&over_rows).expect_err("the row cap");
        let report: serde_json::Value =
            serde_json::from_str(&refused).expect("the refusal is JSON");
        let line = report["errors"][0].as_str().expect("the error is a string");
        assert!(
            line.contains(&format!("{} rows", MAX_LOAD_ROWS + 1)),
            "{line}"
        );
        assert!(
            line.ends_with("the kept index and key table stay"),
            "{line}"
        );
    }

    #[test]
    fn rebuild_skips_bad_metas_and_reports_guid_conflicts() {
        let rebuild = AssetIndex::rebuild([
            ("b.png".to_owned(), meta(5)),
            ("a.png".to_owned(), meta(5)),
            ("c.png".to_owned(), "not json".to_owned()),
            ("d.png".to_owned(), meta(6)),
            ("d.png".to_owned(), meta(7)),
        ]);
        // a.png sorts first, so it keeps GUID 5; the duplicate path is refused.
        assert_eq!(rebuild.index.len(), 2);
        assert_eq!(
            rebuild
                .index
                .get_by_guid(AssetGuid::from_u128(5))
                .map(|a| a.path.as_str()),
            Some("a.png")
        );
        assert!(rebuild.index.get_by_guid(AssetGuid::from_u128(7)).is_none());
        assert_eq!(rebuild.errors.len(), 3, "{:?}", rebuild.errors);
        assert!(rebuild.errors[0].contains("GUID") && rebuild.errors[0].contains("a.png"));
        assert!(rebuild.errors[1].contains("c.png"));
        assert!(rebuild.errors[2].contains("duplicate asset path d.png"));
    }
}
