use std::fs;
use std::path::PathBuf;

use colina_host::{
    is_safe_file_ref, parse_manifest, validate_manifest, BuildManifest, ManifestKind, SceneRow,
    TextRow,
};
use serde_json::Value;

const TABLES: [&str; 9] = [
    "index", "textures", "packs", "clips", "tables", "sets", "scenes", "audio", "tilesets",
];

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/build_manifest")
}

fn kept_count(manifest: Option<&BuildManifest>, table: &str) -> usize {
    match (manifest, table) {
        (None, _) => 0,
        (Some(manifest), "index") => manifest.index.len(),
        (Some(manifest), "textures") => manifest.textures.len(),
        (Some(manifest), "packs") => manifest.packs.len(),
        (Some(manifest), "clips") => manifest.clips.len(),
        (Some(manifest), "tables") => manifest.tables.len(),
        (Some(manifest), "sets") => manifest.sets.len(),
        (Some(manifest), "scenes") => manifest.scenes.len(),
        (Some(manifest), "audio") => manifest.audio.len(),
        (Some(manifest), "tilesets") => manifest.tilesets.len(),
        (Some(_), other) => panic!("unknown table in expectations: {other}"),
    }
}

fn kind_name(kind: ManifestKind) -> &'static str {
    match kind {
        ManifestKind::Web => "web",
        ManifestKind::Desktop => "desktop",
    }
}

#[test]
fn fixtures_match_expected_native_and_web_structure() {
    let dir = fixtures_dir();
    let expectations_text =
        fs::read_to_string(dir.join("expectations.json")).expect("read expectations.json");
    let expectations: Value =
        serde_json::from_str(&expectations_text).expect("parse expectations.json");
    let cases = expectations["cases"]
        .as_array()
        .expect("expectations must have a cases array");
    assert!(
        cases.len() >= 18,
        "expected at least 18 fixture cases, got {}",
        cases.len()
    );

    for case in cases {
        let name = case["name"].as_str().expect("case name must be a string");
        let side = case["side"].as_str().expect("case side must be a string");
        let text = fs::read_to_string(dir.join(format!("{name}.json")))
            .unwrap_or_else(|error| panic!("case {name}: cannot read fixture: {error}"));
        let raw: Value = serde_json::from_str(&text)
            .unwrap_or_else(|error| panic!("case {name}: fixture is not valid JSON: {error}"));
        let check = validate_manifest(&raw);
        let native_ok = check.fatal.is_empty() && check.manifest.is_some();

        let native = &case["native"];
        assert_eq!(
            native_ok,
            native["ok"].as_bool().unwrap_or(false),
            "case {name}: native ok"
        );
        let expected_errors = native["errors"]
            .as_u64()
            .unwrap_or_else(|| panic!("case {name}: native errors must be a number"))
            as usize;
        assert_eq!(
            check.errors.len(),
            expected_errors,
            "case {name}: native error count"
        );
        for table in TABLES {
            let expected_kept = native["kept"][table]
                .as_u64()
                .unwrap_or_else(|| panic!("case {name}: native kept.{table} must be a number"))
                as usize;
            assert_eq!(
                kept_count(check.manifest.as_ref(), table),
                expected_kept,
                "case {name}: native kept.{table}"
            );
        }
        if native_ok {
            let manifest = check
                .manifest
                .as_ref()
                .expect("native ok implies a manifest");
            let expected_kind = native["kind"]
                .as_str()
                .unwrap_or_else(|| panic!("case {name}: native kind must be a string"));
            assert_eq!(
                kind_name(manifest.kind),
                expected_kind,
                "case {name}: native kind"
            );
            let expected_engine = raw.get("engine").and_then(Value::as_str).map(str::to_owned);
            assert_eq!(
                manifest.engine, expected_engine,
                "case {name}: native engine"
            );
        }

        match side {
            "web" => {
                let web = &case["web"];
                let web_ok = web["ok"].as_bool().expect("web ok must be a boolean");
                assert_eq!(
                    native_ok, web_ok,
                    "case {name}: native and web ok must agree"
                );
                let web_errors = web
                    .get("errors")
                    .and_then(Value::as_array)
                    .map_or(0, |errors| errors.len());
                assert_eq!(
                    check.errors.len(),
                    web_errors,
                    "case {name}: native and web error counts must agree"
                );
                if web_ok {
                    let manifest = check
                        .manifest
                        .as_ref()
                        .expect("native ok implies a manifest");
                    for table in TABLES {
                        let expected_kept = web["kept"][table].as_u64().unwrap_or_else(|| {
                            panic!("case {name}: web kept.{table} must be a number")
                        }) as usize;
                        assert_eq!(
                            kept_count(check.manifest.as_ref(), table),
                            expected_kept,
                            "case {name}: web kept.{table}"
                        );
                    }
                    let web_has_project = web.get("project").is_some_and(Value::is_string);
                    assert_eq!(
                        manifest.project.is_some(),
                        web_has_project,
                        "case {name}: project presence"
                    );
                    let web_kind = web["kind"]
                        .as_str()
                        .unwrap_or_else(|| panic!("case {name}: web kind must be a string"));
                    assert_eq!(kind_name(manifest.kind), web_kind, "case {name}: web kind");
                } else {
                    assert!(
                        check.manifest.is_none(),
                        "case {name}: failed native check must have no manifest"
                    );
                    assert!(
                        web.get("error").and_then(Value::as_str).is_some(),
                        "case {name}: failed web check must name its error"
                    );
                }
            }
            "desktop" => {
                let web = &case["web"];
                assert_eq!(
                    web["ok"].as_bool(),
                    Some(false),
                    "case {name}: web rejects a desktop manifest"
                );
                assert!(native_ok, "case {name}: native accepts a desktop manifest");
            }
            other => panic!("case {name}: unknown side {other}"),
        }
    }
}

#[test]
fn prefab_rows_validate_like_text_rows_and_missing_is_empty() {
    let raw = serde_json::json!({
        "format": "colina",
        "kind": "web",
        "version": 1,
        "project": {"name": "prefabs"},
        "entryScene": {"file": "main.scene"},
        "script": {"file": "game.js"},
        "font": {"file": "font.otf"},
        "prefabs": [
            {"key": "prefabs/good.prefab", "guid": "g-good", "text": "{\"format\":\"colina\"}"},
            {"key": "prefabs/bad.prefab", "guid": "g-bad", "text": 42},
            {"key": "prefabs/no-guid.prefab", "text": "{}"}
        ]
    });
    let check = validate_manifest(&raw);
    assert!(check.fatal.is_empty(), "{:?}", check.fatal);
    let manifest = check.manifest.expect("the manifest validates");
    assert_eq!(
        manifest.prefabs,
        vec![TextRow {
            key: "prefabs/good.prefab".to_owned(),
            guid: "g-good".to_owned(),
            text: "{\"format\":\"colina\"}".to_owned(),
        }]
    );
    assert_eq!(check.errors.len(), 2, "{:?}", check.errors);
    assert!(
        check.errors[0].contains("manifest prefabs[1]"),
        "{:?}",
        check.errors
    );
    assert!(
        check.errors[1].contains("manifest prefabs[2]"),
        "{:?}",
        check.errors
    );

    let mut missing = raw.clone();
    missing
        .as_object_mut()
        .expect("manifest object")
        .remove("prefabs");
    let check = validate_manifest(&missing);
    assert!(check.errors.is_empty(), "{:?}", check.errors);
    assert!(
        check
            .manifest
            .expect("an old manifest validates")
            .prefabs
            .is_empty(),
        "missing prefabs is an empty list, not an error"
    );
}

#[test]
fn scene_rows_use_the_shared_path_rule_and_missing_is_empty() {
    let raw = serde_json::json!({
        "format": "colina",
        "kind": "web",
        "version": 1,
        "project": {"name": "scenes"},
        "entryScene": {"file": "main.scene"},
        "script": {"file": "game.js"},
        "font": {"file": "font.otf"},
        "scenes": [
            {"key": "scenes/main.scene", "file": "scene/scenes/main.scene"},
            {"key": "../escape.scene", "file": "scene/escape.scene"},
            {"key": "/abs.scene", "file": "scene/abs.scene"},
            {"key": "scenes/bad.scene", "file": "../escape.scene"},
            {"key": "scenes/no-file.scene"}
        ]
    });
    let check = validate_manifest(&raw);
    assert!(check.fatal.is_empty(), "{:?}", check.fatal);
    let manifest = check.manifest.expect("the manifest validates");
    assert_eq!(
        manifest.scenes,
        vec![SceneRow {
            key: "scenes/main.scene".to_owned(),
            file: "scene/scenes/main.scene".to_owned(),
        }]
    );
    assert_eq!(check.errors.len(), 4, "{:?}", check.errors);
    for (index, line) in check.errors.iter().enumerate() {
        assert!(
            line.contains(&format!("manifest scenes[{}]", index + 1)),
            "{:?}",
            check.errors
        );
    }

    let mut missing = raw.clone();
    missing
        .as_object_mut()
        .expect("manifest object")
        .remove("scenes");
    let check = validate_manifest(&missing);
    assert!(check.errors.is_empty(), "{:?}", check.errors);
    assert!(
        check
            .manifest
            .expect("an old manifest validates")
            .scenes
            .is_empty(),
        "missing scenes is an empty list, not an error"
    );
}

#[test]
fn parse_manifest_reports_invalid_json() {
    let error = parse_manifest("{").expect_err("invalid JSON must be an error");
    assert!(
        error.starts_with("manifest is not valid JSON"),
        "unexpected error: {error}"
    );
}

#[test]
fn file_refs_accept_relative_paths_and_refuse_escapes() {
    for value in ["a/b.baked", "a%2Fb.baked"] {
        assert!(is_safe_file_ref(value), "expected safe: {value}");
    }
    for value in [
        "",
        "/a",
        "//a",
        "a\\b",
        "a/../b",
        "a/%2e%2e/b",
        "a/%zz",
        "a/%C3.scene",
        "data:x",
        "C:x",
    ] {
        assert!(!is_safe_file_ref(value), "expected to be rejected: {value}");
    }
}

#[test]
fn tileset_rows_validate_like_text_rows_and_missing_is_empty() {
    let raw = serde_json::json!({
        "format": "colina",
        "kind": "web",
        "version": 1,
        "project": {"name": "tilesets"},
        "entryScene": {"file": "main.scene"},
        "script": {"file": "game.js"},
        "font": {"file": "font.otf"},
        "tilesets": [
            {"key": "tilesets/good.tileset", "guid": "g-good", "text": "{\"format\":\"colina\"}"},
            {"key": "tilesets/bad.tileset", "guid": "g-bad", "text": 42},
            {"key": "tilesets/no-guid.tileset", "text": "{}"}
        ]
    });
    let check = validate_manifest(&raw);
    assert!(check.fatal.is_empty(), "{:?}", check.fatal);
    let manifest = check.manifest.expect("the manifest validates");
    assert_eq!(
        manifest.tilesets,
        vec![TextRow {
            key: "tilesets/good.tileset".to_owned(),
            guid: "g-good".to_owned(),
            text: "{\"format\":\"colina\"}".to_owned(),
        }]
    );
    assert_eq!(check.errors.len(), 2, "{:?}", check.errors);
    assert!(
        check.errors[0].contains("manifest tilesets[1]"),
        "{:?}",
        check.errors
    );
    assert!(
        check.errors[1].contains("manifest tilesets[2]"),
        "{:?}",
        check.errors
    );

    let mut missing = raw.clone();
    missing
        .as_object_mut()
        .expect("manifest object")
        .remove("tilesets");
    let check = validate_manifest(&missing);
    assert!(check.errors.is_empty(), "{:?}", check.errors);
    assert!(
        check
            .manifest
            .expect("an old manifest validates")
            .tilesets
            .is_empty(),
        "missing tilesets is an empty list, not an error"
    );
}
