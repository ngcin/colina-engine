//! Bake recipes: PNG bytes and importer settings into `.baked` bytes.
//!
//! One implementation serves every host: the single-image recipe
//! ([`bake_texture`]) and the multi-image atlas recipe ([`bake_pack_from`]).
//! Settings arrive from external data, so a bad filter, a grid that does not
//! divide the image, a corrupt PNG or a length mismatch is an English error
//! value — never a panic.

use serde::Deserialize;

use colina_engine::AssetGuid;

use crate::baked::{encode_baked, BakedTexture};
use crate::meta::{AtlasGrid, TextureFilterSetting};
use crate::pack::{bake_pack, PackPng};
use crate::texture::{atlas_regions, import_png};

/// One member of a texture pack, in image order: the identity and importer
/// settings its sidecar declared.
#[derive(Clone, Debug, Deserialize)]
pub struct PackMemberInput {
    pub guid: String,
    pub filter: String,
    pub columns: Option<u32>,
    pub rows: Option<u32>,
}

impl PackMemberInput {
    /// The grid this member asks for: both axes or neither.
    fn grid(&self) -> Result<Option<AtlasGrid>, String> {
        match (self.columns, self.rows) {
            (None, None) => Ok(None),
            (Some(columns), Some(rows)) => Ok(Some(AtlasGrid { columns, rows })),
            _ => Err("atlas slicing needs both columns and rows (or neither)".to_owned()),
        }
    }
}

/// Bake one PNG into the body of a `.baked` file. `filter` is `nearest` or
/// `linear`; `columns`/`rows` slice the image into a row-major atlas grid
/// (both absent = the whole image). A bad image, an unknown filter or a grid
/// that does not divide the image is an error value.
pub fn bake_texture(
    png: &[u8],
    filter: &str,
    columns: Option<u32>,
    rows: Option<u32>,
) -> Result<Vec<u8>, String> {
    let filter = TextureFilterSetting::parse(filter)?;
    let image = import_png(png).map_err(|error| error.to_string())?;
    let regions = match (columns, rows) {
        (None, None) => Vec::new(),
        (Some(columns), Some(rows)) => {
            atlas_regions(image.width, image.height, AtlasGrid { columns, rows })
                .map_err(|error| error.to_string())?
        }
        _ => {
            return Err("atlas slicing needs both columns and rows (or neither)".to_owned());
        }
    };
    let texture = BakedTexture {
        width: image.width,
        height: image.height,
        filter,
        rgba: image.rgba,
        regions,
        parts: Vec::new(),
    };
    encode_baked(&texture).map_err(|error| error.to_string())
}

/// Bake several source PNGs into one packed atlas (the body of a
/// `<pack>.baked` file). `settings` and `pngs` are in the same order and must
/// have the same length; every source must agree on the filter, and
/// `columns`/`rows` come both or neither. A length mismatch, a bad setting, a
/// PNG that does not decode or a pack over the atlas budget is an error value.
pub fn bake_pack_from(settings: &[PackMemberInput], pngs: &[Vec<u8>]) -> Result<Vec<u8>, String> {
    if settings.len() != pngs.len() {
        return Err(format!(
            "import_texture_pack got {} images and {} settings",
            pngs.len(),
            settings.len()
        ));
    }
    let mut sources = Vec::with_capacity(settings.len());
    for (setting, png) in settings.iter().zip(pngs) {
        let guid = AssetGuid::parse(&setting.guid)
            .map_err(|error| format!("invalid asset GUID {:?}: {error}", setting.guid))?;
        let filter = TextureFilterSetting::parse(&setting.filter)?;
        sources.push(PackPng {
            guid,
            png,
            filter,
            grid: setting.grid()?,
        });
    }
    bake_pack(&sources)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::baked::{decode_baked, TextureRegion};

    /// Encode one RGBA8 test PNG; `pixels` is row-major.
    fn png(width: u32, height: u32, pixels: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut out, width, height);
            encoder.set_color(png::ColorType::Rgba);
            encoder.set_depth(png::BitDepth::Eight);
            let mut writer = encoder.write_header().expect("write header");
            writer.write_image_data(pixels).expect("write pixels");
            writer.finish().expect("finish PNG");
        }
        out
    }

    #[test]
    fn bake_texture_round_trips_the_decoded_image() {
        let source = png(
            2,
            2,
            &[
                54, 138, 221, 255, // blue
                226, 75, 74, 255, // red
                255, 211, 61, 255, // yellow
                0, 0, 0, 0, // transparent
            ],
        );
        let baked = bake_texture(&source, "nearest", None, None).expect("bake");
        let texture = decode_baked(&baked).expect("decode");
        let image = import_png(&source).expect("import");
        assert_eq!(texture.width, 2);
        assert_eq!(texture.height, 2);
        assert_eq!(texture.filter, TextureFilterSetting::Nearest);
        assert!(texture.regions.is_empty(), "no grid means the whole image");
        assert_eq!(texture.rgba, image.rgba);

        // A grid slices the same bytes into row-major cells.
        let sliced = bake_texture(&source, "linear", Some(2), Some(1)).expect("sliced bake");
        let texture = decode_baked(&sliced).expect("decode");
        assert_eq!(texture.filter, TextureFilterSetting::Linear);
        assert_eq!(texture.rgba, image.rgba);
        assert_eq!(
            texture.regions,
            vec![
                TextureRegion {
                    x: 0,
                    y: 0,
                    width: 1,
                    height: 2
                },
                TextureRegion {
                    x: 1,
                    y: 0,
                    width: 1,
                    height: 2
                },
            ]
        );
    }

    #[test]
    fn bake_texture_names_bad_filters_and_bad_grids() {
        let source = png(2, 2, &[0; 16]);
        let error = bake_texture(&source, "cubic", None, None).expect_err("bad filter");
        assert!(error.contains("unknown texture filter"), "{error}");
        let error = bake_texture(&source, "nearest", Some(3), Some(1)).expect_err("uneven grid");
        assert!(error.contains("does not divide"), "{error}");
        assert_eq!(
            bake_texture(&source, "nearest", Some(2), None).expect_err("half grid"),
            "atlas slicing needs both columns and rows (or neither)"
        );
        assert!(bake_texture(b"not a png", "nearest", None, None).is_err());
    }

    fn member(guid: u128, filter: &str) -> PackMemberInput {
        PackMemberInput {
            guid: AssetGuid::from_u128(guid).to_string(),
            filter: filter.to_owned(),
            columns: None,
            rows: None,
        }
    }

    #[test]
    fn bake_pack_from_packs_members_in_input_order() {
        let red = png(2, 2, &[255, 0, 0, 255].repeat(4));
        let green = png(1, 1, &[0, 255, 0, 255]);
        let settings = [member(1, "nearest"), member(2, "nearest")];
        let baked = bake_pack_from(&settings, &[red, green]).expect("bake");
        let texture = decode_baked(&baked).expect("decode");
        assert_eq!(texture.parts.len(), 2);
        assert_eq!(texture.parts[0].guid, AssetGuid::from_u128(1));
        assert_eq!(texture.parts[1].guid, AssetGuid::from_u128(2));
    }

    #[test]
    fn bake_pack_from_refuses_a_length_mismatch_and_bad_settings() {
        let red = png(1, 1, &[255, 0, 0, 255]);
        let error = bake_pack_from(&[member(1, "nearest")], &[]).expect_err("length mismatch");
        assert_eq!(error, "import_texture_pack got 0 images and 1 settings");

        let error = bake_pack_from(&[member(1, "cubic")], std::slice::from_ref(&red))
            .expect_err("bad filter");
        assert!(error.contains("unknown texture filter"), "{error}");

        let mut bad_guid = member(1, "nearest");
        bad_guid.guid = "not a guid".to_owned();
        let error = bake_pack_from(&[bad_guid], &[red]).expect_err("bad guid");
        assert!(error.contains("invalid asset GUID"), "{error}");
    }
}
