//! `.meta` atlas-grid validation at parse time.

use colina_asset::{parse_meta, AtlasGrid, MetaError};
use serde_json::{json, Value};

const GUID: &str = "0193c0de-0000-7000-8000-000000000000";

fn meta_with_atlas(atlas: Value) -> String {
    json!({
        "format": "colina",
        "version": 1,
        "guid": GUID,
        "kind": "texture",
        "import": { "atlas": atlas },
    })
    .to_string()
}

#[test]
fn out_of_range_atlas_axes_are_refused_at_parse_time() {
    for atlas in [
        json!({ "columns": 0, "rows": 2 }),
        json!({ "columns": AtlasGrid::MAX_AXIS + 1, "rows": 1 }),
        json!({ "columns": 1, "rows": 100_000 }),
    ] {
        let err = parse_meta(&meta_with_atlas(atlas.clone()))
            .expect_err("an out-of-range grid must be refused");
        assert!(matches!(err, MetaError::Atlas(_)), "{atlas}: {err:?}");
        let text = err.to_string();
        assert!(text.contains("atlas grid"), "{text}");
        assert!(text.contains(&AtlasGrid::MAX_AXIS.to_string()), "{text}");
    }
}

#[test]
fn the_per_axis_max_an_absent_and_a_null_atlas_still_parse() {
    let parsed = parse_meta(&meta_with_atlas(json!({
        "columns": AtlasGrid::MAX_AXIS,
        "rows": AtlasGrid::MAX_AXIS,
    })))
    .expect("the per-axis maximum parses");
    let atlas = parsed
        .import
        .and_then(|import| import.atlas)
        .expect("the atlas survives");
    assert_eq!(
        atlas.grid,
        AtlasGrid {
            columns: AtlasGrid::MAX_AXIS,
            rows: AtlasGrid::MAX_AXIS,
        }
    );
    assert!(atlas.names.is_empty(), "an unnamed grid stays unnamed");

    let absent = json!({
        "format": "colina",
        "version": 1,
        "guid": GUID,
        "kind": "texture",
        "import": {},
    })
    .to_string();
    assert_eq!(
        parse_meta(&absent)
            .expect("an absent atlas parses")
            .import
            .and_then(|import| import.atlas)
            .map(|atlas| atlas.grid),
        None
    );

    assert_eq!(
        parse_meta(&meta_with_atlas(Value::Null))
            .expect("a null atlas parses")
            .import
            .and_then(|import| import.atlas)
            .map(|atlas| atlas.grid),
        None
    );
}
