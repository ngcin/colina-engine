//! Generated host-payload artifacts: the checked-in TypeScript declarations
//! (`bindings/*.d.ts`) and the JSON Schema (`schema/host_payloads.schema.json`)
//! must equal the text generated from the source types, byte for byte.
//!
//! Regenerate after an intentional type change, then commit both the source
//! and the artifacts:
//!
//! ```sh
//! cargo test -p colina-engine --test type_export -- --ignored regenerate_type_artifacts
//! ```

use std::path::Path;

use colina_engine::component::{ComponentCategory, FieldKind, FieldValue};
use colina_engine::inspect::{
    ComponentInfo, ComponentValues, FieldInfo, HandleKind, LoadError, LoadReport, NodePrefab,
    NodePrefabRole, NodeRow, NodeTable, QuadPayload, SnapshotPayload,
};
use colina_engine::layers::{LayerDef, LAYERS};
use colina_engine::play::{PlayEnter, PlayExit, PlayFailure};
use colina_engine::stats::{GpuCounts, StatsPayload};
use schemars::generate::SchemaSettings;
use schemars::SchemaGenerator;
use serde_json::{json, Map, Value};
use ts_rs::{Config, TS};

/// Every TypeScript artifact, in a fixed order.
fn typescript_artifacts() -> Vec<(&'static str, String)> {
    let cfg = Config::new();
    vec![
        ("FieldKind.d.ts", export::<FieldKind>(&cfg)),
        ("ComponentCategory.d.ts", export::<ComponentCategory>(&cfg)),
        ("FieldValue.d.ts", export::<FieldValue>(&cfg)),
        ("FieldInfo.d.ts", export::<FieldInfo>(&cfg)),
        ("ComponentInfo.d.ts", export::<ComponentInfo>(&cfg)),
        ("ComponentValues.d.ts", export::<ComponentValues>(&cfg)),
        ("NodePrefabRole.d.ts", export::<NodePrefabRole>(&cfg)),
        ("NodePrefab.d.ts", export::<NodePrefab>(&cfg)),
        ("NodeRow.d.ts", export::<NodeRow>(&cfg)),
        ("NodeTable.d.ts", export::<NodeTable>(&cfg)),
        ("LoadReport.d.ts", export::<LoadReport>(&cfg)),
        ("LoadError.d.ts", export::<LoadError>(&cfg)),
        ("QuadPayload.d.ts", export::<QuadPayload>(&cfg)),
        ("SnapshotPayload.d.ts", export::<SnapshotPayload>(&cfg)),
        ("StatsPayload.d.ts", export::<StatsPayload>(&cfg)),
        ("GpuCounts.d.ts", export::<GpuCounts>(&cfg)),
        ("PlayEnter.d.ts", export::<PlayEnter>(&cfg)),
        ("PlayExit.d.ts", export::<PlayExit>(&cfg)),
        ("PlayFailure.d.ts", export::<PlayFailure>(&cfg)),
        ("LayerDef.d.ts", export::<LayerDef>(&cfg)),
        ("LAYERS.d.ts", layers_declaration()),
    ]
}

fn export<T: TS + 'static>(cfg: &Config) -> String {
    T::export_to_string(cfg)
        .unwrap_or_else(|error| panic!("cannot generate TypeScript for {}: {error}", T::name(cfg)))
}

/// The slot table is a constant, not a type: ts-rs cannot export it, so the
/// declaration is emitted from the engine's own `LAYERS` value.
fn layers_declaration() -> String {
    let entries = LAYERS
        .iter()
        .map(|def| {
            let name = serde_json::to_string(def.name).expect("a slot name is valid JSON text");
            format!("{{ readonly slot: {}; readonly name: {name} }}", def.slot)
        })
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        "// This file was generated from the engine slot table. Do not edit it manually.\n\n\
         export declare const LAYERS: readonly [{entries}];\n"
    )
}

/// One JSON Schema whose `$defs` hold every payload type.
fn schema_artifact() -> String {
    let mut generator = SchemaGenerator::new(SchemaSettings::draft2020_12());
    generator.subschema_for::<FieldKind>();
    generator.subschema_for::<ComponentCategory>();
    generator.subschema_for::<FieldValue>();
    generator.subschema_for::<FieldInfo>();
    generator.subschema_for::<ComponentInfo>();
    generator.subschema_for::<ComponentValues>();
    generator.subschema_for::<NodePrefabRole>();
    generator.subschema_for::<NodePrefab>();
    generator.subschema_for::<NodeRow>();
    generator.subschema_for::<NodeTable>();
    generator.subschema_for::<LoadReport>();
    generator.subschema_for::<LoadError>();
    generator.subschema_for::<QuadPayload>();
    generator.subschema_for::<SnapshotPayload>();
    generator.subschema_for::<StatsPayload>();
    generator.subschema_for::<GpuCounts>();
    generator.subschema_for::<PlayEnter>();
    generator.subschema_for::<PlayExit>();
    generator.subschema_for::<PlayFailure>();
    generator.subschema_for::<LayerDef>();

    let mut root = Map::new();
    root.insert(
        "$schema".to_owned(),
        json!("https://json-schema.org/draft/2020-12/schema"),
    );
    root.insert(
        "$defs".to_owned(),
        Value::Object(generator.take_definitions(true)),
    );
    let mut text =
        serde_json::to_string_pretty(&Value::Object(root)).expect("the schema is JSON text");
    text.push('\n');
    text
}

/// The checked-in text for one artifact; a compile-time read, so the drift
/// check never touches the filesystem.
fn checked_in(name: &str) -> &'static str {
    match name {
        "FieldKind.d.ts" => include_str!("../bindings/FieldKind.d.ts"),
        "ComponentCategory.d.ts" => include_str!("../bindings/ComponentCategory.d.ts"),
        "FieldValue.d.ts" => include_str!("../bindings/FieldValue.d.ts"),
        "FieldInfo.d.ts" => include_str!("../bindings/FieldInfo.d.ts"),
        "ComponentInfo.d.ts" => include_str!("../bindings/ComponentInfo.d.ts"),
        "ComponentValues.d.ts" => include_str!("../bindings/ComponentValues.d.ts"),
        "NodePrefabRole.d.ts" => include_str!("../bindings/NodePrefabRole.d.ts"),
        "NodePrefab.d.ts" => include_str!("../bindings/NodePrefab.d.ts"),
        "NodeRow.d.ts" => include_str!("../bindings/NodeRow.d.ts"),
        "NodeTable.d.ts" => include_str!("../bindings/NodeTable.d.ts"),
        "LoadReport.d.ts" => include_str!("../bindings/LoadReport.d.ts"),
        "LoadError.d.ts" => include_str!("../bindings/LoadError.d.ts"),
        "QuadPayload.d.ts" => include_str!("../bindings/QuadPayload.d.ts"),
        "SnapshotPayload.d.ts" => include_str!("../bindings/SnapshotPayload.d.ts"),
        "StatsPayload.d.ts" => include_str!("../bindings/StatsPayload.d.ts"),
        "GpuCounts.d.ts" => include_str!("../bindings/GpuCounts.d.ts"),
        "PlayEnter.d.ts" => include_str!("../bindings/PlayEnter.d.ts"),
        "PlayExit.d.ts" => include_str!("../bindings/PlayExit.d.ts"),
        "PlayFailure.d.ts" => include_str!("../bindings/PlayFailure.d.ts"),
        "LayerDef.d.ts" => include_str!("../bindings/LayerDef.d.ts"),
        "LAYERS.d.ts" => include_str!("../bindings/LAYERS.d.ts"),
        other => panic!("no checked-in artifact named {other}"),
    }
}

/// ts-rs reads its configuration from the environment: a variable left set on
/// one machine would change the generated text there, and only there.
fn require_default_generator_environment() {
    for variable in [
        "TS_RS_IMPORT_EXTENSION",
        "TS_RS_LARGE_INT",
        "TS_RS_USE_V11_HASHMAP",
    ] {
        assert!(
            std::env::var_os(variable).is_none(),
            "{variable} changes the generated declarations; unset it before checking or regenerating the artifacts"
        );
    }
}

#[test]
fn artifacts_match_the_source_types() {
    require_default_generator_environment();
    for (name, generated) in typescript_artifacts() {
        assert_eq!(
            generated,
            checked_in(name),
            "{name} is stale: run `cargo test -p colina-engine --test type_export -- --ignored regenerate_type_artifacts`"
        );
    }
    assert_eq!(
        schema_artifact(),
        include_str!("../schema/host_payloads.schema.json"),
        "the host payload schema is stale: run `cargo test -p colina-engine --test type_export -- --ignored regenerate_type_artifacts`"
    );
}

/// The payload enums now travel through the serializer, while the error text
/// still quotes the hand-written accessors: both spell one stable id, so they
/// must answer alike for every variant.
#[test]
fn payload_enums_serialize_under_their_stable_ids() {
    for kind in [
        FieldKind::F32,
        FieldKind::Vec2,
        FieldKind::Bool,
        FieldKind::I32,
        FieldKind::I16,
        FieldKind::U8,
        FieldKind::String,
    ] {
        let serialized = serde_json::to_value(kind).expect("a field kind serializes");
        assert_eq!(
            serialized,
            json!(kind.as_str()),
            "{kind:?} serializes as its stable id"
        );
    }
    for category in [
        ComponentCategory::Transform,
        ComponentCategory::Render,
        ComponentCategory::Physics,
        ComponentCategory::Gameplay,
        ComponentCategory::ScriptData,
        ComponentCategory::EditorMeta,
    ] {
        let serialized = serde_json::to_value(category).expect("a component category serializes");
        assert_eq!(
            serialized,
            json!(category.as_str()),
            "{category:?} serializes as its stable id"
        );
    }
    for (kind, id) in [(HandleKind::Local, "local"), (HandleKind::Entity, "entity")] {
        let serialized = serde_json::to_value(kind).expect("a handle kind serializes");
        assert_eq!(
            serialized,
            json!(id),
            "{kind:?} serializes as its stable id"
        );
    }
}

/// Writes the artifacts next to the crate sources. Ignored by default: a test
/// run must never rewrite tracked files.
#[test]
#[ignore = "writes the checked-in artifacts"]
fn regenerate_type_artifacts() {
    require_default_generator_environment();
    let crate_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let bindings = crate_dir.join("bindings");
    std::fs::create_dir_all(&bindings).expect("the bindings directory is writable");
    std::fs::create_dir_all(crate_dir.join("schema")).expect("the schema directory is writable");

    for (name, text) in typescript_artifacts() {
        std::fs::write(bindings.join(name), text)
            .unwrap_or_else(|error| panic!("cannot write {name}: {error}"));
    }
    std::fs::write(
        crate_dir.join("schema/host_payloads.schema.json"),
        schema_artifact(),
    )
    .expect("the host payload schema is writable");
}
