//! Prefab variants: a variant prefab file is one root row that instances a
//! base prefab with overrides. It resolves to the base subtree plus those
//! overrides, reports its root as an instance row, and Apply writes into the
//! variant document instead of the base.

use std::sync::Arc;

use bevy_ecs::prelude::*;
use serde_json::{json, Map};

use colina_engine::component::{ComponentRegistry, FieldValue};
use colina_engine::inspect::{self, NodePrefab, NodePrefabRole};
use colina_engine::pick::{handle_of, resolve_handle};
use colina_engine::scene::{
    PrefabLibrary, PrefabRef, PrefabStore, PropertyOverride, SceneFile, SceneKind,
};
use colina_engine::{
    apply_overrides_to_prefab, instance_override_leaves, variant_prefab_text, ApplyLeaf, AssetGuid,
    EngineWorld, EntityHandle, LocalTransform, SceneNodeMeta, UserValue,
};

const BASE_GUID: &str = "018f0000-0000-7000-8000-0000000000a1";
const VARIANT_GUID: &str = "018f0000-0000-7000-8000-0000000000a2";

fn guid(text: &str) -> AssetGuid {
    AssetGuid::parse(text).expect("fixed guid parses")
}

fn registry() -> ComponentRegistry {
    ComponentRegistry::with_builtins()
}

fn over(node: u32, component: &str, field: &str, value: serde_json::Value) -> PropertyOverride {
    PropertyOverride {
        node,
        component: component.to_owned(),
        field: field.to_owned(),
        value,
        extra: Map::new(),
    }
}

fn base_prefab() -> SceneFile {
    let mut prefab = SceneFile::new(SceneKind::Prefab);
    let root = prefab.add_root("BaseRoot");
    prefab
        .set_component(
            root,
            "Transform",
            json!({ "translation": [1.0, 2.0], "scale": [1.0, 1.0] }),
        )
        .expect("root transform");
    prefab
        .set_component(root, "UserFields", json!({ "stats": { "hp": 10 } }))
        .expect("root user fields");
    let child = prefab.add_child(root, "BaseChild");
    prefab
        .set_component(child, "Transform", json!({ "translation": [10.0, 0.0] }))
        .expect("child transform");
    prefab
}

/// A variant file: one root row that instances `base` with `overrides`.
fn variant_file(name: &str, base: AssetGuid, overrides: Vec<PropertyOverride>) -> SceneFile {
    let mut file = SceneFile::new(SceneKind::Prefab);
    let root = file.add_root(name);
    file.node_mut(root).expect("root row").prefab = Some(PrefabRef {
        guid: base,
        overrides,
        added_components: Vec::new(),
        removed_components: Vec::new(),
        added_nodes: Vec::new(),
        extra: Map::new(),
    });
    file
}

fn library_with(entries: &[(AssetGuid, SceneFile)]) -> Arc<PrefabLibrary> {
    let mut library = PrefabLibrary::new();
    for (guid, file) in entries {
        library
            .insert(*guid, file.clone())
            .expect("prefab registers");
    }
    Arc::new(library)
}

fn scene_text(file: &SceneFile) -> String {
    let mut text = file.to_json_string_pretty().expect("scene serializes");
    text.push('\n');
    text
}

fn spawn_scene(file: &SceneFile, library: &PrefabLibrary) -> EngineWorld {
    let mut world = EngineWorld::new();
    world
        .spawn_scene_file(&scene_text(file), AssetGuid::nil(), library)
        .expect("scene loads");
    world.world_mut().insert_resource(PrefabStore {
        library: library_with(
            library
                .iter()
                .map(|(guid, file)| (guid, file.clone()))
                .collect::<Vec<_>>()
                .as_slice(),
        ),
        paths: std::collections::BTreeMap::new(),
    });
    world
}

fn child_entities(world: &EngineWorld, parent: Entity) -> Vec<Entity> {
    world
        .world()
        .get::<Children>(parent)
        .map(|children| children.iter().collect())
        .unwrap_or_default()
}

fn child_with_source_id(world: &EngineWorld, parent: Entity, source_id: u32) -> Entity {
    child_entities(world, parent)
        .into_iter()
        .find(|child| {
            world
                .world()
                .get::<SceneNodeMeta>(*child)
                .is_some_and(|meta| meta.source_id == source_id)
        })
        .unwrap_or_else(|| panic!("no child with source id {source_id}"))
}

fn translation_x(world: &EngineWorld, entity: Entity) -> f32 {
    world
        .world()
        .get::<LocalTransform>(entity)
        .expect("transform")
        .translation
        .x
}

fn scale_x(world: &EngineWorld, entity: Entity) -> f32 {
    world
        .world()
        .get::<LocalTransform>(entity)
        .expect("transform")
        .scale
        .x
}

fn rotation(world: &EngineWorld, entity: Entity) -> f32 {
    world
        .world()
        .get::<LocalTransform>(entity)
        .expect("transform")
        .rotation
}

fn user_number(world: &EngineWorld, entity: Entity, schema: &str, field: &str) -> Option<f64> {
    match world
        .world()
        .get::<colina_engine::UserFields>(entity)?
        .entries
        .get(schema)?
        .get(field)?
    {
        UserValue::Number(value) => Some(*value),
        _ => None,
    }
}

#[test]
fn variant_prefab_resolves_to_the_base_subtree_with_overrides() {
    let base = base_prefab();
    let variant = variant_file(
        "VariantRoot",
        guid(BASE_GUID),
        vec![
            over(1, "Transform", "translation.x", json!(5.0)),
            over(1, "UserFields", "stats.hp", json!(42.0)),
            over(2, "Transform", "translation.x", json!(25.0)),
        ],
    );
    let library = library_with(&[
        (guid(BASE_GUID), base.clone()),
        (guid(VARIANT_GUID), variant.clone()),
    ]);

    // Resolve the variant file as a document: its root is the base root and
    // the base nodes keep their declaring prefab GUIDs.
    let mut world = EngineWorld::new();
    let report = world
        .spawn_scene_file(&scene_text(&variant), AssetGuid::nil(), &library)
        .expect("the variant document loads");
    assert!(report.warnings.is_empty(), "{:?}", report.warnings);
    let root = resolve_handle(world.world(), EntityHandle::Local(1)).expect("variant root");
    assert_eq!(translation_x(&world, root), 5.0);
    assert_eq!(user_number(&world, root, "stats", "hp"), Some(42.0));
    let child = child_with_source_id(&world, root, 2);
    assert_eq!(translation_x(&world, child), 25.0);

    let rows = inspect::node_rows(world.world());
    let root_row = rows
        .iter()
        .find(|row| row.handle == "local:1")
        .expect("root row");
    assert_eq!(
        root_row.prefab,
        Some(NodePrefab {
            role: NodePrefabRole::Instance,
            guid: guid(BASE_GUID).to_string(),
            instance: None,
        }),
        "the variant document root reports as an instance of the base"
    );
    let child_row = rows
        .iter()
        .find(|row| row.name.as_deref() == Some("BaseChild"))
        .expect("base child row");
    assert_eq!(
        child_row.prefab,
        Some(NodePrefab {
            role: NodePrefabRole::Internal,
            guid: guid(BASE_GUID).to_string(),
            instance: None,
        })
    );

    // A scene instance of the variant resolves to the same subtree as a base
    // instance carrying the same overrides.
    let mut scene = SceneFile::new(SceneKind::Scene);
    let base_row = scene.add_root("BaseInstance");
    scene.node_mut(base_row).expect("base row").prefab = Some(PrefabRef {
        guid: guid(BASE_GUID),
        overrides: vec![
            over(1, "Transform", "translation.x", json!(5.0)),
            over(1, "UserFields", "stats.hp", json!(42.0)),
            over(2, "Transform", "translation.x", json!(25.0)),
        ],
        added_components: Vec::new(),
        removed_components: Vec::new(),
        added_nodes: Vec::new(),
        extra: Map::new(),
    });
    let variant_row = scene.add_root("VariantInstance");
    scene.node_mut(variant_row).expect("variant row").prefab = Some(PrefabRef {
        guid: guid(VARIANT_GUID),
        overrides: Vec::new(),
        added_components: Vec::new(),
        removed_components: Vec::new(),
        added_nodes: Vec::new(),
        extra: Map::new(),
    });
    let world = spawn_scene(&scene, &library);
    let base_root = resolve_handle(world.world(), EntityHandle::Local(1)).expect("base root");
    let variant_root = resolve_handle(world.world(), EntityHandle::Local(2)).expect("variant root");
    let base_child = child_with_source_id(&world, base_root, 2);
    let variant_child = child_with_source_id(&world, variant_root, 2);
    for (left, right) in [
        (
            translation_x(&world, base_root),
            translation_x(&world, variant_root),
        ),
        (scale_x(&world, base_root), scale_x(&world, variant_root)),
        (rotation(&world, base_root), rotation(&world, variant_root)),
        (
            translation_x(&world, base_child),
            translation_x(&world, variant_child),
        ),
    ] {
        assert_eq!(left.to_bits(), right.to_bits());
    }
    assert_eq!(user_number(&world, variant_root, "stats", "hp"), Some(42.0));

    // The canonical variant text helper produces the same single-root file.
    let text = variant_prefab_text(guid(BASE_GUID), "VariantRoot", guid(VARIANT_GUID))
        .expect("variant text");
    assert!(text.ends_with('\n'));
    let parsed = SceneFile::from_json_str(&text).expect("variant text parses");
    assert_eq!(parsed.kind, SceneKind::Prefab);
    assert_eq!(parsed.nodes.len(), 1);
    let row = &parsed.nodes[0];
    assert_eq!(row.parent, None);
    assert_eq!(row.name, "VariantRoot");
    let prefab = row
        .prefab
        .as_ref()
        .expect("variant root is an instance row");
    assert_eq!(prefab.guid, guid(BASE_GUID));
    assert!(prefab.overrides.is_empty());
    library
        .with_entry(guid(VARIANT_GUID), parsed)
        .expect("the variant text enters a library");
    assert!(variant_prefab_text(AssetGuid::nil(), "V", guid(VARIANT_GUID)).is_err());
    assert!(variant_prefab_text(guid(BASE_GUID), " ", guid(VARIANT_GUID)).is_err());
}

#[test]
fn apply_overrides_to_prefab_writes_a_variant_documents_own_overrides() {
    let base = base_prefab();
    let variant = variant_file(
        "VariantRoot",
        guid(BASE_GUID),
        vec![over(2, "Transform", "translation.x", json!(20.0))],
    );
    let variant_text = scene_text(&variant);
    let library = library_with(&[
        (guid(BASE_GUID), base.clone()),
        (guid(VARIANT_GUID), variant.clone()),
    ]);

    // Open the variant document, edit a base child leaf, read its prefab state.
    let registry = registry();
    let mut world = EngineWorld::new();
    world
        .spawn_scene_file(&variant_text, AssetGuid::nil(), &library)
        .expect("the variant document loads");
    world.world_mut().insert_resource(PrefabStore {
        library: Arc::clone(&library),
        paths: std::collections::BTreeMap::new(),
    });
    let root = resolve_handle(world.world(), EntityHandle::Local(1)).expect("variant root");
    let child = child_with_source_id(&world, root, 2);
    assert_eq!(
        translation_x(&world, child),
        20.0,
        "the variant override applies"
    );
    world
        .set_field(
            &registry,
            handle_of(world.world(), child),
            "Transform",
            "translation.x",
            FieldValue::F32(30.0),
        )
        .expect("the base child leaf writes");
    let state = world
        .entity_prefab_state(&registry, EntityHandle::Local(1))
        .expect("variant state reads");
    assert_eq!(state.prefab_guid, Some(guid(BASE_GUID).to_string()));
    let leaves: Vec<ApplyLeaf> = state
        .live_overrides
        .iter()
        .map(|row| ApplyLeaf {
            node: row.node,
            component: row.component.clone(),
            field: row.field.clone(),
            value: row.value.clone(),
            base: row.base.clone(),
        })
        .collect();
    assert_eq!(leaves.len(), 1);
    assert_eq!((leaves[0].node, leaves[0].base.clone()), (2, json!(10.0)));

    let applied =
        apply_overrides_to_prefab(&variant_text, guid(VARIANT_GUID), &leaves, Some(&library))
            .expect("variant apply succeeds");
    let parsed = SceneFile::from_json_str(&applied).expect("applied text parses");
    assert_eq!(parsed.nodes.len(), 1);
    let prefab = parsed.nodes[0].prefab.as_ref().expect("variant root");
    assert_eq!(
        prefab.overrides,
        vec![over(2, "Transform", "translation.x", json!(30.0))],
        "the existing override updated in place, targeting the base child id"
    );
    assert_eq!(
        SceneFile::from_json_str(&scene_text(&base)).expect("base parses"),
        base,
        "the base prefab document itself is untouched"
    );

    // A stale baseline still refuses and returns no text.
    let stale = vec![ApplyLeaf {
        node: 2,
        component: "Transform".to_owned(),
        field: "translation.x".to_owned(),
        value: json!(31.0),
        base: json!(11.0),
    }];
    let err = apply_overrides_to_prefab(&variant_text, guid(VARIANT_GUID), &stale, Some(&library))
        .expect_err("a stale variant-document baseline refuses");
    assert!(err.to_string().contains("prefab changed on disk"), "{err}");

    // A scene instance of the variant still applies a root leaf into the
    // variant root row's prefab.overrides (the existing nested-row path).
    let mut scene = SceneFile::new(SceneKind::Scene);
    let row = scene.add_root("VariantInstance");
    scene.node_mut(row).expect("row").prefab = Some(PrefabRef {
        guid: guid(VARIANT_GUID),
        overrides: Vec::new(),
        added_components: Vec::new(),
        removed_components: Vec::new(),
        added_nodes: Vec::new(),
        extra: Map::new(),
    });
    let mut world = spawn_scene(&scene, &library);
    let root = resolve_handle(world.world(), EntityHandle::Local(1)).expect("instance root");
    world
        .set_field(
            &registry,
            handle_of(world.world(), root),
            "Transform",
            "translation.y",
            FieldValue::F32(9.0),
        )
        .expect("root leaf writes");
    let leaves = instance_override_leaves(
        world.world(),
        &registry,
        &library,
        root,
        guid(VARIANT_GUID),
        &Map::new(),
    );
    let apply_leaves: Vec<ApplyLeaf> = leaves
        .iter()
        .map(|leaf| ApplyLeaf {
            node: leaf.live.node,
            component: leaf.live.component.clone(),
            field: leaf.live.field.clone(),
            value: leaf.live.value.clone(),
            base: leaf.base.clone(),
        })
        .collect();
    assert_eq!(apply_leaves.len(), 1);
    let applied = apply_overrides_to_prefab(
        &variant_text,
        guid(VARIANT_GUID),
        &apply_leaves,
        Some(&library),
    )
    .expect("scene instance apply into the variant succeeds");
    let parsed = SceneFile::from_json_str(&applied).expect("applied text parses");
    let prefab = parsed.nodes[0].prefab.as_ref().expect("variant root");
    assert!(
        prefab
            .overrides
            .contains(&over(1, "Transform", "translation.y", json!(9.0))),
        "{:?}",
        prefab.overrides
    );
    assert!(
        prefab
            .overrides
            .contains(&over(2, "Transform", "translation.x", json!(20.0))),
        "the declared variant override stays: {:?}",
        prefab.overrides
    );
}
