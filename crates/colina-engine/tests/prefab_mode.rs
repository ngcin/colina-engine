//! Prefab mode engine contract: override leaves with baselines, node and field
//! locks, prefab state for the Inspector, prefab text apply and node-row
//! prefab markers.

use std::sync::Arc;

use bevy_ecs::prelude::*;
use serde_json::{json, Map, Value};

use colina_engine::component::{ComponentRegistry, FieldValue};
use colina_engine::inspect::{self, NodePrefab, NodePrefabRole, NodeRow};
use colina_engine::pick::{handle_of, resolve_handle};
use colina_engine::scene::{
    PrefabLibrary, PrefabRef, PrefabStore, PropertyOverride, SceneFile, SceneKind,
};
use colina_engine::{
    apply_overrides_to_prefab, compute_instance_overrides, instance_override_leaves,
    is_prefab_node_locked, ApplyLeaf, AssetGuid, EngineWorld, EntityHandle, LocalTransform,
    SceneNodeMeta, UserValue,
};

const PREFAB_GUID: &str = "018f0000-0000-7000-8000-0000000000aa";
const INNER_GUID: &str = "018f0000-0000-7000-8000-0000000000bb";
const MISSING_GUID: &str = "018f0000-0000-7000-8000-0000000000ee";

fn guid(text: &str) -> AssetGuid {
    AssetGuid::parse(text).expect("fixed guid literal parses")
}

fn registry() -> ComponentRegistry {
    ComponentRegistry::with_builtins()
}

fn prefab_ref(guid: AssetGuid, overrides: Vec<PropertyOverride>) -> PrefabRef {
    PrefabRef {
        guid,
        overrides,
        added_components: Vec::new(),
        removed_components: Vec::new(),
        added_nodes: Vec::new(),
        extra: Map::new(),
    }
}

fn over(node: u32, component: &str, field: &str, value: Value) -> PropertyOverride {
    PropertyOverride {
        node,
        component: component.to_owned(),
        field: field.to_owned(),
        value,
        extra: Map::new(),
    }
}

fn leaf(node: u32, component: &str, field: &str, value: Value, base: Value) -> ApplyLeaf {
    ApplyLeaf {
        node,
        component: component.to_owned(),
        field: field.to_owned(),
        value,
        base,
    }
}

fn library_with(entries: &[(AssetGuid, SceneFile)]) -> PrefabLibrary {
    let mut library = PrefabLibrary::new();
    for (guid, file) in entries {
        library
            .insert(*guid, file.clone())
            .expect("prefab registers");
    }
    library
}

fn store_for(library: &Arc<PrefabLibrary>, paths: &[(&str, AssetGuid)]) -> PrefabStore {
    PrefabStore {
        library: Arc::clone(library),
        paths: paths
            .iter()
            .map(|(path, guid)| ((*path).to_owned(), *guid))
            .collect(),
    }
}

fn scene_text(file: &SceneFile) -> String {
    let mut text = file.to_json_string_pretty().expect("scene serializes");
    text.push('\n');
    text
}

fn spawn(scene: &SceneFile, library: &PrefabLibrary) -> EngineWorld {
    let mut world = EngineWorld::new();
    world
        .spawn_scene_file(&scene_text(scene), AssetGuid::nil(), library)
        .expect("scene loads");
    world
}

fn entity_of(world: &EngineWorld, handle: EntityHandle) -> Entity {
    resolve_handle(world.world(), handle)
        .unwrap_or_else(|| panic!("handle {} is live", handle.to_text()))
}

fn child_entities(world: &EngineWorld, parent: Entity) -> Vec<Entity> {
    world
        .world()
        .get::<Children>(parent)
        .map(|children| children.iter().collect())
        .unwrap_or_default()
}

fn child_with_meta(
    world: &EngineWorld,
    parent: Entity,
    source_asset: AssetGuid,
    source_id: u32,
) -> Entity {
    child_entities(world, parent)
        .into_iter()
        .find(|child| {
            world
                .world()
                .get::<SceneNodeMeta>(*child)
                .is_some_and(|meta| {
                    meta.source_asset == source_asset && meta.source_id == source_id
                })
        })
        .unwrap_or_else(|| panic!("child with source id {source_id} under parent"))
}

fn scene_with_instance(
    row_id: u32,
    guid: AssetGuid,
    overrides: Vec<PropertyOverride>,
) -> SceneFile {
    let mut scene = SceneFile::new(SceneKind::Scene);
    let row = scene.add_root("Instance");
    assert_eq!(row, row_id);
    scene.node_mut(row).expect("row exists").prefab = Some(prefab_ref(guid, overrides));
    scene
}

/// One prefab: root (id 1) and child (id 2), with a degraded component and a
/// `UserFields` block on both (one dot-named leaf each).
fn turret_prefab() -> SceneFile {
    let mut prefab = SceneFile::new(SceneKind::Prefab);
    let root = prefab.add_root("Turret");
    prefab
        .set_component(
            root,
            "Transform",
            json!({ "translation": [0.0, 0.0], "rotation": 0.5, "scale": [2.0, 3.0] }),
        )
        .expect("root transform");
    prefab
        .set_component(root, "Health", json!("oops"))
        .expect("root degraded health");
    prefab
        .set_component(
            root,
            "UserFields",
            json!({ "s": { "f": 1 }, "a.b": { "c": 2 } }),
        )
        .expect("root user fields");
    let child = prefab.add_child(root, "Barrel");
    prefab
        .set_component(child, "Transform", json!({ "translation": [10.0, 0.0] }))
        .expect("child transform");
    prefab
        .set_component(child, "Health", json!("oops"))
        .expect("child degraded health");
    prefab
        .set_component(
            child,
            "UserFields",
            json!({ "s": { "f": 1 }, "dot.schema": { "g": 2 } }),
        )
        .expect("child user fields");
    prefab
}

/// Clean prefab without degraded components: root (1) and child (2).
fn clean_prefab() -> SceneFile {
    let mut prefab = SceneFile::new(SceneKind::Prefab);
    let root = prefab.add_root("CleanRoot");
    prefab
        .set_component(root, "Transform", json!({ "translation": [0.0, 0.0] }))
        .expect("root transform");
    let child = prefab.add_child(root, "CleanChild");
    prefab
        .set_component(child, "Transform", json!({ "translation": [10.0, 0.0] }))
        .expect("child transform");
    prefab
}

/// Outer (1) references inner (2); inner child is id 2, colliding with the
/// outer root's own child id 2.
fn nested_library() -> Arc<PrefabLibrary> {
    let mut inner = SceneFile::new(SceneKind::Prefab);
    let inner_root = inner.add_root("InnerRoot");
    inner
        .set_component(
            inner_root,
            "Transform",
            json!({ "translation": [1.0, 0.0] }),
        )
        .expect("inner root transform");
    let inner_child = inner.add_child(inner_root, "InnerChild");
    inner
        .set_component(
            inner_child,
            "Transform",
            json!({ "translation": [2.0, 0.0] }),
        )
        .expect("inner child transform");

    let mut outer = SceneFile::new(SceneKind::Prefab);
    let outer_root = outer.add_root("OuterRoot");
    outer
        .set_component(
            outer_root,
            "Transform",
            json!({ "translation": [0.0, 0.0] }),
        )
        .expect("outer root transform");
    let nested = outer.add_child(outer_root, "Nested");
    outer.node_mut(nested).expect("nested row").prefab =
        Some(prefab_ref(guid(INNER_GUID), Vec::new()));
    let outer_child = outer.add_child(outer_root, "OuterChild");
    outer
        .set_component(
            outer_child,
            "Transform",
            json!({ "translation": [3.0, 0.0] }),
        )
        .expect("outer child transform");
    Arc::new(library_with(&[
        (guid(INNER_GUID), inner),
        (guid(PREFAB_GUID), outer),
    ]))
}

/// Outer (1): root, a plain child "Other" (id 2), and a nested instance root
/// (id 3) referencing inner whose own child is id 2. The inner child shares
/// its source id with the outer "Other" candidate.
fn collision_library() -> Arc<PrefabLibrary> {
    let mut inner = SceneFile::new(SceneKind::Prefab);
    let inner_root = inner.add_root("InnerRoot");
    inner
        .set_component(
            inner_root,
            "Transform",
            json!({ "translation": [1.0, 0.0] }),
        )
        .expect("inner root transform");
    let inner_child = inner.add_child(inner_root, "InnerChild");
    inner
        .set_component(
            inner_child,
            "Transform",
            json!({ "translation": [2.0, 0.0] }),
        )
        .expect("inner child transform");

    let mut outer = SceneFile::new(SceneKind::Prefab);
    let outer_root = outer.add_root("OuterRoot");
    outer
        .set_component(
            outer_root,
            "Transform",
            json!({ "translation": [0.0, 0.0] }),
        )
        .expect("outer root transform");
    let other = outer.add_child(outer_root, "Other");
    outer
        .set_component(other, "Transform", json!({ "translation": [3.0, 0.0] }))
        .expect("other transform");
    let nested = outer.add_child(outer_root, "Nested");
    outer.node_mut(nested).expect("nested row").prefab =
        Some(prefab_ref(guid(INNER_GUID), Vec::new()));
    Arc::new(library_with(&[
        (guid(INNER_GUID), inner),
        (guid(PREFAB_GUID), outer),
    ]))
}

#[test]
fn override_leaves_carry_bases_and_match_compute_instance_overrides() {
    let registry = registry();
    let library = Arc::new(library_with(&[(guid(PREFAB_GUID), turret_prefab())]));
    let scene = scene_with_instance(1, guid(PREFAB_GUID), Vec::new());
    let mut world = spawn(&scene, &library);
    world.world_mut().insert_resource(store_for(
        &library,
        &[("prefabs/turret.prefab", guid(PREFAB_GUID))],
    ));

    let root = entity_of(&world, EntityHandle::Local(1));
    let child = child_with_meta(&world, root, guid(PREFAB_GUID), 2);
    world
        .set_field(
            &registry,
            EntityHandle::Local(1),
            "Transform",
            "translation.x",
            FieldValue::F32(5.0),
        )
        .expect("root leaf writes");
    world
        .set_field(
            &registry,
            handle_of(world.world(), child),
            "Transform",
            "translation.x",
            FieldValue::F32(20.0),
        )
        .expect("child leaf writes");
    world
        .set_user_field(
            handle_of(world.world(), child),
            "s",
            "f",
            UserValue::Number(3.0),
        )
        .expect("child user leaf writes");

    let leaves = instance_override_leaves(
        world.world(),
        &registry,
        &library,
        root,
        guid(PREFAB_GUID),
        &Map::new(),
    );
    let computed = compute_instance_overrides(
        world.world(),
        &registry,
        &library,
        root,
        guid(PREFAB_GUID),
        &Map::new(),
    );
    let live: Vec<PropertyOverride> = leaves.iter().map(|leaf| leaf.live.clone()).collect();
    assert_eq!(
        computed, live,
        "compute_instance_overrides answers the live half in the same order"
    );
    let keys: Vec<(u32, &str, &str)> = leaves
        .iter()
        .map(|leaf| {
            (
                leaf.live.node,
                leaf.live.component.as_str(),
                leaf.live.field.as_str(),
            )
        })
        .collect();
    assert_eq!(
        keys,
        vec![
            (1, "Transform", "translation.x"),
            (2, "Transform", "translation.x"),
            (2, "UserFields", "s.f"),
        ],
        "one sorted leaf per differing field"
    );
    assert_eq!(leaves[0].base, json!(0.0));
    assert_eq!(leaves[1].base, json!(10.0));
    assert_eq!(leaves[2].base, json!(1.0));
}

#[test]
fn is_prefab_node_locked_classifies_rows_roots_internal_nested_and_placeholder() {
    let library = Arc::new(library_with(&[
        (guid(PREFAB_GUID), {
            let mut outer = SceneFile::new(SceneKind::Prefab);
            let root = outer.add_root("OuterRoot");
            outer
                .set_component(root, "Transform", json!({ "translation": [0.0, 0.0] }))
                .expect("root transform");
            let nested = outer.add_child(root, "Nested");
            outer.node_mut(nested).expect("nested row").prefab =
                Some(prefab_ref(guid(INNER_GUID), Vec::new()));
            let child = outer.add_child(root, "OuterChild");
            outer
                .set_component(child, "Transform", json!({ "translation": [3.0, 0.0] }))
                .expect("child transform");
            outer
        }),
        (guid(INNER_GUID), {
            let mut inner = SceneFile::new(SceneKind::Prefab);
            let root = inner.add_root("InnerRoot");
            inner
                .set_component(root, "Transform", json!({ "translation": [1.0, 0.0] }))
                .expect("inner root transform");
            let child = inner.add_child(root, "InnerChild");
            inner
                .set_component(child, "Transform", json!({ "translation": [2.0, 0.0] }))
                .expect("inner child transform");
            inner
        }),
    ]));
    let mut scene = SceneFile::new(SceneKind::Scene);
    let instance = scene.add_root("Instance");
    scene.add_root("Plain");
    let placeholder = scene.add_root("Placeholder");
    scene.node_mut(instance).expect("instance row").prefab =
        Some(prefab_ref(guid(PREFAB_GUID), Vec::new()));
    scene.node_mut(placeholder).expect("placeholder row").prefab =
        Some(prefab_ref(guid(MISSING_GUID), Vec::new()));

    let mut world = spawn(&scene, &library);
    world.world_mut().insert_resource(store_for(
        &library,
        &[
            ("prefabs/outer.prefab", guid(PREFAB_GUID)),
            ("prefabs/inner.prefab", guid(INNER_GUID)),
        ],
    ));

    let root = entity_of(&world, EntityHandle::Local(1));
    let nested_root = child_with_meta(&world, root, guid(PREFAB_GUID), 2);
    let outer_child = child_with_meta(&world, root, guid(PREFAB_GUID), 3);
    let inner_child = child_with_meta(&world, nested_root, guid(INNER_GUID), 2);
    let runtime = world.spawn_monster(1.0, 2.0);

    for (name, entity, expected) in [
        (
            "plain scene row",
            entity_of(&world, EntityHandle::Local(2)),
            false,
        ),
        ("instance root", root, false),
        ("direct internal node", outer_child, false),
        ("nested instance root", nested_root, false),
        ("nested internal node", inner_child, true),
        (
            "placeholder instance root",
            entity_of(&world, EntityHandle::Local(3)),
            true,
        ),
        ("runtime entity", runtime, false),
    ] {
        assert_eq!(
            is_prefab_node_locked(world.world(), entity),
            expected,
            "{name}: is_prefab_node_locked"
        );
    }

    // A bare world without a PrefabStore locks every prefab-owned node.
    let bare = spawn(&scene, &library);
    let bare_root = entity_of(&bare, EntityHandle::Local(1));
    let bare_child = child_with_meta(&bare, bare_root, guid(PREFAB_GUID), 3);
    assert!(is_prefab_node_locked(bare.world(), bare_root));
    assert!(is_prefab_node_locked(bare.world(), bare_child));
    assert!(!is_prefab_node_locked(
        bare.world(),
        entity_of(&bare, EntityHandle::Local(2))
    ));
}

#[test]
fn prefab_field_locked_matches_the_diff_and_keeps_colliding_inner_nodes_locked() {
    let registry = registry();
    let library = Arc::new(library_with(&[(guid(PREFAB_GUID), turret_prefab())]));
    let mut scene = SceneFile::new(SceneKind::Scene);
    let locked_root = scene.add_root("LockedInstance");
    let clean_root = scene.add_root("CleanInstance");
    scene.add_root("Plain");
    let placeholder = scene.add_root("Placeholder");
    scene.node_mut(locked_root).expect("row").prefab =
        Some(prefab_ref(guid(PREFAB_GUID), Vec::new()));
    scene.node_mut(clean_root).expect("row").prefab =
        Some(prefab_ref(guid(PREFAB_GUID), Vec::new()));
    scene.node_mut(placeholder).expect("row").prefab =
        Some(prefab_ref(guid(MISSING_GUID), Vec::new()));
    scene.node_mut(locked_root).expect("row").components = json!({
        "Transform": { "translation": [50.0, 60.0] },
        "UserFields": { "s": { "f": 2 } }
    })
    .as_object()
    .expect("components object")
    .clone();

    let mut world = spawn(&scene, &library);
    world.world_mut().insert_resource(store_for(
        &library,
        &[("prefabs/turret.prefab", guid(PREFAB_GUID))],
    ));

    let locked = entity_of(&world, EntityHandle::Local(1));
    let clean = entity_of(&world, EntityHandle::Local(2));
    let plain_entity = entity_of(&world, EntityHandle::Local(3));
    let placeholder_entity = entity_of(&world, EntityHandle::Local(4));
    let clean_child = child_with_meta(&world, clean, guid(PREFAB_GUID), 2);

    let cases: Vec<(&str, Entity, &str, &str, bool)> = vec![
        (
            "plain node",
            plain_entity,
            "Transform",
            "translation.x",
            false,
        ),
        (
            "instance root default",
            clean,
            "Transform",
            "translation.x",
            false,
        ),
        ("instance root user leaf", clean, "UserFields", "s.f", false),
        (
            "instance root dot schema",
            clean,
            "UserFields",
            "a.b.c",
            true,
        ),
        (
            "instance root missing user field",
            clean,
            "UserFields",
            "s.nope",
            true,
        ),
        (
            "instance root undotted path",
            clean,
            "UserFields",
            "s.f.x",
            true,
        ),
        (
            "degraded baseline component",
            clean,
            "Health",
            "current",
            true,
        ),
        (
            "placeholder root",
            placeholder_entity,
            "Transform",
            "translation.x",
            true,
        ),
        (
            "row-locked root component",
            locked,
            "Transform",
            "translation.x",
            true,
        ),
        (
            "row-locked root user block",
            locked,
            "UserFields",
            "s.f",
            true,
        ),
        ("unlocked root component", locked, "RenderOrder", "z", false),
        (
            "direct internal node",
            clean_child,
            "Transform",
            "translation.x",
            false,
        ),
        (
            "direct internal degraded",
            clean_child,
            "Health",
            "current",
            true,
        ),
        (
            "direct internal dot user leaf",
            clean_child,
            "UserFields",
            "dot.schema.g",
            true,
        ),
        (
            "direct internal valid user leaf",
            clean_child,
            "UserFields",
            "s.f",
            false,
        ),
    ];
    for (name, entity, component, field, expected) in cases {
        assert_eq!(
            world.prefab_field_locked(&registry, entity, component, field),
            expected,
            "{name}: prefab_field_locked({component}, {field})"
        );
    }

    // Collision fixture: the inner child shares source id 2 with the outer
    // "Other" candidate; entity identity keeps it locked.
    let collision_library = collision_library();
    let collision_scene = scene_with_instance(1, guid(PREFAB_GUID), Vec::new());
    let mut collision_world = spawn(&collision_scene, &collision_library);
    collision_world.world_mut().insert_resource(store_for(
        &collision_library,
        &[
            ("prefabs/outer.prefab", guid(PREFAB_GUID)),
            ("prefabs/inner.prefab", guid(INNER_GUID)),
        ],
    ));
    let outer_root = entity_of(&collision_world, EntityHandle::Local(1));
    let other = child_with_meta(&collision_world, outer_root, guid(PREFAB_GUID), 2);
    let nested = child_with_meta(&collision_world, outer_root, guid(PREFAB_GUID), 3);
    let inner_child = child_with_meta(&collision_world, nested, guid(INNER_GUID), 2);
    assert_eq!(
        collision_world
            .world()
            .get::<SceneNodeMeta>(inner_child)
            .map(|meta| meta.source_id),
        Some(2),
        "the inner child collides with outer candidate id 2"
    );
    assert!(is_prefab_node_locked(collision_world.world(), inner_child));
    assert!(collision_world.prefab_field_locked(
        &registry,
        inner_child,
        "Transform",
        "translation.x"
    ));
    assert!(!collision_world.prefab_field_locked(&registry, other, "Transform", "translation.x"));
    assert!(!collision_world.prefab_field_locked(&registry, nested, "Transform", "translation.x"));

    // The gate agrees with the export on a writable leaf.
    let clean_child_handle = handle_of(world.world(), clean_child);
    world
        .set_field(
            &registry,
            clean_child_handle,
            "Transform",
            "translation.x",
            FieldValue::F32(42.0),
        )
        .expect("unlocked internal leaf writes");
    let exported = world.export_scene_file(&registry).expect("export succeeds");
    let overrides = &exported
        .node(2)
        .expect("clean instance row")
        .prefab
        .as_ref()
        .expect("prefab ref")
        .overrides;
    assert_eq!(
        overrides,
        &vec![over(2, "Transform", "translation.x", json!(42.0))]
    );
}

#[test]
fn added_components_are_writable_when_live_and_unknown_or_degraded_stay_locked() {
    let registry = registry();
    let mut degraded = SceneFile::new(SceneKind::Prefab);
    let degraded_root = degraded.add_root("DegradedRoot");
    degraded
        .set_component(degraded_root, "Transform", json!("oops"))
        .expect("degraded root transform");
    let library = Arc::new(library_with(&[
        (guid(PREFAB_GUID), clean_prefab()),
        (guid(INNER_GUID), degraded),
    ]));
    let mut scene = SceneFile::new(SceneKind::Scene);
    let instance = scene.add_root("Instance");
    scene.node_mut(instance).expect("row").prefab = Some(prefab_ref(guid(PREFAB_GUID), Vec::new()));
    let degraded_row = scene.add_root("Degraded");
    scene.node_mut(degraded_row).expect("row").prefab =
        Some(prefab_ref(guid(INNER_GUID), Vec::new()));
    let mut world = spawn(&scene, &library);
    world.world_mut().insert_resource(store_for(
        &library,
        &[
            ("prefabs/clean.prefab", guid(PREFAB_GUID)),
            ("prefabs/degraded.prefab", guid(INNER_GUID)),
        ],
    ));
    let root_handle = EntityHandle::Local(instance);
    let root = entity_of(&world, root_handle);
    let child = child_with_meta(&world, root, guid(PREFAB_GUID), 2);
    let child_handle = handle_of(world.world(), child);

    // Before the component is added: absent from the live entity, still locked.
    assert!(world.prefab_field_locked(&registry, root, "SpriteColor", "r"));
    assert!(world.prefab_field_locked(&registry, child, "SpriteColor", "r"));
    // Unknown component ids stay locked.
    assert!(world.prefab_field_locked(&registry, root, "Nope", "x"));

    world
        .add_component(&registry, root_handle, "SpriteColor")
        .expect("SpriteColor adds on the instance root");
    world
        .add_component(&registry, child_handle, "SpriteColor")
        .expect("SpriteColor adds on the internal node");
    assert!(!world.prefab_field_locked(&registry, root, "SpriteColor", "r"));
    assert!(!world.prefab_field_locked(&registry, child, "SpriteColor", "r"));
    assert!(!world.prefab_field_locked(&registry, child, "SpriteColor", "g"));

    world
        .set_field(
            &registry,
            root_handle,
            "SpriteColor",
            "r",
            FieldValue::U8(7),
        )
        .expect("added root field writes");
    world
        .set_field(
            &registry,
            child_handle,
            "SpriteColor",
            "r",
            FieldValue::U8(9),
        )
        .expect("added internal field writes");

    let exported = world.export_scene_file(&registry).expect("export succeeds");
    let prefab = exported
        .node(1)
        .expect("instance row")
        .prefab
        .as_ref()
        .expect("prefab ref");
    assert!(
        prefab.added_components.iter().any(|entry| {
            entry.node == 1 && entry.component == "SpriteColor" && entry.value["r"] == json!(7)
        }),
        "{:?}",
        prefab.added_components
    );
    assert!(
        prefab.added_components.iter().any(|entry| {
            entry.node == 2 && entry.component == "SpriteColor" && entry.value["r"] == json!(9)
        }),
        "{:?}",
        prefab.added_components
    );

    // A degraded baseline component stays locked on the instance root.
    let degraded_entity = entity_of(&world, EntityHandle::Local(degraded_row));
    assert!(world.prefab_field_locked(&registry, degraded_entity, "Transform", "translation.x"));
}

#[test]
fn apply_overrides_to_prefab_writes_leaves_preserves_unknown_data_and_fails_soft() {
    let mut prefab = SceneFile::new(SceneKind::Prefab);
    prefab
        .extra
        .insert("future_root".to_owned(), json!({ "keep": true }));
    let root = prefab.add_root("Root");
    {
        let row = prefab.node_mut(root).expect("root row");
        row.extra.insert("row_note".to_owned(), json!("root"));
        row.components.insert(
            "Transform".to_owned(),
            json!({
                "translation": [0.0, 0.0],
                "rotation": 0.5,
                "scale": [1.0, 1.0],
                "skew": 0.25
            }),
        );
        row.components
            .insert("Future".to_owned(), json!({ "flag": true }));
    }
    let child = prefab.add_child(root, "Child");
    {
        let row = prefab.node_mut(child).expect("child row");
        row.extra.insert("child_note".to_owned(), json!(7));
        row.components.insert(
            "Transform".to_owned(),
            json!({ "translation": [10.0, 0.0] }),
        );
        row.components.insert(
            "UserFields".to_owned(),
            json!({ "s": { "f": 1, "g": "a" } }),
        );
    }
    let base_text = scene_text(&prefab);
    let leaves = vec![
        leaf(root, "Transform", "translation.x", json!(4.5), json!(0.0)),
        leaf(root, "Transform", "translation.x", json!(6.5), json!(0.0)),
        leaf(
            child,
            "Transform",
            "translation.x",
            json!(22.0),
            json!(10.0),
        ),
        leaf(child, "UserFields", "s.f", json!(7.0), json!(1.0)),
    ];
    let applied = apply_overrides_to_prefab(&base_text, guid(PREFAB_GUID), &leaves, None)
        .expect("apply succeeds");
    assert!(applied.ends_with('\n'), "pretty text plus one newline");
    let parsed = SceneFile::from_json_str(&applied).expect("result parses");
    assert_eq!(
        parsed.extra.get("future_root"),
        Some(&json!({ "keep": true }))
    );
    let root_row = parsed.node(root).expect("root row");
    let child_row = parsed.node(child).expect("child row");
    assert_eq!(root_row.extra.get("row_note"), Some(&json!("root")));
    assert_eq!(child_row.extra.get("child_note"), Some(&json!(7)));
    assert_eq!(
        root_row.components.get("Future"),
        Some(&json!({ "flag": true }))
    );
    assert_eq!(root_row.components["Transform"]["skew"], json!(0.25));
    assert_eq!(
        root_row.components["Transform"]["translation"],
        json!([6.5, 0.0]),
        "the later duplicate key wins"
    );
    assert_eq!(
        child_row.components["Transform"]["translation"],
        json!([22.0, 0.0])
    );
    assert_eq!(child_row.components["UserFields"]["s"]["f"], json!(7.0));
    assert_eq!(child_row.components["UserFields"]["s"]["g"], json!("a"));

    // Resolve the rewritten prefab through a scene instance: live values match.
    let library = library_with(&[(guid(PREFAB_GUID), parsed)]);
    let scene = scene_with_instance(1, guid(PREFAB_GUID), Vec::new());
    let world = spawn(&scene, &library);
    let root_entity = entity_of(&world, EntityHandle::Local(1));
    let child_entity = child_with_meta(&world, root_entity, guid(PREFAB_GUID), 2);
    let root_local = world
        .world()
        .get::<LocalTransform>(root_entity)
        .expect("root transform");
    assert_eq!(root_local.translation.x, 6.5);
    assert_eq!(root_local.translation.y, 0.0);
    let child_local = world
        .world()
        .get::<LocalTransform>(child_entity)
        .expect("child transform");
    assert_eq!(child_local.translation.x, 22.0);
    assert_eq!(
        world
            .world()
            .get::<colina_engine::UserFields>(child_entity)
            .expect("child user fields")
            .entries["s"]["f"],
        UserValue::Number(7.0)
    );

    // Every refusal is an English `Err`, never a panic.
    let scene_file = SceneFile::new(SceneKind::Scene);
    let valid_leaf = [leaf(
        1,
        "Transform",
        "translation.x",
        json!(1.0),
        json!(0.0),
    )];
    let err = apply_overrides_to_prefab(&base_text, guid(PREFAB_GUID), &[], None)
        .expect_err("empty list refuses");
    assert!(err.to_string().contains("no overrides"), "{err}");
    let err = apply_overrides_to_prefab(
        &scene_text(&scene_file),
        guid(PREFAB_GUID),
        &valid_leaf,
        None,
    )
    .expect_err("a scene is not a prefab");
    assert!(err.to_string().contains("not a prefab"), "{err}");
    let err = apply_overrides_to_prefab(
        &base_text,
        guid(PREFAB_GUID),
        &[leaf(
            99,
            "Transform",
            "translation.x",
            json!(1.0),
            json!(0.0),
        )],
        None,
    )
    .expect_err("unknown node refuses");
    assert!(err.to_string().contains("99"), "{err}");
    let err = apply_overrides_to_prefab(
        &base_text,
        guid(PREFAB_GUID),
        &[leaf(
            root,
            "Transform",
            "translation.x",
            json!("bad"),
            json!(0.0),
        )],
        None,
    )
    .expect_err("wrong value type refuses");
    assert!(err.to_string().contains("invalid value"), "{err}");
    let err = apply_overrides_to_prefab("{", guid(PREFAB_GUID), &valid_leaf, None)
        .expect_err("bad JSON refuses");
    assert!(err.to_string().contains("JSON"), "{err}");
}

#[test]
fn entity_prefab_state_covers_root_internal_plain_and_placeholder() {
    let registry = registry();
    let library = Arc::new(library_with(&[(guid(PREFAB_GUID), turret_prefab())]));
    let mut scene = SceneFile::new(SceneKind::Scene);
    let locked_root = scene.add_root("LockedInstance");
    let clean_root = scene.add_root("CleanInstance");
    let plain = scene.add_root("Plain");
    let placeholder = scene.add_root("Placeholder");
    scene.node_mut(locked_root).expect("row").prefab =
        Some(prefab_ref(guid(PREFAB_GUID), Vec::new()));
    scene.node_mut(clean_root).expect("row").prefab =
        Some(prefab_ref(guid(PREFAB_GUID), Vec::new()));
    scene.node_mut(placeholder).expect("row").prefab =
        Some(prefab_ref(guid(MISSING_GUID), Vec::new()));
    scene.node_mut(locked_root).expect("row").components = json!({
        "Transform": { "translation": [50.0, 60.0] },
        "UserFields": { "s": { "f": 2 } }
    })
    .as_object()
    .expect("components object")
    .clone();
    scene
        .set_component(plain, "Transform", json!({ "translation": [0.0, 0.0] }))
        .expect("plain transform");

    let mut world = spawn(&scene, &library);
    world.world_mut().insert_resource(store_for(
        &library,
        &[("prefabs/turret.prefab", guid(PREFAB_GUID))],
    ));

    let clean_root_entity = entity_of(&world, EntityHandle::Local(2));
    let clean_child_entity = child_with_meta(&world, clean_root_entity, guid(PREFAB_GUID), 2);
    let child_handle = handle_of(world.world(), clean_child_entity);
    world
        .set_field(
            &registry,
            EntityHandle::Local(2),
            "Transform",
            "translation.x",
            FieldValue::F32(5.0),
        )
        .expect("root writes");
    world
        .set_field(
            &registry,
            child_handle,
            "Transform",
            "translation.x",
            FieldValue::F32(20.0),
        )
        .expect("child writes");
    world
        .set_user_field(child_handle, "s", "f", UserValue::Number(3.0))
        .expect("child user field writes");

    let prefab_guid = guid(PREFAB_GUID).to_string();
    let state = world
        .entity_prefab_state(&registry, EntityHandle::Local(2))
        .expect("clean root state");
    assert!(!state.internal && state.instance_root && state.overridable);
    assert_eq!(state.prefab_guid.as_deref(), Some(prefab_guid.as_str()));
    assert_eq!(state.prefab_path.as_deref(), Some("prefabs/turret.prefab"));
    assert_eq!(state.prefab_name.as_deref(), Some("turret"));
    let overridden: Vec<(&str, &Value)> = state
        .overridden
        .iter()
        .map(|(key, value)| (key.as_str(), value))
        .collect();
    assert_eq!(overridden, vec![("Transform.translation.x", &json!(0.0))]);
    assert_eq!(
        state.live_overrides,
        vec![
            colina_engine::PrefabOverrideRow {
                node: 1,
                handle: "local:2".to_owned(),
                component: "Transform".to_owned(),
                field: "translation.x".to_owned(),
                value: json!(5.0),
                base: json!(0.0),
            },
            colina_engine::PrefabOverrideRow {
                node: 2,
                handle: child_handle.to_text(),
                component: "Transform".to_owned(),
                field: "translation.x".to_owned(),
                value: json!(20.0),
                base: json!(10.0),
            },
            colina_engine::PrefabOverrideRow {
                node: 2,
                handle: child_handle.to_text(),
                component: "UserFields".to_owned(),
                field: "s.f".to_owned(),
                value: json!(3.0),
                base: json!(1.0),
            },
        ]
    );
    assert_eq!(state.locked_components, vec!["Health".to_owned()]);
    assert_eq!(state.locked_user_fields, vec!["a.b.c".to_owned()]);

    let child_state = world
        .entity_prefab_state(&registry, child_handle)
        .expect("child state");
    assert!(child_state.internal && !child_state.instance_root && child_state.overridable);
    assert_eq!(
        child_state.prefab_guid.as_deref(),
        Some(prefab_guid.as_str())
    );
    assert_eq!(
        child_state.prefab_path.as_deref(),
        Some("prefabs/turret.prefab")
    );
    assert_eq!(child_state.prefab_name.as_deref(), Some("turret"));
    let child_overridden: Vec<(&str, &Value)> = child_state
        .overridden
        .iter()
        .map(|(key, value)| (key.as_str(), value))
        .collect();
    assert_eq!(
        child_overridden,
        vec![
            ("Transform.translation.x", &json!(10.0)),
            ("UserFields.s.f", &json!(1.0)),
        ]
    );
    assert_eq!(child_state.live_overrides, state.live_overrides);
    assert_eq!(child_state.locked_components, vec!["Health".to_owned()]);
    assert_eq!(
        child_state.locked_user_fields,
        vec!["dot.schema.g".to_owned()]
    );

    let locked_state = world
        .entity_prefab_state(&registry, EntityHandle::Local(1))
        .expect("locked root state");
    assert!(locked_state.instance_root && locked_state.overridable);
    assert!(locked_state.overridden.is_empty());
    assert!(locked_state.live_overrides.is_empty());
    assert_eq!(
        locked_state.locked_components,
        vec!["Health".to_owned(), "Transform".to_owned()]
    );
    assert_eq!(
        locked_state.locked_user_fields,
        vec!["a.b.c".to_owned(), "s.f".to_owned()]
    );

    let plain_state = world
        .entity_prefab_state(&registry, EntityHandle::Local(3))
        .expect("plain state");
    assert!(!plain_state.internal && !plain_state.instance_root && plain_state.overridable);
    assert_eq!(plain_state.prefab_guid, None);
    assert_eq!(plain_state.prefab_path, None);
    assert_eq!(plain_state.prefab_name, None);
    assert!(plain_state.overridden.is_empty());
    assert!(plain_state.live_overrides.is_empty());
    assert!(plain_state.locked_components.is_empty());
    assert!(plain_state.locked_user_fields.is_empty());

    let placeholder_state = world
        .entity_prefab_state(&registry, EntityHandle::Local(4))
        .expect("placeholder state");
    assert!(!placeholder_state.internal);
    assert!(placeholder_state.instance_root);
    assert!(!placeholder_state.overridable);
    assert_eq!(
        placeholder_state.prefab_guid.as_deref(),
        Some(guid(MISSING_GUID).to_string().as_str())
    );
    assert_eq!(placeholder_state.prefab_path, None);
    assert_eq!(placeholder_state.prefab_name, None);
    assert!(placeholder_state.overridden.is_empty());
    assert!(placeholder_state.live_overrides.is_empty());
    assert!(placeholder_state.locked_components.is_empty());
    assert!(placeholder_state.locked_user_fields.is_empty());

    let json_state = serde_json::to_value(&state).expect("state serializes as camelCase JSON");
    assert!(json_state.get("instanceRoot").is_some());
    assert!(json_state.get("prefabGuid").is_some());
    assert!(json_state.get("liveOverrides").is_some());
    assert!(json_state.get("lockedComponents").is_some());
    assert!(json_state.get("lockedUserFields").is_some());
    assert!(json_state.get("instance_root").is_none());

    let err = world
        .entity_prefab_state(&registry, EntityHandle::Local(99))
        .expect_err("a missing handle is an error");
    assert!(err.contains("no live entity"), "{err}");
}

#[test]
fn entity_prefab_state_reports_nested_guids_and_converges_after_merge() {
    let registry = registry();
    let library = nested_library();
    let scene = scene_with_instance(1, guid(PREFAB_GUID), Vec::new());
    let mut world = spawn(&scene, &library);
    world.world_mut().insert_resource(store_for(
        &library,
        &[
            ("prefabs/outer.prefab", guid(PREFAB_GUID)),
            ("prefabs/inner.prefab", guid(INNER_GUID)),
        ],
    ));
    let root = entity_of(&world, EntityHandle::Local(1));
    let nested_root = child_with_meta(&world, root, guid(PREFAB_GUID), 2);
    let outer_child = child_with_meta(&world, root, guid(PREFAB_GUID), 3);
    let inner_child = child_with_meta(&world, nested_root, guid(INNER_GUID), 2);
    world
        .set_field(
            &registry,
            EntityHandle::Local(1),
            "Transform",
            "translation.x",
            FieldValue::F32(7.0),
        )
        .expect("outer root writes");

    let outer_guid = guid(PREFAB_GUID).to_string();
    let inner_guid = guid(INNER_GUID).to_string();

    let outer_child_state = world
        .entity_prefab_state(&registry, handle_of(world.world(), outer_child))
        .expect("outer child state");
    assert!(outer_child_state.internal && outer_child_state.overridable);
    assert_eq!(
        outer_child_state.prefab_guid.as_deref(),
        Some(outer_guid.as_str())
    );
    assert_eq!(
        outer_child_state.prefab_path.as_deref(),
        Some("prefabs/outer.prefab")
    );
    assert_eq!(outer_child_state.prefab_name.as_deref(), Some("outer"));
    assert!(outer_child_state.overridden.is_empty());
    assert_eq!(outer_child_state.live_overrides.len(), 1);

    let nested_state = world
        .entity_prefab_state(&registry, handle_of(world.world(), nested_root))
        .expect("nested root state");
    assert!(nested_state.internal && nested_state.overridable);
    assert_eq!(
        nested_state.prefab_guid.as_deref(),
        Some(outer_guid.as_str())
    );
    assert_eq!(nested_state.live_overrides.len(), 1);

    let inner_state = world
        .entity_prefab_state(&registry, handle_of(world.world(), inner_child))
        .expect("inner child state");
    assert!(inner_state.internal);
    assert!(!inner_state.overridable);
    assert_eq!(
        inner_state.prefab_guid.as_deref(),
        Some(inner_guid.as_str())
    );
    assert_eq!(
        inner_state.prefab_path.as_deref(),
        Some("prefabs/inner.prefab")
    );
    assert_eq!(inner_state.prefab_name.as_deref(), Some("inner"));
    assert!(inner_state.overridden.is_empty());
    assert_eq!(
        inner_state.live_overrides.len(),
        1,
        "an internal query still reports every leaf of the whole instance"
    );
    assert!(inner_state.locked_components.is_empty());
    assert!(inner_state.locked_user_fields.is_empty());

    // The authoring world carries the adopted definition after a merge: the
    // root leaf no longer differs from the new baseline and drops out of the
    // state without any second library.
    let author_library = Arc::new(library_with(&[(guid(PREFAB_GUID), clean_prefab())]));
    let clean_scene = scene_with_instance(1, guid(PREFAB_GUID), Vec::new());
    let mut clean_world = spawn(&clean_scene, &author_library);
    clean_world.world_mut().insert_resource(store_for(
        &author_library,
        &[("prefabs/clean.prefab", guid(PREFAB_GUID))],
    ));
    let clean_root = entity_of(&clean_world, EntityHandle::Local(1));
    let clean_child = child_with_meta(&clean_world, clean_root, guid(PREFAB_GUID), 2);
    clean_world
        .set_field(
            &registry,
            EntityHandle::Local(1),
            "Transform",
            "translation.x",
            FieldValue::F32(5.0),
        )
        .expect("root writes");
    clean_world
        .set_field(
            &registry,
            handle_of(clean_world.world(), clean_child),
            "Transform",
            "translation.x",
            FieldValue::F32(20.0),
        )
        .expect("child writes");

    let mut adopted = clean_prefab();
    adopted
        .node_mut(1)
        .expect("prefab root row")
        .components
        .insert("Transform".to_owned(), json!({ "translation": [5.0, 0.0] }));
    let merged_library = Arc::new(library_with(&[(guid(PREFAB_GUID), adopted)]));

    let author_state = clean_world
        .entity_prefab_state(&registry, EntityHandle::Local(1))
        .expect("author state");
    assert_eq!(author_state.live_overrides.len(), 2);
    let report = clean_world.merge_prefab_instances(
        &registry,
        guid(PREFAB_GUID),
        author_library.as_ref(),
        merged_library.as_ref(),
    );
    assert_eq!(report.instances, 1);
    assert!(report.warnings.is_empty(), "{:?}", report.warnings);
    clean_world.world_mut().insert_resource(store_for(
        &merged_library,
        &[("prefabs/clean.prefab", guid(PREFAB_GUID))],
    ));
    let merged_state = clean_world
        .entity_prefab_state(&registry, EntityHandle::Local(1))
        .expect("merged state");
    assert_eq!(merged_state.live_overrides.len(), 1);
    assert_eq!(merged_state.live_overrides[0].node, 2);
    assert_eq!(merged_state.live_overrides[0].field, "translation.x");
    assert_eq!(merged_state.live_overrides[0].value, json!(20.0));
    assert_eq!(merged_state.live_overrides[0].base, json!(10.0));
    assert!(
        merged_state.overridden.is_empty(),
        "the adopted root leaf drops out of the badges after the merge"
    );
}

#[test]
fn node_rows_carry_prefab_markers() {
    let library = nested_library();
    let mut scene = SceneFile::new(SceneKind::Scene);
    let instance = scene.add_root("Instance");
    let plain = scene.add_root("Plain");
    assert_eq!((instance, plain), (1, 2));
    scene.node_mut(instance).expect("instance row").prefab =
        Some(prefab_ref(guid(PREFAB_GUID), Vec::new()));

    let mut world = spawn(&scene, &library);
    world.world_mut().insert_resource(store_for(
        &library,
        &[("prefabs/outer.prefab", guid(PREFAB_GUID))],
    ));
    let runtime = world.spawn_monster(1.0, 2.0);
    let root = entity_of(&world, EntityHandle::Local(1));
    let nested_root = child_with_meta(&world, root, guid(PREFAB_GUID), 2);
    let inner_child = child_with_meta(&world, nested_root, guid(INNER_GUID), 2);
    assert!(world
        .world()
        .get::<SceneNodeMeta>(inner_child)
        .is_some_and(|meta| meta.source_asset == guid(INNER_GUID)));

    let rows: Vec<NodeRow> = inspect::node_rows(world.world());
    let row_of = |name: &str| -> &NodeRow {
        rows.iter()
            .find(|row| row.name.as_deref() == Some(name))
            .unwrap_or_else(|| panic!("row named {name}"))
    };
    let outer_guid = guid(PREFAB_GUID).to_string();
    let inner_guid = guid(INNER_GUID).to_string();

    assert_eq!(
        row_of("Instance").prefab,
        Some(NodePrefab {
            role: NodePrefabRole::Instance,
            guid: outer_guid.clone(),
            instance: None,
        })
    );
    assert_eq!(row_of("Plain").prefab, None);
    assert_eq!(
        row_of("OuterChild").prefab,
        Some(NodePrefab {
            role: NodePrefabRole::Internal,
            guid: outer_guid.clone(),
            instance: None,
        })
    );
    assert_eq!(
        row_of("Nested").prefab,
        Some(NodePrefab {
            role: NodePrefabRole::Internal,
            guid: outer_guid.clone(),
            instance: Some(inner_guid.clone()),
        }),
        "a nested instance root reports the outer prefab in guid and the inner prefab in instance"
    );
    assert_eq!(
        row_of("InnerChild").prefab,
        Some(NodePrefab {
            role: NodePrefabRole::Internal,
            guid: inner_guid.clone(),
            instance: None,
        })
    );
    let runtime_row = rows
        .iter()
        .find(|row| row.handle == handle_of(world.world(), runtime).to_text())
        .expect("runtime row");
    assert_eq!(runtime_row.prefab, None);

    let instance_json = serde_json::to_value(row_of("Instance")).expect("row serializes");
    assert_eq!(instance_json["prefab"]["role"], json!("instance"));
    assert_eq!(instance_json["prefab"]["guid"], json!(outer_guid));
    let internal_json = serde_json::to_value(row_of("InnerChild")).expect("row serializes");
    assert_eq!(internal_json["prefab"]["role"], json!("internal"));
    assert_eq!(internal_json["prefab"]["guid"], json!(inner_guid));
}

#[test]
fn apply_overrides_to_prefab_writes_nested_rows_into_prefab_overrides() {
    let registry = registry();
    let mut inner = SceneFile::new(SceneKind::Prefab);
    let inner_root = inner.add_root("InnerRoot");
    inner
        .set_component(
            inner_root,
            "Transform",
            json!({ "translation": [1.0, 4.0] }),
        )
        .expect("inner root transform");
    let inner_child = inner.add_child(inner_root, "InnerChild");
    inner
        .set_component(
            inner_child,
            "Transform",
            json!({ "translation": [2.0, 0.0] }),
        )
        .expect("inner child transform");
    let mut outer = SceneFile::new(SceneKind::Prefab);
    let outer_root = outer.add_root("OuterRoot");
    outer
        .set_component(
            outer_root,
            "Transform",
            json!({ "translation": [0.0, 0.0] }),
        )
        .expect("outer root transform");
    let nested = outer.add_child(outer_root, "Nested");
    outer.node_mut(nested).expect("nested row").prefab =
        Some(prefab_ref(guid(INNER_GUID), Vec::new()));
    let outer_text = scene_text(&outer);

    let library = Arc::new(library_with(&[
        (guid(INNER_GUID), inner.clone()),
        (guid(PREFAB_GUID), outer),
    ]));
    let scene = scene_with_instance(1, guid(PREFAB_GUID), Vec::new());
    let mut world = spawn(&scene, &library);
    world.world_mut().insert_resource(store_for(
        &library,
        &[
            ("prefabs/outer.prefab", guid(PREFAB_GUID)),
            ("prefabs/inner.prefab", guid(INNER_GUID)),
        ],
    ));
    let root = entity_of(&world, EntityHandle::Local(1));
    let nested_root = child_with_meta(&world, root, guid(PREFAB_GUID), nested);
    let initial = world
        .world()
        .get::<LocalTransform>(nested_root)
        .expect("nested transform");
    assert_eq!((initial.translation.x, initial.translation.y), (1.0, 4.0));

    world
        .set_field(
            &registry,
            handle_of(world.world(), nested_root),
            "Transform",
            "translation.x",
            FieldValue::F32(5.0),
        )
        .expect("nested root leaf writes");
    let leaves = instance_override_leaves(
        world.world(),
        &registry,
        &library,
        root,
        guid(PREFAB_GUID),
        &Map::new(),
    );
    assert_eq!(
        leaves.len(),
        1,
        "one differing leaf on the nested instance row"
    );
    let apply_leaves: Vec<ApplyLeaf> = leaves
        .iter()
        .map(|item| ApplyLeaf {
            node: item.live.node,
            component: item.live.component.clone(),
            field: item.live.field.clone(),
            value: item.live.value.clone(),
            base: item.base.clone(),
        })
        .collect();
    assert_eq!(
        (
            apply_leaves[0].node,
            apply_leaves[0].component.as_str(),
            apply_leaves[0].field.as_str(),
            apply_leaves[0].value.clone(),
            apply_leaves[0].base.clone(),
        ),
        (2, "Transform", "translation.x", json!(5.0), json!(1.0),)
    );

    let applied = apply_overrides_to_prefab(
        &outer_text,
        guid(PREFAB_GUID),
        &apply_leaves,
        Some(&library),
    )
    .expect("nested apply succeeds");
    let parsed = SceneFile::from_json_str(&applied).expect("result parses");
    let nested_row = parsed.node(nested).expect("nested row");
    assert!(
        nested_row.components.is_empty(),
        "the nested row's components stay untouched"
    );
    let nested_ref = nested_row.prefab.as_ref().expect("nested prefab ref");
    assert_eq!(
        nested_ref.overrides,
        vec![over(1, "Transform", "translation.x", json!(5.0))],
        "the override targets the inner prefab's root node id"
    );

    let resolved_library = library_with(&[(guid(INNER_GUID), inner), (guid(PREFAB_GUID), parsed)]);
    let resolved_scene = scene_with_instance(1, guid(PREFAB_GUID), Vec::new());
    let resolved_world = spawn(&resolved_scene, &resolved_library);
    let resolved_root = entity_of(&resolved_world, EntityHandle::Local(1));
    let resolved_nested =
        child_with_meta(&resolved_world, resolved_root, guid(PREFAB_GUID), nested);
    let resolved_local = resolved_world
        .world()
        .get::<LocalTransform>(resolved_nested)
        .expect("resolved nested transform");
    assert_eq!(resolved_local.translation.x, 5.0);
    assert_eq!(
        resolved_local.translation.y, 4.0,
        "the sibling axis keeps the inner prefab's default"
    );
}

#[test]
fn apply_overrides_to_prefab_refuses_a_changed_disk_prefab() {
    let mut disk = SceneFile::new(SceneKind::Prefab);
    let root = disk.add_root("Root");
    disk.set_component(root, "Transform", json!({ "translation": [0.0, 0.0] }))
        .expect("root transform");
    let child = disk.add_child(root, "Child");
    disk.set_component(child, "Transform", json!({ "translation": [10.0, 0.0] }))
        .expect("child transform");
    let leaves = vec![
        leaf(root, "Transform", "translation.x", json!(2.0), json!(0.0)),
        leaf(
            child,
            "Transform",
            "translation.x",
            json!(20.0),
            json!(10.0),
        ),
    ];

    // Renumbered on disk: the child now has id 3.
    let mut renumbered = disk.clone();
    renumbered.next_local_id = 4;
    renumbered.node_mut(child).expect("child row").id = 3;
    let renumbered_text = scene_text(&renumbered);
    let err = apply_overrides_to_prefab(&renumbered_text, guid(PREFAB_GUID), &leaves, None)
        .expect_err("a renumbered disk prefab refuses the leaf");
    assert!(err.to_string().contains("prefab changed on disk"), "{err}");
    assert!(
        err.to_string().contains("node 2"),
        "the missing node id is named: {err}"
    );
    assert_eq!(
        SceneFile::from_json_str(&renumbered_text).expect("input still parses"),
        renumbered,
        "the refused input text stays untouched"
    );

    // Re-defaulted on disk: the root default moved to 0.5.
    let mut redefaulted = disk;
    redefaulted
        .set_component(root, "Transform", json!({ "translation": [0.5, 0.0] }))
        .expect("root transform");
    let redefaulted_text = scene_text(&redefaulted);
    let err = apply_overrides_to_prefab(&redefaulted_text, guid(PREFAB_GUID), &leaves, None)
        .expect_err("a re-defaulted disk prefab refuses the leaf");
    assert!(err.to_string().contains("prefab changed on disk"), "{err}");
    assert_eq!(
        SceneFile::from_json_str(&redefaulted_text).expect("input still parses"),
        redefaulted,
        "the refused text stays byte-identical"
    );
}

#[test]
fn prefab_translation_locked_follows_the_field_gate() {
    let registry = registry();
    let mut degraded = SceneFile::new(SceneKind::Prefab);
    let degraded_root = degraded.add_root("DegradedRoot");
    degraded
        .set_component(degraded_root, "Transform", json!("oops"))
        .expect("degraded root transform");
    let library = Arc::new(library_with(&[
        (guid(PREFAB_GUID), clean_prefab()),
        (guid(INNER_GUID), degraded),
    ]));
    let mut scene = SceneFile::new(SceneKind::Scene);
    let clean = scene.add_root("Clean");
    let row_locked = scene.add_root("RowLocked");
    let degraded_row = scene.add_root("Degraded");
    let plain = scene.add_root("Plain");
    scene.node_mut(clean).expect("row").prefab = Some(prefab_ref(guid(PREFAB_GUID), Vec::new()));
    scene.node_mut(row_locked).expect("row").prefab =
        Some(prefab_ref(guid(PREFAB_GUID), Vec::new()));
    scene.node_mut(degraded_row).expect("row").prefab =
        Some(prefab_ref(guid(INNER_GUID), Vec::new()));
    scene.node_mut(row_locked).expect("row").components = json!({
        "Transform": { "translation": [1.0, 2.0] }
    })
    .as_object()
    .expect("components object")
    .clone();
    let mut world = spawn(&scene, &library);
    world.world_mut().insert_resource(store_for(
        &library,
        &[
            ("prefabs/clean.prefab", guid(PREFAB_GUID)),
            ("prefabs/degraded.prefab", guid(INNER_GUID)),
        ],
    ));
    let clean_entity = entity_of(&world, EntityHandle::Local(clean));
    let locked_entity = entity_of(&world, EntityHandle::Local(row_locked));
    let degraded_entity = entity_of(&world, EntityHandle::Local(degraded_row));
    let plain_entity = entity_of(&world, EntityHandle::Local(plain));
    assert!(!world.prefab_translation_locked(&registry, clean_entity));
    assert!(world.prefab_translation_locked(&registry, locked_entity));
    assert!(world.prefab_translation_locked(&registry, degraded_entity));
    assert!(!world.prefab_translation_locked(&registry, plain_entity));
}
