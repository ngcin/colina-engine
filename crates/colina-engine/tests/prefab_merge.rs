//! Prefab live merge: a prefab definition change updates every live instance
//! in place, preserving overrides, adding and removing nodes, recursing into
//! nested instances, keeping scene-declared children and refusing corrupt
//! input without touching the world.

use std::collections::BTreeMap;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Arc;

use bevy_ecs::prelude::*;
use serde_json::{json, Map, Value};

use colina_engine::component::{ComponentRegistry, FieldValue};
use colina_engine::inspect;
use colina_engine::pick::handle_of;
use colina_engine::scene::{
    prefab_library, PrefabLibrary, PrefabLibraryEntry, PrefabRef, PrefabStore, PropertyOverride,
    RemovedComponent, SceneFile, SceneKind, SceneNode,
};
use colina_engine::{
    entity_hashes, AssetGuid, EngineWorld, EntityHandle, GlobalTransform, LocalTransform,
    OrderSerial, OrderSerialAllocator, SceneNodeMeta, UserFields, UserValue,
};

const PREFAB_GUID: &str = "018f0000-0000-7000-8000-0000000000aa";
const OTHER_GUID: &str = "018f0000-0000-7000-8000-0000000000cc";
const INNER_GUID: &str = "018f0000-0000-7000-8000-0000000000bb";
const VARIANT_GUID: &str = "018f0000-0000-7000-8000-0000000000dd";
const VARIANT2_GUID: &str = "018f0000-0000-7000-8000-0000000000ee";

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

fn library_with(entries: &[(AssetGuid, SceneFile)]) -> PrefabLibrary {
    let mut library = PrefabLibrary::new();
    for (guid, file) in entries {
        library
            .insert(*guid, file.clone())
            .expect("prefab registers");
    }
    library
}

fn scene_text(file: &SceneLine) -> String {
    let mut text = file.0.to_json_string_pretty().expect("scene serializes");
    text.push('\n');
    text
}

struct SceneLine(SceneFile);

fn scene_with_rows(rows: &[SceneNode]) -> SceneLine {
    let mut scene = SceneFile::new(SceneKind::Scene);
    scene.next_local_id = rows.iter().map(|row| row.id).max().unwrap_or(0) + 1;
    scene.nodes = rows.to_vec();
    SceneLine(scene)
}

fn instance_row(
    id: u32,
    order: u32,
    name: &str,
    guid: AssetGuid,
    overrides: Vec<PropertyOverride>,
    components: Map<String, Value>,
) -> SceneNode {
    SceneNode {
        id,
        parent: None,
        order,
        name: name.to_owned(),
        visible: true,
        locked: false,
        components,
        cells: None,
        prefab: Some(prefab_ref(guid, overrides)),
        extra: Map::new(),
    }
}

fn spawn_scene(scene: &SceneLine, library: &PrefabLibrary) -> EngineWorld {
    let mut world = EngineWorld::new();
    world
        .spawn_scene_file(&scene_text(scene), AssetGuid::nil(), library)
        .expect("scene loads");
    world.world_mut().insert_resource(PrefabStore {
        library: Arc::new(library_with(
            library
                .iter()
                .map(|(guid, file)| (guid, file.clone()))
                .collect::<Vec<_>>()
                .as_slice(),
        )),
        paths: BTreeMap::new(),
    });
    world
}

fn entity_of(world: &EngineWorld, handle: EntityHandle) -> Entity {
    colina_engine::pick::resolve_handle(world.world(), handle)
        .unwrap_or_else(|| panic!("handle {} is live", handle.to_text()))
}

fn internal_entity(world: &EngineWorld, root: Entity, source_id: u32) -> Entity {
    let mut stack = vec![root];
    while let Some(entity) = stack.pop() {
        if entity != root {
            if let Some(meta) = world.world().get::<SceneNodeMeta>(entity) {
                if meta.source_id == source_id {
                    return entity;
                }
            }
        }
        if let Some(children) = world.world().get::<Children>(entity) {
            for child in children.iter() {
                stack.push(child);
            }
        }
    }
    panic!("no internal node with source id {source_id}");
}

fn children_of(world: &EngineWorld, parent: Entity) -> Vec<Entity> {
    let mut out: Vec<(u32, u64, Entity)> = world
        .world()
        .get::<Children>(parent)
        .map(|children| {
            children
                .iter()
                .map(|child| {
                    let order = world
                        .world()
                        .get::<SceneNodeMeta>(child)
                        .map(|meta| meta.order)
                        .unwrap_or(u32::MAX);
                    (order, child.to_bits(), child)
                })
                .collect()
        })
        .unwrap_or_default();
    out.sort_unstable();
    out.into_iter().map(|(_, _, entity)| entity).collect()
}

fn local_x(world: &EngineWorld, entity: Entity) -> f32 {
    world
        .world()
        .get::<LocalTransform>(entity)
        .expect("transform")
        .translation
        .x
}

fn local_y(world: &EngineWorld, entity: Entity) -> f32 {
    world
        .world()
        .get::<LocalTransform>(entity)
        .expect("transform")
        .translation
        .y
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
        .get::<UserFields>(entity)?
        .entries
        .get(schema)?
        .get(field)?
    {
        UserValue::Number(value) => Some(*value),
        _ => None,
    }
}

fn hash_map(world: &EngineWorld) -> BTreeMap<String, String> {
    entity_hashes(world.world())
        .expect("world hashes")
        .into_iter()
        .map(|row| (row.handle, row.hash))
        .collect()
}

/// One prefab: root (1) with Transform + UserFields, child (2) with Transform.
fn base_prefab(root_x: f32, root_scale: f32, child_x: f32, user_f: f64) -> SceneFile {
    let mut prefab = SceneFile::new(SceneKind::Prefab);
    let root = prefab.add_root("Turret");
    prefab
        .set_component(
            root,
            "Transform",
            json!({ "translation": [root_x, 0.0], "rotation": 0.5, "scale": [root_scale, 1.0] }),
        )
        .expect("root transform");
    prefab
        .set_component(root, "UserFields", json!({ "s": { "f": user_f } }))
        .expect("root user fields");
    let child = prefab.add_child(root, "Barrel");
    prefab
        .set_component(child, "Transform", json!({ "translation": [child_x, 0.0] }))
        .expect("child transform");
    prefab
}

fn other_prefab() -> SceneFile {
    let mut prefab = SceneFile::new(SceneKind::Prefab);
    let root = prefab.add_root("OtherRoot");
    prefab
        .set_component(root, "Transform", json!({ "translation": [100.0, 0.0] }))
        .expect("other root transform");
    let child = prefab.add_child(root, "OtherChild");
    prefab
        .set_component(child, "Transform", json!({ "translation": [200.0, 0.0] }))
        .expect("other child transform");
    prefab
}

fn variant_prefab(name: &str, base: AssetGuid, overrides: Vec<PropertyOverride>) -> SceneFile {
    let mut file = SceneFile::new(SceneKind::Prefab);
    let root = file.add_root(name);
    file.node_mut(root).expect("root row").prefab = Some(prefab_ref(base, overrides));
    file
}

#[test]
fn merge_updates_variant_instances_when_the_base_prefab_changes() {
    let variant1 = variant_prefab(
        "Variant",
        guid(PREFAB_GUID),
        vec![over(1, "Transform", "translation.x", json!(7.0))],
    );
    let variant2 = variant_prefab(
        "VariantOfVariant",
        guid(VARIANT_GUID),
        vec![over(1, "Transform", "rotation", json!(0.75))],
    );
    let old_lib = library_with(&[
        (guid(PREFAB_GUID), base_prefab(0.0, 1.0, 10.0, 1.0)),
        (guid(VARIANT_GUID), variant1.clone()),
        (guid(VARIANT2_GUID), variant2.clone()),
        (guid(OTHER_GUID), other_prefab()),
    ]);
    let new_lib = library_with(&[
        (guid(PREFAB_GUID), base_prefab(5.0, 2.0, 30.0, 2.0)),
        (guid(VARIANT_GUID), variant1),
        (guid(VARIANT2_GUID), variant2),
        (guid(OTHER_GUID), other_prefab()),
    ]);
    let scene = scene_with_rows(&[
        instance_row(
            1,
            0,
            "VariantInstance",
            guid(VARIANT_GUID),
            Vec::new(),
            Map::new(),
        ),
        instance_row(
            2,
            1,
            "Variant2Instance",
            guid(VARIANT2_GUID),
            Vec::new(),
            Map::new(),
        ),
        instance_row(3, 2, "Other", guid(OTHER_GUID), Vec::new(), Map::new()),
    ]);
    let mut world = spawn_scene(&scene, &old_lib);
    let variant_root = entity_of(&world, EntityHandle::Local(1));
    let variant_child = internal_entity(&world, variant_root, 2);
    let variant2_root = entity_of(&world, EntityHandle::Local(2));
    let variant2_child = internal_entity(&world, variant2_root, 2);
    let other_root = entity_of(&world, EntityHandle::Local(3));
    let other_child = internal_entity(&world, other_root, 2);
    assert_eq!(local_x(&world, variant_root), 7.0);
    assert_eq!(rotation(&world, variant2_root), 0.75);
    let other_hashes: Vec<String> = [other_root, other_child]
        .iter()
        .map(|entity| {
            hash_map(&world)
                .get(&handle_of(world.world(), *entity).to_text())
                .cloned()
                .expect("other hash")
        })
        .collect();

    let report = world.merge_prefab_instances(&registry(), guid(PREFAB_GUID), &old_lib, &new_lib);
    assert_eq!(
        report.instances, 2,
        "one variant instance and one chained variant"
    );
    assert!(report.warnings.is_empty(), "{:?}", report.warnings);
    // The variant root override survives; the unoverridden base fields follow.
    assert_eq!(local_x(&world, variant_root), 7.0);
    assert_eq!(scale_x(&world, variant_root), 2.0);
    assert_eq!(local_x(&world, variant_child), 30.0);
    assert_eq!(user_number(&world, variant_root, "s", "f"), Some(2.0));
    // A variant of the variant follows the same base change two levels down.
    assert_eq!(local_x(&world, variant2_root), 7.0);
    assert_eq!(rotation(&world, variant2_root), 0.75);
    assert_eq!(scale_x(&world, variant2_root), 2.0);
    assert_eq!(local_x(&world, variant2_child), 30.0);
    let after: Vec<String> = [other_root, other_child]
        .iter()
        .map(|entity| {
            hash_map(&world)
                .get(&handle_of(world.world(), *entity).to_text())
                .cloned()
                .expect("other hash")
        })
        .collect();
    assert_eq!(
        after, other_hashes,
        "the unrelated instance is byte-for-byte unchanged"
    );
}

#[test]
fn merge_updates_leaf_defaults_and_preserves_overrides_in_place() {
    let old_lib = library_with(&[
        (guid(PREFAB_GUID), base_prefab(0.0, 1.0, 10.0, 1.0)),
        (guid(OTHER_GUID), other_prefab()),
    ]);
    let new_lib = library_with(&[
        (guid(PREFAB_GUID), base_prefab(5.0, 2.0, 10.0, 2.0)),
        (guid(OTHER_GUID), other_prefab()),
    ]);
    let scene = scene_with_rows(&[
        instance_row(1, 0, "Clean", guid(PREFAB_GUID), Vec::new(), Map::new()),
        instance_row(
            2,
            1,
            "Overridden",
            guid(PREFAB_GUID),
            vec![
                over(1, "Transform", "translation.x", json!(30.0)),
                over(1, "UserFields", "s.f", json!(9.0)),
                over(2, "Transform", "translation.x", json!(20.0)),
            ],
            Map::new(),
        ),
        instance_row(3, 2, "Untouched", guid(OTHER_GUID), Vec::new(), Map::new()),
    ]);
    let mut world = spawn_scene(&scene, &old_lib);
    let clean_root = entity_of(&world, EntityHandle::Local(1));
    let clean_child = internal_entity(&world, clean_root, 2);
    let over_root = entity_of(&world, EntityHandle::Local(2));
    let over_child = internal_entity(&world, over_root, 2);
    let other_root = entity_of(&world, EntityHandle::Local(3));
    let other_child = internal_entity(&world, other_root, 2);
    let other_handles = [
        handle_of(world.world(), other_root).to_text(),
        handle_of(world.world(), other_child).to_text(),
    ];
    let before = hash_map(&world);
    let clean_ids = (clean_root, clean_child);
    let over_ids = (over_root, over_child);

    let report = world.merge_prefab_instances(&registry(), guid(PREFAB_GUID), &old_lib, &new_lib);
    assert_eq!(report.instances, 2);
    assert!(report.warnings.is_empty(), "{:?}", report.warnings);

    // Matched nodes update in place: same live entities, new defaults.
    assert_eq!((clean_root, clean_child), clean_ids);
    assert_eq!((over_root, over_child), over_ids);
    assert_eq!(local_x(&world, clean_root), 5.0);
    assert_eq!(scale_x(&world, clean_root), 2.0);
    assert_eq!(rotation(&world, clean_root), 0.5);
    assert_eq!(local_x(&world, clean_child), 10.0);
    assert_eq!(user_number(&world, clean_root, "s", "f"), Some(2.0));

    // Overrides survive while unoverridden leaves take the new defaults.
    assert_eq!(local_x(&world, over_root), 30.0);
    assert_eq!(local_y(&world, over_root), 0.0);
    assert_eq!(scale_x(&world, over_root), 2.0);
    assert_eq!(rotation(&world, over_root), 0.5);
    assert_eq!(user_number(&world, over_root, "s", "f"), Some(9.0));
    assert_eq!(local_x(&world, over_child), 20.0);
    assert_eq!(local_y(&world, over_child), 0.0);

    // The untouched instance is byte-for-byte unchanged.
    let after = hash_map(&world);
    for handle in &other_handles {
        assert_eq!(before.get(handle), after.get(handle), "{handle} moved");
    }

    // Export against the new library keeps only the real overrides and
    // reloading the exported scene matches the merged live world.
    let merged_store = PrefabStore {
        library: Arc::new(new_lib),
        paths: BTreeMap::new(),
    };
    world.world_mut().insert_resource(merged_store.clone());
    let exported = world
        .export_scene_file(&registry())
        .expect("export succeeds");
    let clean_export = exported.node(1).expect("clean row");
    assert!(clean_export
        .prefab
        .as_ref()
        .expect("prefab ref")
        .overrides
        .is_empty());
    let over_export = exported.node(2).expect("overridden row");
    let overrides = &over_export.prefab.as_ref().expect("prefab ref").overrides;
    let keys: Vec<(u32, &str, &str)> = overrides
        .iter()
        .map(|item| (item.node, item.component.as_str(), item.field.as_str()))
        .collect();
    assert_eq!(
        keys,
        vec![
            (1, "Transform", "translation.x"),
            (1, "UserFields", "s.f"),
            (2, "Transform", "translation.x"),
        ]
    );
    let mut reloaded_world = EngineWorld::new();
    reloaded_world
        .spawn_scene_document(exported, AssetGuid::nil(), &merged_store.library)
        .expect("merged export reloads");
    let reload_clean = entity_of(&reloaded_world, EntityHandle::Local(1));
    let reload_over = entity_of(&reloaded_world, EntityHandle::Local(2));
    assert_eq!(
        local_x(&reloaded_world, reload_clean),
        local_x(&world, clean_root)
    );
    assert_eq!(
        scale_x(&reloaded_world, reload_clean),
        scale_x(&world, clean_root)
    );
    assert_eq!(
        local_x(&reloaded_world, reload_over),
        local_x(&world, over_root)
    );
    assert_eq!(
        scale_x(&reloaded_world, reload_over),
        scale_x(&world, over_root)
    );
    assert_eq!(
        user_number(&reloaded_world, reload_over, "s", "f"),
        user_number(&world, over_root, "s", "f")
    );
    let reload_over_child = internal_entity(&reloaded_world, reload_over, 2);
    assert_eq!(
        local_x(&reloaded_world, reload_over_child),
        local_x(&world, over_child)
    );
}

#[test]
fn merge_adds_and_removes_nodes_and_keeps_scene_children() {
    let mut old_prefab = base_prefab(0.0, 1.0, 10.0, 1.0);
    let old_removed = old_prefab.add_child(1, "Removed");
    old_prefab
        .set_component(
            old_removed,
            "Transform",
            json!({ "translation": [50.0, 0.0] }),
        )
        .expect("removed transform");

    let mut new_prefab = base_prefab(0.0, 1.0, 10.0, 1.0);
    new_prefab.next_local_id = 10;
    let added = new_prefab.add_child(1, "Scope");
    new_prefab
        .set_component(added, "Transform", json!({ "translation": [7.0, 4.0] }))
        .expect("scope transform");
    let tip = new_prefab.add_child(2, "Tip");
    new_prefab
        .set_component(tip, "Transform", json!({ "translation": [3.0, 0.0] }))
        .expect("tip transform");

    let old_lib = library_with(&[
        (guid(PREFAB_GUID), old_prefab),
        (guid(OTHER_GUID), other_prefab()),
    ]);
    let new_lib = library_with(&[
        (guid(PREFAB_GUID), new_prefab),
        (guid(OTHER_GUID), other_prefab()),
    ]);
    let mut scene_child = SceneNode {
        id: 9,
        parent: Some(1),
        order: 1,
        name: "SceneChild".to_owned(),
        visible: true,
        locked: false,
        components: json!({ "Transform": { "translation": [9.0, 9.0] } })
            .as_object()
            .expect("components")
            .clone(),
        cells: None,
        prefab: None,
        extra: Map::new(),
    };
    scene_child.id = 9;
    let scene = scene_with_rows(&[
        instance_row(1, 0, "Instance", guid(PREFAB_GUID), Vec::new(), Map::new()),
        scene_child,
        instance_row(2, 1, "Untouched", guid(OTHER_GUID), Vec::new(), Map::new()),
    ]);
    let mut world = spawn_scene(&scene, &old_lib);
    let root = entity_of(&world, EntityHandle::Local(1));
    let barrel = internal_entity(&world, root, 2);
    let removed_entity = internal_entity(&world, root, 3);
    let scene_child_entity = entity_of(&world, EntityHandle::Local(9));
    let other_root = entity_of(&world, EntityHandle::Local(2));
    let other_child = internal_entity(&world, other_root, 2);
    let other_handles = [
        handle_of(world.world(), other_root).to_text(),
        handle_of(world.world(), other_child).to_text(),
    ];
    let before = hash_map(&world);

    let report = world.merge_prefab_instances(&registry(), guid(PREFAB_GUID), &old_lib, &new_lib);
    assert_eq!(report.instances, 1);
    assert!(report.warnings.is_empty(), "{:?}", report.warnings);
    assert!(
        world.world().get_entity(removed_entity).is_err(),
        "removed node despawned"
    );
    assert_eq!(
        internal_entity(&world, root, 2),
        barrel,
        "matched node kept in place"
    );

    let names: Vec<(String, Option<u32>)> = children_of(&world, root)
        .into_iter()
        .map(|child| {
            let meta = world.world().get::<SceneNodeMeta>(child).expect("meta");
            (meta.name.clone(), meta.instance_of.map(|_| meta.source_id))
        })
        .collect();
    assert!(
        names.iter().any(|(name, _)| name == "Scope"),
        "added root child present: {names:?}"
    );
    assert!(
        names.iter().any(|(name, _)| name == "SceneChild"),
        "scene-declared child stays: {names:?}"
    );
    let scope = children_of(&world, root)
        .into_iter()
        .find(|child| {
            world
                .world()
                .get::<SceneNodeMeta>(*child)
                .is_some_and(|meta| meta.name == "Scope")
        })
        .expect("scope entity");
    assert_eq!(local_x(&world, scope), 7.0);
    assert_eq!(local_y(&world, scope), 4.0);
    let tip = children_of(&world, barrel)
        .into_iter()
        .find(|child| {
            world
                .world()
                .get::<SceneNodeMeta>(*child)
                .is_some_and(|meta| meta.name == "Tip")
        })
        .expect("tip entity");
    assert_eq!(local_x(&world, tip), 3.0);
    assert_eq!(
        world.world().get::<ChildOf>(tip).map(ChildOf::parent),
        Some(barrel)
    );
    // Scene-owned child entity and values are untouched.
    assert_eq!(
        entity_of(&world, EntityHandle::Local(9)),
        scene_child_entity
    );
    assert_eq!(local_x(&world, scene_child_entity), 9.0);
    assert_eq!(local_y(&world, scene_child_entity), 9.0);
    assert_eq!(
        world
            .world()
            .get::<ChildOf>(scene_child_entity)
            .map(ChildOf::parent),
        Some(root)
    );

    let after = hash_map(&world);
    for handle in &other_handles {
        assert_eq!(before.get(handle), after.get(handle), "{handle} moved");
    }
}

#[test]
fn merge_promotes_scene_children_of_a_removed_node_to_the_instance_root() {
    let old_prefab = base_prefab(0.0, 1.0, 10.0, 1.0);
    let mut new_prefab = base_prefab(0.0, 1.0, 10.0, 1.0);
    // Remove child id 2 by keeping only the root.
    let root = new_prefab
        .nodes
        .iter()
        .find(|node| node.id == 1)
        .expect("root")
        .id;
    new_prefab.nodes.retain(|node| node.id == root);
    let old_lib = library_with(&[(guid(PREFAB_GUID), old_prefab)]);
    let new_lib = library_with(&[(guid(PREFAB_GUID), new_prefab)]);
    let scene = scene_with_rows(&[
        instance_row(1, 0, "Instance", guid(PREFAB_GUID), Vec::new(), Map::new()),
        SceneNode {
            id: 2,
            parent: None,
            order: 1,
            name: "SceneChild".to_owned(),
            visible: true,
            locked: false,
            components: Map::new(),
            cells: None,
            prefab: None,
            extra: Map::new(),
        },
    ]);
    let mut world = spawn_scene(&scene, &old_lib);
    let root = entity_of(&world, EntityHandle::Local(1));
    let barrel = internal_entity(&world, root, 2);
    let scene_child = entity_of(&world, EntityHandle::Local(2));
    // Simulate a scene-declared row parented under the prefab-internal node.
    world
        .world_mut()
        .entity_mut(scene_child)
        .insert(ChildOf(barrel));

    let report = world.merge_prefab_instances(&registry(), guid(PREFAB_GUID), &old_lib, &new_lib);
    assert_eq!(report.instances, 1);
    assert!(
        world.world().get_entity(barrel).is_err(),
        "the removed prefab node is despawned"
    );
    assert!(
        world.world().get_entity(scene_child).is_ok(),
        "the scene child survives"
    );
    assert_eq!(
        world
            .world()
            .get::<ChildOf>(scene_child)
            .map(ChildOf::parent),
        Some(root),
        "the scene child moves up to the instance root"
    );
}

#[test]
fn merge_updates_nested_instances_when_the_inner_prefab_changes() {
    let inner_old = {
        let mut inner = SceneFile::new(SceneKind::Prefab);
        let root = inner.add_root("InnerRoot");
        inner
            .set_component(root, "Transform", json!({ "translation": [1.0, 0.0] }))
            .expect("inner root");
        let child = inner.add_child(root, "InnerChild");
        inner
            .set_component(child, "Transform", json!({ "translation": [2.0, 0.0] }))
            .expect("inner child");
        inner
    };
    let inner_new = {
        let mut inner = SceneFile::new(SceneKind::Prefab);
        let root = inner.add_root("InnerRoot");
        inner
            .set_component(root, "Transform", json!({ "translation": [5.0, 0.0] }))
            .expect("inner root");
        let child = inner.add_child(root, "InnerChild");
        inner
            .set_component(child, "Transform", json!({ "translation": [8.0, 0.0] }))
            .expect("inner child");
        inner
    };
    let outer = {
        let mut outer = SceneFile::new(SceneKind::Prefab);
        let root = outer.add_root("OuterRoot");
        outer
            .set_component(root, "Transform", json!({ "translation": [0.0, 0.0] }))
            .expect("outer root");
        let nested = outer.add_child(root, "Nested");
        outer.node_mut(nested).expect("nested row").prefab =
            Some(prefab_ref(guid(INNER_GUID), Vec::new()));
        let other = outer.add_child(root, "Other");
        outer
            .set_component(other, "Transform", json!({ "translation": [3.0, 0.0] }))
            .expect("outer child");
        outer
    };
    let old_lib = library_with(&[
        (guid(INNER_GUID), inner_old),
        (guid(PREFAB_GUID), outer.clone()),
    ]);
    let new_lib = library_with(&[(guid(INNER_GUID), inner_new), (guid(PREFAB_GUID), outer)]);
    let scene = scene_with_rows(&[instance_row(
        1,
        0,
        "OuterInstance",
        guid(PREFAB_GUID),
        Vec::new(),
        Map::new(),
    )]);
    let mut world = spawn_scene(&scene, &old_lib);
    let root = entity_of(&world, EntityHandle::Local(1));
    let nested_root = internal_entity(&world, root, 2);
    let inner_child = internal_entity(&world, nested_root, 2);
    let outer_child = internal_entity(&world, root, 3);
    // An edit on the inner child is an override and stays.
    world
        .set_field(
            &registry(),
            handle_of(world.world(), inner_child),
            "Transform",
            "translation.x",
            FieldValue::F32(20.0),
        )
        .expect("inner edit");
    let outer_child_hash = hash_map(&world)
        .get(&handle_of(world.world(), outer_child).to_text())
        .cloned()
        .expect("outer child hash");

    let report = world.merge_prefab_instances(&registry(), guid(INNER_GUID), &old_lib, &new_lib);
    assert_eq!(report.instances, 1);
    assert!(report.warnings.is_empty(), "{:?}", report.warnings);
    assert_eq!(internal_entity(&world, root, 2), nested_root);
    assert_eq!(local_x(&world, nested_root), 5.0);
    assert_eq!(local_x(&world, inner_child), 20.0, "override survives");
    assert_eq!(local_y(&world, inner_child), 0.0);
    assert_eq!(local_x(&world, outer_child), 3.0);
    assert_eq!(
        hash_map(&world).get(&handle_of(world.world(), outer_child).to_text()),
        Some(&outer_child_hash),
        "the unrelated outer child is unchanged"
    );
}

#[test]
fn merge_rebuilds_live_instances_when_the_old_definition_is_missing() {
    let old_lib = library_with(&[(guid(PREFAB_GUID), base_prefab(0.0, 1.0, 10.0, 1.0))]);
    let new_lib = library_with(&[(guid(PREFAB_GUID), base_prefab(5.0, 2.0, 10.0, 2.0))]);
    let scene = scene_with_rows(&[instance_row(
        1,
        0,
        "Instance",
        guid(PREFAB_GUID),
        Vec::new(),
        Map::new(),
    )]);
    let mut world = spawn_scene(&scene, &old_lib);
    let before = hash_map(&world);

    let missing_new = world.merge_prefab_instances(
        &registry(),
        guid(PREFAB_GUID),
        &old_lib,
        &PrefabLibrary::new(),
    );
    assert_eq!(missing_new.instances, 0);
    assert!(missing_new.warnings.is_empty());
    assert_eq!(hash_map(&world), before);
    assert_eq!(
        local_x(&world, entity_of(&world, EntityHandle::Local(1))),
        0.0
    );

    // A broken prefab text never enters a library; merging its empty result
    // leaves the world zero-diff.
    let (broken_library, statuses) = prefab_library(&[PrefabLibraryEntry {
        path: "prefabs/turret.prefab".to_owned(),
        guid: guid(PREFAB_GUID),
        text: "{ not json".to_owned(),
    }]);
    assert!(broken_library.is_empty());
    assert_eq!(statuses.len(), 1);
    assert!(!statuses[0].ok);
    let broken =
        world.merge_prefab_instances(&registry(), guid(PREFAB_GUID), &old_lib, &broken_library);
    assert_eq!(broken.instances, 0);
    assert!(broken.warnings.is_empty());
    assert_eq!(hash_map(&world), before);

    // A definition that returns to the library rebuilds live instances from
    // the declaring row on top of the new defaults, matching a scene reopen.
    let root = entity_of(&world, EntityHandle::Local(1));
    let missing_old = world.merge_prefab_instances(
        &registry(),
        guid(PREFAB_GUID),
        &PrefabLibrary::new(),
        &new_lib,
    );
    assert_eq!(missing_old.instances, 1, "{missing_old:?}");
    assert!(missing_old.warnings.is_empty(), "{missing_old:?}");
    assert_eq!(local_x(&world, root), 5.0);
    assert_eq!(scale_x(&world, root), 2.0);
    assert_eq!(rotation(&world, root), 0.5);
    assert_eq!(user_number(&world, root, "s", "f"), Some(2.0));
    let barrel = internal_entity(&world, root, 2);
    assert_eq!(local_x(&world, barrel), 10.0);
}

#[test]
fn merge_keeps_scene_row_locked_root_components() {
    let old_lib = library_with(&[(guid(PREFAB_GUID), base_prefab(0.0, 1.0, 10.0, 1.0))]);
    let new_lib = library_with(&[(guid(PREFAB_GUID), base_prefab(5.0, 2.0, 10.0, 2.0))]);
    let mut row = instance_row(1, 0, "Instance", guid(PREFAB_GUID), Vec::new(), Map::new());
    row.components = json!({
        "Transform": { "translation": [100.0, 200.0] }
    })
    .as_object()
    .expect("components")
    .clone();
    let scene = scene_with_rows(&[row]);
    let mut world = spawn_scene(&scene, &old_lib);
    let root = entity_of(&world, EntityHandle::Local(1));
    let report = world.merge_prefab_instances(&registry(), guid(PREFAB_GUID), &old_lib, &new_lib);
    assert_eq!(report.instances, 1);
    assert_eq!(local_x(&world, root), 100.0, "scene row base stays");
    assert_eq!(local_y(&world, root), 200.0);
    assert_eq!(
        scale_x(&world, root),
        2.0,
        "unlocked scale follows the prefab"
    );
    let rows = inspect::node_rows(world.world());
    assert!(rows.iter().any(|row| row.handle == "local:1"));
}

fn plain_instance_row(
    id: u32,
    order: u32,
    name: &str,
    guid: AssetGuid,
    overrides: Vec<PropertyOverride>,
) -> SceneNode {
    SceneNode {
        id,
        parent: None,
        order,
        name: name.to_owned(),
        visible: true,
        locked: false,
        components: Map::new(),
        cells: None,
        prefab: Some(PrefabRef {
            guid,
            overrides,
            added_components: Vec::new(),
            removed_components: Vec::new(),
            added_nodes: Vec::new(),
            extra: Map::new(),
        }),
        extra: Map::new(),
    }
}

fn plain_transform_row(
    id: u32,
    parent: Option<u32>,
    order: u32,
    name: &str,
    transform: Value,
) -> SceneNode {
    SceneNode {
        id,
        parent,
        order,
        name: name.to_owned(),
        visible: true,
        locked: false,
        components: json!({ "Transform": transform })
            .as_object()
            .expect("components")
            .clone(),
        cells: None,
        prefab: None,
        extra: Map::new(),
    }
}

fn library_copy(library: &PrefabLibrary) -> PrefabLibrary {
    library_with(
        &library
            .iter()
            .map(|(guid, file)| (guid, file.clone()))
            .collect::<Vec<_>>(),
    )
}

fn store_of(library: &PrefabLibrary) -> PrefabStore {
    PrefabStore {
        library: Arc::new(library_copy(library)),
        paths: BTreeMap::new(),
    }
}

fn named_child(world: &EngineWorld, parent: Entity, name: &str) -> Option<Entity> {
    world
        .world()
        .get::<Children>(parent)
        .map(|children| children.iter().collect::<Vec<_>>())
        .unwrap_or_default()
        .into_iter()
        .find(|child| {
            world
                .world()
                .get::<SceneNodeMeta>(*child)
                .is_some_and(|meta| meta.name == name)
        })
}

fn meta_of(world: &EngineWorld, entity: Entity) -> SceneNodeMeta {
    world
        .world()
        .get::<SceneNodeMeta>(entity)
        .cloned()
        .unwrap_or_else(|| panic!("entity has meta"))
}

fn parent_of(world: &EngineWorld, entity: Entity) -> Option<Entity> {
    world.world().get::<ChildOf>(entity).map(ChildOf::parent)
}

fn global_translation(world: &EngineWorld, entity: Entity) -> [f32; 2] {
    let affine = world
        .world()
        .get::<GlobalTransform>(entity)
        .expect("global transform")
        .affine();
    [affine.translation.x, affine.translation.y]
}

fn display_children(world: &EngineWorld, parent: Entity) -> Vec<String> {
    let parent_handle = handle_of(world.world(), parent).to_text();
    inspect::node_rows(world.world())
        .into_iter()
        .filter_map(|row| {
            let parent = row.parent.as_deref()?;
            if parent == parent_handle {
                Some(row.name.clone().unwrap_or_default())
            } else {
                None
            }
        })
        .collect()
}

/// One prefab: root (1) with Transform, child (2) "Barrel" with Transform,
/// grandchild (3) "X" with Transform.
fn deep_prefab(root_x: f32, barrel_x: f32, x_x: f32) -> SceneFile {
    let mut prefab = SceneFile::new(SceneKind::Prefab);
    let root = prefab.add_root("Turret");
    prefab
        .set_component(root, "Transform", json!({ "translation": [root_x, 0.0] }))
        .expect("root transform");
    let barrel = prefab.add_child(root, "Barrel");
    prefab
        .set_component(
            barrel,
            "Transform",
            json!({ "translation": [barrel_x, 0.0] }),
        )
        .expect("barrel transform");
    let x = prefab.add_child(barrel, "X");
    prefab
        .set_component(x, "Transform", json!({ "translation": [x_x, 0.0] }))
        .expect("x transform");
    prefab
}

fn component_value(
    world: &EngineWorld,
    entity: Entity,
    component: &str,
    field: &str,
) -> Option<f64> {
    let handle = handle_of(world.world(), entity);
    inspect::entity_components(world.world(), &registry(), handle)?
        .into_iter()
        .find(|values| values.id == component)?
        .fields
        .get(field)?
        .as_ref()
        .map(|value| match value {
            colina_engine::FieldValue::F32(number) => *number as f64,
            colina_engine::FieldValue::F64(number) => *number,
            _ => f64::NAN,
        })
}

fn user_fields_prefab(user_block: Value) -> SceneFile {
    let mut prefab = SceneFile::new(SceneKind::Prefab);
    let root = prefab.add_root("Turret");
    prefab
        .set_component(root, "Transform", json!({ "translation": [0.0, 0.0] }))
        .expect("root transform");
    prefab
        .set_component(root, "UserFields", user_block)
        .expect("root user fields");
    prefab
}

fn plain_scene_with_rows(rows: &[SceneNode]) -> SceneFile {
    let mut scene = SceneFile::new(SceneKind::Scene);
    scene.next_local_id = rows.iter().map(|row| row.id).max().unwrap_or(0) + 1;
    scene.nodes = rows.to_vec();
    scene
}

fn spawn_world(scene: &SceneFile, library: &PrefabLibrary) -> EngineWorld {
    let mut world = EngineWorld::new();
    let mut text = scene.to_json_string_pretty().expect("scene serializes");
    text.push('\n');
    world
        .spawn_scene_file(&text, AssetGuid::nil(), library)
        .expect("scene loads");
    world.world_mut().insert_resource(PrefabStore {
        library: Arc::new(library_with(
            library
                .iter()
                .map(|(guid, file)| (guid, file.clone()))
                .collect::<Vec<_>>()
                .as_slice(),
        )),
        paths: BTreeMap::new(),
    });
    world
}

fn internal_entity_of_asset(
    world: &EngineWorld,
    root: Entity,
    source_id: u32,
    asset: AssetGuid,
) -> Entity {
    let mut stack = vec![root];
    while let Some(entity) = stack.pop() {
        if entity != root {
            if let Some(meta) = world.world().get::<SceneNodeMeta>(entity) {
                if meta.source_id == source_id
                    && (asset == AssetGuid::nil() || meta.source_asset == asset)
                {
                    return entity;
                }
            }
        }
        if let Some(children) = world.world().get::<Children>(entity) {
            for child in children.iter() {
                stack.push(child);
            }
        }
    }
    panic!("no internal node with source id {source_id}");
}

// ---------------------------------------------------------------------------
// Reparenting and node structure
// ---------------------------------------------------------------------------

#[test]
fn merge_keeps_a_matched_child_moved_out_of_a_removed_parent() {
    let old_prefab = deep_prefab(0.0, 10.0, 1.0);
    // old: 1 > 2 (Barrel) > 3 (X)
    let mut new_prefab = deep_prefab(0.0, 10.0, 1.0);
    // new: 1 > 3 (X); Barrel (2) removed, X re-parented to the root.
    new_prefab.nodes.retain(|node| node.id != 2);
    let x_row = new_prefab
        .nodes
        .iter_mut()
        .find(|node| node.id == 3)
        .expect("x row");
    x_row.parent = Some(1);
    x_row.order = 1;

    let old_lib = library_with(&[(guid(PREFAB_GUID), old_prefab)]);
    let new_lib = library_with(&[(guid(PREFAB_GUID), new_prefab)]);
    let scene = scene_with_rows(&[plain_instance_row(
        1,
        0,
        "Inst",
        guid(PREFAB_GUID),
        Vec::new(),
    )]);
    let mut world = spawn_scene(&scene, &old_lib);
    let root = entity_of(&world, EntityHandle::Local(1));
    let barrel = named_child(&world, root, "Barrel").expect("barrel live");
    let x_before = named_child(&world, barrel, "X").expect("x live under barrel");

    let report = world.merge_prefab_instances(&registry(), guid(PREFAB_GUID), &old_lib, &new_lib);

    assert!(
        world.world().get_entity(barrel).is_err(),
        "Barrel is removed by the new prefab and must be despawned"
    );
    assert!(
        world.world().get_entity(x_before).is_ok(),
        "X is matched by the new prefab (node 3) and must survive the merge"
    );
    assert_eq!(
        parent_of(&world, x_before),
        Some(root),
        "X's new prefab parent is the instance root"
    );
    assert_eq!(report.instances, 1);
}

#[test]
fn merge_keeps_a_nested_instance_moved_out_of_a_removed_parent() {
    let inner = {
        let mut prefab = SceneFile::new(SceneKind::Prefab);
        let root = prefab.add_root("InnerRoot");
        prefab
            .set_component(root, "Transform", json!({ "translation": [1.0, 0.0] }))
            .expect("inner root");
        prefab
    };
    // Rows: 1 root, 2 Mid (plain), 3 Nested (inner instance). The new outer
    // keeps row ids 1 and 3 and drops Mid.
    let nested_ref = |name: &str, parent: u32| SceneNode {
        id: 3,
        parent: Some(parent),
        order: 1,
        name: name.to_owned(),
        visible: true,
        locked: false,
        components: Map::new(),
        cells: None,
        prefab: Some(PrefabRef {
            guid: guid(INNER_GUID),
            overrides: Vec::new(),
            added_components: Vec::new(),
            removed_components: Vec::new(),
            added_nodes: Vec::new(),
            extra: Map::new(),
        }),
        extra: Map::new(),
    };
    let outer_old = {
        let mut prefab = SceneFile::new(SceneKind::Prefab);
        prefab.next_local_id = 4;
        prefab.nodes.push(plain_transform_row(
            1,
            None,
            0,
            "OuterRoot",
            json!({ "translation": [0.0, 0.0] }),
        ));
        prefab.nodes.push(plain_transform_row(
            2,
            Some(1),
            0,
            "Mid",
            json!({ "translation": [5.0, 0.0] }),
        ));
        prefab.nodes.push(nested_ref("Nested", 2));
        prefab
    };
    let outer_new = {
        let mut prefab = SceneFile::new(SceneKind::Prefab);
        prefab.next_local_id = 4;
        prefab.nodes.push(plain_transform_row(
            1,
            None,
            0,
            "OuterRoot",
            json!({ "translation": [0.0, 0.0] }),
        ));
        prefab.nodes.push(nested_ref("Nested", 1));
        prefab
    };
    let old_lib = library_with(&[
        (guid(INNER_GUID), inner.clone()),
        (guid(PREFAB_GUID), outer_old),
    ]);
    let new_lib = library_with(&[(guid(INNER_GUID), inner), (guid(PREFAB_GUID), outer_new)]);
    let scene = scene_with_rows(&[plain_instance_row(
        1,
        0,
        "Outer",
        guid(PREFAB_GUID),
        Vec::new(),
    )]);
    let mut world = spawn_scene(&scene, &old_lib);
    let root = entity_of(&world, EntityHandle::Local(1));
    let mid = named_child(&world, root, "Mid").expect("mid live");
    let nested = named_child(&world, mid, "Nested").expect("nested instance live");

    let report = world.merge_prefab_instances(&registry(), guid(PREFAB_GUID), &old_lib, &new_lib);

    assert!(
        world.world().get_entity(mid).is_err(),
        "Mid is removed by the new outer prefab"
    );
    assert!(
        world.world().get_entity(nested).is_ok(),
        "the nested INNER instance row is kept by the new outer prefab and must survive"
    );
    assert_eq!(report.instances, 1);
}

#[test]
fn merge_reparents_a_node_between_living_parents_and_reopen_matches() {
    let mut old_prefab = deep_prefab(0.0, 10.0, 1.0);
    // old: 1 > 2 (Barrel) > 3 (X), 1 > 4 (Mount)
    let mount = old_prefab.add_child(1, "Mount");
    old_prefab
        .set_component(mount, "Transform", json!({ "translation": [40.0, 0.0] }))
        .expect("mount transform");
    let mut new_prefab = deep_prefab(0.0, 10.0, 1.0);
    let mount_new = new_prefab.add_child(1, "Mount");
    new_prefab
        .set_component(
            mount_new,
            "Transform",
            json!({ "translation": [40.0, 0.0] }),
        )
        .expect("mount transform");
    // new: X (3) re-parented under Mount (4); both parents survive.
    let x_row = new_prefab
        .nodes
        .iter_mut()
        .find(|node| node.id == 3)
        .expect("x row");
    x_row.parent = Some(mount_new);

    let old_lib = library_with(&[(guid(PREFAB_GUID), old_prefab)]);
    let new_lib = library_with(&[(guid(PREFAB_GUID), new_prefab)]);
    let scene = scene_with_rows(&[plain_instance_row(
        1,
        0,
        "Inst",
        guid(PREFAB_GUID),
        Vec::new(),
    )]);
    let mut world = spawn_scene(&scene, &old_lib);
    let root = entity_of(&world, EntityHandle::Local(1));
    let barrel = named_child(&world, root, "Barrel").expect("barrel live");
    let _mount_live = named_child(&world, root, "Mount").expect("mount live");
    let x = named_child(&world, barrel, "X").expect("x live");

    let _report = world.merge_prefab_instances(&registry(), guid(PREFAB_GUID), &old_lib, &new_lib);
    let live_parent_name = parent_of(&world, x).map(|parent| meta_of(&world, parent).name);

    // Contract: save+reopen equals the merged live world.
    let merged_store = store_of(&new_lib);
    world.world_mut().insert_resource(merged_store.clone());
    let exported = world
        .export_scene_file(&registry())
        .expect("export succeeds");
    let mut reopened = EngineWorld::new();
    reopened
        .spawn_scene_document(exported, AssetGuid::nil(), &merged_store.library)
        .expect("reopen loads");
    let reopened_root = entity_of(&reopened, EntityHandle::Local(1));
    let reopened_mount = named_child(&reopened, reopened_root, "Mount").expect("mount");
    let reopened_barrel = named_child(&reopened, reopened_root, "Barrel").expect("barrel");
    let reopened_parent_name = if named_child(&reopened, reopened_mount, "X").is_some() {
        Some("Mount".to_owned())
    } else if named_child(&reopened, reopened_barrel, "X").is_some() {
        Some("Barrel".to_owned())
    } else {
        None
    };
    assert_eq!(
        live_parent_name, reopened_parent_name,
        "reopen places X where the merged live world has it"
    );
}

#[test]
fn merge_wraps_a_matched_node_under_an_added_parent_without_duplicating_it() {
    let mut old_prefab = SceneFile::new(SceneKind::Prefab);
    let root = old_prefab.add_root("Root");
    old_prefab
        .set_component(root, "Transform", json!({ "translation": [0.0, 0.0] }))
        .expect("root transform");
    let x = old_prefab.add_child(root, "X");
    old_prefab
        .set_component(x, "Transform", json!({ "translation": [1.0, 0.0] }))
        .expect("x transform");
    let mut new_prefab = old_prefab.clone();
    new_prefab.next_local_id = 4;
    new_prefab.nodes.push(plain_transform_row(
        3,
        Some(1),
        0,
        "Wrapper",
        json!({ "translation": [5.0, 0.0] }),
    ));
    let x_row = new_prefab
        .nodes
        .iter_mut()
        .find(|node| node.id == x)
        .expect("x row");
    x_row.parent = Some(3);
    x_row.order = 0;

    let old_lib = library_with(&[(guid(PREFAB_GUID), old_prefab)]);
    let new_lib = library_with(&[(guid(PREFAB_GUID), new_prefab)]);
    let scene = scene_with_rows(&[plain_instance_row(
        1,
        0,
        "Inst",
        guid(PREFAB_GUID),
        Vec::new(),
    )]);
    let mut world = spawn_scene(&scene, &old_lib);
    let root = entity_of(&world, EntityHandle::Local(1));
    let x_before = named_child(&world, root, "X").expect("x live");

    let report = world.merge_prefab_instances(&registry(), guid(PREFAB_GUID), &old_lib, &new_lib);
    assert_eq!(report.instances, 1, "{report:?}");
    let wrapper = named_child(&world, root, "Wrapper").expect("wrapper spawned");
    assert_eq!(
        named_child(&world, wrapper, "X"),
        Some(x_before),
        "the matched node moved under the added parent in place"
    );
    assert_eq!(parent_of(&world, x_before), Some(wrapper));
    assert_eq!(local_x(&world, x_before), 1.0);
    assert_eq!(global_translation(&world, x_before), [6.0, 0.0]);
    let x_count = inspect::node_rows(world.world())
        .into_iter()
        .filter(|row| row.name.as_deref() == Some("X"))
        .count();
    assert_eq!(
        x_count, 1,
        "the matched node was also spawned inside the added subtree"
    );
}

#[test]
fn merge_renames_a_nested_instance_row_without_rewriting_its_transform() {
    let inner = {
        let mut prefab = SceneFile::new(SceneKind::Prefab);
        let root = prefab.add_root("InnerRoot");
        prefab
            .set_component(root, "Transform", json!({ "translation": [1.0, 0.0] }))
            .expect("inner root");
        prefab
    };
    let outer_old = {
        let mut prefab = SceneFile::new(SceneKind::Prefab);
        let root = prefab.add_root("OuterRoot");
        prefab
            .set_component(root, "Transform", json!({ "translation": [0.0, 0.0] }))
            .expect("outer root");
        let nested = prefab.add_child(root, "Nested");
        prefab.node_mut(nested).expect("nested row").prefab = Some(PrefabRef {
            guid: guid(INNER_GUID),
            overrides: Vec::new(),
            added_components: Vec::new(),
            removed_components: Vec::new(),
            added_nodes: Vec::new(),
            extra: Map::new(),
        });
        prefab
    };
    let outer_new = {
        let mut prefab = SceneFile::new(SceneKind::Prefab);
        let root = prefab.add_root("OuterRoot");
        prefab
            .set_component(root, "Transform", json!({ "translation": [2.0, 0.0] }))
            .expect("outer root");
        let nested = prefab.add_child(root, "NestedRenamed");
        prefab.node_mut(nested).expect("nested row").prefab = Some(PrefabRef {
            guid: guid(INNER_GUID),
            overrides: Vec::new(),
            added_components: Vec::new(),
            removed_components: Vec::new(),
            added_nodes: Vec::new(),
            extra: Map::new(),
        });
        prefab
    };
    let old_lib = library_with(&[
        (guid(INNER_GUID), inner.clone()),
        (guid(PREFAB_GUID), outer_old),
    ]);
    let new_lib = library_with(&[(guid(INNER_GUID), inner), (guid(PREFAB_GUID), outer_new)]);
    let scene = scene_with_rows(&[plain_instance_row(
        1,
        0,
        "Outer",
        guid(PREFAB_GUID),
        Vec::new(),
    )]);
    let mut world = spawn_scene(&scene, &old_lib);
    let root = entity_of(&world, EntityHandle::Local(1));
    let nested = named_child(&world, root, "Nested").expect("nested instance live");
    let nested_x_before = {
        let values = inspect::entity_components(
            world.world(),
            &registry(),
            handle_of(world.world(), nested),
        )
        .expect("nested components");
        values
            .into_iter()
            .find(|values| values.id == "Transform")
            .and_then(|values| values.fields.get("translation.x").cloned().flatten())
            .map(|value| match value {
                colina_engine::FieldValue::F32(number) => number,
                _ => f32::NAN,
            })
            .expect("nested translation.x")
    };

    let report = world.merge_prefab_instances(&registry(), guid(PREFAB_GUID), &old_lib, &new_lib);

    assert_eq!(report.instances, 1);
    assert_eq!(
        local_x(&world, root),
        2.0,
        "outer root takes the new default"
    );
    assert_eq!(
        meta_of(&world, nested).name,
        "NestedRenamed",
        "the outer prefab renamed the nested instance row and the live root follows"
    );
    let nested_x_after = {
        let values = inspect::entity_components(
            world.world(),
            &registry(),
            handle_of(world.world(), nested),
        )
        .expect("nested components");
        values
            .into_iter()
            .find(|values| values.id == "Transform")
            .and_then(|values| values.fields.get("translation.x").cloned().flatten())
            .map(|value| match value {
                colina_engine::FieldValue::F32(number) => number,
                _ => f32::NAN,
            })
            .expect("nested translation.x")
    };
    assert_eq!(
        nested_x_after, nested_x_before,
        "the rename alone must not rewrite the nested instance's own transform"
    );
}

#[test]
fn merge_removes_a_component_dropped_by_the_prefab() {
    let make = |with_health: bool, with_velocity: bool| {
        let mut prefab = SceneFile::new(SceneKind::Prefab);
        let root = prefab.add_root("Turret");
        prefab
            .set_component(root, "Transform", json!({ "translation": [0.0, 0.0] }))
            .expect("root transform");
        if with_health {
            prefab
                .set_component(root, "Health", json!({ "current": 100.0, "max": 100.0 }))
                .expect("root health");
        }
        let child = prefab.add_child(root, "Barrel");
        prefab
            .set_component(child, "Transform", json!({ "translation": [10.0, 0.0] }))
            .expect("barrel transform");
        if with_velocity {
            prefab
                .set_component(child, "Velocity", json!({ "velocity": [1.0, 2.0] }))
                .expect("barrel velocity");
        }
        prefab
    };
    let old_lib = library_with(&[(guid(PREFAB_GUID), make(true, true))]);
    let new_lib = library_with(&[(guid(PREFAB_GUID), make(false, true))]);
    let scene = scene_with_rows(&[plain_instance_row(
        1,
        0,
        "Inst",
        guid(PREFAB_GUID),
        Vec::new(),
    )]);
    let mut world = spawn_scene(&scene, &old_lib);
    let root = entity_of(&world, EntityHandle::Local(1));

    let report = world.merge_prefab_instances(&registry(), guid(PREFAB_GUID), &old_lib, &new_lib);
    assert_eq!(report.instances, 1);
    assert!(
        component_value(&world, root, "Health", "current").is_none(),
        "the new prefab drops Health from the root, the live component goes"
    );
}

#[test]
fn merge_adds_a_component_new_to_the_prefab_with_new_defaults() {
    let make = |with_health: bool| {
        let mut prefab = SceneFile::new(SceneKind::Prefab);
        let root = prefab.add_root("Turret");
        prefab
            .set_component(root, "Transform", json!({ "translation": [0.0, 0.0] }))
            .expect("root transform");
        if with_health {
            prefab
                .set_component(root, "Health", json!({ "current": 42.0, "max": 42.0 }))
                .expect("root health");
        }
        prefab
    };
    let old_lib = library_with(&[(guid(PREFAB_GUID), make(false))]);
    let new_lib = library_with(&[(guid(PREFAB_GUID), make(true))]);
    let scene = scene_with_rows(&[plain_instance_row(
        1,
        0,
        "Inst",
        guid(PREFAB_GUID),
        Vec::new(),
    )]);
    let mut world = spawn_scene(&scene, &old_lib);
    let root = entity_of(&world, EntityHandle::Local(1));

    let report = world.merge_prefab_instances(&registry(), guid(PREFAB_GUID), &old_lib, &new_lib);
    assert_eq!(report.instances, 1);
    let hp = component_value(&world, root, "Health", "current");
    assert_eq!(
        hp,
        Some(42.0),
        "the added component lands with the new default"
    );
}

#[test]
fn merge_follows_node_rename_visibility_and_lock_flags() {
    let make = |name: &str, visible: bool, locked: bool| {
        let mut prefab = SceneFile::new(SceneKind::Prefab);
        let root = prefab.add_root("Turret");
        prefab
            .set_component(root, "Transform", json!({ "translation": [0.0, 0.0] }))
            .expect("root transform");
        let child = prefab.add_child(root, name);
        {
            let row = prefab.node_mut(child).expect("child row");
            row.visible = visible;
            row.locked = locked;
        }
        prefab
            .set_component(child, "Transform", json!({ "translation": [10.0, 0.0] }))
            .expect("barrel transform");
        prefab
    };
    let old_lib = library_with(&[(guid(PREFAB_GUID), make("Barrel", true, false))]);
    let new_lib = library_with(&[(guid(PREFAB_GUID), make("Cannon", false, true))]);
    let scene = scene_with_rows(&[
        plain_instance_row(1, 0, "SceneNamedRoot", guid(PREFAB_GUID), Vec::new()),
        plain_transform_row(
            9,
            Some(1),
            1,
            "SceneChild",
            json!({ "translation": [9.0, 9.0] }),
        ),
    ]);
    let mut world = spawn_scene(&scene, &old_lib);
    let root = entity_of(&world, EntityHandle::Local(1));
    let barrel = named_child(&world, root, "Barrel").expect("barrel live");

    let report = world.merge_prefab_instances(&registry(), guid(PREFAB_GUID), &old_lib, &new_lib);
    assert_eq!(report.instances, 1);
    let meta = meta_of(&world, barrel);
    assert_eq!(meta.name, "Cannon", "the prefab rename follows");
    assert!(!meta.visible, "the prefab hides the node");
    assert!(
        meta.hidden,
        "the hidden flag is recomputed after the visibility change"
    );
    assert!(meta.locked, "the prefab locks the node");
    let root_meta = meta_of(&world, root);
    assert_eq!(
        root_meta.name, "SceneNamedRoot",
        "the instance root keeps its scene row name"
    );
    let scene_child = entity_of(&world, EntityHandle::Local(9));
    assert!(
        !meta_of(&world, scene_child).hidden,
        "the scene-owned sibling stays visible"
    );
}

#[test]
fn merge_propagates_an_added_nodes_global_transform() {
    let make = |with_tip: bool| {
        let mut prefab = SceneFile::new(SceneKind::Prefab);
        let root = prefab.add_root("Turret");
        prefab
            .set_component(
                root,
                "Transform",
                json!({ "translation": [10.0, 0.0], "scale": [2.0, 2.0] }),
            )
            .expect("root transform");
        let barrel = prefab.add_child(root, "Barrel");
        prefab
            .set_component(barrel, "Transform", json!({ "translation": [5.0, 0.0] }))
            .expect("barrel transform");
        if with_tip {
            let tip = prefab.add_child(barrel, "Tip");
            prefab
                .set_component(tip, "Transform", json!({ "translation": [3.0, 0.0] }))
                .expect("tip transform");
        }
        prefab
    };
    let old_lib = library_with(&[(guid(PREFAB_GUID), make(false))]);
    let new_lib = library_with(&[(guid(PREFAB_GUID), make(true))]);
    let scene = scene_with_rows(&[plain_instance_row(
        1,
        0,
        "Inst",
        guid(PREFAB_GUID),
        Vec::new(),
    )]);
    let mut world = spawn_scene(&scene, &old_lib);
    let root = entity_of(&world, EntityHandle::Local(1));
    let barrel = named_child(&world, root, "Barrel").expect("barrel live");

    let report = world.merge_prefab_instances(&registry(), guid(PREFAB_GUID), &old_lib, &new_lib);
    assert_eq!(report.instances, 1);
    let tip = named_child(&world, barrel, "Tip").expect("tip spawned");
    let global = global_translation(&world, tip);
    // Barrel sits at world (10 + 5*2, 0) = (20, 0); Tip adds local (3, 0) at scale 2.
    assert_eq!(
        global,
        [26.0, 0.0],
        "the added node's global transform is fresh"
    );
}

#[test]
fn merge_orders_added_siblings_by_the_prefab_order() {
    let make = |with_wings: bool| {
        let mut prefab = SceneFile::new(SceneKind::Prefab);
        let root = prefab.add_root("Turret");
        prefab
            .set_component(root, "Transform", json!({ "translation": [0.0, 0.0] }))
            .expect("root transform");
        let barrel = prefab.add_child(root, "Barrel");
        prefab
            .set_component(barrel, "Transform", json!({ "translation": [10.0, 0.0] }))
            .expect("barrel transform");
        if with_wings {
            // Add "WingB" first (lower source id), then "WingA" placed before
            // it, so source-id order and row order disagree.
            let wing_b = prefab.add_child(root, "WingB");
            prefab
                .set_component(wing_b, "Transform", json!({ "translation": [30.0, 0.0] }))
                .expect("wing b transform");
            let wing_a = prefab.add_child(root, "WingA");
            prefab
                .set_component(wing_a, "Transform", json!({ "translation": [20.0, 0.0] }))
                .expect("wing a transform");
            {
                let b = prefab.node_mut(wing_b).expect("wing b row");
                b.order = 2;
                let a = prefab.node_mut(wing_a).expect("wing a row");
                a.order = 1;
            }
        }
        prefab
    };
    let old_lib = library_with(&[(guid(PREFAB_GUID), make(false))]);
    let new_lib = library_with(&[(guid(PREFAB_GUID), make(true))]);
    let scene = scene_with_rows(&[plain_instance_row(
        1,
        0,
        "Inst",
        guid(PREFAB_GUID),
        Vec::new(),
    )]);
    let mut world = spawn_scene(&scene, &old_lib);
    let root = entity_of(&world, EntityHandle::Local(1));

    let report = world.merge_prefab_instances(&registry(), guid(PREFAB_GUID), &old_lib, &new_lib);
    assert_eq!(report.instances, 1);
    let names = display_children(&world, root);
    assert_eq!(
        names,
        vec!["Barrel".to_owned(), "WingA".to_owned(), "WingB".to_owned()],
        "the prefab sibling order wins over the source-id order"
    );
    let a = named_child(&world, root, "WingA").expect("wing a");
    let b = named_child(&world, root, "WingB").expect("wing b");
    let barrel = named_child(&world, root, "Barrel").expect("barrel");
    assert_eq!(meta_of(&world, barrel).order, 0);
    assert_eq!(meta_of(&world, a).order, 1);
    assert_eq!(meta_of(&world, b).order, 2);
}

#[test]
fn merge_updates_the_local_id_allocator_so_the_world_saves() {
    let make = |with_scope: bool| {
        let mut prefab = SceneFile::new(SceneKind::Prefab);
        let root = prefab.add_root("Turret");
        prefab
            .set_component(root, "Transform", json!({ "translation": [0.0, 0.0] }))
            .expect("root transform");
        let barrel = prefab.add_child(root, "Barrel");
        prefab
            .set_component(barrel, "Transform", json!({ "translation": [10.0, 0.0] }))
            .expect("barrel transform");
        if with_scope {
            let scope = prefab.add_child(root, "Scope");
            prefab
                .set_component(scope, "Transform", json!({ "translation": [7.0, 0.0] }))
                .expect("scope transform");
        }
        prefab
    };
    let old_lib = library_with(&[(guid(PREFAB_GUID), make(false))]);
    let new_lib = library_with(&[(guid(PREFAB_GUID), make(true))]);
    let scene = scene_with_rows(&[plain_instance_row(
        1,
        0,
        "Inst",
        guid(PREFAB_GUID),
        Vec::new(),
    )]);
    let mut world = spawn_scene(&scene, &old_lib);

    let report = world.merge_prefab_instances(&registry(), guid(PREFAB_GUID), &old_lib, &new_lib);
    assert_eq!(report.instances, 1);
    let saved = world.save_body();
    assert!(
        saved.is_ok(),
        "a world after a prefab merge still saves: {:?}",
        saved.err().map(|error| error.to_string())
    );
}

#[test]
fn merge_export_and_reopen_match_the_live_world_after_add_remove() {
    let mut old_prefab = {
        let mut prefab = SceneFile::new(SceneKind::Prefab);
        let root = prefab.add_root("Turret");
        prefab
            .set_component(root, "Transform", json!({ "translation": [0.0, 0.0] }))
            .expect("root transform");
        let barrel = prefab.add_child(root, "Barrel");
        prefab
            .set_component(barrel, "Transform", json!({ "translation": [10.0, 0.0] }))
            .expect("barrel transform");
        let gone = prefab.add_child(root, "Gone");
        prefab
            .set_component(gone, "Transform", json!({ "translation": [50.0, 0.0] }))
            .expect("gone transform");
        prefab
    };
    old_prefab.next_local_id = 10;
    let mut new_prefab = {
        let mut prefab = SceneFile::new(SceneKind::Prefab);
        let root = prefab.add_root("Turret");
        prefab
            .set_component(root, "Transform", json!({ "translation": [0.0, 0.0] }))
            .expect("root transform");
        let barrel = prefab.add_child(root, "Barrel");
        prefab
            .set_component(barrel, "Transform", json!({ "translation": [10.0, 0.0] }))
            .expect("barrel transform");
        prefab
    };
    new_prefab.next_local_id = 10;
    let scope = new_prefab.add_child(1, "Scope");
    new_prefab
        .set_component(scope, "Transform", json!({ "translation": [7.0, 0.0] }))
        .expect("scope transform");

    let old_lib = library_with(&[(guid(PREFAB_GUID), old_prefab)]);
    let new_lib = library_with(&[(guid(PREFAB_GUID), new_prefab)]);
    let scene = scene_with_rows(&[
        plain_instance_row(1, 0, "Inst", guid(PREFAB_GUID), Vec::new()),
        plain_instance_row(2, 1, "Second", guid(PREFAB_GUID), Vec::new()),
    ]);
    let mut world = spawn_scene(&scene, &old_lib);
    let root = entity_of(&world, EntityHandle::Local(1));

    let report = world.merge_prefab_instances(&registry(), guid(PREFAB_GUID), &old_lib, &new_lib);
    assert_eq!(report.instances, 2);

    let merged_store = store_of(&new_lib);
    world.world_mut().insert_resource(merged_store.clone());
    let overrides = colina_engine::compute_instance_overrides(
        world.world(),
        &registry(),
        &new_lib,
        root,
        guid(PREFAB_GUID),
        &Map::new(),
    );
    assert!(
        overrides.is_empty(),
        "the clean instance carries no override against the new library"
    );

    let exported = world
        .export_scene_file(&registry())
        .expect("export succeeds");
    let mut reopened = EngineWorld::new();
    reopened
        .spawn_scene_document(exported, AssetGuid::nil(), &merged_store.library)
        .expect("reopen loads");
    let live_names: Vec<String> = inspect::node_rows(world.world())
        .into_iter()
        .map(|row| row.name.clone().unwrap_or_else(|| "?".to_owned()))
        .collect();
    let reopened_names: Vec<String> = inspect::node_rows(reopened.world())
        .into_iter()
        .map(|row| row.name.clone().unwrap_or_else(|| "?".to_owned()))
        .collect();
    assert_eq!(
        live_names, reopened_names,
        "reopen shows the same hierarchy the merged live world shows"
    );
    let reopened_root = entity_of(&reopened, EntityHandle::Local(1));
    assert_eq!(
        local_x(&reopened, reopened_root),
        local_x(&world, root),
        "the root value matches"
    );
}

#[test]
fn merge_drops_an_override_the_new_prefab_adopts_and_updates_its_twin() {
    let make = |x: f32| {
        let mut prefab = SceneFile::new(SceneKind::Prefab);
        let root = prefab.add_root("Turret");
        prefab
            .set_component(root, "Transform", json!({ "translation": [x, 0.0] }))
            .expect("root transform");
        prefab
    };
    let old_lib = library_with(&[(guid(PREFAB_GUID), make(0.0))]);
    let new_lib = library_with(&[(guid(PREFAB_GUID), make(30.0))]);
    let scene = scene_with_rows(&[
        plain_instance_row(1, 0, "Clean", guid(PREFAB_GUID), Vec::new()),
        plain_instance_row(
            2,
            1,
            "Adopted",
            guid(PREFAB_GUID),
            vec![over(1, "Transform", "translation.x", json!(30.0))],
        ),
    ]);
    let mut world = spawn_scene(&scene, &old_lib);
    let clean = entity_of(&world, EntityHandle::Local(1));
    let adopted = entity_of(&world, EntityHandle::Local(2));

    let report = world.merge_prefab_instances(&registry(), guid(PREFAB_GUID), &old_lib, &new_lib);
    assert_eq!(report.instances, 2);
    assert_eq!(local_x(&world, clean), 30.0, "clean instance follows");
    assert_eq!(
        local_x(&world, adopted),
        30.0,
        "the adopted override keeps its live value"
    );

    let merged_store = store_of(&new_lib);
    world.world_mut().insert_resource(merged_store.clone());
    let adopted_overrides = colina_engine::compute_instance_overrides(
        world.world(),
        &registry(),
        &new_lib,
        adopted,
        guid(PREFAB_GUID),
        &Map::new(),
    );
    assert!(
        adopted_overrides.is_empty(),
        "a value the prefab adopted is no longer a difference"
    );
    let exported = world
        .export_scene_file(&registry())
        .expect("export succeeds");
    let adopted_row = exported.node(2).expect("adopted row");
    assert!(
        adopted_row
            .prefab
            .as_ref()
            .expect("prefab ref")
            .overrides
            .is_empty(),
        "the export drops the adopted override"
    );
}

// ---------------------------------------------------------------------------
// Determinism, degraded external data and hostile inputs
// ---------------------------------------------------------------------------

#[test]
fn merge_is_deterministic_across_identical_fresh_worlds() {
    let old_lib = library_with(&[(guid(PREFAB_GUID), base_prefab(0.0, 1.0, 10.0, 1.0))]);
    let new_lib = library_with(&[(guid(PREFAB_GUID), base_prefab(5.0, 2.0, 10.0, 2.0))]);
    let scene = plain_scene_with_rows(&[
        plain_instance_row(1, 0, "Clean", guid(PREFAB_GUID), Vec::new()),
        plain_instance_row(
            2,
            1,
            "Overridden",
            guid(PREFAB_GUID),
            vec![over(1, "Transform", "translation.x", json!(30.0))],
        ),
    ]);

    let mut world_a = spawn_world(&scene, &old_lib);
    let mut world_b = spawn_world(&scene, &old_lib);
    let report_a =
        world_a.merge_prefab_instances(&registry(), guid(PREFAB_GUID), &old_lib, &new_lib);
    let report_b =
        world_b.merge_prefab_instances(&registry(), guid(PREFAB_GUID), &old_lib, &new_lib);
    assert_eq!(report_a, report_b);
    assert_eq!(hash_map(&world_a), hash_map(&world_b), "state diverged");
}

#[test]
fn repeated_merge_with_the_same_inputs_changes_nothing() {
    let old_lib = library_with(&[(guid(PREFAB_GUID), base_prefab(0.0, 1.0, 10.0, 1.0))]);
    let mut new_prefab = base_prefab(5.0, 2.0, 10.0, 2.0);
    let scope = new_prefab.add_child(1, "Scope");
    new_prefab
        .set_component(scope, "Transform", json!({ "translation": [7.0, 4.0] }))
        .expect("scope transform");
    let new_lib = library_with(&[(guid(PREFAB_GUID), new_prefab)]);
    let scene = plain_scene_with_rows(&[plain_instance_row(
        1,
        0,
        "Instance",
        guid(PREFAB_GUID),
        Vec::new(),
    )]);

    let mut world = spawn_world(&scene, &old_lib);
    let root = entity_of(&world, EntityHandle::Local(1));
    let first = world.merge_prefab_instances(&registry(), guid(PREFAB_GUID), &old_lib, &new_lib);
    assert_eq!(first.instances, 1);
    let after_first = hash_map(&world);
    let child_count_first = world
        .world()
        .get::<Children>(root)
        .map(|children| children.len())
        .unwrap_or(0);

    let second = world.merge_prefab_instances(&registry(), guid(PREFAB_GUID), &old_lib, &new_lib);
    assert_eq!(
        hash_map(&world),
        after_first,
        "second merge drifted; instances={} first_children={child_count_first} second_children={}",
        second.instances,
        world
            .world()
            .get::<Children>(root)
            .map(|children| children.len())
            .unwrap_or(0),
    );
}

#[test]
fn merge_survives_a_garbage_source_id_on_the_instance_root() {
    let old_lib = library_with(&[(guid(PREFAB_GUID), base_prefab(0.0, 1.0, 10.0, 1.0))]);
    let new_lib = library_with(&[(guid(PREFAB_GUID), base_prefab(5.0, 2.0, 10.0, 1.0))]);
    let scene = plain_scene_with_rows(&[plain_instance_row(
        1,
        0,
        "Instance",
        guid(PREFAB_GUID),
        vec![over(1, "Transform", "translation.x", json!(30.0))],
    )]);
    let mut world = spawn_world(&scene, &old_lib);
    let root = entity_of(&world, EntityHandle::Local(1));
    world
        .world_mut()
        .get_mut::<SceneNodeMeta>(root)
        .expect("root meta")
        .source_id = 99_999;

    let report = world.merge_prefab_instances(&registry(), guid(PREFAB_GUID), &old_lib, &new_lib);
    assert_eq!(report.instances, 1, "{report:?}");
    assert_eq!(
        local_x(&world, root),
        30.0,
        "the live override is lost when the root row cannot be found"
    );
    assert_eq!(
        scale_x(&world, root),
        2.0,
        "unoverridden leaves still follow the new default"
    );
}

#[test]
fn merge_refuses_a_root_source_id_of_u32_max_without_touching_the_world() {
    let old_lib = library_with(&[(guid(PREFAB_GUID), base_prefab(0.0, 1.0, 10.0, 1.0))]);
    let new_lib = library_with(&[(guid(PREFAB_GUID), base_prefab(5.0, 2.0, 10.0, 1.0))]);
    let scene = plain_scene_with_rows(&[plain_instance_row(
        1,
        0,
        "Instance",
        guid(PREFAB_GUID),
        Vec::new(),
    )]);
    let mut world = spawn_world(&scene, &old_lib);
    let root = entity_of(&world, EntityHandle::Local(1));
    world
        .world_mut()
        .get_mut::<SceneNodeMeta>(root)
        .expect("root meta")
        .source_id = u32::MAX;
    let before = hash_map(&world);

    let report = world.merge_prefab_instances(&registry(), guid(PREFAB_GUID), &old_lib, &new_lib);
    assert!(
        !report.warnings.is_empty(),
        "expected an English refusal warning, got {report:?}"
    );
    assert_eq!(hash_map(&world), before, "the world moved on a refusal");
}

#[test]
fn merge_removes_an_internal_candidate_with_an_unknown_source_id() {
    let old_lib = library_with(&[(guid(PREFAB_GUID), base_prefab(0.0, 1.0, 10.0, 1.0))]);
    let new_lib = library_with(&[(guid(PREFAB_GUID), base_prefab(5.0, 1.0, 10.0, 1.0))]);
    let scene = plain_scene_with_rows(&[plain_instance_row(
        1,
        0,
        "Instance",
        guid(PREFAB_GUID),
        Vec::new(),
    )]);
    let mut world = spawn_world(&scene, &old_lib);
    let root = entity_of(&world, EntityHandle::Local(1));
    let barrel = internal_entity(&world, root, 2);
    world
        .world_mut()
        .get_mut::<SceneNodeMeta>(barrel)
        .expect("barrel meta")
        .source_id = 777;

    let report = world.merge_prefab_instances(&registry(), guid(PREFAB_GUID), &old_lib, &new_lib);
    assert_eq!(report.instances, 1, "{report:?}");
    assert!(
        world.world().get_entity(barrel).is_err(),
        "the stale source id was not removed"
    );
    let fresh_barrel = internal_entity(&world, root, 2);
    assert_eq!(
        local_x(&world, fresh_barrel),
        10.0,
        "the declared node still spawns"
    );
}

#[test]
fn merge_survives_candidates_despawned_before_the_call() {
    let old_lib = library_with(&[(guid(PREFAB_GUID), base_prefab(0.0, 1.0, 10.0, 1.0))]);
    let new_lib = library_with(&[(guid(PREFAB_GUID), base_prefab(5.0, 1.0, 10.0, 1.0))]);
    let scene = plain_scene_with_rows(&[plain_instance_row(
        1,
        0,
        "Instance",
        guid(PREFAB_GUID),
        Vec::new(),
    )]);
    let mut world = spawn_world(&scene, &old_lib);
    let root = entity_of(&world, EntityHandle::Local(1));
    let barrel = internal_entity(&world, root, 2);
    world.world_mut().entity_mut(barrel).despawn();

    let report = world.merge_prefab_instances(&registry(), guid(PREFAB_GUID), &old_lib, &new_lib);
    assert_eq!(report.instances, 1, "{report:?}");
    assert_eq!(
        local_x(&world, root),
        5.0,
        "the root still follows the new default"
    );
    let fresh_barrel = internal_entity(&world, root, 2);
    assert_ne!(fresh_barrel, barrel, "a despawned entity came back");
}

#[test]
fn merge_runs_without_a_prefab_store_resource() {
    let old_lib = library_with(&[(guid(PREFAB_GUID), base_prefab(0.0, 1.0, 10.0, 1.0))]);
    let new_lib = library_with(&[(guid(PREFAB_GUID), base_prefab(5.0, 1.0, 10.0, 1.0))]);
    let scene = plain_scene_with_rows(&[plain_instance_row(
        1,
        0,
        "Instance",
        guid(PREFAB_GUID),
        Vec::new(),
    )]);
    let mut world = spawn_world(&scene, &old_lib);
    world.world_mut().remove_resource::<PrefabStore>();

    let report = world.merge_prefab_instances(&registry(), guid(PREFAB_GUID), &old_lib, &new_lib);
    assert_eq!(report.instances, 1, "{report:?}");
    assert_eq!(
        local_x(&world, entity_of(&world, EntityHandle::Local(1))),
        5.0
    );
}

#[test]
fn merge_with_a_missing_order_serial_allocator_adds_nodes_without_panicking() {
    let old_lib = library_with(&[(guid(PREFAB_GUID), base_prefab(0.0, 1.0, 10.0, 1.0))]);
    let mut new_prefab = base_prefab(0.0, 1.0, 10.0, 1.0);
    let scope = new_prefab.add_child(1, "Scope");
    new_prefab
        .set_component(scope, "Transform", json!({ "translation": [7.0, 4.0] }))
        .expect("scope transform");
    let new_lib = library_with(&[(guid(PREFAB_GUID), new_prefab)]);
    let scene = plain_scene_with_rows(&[plain_instance_row(
        1,
        0,
        "Instance",
        guid(PREFAB_GUID),
        Vec::new(),
    )]);
    let mut world = spawn_world(&scene, &old_lib);
    world.world_mut().remove_resource::<OrderSerialAllocator>();

    let report = world.merge_prefab_instances(&registry(), guid(PREFAB_GUID), &old_lib, &new_lib);
    assert_eq!(report.instances, 1, "{report:?}");
    assert!(
        world
            .world()
            .get_resource::<OrderSerialAllocator>()
            .is_some(),
        "the merge left the world without a serial allocator"
    );
}

#[test]
fn merge_skips_a_nested_instances_node_with_a_colliding_source_id() {
    let inner_old = {
        let mut inner = SceneFile::new(SceneKind::Prefab);
        let root = inner.add_root("InnerRoot");
        inner
            .set_component(root, "Transform", json!({ "translation": [1.0, 0.0] }))
            .expect("inner root");
        let child = inner.add_child(root, "InnerChild");
        inner
            .set_component(child, "Transform", json!({ "translation": [2.0, 0.0] }))
            .expect("inner child");
        inner
    };
    let outer_old = {
        let mut outer = SceneFile::new(SceneKind::Prefab);
        let root = outer.add_root("OuterRoot");
        outer
            .set_component(root, "Transform", json!({ "translation": [0.0, 0.0] }))
            .expect("outer root");
        let barrel = outer.add_child(root, "Barrel");
        outer
            .set_component(barrel, "Transform", json!({ "translation": [10.0, 0.0] }))
            .expect("barrel transform");
        let nested = outer.add_child(root, "Nested");
        outer.node_mut(nested).expect("nested row").prefab =
            Some(prefab_ref(guid(INNER_GUID), Vec::new()));
        outer
    };
    let inner_new = {
        let mut inner = SceneFile::new(SceneKind::Prefab);
        let root = inner.add_root("InnerRoot");
        inner
            .set_component(root, "Transform", json!({ "translation": [1.0, 0.0] }))
            .expect("inner root");
        let child = inner.add_child(root, "InnerChild");
        inner
            .set_component(child, "Transform", json!({ "translation": [2.0, 0.0] }))
            .expect("inner child");
        inner
    };
    let outer_new = {
        let mut outer = SceneFile::new(SceneKind::Prefab);
        let root = outer.add_root("OuterRoot");
        outer
            .set_component(root, "Transform", json!({ "translation": [0.0, 0.0] }))
            .expect("outer root");
        let barrel = outer.add_child(root, "Barrel");
        outer
            .set_component(barrel, "Transform", json!({ "translation": [20.0, 0.0] }))
            .expect("barrel transform");
        let nested = outer.add_child(root, "Nested");
        outer.node_mut(nested).expect("nested row").prefab =
            Some(prefab_ref(guid(INNER_GUID), Vec::new()));
        outer
    };
    let old_lib = library_with(&[
        (guid(INNER_GUID), inner_old),
        (guid(PREFAB_GUID), outer_old),
    ]);
    let new_lib = library_with(&[
        (guid(INNER_GUID), inner_new),
        (guid(PREFAB_GUID), outer_new),
    ]);
    let scene = plain_scene_with_rows(&[plain_instance_row(
        1,
        0,
        "Outer",
        guid(PREFAB_GUID),
        Vec::new(),
    )]);
    let mut world = spawn_world(&scene, &old_lib);
    let root = entity_of(&world, EntityHandle::Local(1));
    let barrel = internal_entity_of_asset(&world, root, 2, guid(PREFAB_GUID));
    let nested_root = internal_entity_of_asset(&world, root, 3, guid(PREFAB_GUID));
    let inner_child = internal_entity_of_asset(&world, nested_root, 2, guid(INNER_GUID));
    let inner_child_hash = hash_map(&world)
        .get(&handle_of(world.world(), inner_child).to_text())
        .cloned()
        .expect("inner child hash");

    let report = world.merge_prefab_instances(&registry(), guid(PREFAB_GUID), &old_lib, &new_lib);
    assert_eq!(report.instances, 1, "{report:?}");
    assert_eq!(
        local_x(&world, barrel),
        20.0,
        "the outer node with source id 2 follows the new default"
    );
    assert_eq!(
        local_x(&world, inner_child),
        2.0,
        "the nested instance's own source id 2 was not touched by the outer pairing"
    );
    assert_eq!(
        hash_map(&world).get(&handle_of(world.world(), inner_child).to_text()),
        Some(&inner_child_hash),
        "the nested node's entity hash moved"
    );
}

#[test]
fn merge_keeps_live_user_fields_when_the_new_block_is_malformed_and_warns() {
    let old_lib = library_with(&[(
        guid(PREFAB_GUID),
        user_fields_prefab(json!({ "s": { "f": 1.0 } })),
    )]);
    let new_lib = library_with(&[(
        guid(PREFAB_GUID),
        user_fields_prefab(json!({ "s": { "f": [1, 2] } })),
    )]);
    let scene = plain_scene_with_rows(&[plain_instance_row(
        1,
        0,
        "Instance",
        guid(PREFAB_GUID),
        vec![over(1, "UserFields", "s.f", json!(9.0))],
    )]);
    let mut world = spawn_world(&scene, &old_lib);
    let root = entity_of(&world, EntityHandle::Local(1));
    assert_eq!(user_number(&world, root, "s", "f"), Some(9.0));

    let report = world.merge_prefab_instances(&registry(), guid(PREFAB_GUID), &old_lib, &new_lib);
    assert_eq!(report.instances, 1, "{report:?}");
    assert_eq!(
        user_number(&world, root, "s", "f"),
        Some(9.0),
        "the live override was destroyed by a malformed new block; report warnings: {:?}",
        report.warnings
    );
    assert!(
        !report.warnings.is_empty(),
        "the degraded new block never surfaces a warning"
    );
}

#[test]
fn merge_rebuilds_an_instance_when_the_old_definition_is_missing() {
    let live_lib = library_with(&[(guid(PREFAB_GUID), base_prefab(0.0, 1.0, 10.0, 1.0))]);
    let readded_lib = library_with(&[(guid(PREFAB_GUID), base_prefab(5.0, 2.0, 10.0, 1.0))]);
    let scene = plain_scene_with_rows(&[plain_instance_row(
        1,
        0,
        "Instance",
        guid(PREFAB_GUID),
        Vec::new(),
    )]);
    let mut world = spawn_world(&scene, &live_lib);
    let root = entity_of(&world, EntityHandle::Local(1));

    // The host after a payload that dropped the guid: the world's store has no
    // entry for it and the host library does not either.
    world.world_mut().insert_resource(PrefabStore {
        library: Arc::new(PrefabLibrary::new()),
        paths: BTreeMap::new(),
    });
    let report = world.merge_prefab_instances(
        &registry(),
        guid(PREFAB_GUID),
        &PrefabLibrary::new(),
        &readded_lib,
    );
    assert_eq!(report.instances, 1, "{report:?}");
    assert_eq!(
        local_x(&world, root),
        5.0,
        "the rebuild followed the re-added definition in place"
    );

    // The host now swaps the store to the re-added library, like
    // load_prefabs(.., true) does, and the editor exports the scene.
    world.world_mut().insert_resource(PrefabStore {
        library: Arc::new(library_copy(&readded_lib)),
        paths: BTreeMap::new(),
    });
    let exported = world
        .export_scene_file(&registry())
        .expect("export succeeds");
    let row = exported.node(1).expect("instance row");
    let overrides = &row.prefab.as_ref().expect("prefab ref").overrides;
    assert!(
        overrides.is_empty(),
        "an untouched instance exported with spurious overrides: {overrides:?}"
    );
}

#[test]
fn merge_rebuild_keeps_live_user_fields_when_the_readded_block_is_malformed() {
    let old_lib = library_with(&[(guid(PREFAB_GUID), base_prefab(0.0, 1.0, 10.0, 1.0))]);
    let new_lib = library_with(&[(
        guid(PREFAB_GUID),
        user_fields_prefab(json!({ "s": { "f": 1.0, "g": [1, 2] } })),
    )]);
    let scene = plain_scene_with_rows(&[plain_instance_row(
        1,
        0,
        "Instance",
        guid(PREFAB_GUID),
        vec![over(1, "UserFields", "s.f", json!(9.0))],
    )]);
    let mut world = spawn_world(&scene, &old_lib);
    let root = entity_of(&world, EntityHandle::Local(1));
    assert_eq!(user_number(&world, root, "s", "f"), Some(9.0));

    let report = world.merge_prefab_instances(
        &registry(),
        guid(PREFAB_GUID),
        &PrefabLibrary::new(),
        &new_lib,
    );
    assert_eq!(report.instances, 1, "{report:?}");
    assert_eq!(
        user_number(&world, root, "s", "f"),
        Some(9.0),
        "the rebuild wiped live user fields on a malformed block: {:?}",
        report.warnings
    );
    assert!(
        report
            .warnings
            .iter()
            .any(|line| line.contains("UserFields")),
        "the degraded block did not surface a warning: {:?}",
        report.warnings
    );
}

#[test]
fn merge_keeps_live_values_when_a_new_component_is_malformed() {
    let old_lib = library_with(&[(guid(PREFAB_GUID), base_prefab(0.0, 1.0, 10.0, 1.0))]);
    let mut broken_new = SceneFile::new(SceneKind::Prefab);
    let root = broken_new.add_root("Turret");
    broken_new
        .set_component(
            root,
            "Transform",
            json!({ "translation": "oops", "scale": [3.0, 1.0] }),
        )
        .expect("broken root transform");
    broken_new
        .set_component(root, "UserFields", json!({ "s": { "f": 2.0 } }))
        .expect("root user fields");
    let new_lib = library_with(&[(guid(PREFAB_GUID), broken_new)]);
    let scene = plain_scene_with_rows(&[plain_instance_row(
        1,
        0,
        "Instance",
        guid(PREFAB_GUID),
        vec![
            over(1, "Transform", "translation.x", json!(30.0)),
            over(1, "UserFields", "s.f", json!(9.0)),
        ],
    )]);
    let mut world = spawn_world(&scene, &old_lib);
    let root = entity_of(&world, EntityHandle::Local(1));

    let report = world.merge_prefab_instances(&registry(), guid(PREFAB_GUID), &old_lib, &new_lib);
    assert_eq!(report.instances, 1, "{report:?}");
    // The degraded Transform keeps the live translation (fail-soft).
    assert_eq!(
        local_x(&world, root),
        30.0,
        "a degraded regular component wiped live values"
    );
    // The valid UserFields in the same definition keeps the override.
    assert_eq!(
        user_number(&world, root, "s", "f"),
        Some(9.0),
        "the override under a valid new block was lost"
    );
}

type HostileMergeAttack<'a> = Box<dyn Fn(&mut EngineWorld) + 'a>;

#[test]
fn merge_never_unwinds_on_hostile_inputs() {
    let old_lib = library_with(&[(guid(PREFAB_GUID), base_prefab(0.0, 1.0, 10.0, 1.0))]);
    let new_lib = library_with(&[(guid(PREFAB_GUID), base_prefab(5.0, 2.0, 10.0, 2.0))]);
    let scene = plain_scene_with_rows(&[
        plain_instance_row(1, 0, "A", guid(PREFAB_GUID), Vec::new()),
        plain_instance_row(
            2,
            1,
            "B",
            guid(PREFAB_GUID),
            vec![over(1, "Transform", "translation.x", json!(30.0))],
        ),
    ]);

    let cases: Vec<(&str, HostileMergeAttack<'_>)> = vec![
        (
            "nil guid",
            Box::new(|world: &mut EngineWorld| {
                let _ =
                    world.merge_prefab_instances(&registry(), AssetGuid::nil(), &old_lib, &new_lib);
            }),
        ),
        (
            "empty old library",
            Box::new(|world: &mut EngineWorld| {
                let _ = world.merge_prefab_instances(
                    &registry(),
                    guid(PREFAB_GUID),
                    &PrefabLibrary::new(),
                    &new_lib,
                );
            }),
        ),
        (
            "empty new library",
            Box::new(|world: &mut EngineWorld| {
                let _ = world.merge_prefab_instances(
                    &registry(),
                    guid(PREFAB_GUID),
                    &old_lib,
                    &PrefabLibrary::new(),
                );
            }),
        ),
        (
            "identical libraries",
            Box::new(|world: &mut EngineWorld| {
                let _ = world.merge_prefab_instances(
                    &registry(),
                    guid(PREFAB_GUID),
                    &new_lib,
                    &new_lib,
                );
            }),
        ),
        (
            "repeated merges",
            Box::new(|world: &mut EngineWorld| {
                for _ in 0..3 {
                    let _ = world.merge_prefab_instances(
                        &registry(),
                        guid(PREFAB_GUID),
                        &old_lib,
                        &new_lib,
                    );
                }
            }),
        ),
    ];

    for (name, attack) in cases {
        let mut world = spawn_world(&scene, &old_lib);
        let outcome = catch_unwind(AssertUnwindSafe(|| attack(&mut world)));
        assert!(outcome.is_ok(), "hostile case {name} panicked");
    }
}

// ---------------------------------------------------------------------------
// Structural overrides across live merge
// ---------------------------------------------------------------------------

const STRUCTURAL_CLIP: &str = "018f0000-0000-7000-8000-0000000000c1";

fn structural_p_prefab() -> SceneFile {
    let mut prefab = SceneFile::new(SceneKind::Prefab);
    let root = prefab.add_root("PRoot");
    prefab
        .set_component(root, "Transform", json!({ "translation": [1.0, 2.0] }))
        .expect("root transform");
    prefab
        .set_component(
            root,
            "Animator",
            json!({ "clip": STRUCTURAL_CLIP, "speed": 1, "playing": true }),
        )
        .expect("root animator");
    let child = prefab.add_child(root, "PChild");
    prefab
        .set_component(child, "Transform", json!({ "translation": [10.0, 0.0] }))
        .expect("child transform");
    prefab
        .set_component(child, "Health", json!({ "current": 5.0, "max": 5.0 }))
        .expect("child health");
    prefab
}

fn structural_node(
    id: u32,
    parent: Option<u32>,
    name: &str,
    components: Map<String, Value>,
) -> SceneNode {
    SceneNode {
        id,
        parent,
        order: 0,
        name: name.to_owned(),
        visible: true,
        locked: false,
        components,
        cells: None,
        prefab: None,
        extra: Map::new(),
    }
}

fn structural_instance_row(
    added_nodes: Vec<SceneNode>,
    removed: Vec<RemovedComponent>,
) -> SceneNode {
    let mut prefab = prefab_ref(guid(PREFAB_GUID), Vec::new());
    prefab.added_nodes = added_nodes;
    prefab.removed_components = removed;
    SceneNode {
        id: 1,
        parent: None,
        order: 0,
        name: "Inst".to_owned(),
        visible: true,
        locked: false,
        components: Map::new(),
        cells: None,
        prefab: Some(prefab),
        extra: Map::new(),
    }
}

#[test]
fn merge_reclassifies_an_added_component_the_prefab_now_declares() {
    let registry = registry();
    let old_lib = library_with(&[(guid(PREFAB_GUID), structural_p_prefab())]);
    let scene = scene_with_rows(&[plain_instance_row(
        1,
        0,
        "Inst",
        guid(PREFAB_GUID),
        Vec::new(),
    )]);
    let mut world = spawn_scene(&scene, &old_lib);
    world
        .add_component(&registry, EntityHandle::Local(1), "SpriteColor")
        .expect("SpriteColor added");
    world
        .set_field(
            &registry,
            EntityHandle::Local(1),
            "SpriteColor",
            "r",
            FieldValue::U8(7),
        )
        .expect("r set");

    let mut new_prefab = structural_p_prefab();
    new_prefab
        .set_component(
            1,
            "SpriteColor",
            json!({ "r": 1, "g": 2, "b": 3, "a": 255 }),
        )
        .expect("prefab declares SpriteColor");
    let new_lib = library_with(&[(guid(PREFAB_GUID), new_prefab)]);
    let report = world.merge_prefab_instances(&registry, guid(PREFAB_GUID), &old_lib, &new_lib);
    assert_eq!(report.instances, 1, "{:?}", report.warnings);
    let root = entity_of(&world, EntityHandle::Local(1));
    assert_eq!(
        world
            .world()
            .get::<colina_engine::components::SpriteColor>(root)
            .map(|color| color.r),
        Some(7),
        "the added component keeps its live value across the merge"
    );

    world.world_mut().insert_resource(store_of(&new_lib));
    let (exported, export_warnings) = world
        .export_scene_file_with_warnings(&registry)
        .expect("exports");
    assert!(
        export_warnings.is_empty(),
        "export warnings: {export_warnings:?}"
    );
    let prefab = exported.node(1).unwrap().prefab.clone().unwrap();
    assert!(
        prefab
            .added_components
            .iter()
            .all(|entry| entry.component != "SpriteColor"),
        "the prefab-declared component is no longer an added override: {:?}",
        prefab.added_components
    );
    assert!(
        prefab
            .overrides
            .iter()
            .any(|entry| entry.component == "SpriteColor" && entry.field == "r"),
        "the live value becomes a property override: {:?}",
        prefab.overrides
    );
    let mut text = exported.to_json_string_pretty().expect("serializes");
    text.push('\n');
    let mut reloaded = EngineWorld::new();
    let reload_warnings = reloaded
        .spawn_scene_file(&text, AssetGuid::nil(), &new_lib)
        .expect("reloads")
        .warnings;
    assert!(reload_warnings.is_empty(), "{reload_warnings:?}");
    let root_after = entity_of(&reloaded, EntityHandle::Local(1));
    assert_eq!(
        reloaded
            .world()
            .get::<colina_engine::components::SpriteColor>(root_after)
            .map(|color| color.r),
        Some(7),
        "the value survives reload as an override"
    );
    reloaded.world_mut().insert_resource(store_of(&new_lib));
    let again = reloaded.export_scene_text(&registry).expect("re-exports");
    assert_eq!(text, again, "reclassified export round-trips");
}

#[test]
fn merge_keeps_a_fresh_prefab_component_removed_by_the_scene() {
    let registry = registry();
    let old_lib = library_with(&[(guid(PREFAB_GUID), structural_p_prefab())]);
    let scene = scene_with_rows(&[structural_instance_row(
        Vec::new(),
        vec![RemovedComponent {
            node: 2,
            component: "SpriteColor".to_owned(),
            extra: Map::new(),
        }],
    )]);
    let mut world = spawn_scene(&scene, &old_lib);
    let child = internal_entity(&world, entity_of(&world, EntityHandle::Local(1)), 2);
    assert!(
        world
            .world()
            .get::<colina_engine::components::SpriteColor>(child)
            .is_none(),
        "the removal applies at load even though the old prefab does not declare the component"
    );

    let mut new_prefab = structural_p_prefab();
    new_prefab
        .set_component(
            2,
            "SpriteColor",
            json!({ "r": 9, "g": 9, "b": 9, "a": 255 }),
        )
        .expect("prefab adds SpriteColor fresh");
    let new_lib = library_with(&[(guid(PREFAB_GUID), new_prefab)]);
    let report = world.merge_prefab_instances(&registry, guid(PREFAB_GUID), &old_lib, &new_lib);
    assert_eq!(report.instances, 1, "{:?}", report.warnings);
    assert!(
        world
            .world()
            .get::<colina_engine::components::SpriteColor>(child)
            .is_none(),
        "the removed component is not re-inserted by the merge"
    );
    assert!(
        world
            .world()
            .get::<colina_engine::PrefabRemovedComponents>(child)
            .is_some_and(|marker| marker.0.contains("SpriteColor")),
        "the restore record stays"
    );

    world.world_mut().insert_resource(store_of(&new_lib));
    let text = world.export_scene_text(&registry).expect("exports");
    let mut reloaded = EngineWorld::new();
    let reload_warnings = reloaded
        .spawn_scene_file(&text, AssetGuid::nil(), &new_lib)
        .expect("reloads")
        .warnings;
    assert!(reload_warnings.is_empty(), "{reload_warnings:?}");
    let root_after = entity_of(&reloaded, EntityHandle::Local(1));
    let child_after = internal_entity(&reloaded, root_after, 2);
    assert!(
        reloaded
            .world()
            .get::<colina_engine::components::SpriteColor>(child_after)
            .is_none(),
        "the removal survives save/reload"
    );
    reloaded.world_mut().insert_resource(store_of(&new_lib));
    let again = reloaded.export_scene_text(&registry).expect("re-exports");
    assert_eq!(text, again, "export round-trips");
}

#[test]
fn merge_moves_an_added_node_with_its_moved_internal_parent() {
    let registry = registry();
    let old_lib = library_with(&[(guid(PREFAB_GUID), structural_p_prefab())]);
    let scene = scene_with_rows(&[structural_instance_row(
        vec![structural_node(3, Some(2), "Visitor", Map::new())],
        Vec::new(),
    )]);
    let mut world = spawn_scene(&scene, &old_lib);

    let mut new_prefab = structural_p_prefab();
    let pivot = new_prefab.add_child(1, "Pivot");
    assert_eq!(pivot, 3, "the pivot takes id 3");
    {
        let node = new_prefab.node_mut(2).expect("node 2");
        node.name = "PChildRenamed".to_owned();
        node.parent = Some(pivot);
        node.order = 0;
    }
    let new_lib = library_with(&[(guid(PREFAB_GUID), new_prefab)]);
    let report = world.merge_prefab_instances(&registry, guid(PREFAB_GUID), &old_lib, &new_lib);
    assert_eq!(report.instances, 1, "{:?}", report.warnings);

    let root = entity_of(&world, EntityHandle::Local(1));
    let visitor = entity_of(&world, EntityHandle::Local(3));
    let p_child = internal_entity(&world, root, 2);
    assert_eq!(
        world.world().get::<ChildOf>(visitor).map(ChildOf::parent),
        Some(p_child),
        "the added node still hangs under its (moved) internal parent"
    );

    world.world_mut().insert_resource(store_of(&new_lib));
    let (exported, export_warnings) = world
        .export_scene_file_with_warnings(&registry)
        .expect("exports");
    assert!(
        export_warnings
            .iter()
            .any(|line| line.contains("collides with a prefab node id")),
        "{export_warnings:?}"
    );
    let prefab = exported.node(1).unwrap().prefab.clone().unwrap();
    assert_eq!(prefab.added_nodes.len(), 1, "{:?}", prefab.added_nodes);
    let exported_id = prefab.added_nodes[0].id;
    assert_ne!(exported_id, 3, "the colliding id is renumbered");
    assert_eq!(
        prefab.added_nodes[0].parent,
        Some(2),
        "the parent key stays the moved prefab node id"
    );
    let mut text = exported.to_json_string_pretty().expect("serializes");
    text.push('\n');
    let mut reloaded = EngineWorld::new();
    let reload_warnings = reloaded
        .spawn_scene_file(&text, AssetGuid::nil(), &new_lib)
        .expect("reloads")
        .warnings;
    assert!(reload_warnings.is_empty(), "{reload_warnings:?}");
    let visitor_after = entity_of(&reloaded, EntityHandle::Local(exported_id));
    let root_after = entity_of(&reloaded, EntityHandle::Local(1));
    assert_eq!(
        reloaded
            .world()
            .get::<ChildOf>(visitor_after)
            .map(ChildOf::parent),
        Some(internal_entity(&reloaded, root_after, 2)),
        "the added node reloads under the moved internal node"
    );
    reloaded.world_mut().insert_resource(store_of(&new_lib));
    let again = reloaded.export_scene_text(&registry).expect("re-exports");
    assert_eq!(text, again, "moved-parent export round-trips");
}

#[test]
fn merge_lifts_an_added_node_preserving_identity_and_round_trips() {
    let registry = registry();
    let old_lib = library_with(&[(guid(PREFAB_GUID), structural_p_prefab())]);
    let mut components = Map::new();
    components.insert("Transform".to_owned(), json!({ "translation": [7.0, 8.0] }));
    components.insert(
        "SpriteColor".to_owned(),
        json!({ "r": 5, "g": 6, "b": 7, "a": 255 }),
    );
    let scene = scene_with_rows(&[structural_instance_row(
        vec![structural_node(3, Some(2), "Visitor", components)],
        Vec::new(),
    )]);
    let mut world = spawn_scene(&scene, &old_lib);

    let visitor = entity_of(&world, EntityHandle::Local(3));
    let handle_before = handle_of(world.world(), visitor);
    let serial_before = world
        .world()
        .get::<OrderSerial>(visitor)
        .map(|serial| serial.0)
        .expect("visitor has an order serial");
    assert_eq!(
        world.world().get::<ChildOf>(visitor).map(ChildOf::parent),
        Some(internal_entity(
            &world,
            entity_of(&world, EntityHandle::Local(1)),
            2
        )),
    );

    let mut new_prefab = SceneFile::new(SceneKind::Prefab);
    let root = new_prefab.add_root("PRoot");
    new_prefab
        .set_component(root, "Transform", json!({ "translation": [1.0, 2.0] }))
        .expect("root transform");
    new_prefab
        .set_component(
            root,
            "Animator",
            json!({ "clip": STRUCTURAL_CLIP, "speed": 1, "playing": true }),
        )
        .expect("root animator");
    let new_lib = library_with(&[(guid(PREFAB_GUID), new_prefab)]);
    let report = world.merge_prefab_instances(&registry, guid(PREFAB_GUID), &old_lib, &new_lib);
    assert_eq!(report.instances, 1, "{:?}", report.warnings);
    let root_entity = entity_of(&world, EntityHandle::Local(1));
    assert!(
        world.world().get_entity(visitor).is_ok(),
        "the lifted visitor survives the merge"
    );
    assert_eq!(
        world.world().get::<ChildOf>(visitor).map(ChildOf::parent),
        Some(root_entity),
        "the visitor is lifted to the instance root"
    );
    assert_eq!(
        handle_of(world.world(), visitor),
        handle_before,
        "the selection handle survives the lift"
    );
    assert_eq!(
        world
            .world()
            .get::<OrderSerial>(visitor)
            .map(|serial| serial.0),
        Some(serial_before),
        "the sibling serial survives the lift"
    );
    let color = world
        .world()
        .get::<colina_engine::components::SpriteColor>(visitor)
        .expect("visitor keeps its components");
    assert_eq!(color.r, 5, "the visitor keeps its component values");

    let rows = inspect::node_rows(world.world());
    let root_handle = handle_of(world.world(), root_entity).to_text();
    let root_row = rows
        .iter()
        .find(|row| row.handle == root_handle)
        .expect("root row");
    let visitor_row = rows
        .iter()
        .find(|row| row.handle == handle_before.to_text())
        .expect("visitor row");
    assert_eq!(
        visitor_row.parent.as_deref(),
        Some(root_row.handle.as_str()),
        "the lifted visitor sits under the instance root in the node table"
    );

    world.world_mut().insert_resource(store_of(&new_lib));
    let text = world.export_scene_text(&registry).expect("exports");
    let mut reloaded = EngineWorld::new();
    let reload_warnings = reloaded
        .spawn_scene_file(&text, AssetGuid::nil(), &new_lib)
        .expect("reloads")
        .warnings;
    assert!(reload_warnings.is_empty(), "{reload_warnings:?}");
    let visitor_after = entity_of(&reloaded, EntityHandle::Local(3));
    let root_after = entity_of(&reloaded, EntityHandle::Local(1));
    assert_eq!(
        reloaded
            .world()
            .get::<ChildOf>(visitor_after)
            .map(ChildOf::parent),
        Some(root_after),
        "the visitor reloads under the instance root"
    );
    let again = reloaded.export_scene_text(&registry).expect("re-exports");
    assert_eq!(text, again, "lifted-child export round-trips");
}

#[test]
fn merge_lift_recomputes_effective_visibility() {
    let registry = registry();
    let mut old_prefab = SceneFile::new(SceneKind::Prefab);
    let root = old_prefab.add_root("PRoot");
    old_prefab
        .set_component(root, "Transform", json!({ "translation": [1.0, 2.0] }))
        .expect("root transform");
    let child = old_prefab.add_child(root, "PChild");
    old_prefab
        .set_component(child, "Transform", json!({ "translation": [10.0, 0.0] }))
        .expect("child transform");
    old_prefab.node_mut(child).expect("child node").visible = false;
    let old_lib = library_with(&[(guid(PREFAB_GUID), old_prefab)]);
    let scene = scene_with_rows(&[structural_instance_row(
        vec![structural_node(3, Some(2), "Visitor", Map::new())],
        Vec::new(),
    )]);
    let mut world = spawn_scene(&scene, &old_lib);
    let visitor = entity_of(&world, EntityHandle::Local(3));
    assert!(
        world
            .world()
            .get::<SceneNodeMeta>(visitor)
            .expect("visitor meta")
            .hidden,
        "precondition: the visitor sits under a hidden prefab node"
    );

    let mut new_prefab = SceneFile::new(SceneKind::Prefab);
    let root = new_prefab.add_root("PRoot");
    new_prefab
        .set_component(root, "Transform", json!({ "translation": [1.0, 2.0] }))
        .expect("root transform");
    let new_lib = library_with(&[(guid(PREFAB_GUID), new_prefab)]);
    let report = world.merge_prefab_instances(&registry, guid(PREFAB_GUID), &old_lib, &new_lib);
    assert_eq!(report.instances, 1, "{:?}", report.warnings);
    let root_entity = entity_of(&world, EntityHandle::Local(1));
    assert_eq!(
        world.world().get::<ChildOf>(visitor).map(ChildOf::parent),
        Some(root_entity),
        "the visitor is lifted to the instance root"
    );
    let meta = world
        .world()
        .get::<SceneNodeMeta>(visitor)
        .expect("visitor meta after lift");
    assert!(
        !meta.hidden,
        "a lifted node under the visible instance root must stop reporting hidden"
    );
}
