//! Authoring edit API: field writes across every field kind, component
//! add/remove with structure bumps, generated node spawn/despawn and the node-id
//! high-water mark. Every failure is checked to leave the world untouched.

use std::collections::BTreeMap;

use bevy_ecs::component::Component;
use bevy_ecs::entity::Entity;
use bevy_ecs::hierarchy::{ChildOf, Children};
use bevy_ecs::world::{EntityRef, EntityWorldMut, World};
use serde_json::{json, Map, Value};

use colina_engine::component::{
    ComponentCategory, ComponentDescriptor, ComponentRegistry, FieldKind, FieldSchema, FieldValue,
};
use colina_engine::pick::{handle_of, resolve_handle, resolve_handle_in};
use colina_engine::scene::{
    PrefabLibrary, PrefabRef, PrefabStore, SceneError, SceneFile, SceneKind, MAX_RESOLVED_NODES,
};
use colina_engine::{
    inspect, state_hash, AssetGuid, ComponentValues, EditError, EngineWorld, EntityHandle,
    EntityId, GlobalTransform, LocalTransform, NewNode, NodeRow, SceneNodeMeta, StateDigest,
};

const SAMPLE: &str = include_str!("fixtures/nodes.scene");
const PREFAB_GUID: &str = "018f0000-0000-7000-8000-0000000000aa";

/// Test-only string component: no builtin component has a writable string leaf.
#[derive(Component, Clone, Debug, PartialEq)]
struct Note(String);

fn note_descriptor() -> ComponentDescriptor {
    fn default_value() -> Value {
        json!({ "text": "" })
    }

    fn schema() -> &'static [FieldSchema] {
        static FIELDS: &[FieldSchema] = &[FieldSchema {
            name: "text",
            kind: FieldKind::String,
            required: true,
            read_only: false,
        }];
        FIELDS
    }

    fn read(_world: &World, entity: &EntityRef) -> Option<Vec<(&'static str, FieldValue)>> {
        entity
            .get::<Note>()
            .map(|note| vec![("text", FieldValue::String(note.0.clone()))])
    }

    fn write(entity: &mut EntityWorldMut, field: &str, value: FieldValue) -> Result<(), String> {
        match (field, value) {
            ("text", FieldValue::String(text)) => {
                let mut note = entity
                    .get_mut::<Note>()
                    .ok_or_else(|| "entity has no component \"Note\"".to_owned())?;
                note.0 = text;
                Ok(())
            }
            ("text", other) => Err(format!("\"text\" expects a string, got {other:?}")),
            (other, _) => Err(format!("\"Note\" has no writable field \"{other}\"")),
        }
    }

    fn insert(entity: &mut EntityWorldMut) -> Result<(), String> {
        entity.insert(Note(String::new()));
        Ok(())
    }

    fn remove(entity: &mut EntityWorldMut) {
        entity.remove::<Note>();
    }

    ComponentDescriptor {
        id: "Note",
        version: 1,
        default: default_value,
        schema,
        category: ComponentCategory::ScriptData,
        read,
        write,
        insert: Some(insert),
        remove: Some(remove),
        migrate: None,
    }
}

fn guid(text: &str) -> AssetGuid {
    AssetGuid::parse(text).expect("fixed guid literal parses")
}

fn text_registry() -> ComponentRegistry {
    let mut registry = ComponentRegistry::with_builtins();
    registry
        .register(note_descriptor())
        .expect("the test component registers once");
    registry
}

fn sample_world() -> EngineWorld {
    let mut world = EngineWorld::new();
    world
        .spawn_scene_file(SAMPLE, AssetGuid::nil(), &PrefabLibrary::new())
        .expect("the sample scene loads");
    world
}

/// One prefab with a root (id 1) and one child (id 2).
fn prefab_library() -> (PrefabLibrary, AssetGuid) {
    let prefab_guid = guid(PREFAB_GUID);
    let mut prefab = SceneFile::new(SceneKind::Prefab);
    let root = prefab.add_root("PrefabRoot");
    prefab
        .set_component(root, "Transform", json!({ "translation": [1.0, 2.0] }))
        .expect("root transform");
    let child = prefab.add_child(root, "PrefabChild");
    prefab
        .set_component(child, "Transform", json!({ "translation": [3.0, 4.0] }))
        .expect("child transform");
    let mut library = PrefabLibrary::new();
    library
        .insert(prefab_guid, prefab)
        .expect("the fixture prefab registers");
    (library, prefab_guid)
}

fn small_scene(next_local_id: u32) -> String {
    format!(
        concat!(
            r#"{{"format":"colina","version":1,"kind":"scene","next_local_id":{next_local_id},"#,
            r#""nodes":[{{"id":1,"parent":null,"order":0,"name":"Small","components":{{}}}}]}}"#,
        ),
        next_local_id = next_local_id
    )
}

fn components(
    world: &EngineWorld,
    registry: &ComponentRegistry,
    handle: EntityHandle,
) -> Vec<ComponentValues> {
    inspect::entity_components(world.world(), registry, handle)
        .unwrap_or_else(|| panic!("handle {} is live", handle.to_text()))
}

fn has_component(
    world: &EngineWorld,
    registry: &ComponentRegistry,
    handle: EntityHandle,
    component: &str,
) -> bool {
    inspect::entity_components(world.world(), registry, handle)
        .is_some_and(|values| values.iter().any(|values| values.id == component))
}

fn leaf(
    world: &EngineWorld,
    registry: &ComponentRegistry,
    handle: EntityHandle,
    component: &str,
    field: &str,
) -> FieldValue {
    let values = components(world, registry, handle);
    let values = values
        .iter()
        .find(|values| values.id == component)
        .unwrap_or_else(|| panic!("component {component} is present"));
    values
        .fields
        .get(field)
        .unwrap_or_else(|| panic!("{component} has a {field} field"))
        .clone()
        .unwrap_or_else(|| panic!("{component}.{field} has a value"))
}

fn f32_leaf(
    world: &EngineWorld,
    registry: &ComponentRegistry,
    handle: EntityHandle,
    component: &str,
    field: &str,
) -> f32 {
    match leaf(world, registry, handle, component, field) {
        FieldValue::F32(value) => value,
        other => panic!("{component}.{field} is an f32, got {other:?}"),
    }
}

fn assert_close(actual: f32, expected: f32, what: &str) {
    assert!(
        (actual - expected).abs() < 1e-3,
        "{what}: {actual} != {expected}"
    );
}

fn global_position(world: &EngineWorld, handle: EntityHandle) -> (f32, f32) {
    let entity = resolve_handle(world.world(), handle).expect("the handle is live");
    let global = world
        .world()
        .get::<GlobalTransform>(entity)
        .expect("the node has a global transform");
    let translation = global.translation();
    (translation.x, translation.y)
}

/// Everything a failed edit must leave untouched: node table, component reads
/// of the touched nodes, structure version, node-id mark and the state digest.
#[derive(Debug, PartialEq)]
struct WorldView {
    rows: Vec<NodeRow>,
    revision: u64,
    next_id: u32,
    arena: Option<Vec<ComponentValues>>,
    turret: Option<Vec<ComponentValues>>,
    hash: StateDigest,
}

fn view(world: &EngineWorld, registry: &ComponentRegistry) -> WorldView {
    WorldView {
        rows: inspect::node_rows(world.world()),
        revision: world.structure_rev(),
        next_id: world.next_node_id(),
        arena: inspect::entity_components(world.world(), registry, EntityHandle::Local(2)),
        turret: inspect::entity_components(world.world(), registry, EntityHandle::Local(5)),
        hash: state_hash(world.world()).expect("the fixture world hashes cleanly"),
    }
}

#[test]
fn every_field_kind_writes_and_reads_back() {
    let registry = text_registry();
    let mut world = sample_world();
    let handle = EntityHandle::Local(5);
    world
        .add_component(&registry, handle, "Note")
        .expect("the string component adds");

    let cases: &[(&str, &str, FieldValue)] = &[
        ("Transform", "scale.x", FieldValue::F32(1.5)),
        ("Transform", "translation.x", FieldValue::F32(12.5)),
        ("Transform", "translation.y", FieldValue::F32(-4.5)),
        ("RenderOrder", "y_sort", FieldValue::Bool(true)),
        ("RenderOrder", "layer", FieldValue::I16(3)),
        ("RenderOrder", "z", FieldValue::I32(-7)),
        ("Team", "value", FieldValue::U8(5)),
        ("Note", "text", FieldValue::String("hello".to_owned())),
    ];
    for (component, field, value) in cases {
        world
            .set_field(&registry, handle, component, field, value.clone())
            .unwrap_or_else(|error| panic!("{component}.{field} writes: {error}"));
        assert_eq!(
            leaf(&world, &registry, handle, component, field),
            value.clone(),
            "{component}.{field} reads back the written value"
        );
    }
}

type Failure = fn(&mut EngineWorld, &ComponentRegistry) -> EditError;

#[test]
fn failed_edits_leave_the_world_untouched() {
    let registry = ComponentRegistry::with_builtins();
    let mut world = sample_world();
    let cases: &[(&str, Failure)] = &[
        ("set: no live entity", |world, registry| {
            world
                .set_field(
                    registry,
                    EntityHandle::Local(999),
                    "Transform",
                    "translation.x",
                    FieldValue::F32(1.0),
                )
                .unwrap_err()
        }),
        ("set: unknown component", |world, registry| {
            world
                .set_field(
                    registry,
                    EntityHandle::Local(5),
                    "NoSuchComponent",
                    "value",
                    FieldValue::F32(1.0),
                )
                .unwrap_err()
        }),
        ("set: absent component", |world, registry| {
            world
                .set_field(
                    registry,
                    EntityHandle::Local(2),
                    "Velocity",
                    "value.x",
                    FieldValue::F32(1.0),
                )
                .unwrap_err()
        }),
        ("set: read-only leaf", |world, registry| {
            world
                .set_field(
                    registry,
                    EntityHandle::Local(5),
                    "Transform",
                    "world_translation.x",
                    FieldValue::F32(1.0),
                )
                .unwrap_err()
        }),
        ("set: unknown leaf", |world, registry| {
            world
                .set_field(
                    registry,
                    EntityHandle::Local(5),
                    "Transform",
                    "translation",
                    FieldValue::F32(1.0),
                )
                .unwrap_err()
        }),
        ("set: kind mismatch", |world, registry| {
            world
                .set_field(
                    registry,
                    EntityHandle::Local(5),
                    "RenderOrder",
                    "z",
                    FieldValue::F32(1.0),
                )
                .unwrap_err()
        }),
        ("add: no live entity", |world, registry| {
            world
                .add_component(registry, EntityHandle::Local(999), "Team")
                .unwrap_err()
        }),
        ("add: unknown component", |world, registry| {
            world
                .add_component(registry, EntityHandle::Local(5), "NoSuchComponent")
                .unwrap_err()
        }),
        ("add: not attachable", |world, registry| {
            world
                .add_component(registry, EntityHandle::Local(5), "Transform")
                .unwrap_err()
        }),
        ("add: already present", |world, registry| {
            world
                .add_component(registry, EntityHandle::Local(5), "Team")
                .unwrap_err()
        }),
        ("remove: no live entity", |world, registry| {
            world
                .remove_component(registry, EntityHandle::Local(999), "Team")
                .unwrap_err()
        }),
        ("remove: unknown component", |world, registry| {
            world
                .remove_component(registry, EntityHandle::Local(5), "NoSuchComponent")
                .unwrap_err()
        }),
        ("remove: not attachable", |world, registry| {
            world
                .remove_component(registry, EntityHandle::Local(5), "Transform")
                .unwrap_err()
        }),
        ("remove: absent component", |world, registry| {
            world
                .remove_component(registry, EntityHandle::Local(5), "Health")
                .unwrap_err()
        }),
        ("despawn: no live entity", |world, _registry| {
            world.despawn_node(EntityHandle::Local(999)).unwrap_err()
        }),
        ("spawn: node id in use", |world, _registry| {
            world
                .spawn_node(
                    NewNode {
                        id: 2,
                        name: "Clash".to_owned(),
                        prefab: None,
                    },
                    &PrefabLibrary::new(),
                )
                .unwrap_err()
        }),
    ];

    for (label, fail) in cases {
        let before = view(&world, &registry);
        let error = fail(&mut world, &registry);
        assert!(
            !error.to_string().is_empty(),
            "{label}: the error carries text"
        );
        assert_eq!(
            view(&world, &registry),
            before,
            "{label}: a failed edit must leave the world untouched"
        );
    }
}

#[test]
fn writing_a_parent_transform_updates_descendant_world_reads_immediately() {
    let registry = ComponentRegistry::with_builtins();
    let mut world = sample_world();
    let arena = EntityHandle::Local(2);
    let turret = EntityHandle::Local(3);

    world
        .set_field(
            &registry,
            arena,
            "Transform",
            "translation.x",
            FieldValue::F32(100.0),
        )
        .expect("the parent local x writes");
    assert_eq!(
        leaf(&world, &registry, arena, "Transform", "world_translation.x"),
        FieldValue::F32(100.0),
        "the parent world read is fresh"
    );
    assert_eq!(
        leaf(
            &world,
            &registry,
            turret,
            "Transform",
            "world_translation.x"
        ),
        FieldValue::F32(-100.0),
        "100 + 2 * -100"
    );
    assert_eq!(
        leaf(
            &world,
            &registry,
            turret,
            "Transform",
            "world_translation.y"
        ),
        FieldValue::F32(360.0)
    );

    world
        .set_field(
            &registry,
            arena,
            "Transform",
            "rotation",
            FieldValue::F32(0.5),
        )
        .expect("the parent rotation writes");
    assert_close(
        f32_leaf(&world, &registry, arena, "Transform", "world_rotation"),
        0.5,
        "parent world rotation",
    );
    let cos = libm::cosf(0.5);
    let sin = libm::sinf(0.5);
    assert_close(
        f32_leaf(
            &world,
            &registry,
            turret,
            "Transform",
            "world_translation.x",
        ),
        100.0 - 200.0 * cos,
        "descendant world x after the parent rotation",
    );
    assert_close(
        f32_leaf(
            &world,
            &registry,
            turret,
            "Transform",
            "world_translation.y",
        ),
        360.0 - 200.0 * sin,
        "descendant world y after the parent rotation",
    );

    world
        .set_field(
            &registry,
            arena,
            "Transform",
            "scale.x",
            FieldValue::F32(3.0),
        )
        .expect("the parent local scale writes");
    assert_close(
        f32_leaf(
            &world,
            &registry,
            turret,
            "Transform",
            "world_translation.x",
        ),
        100.0 - 300.0 * cos,
        "descendant world x after the parent scale",
    );
    assert_close(
        f32_leaf(&world, &registry, turret, "Transform", "world_scale.x"),
        3.0,
        "descendant world scale",
    );
}

#[test]
fn added_components_start_at_their_defaults() {
    let cases: &[(&str, &[(&str, FieldValue)])] = &[
        (
            "SpriteTexture",
            &[
                (
                    "guid",
                    FieldValue::String("00000000-0000-0000-0000-000000000000".to_owned()),
                ),
                ("region", FieldValue::I32(0)),
            ],
        ),
        ("Team", &[("value", FieldValue::U8(1))]),
        (
            "SpriteColor",
            &[
                ("r", FieldValue::U8(255)),
                ("g", FieldValue::U8(255)),
                ("b", FieldValue::U8(255)),
                ("a", FieldValue::U8(255)),
            ],
        ),
        (
            "Health",
            &[
                ("current", FieldValue::F32(10.0)),
                ("max", FieldValue::F32(10.0)),
            ],
        ),
        (
            "Velocity",
            &[
                ("value.x", FieldValue::F32(0.0)),
                ("value.y", FieldValue::F32(0.0)),
            ],
        ),
        ("Player", &[]),
        ("Monster", &[]),
        ("Hitbox", &[]),
    ];

    for (component, defaults) in cases {
        let mut world = EngineWorld::new();
        let registry = ComponentRegistry::with_builtins();
        // A bare runtime entity starts with no components at all.
        let entity = world.world_mut().spawn_empty().id();
        let handle = EntityHandle::Runtime(EntityId::from_entity(entity));
        assert!(
            !has_component(&world, &registry, handle, component),
            "{component} is absent before the add"
        );

        world
            .add_component(&registry, handle, component)
            .unwrap_or_else(|error| panic!("{component} adds: {error}"));
        assert!(
            has_component(&world, &registry, handle, component),
            "{component} is present after the add"
        );
        for (field, expected) in *defaults {
            assert_eq!(
                leaf(&world, &registry, handle, component, field),
                expected.clone(),
                "{component}.{field} starts at its default"
            );
        }
        if *component == "SpriteTexture" {
            assert_eq!(
                leaf(&world, &registry, handle, "Team", "value"),
                FieldValue::U8(1),
                "a sprite gets the default team"
            );
        }

        world
            .remove_component(&registry, handle, component)
            .unwrap_or_else(|error| panic!("{component} removes: {error}"));
        assert!(
            !has_component(&world, &registry, handle, component),
            "{component} is absent after the remove"
        );
    }
}

#[test]
fn component_set_changes_bump_the_structure_revision_and_the_sprite_columns() {
    let mut world = sample_world();
    let registry = ComponentRegistry::with_builtins();
    let handle = EntityHandle::Local(8);
    let entity: Entity = resolve_handle(world.world(), handle).expect("local:8 is live");
    world.refresh_sprites();
    assert_eq!(
        world.sprites().row_of(entity),
        None,
        "the node has no sprite row yet"
    );
    let revision = world.structure_rev();

    world
        .add_component(&registry, handle, "Team")
        .expect("the sprite marker adds");
    assert_eq!(
        world.structure_rev(),
        revision + 1,
        "one add bumps the structure version once"
    );
    world.refresh_sprites();
    assert!(
        world.sprites().row_of(entity).is_some(),
        "the added sprite enters the columns"
    );

    world
        .remove_component(&registry, handle, "Team")
        .expect("the sprite marker removes");
    assert_eq!(
        world.structure_rev(),
        revision + 2,
        "one remove bumps the structure version once"
    );
    world.refresh_sprites();
    assert_eq!(
        world.sprites().row_of(entity),
        None,
        "the removed sprite leaves the columns"
    );
}

#[test]
fn spawn_node_appends_an_identity_root() {
    let mut world = EngineWorld::new();
    let registry = ComponentRegistry::with_builtins();
    assert_eq!(world.next_node_id(), 1);

    let report = world
        .spawn_node(
            NewNode {
                id: 1,
                name: "Empty".to_owned(),
                prefab: None,
            },
            &PrefabLibrary::new(),
        )
        .expect("the generated node spawns");
    assert_eq!(report.nodes, 1);
    assert!(report.warnings.is_empty());
    assert_eq!(world.next_node_id(), 2);

    let handle = EntityHandle::Local(1);
    assert!(
        resolve_handle(world.world(), handle).is_some(),
        "the local handle resolves"
    );
    for (component, field, expected) in [
        ("Transform", "translation.x", FieldValue::F32(0.0)),
        ("Transform", "translation.y", FieldValue::F32(0.0)),
        ("Transform", "rotation", FieldValue::F32(0.0)),
        ("Transform", "scale.x", FieldValue::F32(1.0)),
        ("Transform", "scale.y", FieldValue::F32(1.0)),
        ("RenderOrder", "layer", FieldValue::I16(0)),
        ("RenderOrder", "z", FieldValue::I32(0)),
        ("RenderOrder", "y_sort", FieldValue::Bool(false)),
        ("SceneNode", "name", FieldValue::String("Empty".to_owned())),
    ] {
        assert_eq!(
            leaf(&world, &registry, handle, component, field),
            expected,
            "{component}.{field} carries the spawn default"
        );
    }

    let rows = inspect::node_rows(world.world());
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].handle, "local:1");
    assert_eq!(rows[0].parent, None);
    assert_eq!(rows[0].name.as_deref(), Some("Empty"));
    assert_eq!(rows[0].order, 0);

    world
        .spawn_node(
            NewNode {
                id: 2,
                name: "Second".to_owned(),
                prefab: None,
            },
            &PrefabLibrary::new(),
        )
        .expect("the second node spawns");
    let rows = inspect::node_rows(world.world());
    let roots: Vec<&NodeRow> = rows.iter().filter(|row| row.parent.is_none()).collect();
    assert_eq!(
        roots.iter().map(|row| row.order).collect::<Vec<u32>>(),
        vec![0, 1],
        "the new root sorts after the existing one"
    );
    assert_eq!(roots[1].handle, "local:2");
}

#[test]
fn spawn_node_follows_the_existing_root_order() {
    let mut world = sample_world();
    assert_eq!(world.next_node_id(), 9, "the sample's high-water mark");

    let report = world
        .spawn_node(
            NewNode {
                id: 9,
                name: "Added".to_owned(),
                prefab: None,
            },
            &PrefabLibrary::new(),
        )
        .expect("the generated node spawns");
    assert_eq!(report.nodes, 1);
    assert_eq!(world.next_node_id(), 10);

    let rows = inspect::node_rows(world.world());
    let added = rows
        .iter()
        .find(|row| row.handle == "local:9")
        .expect("the generated node is in the table");
    assert_eq!(added.parent, None);
    assert_eq!(added.name.as_deref(), Some("Added"));
    assert_eq!(added.order, 17, "16 is the largest root order");
    let root_orders: Vec<u32> = rows
        .iter()
        .filter(|row| row.parent.is_none())
        .map(|row| row.order)
        .collect();
    assert_eq!(root_orders, vec![0, 0, 16, 17]);
}

#[test]
fn spawn_node_expands_a_registered_prefab() {
    let mut world = EngineWorld::new();
    let registry = ComponentRegistry::with_builtins();
    let (library, prefab_guid) = prefab_library();

    let report = world
        .spawn_node(
            NewNode {
                id: 3,
                name: "Instance".to_owned(),
                prefab: Some(prefab_guid),
            },
            &library,
        )
        .expect("the prefab instance spawns");
    assert_eq!(report.nodes, 2, "the prefab root and its child");
    assert!(report.warnings.is_empty());
    assert_eq!(world.next_node_id(), 4);

    let root = EntityHandle::Local(3);
    assert!(resolve_handle(world.world(), root).is_some());
    assert_eq!(
        leaf(&world, &registry, root, "SceneNode", "name"),
        FieldValue::String("Instance".to_owned())
    );
    assert_eq!(
        leaf(&world, &registry, root, "Transform", "translation.x"),
        FieldValue::F32(1.0),
        "the prefab root components land on the instance"
    );

    let child_entity = resolve_handle_in(world.world(), prefab_guid, EntityHandle::Local(2))
        .expect("the prefab-declared child keeps its prefab source id");
    let child = handle_of(world.world(), child_entity);
    assert!(
        matches!(child, EntityHandle::Runtime(_)),
        "a prefab-internal child gets an entity handle, got {child:?}"
    );
    assert_eq!(
        leaf(&world, &registry, child, "Transform", "translation.y"),
        FieldValue::F32(4.0)
    );
    let rows = inspect::node_rows(world.world());
    let child_row = rows
        .iter()
        .find(|row| row.handle == child.to_text())
        .expect("the child is in the table");
    assert_eq!(child_row.parent.as_deref(), Some("local:3"));
}

#[test]
fn spawn_node_with_a_missing_prefab_keeps_the_placeholder() {
    let mut world = EngineWorld::new();
    let registry = ComponentRegistry::with_builtins();
    let report = world
        .spawn_node(
            NewNode {
                id: 5,
                name: "GhostPrefab".to_owned(),
                prefab: Some(guid(PREFAB_GUID)),
            },
            &PrefabLibrary::new(),
        )
        .expect("a missing prefab degrades to a placeholder");
    assert_eq!(report.nodes, 1);
    assert_eq!(report.warnings.len(), 1);
    assert!(
        report.warnings[0].contains("is missing"),
        "warning text: {:?}",
        report.warnings
    );

    let handle = EntityHandle::Local(5);
    assert!(resolve_handle(world.world(), handle).is_some());
    assert_eq!(
        leaf(&world, &registry, handle, "SceneNode", "name"),
        FieldValue::String("GhostPrefab".to_owned())
    );
    assert_eq!(
        leaf(&world, &registry, handle, "Transform", "translation.x"),
        FieldValue::F32(0.0)
    );
    assert_eq!(world.next_node_id(), 6);
}

#[test]
fn despawn_node_removes_the_node_and_its_descendants() {
    let mut world = EngineWorld::new();
    let (library, prefab_guid) = prefab_library();
    world
        .spawn_node(
            NewNode {
                id: 3,
                name: "Doomed".to_owned(),
                prefab: Some(prefab_guid),
            },
            &library,
        )
        .expect("the prefab instance spawns");
    assert_eq!(inspect::node_rows(world.world()).len(), 2);
    let before = world.entity_count();

    world
        .despawn_node(EntityHandle::Local(3))
        .expect("a live node despawns");
    assert!(
        resolve_handle(world.world(), EntityHandle::Local(3)).is_none(),
        "the node handle no longer resolves"
    );
    assert!(
        resolve_handle(world.world(), EntityHandle::Local(2)).is_none(),
        "the descendant is gone too"
    );
    assert!(inspect::node_rows(world.world()).is_empty());
    assert_eq!(world.entity_count(), before - 2);

    assert_eq!(
        world.despawn_node(EntityHandle::Local(3)),
        Err(EditError::NoLiveEntity(EntityHandle::Local(3)))
    );
}

/// Every live prefab-internal child named by the prefab file (`id`), with its
/// authored local x.
fn prefab_children(world: &EngineWorld, id: u32) -> Vec<(Entity, f32)> {
    world
        .world()
        .iter_entities()
        .filter_map(|entity_ref| {
            let meta = entity_ref.get::<SceneNodeMeta>()?;
            if meta.source_id != id {
                return None;
            }
            let x = entity_ref.get::<LocalTransform>()?.translation.x;
            Some((entity_ref.id(), x))
        })
        .collect()
}

#[test]
fn two_prefab_instances_make_their_internal_handle_ambiguous() {
    let registry = ComponentRegistry::with_builtins();
    let (library, prefab_guid) = prefab_library();
    let mut world = EngineWorld::new();
    for id in [3, 4] {
        world
            .spawn_node(
                NewNode {
                    id,
                    name: format!("Instance{id}"),
                    prefab: Some(prefab_guid),
                },
                &library,
            )
            .expect("the prefab instance spawns");
    }
    let handle = EntityHandle::Local(2);
    let before = prefab_children(&world, 2);
    assert_eq!(before.len(), 2, "both instances keep their own child copy");
    assert!(
        before.iter().all(|(_, x)| *x == 3.0),
        "the prefab's authored x is 3: {before:?}"
    );

    let err = world
        .set_field(
            &registry,
            handle,
            "Transform",
            "translation.x",
            FieldValue::F32(9.0),
        )
        .expect_err("an ambiguous handle is refused");
    assert_eq!(err, EditError::NoLiveEntity(handle));
    assert!(
        inspect::entity_components(world.world(), &registry, handle).is_none(),
        "the read path refuses an ambiguous handle too"
    );
    assert_eq!(
        prefab_children(&world, 2),
        before,
        "a refused edit leaves every instance untouched"
    );
}

#[test]
fn a_single_prefab_instance_keeps_its_internal_handle_live() {
    let registry = ComponentRegistry::with_builtins();
    let (library, prefab_guid) = prefab_library();
    let mut world = EngineWorld::new();
    world
        .spawn_node(
            NewNode {
                id: 3,
                name: "Instance".to_owned(),
                prefab: Some(prefab_guid),
            },
            &library,
        )
        .expect("the prefab instance spawns");
    let local = EntityHandle::Local(2);
    let entity =
        resolve_handle_in(world.world(), prefab_guid, local).expect("the instance's child is live");
    let handle = handle_of(world.world(), entity);
    assert!(
        matches!(handle, EntityHandle::Runtime(_)),
        "a prefab-internal node answers its entity handle, got {handle:?}"
    );
    assert_eq!(
        resolve_handle(world.world(), handle),
        Some(entity),
        "the entity handle resolves the child"
    );
    assert_eq!(
        resolve_handle(world.world(), local),
        None,
        "the prefab-local id is not a scene row handle"
    );
    assert_eq!(
        resolve_handle_in(world.world(), prefab_guid, local),
        Some(entity),
        "the asset-aware lookup names the same child"
    );

    world
        .set_field(
            &registry,
            handle,
            "Transform",
            "translation.x",
            FieldValue::F32(9.0),
        )
        .expect("an unambiguous handle still edits");
    assert_eq!(
        world
            .world()
            .get::<LocalTransform>(entity)
            .expect("the child carries a local transform")
            .translation
            .x,
        9.0
    );
}

#[test]
fn local_id_allocator_tracks_loads_and_spawns() {
    let mut world = EngineWorld::new();
    assert_eq!(world.next_node_id(), 1, "a new world starts at 1");

    let small = small_scene(5);
    world
        .spawn_scene_file(&small, AssetGuid::nil(), &PrefabLibrary::new())
        .expect("the small scene loads");
    assert_eq!(world.next_node_id(), 5);
    world
        .spawn_scene_file(SAMPLE, AssetGuid::nil(), &PrefabLibrary::new())
        .expect("the sample scene loads");
    assert_eq!(world.next_node_id(), 9, "the larger mark wins");
    world
        .spawn_scene_file(&small, AssetGuid::nil(), &PrefabLibrary::new())
        .expect("the small scene loads again");
    assert_eq!(
        world.next_node_id(),
        9,
        "a later scene never lowers the mark"
    );

    world
        .spawn_node(
            NewNode {
                id: 9,
                name: "Nine".to_owned(),
                prefab: None,
            },
            &PrefabLibrary::new(),
        )
        .expect("node 9 spawns");
    assert_eq!(world.next_node_id(), 10, "the mark moves past the used id");
    world
        .spawn_node(
            NewNode {
                id: 20,
                name: "Twenty".to_owned(),
                prefab: None,
            },
            &PrefabLibrary::new(),
        )
        .expect("node 20 spawns");
    assert_eq!(world.next_node_id(), 21, "a jump id advances past itself");

    let mut reverse = EngineWorld::new();
    reverse
        .spawn_scene_file(SAMPLE, AssetGuid::nil(), &PrefabLibrary::new())
        .expect("the sample scene loads");
    reverse
        .spawn_scene_file(&small, AssetGuid::nil(), &PrefabLibrary::new())
        .expect("the small scene loads");
    assert_eq!(
        reverse.next_node_id(),
        9,
        "load order does not change the maximum"
    );
}

#[test]
fn edited_worlds_still_hash() {
    let mut world = sample_world();
    let registry = ComponentRegistry::with_builtins();
    state_hash(world.world()).expect("a loaded scene hashes cleanly");

    world
        .set_field(
            &registry,
            EntityHandle::Local(5),
            "Transform",
            "translation.x",
            FieldValue::F32(1.5),
        )
        .expect("the field edit applies");
    state_hash(world.world()).expect("a field edit stays hashable");

    world
        .add_component(&registry, EntityHandle::Local(5), "Health")
        .expect("the component adds");
    state_hash(world.world()).expect("an added component stays hashable");

    world
        .remove_component(&registry, EntityHandle::Local(5), "Velocity")
        .expect("the component removes");
    state_hash(world.world()).expect("a removed component stays hashable");

    world
        .spawn_node(
            NewNode {
                id: 9,
                name: "Hashable".to_owned(),
                prefab: None,
            },
            &PrefabLibrary::new(),
        )
        .expect("the generated node spawns");
    state_hash(world.world()).expect("a generated node stays hashable");

    world
        .despawn_node(EntityHandle::Local(8))
        .expect("the node despawns");
    state_hash(world.world()).expect("a despawned node stays hashable");
}

#[test]
fn scene_node_name_and_flags_write_through_the_registry() {
    let registry = ComponentRegistry::with_builtins();
    let mut world = sample_world();
    let turret = EntityHandle::Local(5);

    world
        .set_field(
            &registry,
            turret,
            "SceneNode",
            "name",
            FieldValue::String("Turret Renamed".to_owned()),
        )
        .expect("the name is writable");
    assert_eq!(
        leaf(&world, &registry, turret, "SceneNode", "name"),
        FieldValue::String("Turret Renamed".to_owned())
    );
    assert!(
        inspect::node_rows(world.world())
            .iter()
            .any(|row| row.handle == turret.to_text()
                && row.name.as_deref() == Some("Turret Renamed"))
    );

    world
        .set_field(
            &registry,
            turret,
            "SceneNode",
            "locked",
            FieldValue::Bool(true),
        )
        .expect("the lock is writable");
    assert_eq!(
        leaf(&world, &registry, turret, "SceneNode", "locked"),
        FieldValue::Bool(true)
    );
    assert!(world.pick(840.0, 360.0) != Some(resolve_handle(world.world(), turret).unwrap()));
}

#[test]
fn hiding_a_node_hides_its_subtree_from_draw_and_pick() {
    let registry = ComponentRegistry::with_builtins();
    let mut world = sample_world();
    world.refresh_sprites();
    let arena = EntityHandle::Local(2);
    let sprites = world.sprites().len();
    assert_eq!(sprites, 3, "the fixture draws three sprites");
    assert!(world.pick(840.0, 360.0).is_some());

    world
        .set_field(
            &registry,
            arena,
            "SceneNode",
            "visible",
            FieldValue::Bool(false),
        )
        .expect("the eye is writable");
    world.refresh_sprites();
    assert_eq!(
        leaf(&world, &registry, arena, "SceneNode", "visible"),
        FieldValue::Bool(false)
    );
    // Arena plus its three children carry every fixture sprite; a hidden root
    // hides the whole subtree, so the draw list is empty.
    assert_eq!(
        world.sprites().len(),
        0,
        "the hidden subtree leaves the columns"
    );
    assert!(world.render_index().is_empty());
    assert_eq!(world.pick(840.0, 360.0), None);

    world
        .set_field(
            &registry,
            arena,
            "SceneNode",
            "visible",
            FieldValue::Bool(true),
        )
        .expect("the eye writes back");
    world.refresh_sprites();
    assert_eq!(world.sprites().len(), 3);
    assert!(world.pick(840.0, 360.0).is_some());
}

#[test]
fn export_rewrites_node_name_and_flags() {
    let registry = ComponentRegistry::with_builtins();
    let mut world = sample_world();
    let arena = EntityHandle::Local(2);
    world
        .set_field(
            &registry,
            arena,
            "SceneNode",
            "name",
            FieldValue::String("Arena Renamed".to_owned()),
        )
        .expect("rename");
    world
        .set_field(
            &registry,
            arena,
            "SceneNode",
            "visible",
            FieldValue::Bool(false),
        )
        .expect("hide");
    world
        .set_field(
            &registry,
            arena,
            "SceneNode",
            "locked",
            FieldValue::Bool(true),
        )
        .expect("lock");

    let text = world.export_scene_text(&registry).expect("export succeeds");
    let file = SceneFile::from_json_str(&text).expect("the export parses");
    let row = file.node(2).expect("node 2 stays exported");
    assert_eq!(row.name, "Arena Renamed");
    assert!(!row.visible);
    assert!(row.locked);
}

#[test]
fn despawn_tombstones_source_rows_and_restore_brings_the_subtree_back() {
    let registry = ComponentRegistry::with_builtins();
    let mut world = sample_world();
    let arena = EntityHandle::Local(2);
    world
        .despawn_node(arena)
        .expect("the arena subtree despawns");
    assert!(resolve_handle(world.world(), arena).is_none());
    assert!(resolve_handle(world.world(), EntityHandle::Local(5)).is_none());

    // Undo before any save: the source document still declares the subtree.
    world
        .restore_node(arena, &PrefabLibrary::new())
        .expect("the subtree restores");
    assert!(resolve_handle(world.world(), arena).is_some());
    assert_eq!(
        f32_leaf(&world, &registry, arena, "Transform", "scale.x"),
        2.0,
        "the restored root keeps its authored scale"
    );
    assert_eq!(
        leaf(
            &world,
            &registry,
            EntityHandle::Local(5),
            "SceneNode",
            "name"
        ),
        FieldValue::String("Turret B".to_owned())
    );

    // Delete again and export: the document drops the tombstoned rows. The
    // export itself is pure; only a successful write plus commit moves the
    // source, so this call does not change the restore base.
    world
        .despawn_node(arena)
        .expect("the arena subtree despawns again");
    let text = world.export_scene_text(&registry).expect("export succeeds");
    let file = SceneFile::from_json_str(&text).expect("the export parses");
    for id in [2, 3, 5, 8] {
        assert!(file.node(id).is_none(), "node {id} is tombstoned");
    }
    assert!(file.node(6).is_some() && file.node(7).is_some());
}

#[test]
fn duplicate_copies_a_subtree_under_the_same_parent() {
    let registry = ComponentRegistry::with_builtins();
    let mut world = sample_world();
    let arena = EntityHandle::Local(2);
    let report = world
        .duplicate_node(&registry, arena, 20)
        .expect("the arena subtree duplicates");
    assert_eq!(report.nodes, 4, "root plus three children");

    for id in [20, 21, 22, 23] {
        assert!(
            resolve_handle(world.world(), EntityHandle::Local(id)).is_some(),
            "node {id} exists"
        );
    }
    let rows = inspect::node_rows(world.world());
    let duplicated = ["local:20", "local:21", "local:22", "local:23"]
        .iter()
        .filter(|handle| rows.iter().any(|row| row.handle == **handle))
        .count();
    assert_eq!(duplicated, 4);
    assert_eq!(
        rows.iter()
            .find(|row| row.handle == "local:20")
            .and_then(|row| row.name.as_deref()),
        Some("Arena")
    );
    assert_eq!(
        f32_leaf(
            &world,
            &registry,
            EntityHandle::Local(20),
            "Transform",
            "scale.x"
        ),
        2.0
    );
    assert_eq!(
        leaf(
            &world,
            &registry,
            EntityHandle::Local(23),
            "SceneNode",
            "name"
        ),
        FieldValue::String("Turret B".to_owned())
    );

    // The copy shares the authored values but is a separate entity.
    let picked = world.pick(840.0, 360.0).expect("the copy is pickable");
    let picked = colina_engine::pick::handle_of(world.world(), picked);
    assert!(
        matches!(picked, EntityHandle::Local(id) if (20..=23).contains(&id)),
        "the newer serial draws the copy on top, got {picked:?}"
    );

    // Undo of a duplicate is a plain despawn of the copied root.
    world
        .despawn_node(EntityHandle::Local(20))
        .expect("the copy despawns");
    for id in 20..=23 {
        assert!(
            resolve_handle(world.world(), EntityHandle::Local(id)).is_none(),
            "node {id} went with the copied root"
        );
    }

    let before = view(&world, &registry);
    let err = world
        .duplicate_node(&registry, arena, 5)
        .expect_err("an occupied id refuses the whole copy");
    assert_eq!(err, EditError::NodeIdInUse(5));
    assert_eq!(
        view(&world, &registry),
        before,
        "a refused copy changes nothing"
    );
}

#[test]
fn scene_file_flags_load_hide_the_subtree_and_export_round_trip() {
    let registry = ComponentRegistry::with_builtins();
    let scene = r#"{
        "format":"colina","version":1,"kind":"scene","next_local_id":3,
        "nodes":[
            {"id":1,"parent":null,"order":0,"name":"Hidden","visible":false,"locked":true,
             "components":{"Transform":{"translation":[0,0]},"Team":0}},
            {"id":2,"parent":1,"order":0,"name":"Child",
             "components":{"Transform":{"translation":[0,0]},"Team":1}}
        ]
    }"#;
    let mut world = EngineWorld::new();
    world
        .spawn_scene_file(scene, AssetGuid::nil(), &PrefabLibrary::new())
        .expect("the flagged scene loads");
    world.refresh_sprites();
    let rows = inspect::node_rows(world.world());
    let hidden = rows
        .iter()
        .find(|row| row.handle == "local:1")
        .expect("node 1");
    assert!(!hidden.visible && hidden.locked);
    let child = rows
        .iter()
        .find(|row| row.handle == "local:2")
        .expect("node 2");
    assert!(
        child.visible && !child.locked,
        "an old file defaults to visible/unlocked"
    );
    assert_eq!(world.sprites().len(), 0, "a hidden parent hides its child");
    assert_eq!(world.pick(0.0, 0.0), None);

    let text = world.export_scene_text(&registry).expect("export succeeds");
    let file = SceneFile::from_json_str(&text).expect("the export parses");
    let root = file.node(1).expect("node 1");
    assert!(!root.visible && root.locked);
    let child = file.node(2).expect("node 2");
    assert!(child.visible && !child.locked);
}

#[test]
fn duplicate_recomputes_the_copys_global_transform() {
    let registry = ComponentRegistry::with_builtins();
    let mut world = sample_world();
    let source = EntityHandle::Local(5);
    let copy = EntityHandle::Local(20);
    let before = global_position(&world, source);
    world
        .duplicate_node(&registry, source, 20)
        .expect("the child duplicates");
    let after = global_position(&world, copy);
    assert!(
        (after.0 - before.0).abs() < 1e-3 && (after.1 - before.1).abs() < 1e-3,
        "the copy sits where the source does: {after:?} vs {before:?}"
    );
}

#[test]
fn restore_recomputes_the_restored_subtrees_globals() {
    let mut world = sample_world();
    let turret = EntityHandle::Local(5);
    let before = global_position(&world, turret);
    world
        .despawn_node(EntityHandle::Local(2))
        .expect("the arena subtree despawns");
    world
        .restore_node(EntityHandle::Local(2), &PrefabLibrary::new())
        .expect("the arena subtree restores");
    let after = global_position(&world, turret);
    assert!(
        (after.0 - before.0).abs() < 1e-3 && (after.1 - before.1).abs() < 1e-3,
        "the restored child sits where it did: {after:?} vs {before:?}"
    );
}

#[test]
fn restore_expands_a_prefab_instance_from_the_library() {
    let registry = ComponentRegistry::with_builtins();
    let (library, prefab_guid) = prefab_library();
    let scene = format!(
        concat!(
            r#"{{"format":"colina","version":1,"kind":"scene","next_local_id":4,"#,
            r#""nodes":["#,
            r#"{{"id":3,"parent":null,"order":0,"name":"Instance","components":{{}},"#,
            r#""prefab":{{"guid":"{guid}"}}}}]}}"#,
        ),
        guid = prefab_guid,
    );
    let mut world = EngineWorld::new();
    world
        .spawn_scene_file(&scene, AssetGuid::nil(), &library)
        .expect("the scene loads");
    world
        .despawn_node(EntityHandle::Local(3))
        .expect("the instance despawns");
    let report = world
        .restore_node(EntityHandle::Local(3), &library)
        .expect("the instance restores");
    assert_eq!(report.nodes, 2, "the prefab root and its child come back");
    let child_entity = resolve_handle_in(world.world(), prefab_guid, EntityHandle::Local(2))
        .expect("the restored instance holds the prefab child, not a placeholder");
    let child = handle_of(world.world(), child_entity);
    assert_eq!(
        f32_leaf(&world, &registry, child, "Transform", "translation.x"),
        3.0,
        "the restored instance holds the prefab child, not a placeholder"
    );
}

#[test]
fn restore_of_a_scene_row_ignores_a_prefab_child_with_the_same_id() {
    let (library, prefab_guid) = prefab_library();
    let scene = format!(
        concat!(
            r#"{{"format":"colina","version":1,"kind":"scene","next_local_id":4,"#,
            r#""nodes":["#,
            r#"{{"id":1,"parent":null,"order":0,"name":"Keep","components":{{}}}},"#,
            r#"{{"id":2,"parent":null,"order":1,"name":"Arena","components":{{}}}},"#,
            r#"{{"id":3,"parent":null,"order":2,"name":"Instance","components":{{}},"#,
            r#""prefab":{{"guid":"{guid}"}}}}]}}"#,
        ),
        guid = prefab_guid,
    );
    let mut world = EngineWorld::new();
    world
        .spawn_scene_file(&scene, AssetGuid::nil(), &library)
        .expect("the scene loads");
    let entity = resolve_handle_in(world.world(), AssetGuid::nil(), EntityHandle::Local(2))
        .expect("the scene row 2 is live");
    // Despawn through the entity: the id-only lookup is ambiguous while the
    // prefab child that also declares id 2 is alive.
    world
        .despawn_node(EntityHandle::Runtime(EntityId::from_entity(entity)))
        .expect("the scene row despawns");
    assert!(
        resolve_handle_in(world.world(), prefab_guid, EntityHandle::Local(2)).is_some(),
        "the prefab child still holds prefab-local id 2"
    );
    assert!(
        handle_of(
            world.world(),
            resolve_handle_in(world.world(), prefab_guid, EntityHandle::Local(2))
                .expect("the prefab child is live")
        ) != EntityHandle::Local(2),
        "the prefab child no longer answers the scene row's local handle"
    );
    world
        .restore_node(EntityHandle::Local(2), &library)
        .expect("the scene row restores despite the prefab child id");
    assert!(
        resolve_handle_in(world.world(), AssetGuid::nil(), EntityHandle::Local(2)).is_some(),
        "the restored row is the scene's own node again"
    );
}

#[test]
fn branchy_prefab_expansion_stops_at_the_resolved_node_limit() {
    const LEVELS: usize = 18;
    let guids: Vec<AssetGuid> = (0..=LEVELS)
        .map(|level| {
            AssetGuid::from_u128(0x018f_0000_0000_7000_8000_0000_0000_0001 + level as u128)
        })
        .collect();
    let mut library = PrefabLibrary::new();
    for level in 0..LEVELS {
        let mut prefab = SceneFile::new(SceneKind::Prefab);
        let root = prefab.add_root(format!("Root{level}"));
        for side in 0..2 {
            let child = prefab.add_child(root, format!("Branch{level}-{side}"));
            prefab.node_mut(child).expect("the child row exists").prefab = Some(PrefabRef {
                guid: guids[level + 1],
                overrides: Vec::new(),
                added_components: Vec::new(),
                removed_components: Vec::new(),
                added_nodes: Vec::new(),
                extra: Map::new(),
            });
        }
        library
            .insert(guids[level], prefab)
            .expect("the branching prefab registers");
    }
    let mut leaf = SceneFile::new(SceneKind::Prefab);
    leaf.add_root("Leaf");
    library
        .insert(guids[LEVELS], leaf)
        .expect("the leaf prefab registers");

    let mut scene = SceneFile::new(SceneKind::Scene);
    let root = scene.add_root("Root");
    scene.node_mut(root).expect("the root row exists").prefab = Some(PrefabRef {
        guid: guids[0],
        overrides: Vec::new(),
        added_components: Vec::new(),
        removed_components: Vec::new(),
        added_nodes: Vec::new(),
        extra: Map::new(),
    });

    let errors = scene
        .resolve(AssetGuid::nil(), &library)
        .expect_err("the branch count would exceed the node budget");
    assert_eq!(
        errors,
        vec![SceneError::TooManyNodes {
            limit: MAX_RESOLVED_NODES
        }],
        "the expansion stops at the budget instead of growing exponentially"
    );
}

#[test]
fn a_blank_scene_node_name_is_refused() {
    let registry = ComponentRegistry::with_builtins();
    let mut world = sample_world();
    let arena = EntityHandle::Local(2);
    for name in ["", "   ", "\t\n"] {
        let err = world
            .set_field(
                &registry,
                arena,
                "SceneNode",
                "name",
                FieldValue::String(name.to_owned()),
            )
            .expect_err("a blank name is refused");
        assert!(
            err.to_string().contains("must not be empty"),
            "the error names the rule: {err:?}"
        );
    }
    assert_eq!(
        leaf(&world, &registry, arena, "SceneNode", "name"),
        FieldValue::String("Arena".to_owned()),
        "a refused write leaves the name alone"
    );
}

#[test]
fn a_prefab_child_id_collision_does_not_tombstone_the_scene_row() {
    let registry = ComponentRegistry::with_builtins();
    let scene = r#"{
        "format":"colina","version":1,"kind":"scene","next_local_id":4,
        "nodes":[{"id":2,"parent":null,"order":0,"name":"Keep","components":{}}]
    }"#;
    let mut world = EngineWorld::new();
    world
        .spawn_scene_file(scene, AssetGuid::nil(), &PrefabLibrary::new())
        .expect("the scene loads");
    let (library, prefab_guid) = prefab_library();
    let report = world
        .spawn_node(
            NewNode {
                id: 3,
                name: "Instance".to_owned(),
                prefab: Some(prefab_guid),
            },
            &library,
        )
        .expect("the prefab instance spawns");
    assert_eq!(report.nodes, 2);
    // The prefab child declares id 2 in the prefab file (its source_id) but
    // occupies local:4 here; the scene row 2 is unrelated and must survive.
    world
        .despawn_node(EntityHandle::Local(3))
        .expect("the instance despawns");
    let text = world.export_scene_text(&registry).expect("export succeeds");
    let file = SceneFile::from_json_str(&text).expect("the export parses");
    assert!(
        file.node(2).is_some(),
        "the scene row 2 survives the prefab child id collision"
    );
    assert!(file.node(3).is_none(), "the deleted instance row is gone");
}

#[test]
fn a_non_nil_scene_asset_still_tombstones_its_own_rows() {
    let registry = ComponentRegistry::with_builtins();
    let scene_guid = guid("018f0000-0000-7000-8000-0000000000ab");
    let scene = r#"{
        "format":"colina","version":1,"kind":"scene","next_local_id":4,
        "nodes":[{"id":2,"parent":null,"order":0,"name":"Keep","components":{}}]
    }"#;
    let mut world = EngineWorld::new();
    world
        .spawn_scene_file(scene, scene_guid, &PrefabLibrary::new())
        .expect("the scene loads under a real asset guid");
    let (library, prefab_guid) = prefab_library();
    world
        .spawn_node(
            NewNode {
                id: 3,
                name: "Instance".to_owned(),
                prefab: Some(prefab_guid),
            },
            &library,
        )
        .expect("the prefab instance spawns");
    world
        .despawn_node(EntityHandle::Local(3))
        .expect("the instance despawns");
    let text = world.export_scene_text(&registry).expect("export succeeds");
    let file = SceneFile::from_json_str(&text).expect("the export parses");
    assert!(
        file.node(2).is_some(),
        "a prefab child id must not tombstone the scene row"
    );
    assert!(
        file.node(3).is_none(),
        "the scene-owned instance row is still tombstoned"
    );
}

#[test]
fn export_is_pure_until_commit() {
    let registry = ComponentRegistry::with_builtins();
    let mut world = sample_world();
    let arena = EntityHandle::Local(2);
    world.despawn_node(arena).expect("the arena despawns");
    let text = world.export_scene_text(&registry).expect("export succeeds");
    let file = SceneFile::from_json_str(&text).expect("the export parses");
    assert!(file.node(2).is_none(), "the export drops the tombstone");
    // The export alone did not move the base, so undo still restores.
    world
        .restore_node(arena, &PrefabLibrary::new())
        .expect("the old base still declares the row");
    world.despawn_node(arena).expect("the arena despawns again");
    let text = world
        .export_scene_text(&registry)
        .expect("export succeeds again");
    world
        .commit_scene_text(&text)
        .expect("the written text commits");
    assert!(
        world.restore_node(arena, &PrefabLibrary::new()).is_err(),
        "the committed base dropped the row"
    );
}

#[test]
fn set_world_position_lands_through_a_scaled_parent() {
    let mut world = sample_world();
    let handle = EntityHandle::Local(3);
    world
        .set_world_position(handle, 500.0, 400.0)
        .expect("the turret moves to a world point");

    let snapped = world
        .snapshot(resolve_handle(world.world(), handle).expect("the turret is live"))
        .expect("the turret snapshots");
    assert!(
        (snapped.x - 500.0).abs() <= 1e-4,
        "world x is {0}",
        snapped.x
    );
    assert!(
        (snapped.y - 400.0).abs() <= 1e-4,
        "world y is {0}",
        snapped.y
    );

    // The parent's x scale is 2: the local x is the inverse-transformed world
    // point, y is unchanged by that scale.
    let registry = ComponentRegistry::with_builtins();
    let values = inspect::entity_components(world.world(), &registry, handle).expect("values");
    let transform = values
        .iter()
        .find(|value| value.id == "Transform")
        .expect("the turret has a transform");
    assert_eq!(
        transform.fields["translation.x"],
        Some(FieldValue::F32(-70.0))
    );
    assert_eq!(
        transform.fields["translation.y"],
        Some(FieldValue::F32(40.0))
    );
}

#[test]
fn set_world_position_refuses_a_zero_scale_parent_and_keeps_the_world() {
    let mut world = sample_world();
    let registry = ComponentRegistry::with_builtins();
    world
        .set_field(
            &registry,
            EntityHandle::Local(2),
            "Transform",
            "scale.x",
            FieldValue::F32(0.0),
        )
        .expect("the parent's scale is writable");
    let before = inspect::entity_components(world.world(), &registry, EntityHandle::Local(3))
        .expect("values");
    let error = world
        .set_world_position(EntityHandle::Local(3), 10.0, 10.0)
        .expect_err("a zero-scale parent has no inverse");
    assert!(
        error.to_string().contains("zero scale"),
        "the refusal names the reason: {error}"
    );
    let after = inspect::entity_components(world.world(), &registry, EntityHandle::Local(3))
        .expect("values");
    assert_eq!(before, after, "a refused write leaves the world untouched");
    assert!(matches!(
        world.set_world_position(EntityHandle::Local(999), 1.0, 1.0),
        Err(EditError::NoLiveEntity(EntityHandle::Local(999)))
    ));
    assert!(matches!(
        world.set_world_position(EntityHandle::Local(3), f32::NAN, 0.0),
        Err(EditError::Write(_))
    ));
}

#[test]
fn a_bad_commit_keeps_the_old_export_base() {
    let mut world = sample_world();
    world
        .despawn_node(EntityHandle::Local(2))
        .expect("the arena despawns");
    assert!(world.commit_scene_text("{").is_err());
    world
        .restore_node(EntityHandle::Local(2), &PrefabLibrary::new())
        .expect("the old base still declares the row");
}

const STRUCTURE_SCENE: &str = r#"{
  "format":"colina","version":1,"kind":"scene","next_local_id":7,
  "nodes":[
    {"id":1,"parent":null,"order":0,"name":"Root","components":{"Transform":{"translation":[10,0],"scale":[2,1]}}},
    {"id":2,"parent":1,"order":2,"name":"A","components":{"Transform":{"translation":[5,3]}}},
    {"id":3,"parent":1,"order":5,"name":"B","components":{"Transform":{"translation":[-2,4]}}},
    {"id":4,"parent":null,"order":4,"name":"Other","components":{"Transform":{"translation":[100,50],"rotation":0.25}}},
    {"id":5,"parent":4,"order":3,"name":"C","components":{"Transform":{"translation":[8,-1]}}},
    {"id":6,"parent":null,"order":1,"name":"Third","components":{"Transform":{"translation":[-20,10]}}}
  ]
}"#;

fn structure_world() -> EngineWorld {
    let mut world = EngineWorld::new();
    world
        .spawn_scene_file(STRUCTURE_SCENE, AssetGuid::nil(), &PrefabLibrary::new())
        .expect("the structure scene loads");
    world
}

const SIBLING_SCENE: &str = r#"{
  "format":"colina","version":1,"kind":"scene","next_local_id":5,
  "nodes":[
    {"id":1,"parent":null,"order":0,"name":"Parent","components":{}},
    {"id":2,"parent":1,"order":0,"name":"A","components":{}},
    {"id":3,"parent":1,"order":1,"name":"B","components":{}},
    {"id":4,"parent":1,"order":2,"name":"C","components":{}}
  ]
}"#;

fn sibling_world() -> EngineWorld {
    let mut world = EngineWorld::new();
    world
        .spawn_scene_file(SIBLING_SCENE, AssetGuid::nil(), &PrefabLibrary::new())
        .expect("the sibling scene loads");
    world
}

fn child_order(world: &EngineWorld) -> Vec<(String, u32)> {
    inspect::node_rows(world.world())
        .into_iter()
        .filter(|row| row.parent.as_deref() == Some("local:1"))
        .map(|row| (row.handle, row.order))
        .collect()
}

#[test]
fn move_node_refuses_invalid_targets_and_keeps_the_world() {
    let registry = ComponentRegistry::with_builtins();
    let mut world = sample_world();
    let arena = EntityHandle::Local(2);
    let turret = EntityHandle::Local(5);
    let runtime_entity = world
        .world_mut()
        .spawn(colina_engine::OrderSerial(9999))
        .id();
    let runtime = EntityHandle::Runtime(EntityId::from_entity(runtime_entity));

    let before = view(&world, &registry);
    assert_eq!(
        world.move_node(turret, Some(EntityHandle::Local(999)), 0),
        Err(EditError::NoLiveEntity(EntityHandle::Local(999)))
    );
    assert!(matches!(
        world.move_node(turret, Some(runtime), 0),
        Err(EditError::Write(_))
    ));
    assert!(matches!(
        world.move_node(runtime, None, 0),
        Err(EditError::Write(_))
    ));
    assert!(matches!(
        world.move_node(arena, Some(arena), 0),
        Err(EditError::Write(_))
    ));
    assert!(matches!(
        world.move_node(arena, Some(turret), 0),
        Err(EditError::Write(_))
    ));
    // Arena has three children: excluding the moved turret leaves two, so
    // index 3 is past the target's count.
    let past = world
        .move_node(turret, Some(arena), 3)
        .expect_err("past the target child count");
    assert!(past.to_string().contains("index 3"), "{past}");
    assert_eq!(
        view(&world, &registry),
        before,
        "a refused move leaves the world untouched"
    );

    world
        .set_field(
            &registry,
            arena,
            "SceneNode",
            "locked",
            FieldValue::Bool(true),
        )
        .expect("the parent locks");
    let locked = view(&world, &registry);
    let err = world
        .move_node(turret, Some(arena), 0)
        .expect_err("a locked parent refuses");
    assert!(err.to_string().contains("locked"), "{err}");
    assert_eq!(
        view(&world, &registry),
        locked,
        "a locked-parent refusal changes nothing"
    );

    world
        .set_field(
            &registry,
            arena,
            "SceneNode",
            "locked",
            FieldValue::Bool(false),
        )
        .expect("the parent unlocks");
    world
        .move_node(turret, Some(arena), 2)
        .expect("index at the target count is allowed");
}

#[test]
fn move_node_renumbers_siblings_densely_and_keeps_the_world_position() {
    let mut world = structure_world();
    let a = EntityHandle::Local(2);
    let before = global_position(&world, a);
    world
        .move_node(a, Some(EntityHandle::Local(4)), 1)
        .expect("A moves under Other at index 1");
    let after = global_position(&world, a);
    assert!(
        (after.0 - before.0).abs() < 0.01 && (after.1 - before.1).abs() < 0.01,
        "the world position stays: {after:?} vs {before:?}"
    );

    let rows = inspect::node_rows(world.world());
    let row_of = |handle: &str| {
        rows.iter()
            .find(|row| row.handle == handle)
            .expect("the row is present")
    };
    assert_eq!(row_of("local:2").parent.as_deref(), Some("local:4"));
    assert_eq!(row_of("local:3").order, 0, "the old parent densifies");
    assert_eq!(row_of("local:5").order, 0, "the new parent densifies");
    assert_eq!(row_of("local:2").order, 1);

    let before_back = global_position(&world, a);
    world
        .move_node(a, Some(EntityHandle::Local(1)), 0)
        .expect("A moves back to Root at index 0");
    let after_back = global_position(&world, a);
    assert!(
        (after_back.0 - before_back.0).abs() < 0.01 && (after_back.1 - before_back.1).abs() < 0.01,
        "the reordered position stays: {after_back:?} vs {before_back:?}"
    );
    let children: Vec<(String, u32)> = inspect::node_rows(world.world())
        .into_iter()
        .filter(|row| row.parent.as_deref() == Some("local:1"))
        .map(|row| (row.handle, row.order))
        .collect();
    assert_eq!(
        children,
        vec![("local:2".to_owned(), 0), ("local:3".to_owned(), 1)],
        "both siblings are renumbered densely from zero"
    );
}

#[test]
fn restore_brings_back_a_moved_in_child_and_clears_its_tombstone() {
    let registry = ComponentRegistry::with_builtins();
    let scene = r#"{
      "format":"colina","version":1,"kind":"scene","next_local_id":4,
      "nodes":[
        {"id":1,"parent":null,"order":0,"name":"Parent","components":{}},
        {"id":2,"parent":1,"order":0,"name":"Child","components":{}},
        {"id":3,"parent":null,"order":1,"name":"MovedIn","components":{}}
      ]
    }"#;
    let mut world = EngineWorld::new();
    world
        .spawn_scene_file(scene, AssetGuid::nil(), &PrefabLibrary::new())
        .expect("the scene loads");
    world
        .move_node(EntityHandle::Local(3), Some(EntityHandle::Local(1)), 1)
        .expect("node 3 moves under parent 1");
    assert_eq!(
        inspect::node_rows(world.world())
            .into_iter()
            .find(|row| row.handle == "local:3")
            .and_then(|row| row.parent),
        Some("local:1".to_owned())
    );

    world
        .despawn_node(EntityHandle::Local(1))
        .expect("the parent subtree despawns");
    assert!(resolve_handle(world.world(), EntityHandle::Local(3)).is_none());
    let report = world
        .restore_node(EntityHandle::Local(1), &PrefabLibrary::new())
        .expect("the parent subtree restores");
    assert_eq!(report.nodes, 3, "the moved-in child comes back too");
    let children: Vec<String> = inspect::node_rows(world.world())
        .into_iter()
        .filter(|row| row.parent.as_deref() == Some("local:1"))
        .map(|row| row.handle)
        .collect();
    assert_eq!(children, vec!["local:2", "local:3"]);

    let text = world
        .export_scene_text(&registry)
        .expect("the export succeeds");
    let file = SceneFile::from_json_str(&text).expect("the export parses");
    let restored = file.node(3).expect("the moved-in row's tombstone cleared");
    assert_eq!(restored.parent, Some(1));
    assert_eq!(restored.order, 1);
    assert_eq!(file.node(2).expect("child row").order, 0);
}

#[test]
fn restore_leaves_a_moved_out_live_child_alone() {
    let registry = ComponentRegistry::with_builtins();
    let scene = r#"{
      "format":"colina","version":1,"kind":"scene","next_local_id":4,
      "nodes":[
        {"id":1,"parent":null,"order":0,"name":"Parent","components":{"Transform":{"translation":[10,0]}}},
        {"id":2,"parent":1,"order":0,"name":"MovedOut","components":{"Transform":{"translation":[3,4]}}},
        {"id":3,"parent":1,"order":1,"name":"Stays","components":{"Transform":{"translation":[5,0]}}}
      ]
    }"#;
    let mut world = EngineWorld::new();
    world
        .spawn_scene_file(scene, AssetGuid::nil(), &PrefabLibrary::new())
        .expect("the scene loads");
    world
        .move_node(EntityHandle::Local(2), None, 0)
        .expect("the child moves out to the root group");
    let moved_out =
        resolve_handle(world.world(), EntityHandle::Local(2)).expect("the moved-out child is live");
    let position = global_position(&world, EntityHandle::Local(2));
    world
        .despawn_node(EntityHandle::Local(1))
        .expect("the parent subtree despawns");

    world
        .restore_node(EntityHandle::Local(1), &PrefabLibrary::new())
        .expect("the parent subtree restores");
    assert_eq!(
        resolve_handle(world.world(), EntityHandle::Local(2)),
        Some(moved_out),
        "the moved-out child stays the same live entity"
    );
    let after = global_position(&world, EntityHandle::Local(2));
    assert!(
        (after.0 - position.0).abs() < 1e-4 && (after.1 - position.1).abs() < 1e-4,
        "the moved-out child keeps its transform: {after:?} vs {position:?}"
    );
    let rows = inspect::node_rows(world.world());
    let row_of = |handle: &str| {
        rows.iter()
            .find(|row| row.handle == handle)
            .expect("the row is present")
    };
    assert_eq!(row_of("local:2").parent, None);
    assert_eq!(row_of("local:2").order, 0);
    assert_eq!(row_of("local:1").parent, None);
    assert_eq!(row_of("local:1").order, 1);
    assert_eq!(row_of("local:3").parent.as_deref(), Some("local:1"));
    assert_eq!(row_of("local:3").order, 0);

    let text = world
        .export_scene_text(&registry)
        .expect("the export succeeds");
    let file = SceneFile::from_json_str(&text).expect("the export parses");
    assert_eq!(file.nodes.len(), 3, "the moved-out row is not duplicated");
    assert_eq!(file.node(2).expect("row 2").parent, None);
    assert_eq!(file.node(3).expect("row 3").parent, Some(1));
}

#[test]
fn restore_delivers_multi_deleted_siblings_in_any_order() {
    let restore = |order: &[u32]| {
        let mut world = sibling_world();
        for id in [2u32, 3] {
            world
                .despawn_node(EntityHandle::Local(id))
                .expect("the sibling despawns");
        }
        for &id in order {
            world
                .restore_node(EntityHandle::Local(id), &PrefabLibrary::new())
                .expect("the sibling restores");
        }
        child_order(&world)
            .into_iter()
            .map(|(handle, _)| handle)
            .collect::<Vec<_>>()
    };
    let expected: Vec<String> = ["local:2", "local:3", "local:4"]
        .into_iter()
        .map(str::to_owned)
        .collect();
    assert_eq!(restore(&[3, 2]), expected);
    assert_eq!(restore(&[2, 3]), expected);

    let mut world = sibling_world();
    for id in [2u32, 3, 4] {
        world
            .despawn_node(EntityHandle::Local(id))
            .expect("the sibling despawns");
    }
    for id in [4u32, 2, 3] {
        world
            .restore_node(EntityHandle::Local(id), &PrefabLibrary::new())
            .expect("the sibling restores");
    }
    let handles: Vec<String> = child_order(&world)
        .into_iter()
        .map(|(handle, _)| handle)
        .collect();
    assert_eq!(handles, expected);
}

#[test]
fn restore_shifts_colliding_siblings_and_survives_save_and_reload() {
    let registry = ComponentRegistry::with_builtins();
    let mut world = sibling_world();
    world
        .despawn_node(EntityHandle::Local(2))
        .expect("A despawns with order 0 recorded");
    world
        .move_node(EntityHandle::Local(4), Some(EntityHandle::Local(1)), 0)
        .expect("C moves ahead of B");
    assert_eq!(
        child_order(&world),
        vec![("local:4".to_owned(), 0), ("local:3".to_owned(), 1)]
    );

    world
        .restore_node(EntityHandle::Local(2), &PrefabLibrary::new())
        .expect("A restores at its recorded order");
    assert_eq!(
        child_order(&world),
        vec![
            ("local:2".to_owned(), 0),
            ("local:4".to_owned(), 1),
            ("local:3".to_owned(), 2),
        ],
        "the colliding and later siblings shift up by one"
    );

    let text = world
        .export_scene_text(&registry)
        .expect("the export succeeds");
    let mut reloaded = EngineWorld::new();
    reloaded
        .spawn_scene_file(&text, AssetGuid::nil(), &PrefabLibrary::new())
        .expect("the saved scene reloads");
    assert_eq!(
        child_order(&reloaded),
        vec![
            ("local:2".to_owned(), 0),
            ("local:4".to_owned(), 1),
            ("local:3".to_owned(), 2),
        ],
        "the shifted order survives save and reload"
    );
}

#[test]
fn paste_nodes_maps_dfs_preorder_ids_and_inserts_the_root_at_index() {
    let registry = ComponentRegistry::with_builtins();
    let mut world = sibling_world();
    let doc = r#"{
      "format":"colina","version":1,"kind":"scene","next_local_id":6,
      "nodes":[
        {"id":1,"parent":null,"order":9,"name":"Pasted","components":{"Transform":{"translation":[1,2]}}},
        {"id":5,"parent":1,"order":1,"name":"Second","components":{}},
        {"id":3,"parent":1,"order":0,"name":"First","components":{"Team":3}},
        {"id":4,"parent":3,"order":0,"name":"Nested","components":{}}
      ]
    }"#;
    let report = world
        .paste_nodes(&registry, doc, Some(EntityHandle::Local(1)), 1, 20)
        .expect("the document pastes under the parent");
    assert_eq!(report.nodes, 4);
    assert!(report.warnings.is_empty(), "{:?}", report.warnings);

    let rows = inspect::node_rows(world.world());
    let row = |handle: &str| {
        rows.iter()
            .find(|row| row.handle == handle)
            .unwrap_or_else(|| panic!("{handle} is in the table"))
    };
    // DFS pre-order: root (id1 -> 20), children sorted by (order, id):
    // id3 (-> 21), its child id4 (-> 22), then id5 (-> 23).
    assert_eq!(row("local:20").parent.as_deref(), Some("local:1"));
    assert_eq!(row("local:20").order, 1, "the root lands at index 1");
    assert_eq!(row("local:20").name.as_deref(), Some("Pasted"));
    assert_eq!(row("local:21").parent.as_deref(), Some("local:20"));
    assert_eq!(
        row("local:21").order,
        0,
        "non-root order keeps its doc value"
    );
    assert_eq!(row("local:21").name.as_deref(), Some("First"));
    assert_eq!(row("local:22").parent.as_deref(), Some("local:21"));
    assert_eq!(row("local:22").order, 0);
    assert_eq!(row("local:22").name.as_deref(), Some("Nested"));
    assert_eq!(row("local:23").parent.as_deref(), Some("local:20"));
    assert_eq!(row("local:23").order, 1);
    assert_eq!(row("local:23").name.as_deref(), Some("Second"));
    // The target sibling group is renumbered densely around the inserted root.
    assert_eq!(
        child_order(&world),
        vec![
            ("local:2".to_owned(), 0),
            ("local:20".to_owned(), 1),
            ("local:3".to_owned(), 2),
            ("local:4".to_owned(), 3),
        ]
    );
    assert_eq!(world.next_node_id(), 24, "the id high-water mark advances");
    assert_eq!(
        leaf(
            &world,
            &registry,
            EntityHandle::Local(20),
            "Transform",
            "translation.x"
        ),
        FieldValue::F32(1.0)
    );
    assert_eq!(
        leaf(&world, &registry, EntityHandle::Local(21), "Team", "value"),
        FieldValue::U8(3)
    );

    // A root paste inserts among the root group and densifies it too.
    let root_doc = r#"{
      "format":"colina","version":1,"kind":"scene","next_local_id":2,
      "nodes":[{"id":1,"parent":null,"order":7,"name":"RootPaste","components":{}}]
    }"#;
    let root_report = world
        .paste_nodes(&registry, root_doc, None, 0, 40)
        .expect("a root document pastes");
    assert_eq!(root_report.nodes, 1);
    let roots: Vec<(String, u32)> = inspect::node_rows(world.world())
        .into_iter()
        .filter(|row| row.parent.is_none())
        .map(|row| (row.handle, row.order))
        .collect();
    assert_eq!(
        roots,
        vec![("local:40".to_owned(), 0), ("local:1".to_owned(), 1)],
        "the new root takes index 0 and the old root shifts"
    );
}

#[test]
fn paste_nodes_refuses_every_bad_document_and_target_and_keeps_the_world() {
    let registry = ComponentRegistry::with_builtins();
    let mut world = sample_world();
    let one_root = r#"{"format":"colina","version":1,"kind":"scene","next_local_id":2,"nodes":[{"id":1,"parent":null,"order":0,"name":"One","components":{}}]}"#;
    let two_roots = r#"{"format":"colina","version":1,"kind":"scene","next_local_id":3,"nodes":[{"id":1,"parent":null,"order":0,"name":"A","components":{}},{"id":2,"parent":null,"order":1,"name":"B","components":{}}]}"#;
    let zero_roots =
        r#"{"format":"colina","version":1,"kind":"scene","next_local_id":1,"nodes":[]}"#;
    let two_nodes = r#"{"format":"colina","version":1,"kind":"scene","next_local_id":3,"nodes":[{"id":1,"parent":null,"order":0,"name":"A","components":{}},{"id":2,"parent":1,"order":0,"name":"B","components":{}}]}"#;

    let runtime_entity = world
        .world_mut()
        .spawn(colina_engine::OrderSerial(9999))
        .id();
    let runtime = EntityHandle::Runtime(EntityId::from_entity(runtime_entity));
    let before = view(&world, &registry);

    let refusals: Vec<(&str, Result<colina_engine::SceneLoadReport, EditError>)> = vec![
        (
            "zero roots",
            world.paste_nodes(&registry, zero_roots, None, 0, 50),
        ),
        (
            "two roots",
            world.paste_nodes(&registry, two_roots, None, 0, 50),
        ),
        (
            "zero root id",
            world.paste_nodes(&registry, one_root, None, 0, 0),
        ),
        (
            "id collision",
            world.paste_nodes(&registry, one_root, None, 0, 2),
        ),
        (
            "id overflow",
            world.paste_nodes(&registry, two_nodes, None, 0, u32::MAX - 1),
        ),
        (
            "high-water overflow",
            world.paste_nodes(&registry, one_root, None, 0, u32::MAX),
        ),
        (
            "past child count",
            world.paste_nodes(&registry, one_root, Some(EntityHandle::Local(7)), 1, 50),
        ),
        (
            "missing parent",
            world.paste_nodes(&registry, one_root, Some(EntityHandle::Local(999)), 0, 50),
        ),
        (
            "runtime parent",
            world.paste_nodes(&registry, one_root, Some(runtime), 0, 50),
        ),
        (
            "malformed text",
            world.paste_nodes(&registry, "{ not json", None, 0, 50),
        ),
        (
            "invalid document",
            world.paste_nodes(
                &registry,
                r#"{"format":"colina","version":1,"kind":"scene","next_local_id":2,"nodes":[{"id":1,"parent":9,"order":0,"name":"A","components":{}}]}"#,
                None,
                0,
                50,
            ),
        ),
    ];
    for (label, outcome) in refusals {
        assert!(outcome.is_err(), "{label} should refuse");
        assert_eq!(view(&world, &registry), before, "{label} keeps the world");
    }
    assert_eq!(
        world.paste_nodes(&registry, one_root, None, 0, 2),
        Err(EditError::NodeIdInUse(2))
    );
    assert!(matches!(
        world.paste_nodes(&registry, "{ not json", None, 0, 50),
        Err(EditError::Scene(_))
    ));
    assert!(matches!(
        world.paste_nodes(&registry, one_root, Some(EntityHandle::Local(999)), 0, 50),
        Err(EditError::NoLiveEntity(EntityHandle::Local(999)))
    ));

    world
        .set_field(
            &registry,
            EntityHandle::Local(2),
            "SceneNode",
            "locked",
            FieldValue::Bool(true),
        )
        .expect("the parent locks");
    let locked_before = view(&world, &registry);
    let locked = world
        .paste_nodes(&registry, one_root, Some(EntityHandle::Local(2)), 0, 50)
        .expect_err("a locked parent refuses");
    assert!(locked.to_string().contains("locked"), "{locked}");
    assert_eq!(
        view(&world, &registry),
        locked_before,
        "locked parent keeps the world"
    );

    // A prefab-internal parent is allowed now: the pasted row is a scene
    // child added under the internal node.
    let (library, prefab_guid) = prefab_library();
    let library = std::sync::Arc::new(library);
    let mut prefab_scene = r#"{"format":"colina","version":1,"kind":"scene","next_local_id":2,"nodes":[{"id":1,"parent":null,"order":0,"name":"Inst","components":{},"prefab":{"guid":"__GUID__"}}]}"#.to_owned();
    prefab_scene = prefab_scene.replace("__GUID__", &prefab_guid.to_string());
    let mut prefab_world = EngineWorld::new();
    prefab_world
        .spawn_scene_file(&prefab_scene, AssetGuid::nil(), &library)
        .expect("the instance scene loads");
    prefab_world.world_mut().insert_resource(PrefabStore {
        library: std::sync::Arc::clone(&library),
        paths: BTreeMap::new(),
    });
    let root_entity = resolve_handle(prefab_world.world(), EntityHandle::Local(1))
        .expect("the instance root is live");
    let internal = *prefab_world
        .world()
        .get::<Children>(root_entity)
        .and_then(|children| children.iter().next())
        .expect("the prefab child is live");
    let internal_handle = handle_of(prefab_world.world(), internal);
    let prefab_before = state_hash(prefab_world.world()).expect("the prefab world hashes");
    let report = prefab_world
        .paste_nodes(&registry, one_root, Some(internal_handle), 0, 50)
        .expect("a prefab-internal parent accepts a scene child");
    assert_eq!(report.nodes, 1);
    assert!(report.warnings.is_empty(), "{:?}", report.warnings);
    let pasted = resolve_handle_in(
        prefab_world.world(),
        AssetGuid::nil(),
        EntityHandle::Local(50),
    )
    .expect("the pasted row is live");
    assert_eq!(
        prefab_world
            .world()
            .get::<ChildOf>(pasted)
            .map(ChildOf::parent),
        Some(internal)
    );
    assert_ne!(
        state_hash(prefab_world.world()).expect("the prefab world hashes"),
        prefab_before,
        "the pasted child changes the live world"
    );
}

#[test]
fn paste_nodes_expands_instances_and_missing_prefabs_degrade_to_placeholders() {
    let registry = ComponentRegistry::with_builtins();
    let (library, prefab_guid) = prefab_library();
    let mut world = EngineWorld::new();
    world.world_mut().insert_resource(PrefabStore {
        library: std::sync::Arc::new(library),
        paths: BTreeMap::new(),
    });
    let doc = r#"{
      "format":"colina","version":1,"kind":"scene","next_local_id":3,
      "nodes":[
        {"id":1,"parent":null,"order":0,"name":"Inst","components":{},"prefab":{"guid":"__GUID__"}},
        {"id":2,"parent":1,"order":0,"name":"Explicit","components":{"Transform":{"translation":[7,0]}}}
      ]
    }"#
    .replace("__GUID__", &prefab_guid.to_string());
    let report = world
        .paste_nodes(&registry, &doc, None, 0, 10)
        .expect("the instance document pastes");
    assert_eq!(
        report.nodes, 3,
        "instance root + internal child + explicit child"
    );
    assert!(report.warnings.is_empty(), "{:?}", report.warnings);
    let root = resolve_handle(world.world(), EntityHandle::Local(10)).expect("root is live");
    let root_meta = world
        .world()
        .get::<SceneNodeMeta>(root)
        .expect("the root carries metadata");
    assert_eq!(root_meta.instance_of, Some(prefab_guid));
    let children: Vec<Entity> = world
        .world()
        .get::<Children>(root)
        .map(|children| children.iter().copied().collect())
        .unwrap_or_default();
    assert!(
        children.iter().any(|child| world
            .world()
            .get::<SceneNodeMeta>(*child)
            .is_some_and(|meta| meta.source_asset == prefab_guid)),
        "the prefab-internal child expands under the pasted root"
    );
    let explicit = resolve_handle(world.world(), EntityHandle::Local(11)).expect("child is live");
    assert_eq!(
        world.world().get::<ChildOf>(explicit).map(ChildOf::parent),
        Some(root)
    );
    assert_eq!(
        world
            .world()
            .get::<LocalTransform>(explicit)
            .expect("the explicit child has a transform")
            .translation
            .x,
        7.0
    );

    // The missing prefab degrades to a placeholder row with one warning.
    let missing = r#"{
      "format":"colina","version":1,"kind":"scene","next_local_id":2,
      "nodes":[{"id":1,"parent":null,"order":0,"name":"Ghost","components":{},"prefab":{"guid":"018f0000-0000-7000-8000-0000000000ff"}}]
    }"#;
    let missing_report = world
        .paste_nodes(&registry, missing, None, 1, 20)
        .expect("a missing prefab still pastes");
    assert_eq!(missing_report.nodes, 1);
    assert!(
        missing_report
            .warnings
            .iter()
            .any(|warning| warning.contains("is missing")),
        "{:?}",
        missing_report.warnings
    );
    let placeholder = resolve_handle(world.world(), EntityHandle::Local(20))
        .expect("the placeholder root is live");
    let placeholder_meta = world
        .world()
        .get::<SceneNodeMeta>(placeholder)
        .expect("the placeholder carries metadata");
    assert_eq!(
        placeholder_meta.instance_of,
        Some(guid("018f0000-0000-7000-8000-0000000000ff"))
    );
    assert!(
        world
            .world()
            .get::<Children>(placeholder)
            .is_none_or(|children| children.is_empty()),
        "a missing prefab stays a placeholder, never a flattened subtree"
    );
}

fn instance_scene_world() -> (EngineWorld, AssetGuid, std::sync::Arc<PrefabLibrary>) {
    let (library, prefab_guid) = prefab_library();
    let library = std::sync::Arc::new(library);
    let scene = format!(
        r#"{{
  "format":"colina","version":1,"kind":"scene","next_local_id":5,
  "nodes":[
    {{"id":1,"parent":null,"order":0,"name":"Root","components":{{"Transform":{{"translation":[100,50]}}}}}},
    {{"id":2,"parent":1,"order":0,"name":"Inst","components":{{"Transform":{{"translation":[10,20],"tag":7}}}},"prefab":{{"guid":"{guid}"}}}},
    {{"id":3,"parent":2,"order":0,"name":"KidA","components":{{}}}},
    {{"id":4,"parent":2,"order":1,"name":"KidB","components":{{}}}}
  ]
}}"#,
        guid = prefab_guid
    );
    let mut world = EngineWorld::new();
    world
        .spawn_scene_file(&scene, AssetGuid::nil(), &library)
        .expect("the instance scene loads");
    world.world_mut().insert_resource(PrefabStore {
        library: std::sync::Arc::clone(&library),
        paths: BTreeMap::new(),
    });
    (world, prefab_guid, library)
}

fn scene_child_orders(world: &EngineWorld, parent: &str) -> Vec<(String, u32)> {
    inspect::node_rows(world.world())
        .into_iter()
        .filter(|row| row.parent.as_deref() == Some(parent) && row.handle.starts_with("local:"))
        .map(|row| (row.handle, row.order))
        .collect()
}

fn internal_child_order(world: &EngineWorld, prefab_guid: AssetGuid) -> u32 {
    let internal = resolve_handle_in(world.world(), prefab_guid, EntityHandle::Local(2))
        .expect("the prefab-internal child is live");
    world
        .world()
        .get::<SceneNodeMeta>(internal)
        .expect("the prefab child carries metadata")
        .order
}

#[test]
fn paste_move_and_restore_under_an_instance_root_keep_scene_orders_and_internal_orders() {
    let registry = ComponentRegistry::with_builtins();
    let (mut world, prefab_guid, library) = instance_scene_world();
    let internal_order = internal_child_order(&world, prefab_guid);
    assert_eq!(
        scene_child_orders(&world, "local:2"),
        vec![("local:3".to_owned(), 0), ("local:4".to_owned(), 1)]
    );
    let doc = r#"{"format":"colina","version":1,"kind":"scene","next_local_id":2,"nodes":[{"id":1,"parent":null,"order":0,"name":"Pasted","components":{}}]}"#;
    let refused = world
        .paste_nodes(&registry, doc, Some(EntityHandle::Local(2)), 3, 20)
        .expect_err("index 3 is past the two scene-declared children");
    assert!(refused.to_string().contains("index 3"), "{refused}");
    world
        .paste_nodes(&registry, doc, Some(EntityHandle::Local(2)), 2, 20)
        .expect("index 2 counts scene-declared siblings only");
    assert_eq!(
        scene_child_orders(&world, "local:2"),
        vec![
            ("local:3".to_owned(), 0),
            ("local:4".to_owned(), 1),
            ("local:20".to_owned(), 2),
        ]
    );
    assert_eq!(internal_child_order(&world, prefab_guid), internal_order);

    // Undo of the paste (despawn the pasted root), then redo with the same id.
    world
        .despawn_node(EntityHandle::Local(20))
        .expect("the pasted root despawns");
    assert_eq!(
        scene_child_orders(&world, "local:2"),
        vec![("local:3".to_owned(), 0), ("local:4".to_owned(), 1)]
    );
    world
        .paste_nodes(&registry, doc, Some(EntityHandle::Local(2)), 2, 20)
        .expect("the paste replays at the same index");
    assert_eq!(
        scene_child_orders(&world, "local:2"),
        vec![
            ("local:3".to_owned(), 0),
            ("local:4".to_owned(), 1),
            ("local:20".to_owned(), 2),
        ]
    );
    assert_eq!(internal_child_order(&world, prefab_guid), internal_order);

    // Move under the instance root: the scene sibling group renumbers densely.
    world
        .move_node(EntityHandle::Local(20), Some(EntityHandle::Local(2)), 0)
        .expect("the pasted root moves to index 0");
    assert_eq!(
        scene_child_orders(&world, "local:2"),
        vec![
            ("local:20".to_owned(), 0),
            ("local:3".to_owned(), 1),
            ("local:4".to_owned(), 2),
        ]
    );
    assert_eq!(internal_child_order(&world, prefab_guid), internal_order);

    // Move a scene child out: both sibling groups renumber scene rows only.
    world
        .move_node(EntityHandle::Local(4), Some(EntityHandle::Local(1)), 1)
        .expect("KidB moves under the root");
    assert_eq!(
        scene_child_orders(&world, "local:2"),
        vec![("local:20".to_owned(), 0), ("local:3".to_owned(), 1)]
    );
    assert_eq!(internal_child_order(&world, prefab_guid), internal_order);

    // The live order equals the order after export and reload.
    let text = world
        .export_scene_text(&registry)
        .expect("the scene exports");
    let mut reloaded = EngineWorld::new();
    reloaded
        .spawn_scene_file(&text, AssetGuid::nil(), &library)
        .expect("the scene reloads");
    assert_eq!(
        scene_child_orders(&reloaded, "local:2"),
        scene_child_orders(&world, "local:2")
    );
    assert_eq!(
        scene_child_orders(&reloaded, "local:1"),
        scene_child_orders(&world, "local:1")
    );
    assert_eq!(internal_child_order(&reloaded, prefab_guid), internal_order);

    // Restore of a deleted scene child ignores the internal sibling in its
    // collision check and never rewrites the internal order.
    let (mut restore_world, restore_guid, restore_library) = instance_scene_world();
    let restore_internal = internal_child_order(&restore_world, restore_guid);
    restore_world
        .despawn_node(EntityHandle::Local(3))
        .expect("KidA despawns");
    restore_world
        .restore_node(EntityHandle::Local(3), &restore_library)
        .expect("KidA restores");
    assert_eq!(
        scene_child_orders(&restore_world, "local:2"),
        vec![("local:3".to_owned(), 0), ("local:4".to_owned(), 1)]
    );
    assert_eq!(
        internal_child_order(&restore_world, restore_guid),
        restore_internal
    );
}

#[test]
fn moved_instance_root_keeps_its_local_transform_through_subtree_copy_and_save_reload() {
    let registry = ComponentRegistry::with_builtins();
    let (library, prefab_guid) = prefab_library();
    let library = std::sync::Arc::new(library);
    let scene = format!(
        r#"{{
  "format":"colina","version":1,"kind":"scene","next_local_id":5,
  "nodes":[
    {{"id":1,"parent":null,"order":0,"name":"Root","components":{{"Transform":{{"translation":[100,50]}}}}}},
    {{"id":2,"parent":null,"order":1,"name":"Inst","components":{{"Transform":{{"translation":[10,20],"tag":7}}}},"prefab":{{"guid":"{guid}"}}}}
  ]
}}"#,
        guid = prefab_guid
    );
    let mut world = EngineWorld::new();
    world
        .spawn_scene_file(&scene, AssetGuid::nil(), &library)
        .expect("the moved-scene fixture loads");
    world.world_mut().insert_resource(PrefabStore {
        library: std::sync::Arc::clone(&library),
        paths: BTreeMap::new(),
    });
    world
        .move_node(EntityHandle::Local(2), Some(EntityHandle::Local(1)), 0)
        .expect("the instance moves under the root");
    let moved_x = f32_leaf(
        &world,
        &registry,
        EntityHandle::Local(2),
        "Transform",
        "translation.x",
    );
    let moved_y = f32_leaf(
        &world,
        &registry,
        EntityHandle::Local(2),
        "Transform",
        "translation.y",
    );
    assert_close(moved_x, -90.0, "moved local x keeps the world position");
    assert_close(moved_y, -30.0, "moved local y keeps the world position");
    let (wx, wy) = global_position(&world, EntityHandle::Local(2));
    assert_close(wx, 10.0, "moved world x");
    assert_close(wy, 20.0, "moved world y");

    let subtree = world
        .export_subtree(&registry, EntityHandle::Local(2))
        .expect("the moved instance subtree exports");
    let root_row = subtree.node(1).expect("the exported root row");
    assert_eq!(
        root_row.prefab.as_ref().map(|prefab| prefab.guid),
        Some(prefab_guid)
    );
    let transform = root_row
        .components
        .get("Transform")
        .expect("the base transform is updated");
    assert_eq!(transform["tag"], json!(7), "unknown base shape survives");
    assert_close(
        transform["translation"][0].as_f64().expect("x is a number") as f32,
        moved_x,
        "subtree base x",
    );
    assert_close(
        transform["translation"][1].as_f64().expect("y is a number") as f32,
        moved_y,
        "subtree base y",
    );

    world
        .paste_nodes(
            &registry,
            &subtree.to_json_string().expect("the subtree serializes"),
            Some(EntityHandle::Local(1)),
            1,
            5,
        )
        .expect("the moved instance copy pastes");
    assert_close(
        f32_leaf(
            &world,
            &registry,
            EntityHandle::Local(5),
            "Transform",
            "translation.x",
        ),
        moved_x,
        "the pasted copy keeps the local x",
    );
    let (cx, cy) = global_position(&world, EntityHandle::Local(5));
    assert_close(cx, 10.0, "pasted copy world x");
    assert_close(cy, 20.0, "pasted copy world y");

    let text = world
        .export_scene_text(&registry)
        .expect("the scene exports");
    let mut reloaded = EngineWorld::new();
    reloaded
        .spawn_scene_file(&text, AssetGuid::nil(), &library)
        .expect("the scene reloads");
    for id in [2, 5] {
        assert_close(
            f32_leaf(
                &reloaded,
                &registry,
                EntityHandle::Local(id),
                "Transform",
                "translation.x",
            ),
            moved_x,
            "reloaded local x",
        );
        assert_close(
            f32_leaf(
                &reloaded,
                &registry,
                EntityHandle::Local(id),
                "Transform",
                "translation.y",
            ),
            moved_y,
            "reloaded local y",
        );
        let (x, y) = global_position(&reloaded, EntityHandle::Local(id));
        assert_close(x, 10.0, "reloaded world x");
        assert_close(y, 20.0, "reloaded world y");
    }
}

#[test]
fn extra_base_components_on_a_pasted_instance_survive_save_reload_and_duplicate() {
    let registry = ComponentRegistry::with_builtins();
    let (library, prefab_guid) = prefab_library();
    let library = std::sync::Arc::new(library);
    let mut world = EngineWorld::new();
    world
        .spawn_scene_file(
            r#"{"format":"colina","version":1,"kind":"scene","next_local_id":2,"nodes":[{"id":1,"parent":null,"order":0,"name":"Root","components":{}}]}"#,
            AssetGuid::nil(),
            &library,
        )
        .expect("the parent scene loads");
    world.world_mut().insert_resource(PrefabStore {
        library: std::sync::Arc::clone(&library),
        paths: BTreeMap::new(),
    });
    let doc = format!(
        r#"{{"format":"colina","version":1,"kind":"scene","next_local_id":2,"nodes":[{{"id":1,"parent":null,"order":0,"name":"Inst","components":{{"Team":4,"UserFields":{{"hero":{{"score":7}}}}}},"prefab":{{"guid":"{guid}"}}}}]}}"#,
        guid = prefab_guid
    );
    world
        .paste_nodes(&registry, &doc, Some(EntityHandle::Local(1)), 0, 10)
        .expect("the instance pastes");
    assert_eq!(
        leaf(&world, &registry, EntityHandle::Local(10), "Team", "value"),
        FieldValue::U8(4)
    );
    assert_eq!(
        world
            .user_fields(EntityHandle::Local(10))
            .expect("the instance keeps its user block")
            .entries["hero"]["score"],
        colina_engine::UserValue::Number(7.0)
    );
    world
        .duplicate_node(&registry, EntityHandle::Local(10), 11)
        .expect("the pasted instance duplicates");
    for id in [10, 11] {
        assert_eq!(
            leaf(&world, &registry, EntityHandle::Local(id), "Team", "value"),
            FieldValue::U8(4),
            "duplicate keeps the extra base component"
        );
        assert_eq!(
            world
                .user_fields(EntityHandle::Local(id))
                .expect("the copy keeps its user block")
                .entries["hero"]["score"],
            colina_engine::UserValue::Number(7.0)
        );
    }
    let text = world
        .export_scene_text(&registry)
        .expect("the scene exports");
    let exported = SceneFile::from_json_str(&text).expect("the exported text parses");
    for id in [10, 11] {
        let row = exported.node(id).expect("the exported row is present");
        let prefab = row.prefab.as_ref().expect("the row stays an instance");
        assert!(
            row.components.is_empty(),
            "components added over the prefab baseline stay out of the base row"
        );
        assert!(
            prefab.added_components.iter().any(|entry| entry.node == 1
                && entry.component == "Team"
                && entry.value == json!(4)),
            "Team is exported as an added component override"
        );
        assert!(
            prefab.added_components.iter().any(|entry| entry.node == 1
                && entry.component == "UserFields"
                && entry.value == json!({ "hero": { "score": 7.0 } })),
            "UserFields is exported as an added component override"
        );
    }
    let mut reloaded = EngineWorld::new();
    reloaded
        .spawn_scene_file(&text, AssetGuid::nil(), &library)
        .expect("the exported scene reloads");
    for id in [10, 11] {
        assert_eq!(
            leaf(
                &reloaded,
                &registry,
                EntityHandle::Local(id),
                "Team",
                "value"
            ),
            FieldValue::U8(4)
        );
        assert_eq!(
            reloaded
                .user_fields(EntityHandle::Local(id))
                .expect("the reloaded instance keeps its user block")
                .entries["hero"]["score"],
            colina_engine::UserValue::Number(7.0)
        );
    }
}
