//! Authoring edit API: field writes across every field kind, component
//! add/remove with structure bumps, generated node spawn/despawn and the node-id
//! high-water mark. Every failure is checked to leave the world untouched.

use bevy_ecs::component::Component;
use bevy_ecs::entity::Entity;
use bevy_ecs::world::{EntityRef, EntityWorldMut};
use serde_json::{json, Value};

use colina_engine::component::{
    ComponentCategory, ComponentDescriptor, ComponentRegistry, FieldKind, FieldSchema, FieldValue,
};
use colina_engine::pick::resolve_handle;
use colina_engine::scene::{PrefabLibrary, SceneFile, SceneKind};
use colina_engine::{
    inspect, state_hash, AssetGuid, ComponentValues, EditError, EngineWorld, EntityHandle,
    EntityId, NewNode, NodeRow, StateDigest,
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

    fn read(entity: &EntityRef) -> Option<Vec<(&'static str, FieldValue)>> {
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
        ("SpriteSize", "size", FieldValue::F32(7.5)),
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
                .add_component(registry, EntityHandle::Local(5), "SpriteSize")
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
        ("SpriteSize", &[("size", FieldValue::F32(16.0))]),
        ("Team", &[("value", FieldValue::U8(1))]),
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
        if *component == "SpriteSize" {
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
        .add_component(&registry, handle, "SpriteSize")
        .expect("the sprite component adds");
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
        .remove_component(&registry, handle, "SpriteSize")
        .expect("the sprite component removes");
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

    let child = EntityHandle::Local(2);
    assert!(
        resolve_handle(world.world(), child).is_some(),
        "the prefab-declared child keeps its prefab source id"
    );
    assert_eq!(
        leaf(&world, &registry, child, "Transform", "translation.y"),
        FieldValue::F32(4.0)
    );
    let rows = inspect::node_rows(world.world());
    let child_row = rows
        .iter()
        .find(|row| row.handle == "local:2")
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
