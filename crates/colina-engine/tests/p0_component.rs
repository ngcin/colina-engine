//! Component registry tests: builtin defaults, version migration with
//! unknown-field preservation, field metadata, live reads, the write surface,
//! plus `PrefabLibrary::insert` structural guards.

use std::collections::BTreeSet;

use bevy_ecs::component::Component;
use bevy_ecs::entity::Entity;
use bevy_ecs::world::{EntityRef, EntityWorldMut, World};
use glam::Vec2;
use serde_json::{json, Value};

use colina_engine::component::{
    ComponentCategory, ComponentDescriptor, ComponentError, ComponentRegistry, FieldKind,
    FieldSchema, FieldValue,
};
use colina_engine::components::{
    Collider, ColliderShape, CollisionLayer, Health, Hitbox, Player, SpriteAnchor, SpriteColor,
    SwarmProfile, Team, TerrainCells, TerrainLayer, TileCells, TileLayer, Tilemap, Velocity,
    WorldWrap,
};
use colina_engine::layers::{VisibilityLayer, LAYER_COUNT};
use colina_engine::ordering::RenderOrder;
use colina_engine::scene::{PrefabLibrary, SceneError, SceneFile, SceneKind};
use colina_engine::transform::{GlobalTransform, LocalTransform};
use colina_engine::{Animator, AssetGuid, EngineWorld, SceneNodeMeta, SpriteTexture};

const PREFAB_GUID: &str = "018f0000-0000-7000-8000-0000000000aa";

/// Component leaves as the read surface reports them.
type Leaves = Vec<(&'static str, FieldValue)>;

fn prefab_guid() -> AssetGuid {
    AssetGuid::parse(PREFAB_GUID).expect("fixed guid literal parses")
}

/// Version-2 component whose migration renames `old` to `new`.
fn renamed_descriptor() -> ComponentDescriptor {
    fn default_value() -> Value {
        json!({ "new": 0 })
    }

    fn schema() -> &'static [FieldSchema] {
        static FIELDS: &[FieldSchema] = &[FieldSchema {
            name: "new",
            kind: FieldKind::I32,
            required: true,
            read_only: false,
        }];
        FIELDS
    }

    fn read(_world: &World, _entity: &EntityRef) -> Option<Vec<(&'static str, FieldValue)>> {
        None
    }

    fn write(_entity: &mut EntityWorldMut, field: &str, _value: FieldValue) -> Result<(), String> {
        Err(format!("field \"{field}\" is not writable"))
    }

    fn migrate(from: u32, value: &mut Value) -> Result<(), String> {
        if from != 1 {
            return Err(format!("unsupported source version {from}"));
        }
        let object = value
            .as_object_mut()
            .ok_or_else(|| "component value must be an object".to_owned())?;
        let old = object
            .remove("old")
            .ok_or_else(|| "missing field \"old\"".to_owned())?;
        object.insert("new".to_owned(), old);
        Ok(())
    }

    ComponentDescriptor {
        id: "Renamed",
        version: 2,
        default: default_value,
        schema,
        category: ComponentCategory::ScriptData,
        read,
        write,
        insert: None,
        remove: None,
        migrate: Some(migrate),
    }
}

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

    fn read(_world: &World, entity: &EntityRef) -> Option<Leaves> {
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

fn read_leaves(
    world: &EngineWorld,
    registry: &ComponentRegistry,
    id: &str,
    entity: Entity,
) -> Option<Leaves> {
    let descriptor = registry.get(id).expect("descriptor is registered");
    let entity_ref = world.world().get_entity(entity).ok()?;
    (descriptor.read)(world.world(), &entity_ref)
}

fn write_leaf(
    world: &mut EngineWorld,
    registry: &ComponentRegistry,
    id: &str,
    entity: Entity,
    field: &str,
    value: FieldValue,
) -> Result<(), String> {
    let descriptor = registry.get(id).expect("descriptor is registered");
    let mut entity_mut = world.world_mut().entity_mut(entity);
    (descriptor.write)(&mut entity_mut, field, value)
}

/// Every registered component's leaves on one entity, in registry order.
fn entity_snapshot(
    world: &EngineWorld,
    registry: &ComponentRegistry,
    entity: Entity,
) -> Vec<(&'static str, Option<Leaves>)> {
    registry
        .ids()
        .map(|id| (id, read_leaves(world, registry, id, entity)))
        .collect()
}

/// Every writable and non-writable builtin component on one entity, with a
/// derived global transform cached the way the scene loader leaves it.
fn spawn_full_entity(world: &mut EngineWorld) -> Entity {
    let local = LocalTransform {
        translation: Vec2::new(5.0, -3.0),
        rotation: 0.5,
        scale: Vec2::new(2.0, 2.0),
    };
    world
        .world_mut()
        .spawn((
            local,
            GlobalTransform::from_local(local),
            SpriteAnchor(Vec2::new(0.5, 0.5)),
            Team(0),
            Health(7.0, 9.0),
            Velocity(Vec2::new(1.0, 2.0)),
            RenderOrder {
                layer: 1,
                z: -2,
                y_sort: false,
            },
            VisibilityLayer(2),
            SpriteColor {
                r: 40,
                g: 80,
                b: 120,
                a: 200,
            },
            WorldWrap::default(),
            SwarmProfile::default(),
            Player,
        ))
        .id()
}

#[test]
fn registry_rejects_duplicate_ids() {
    let mut registry = ComponentRegistry::new();
    registry
        .register(renamed_descriptor())
        .expect("first registration succeeds");

    match registry.register(renamed_descriptor()) {
        Err(ComponentError::DuplicateId(id)) => assert_eq!(id, "Renamed"),
        other => panic!("expected DuplicateId, got {other:?}"),
    }
}

#[test]
fn builtin_defaults_are_stable() {
    let registry = ComponentRegistry::with_builtins();

    assert_eq!(
        registry.default_value("Transform"),
        Some(json!({
            "translation": [0.0, 0.0],
            "rotation": 0.0,
            "scale": [1.0, 1.0],
        }))
    );
    assert_eq!(
        registry.default_value("SpriteAnchor"),
        Some(json!([0.5, 0.5]))
    );
    assert_eq!(
        registry.default_value("RenderOrder"),
        Some(json!({ "layer": 0, "z": 0, "y_sort": false }))
    );
    assert_eq!(registry.default_value("VisibilityLayer"), Some(json!(0)));
    assert_eq!(registry.default_value("Team"), Some(json!(1)));
    assert_eq!(
        registry.default_value("SpriteColor"),
        Some(json!({ "r": 255, "g": 255, "b": 255, "a": 255 }))
    );
    assert_eq!(registry.default_value("Health"), Some(json!([10.0, 10.0])));
    assert_eq!(registry.default_value("Velocity"), Some(json!([0.0, 0.0])));
    assert_eq!(
        registry.default_value("WorldWrap"),
        Some(json!({ "width": 1280.0, "height": 720.0 }))
    );
    assert_eq!(
        registry.default_value("SwarmProfile"),
        Some(json!({
            "speed": 60.0,
            "health": 10.0,
            "damage": 1.0,
            "reach": 16.0,
            "attack_ticks": 10,
            "radius": 8.0,
            "separation": 16.0,
            "sight": 256.0,
        }))
    );
    assert_eq!(
        registry.default_value("Tilemap"),
        Some(json!({ "width": 64, "height": 64, "tile_size": 16 }))
    );
    assert_eq!(
        registry.default_value("TileLayer"),
        Some(json!({
            "tileset": "00000000-0000-0000-0000-000000000000",
            "collision": true,
        }))
    );
    assert_eq!(
        registry.default_value("TerrainLayer"),
        Some(json!({
            "tileset": "00000000-0000-0000-0000-000000000000",
            "collision": true,
        }))
    );
    assert_eq!(
        registry.default_value("Collider"),
        Some(json!({
            "shape": "box",
            "half": [8.0, 8.0],
            "offset": [0.0, 0.0],
        }))
    );
    assert_eq!(
        registry.default_value("SpriteTexture"),
        Some(json!({
            "guid": "00000000-0000-0000-0000-000000000000",
            "region": 0,
        }))
    );
    assert_eq!(registry.default_value("SceneNode"), Some(json!({})));
    for id in ["Player", "Monster", "Hitbox", "CollisionLayer"] {
        assert_eq!(
            registry.default_value(id),
            Some(Value::Null),
            "{id} has no authoring payload"
        );
    }

    for id in [
        "Transform",
        "SpriteAnchor",
        "RenderOrder",
        "SpriteTexture",
        "VisibilityLayer",
        "Team",
        "Health",
        "Velocity",
        "Collider",
        "SpriteColor",
        "WorldWrap",
        "SwarmProfile",
        "Tilemap",
        "TileLayer",
        "TerrainLayer",
        "CollisionLayer",
        "Player",
        "Monster",
        "Hitbox",
        "SceneNode",
    ] {
        let descriptor = registry.get(id).expect("builtin descriptor is registered");
        assert_eq!(descriptor.version, 1, "{id} starts at version 1");
    }
}

#[test]
fn field_kinds_have_stable_names_and_ranges() {
    for (kind, name) in [
        (FieldKind::F32, "f32"),
        (FieldKind::Vec2, "vec2"),
        (FieldKind::Bool, "bool"),
        (FieldKind::I32, "i32"),
        (FieldKind::I16, "i16"),
        (FieldKind::U8, "u8"),
        (FieldKind::String, "string"),
    ] {
        assert_eq!(kind.as_str(), name);
    }

    assert_eq!(FieldKind::U8.range(), Some((0.0, 255.0)));
    assert_eq!(FieldKind::I16.range(), Some((-32768.0, 32767.0)));
    assert_eq!(FieldKind::I32.range(), Some((-2147483648.0, 2147483647.0)));
    for kind in [
        FieldKind::F32,
        FieldKind::Vec2,
        FieldKind::Bool,
        FieldKind::String,
    ] {
        assert_eq!(kind.range(), None, "{} has no integer range", kind.as_str());
    }
}

#[test]
fn builtin_field_tables_cover_the_registry_kinds() {
    let registry = ComponentRegistry::with_builtins();
    let mut kinds = BTreeSet::new();
    for id in registry.ids() {
        let descriptor = registry.get(id).expect("builtin descriptor is registered");
        for field in (descriptor.schema)() {
            kinds.insert(field.kind.as_str());
        }
    }
    // The builtins exercise every field kind; `string` appears only on scene
    // node metadata.
    assert_eq!(
        kinds,
        BTreeSet::from(["bool", "f32", "i16", "i32", "string", "u8", "vec2"])
    );
}

#[test]
fn transform_world_fields_are_derived_not_authored() {
    let registry = ComponentRegistry::with_builtins();
    let transform = registry.get("Transform").expect("Transform is registered");
    let world_fields: Vec<&FieldSchema> = (transform.schema)()
        .iter()
        .filter(|field| field.name.starts_with("world_"))
        .collect();
    assert_eq!(world_fields.len(), 3, "every world value has a row");
    for field in world_fields {
        assert!(field.read_only, "{} is derived", field.name);
        assert!(!field.required, "{} never appears in a file", field.name);
    }
}

#[test]
fn component_categories_have_stable_names_and_order() {
    for (order, (category, name)) in [
        (ComponentCategory::Transform, "transform"),
        (ComponentCategory::Render, "render"),
        (ComponentCategory::Physics, "physics"),
        (ComponentCategory::Gameplay, "gameplay"),
        (ComponentCategory::ScriptData, "script_data"),
        (ComponentCategory::EditorMeta, "editor_meta"),
    ]
    .into_iter()
    .enumerate()
    {
        assert_eq!(category.as_str(), name);
        assert_eq!(
            category.order() as usize,
            order,
            "{name} keeps its declaration order"
        );
    }
}

#[test]
fn ordered_puts_categories_first_then_ids() {
    let registry = ComponentRegistry::with_builtins();
    let seen: Vec<(&str, &str)> = registry
        .ordered()
        .iter()
        .map(|descriptor| (descriptor.category.as_str(), descriptor.id))
        .collect();
    assert_eq!(
        seen,
        vec![
            ("transform", "Transform"),
            ("render", "Animator"),
            ("render", "RenderOrder"),
            ("render", "SpriteAnchor"),
            ("render", "SpriteColor"),
            ("render", "SpriteTexture"),
            ("render", "VisibilityLayer"),
            ("physics", "Collider"),
            ("gameplay", "CollisionLayer"),
            ("gameplay", "Health"),
            ("gameplay", "Hitbox"),
            ("gameplay", "Monster"),
            ("gameplay", "Player"),
            ("gameplay", "SwarmProfile"),
            ("gameplay", "Team"),
            ("gameplay", "TerrainLayer"),
            ("gameplay", "TileLayer"),
            ("gameplay", "Tilemap"),
            ("gameplay", "Velocity"),
            ("gameplay", "WorldWrap"),
            ("editor_meta", "SceneNode"),
        ]
    );
}

fn value_kind(value: &FieldValue) -> FieldKind {
    match value {
        FieldValue::F32(_) => FieldKind::F32,
        // No builtin read produces a user-component number.
        FieldValue::F64(_) => panic!("a builtin read must not produce an f64 leaf"),
        FieldValue::Bool(_) => FieldKind::Bool,
        FieldValue::I32(_) => FieldKind::I32,
        FieldValue::I16(_) => FieldKind::I16,
        FieldValue::U8(_) => FieldKind::U8,
        FieldValue::String(_) => FieldKind::String,
    }
}

/// Leaves one field contributes: a Vec2 splits into `<name>.x` / `<name>.y`,
/// every other kind keeps its name.
fn expected_leaves(schema: &[FieldSchema]) -> Vec<(String, FieldKind)> {
    let mut leaves = Vec::new();
    for field in schema {
        match field.kind {
            FieldKind::Vec2 => {
                leaves.push((format!("{}.x", field.name), FieldKind::F32));
                leaves.push((format!("{}.y", field.name), FieldKind::F32));
            }
            kind => leaves.push((field.name.to_owned(), kind)),
        }
    }
    leaves
}

#[test]
fn builtin_reads_match_their_field_tables() {
    let mut world = EngineWorld::new();
    let player = world.spawn_player(10.0, 20.0);
    let monster = world.spawn_monster(100.0, 100.0);
    // Hitbox children carry no transform: they cover the label components and
    // the "component absent" answer.
    let hitbox = world
        .world()
        .iter_entities()
        .find(|entity| entity.contains::<Hitbox>())
        .map(|entity| entity.id())
        .expect("the player prefab spawns a hitbox child");
    // Scene node metadata also carries no transform; it covers the
    // editor-facing row.
    let scene_node = world
        .world_mut()
        .spawn(SceneNodeMeta {
            source_id: 5,
            source_asset: prefab_guid(),
            local_id: 3,
            name: "Turret B".to_owned(),
            order: 1,
            visible: true,
            locked: false,
            hidden: false,
            instance_of: None,
        })
        .id();

    let registry = ComponentRegistry::with_builtins();
    // The texture, animator and anchor components ride the monster probe:
    // none has a prefab default.
    world.world_mut().entity_mut(monster).insert((
        SpriteTexture {
            guid: AssetGuid::nil(),
            region: 0,
        },
        Animator::default(),
        SpriteAnchor(Vec2::new(0.5, 1.0)),
        Collider::default(),
        SpriteColor {
            r: 10,
            g: 20,
            b: 30,
            a: 40,
        },
        WorldWrap::default(),
        SwarmProfile::default(),
        Tilemap::default(),
        TileLayer::default(),
        TerrainLayer::default(),
        CollisionLayer,
    ));
    let descriptors = registry.ordered();
    assert_eq!(descriptors.len(), 21, "all builtins take part");

    for descriptor in descriptors {
        let (_, leaves) = [player, monster, hitbox, scene_node]
            .into_iter()
            .find_map(|entity| {
                let entity_ref = world.world().get_entity(entity).ok()?;
                let leaves = (descriptor.read)(world.world(), &entity_ref)?;
                Some((entity, leaves))
            })
            .unwrap_or_else(|| panic!("no probe entity carries {}", descriptor.id));

        let actual: Vec<(String, FieldKind)> = leaves
            .iter()
            .map(|(path, value)| ((*path).to_owned(), value_kind(value)))
            .collect();
        let mut expected = expected_leaves((descriptor.schema)());
        if descriptor.id == "Collider" {
            // Only the active shape's geometry is read; the probe is a box,
            // so `radius` is absent and the Inspector shows "—".
            expected.retain(|(path, _)| path != "radius");
        }
        assert_eq!(
            actual, expected,
            "{} reads exactly its field table",
            descriptor.id
        );
    }

    // Values come from the live components, not from defaults.
    let player_ref = world.world().get_entity(player).expect("player is alive");
    let transform = registry.get("Transform").expect("Transform is registered");
    let leaves = (transform.read)(world.world(), &player_ref).expect("player has a transform");
    assert!(leaves.contains(&("translation.x", FieldValue::F32(10.0))));
    assert!(leaves.contains(&("translation.y", FieldValue::F32(20.0))));
    assert!(leaves.contains(&("world_translation.x", FieldValue::F32(10.0))));
    assert!(leaves.contains(&("world_translation.y", FieldValue::F32(20.0))));
    let team = registry.get("Team").expect("Team is registered");
    assert_eq!(
        (team.read)(world.world(), &player_ref),
        Some(vec![("value", FieldValue::U8(0))])
    );
    // An animator without a loaded clip shows no frame, and without a set
    // reads the nil binding.
    let monster_ref = world.world().get_entity(monster).expect("monster is alive");
    let color = registry
        .get("SpriteColor")
        .expect("SpriteColor is registered");
    assert_eq!(
        (color.read)(world.world(), &monster_ref),
        Some(vec![
            ("r", FieldValue::U8(10)),
            ("g", FieldValue::U8(20)),
            ("b", FieldValue::U8(30)),
            ("a", FieldValue::U8(40)),
        ]),
        "all four channels read from the live component"
    );
    let animator = registry.get("Animator").expect("Animator is registered");
    assert_eq!(
        (animator.read)(world.world(), &monster_ref),
        Some(vec![
            ("clip", FieldValue::String(AssetGuid::nil().to_string())),
            ("set", FieldValue::String(AssetGuid::nil().to_string())),
            ("speed", FieldValue::I32(100)),
            ("playing", FieldValue::Bool(true)),
            ("frame", FieldValue::I32(-1)),
        ])
    );

    // A label reads an empty list when present and `None` when absent.
    let player_tag = registry.get("Player").expect("Player is registered");
    assert_eq!(
        (player_tag.read)(world.world(), &player_ref),
        Some(Vec::new())
    );
    let hitbox_ref = world.world().get_entity(hitbox).expect("hitbox is alive");
    assert_eq!((player_tag.read)(world.world(), &hitbox_ref), None);
    let hitbox_tag = registry.get("Hitbox").expect("Hitbox is registered");
    assert_eq!(
        (hitbox_tag.read)(world.world(), &hitbox_ref),
        Some(Vec::new())
    );
    let transform_read = (transform.read)(world.world(), &hitbox_ref);
    assert_eq!(transform_read, None, "no transform, no Transform section");

    // Scene node metadata reads the display name and the two authoring flags.
    let scene_row = registry.get("SceneNode").expect("SceneNode is registered");
    let node_ref = world
        .world()
        .get_entity(scene_node)
        .expect("scene node entity is alive");
    assert_eq!(
        (scene_row.read)(world.world(), &node_ref),
        Some(vec![
            ("name", FieldValue::String("Turret B".to_owned())),
            ("visible", FieldValue::Bool(true)),
            ("locked", FieldValue::Bool(false)),
        ])
    );
}

#[test]
fn transform_read_falls_back_to_the_local_transform() {
    let mut world = EngineWorld::new();
    let entity = world
        .world_mut()
        .spawn(LocalTransform {
            translation: Vec2::new(5.0, -3.0),
            rotation: 0.5,
            scale: Vec2::new(2.0, 2.0),
        })
        .id();
    let registry = ComponentRegistry::with_builtins();
    let entity_ref = world.world().get_entity(entity).expect("entity is alive");
    let transform = registry.get("Transform").expect("Transform is registered");
    let leaves =
        (transform.read)(world.world(), &entity_ref).expect("the entity has a local transform");
    let leaf = |name: &str| {
        leaves
            .iter()
            .find(|(path, _)| *path == name)
            .map(|(_, value)| value.clone())
            .unwrap_or_else(|| panic!("missing leaf {name}"))
    };
    assert_eq!(leaf("translation.x"), FieldValue::F32(5.0));
    assert_eq!(leaf("translation.y"), FieldValue::F32(-3.0));
    assert_eq!(leaf("rotation"), FieldValue::F32(0.5));
    assert_eq!(leaf("world_translation.x"), FieldValue::F32(5.0));
    assert_eq!(leaf("world_translation.y"), FieldValue::F32(-3.0));
    assert_eq!(leaf("world_scale.x"), FieldValue::F32(2.0));
    assert_eq!(leaf("world_scale.y"), FieldValue::F32(2.0));
    match leaf("world_rotation") {
        FieldValue::F32(rotation) => assert!((rotation - 0.5).abs() < 1e-6),
        other => panic!("world_rotation is a float, got {other:?}"),
    }
}

#[test]
fn field_values_serialize_to_json_scalars() {
    assert_eq!(
        serde_json::to_value(FieldValue::F32(1.5)).expect("finite float serializes"),
        json!(1.5)
    );
    assert_eq!(
        serde_json::to_value(FieldValue::F64(0.1)).expect("finite f64 serializes"),
        json!(0.1),
        "a user number keeps its f64 precision"
    );
    assert_eq!(
        serde_json::to_value(FieldValue::Bool(false)).expect("bool serializes"),
        json!(false)
    );
    assert_eq!(
        serde_json::to_value(FieldValue::I32(-7)).expect("i32 serializes"),
        json!(-7)
    );
    assert_eq!(
        serde_json::to_value(FieldValue::I16(-300)).expect("i16 serializes"),
        json!(-300)
    );
    assert_eq!(
        serde_json::to_value(FieldValue::U8(255)).expect("u8 serializes"),
        json!(255)
    );
    assert_eq!(
        serde_json::to_value(FieldValue::String("Turret B".to_owned())).expect("string serializes"),
        json!("Turret B")
    );
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(
            serde_json::to_value(FieldValue::F32(value)).expect("non-finite float serializes"),
            Value::Null,
            "{value} has no JSON number"
        );
    }
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            serde_json::to_value(FieldValue::F64(value)).expect("non-finite f64 serializes"),
            Value::Null,
            "{value} has no JSON number"
        );
    }
}

#[test]
fn migration_from_old_version_preserves_unknown_fields() {
    let mut registry = ComponentRegistry::new();
    registry
        .register(renamed_descriptor())
        .expect("register v2 descriptor");

    let mut value = json!({ "old": 3, "future": true, "nested": { "keep": "me" } });
    registry
        .migrate("Renamed", 1, &mut value)
        .expect("v1 -> v2 migration succeeds");

    assert_eq!(value["new"], json!(3), "old field is renamed");
    assert!(value.get("old").is_none(), "old field is consumed");
    assert_eq!(value["future"], json!(true), "unknown field survives");
    assert_eq!(
        value["nested"]["keep"],
        json!("me"),
        "unknown nested data survives"
    );
}

#[test]
fn migration_callback_failure_is_reported() {
    let mut registry = ComponentRegistry::new();
    registry
        .register(renamed_descriptor())
        .expect("register v2 descriptor");

    let mut value = json!({ "future": 1 });
    match registry.migrate("Renamed", 1, &mut value) {
        Err(ComponentError::MigrationFailed { id, from, message }) => {
            assert_eq!(id, "Renamed");
            assert_eq!(from, 1);
            assert!(
                message.contains("old"),
                "failure message names the missing field: {message}"
            );
        }
        other => panic!("expected MigrationFailed, got {other:?}"),
    }
}

#[test]
fn migrate_equal_version_is_noop() {
    let mut registry = ComponentRegistry::new();
    registry
        .register(renamed_descriptor())
        .expect("register v2 descriptor");

    let mut value = json!({ "new": 7, "future": [1, 2] });
    let before = value.clone();
    registry
        .migrate("Renamed", 2, &mut value)
        .expect("same version needs no migration");
    assert_eq!(value, before);
}

#[test]
fn migrate_without_path_is_error() {
    let registry = ComponentRegistry::with_builtins();
    let mut value = json!({ "translation": [0.0, 0.0], "rotation": 0.0, "scale": [1.0, 1.0] });
    match registry.migrate("Transform", 0, &mut value) {
        Err(ComponentError::MigrationFailed { id, from, .. }) => {
            assert_eq!(id, "Transform");
            assert_eq!(from, 0);
        }
        other => panic!("expected MigrationFailed, got {other:?}"),
    }
}

#[test]
fn migrate_from_newer_version_is_error() {
    let registry = ComponentRegistry::with_builtins();
    let mut value = json!({});
    match registry.migrate("Transform", 2, &mut value) {
        Err(ComponentError::MigrationFailed { from: 2, .. }) => {}
        other => panic!("expected MigrationFailed, got {other:?}"),
    }
}

#[test]
fn unknown_component_is_error() {
    let registry = ComponentRegistry::with_builtins();
    let mut value = json!({});
    match registry.migrate("NoSuchComponent", 1, &mut value) {
        Err(ComponentError::UnknownComponent(id)) => assert_eq!(id, "NoSuchComponent"),
        other => panic!("expected UnknownComponent, got {other:?}"),
    }
}

#[test]
fn prefab_insert_rejects_non_prefab_files() {
    let mut library = PrefabLibrary::new();
    assert_eq!(
        library.insert(prefab_guid(), SceneFile::new(SceneKind::Scene)),
        Err(SceneError::NotAPrefab)
    );
    assert!(library.is_empty(), "a rejected insert stores nothing");
}

#[test]
fn prefab_insert_requires_exactly_one_root() {
    let mut library = PrefabLibrary::new();

    let empty = SceneFile::new(SceneKind::Prefab);
    assert_eq!(
        library.insert(prefab_guid(), empty),
        Err(SceneError::PrefabMultipleRoots {
            guid: prefab_guid(),
            roots: 0,
        })
    );

    let mut two_roots = SceneFile::new(SceneKind::Prefab);
    two_roots.add_root("a");
    two_roots.add_root("b");
    assert_eq!(
        library.insert(prefab_guid(), two_roots),
        Err(SceneError::PrefabMultipleRoots {
            guid: prefab_guid(),
            roots: 2,
        })
    );
    assert!(library.is_empty(), "a rejected insert stores nothing");
}

#[test]
fn prefab_insert_rejects_invalid_structure() {
    let mut library = PrefabLibrary::new();

    let mut broken = SceneFile::new(SceneKind::Prefab);
    broken.add_root("root");
    broken.add_child(999, "orphan");
    assert_eq!(
        library.insert(prefab_guid(), broken),
        Err(SceneError::MissingParent {
            node: 2,
            parent: 999,
        })
    );
    assert!(library.is_empty(), "a rejected insert stores nothing");

    // A failed insert must not replace the existing valid entry.
    let mut valid = SceneFile::new(SceneKind::Prefab);
    valid.add_root("valid");
    library
        .insert(prefab_guid(), valid)
        .expect("valid prefab inserts");

    let mut stale = SceneFile::new(SceneKind::Prefab);
    let stale_root = stale.add_root("stale");
    stale.next_local_id = stale_root;
    assert_eq!(
        library.insert(prefab_guid(), stale),
        Err(SceneError::NextLocalIdTooSmall {
            next_local_id: 1,
            max_id: 1,
        })
    );
    let stored = library
        .get(prefab_guid())
        .and_then(|file| file.node(1))
        .map(|node| node.name.as_str());
    assert_eq!(stored, Some("valid"), "previous entry stays intact");
}

#[test]
fn attachable_builtins_insert_their_default_and_remove_cleanly() {
    let registry = ComponentRegistry::with_builtins();
    let cases: Vec<(&str, Leaves)> = vec![
        (
            "SpriteAnchor",
            vec![
                ("anchor.x", FieldValue::F32(0.5)),
                ("anchor.y", FieldValue::F32(0.5)),
            ],
        ),
        ("Team", vec![("value", FieldValue::U8(1))]),
        (
            "SpriteColor",
            vec![
                ("r", FieldValue::U8(255)),
                ("g", FieldValue::U8(255)),
                ("b", FieldValue::U8(255)),
                ("a", FieldValue::U8(255)),
            ],
        ),
        (
            "Health",
            vec![
                ("current", FieldValue::F32(10.0)),
                ("max", FieldValue::F32(10.0)),
            ],
        ),
        (
            "Velocity",
            vec![
                ("value.x", FieldValue::F32(0.0)),
                ("value.y", FieldValue::F32(0.0)),
            ],
        ),
        (
            "SpriteTexture",
            vec![
                (
                    "guid",
                    FieldValue::String("00000000-0000-0000-0000-000000000000".to_owned()),
                ),
                ("region", FieldValue::I32(0)),
            ],
        ),
        (
            "Collider",
            vec![
                ("shape", FieldValue::String("box".to_owned())),
                ("half.x", FieldValue::F32(8.0)),
                ("half.y", FieldValue::F32(8.0)),
                ("offset.x", FieldValue::F32(0.0)),
                ("offset.y", FieldValue::F32(0.0)),
            ],
        ),
        (
            "WorldWrap",
            vec![
                ("width", FieldValue::F32(1280.0)),
                ("height", FieldValue::F32(720.0)),
            ],
        ),
        (
            "SwarmProfile",
            vec![
                ("speed", FieldValue::F32(60.0)),
                ("health", FieldValue::F32(10.0)),
                ("damage", FieldValue::F32(1.0)),
                ("reach", FieldValue::F32(16.0)),
                ("attack_ticks", FieldValue::I32(10)),
                ("radius", FieldValue::F32(8.0)),
                ("separation", FieldValue::F32(16.0)),
                ("sight", FieldValue::F32(256.0)),
                ("splash", FieldValue::F32(0.0)),
                ("damage_type", FieldValue::U8(0)),
                ("armor", FieldValue::U8(0)),
                ("leak_damage", FieldValue::F32(0.0)),
                ("leak_x", FieldValue::F32(0.0)),
            ],
        ),
        (
            "Tilemap",
            vec![
                ("width", FieldValue::I32(64)),
                ("height", FieldValue::I32(64)),
                ("tile_size", FieldValue::I32(16)),
            ],
        ),
        (
            "TileLayer",
            vec![
                (
                    "tileset",
                    FieldValue::String("00000000-0000-0000-0000-000000000000".to_owned()),
                ),
                ("collision", FieldValue::Bool(true)),
            ],
        ),
        (
            "TerrainLayer",
            vec![
                (
                    "tileset",
                    FieldValue::String("00000000-0000-0000-0000-000000000000".to_owned()),
                ),
                ("collision", FieldValue::Bool(true)),
            ],
        ),
        ("CollisionLayer", Vec::new()),
        ("Player", Vec::new()),
        ("Monster", Vec::new()),
        ("Hitbox", Vec::new()),
    ];

    let mut world = EngineWorld::new();
    for (id, default_leaves) in cases {
        let descriptor = registry.get(id).expect("builtin descriptor is registered");
        let insert = descriptor
            .insert
            .expect("attachable component has an insert");
        let remove = descriptor
            .remove
            .expect("attachable component has a remove");
        let entity = world.world_mut().spawn_empty().id();

        assert_eq!(
            read_leaves(&world, &registry, id, entity),
            None,
            "{id} reads nothing before the insert"
        );
        {
            let mut entity_mut = world.world_mut().entity_mut(entity);
            insert(&mut entity_mut).expect("the registry default inserts");
        }
        assert_eq!(
            read_leaves(&world, &registry, id, entity),
            Some(default_leaves),
            "{id} reads its default after the insert"
        );
        {
            let mut entity_mut = world.world_mut().entity_mut(entity);
            remove(&mut entity_mut);
        }
        assert_eq!(
            read_leaves(&world, &registry, id, entity),
            None,
            "{id} reads nothing after the remove"
        );
    }
}

#[test]
fn adding_a_layer_component_removes_its_sibling_and_dense_cells() {
    let registry = ComponentRegistry::with_builtins();
    let mut world = EngineWorld::new();

    let tile_into_terrain = world.world_mut().spawn_empty().id();
    world
        .world_mut()
        .entity_mut(tile_into_terrain)
        .insert((TerrainLayer::default(), TerrainCells(vec![1, 2])));
    {
        let insert = registry
            .get("TileLayer")
            .expect("TileLayer is registered")
            .insert
            .expect("TileLayer is attachable");
        let mut entity_mut = world.world_mut().entity_mut(tile_into_terrain);
        insert(&mut entity_mut).expect("the TileLayer default inserts");
    }
    assert!(world.world().get::<TileLayer>(tile_into_terrain).is_some());
    assert!(
        world
            .world()
            .get::<TerrainLayer>(tile_into_terrain)
            .is_none(),
        "adding TileLayer removes the sibling TerrainLayer"
    );
    assert!(
        world
            .world()
            .get::<TerrainCells>(tile_into_terrain)
            .is_none(),
        "the terrain cells leave with the sibling TerrainLayer"
    );

    let terrain_into_tile = world.world_mut().spawn_empty().id();
    world
        .world_mut()
        .entity_mut(terrain_into_tile)
        .insert((TileLayer::default(), TileCells(vec![1, 2])));
    {
        let insert = registry
            .get("TerrainLayer")
            .expect("TerrainLayer is registered")
            .insert
            .expect("TerrainLayer is attachable");
        let mut entity_mut = world.world_mut().entity_mut(terrain_into_tile);
        insert(&mut entity_mut).expect("the TerrainLayer default inserts");
    }
    assert!(world
        .world()
        .get::<TerrainLayer>(terrain_into_tile)
        .is_some());
    assert!(
        world.world().get::<TileLayer>(terrain_into_tile).is_none(),
        "adding TerrainLayer removes the sibling TileLayer"
    );
    assert!(
        world.world().get::<TileCells>(terrain_into_tile).is_none(),
        "the tile cells leave with the sibling TileLayer"
    );
}

#[test]
fn builtin_descriptors_agree_on_attachable() {
    let registry = ComponentRegistry::with_builtins();
    let expected = [
        ("Transform", false),
        ("RenderOrder", false),
        ("VisibilityLayer", false),
        ("SpriteAnchor", true),
        ("Health", true),
        ("Hitbox", true),
        ("Monster", true),
        ("Player", true),
        ("Team", true),
        ("SpriteColor", true),
        ("Velocity", true),
        ("Collider", true),
        ("WorldWrap", true),
        ("SwarmProfile", true),
        ("Tilemap", true),
        ("TileLayer", true),
        ("TerrainLayer", true),
        ("CollisionLayer", true),
        ("SpriteTexture", true),
        ("SceneNode", false),
    ];
    for (id, attachable) in expected {
        let descriptor = registry.get(id).expect("builtin descriptor is registered");
        assert_eq!(
            descriptor.insert.is_some(),
            descriptor.remove.is_some(),
            "{id} keeps insert and remove together"
        );
        assert_eq!(descriptor.insert.is_some(), attachable, "{id} insert");
        assert_eq!(descriptor.attachable(), attachable, "{id} attachable()");
    }
}

#[test]
fn world_wrap_writes_accept_positive_finite_extents_and_reject_the_rest() {
    let registry = ComponentRegistry::with_builtins();
    let mut world = EngineWorld::new();
    let entity = world.world_mut().spawn_empty().id();
    let insert = registry
        .get("WorldWrap")
        .expect("WorldWrap is registered")
        .insert
        .expect("WorldWrap is attachable");
    insert(&mut world.world_mut().entity_mut(entity)).expect("the default inserts");
    assert_eq!(
        read_leaves(&world, &registry, "WorldWrap", entity),
        Some(vec![
            ("width", FieldValue::F32(1280.0)),
            ("height", FieldValue::F32(720.0)),
        ])
    );

    write_leaf(
        &mut world,
        &registry,
        "WorldWrap",
        entity,
        "width",
        FieldValue::F32(640.0),
    )
    .expect("a positive width writes");
    write_leaf(
        &mut world,
        &registry,
        "WorldWrap",
        entity,
        "height",
        FieldValue::F32(360.0),
    )
    .expect("a positive height writes");
    assert_eq!(
        read_leaves(&world, &registry, "WorldWrap", entity),
        Some(vec![
            ("width", FieldValue::F32(640.0)),
            ("height", FieldValue::F32(360.0)),
        ])
    );

    let before = read_leaves(&world, &registry, "WorldWrap", entity);
    for (field, value) in [
        ("width", FieldValue::F32(0.0)),
        ("width", FieldValue::F32(-8.0)),
        ("width", FieldValue::F32(f32::NAN)),
        ("height", FieldValue::F32(f32::INFINITY)),
        ("height", FieldValue::F32(f32::NEG_INFINITY)),
        ("width", FieldValue::Bool(true)),
        ("bogus", FieldValue::F32(1.0)),
    ] {
        assert!(
            write_leaf(
                &mut world,
                &registry,
                "WorldWrap",
                entity,
                field,
                value.clone()
            )
            .is_err(),
            "WorldWrap.{field} refuses {value:?}"
        );
    }
    assert_eq!(
        read_leaves(&world, &registry, "WorldWrap", entity),
        before,
        "failed writes leave the component untouched"
    );
    assert_eq!(
        world.world().get::<WorldWrap>(entity),
        Some(&WorldWrap {
            width: 640.0,
            height: 360.0,
        })
    );
}

#[test]
fn swarm_profile_writes_stay_inside_the_documented_ranges() {
    let registry = ComponentRegistry::with_builtins();
    let mut world = EngineWorld::new();
    let entity = world.world_mut().spawn_empty().id();
    let insert = registry
        .get("SwarmProfile")
        .expect("SwarmProfile is registered")
        .insert
        .expect("SwarmProfile is attachable");
    insert(&mut world.world_mut().entity_mut(entity)).expect("the default inserts");
    assert_eq!(
        read_leaves(&world, &registry, "SwarmProfile", entity),
        Some(vec![
            ("speed", FieldValue::F32(60.0)),
            ("health", FieldValue::F32(10.0)),
            ("damage", FieldValue::F32(1.0)),
            ("reach", FieldValue::F32(16.0)),
            ("attack_ticks", FieldValue::I32(10)),
            ("radius", FieldValue::F32(8.0)),
            ("separation", FieldValue::F32(16.0)),
            ("sight", FieldValue::F32(256.0)),
            ("splash", FieldValue::F32(0.0)),
            ("damage_type", FieldValue::U8(0)),
            ("armor", FieldValue::U8(0)),
            ("leak_damage", FieldValue::F32(0.0)),
            ("leak_x", FieldValue::F32(0.0)),
        ])
    );

    // Every documented range accepts its endpoints.
    let valid = [
        ("speed", FieldValue::F32(0.0)),
        ("speed", FieldValue::F32(2000.0)),
        ("health", FieldValue::F32(0.5)),
        ("health", FieldValue::F32(1e7)),
        ("damage", FieldValue::F32(0.0)),
        ("damage", FieldValue::F32(1e7)),
        ("reach", FieldValue::F32(0.0)),
        ("reach", FieldValue::F32(1024.0)),
        ("attack_ticks", FieldValue::I32(1)),
        ("attack_ticks", FieldValue::I32(65_535)),
        ("radius", FieldValue::F32(0.5)),
        ("radius", FieldValue::F32(64.0)),
        ("separation", FieldValue::F32(0.0)),
        ("separation", FieldValue::F32(256.0)),
        ("sight", FieldValue::F32(0.5)),
        ("sight", FieldValue::F32(1024.0)),
        ("splash", FieldValue::F32(0.0)),
        ("splash", FieldValue::F32(128.0)),
        ("damage_type", FieldValue::U8(0)),
        ("damage_type", FieldValue::U8(3)),
        ("armor", FieldValue::U8(0)),
        ("armor", FieldValue::U8(3)),
        ("leak_damage", FieldValue::F32(0.0)),
        ("leak_damage", FieldValue::F32(1e6)),
        ("leak_x", FieldValue::F32(-1e6)),
        ("leak_x", FieldValue::F32(1e6)),
    ];
    for (field, value) in valid {
        write_leaf(
            &mut world,
            &registry,
            "SwarmProfile",
            entity,
            field,
            value.clone(),
        )
        .unwrap_or_else(|err| panic!("SwarmProfile.{field} accepts {value:?}: {err}"));
        let leaves =
            read_leaves(&world, &registry, "SwarmProfile", entity).expect("the profile reads");
        assert!(
            leaves.contains(&(field, value.clone())),
            "SwarmProfile.{field} reads back {value:?}: {leaves:?}"
        );
    }

    let before = read_leaves(&world, &registry, "SwarmProfile", entity);
    for (field, value) in [
        ("speed", FieldValue::F32(-1.0)),
        ("speed", FieldValue::F32(2001.0)),
        ("speed", FieldValue::F32(f32::NAN)),
        ("health", FieldValue::F32(0.0)),
        ("health", FieldValue::F32(10_000_001.0)),
        ("health", FieldValue::F32(f32::INFINITY)),
        ("damage", FieldValue::F32(-0.5)),
        ("damage", FieldValue::F32(10_000_001.0)),
        ("reach", FieldValue::F32(-1.0)),
        ("reach", FieldValue::F32(1024.5)),
        ("attack_ticks", FieldValue::I32(0)),
        ("attack_ticks", FieldValue::I32(65_536)),
        ("radius", FieldValue::F32(0.0)),
        ("radius", FieldValue::F32(65.0)),
        ("radius", FieldValue::F32(f32::NEG_INFINITY)),
        ("separation", FieldValue::F32(-1.0)),
        ("separation", FieldValue::F32(257.0)),
        ("sight", FieldValue::F32(0.0)),
        ("sight", FieldValue::F32(1025.0)),
        ("sight", FieldValue::F32(f32::NAN)),
        ("splash", FieldValue::F32(-1.0)),
        ("splash", FieldValue::F32(128.5)),
        ("splash", FieldValue::F32(f32::NAN)),
        ("damage_type", FieldValue::U8(4)),
        ("armor", FieldValue::U8(4)),
        ("leak_damage", FieldValue::F32(-1.0)),
        ("leak_damage", FieldValue::F32(1_000_001.0)),
        ("leak_damage", FieldValue::F32(f32::INFINITY)),
        ("leak_x", FieldValue::F32(-1_000_001.0)),
        ("leak_x", FieldValue::F32(1_000_001.0)),
        ("leak_x", FieldValue::F32(f32::NEG_INFINITY)),
        ("speed", FieldValue::I32(60)),
        ("damage_type", FieldValue::F32(1.0)),
        ("armor", FieldValue::I32(1)),
        ("attack_ticks", FieldValue::Bool(true)),
        ("bogus", FieldValue::F32(1.0)),
    ] {
        assert!(
            write_leaf(
                &mut world,
                &registry,
                "SwarmProfile",
                entity,
                field,
                value.clone()
            )
            .is_err(),
            "SwarmProfile.{field} refuses {value:?}"
        );
    }
    assert_eq!(
        read_leaves(&world, &registry, "SwarmProfile", entity),
        before,
        "failed writes leave the component untouched"
    );
}

#[test]
fn adding_a_sprite_texture_supplies_the_default_team() {
    let registry = ComponentRegistry::with_builtins();
    let insert = registry
        .get("SpriteTexture")
        .expect("SpriteTexture is registered")
        .insert
        .expect("SpriteTexture is attachable");

    let mut world = EngineWorld::new();
    for (initial_team, expected_team) in [(None, 1), (Some(Team(4)), 4)] {
        let node = world
            .world_mut()
            .spawn(SceneNodeMeta {
                source_id: 1,
                source_asset: AssetGuid::nil(),
                local_id: 1,
                name: "Node".to_owned(),
                order: 0,
                visible: true,
                locked: false,
                hidden: false,
                instance_of: None,
            })
            .id();
        if let Some(team) = initial_team {
            world.world_mut().entity_mut(node).insert(team);
        }
        {
            let mut entity_mut = world.world_mut().entity_mut(node);
            insert(&mut entity_mut).expect("SpriteTexture inserts");
        }
        assert_eq!(
            read_leaves(&world, &registry, "SpriteTexture", node),
            Some(vec![
                (
                    "guid",
                    FieldValue::String("00000000-0000-0000-0000-000000000000".to_owned())
                ),
                ("region", FieldValue::I32(0)),
            ])
        );
        assert_eq!(
            read_leaves(&world, &registry, "Team", node),
            Some(vec![("value", FieldValue::U8(expected_team))]),
            "a sprite gets the default team unless one was present"
        );
    }
}

#[test]
fn leaf_kind_accepts_writable_leaves_and_rejects_the_rest() {
    let registry = ComponentRegistry::with_builtins();
    for (component, field, kind) in [
        ("Transform", "translation.x", FieldKind::F32),
        ("Transform", "translation.y", FieldKind::F32),
        ("Transform", "rotation", FieldKind::F32),
        ("Transform", "scale.x", FieldKind::F32),
        ("Transform", "scale.y", FieldKind::F32),
        ("SpriteAnchor", "anchor.x", FieldKind::F32),
        ("SpriteAnchor", "anchor.y", FieldKind::F32),
        ("RenderOrder", "layer", FieldKind::I16),
        ("RenderOrder", "z", FieldKind::I32),
        ("RenderOrder", "y_sort", FieldKind::Bool),
        ("VisibilityLayer", "value", FieldKind::U8),
        ("Team", "value", FieldKind::U8),
        ("Health", "current", FieldKind::F32),
        ("Health", "max", FieldKind::F32),
        ("Velocity", "value.x", FieldKind::F32),
        ("Velocity", "value.y", FieldKind::F32),
        ("Collider", "shape", FieldKind::String),
        ("Collider", "half.x", FieldKind::F32),
        ("Collider", "half.y", FieldKind::F32),
        ("Collider", "radius", FieldKind::F32),
        ("Collider", "offset.x", FieldKind::F32),
        ("Collider", "offset.y", FieldKind::F32),
        ("WorldWrap", "width", FieldKind::F32),
        ("WorldWrap", "height", FieldKind::F32),
        ("SwarmProfile", "speed", FieldKind::F32),
        ("SwarmProfile", "health", FieldKind::F32),
        ("SwarmProfile", "damage", FieldKind::F32),
        ("SwarmProfile", "reach", FieldKind::F32),
        ("SwarmProfile", "attack_ticks", FieldKind::I32),
        ("SwarmProfile", "radius", FieldKind::F32),
        ("SwarmProfile", "separation", FieldKind::F32),
        ("SwarmProfile", "sight", FieldKind::F32),
        ("SwarmProfile", "splash", FieldKind::F32),
        ("SwarmProfile", "damage_type", FieldKind::U8),
        ("SwarmProfile", "armor", FieldKind::U8),
        ("SwarmProfile", "leak_damage", FieldKind::F32),
        ("SwarmProfile", "leak_x", FieldKind::F32),
        ("Tilemap", "width", FieldKind::I32),
        ("Tilemap", "height", FieldKind::I32),
        ("Tilemap", "tile_size", FieldKind::I32),
        ("TileLayer", "tileset", FieldKind::String),
        ("TileLayer", "collision", FieldKind::Bool),
        ("TerrainLayer", "tileset", FieldKind::String),
        ("TerrainLayer", "collision", FieldKind::Bool),
        ("SpriteTexture", "guid", FieldKind::String),
        ("SpriteTexture", "region", FieldKind::I32),
        ("SceneNode", "name", FieldKind::String),
        ("SceneNode", "visible", FieldKind::Bool),
        ("SceneNode", "locked", FieldKind::Bool),
    ] {
        assert_eq!(
            registry.leaf_kind(component, field),
            Ok(kind),
            "{component}.{field}"
        );
    }

    // Derived leaves are read-only.
    for (component, field) in [
        ("Transform", "world_translation.x"),
        ("Transform", "world_translation.y"),
        ("Transform", "world_rotation"),
        ("Transform", "world_scale.x"),
        ("Transform", "world_scale.y"),
    ] {
        match registry.leaf_kind(component, field) {
            Err(ComponentError::ReadOnlyField {
                id,
                field: reported,
            }) => {
                assert_eq!(id, component);
                assert_eq!(reported, field);
            }
            other => panic!("{component}.{field}: expected ReadOnlyField, got {other:?}"),
        }
    }

    // Unknown leaves: a typo, a missing axis, a vector's bare name and the
    // fields of a label (which has none).
    for (component, field) in [
        ("Transform", "translation.z"),
        ("Transform", "translation"),
        ("Transform", "Rotation"),
        ("Velocity", "value"),
        ("Team", "team"),
        ("VisibilityLayer", "layer"),
        ("Health", "max.0"),
        ("Player", "value"),
    ] {
        match registry.leaf_kind(component, field) {
            Err(ComponentError::UnknownField {
                id,
                field: reported,
            }) => {
                assert_eq!(id, component);
                assert_eq!(reported, field);
            }
            other => panic!("{component}.{field}: expected UnknownField, got {other:?}"),
        }
    }

    match registry.leaf_kind("NoSuchComponent", "size") {
        Err(ComponentError::UnknownComponent(id)) => assert_eq!(id, "NoSuchComponent"),
        other => panic!("expected UnknownComponent, got {other:?}"),
    }
}

#[test]
fn write_rejects_an_absent_component_without_touching_the_world() {
    let registry = ComponentRegistry::with_builtins();
    let mut world = EngineWorld::new();
    let entity = world.world_mut().spawn(Team(2)).id();
    let before = entity_snapshot(&world, &registry, entity);

    for (id, field, value) in [
        ("SpriteAnchor", "anchor.y", FieldValue::F32(0.0)),
        ("Health", "current", FieldValue::F32(1.0)),
        ("Velocity", "value.x", FieldValue::F32(1.0)),
        ("RenderOrder", "z", FieldValue::I32(1)),
        ("Transform", "translation.x", FieldValue::F32(1.0)),
        ("VisibilityLayer", "value", FieldValue::U8(3)),
        ("SpriteColor", "a", FieldValue::U8(3)),
        ("WorldWrap", "width", FieldValue::F32(1.0)),
        ("SwarmProfile", "speed", FieldValue::F32(1.0)),
        ("Tilemap", "width", FieldValue::I32(8)),
        ("TileLayer", "collision", FieldValue::Bool(false)),
        ("TerrainLayer", "collision", FieldValue::Bool(false)),
    ] {
        let write = registry.get(id).expect("descriptor is registered").write;
        let mut entity_mut = world.world_mut().entity_mut(entity);
        assert!(
            write(&mut entity_mut, field, value).is_err(),
            "{id}.{field} fails when the entity carries no {id}"
        );
    }
    assert_eq!(
        entity_snapshot(&world, &registry, entity),
        before,
        "failed writes leave the world untouched"
    );
}

#[test]
fn write_rejects_a_value_kind_mismatch_without_touching_the_world() {
    let registry = ComponentRegistry::with_builtins();
    let mut world = EngineWorld::new();
    let entity = spawn_full_entity(&mut world);
    let before = entity_snapshot(&world, &registry, entity);

    for (id, field, value) in [
        ("Transform", "translation.x", FieldValue::Bool(true)),
        ("Transform", "rotation", FieldValue::I32(1)),
        ("RenderOrder", "layer", FieldValue::F32(1.0)),
        ("RenderOrder", "z", FieldValue::I16(1)),
        ("RenderOrder", "y_sort", FieldValue::U8(1)),
        ("SpriteAnchor", "anchor.x", FieldValue::Bool(true)),
        ("Team", "value", FieldValue::F32(1.0)),
        ("SpriteColor", "r", FieldValue::F32(1.0)),
        ("SpriteColor", "a", FieldValue::I32(1)),
        ("VisibilityLayer", "value", FieldValue::I32(1)),
        ("Health", "current", FieldValue::String("full".to_owned())),
        ("Velocity", "value.y", FieldValue::Bool(false)),
        ("WorldWrap", "width", FieldValue::Bool(true)),
        ("WorldWrap", "height", FieldValue::String("tall".to_owned())),
        ("SwarmProfile", "speed", FieldValue::Bool(true)),
        ("SwarmProfile", "attack_ticks", FieldValue::F32(10.0)),
    ] {
        let write = registry.get(id).expect("descriptor is registered").write;
        let mut entity_mut = world.world_mut().entity_mut(entity);
        assert!(
            write(&mut entity_mut, field, value).is_err(),
            "{id}.{field} rejects a value of another kind"
        );
    }
    assert_eq!(
        entity_snapshot(&world, &registry, entity),
        before,
        "failed writes leave the world untouched"
    );
}

#[test]
fn write_rejects_a_read_only_or_unknown_leaf_without_touching_the_world() {
    let registry = ComponentRegistry::with_builtins();
    let mut world = EngineWorld::new();
    let entity = world
        .world_mut()
        .spawn((
            LocalTransform::default(),
            SceneNodeMeta {
                source_id: 1,
                source_asset: AssetGuid::nil(),
                local_id: 1,
                name: "Node".to_owned(),
                order: 0,
                visible: true,
                locked: false,
                hidden: false,
                instance_of: None,
            },
        ))
        .id();
    let before = entity_snapshot(&world, &registry, entity);

    for (id, field, value) in [
        ("Transform", "world_translation.x", FieldValue::F32(9.0)),
        ("Transform", "translation", FieldValue::F32(9.0)),
        ("Player", "value", FieldValue::U8(1)),
    ] {
        let write = registry.get(id).expect("descriptor is registered").write;
        let mut entity_mut = world.world_mut().entity_mut(entity);
        assert!(
            write(&mut entity_mut, field, value).is_err(),
            "{id}.{field} is not a writable leaf"
        );
    }
    assert_eq!(
        entity_snapshot(&world, &registry, entity),
        before,
        "failed writes leave the world untouched"
    );
}

#[test]
fn write_changes_only_the_targeted_leaf() {
    let registry = ComponentRegistry::with_builtins();
    let mut world = EngineWorld::new();
    let entity = spawn_full_entity(&mut world);

    for (id, field, value) in [
        ("Transform", "translation.x", FieldValue::F32(42.5)),
        ("Transform", "rotation", FieldValue::F32(1.25)),
        ("Transform", "scale.y", FieldValue::F32(3.0)),
        ("RenderOrder", "layer", FieldValue::I16(7)),
        ("RenderOrder", "z", FieldValue::I32(-5)),
        ("RenderOrder", "y_sort", FieldValue::Bool(true)),
        ("SpriteAnchor", "anchor.x", FieldValue::F32(0.25)),
        ("SpriteAnchor", "anchor.y", FieldValue::F32(1.0)),
        ("Team", "value", FieldValue::U8(3)),
        ("SpriteColor", "r", FieldValue::U8(7)),
        ("SpriteColor", "g", FieldValue::U8(8)),
        ("SpriteColor", "b", FieldValue::U8(9)),
        ("SpriteColor", "a", FieldValue::U8(10)),
        ("VisibilityLayer", "value", FieldValue::U8(1)),
        ("Health", "current", FieldValue::F32(2.5)),
        ("Health", "max", FieldValue::F32(11.0)),
        ("Velocity", "value.x", FieldValue::F32(-1.5)),
        ("Velocity", "value.y", FieldValue::F32(4.0)),
        ("WorldWrap", "width", FieldValue::F32(640.0)),
        ("WorldWrap", "height", FieldValue::F32(360.0)),
        ("SwarmProfile", "speed", FieldValue::F32(120.0)),
        ("SwarmProfile", "health", FieldValue::F32(20.0)),
        ("SwarmProfile", "damage", FieldValue::F32(2.5)),
        ("SwarmProfile", "reach", FieldValue::F32(24.0)),
        ("SwarmProfile", "attack_ticks", FieldValue::I32(6)),
        ("SwarmProfile", "radius", FieldValue::F32(4.0)),
        ("SwarmProfile", "separation", FieldValue::F32(0.0)),
        ("SwarmProfile", "sight", FieldValue::F32(512.0)),
        ("SwarmProfile", "splash", FieldValue::F32(60.0)),
        ("SwarmProfile", "damage_type", FieldValue::U8(2)),
        ("SwarmProfile", "armor", FieldValue::U8(1)),
        ("SwarmProfile", "leak_damage", FieldValue::F32(1.5)),
        ("SwarmProfile", "leak_x", FieldValue::F32(340.0)),
    ] {
        let before = entity_snapshot(&world, &registry, entity);
        {
            let write = registry.get(id).expect("descriptor is registered").write;
            let mut entity_mut = world.world_mut().entity_mut(entity);
            write(&mut entity_mut, field, value.clone())
                .expect("a writable leaf accepts a value of its own kind");
        }
        let after = entity_snapshot(&world, &registry, entity);

        let mut expected = before;
        let (_, leaves) = expected
            .iter_mut()
            .find(|(component, _)| *component == id)
            .expect("the component is in the snapshot");
        let leaves = leaves.as_mut().expect("the entity carries the component");
        let leaf = leaves
            .iter_mut()
            .find(|(path, _)| *path == field)
            .expect("the leaf is in the read surface");
        leaf.1 = value;
        assert_eq!(after, expected, "{id}.{field} changes exactly one leaf");
    }
}

#[test]
fn collider_writes_convert_shapes_and_reject_inactive_or_bad_values() {
    let registry = ComponentRegistry::with_builtins();
    let mut world = EngineWorld::new();
    let entity = world.world_mut().spawn_empty().id();
    {
        let insert = registry
            .get("Collider")
            .expect("Collider is registered")
            .insert
            .expect("Collider is attachable");
        insert(&mut world.world_mut().entity_mut(entity)).expect("the default inserts");
    }
    assert_eq!(
        read_leaves(&world, &registry, "Collider", entity),
        Some(vec![
            ("shape", FieldValue::String("box".to_owned())),
            ("half.x", FieldValue::F32(8.0)),
            ("half.y", FieldValue::F32(8.0)),
            ("offset.x", FieldValue::F32(0.0)),
            ("offset.y", FieldValue::F32(0.0)),
        ])
    );

    write_leaf(
        &mut world,
        &registry,
        "Collider",
        entity,
        "half.x",
        FieldValue::F32(4.0),
    )
    .expect("a positive half extent writes");
    write_leaf(
        &mut world,
        &registry,
        "Collider",
        entity,
        "half.y",
        FieldValue::F32(6.0),
    )
    .expect("a positive half extent writes");
    write_leaf(
        &mut world,
        &registry,
        "Collider",
        entity,
        "shape",
        FieldValue::String("circle".to_owned()),
    )
    .expect("box converts to circle");
    assert_eq!(
        read_leaves(&world, &registry, "Collider", entity),
        Some(vec![
            ("shape", FieldValue::String("circle".to_owned())),
            ("radius", FieldValue::F32(4.0)),
            ("offset.x", FieldValue::F32(0.0)),
            ("offset.y", FieldValue::F32(0.0)),
        ]),
        "the circle takes min(half) and hides the box geometry"
    );

    // A circle has no half extent, a box has no radius: the inactive leaf is
    // refused without touching the shape.
    let before = read_leaves(&world, &registry, "Collider", entity);
    assert!(
        write_leaf(
            &mut world,
            &registry,
            "Collider",
            entity,
            "half.x",
            FieldValue::F32(1.0),
        )
        .is_err(),
        "a circle has no half extent"
    );
    assert_eq!(read_leaves(&world, &registry, "Collider", entity), before);

    write_leaf(
        &mut world,
        &registry,
        "Collider",
        entity,
        "radius",
        FieldValue::F32(2.5),
    )
    .expect("a circle radius writes");
    write_leaf(
        &mut world,
        &registry,
        "Collider",
        entity,
        "offset.x",
        FieldValue::F32(-3.0),
    )
    .expect("a finite offset writes");
    write_leaf(
        &mut world,
        &registry,
        "Collider",
        entity,
        "shape",
        FieldValue::String("box".to_owned()),
    )
    .expect("circle converts to box");
    assert_eq!(
        read_leaves(&world, &registry, "Collider", entity),
        Some(vec![
            ("shape", FieldValue::String("box".to_owned())),
            ("half.x", FieldValue::F32(2.5)),
            ("half.y", FieldValue::F32(2.5)),
            ("offset.x", FieldValue::F32(-3.0)),
            ("offset.y", FieldValue::F32(0.0)),
        ]),
        "the box takes (radius, radius) and keeps the offset"
    );
    assert!(
        write_leaf(
            &mut world,
            &registry,
            "Collider",
            entity,
            "radius",
            FieldValue::F32(9.0),
        )
        .is_err(),
        "a box has no radius"
    );

    let before = read_leaves(&world, &registry, "Collider", entity);
    for (field, value) in [
        ("shape", FieldValue::String("blob".to_owned())),
        ("shape", FieldValue::String("none".to_owned())),
        ("half.x", FieldValue::F32(0.0)),
        ("half.y", FieldValue::F32(-1.0)),
        ("half.x", FieldValue::F32(f32::NAN)),
        ("offset.x", FieldValue::F32(f32::INFINITY)),
        ("half.x", FieldValue::Bool(true)),
    ] {
        assert!(
            write_leaf(
                &mut world,
                &registry,
                "Collider",
                entity,
                field,
                value.clone()
            )
            .is_err(),
            "Collider.{field} refuses {value:?}"
        );
    }
    assert_eq!(
        read_leaves(&world, &registry, "Collider", entity),
        before,
        "failed writes leave the collider untouched"
    );
    assert_eq!(
        world.world().get::<Collider>(entity),
        Some(&Collider {
            shape: ColliderShape::Aabb {
                half: Vec2::new(2.5, 2.5)
            },
            offset: Vec2::new(-3.0, 0.0),
        })
    );
}

#[test]
fn visibility_layer_writes_stay_inside_the_masked_slots() {
    let registry = ComponentRegistry::with_builtins();
    let mut world = EngineWorld::new();
    let entity = spawn_full_entity(&mut world);
    let write = registry
        .get("VisibilityLayer")
        .expect("VisibilityLayer is registered")
        .write;

    for slot in [0, LAYER_COUNT - 1] {
        let mut entity_mut = world.world_mut().entity_mut(entity);
        write(&mut entity_mut, "value", FieldValue::U8(slot))
            .expect("a slot with a mask bit is writable");
        assert_eq!(
            read_leaves(&world, &registry, "VisibilityLayer", entity),
            Some(vec![("value", FieldValue::U8(slot))])
        );
    }

    let before = entity_snapshot(&world, &registry, entity);
    for slot in [LAYER_COUNT, u8::MAX] {
        let mut entity_mut = world.world_mut().entity_mut(entity);
        assert!(
            write(&mut entity_mut, "value", FieldValue::U8(slot)).is_err(),
            "slot {slot} has no mask bit and is rejected"
        );
    }
    assert_eq!(
        entity_snapshot(&world, &registry, entity),
        before,
        "failed writes leave the world untouched"
    );
}

#[test]
fn a_test_registered_string_field_writes_through_the_same_path() {
    let mut registry = ComponentRegistry::with_builtins();
    registry
        .register(note_descriptor())
        .expect("the test component registers once");
    let descriptor = registry.get("Note").expect("Note is registered");
    assert_eq!(registry.leaf_kind("Note", "text"), Ok(FieldKind::String));

    let mut world = EngineWorld::new();
    let entity = world.world_mut().spawn_empty().id();
    {
        let mut entity_mut = world.world_mut().entity_mut(entity);
        (descriptor.insert.expect("Note is attachable"))(&mut entity_mut)
            .expect("the default inserts");
    }
    assert_eq!(
        read_leaves(&world, &registry, "Note", entity),
        Some(vec![("text", FieldValue::String(String::new()))]),
        "the inserted note starts empty"
    );

    {
        let mut entity_mut = world.world_mut().entity_mut(entity);
        (descriptor.write)(
            &mut entity_mut,
            "text",
            FieldValue::String("hello".to_owned()),
        )
        .expect("a string leaf accepts a string");
    }
    assert_eq!(
        read_leaves(&world, &registry, "Note", entity),
        Some(vec![("text", FieldValue::String("hello".to_owned()))])
    );

    {
        let mut entity_mut = world.world_mut().entity_mut(entity);
        assert!(
            (descriptor.write)(&mut entity_mut, "text", FieldValue::Bool(true)).is_err(),
            "a foreign kind is rejected"
        );
    }
    {
        let mut entity_mut = world.world_mut().entity_mut(entity);
        assert!(
            (descriptor.write)(
                &mut entity_mut,
                "body",
                FieldValue::String("other".to_owned())
            )
            .is_err(),
            "an unknown leaf is rejected"
        );
    }
    assert_eq!(
        read_leaves(&world, &registry, "Note", entity),
        Some(vec![("text", FieldValue::String("hello".to_owned()))]),
        "failed writes keep the previous value"
    );

    {
        let mut entity_mut = world.world_mut().entity_mut(entity);
        (descriptor.remove.expect("Note is attachable"))(&mut entity_mut);
    }
    assert_eq!(read_leaves(&world, &registry, "Note", entity), None);
}
