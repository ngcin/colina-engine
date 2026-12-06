//! Asset bindings: the GUID-to-slot table, its resolution into the column
//! store, and the identity component's place in the hash and play-copy audits.

use bevy_ecs::prelude::*;
use serde_json::json;

use colina_engine::component::{ComponentRegistry, FieldValue};
use colina_engine::components::Velocity;
use colina_engine::scene::{PrefabLibrary, SceneFile};
use colina_engine::{
    export_scene_file, state_hash, AssetGuid, EngineWorld, SceneError, SpriteTexture,
    TextureBinding, TextureSlots,
};

fn guid(n: u128) -> AssetGuid {
    AssetGuid::from_u128(n)
}

/// A still sprite: the monster prefab supplies transform, size, team, order
/// and serial; removing `Velocity` keeps it in place across refreshes.
fn still_sprite(world: &mut EngineWorld, x: f32, y: f32) -> Entity {
    let entity = world.spawn_monster(x, y);
    world.world_mut().entity_mut(entity).remove::<Velocity>();
    entity
}

fn row_of(world: &EngineWorld, entity: Entity) -> usize {
    world
        .sprites()
        .row_of(entity)
        .expect("a spawned sprite has a column row") as usize
}

#[test]
fn texture_slots_round_trip_in_guid_order() {
    let mut slots = TextureSlots::new();
    assert!(slots.is_empty());
    slots.set(guid(9), 4);
    slots.set(guid(2), 7);
    slots.set(guid(9), 5);
    assert_eq!(slots.get(guid(9)).map(|binding| binding.slot), Some(5));
    assert_eq!(slots.get(guid(2)).map(|binding| binding.slot), Some(7));
    assert_eq!(slots.get(guid(3)), None);
    assert_eq!(
        slots
            .iter()
            .map(|(guid, binding)| (guid, binding.slot))
            .collect::<Vec<_>>(),
        vec![(guid(2), 7), (guid(9), 5)]
    );
    assert_eq!(slots.remove(guid(2)).map(|binding| binding.slot), Some(7));
    assert_eq!(slots.remove(guid(2)), None);
    let built: TextureSlots = [(guid(1), 2), (guid(0), 3)].into_iter().collect();
    assert_eq!(
        built
            .iter()
            .map(|(guid, binding)| (guid, binding.slot))
            .collect::<Vec<_>>(),
        vec![(guid(0), 3), (guid(1), 2)]
    );
}

#[test]
fn sprite_texture_resolves_the_registered_slot() {
    let mut world = EngineWorld::new();
    let textured = still_sprite(&mut world, 10.0, 20.0);
    let unmapped = still_sprite(&mut world, 30.0, 40.0);
    let solid = still_sprite(&mut world, 50.0, 60.0);
    world
        .world_mut()
        .entity_mut(textured)
        .insert(SpriteTexture {
            guid: guid(7),
            region: 0,
        });
    world
        .world_mut()
        .entity_mut(unmapped)
        .insert(SpriteTexture {
            guid: guid(8),
            region: 0,
        });
    world
        .world_mut()
        .insert_resource(TextureSlots::from_iter([(guid(7), 3)]));
    world.refresh_sprites();

    let cols = world.sprites().cols();
    let row = row_of(&world, textured);
    assert_eq!(cols.texture[row], 3);
    assert_eq!(cols.uv[row], [0.0, 0.0, 1.0, 1.0]);
    assert_eq!(cols.tint[row], [1.0, 1.0, 1.0, 1.0]);
    // A guid with no slot yet and a sprite with no texture both draw slot 0.
    assert_eq!(cols.texture[row_of(&world, unmapped)], 0);
    assert_eq!(cols.texture[row_of(&world, solid)], 0);
}

#[test]
fn steady_refresh_picks_up_a_new_slot() {
    let mut world = EngineWorld::new();
    let entity = still_sprite(&mut world, 10.0, 20.0);
    world.world_mut().entity_mut(entity).insert(SpriteTexture {
        guid: guid(5),
        region: 0,
    });
    let generation = world.refresh_sprites().generation();
    assert_eq!(world.sprites().cols().texture[row_of(&world, entity)], 0);

    // An upload registers the slot without touching the world's structure.
    world
        .world_mut()
        .get_resource_or_insert_with(TextureSlots::new)
        .set(guid(5), 11);
    let refresh = world.refresh_sprites();
    assert_eq!(
        refresh.generation(),
        generation,
        "a texture load is not a structural change"
    );
    assert_eq!(world.sprites().cols().texture[row_of(&world, entity)], 11);
}

#[test]
fn textured_sprites_hash_and_enter_play() {
    let mut world = EngineWorld::new();
    let entity = still_sprite(&mut world, 1.0, 2.0);
    world.world_mut().entity_mut(entity).insert(SpriteTexture {
        guid: guid(11),
        region: 0,
    });
    world.refresh_sprites();

    state_hash(world.world()).expect("SpriteTexture is exempt from the simulation digest");

    let copy = world
        .snapshot_world()
        .expect("the play copy carries SpriteTexture");
    let query = QueryState::<&SpriteTexture>::try_new(copy.world()).expect("query state");
    let guids: Vec<AssetGuid> = query
        .iter_manual(copy.world())
        .map(|texture| texture.guid)
        .collect();
    assert_eq!(guids, vec![guid(11)]);
}

#[test]
fn region_bindings_resolve_and_fall_back() {
    let mut world = EngineWorld::new();
    let entity = still_sprite(&mut world, 10.0, 20.0);
    world.world_mut().entity_mut(entity).insert(SpriteTexture {
        guid: guid(7),
        region: 1,
    });
    let mut slots = TextureSlots::new();
    slots.set_binding(
        guid(7),
        TextureBinding::with_regions(4, vec![[0.0, 0.0, 0.5, 0.5], [0.5, 0.0, 1.0, 0.5]]),
    );
    world.world_mut().insert_resource(slots);
    world.refresh_sprites();

    let cols = world.sprites().cols();
    let row = row_of(&world, entity);
    assert_eq!(cols.texture[row], 4);
    assert_eq!(cols.uv[row], [0.5, 0.0, 1.0, 0.5]);

    // An unknown region index draws the whole image on the same slot.
    world.world_mut().entity_mut(entity).insert(SpriteTexture {
        guid: guid(7),
        region: 9,
    });
    world.refresh_sprites();
    let cols = world.sprites().cols();
    assert_eq!(cols.texture[row_of(&world, entity)], 4);
    assert_eq!(cols.uv[row_of(&world, entity)], [0.0, 0.0, 1.0, 1.0]);
}

#[test]
fn sprite_texture_is_a_registered_editable_component() {
    use colina_engine::edit::{add_component, remove_component, set_field};
    use colina_engine::identity::EntityId;
    use colina_engine::EntityHandle;

    let mut world = EngineWorld::new();
    let entity = still_sprite(&mut world, 2.0, 3.0);
    let handle = EntityHandle::Runtime(EntityId::from_entity(entity));
    let registry = ComponentRegistry::with_builtins();

    add_component(world.world_mut(), &registry, handle, "SpriteTexture").expect("attach");
    assert_eq!(
        world.world().get::<SpriteTexture>(entity),
        Some(&SpriteTexture::default()),
        "a fresh component is the nil GUID"
    );

    let guid_text = "0193c0de-0000-7000-8000-000000000042";
    set_field(
        world.world_mut(),
        &registry,
        handle,
        "SpriteTexture",
        "guid",
        FieldValue::String(guid_text.into()),
    )
    .expect("guid write");
    set_field(
        world.world_mut(),
        &registry,
        handle,
        "SpriteTexture",
        "region",
        FieldValue::I32(3),
    )
    .expect("region write");
    let texture = *world
        .world()
        .get::<SpriteTexture>(entity)
        .expect("the component is present");
    assert_eq!(texture.guid, AssetGuid::parse(guid_text).expect("uuid"));
    assert_eq!(texture.region, 3);

    // A malformed GUID and a negative region are refused without a change.
    assert!(set_field(
        world.world_mut(),
        &registry,
        handle,
        "SpriteTexture",
        "guid",
        FieldValue::String("nope".into()),
    )
    .is_err());
    assert!(set_field(
        world.world_mut(),
        &registry,
        handle,
        "SpriteTexture",
        "region",
        FieldValue::I32(-1),
    )
    .is_err());
    assert_eq!(world.world().get::<SpriteTexture>(entity), Some(&texture));

    remove_component(world.world_mut(), &registry, handle, "SpriteTexture").expect("detach");
    assert!(world.world().get::<SpriteTexture>(entity).is_none());
}

#[test]
fn sprite_texture_round_trips_through_scene_files() -> Result<(), SceneError> {
    let guid_text = "0193c0de-0000-7000-8000-000000000007";
    let json = format!(
        r#"{{
          "format": "colina", "version": 1, "kind": "scene", "next_local_id": 2,
          "nodes": [{{
            "id": 1, "parent": null, "order": 0, "name": "Sprite",
            "components": {{
              "Transform": {{"translation": [4.0, 5.0], "rotation": 0.0, "scale": [1.0, 1.0]}},
              "SpriteSize": {{"size": 16.0}},
              "SpriteTexture": {{"guid": "{guid_text}", "region": 2}}
            }}
          }}]
        }}"#
    );
    let mut world = EngineWorld::new();
    world.spawn_scene_file(&json, AssetGuid::nil(), &PrefabLibrary::new())?;
    let entity =
        colina_engine::pick::resolve_handle(world.world(), colina_engine::EntityHandle::Local(1))
            .expect("the node is live");
    let texture = *world
        .world()
        .get::<SpriteTexture>(entity)
        .expect("the loader installs the texture component");
    assert_eq!(texture.guid, AssetGuid::parse(guid_text).expect("uuid"));
    assert_eq!(texture.region, 2);

    let registry = ComponentRegistry::with_builtins();
    let source = SceneFile::from_json_str(&json)?;
    let exported = export_scene_file(world.world(), &registry, Some(&source))?;
    let value = exported
        .node(1)
        .and_then(|node| node.components.get("SpriteTexture"))
        .expect("the component survives the export");
    assert_eq!(value, &json!({"guid": guid_text, "region": 2}));
    Ok(())
}
