//! Asset bindings: the GUID-to-slot table, its resolution into the column
//! store, and the identity component's place in the hash and play-copy audits.

use bevy_ecs::prelude::*;

use colina_engine::components::Velocity;
use colina_engine::{state_hash, AssetGuid, EngineWorld, SpriteTexture, TextureSlots};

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
    assert_eq!(slots.get(guid(9)), Some(5));
    assert_eq!(slots.get(guid(2)), Some(7));
    assert_eq!(slots.get(guid(3)), None);
    assert_eq!(
        slots.iter().collect::<Vec<_>>(),
        vec![(guid(2), 7), (guid(9), 5)]
    );
    assert_eq!(slots.remove(guid(2)), Some(7));
    assert_eq!(slots.remove(guid(2)), None);
    let built: TextureSlots = [(guid(1), 2), (guid(0), 3)].into_iter().collect();
    assert_eq!(
        built.iter().collect::<Vec<_>>(),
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
        .insert(SpriteTexture { guid: guid(7) });
    world
        .world_mut()
        .entity_mut(unmapped)
        .insert(SpriteTexture { guid: guid(8) });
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
    world
        .world_mut()
        .entity_mut(entity)
        .insert(SpriteTexture { guid: guid(5) });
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
    world
        .world_mut()
        .entity_mut(entity)
        .insert(SpriteTexture { guid: guid(11) });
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
