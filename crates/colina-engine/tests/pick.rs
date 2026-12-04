//! Host picking: hit-testing and selection snapshots.

use colina_engine::components::Hitbox;
use colina_engine::pick::resolve_handle;
use colina_engine::{EngineWorld, EntityHandle, EntityId};

#[test]
fn pick_hits_the_sprite_under_the_cursor() {
    let mut world = EngineWorld::new();
    world.spawn_monster(100.0, 100.0);

    let hit = world.pick(100.0, 100.0).expect("center should hit");
    let snap = world.snapshot(hit).expect("snapshot");

    assert_eq!(snap.kind, "monster");
    assert_eq!(snap.team, 1);
    assert!((snap.size - 14.0).abs() < f32::EPSILON);
    assert!((snap.hp_max - 6.0).abs() < f32::EPSILON);
    assert_eq!(snap.children, 1, "monster prefab carries a Hitbox child");
}

#[test]
fn pick_misses_empty_space() {
    let mut world = EngineWorld::new();
    world.spawn_monster(100.0, 100.0);

    // Monster quad is 14 units wide, so 120 is well outside it.
    assert!(world.pick(120.0, 100.0).is_none());
}

#[test]
fn pick_prefers_the_nearest_center_when_sprites_overlap() {
    let mut world = EngineWorld::new();
    world.spawn_monster(100.0, 100.0);
    world.spawn_monster(104.0, 100.0);

    let hit = world.pick(103.0, 100.0).expect("overlap should hit");
    let snap = world.snapshot(hit).expect("snapshot");
    assert!((snap.x - 104.0).abs() < f32::EPSILON);
}

#[test]
fn snapshot_returns_none_after_despawn() {
    let mut world = EngineWorld::new();
    world.spawn_monster(100.0, 100.0);
    let hit = world.pick(100.0, 100.0).expect("hit");

    world.clear_monsters();

    assert!(world.snapshot(hit).is_none());
}

#[test]
fn runtime_handle_resolves_a_live_entity_and_rejects_the_rest() {
    let mut world = EngineWorld::new();
    world.spawn_monster(100.0, 100.0);
    let monster = world.pick(100.0, 100.0).expect("hit");
    let handle = world.snapshot(monster).expect("snapshot").handle;
    assert!(
        matches!(handle, EntityHandle::Runtime(_)),
        "a script-spawned monster has a runtime handle, got {handle:?}"
    );
    assert_eq!(resolve_handle(world.world(), handle), Some(monster));

    // never allocated / not an index at all
    let unallocated = EntityId::from_bits(1_000_000).expect("index-only bits are a valid id");
    assert_eq!(
        resolve_handle(world.world(), EntityHandle::Runtime(unallocated)),
        None
    );
    // no scene nodes exist in a generated world
    assert_eq!(resolve_handle(world.world(), EntityHandle::Local(0)), None);

    world.clear_monsters();

    assert_eq!(resolve_handle(world.world(), handle), None);
}

#[test]
fn a_recycled_index_does_not_revive_a_stale_handle() {
    // freed indices come back with the next generation: an old generational id
    // must stay dead even when a new entity lands on the same index
    let mut world = EngineWorld::new();
    world.spawn_monster(100.0, 100.0);
    let first = world.pick(100.0, 100.0).expect("hit");
    let handle = world.snapshot(first).expect("snapshot").handle;
    // The allocator keeps freed indices in a 128-entry local list and only
    // moves them to the shared free list when that list fills, so this burst
    // has to free well past 128 ids for the later spawns to reuse any.
    for i in 0..200 {
        world.spawn_monster(10.0 + i as f32, 10.0);
    }
    world.clear_monsters();
    assert_eq!(resolve_handle(world.world(), handle), None);
    for i in 0..64 {
        world.spawn_monster(10.0 + i as f32, 10.0);
    }
    let ids: Vec<_> = world
        .world()
        .iter_entities()
        .map(|entity| entity.id())
        .collect();
    let recycled = ids
        .iter()
        .filter(|id| id.generation().to_bits() > 0)
        .count();
    assert!(
        recycled > 0,
        "the scenario must put live entities on recycled indices"
    );
    for id in ids {
        let current = EntityHandle::Runtime(EntityId::from_entity(id));
        assert_eq!(resolve_handle(world.world(), current), Some(id));
    }
    assert_eq!(
        resolve_handle(world.world(), handle),
        None,
        "the old handle stays dead after its index is reused"
    );
}

#[test]
fn snapshot_reports_a_hitbox_child_without_a_transform() {
    let mut world = EngineWorld::new();
    let player = world.spawn_player(10.0, 10.0);
    let hitbox = world
        .world()
        .iter_entities()
        .find(|entity| entity.contains::<Hitbox>())
        .map(|entity| entity.id())
        .expect("the player prefab spawns a hitbox child");
    assert_ne!(hitbox, player);

    let snap = world.snapshot(hitbox).expect("a live entity snapshots");
    assert_eq!(snap.kind, "hitbox");
    assert_eq!(snap.x, 0.0);
    assert_eq!(snap.y, 0.0);
    assert_eq!(snap.name, None);
    assert!(matches!(snap.handle, EntityHandle::Runtime(_)));
}
