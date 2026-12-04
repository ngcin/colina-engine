//! Host picking: hit-testing and selection snapshots.

use colina_engine::EngineWorld;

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
fn entity_at_index_resolves_a_live_entity_and_rejects_the_rest() {
    let mut world = EngineWorld::new();
    world.spawn_monster(100.0, 100.0);
    let monster = world.pick(100.0, 100.0).expect("hit");
    let index = world.snapshot(monster).expect("snapshot").index;
    assert_eq!(world.entity_at_index(index), Some(monster));
    // never allocated / not an index at all
    assert_eq!(world.entity_at_index(1_000_000), None);
    assert_eq!(world.entity_at_index(u32::MAX), None);

    world.clear_monsters();

    assert_eq!(world.entity_at_index(index), None);
}

#[test]
fn entity_at_index_follows_a_recycled_index() {
    // freed indices come back with the next generation: a live entity must
    // resolve through its index even when it is not the index's first entity
    let mut world = EngineWorld::new();
    world.spawn_monster(100.0, 100.0);
    let first = world.pick(100.0, 100.0).expect("hit");
    let index = world.snapshot(first).expect("snapshot").index;
    // The allocator keeps freed indices in a 128-entry local list and only
    // moves them to the shared free list when that list fills, so this burst
    // has to free well past 128 ids for the later spawns to reuse any.
    for i in 0..200 {
        world.spawn_monster(10.0 + i as f32, 10.0);
    }
    world.clear_monsters();
    assert_eq!(world.entity_at_index(index), None);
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
        assert_eq!(world.entity_at_index(id.index_u32()), Some(id));
    }
}
