//! Editor picking: hit-testing and inspector snapshots.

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
