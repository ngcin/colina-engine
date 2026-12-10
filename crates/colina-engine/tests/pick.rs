//! Host picking: hit-testing and selection snapshots.

use bevy_ecs::prelude::*;
use colina_engine::components::{Hitbox, SpriteAnchor, SpriteRect, Team, Velocity};
use colina_engine::identity::OrderSerial;
use colina_engine::ordering::RenderOrder;
use colina_engine::pick::resolve_handle;
use colina_engine::scene::PrefabLibrary;
use colina_engine::{
    propagate_transforms, AssetGuid, EngineWorld, EntityHandle, EntityId, GlobalTransform,
    LocalTransform,
};
use glam::Vec2;

/// A monster sprite that stands still (`Velocity` removed), `size` wide, at
/// the given render order. Spawned through the prefab, so it carries every
/// component the renderer needs.
fn still_sprite(world: &mut EngineWorld, x: f32, y: f32, size: f32, order: RenderOrder) -> Entity {
    let entity = world.spawn_monster(x, y);
    let mut sprite = world.world_mut().entity_mut(entity);
    sprite.remove::<Velocity>();
    sprite.insert(SpriteRect::square(size));
    sprite.insert(order);
    entity
}

#[test]
fn pick_hits_the_sprite_under_the_cursor() {
    let mut world = EngineWorld::new();
    world.spawn_monster(100.0, 100.0);

    let hit = world.pick(100.0, 100.0).expect("center should hit");
    let snap = world.snapshot(hit).expect("snapshot");

    assert_eq!(snap.kind, "monster");
    assert_eq!(snap.team, 1);
    assert!((snap.width - 14.0).abs() < f32::EPSILON);
    assert!((snap.height - 14.0).abs() < f32::EPSILON);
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
fn pick_takes_the_sprite_drawn_on_top_when_sprites_overlap() {
    let mut world = EngineWorld::new();
    let _first = still_sprite(&mut world, 100.0, 100.0, 14.0, RenderOrder::default());
    let second = still_sprite(&mut world, 90.0, 100.0, 14.0, RenderOrder::default());

    // 96 lies in both quads (first covers 93..=107, second covers 83..=97) and
    // is nearer to `first`'s center. `second` was spawned later, so its serial
    // is larger and it is drawn on top.
    assert_eq!(world.pick(96.0, 100.0), Some(second));
}

#[test]
fn a_higher_layer_is_drawn_over_a_higher_z() {
    let mut world = EngineWorld::new();
    let high = still_sprite(
        &mut world,
        90.0,
        100.0,
        14.0,
        RenderOrder {
            layer: 1,
            z: -100,
            y_sort: false,
        },
    );
    let _low = still_sprite(
        &mut world,
        100.0,
        100.0,
        14.0,
        RenderOrder {
            layer: 0,
            z: 100,
            y_sort: false,
        },
    );

    assert_eq!(
        world.pick(96.0, 100.0),
        Some(high),
        "layer 1 is drawn over layer 0 even with a much lower z"
    );
}

#[test]
fn within_a_layer_a_higher_z_is_drawn_on_top() {
    let mut world = EngineWorld::new();
    let high = still_sprite(
        &mut world,
        90.0,
        100.0,
        14.0,
        RenderOrder {
            z: 1,
            ..RenderOrder::default()
        },
    );
    let _low = still_sprite(&mut world, 100.0, 100.0, 14.0, RenderOrder::default());

    assert_eq!(
        world.pick(96.0, 100.0),
        Some(high),
        "within one layer the higher z is drawn on top"
    );
}

#[test]
fn y_sorted_sprites_take_the_lower_one_as_on_top() {
    let mut world = EngineWorld::new();
    let lower = still_sprite(
        &mut world,
        100.0,
        103.0,
        14.0,
        RenderOrder {
            y_sort: true,
            ..RenderOrder::default()
        },
    );
    let _upper = still_sprite(
        &mut world,
        100.0,
        100.0,
        14.0,
        RenderOrder {
            y_sort: true,
            ..RenderOrder::default()
        },
    );
    assert_eq!(
        world.pick(100.0, 101.0),
        Some(lower),
        "y-sort depth is the global y, so the sprite at y 103 is drawn on top"
    );

    let mut plain = EngineWorld::new();
    let _lower = still_sprite(&mut plain, 100.0, 103.0, 14.0, RenderOrder::default());
    let upper = still_sprite(&mut plain, 100.0, 100.0, 14.0, RenderOrder::default());
    assert_eq!(
        plain.pick(100.0, 101.0),
        Some(upper),
        "without y-sort the later serial decides and the upper sprite wins"
    );
}

#[test]
fn pick_agrees_with_the_render_permutation() {
    let mut world = EngineWorld::new();
    // Six overlapping sprites in two layers with mixed sort modes; the z values
    // do not follow the spawn order.
    let specs: [(f32, RenderOrder); 6] = [
        (
            96.0,
            RenderOrder {
                layer: 0,
                z: 40,
                y_sort: false,
            },
        ),
        (
            99.0,
            RenderOrder {
                layer: 0,
                z: -7,
                y_sort: false,
            },
        ),
        (
            102.0,
            RenderOrder {
                layer: 0,
                z: 0,
                y_sort: true,
            },
        ),
        (
            100.0,
            RenderOrder {
                layer: 1,
                z: -1000,
                y_sort: false,
            },
        ),
        (
            101.0,
            RenderOrder {
                layer: -1,
                z: 999,
                y_sort: true,
            },
        ),
        (
            98.0,
            RenderOrder {
                layer: 0,
                z: 40,
                y_sort: false,
            },
        ),
    ];
    let sprites: Vec<(Entity, f32)> = specs
        .iter()
        .map(|(y, order)| (still_sprite(&mut world, 100.0, *y, 14.0, *order), *y))
        .collect();
    // One tick fills the sprite columns and their render permutation.
    world.tick(1.0 / 60.0);

    // The renderer packs rows in `render_index` order; the later a row is
    // packed, the higher it is drawn.
    let rows: Vec<(Entity, f32, usize)> = {
        let pack_position = |entity: Entity| -> usize {
            let row = world
                .sprites()
                .row_of(entity)
                .expect("a spawned sprite has a column row");
            world
                .render_index()
                .iter()
                .position(|&packed| packed == row)
                .expect("every row is packed")
        };
        sprites
            .iter()
            .map(|(entity, y)| (*entity, *y, pack_position(*entity)))
            .collect()
    };

    for probe_y in [100.0, 108.0, 92.0, 105.0] {
        // Every sprite whose (axis-aligned) quad contains the probe, and the
        // one the renderer packs last among them.
        let expected = rows
            .iter()
            .filter(|(_, y, _)| (probe_y - y).abs() <= 7.0)
            .max_by_key(|(_, _, position)| *position)
            .map(|(entity, _, _)| *entity)
            .expect("some sprite covers the probe");
        assert_eq!(
            world.pick(100.0, probe_y),
            Some(expected),
            "probe y = {probe_y}"
        );
    }
}

#[test]
fn a_sprite_without_a_place_in_the_draw_order_is_not_pickable() {
    let mut world = EngineWorld::new();
    // Shape and transform, but no render order and no serial: nothing draws
    // this entity, so a click must not land on it.
    let _bare = world
        .world_mut()
        .spawn((
            GlobalTransform::from_local(LocalTransform::from_translation(Vec2::new(100.0, 100.0))),
            SpriteRect::square(14.0),
            Team(0),
        ))
        .id();
    assert_eq!(
        world.pick(100.0, 100.0),
        None,
        "an entity that is not drawn cannot be picked"
    );

    // Missing exactly one of the two order components each: neither is drawn.
    let _no_order = world
        .world_mut()
        .spawn((
            GlobalTransform::from_local(LocalTransform::from_translation(Vec2::new(120.0, 100.0))),
            SpriteRect::square(14.0),
            Team(0),
            OrderSerial(7),
        ))
        .id();
    let _no_serial = world
        .world_mut()
        .spawn((
            GlobalTransform::from_local(LocalTransform::from_translation(Vec2::new(140.0, 100.0))),
            SpriteRect::square(14.0),
            Team(0),
            RenderOrder::default(),
        ))
        .id();
    assert_eq!(
        world.pick(120.0, 100.0),
        None,
        "a serial without a render order is no place in the draw order"
    );
    assert_eq!(
        world.pick(140.0, 100.0),
        None,
        "a render order without a serial is no place in the draw order"
    );

    let drawn = still_sprite(&mut world, 104.0, 100.0, 14.0, RenderOrder::default());
    assert_eq!(
        world.pick(99.0, 100.0),
        Some(drawn),
        "99 is nearer the bare sprite, but only the drawn sprite is pickable"
    );
}

/// Parked on one sprite of the equal-key pair to move it into its own
/// archetype; the test picks the occupant so that the sprite query meets the
/// other sprite first (the test asserts this arrangement instead of relying on
/// it).
#[derive(Component)]
struct SeparateTable;

/// The first sprite the pick-shaped query visits.
fn first_sprite_met(world: &mut EngineWorld) -> Entity {
    let mut query = world
        .world_mut()
        .query::<(Entity, &GlobalTransform, &Team, &RenderOrder, &OrderSerial)>();
    query
        .iter(world.world())
        .map(|(entity, ..)| entity)
        .next()
        .expect("the two sprites are in the query")
}

#[test]
fn equal_keys_take_the_sprite_the_columns_draw_later() {
    let mut world = EngineWorld::new();
    let a = still_sprite(&mut world, 100.0, 100.0, 14.0, RenderOrder::default());
    let b = still_sprite(&mut world, 90.0, 100.0, 14.0, RenderOrder::default());
    // Broken data: both sprites share one serial, so their keys are identical.
    for entity in [a, b] {
        world.world_mut().entity_mut(entity).insert(OrderSerial(42));
    }
    let expected = [a, b]
        .into_iter()
        .max_by_key(|entity| entity.to_bits())
        .unwrap();
    let other = if expected == a { b } else { a };
    // Entity bits are opaque, so the expectation comes from the bits and never
    // from the spawn order. Park one sprite in its own archetype; if the query
    // meets that isolated archetype first, park the other sprite there so the
    // expected winner is met last either way and a first-hit rule would answer
    // the other sprite.
    world.world_mut().entity_mut(expected).insert(SeparateTable);
    let mut first_met = first_sprite_met(&mut world);
    if first_met == expected {
        world
            .world_mut()
            .entity_mut(expected)
            .remove::<SeparateTable>();
        world.world_mut().entity_mut(other).insert(SeparateTable);
        first_met = first_sprite_met(&mut world);
    }
    assert_ne!(
        first_met, expected,
        "arrangement: the query must meet the other sprite first, or this test cannot tell the tie-break from a first-hit rule"
    );

    assert_eq!(
        world.pick(96.0, 100.0),
        Some(expected),
        "equal keys fall back to the larger entity bits, never to the first hit"
    );
    world.tick(1.0 / 60.0);
    assert_eq!(
        world.pick(96.0, 100.0),
        Some(expected),
        "a tick must not change the answer"
    );
    assert_eq!(
        Some(*world.render_index().last().unwrap()),
        world.sprites().row_of(expected),
        "the winner is the last row the renderer packs"
    );
}

/// Two sprites sharing the closed edge at x = 107, in either spawn order.
/// Returns `(world, low, high)`.
fn shared_edge_world(high_first: bool) -> (EngineWorld, Entity, Entity) {
    let mut world = EngineWorld::new();
    let low_order = RenderOrder {
        z: -1,
        ..RenderOrder::default()
    };
    let high_order = RenderOrder {
        z: 5,
        ..RenderOrder::default()
    };
    let (high, low) = if high_first {
        let high = still_sprite(&mut world, 114.0, 100.0, 14.0, high_order);
        let low = still_sprite(&mut world, 100.0, 100.0, 14.0, low_order);
        (high, low)
    } else {
        let low = still_sprite(&mut world, 100.0, 100.0, 14.0, low_order);
        let high = still_sprite(&mut world, 114.0, 100.0, 14.0, high_order);
        (high, low)
    };
    (world, low, high)
}

#[test]
fn a_shared_edge_is_decided_by_the_draw_order_only() {
    for high_first in [true, false] {
        let (mut world, low, high) = shared_edge_world(high_first);
        for _ in 0..3 {
            assert_eq!(
                world.pick(107.0, 100.0),
                Some(high),
                "the shared edge goes to the higher z (high_first = {high_first})"
            );
        }
        assert_eq!(
            world.pick(106.5, 100.0),
            Some(low),
            "only the low sprite covers 106.5 (high_first = {high_first})"
        );
        assert_eq!(
            world.pick(107.5, 100.0),
            Some(high),
            "only the high sprite covers 107.5 (high_first = {high_first})"
        );
        assert_eq!(
            world.pick(93.0, 100.0),
            Some(low),
            "the low sprite's closed left edge is hit (high_first = {high_first})"
        );
        assert_eq!(
            world.pick(121.0, 100.0),
            Some(high),
            "the high sprite's closed right edge is hit (high_first = {high_first})"
        );
        assert_eq!(
            world.pick(92.9, 100.0),
            None,
            "past both closed edges nothing is hit (high_first = {high_first})"
        );
    }
}

#[test]
fn pick_ignores_a_non_finite_point() {
    let mut world = EngineWorld::new();
    let _sprite = still_sprite(&mut world, 100.0, 100.0, 14.0, RenderOrder::default());

    assert_eq!(
        world.pick(f32::NAN, 100.0),
        None,
        "NaN is not inside any quad"
    );
    assert_eq!(
        world.pick(100.0, f32::INFINITY),
        None,
        "an infinite point is not inside any quad"
    );
}

/// A still sprite with an explicit local transform under an optional parent
/// (a parent is a transform-only node without a sprite).
fn shaped_sprite(
    world: &mut EngineWorld,
    local: LocalTransform,
    size: f32,
    parent: Option<Entity>,
) -> Entity {
    let entity = still_sprite(
        world,
        local.translation.x,
        local.translation.y,
        size,
        RenderOrder::default(),
    );
    let mut sprite = world.world_mut().entity_mut(entity);
    sprite.insert(local);
    if let Some(parent) = parent {
        sprite.insert(ChildOf(parent));
    }
    propagate_transforms(world.world_mut());
    entity
}

#[test]
fn a_bottom_anchor_puts_the_quad_above_the_entity_position() {
    let mut world = EngineWorld::new();
    let sprite = still_sprite(&mut world, 100.0, 100.0, 20.0, RenderOrder::default());
    world
        .world_mut()
        .entity_mut(sprite)
        .insert(SpriteAnchor(Vec2::new(0.5, 1.0)));

    assert_eq!(
        world.pick(100.0, 100.0),
        Some(sprite),
        "the entity position is the bottom edge"
    );
    assert_eq!(
        world.pick(100.0, 80.0),
        Some(sprite),
        "the top edge is one full size above the position"
    );
    assert_eq!(
        world.pick(100.0, 90.0),
        Some(sprite),
        "the quad's centre stands half a size above the position"
    );
    assert_eq!(
        world.pick(100.0, 101.0),
        None,
        "nothing is drawn below the anchor point"
    );
    assert_eq!(
        world.pick(110.0, 100.0),
        Some(sprite),
        "the closed right edge still hits"
    );
    assert_eq!(
        world.pick(111.0, 100.0),
        None,
        "past the closed right edge nothing hits"
    );
}

#[test]
fn a_rotated_anchor_rotates_the_hit_quad_the_same_way_as_the_draw() {
    let rotation = std::f32::consts::FRAC_PI_4;
    let mut world = EngineWorld::new();
    let sprite = shaped_sprite(
        &mut world,
        LocalTransform {
            translation: Vec2::new(100.0, 100.0),
            rotation,
            scale: Vec2::ONE,
        },
        20.0,
        None,
    );
    world
        .world_mut()
        .entity_mut(sprite)
        .insert(SpriteAnchor(Vec2::new(0.5, 1.0)));

    // The quad centre in local space is (0, -half); the same linear part the
    // renderer places the corners with maps it into the world.
    let linear = glam::Mat2::from_angle(rotation);
    let center = Vec2::new(100.0, 100.0) + linear * Vec2::new(0.0, -10.0);
    assert_eq!(
        world.pick(center.x, center.y),
        Some(sprite),
        "the rotated quad's centre is inside"
    );
    let inside = center + linear * Vec2::new(0.0, 9.5);
    assert_eq!(world.pick(inside.x, inside.y), Some(sprite));
    let outside = center + linear * Vec2::new(0.0, 10.5);
    assert_eq!(
        world.pick(outside.x, outside.y),
        None,
        "past the local bottom edge of the rotated quad"
    );
    let corner = center + linear * Vec2::new(9.5, -9.5);
    assert_eq!(
        world.pick(corner.x, corner.y),
        Some(sprite),
        "a rotated corner stays inside the quad"
    );
}

#[test]
fn a_rotated_sprite_is_hit_in_its_rotated_shape() {
    let mut world = EngineWorld::new();
    let sprite = shaped_sprite(
        &mut world,
        LocalTransform {
            translation: Vec2::new(100.0, 100.0),
            rotation: std::f32::consts::FRAC_PI_4,
            scale: Vec2::ONE,
        },
        20.0,
        None,
    );

    assert_eq!(
        world.pick(100.0, 100.0),
        Some(sprite),
        "the center is inside the rotated quad"
    );
    assert_eq!(
        world.pick(109.0, 109.0),
        None,
        "the corner of the unrotated box (local (12.73, 0)) is outside the rotated quad"
    );
    assert_eq!(
        world.pick(113.0, 100.0),
        Some(sprite),
        "outside the unrotated box but inside the rotated quad (local (9.19, -9.19))"
    );
    assert_eq!(
        world.pick(106.0, 106.0),
        Some(sprite),
        "inside the rotated quad (local (8.49, 0))"
    );
    assert_eq!(
        world.pick(120.0, 100.0),
        None,
        "well outside the rotated quad (local (14.14, -14.14))"
    );
}

#[test]
fn scale_widens_the_hit_shape_through_the_global_affine() {
    let mut world = EngineWorld::new();
    let sprite = shaped_sprite(
        &mut world,
        LocalTransform {
            translation: Vec2::new(100.0, 100.0),
            rotation: 0.0,
            scale: Vec2::new(2.0, 1.0),
        },
        20.0,
        None,
    );

    assert_eq!(
        world.pick(119.0, 100.0),
        Some(sprite),
        "local (9.5, 0) is inside the half-width 10"
    );
    assert_eq!(
        world.pick(121.0, 100.0),
        None,
        "local (10.5, 0) is past the half-width 10"
    );
    assert_eq!(
        world.pick(100.0, 109.0),
        Some(sprite),
        "local (0, 9) stays inside the half-height 10: only x is scaled"
    );
    assert_eq!(
        world.pick(100.0, 111.0),
        None,
        "local (0, 11) is past the half-height 10"
    );
    assert_eq!(
        world.pick(81.0, 100.0),
        Some(sprite),
        "local (-9.5, 0): the anchor is the center, so both sides widen"
    );
}

#[test]
fn parent_scale_and_rotation_shape_the_child() {
    let mut world = EngineWorld::new();
    let parent = world
        .world_mut()
        .spawn(LocalTransform {
            translation: Vec2::new(200.0, 200.0),
            rotation: 0.0,
            scale: Vec2::new(2.0, 1.0),
        })
        .id();
    let child = shaped_sprite(
        &mut world,
        LocalTransform {
            translation: Vec2::new(10.0, 0.0),
            rotation: std::f32::consts::FRAC_PI_4,
            scale: Vec2::ONE,
        },
        20.0,
        Some(parent),
    );

    assert_eq!(
        world.pick(220.0, 200.0),
        Some(child),
        "the parent scale places the child center at (220, 200)"
    );
    assert_eq!(
        world.pick(244.0, 201.0),
        Some(child),
        "local (9.19, -7.78): outside the rotate-only diamond and the unrotated box"
    );
    assert_eq!(
        world.pick(229.0, 209.0),
        Some(child),
        "local (9.55, 3.18) is inside the skewed quad"
    );
    assert_eq!(
        world.pick(234.0, 209.0),
        None,
        "local (11.31, 1.41) is outside the quad although a scale-only 40x20 box covers it"
    );
    assert_eq!(
        world.pick(247.0, 203.0),
        None,
        "local (11.67, -7.42) is past the half-width 10"
    );
}

#[test]
fn a_mirrored_sprite_keeps_its_shape() {
    let mut world = EngineWorld::new();
    let sprite = shaped_sprite(
        &mut world,
        LocalTransform {
            translation: Vec2::new(100.0, 100.0),
            rotation: 0.0,
            scale: Vec2::new(-1.0, 1.0),
        },
        20.0,
        None,
    );

    assert_eq!(
        world.pick(109.0, 100.0),
        Some(sprite),
        "local (-9, 0) is inside the mirrored quad"
    );
    assert_eq!(
        world.pick(91.0, 100.0),
        Some(sprite),
        "local (9, 0) is inside the mirrored quad"
    );
    assert_eq!(
        world.pick(111.0, 100.0),
        None,
        "local (-11, 0) is past the half-width 10"
    );
}

#[test]
fn a_loaded_scene_file_picks_through_node_transforms() {
    let mut world = EngineWorld::new();
    world
        .spawn_scene_file(
            include_str!("fixtures/nodes.scene"),
            AssetGuid::nil(),
            &PrefabLibrary::new(),
        )
        .expect("the sample scene loads");
    // The arena is a solid 200 x 200 sprite: its base rectangle is an engine
    // shape (a texture binding would supply it in the editor), and the scene
    // node's [2, 1] transform scale stretches it to 400 x 200 world units.
    let arena = resolve_handle(world.world(), EntityHandle::Local(2)).expect("arena is live");
    world
        .world_mut()
        .entity_mut(arena)
        .insert(SpriteRect::square(200.0));
    let handle_at = |world: &mut EngineWorld, x: f32, y: f32| -> Option<EntityHandle> {
        world.pick(x, y).map(|entity| {
            world
                .snapshot(entity)
                .expect("a picked entity snapshots")
                .handle
        })
    };

    assert_eq!(
        handle_at(&mut world, 442.0, 360.0),
        Some(EntityHandle::Local(3)),
        "Turret A (layer 0) covers Arena (layer -1)"
    );
    assert_eq!(
        handle_at(&mut world, 480.0, 360.0),
        Some(EntityHandle::Local(2)),
        "only the scaled Arena quad reaches x = 480"
    );
    assert_eq!(
        handle_at(&mut world, 845.5, 369.5),
        Some(EntityHandle::Local(5)),
        "Turret B's rotated corner area (local (6.97, 7.02), half 8)"
    );
    assert_eq!(
        handle_at(&mut world, 640.0, 250.0),
        None,
        "above the Arena quad"
    );
    assert_eq!(
        handle_at(&mut world, 870.0, 360.0),
        None,
        "right of the Arena quad"
    );
}

#[test]
fn a_degenerate_transform_is_unpickable_and_harms_nothing() {
    let mut world = EngineWorld::new();
    let _zero_scale = shaped_sprite(
        &mut world,
        LocalTransform {
            translation: Vec2::new(100.0, 100.0),
            rotation: 0.0,
            scale: Vec2::new(0.0, 1.0),
        },
        14.0,
        None,
    );
    assert_eq!(
        world.pick(100.0, 100.0),
        None,
        "a zero scale transform has no inverse, so it has no hit area"
    );

    let drawn = still_sprite(&mut world, 104.0, 100.0, 14.0, RenderOrder::default());
    assert_eq!(
        world.pick(99.0, 100.0),
        Some(drawn),
        "the live sprite is pickable next to a degenerate one"
    );

    let _nan_translation = shaped_sprite(
        &mut world,
        LocalTransform {
            translation: Vec2::NAN,
            rotation: 0.0,
            scale: Vec2::ONE,
        },
        14.0,
        None,
    );
    assert_eq!(
        world.pick(99.0, 100.0),
        Some(drawn),
        "a NaN translation gives NaN local coordinates, which miss"
    );

    let _nan_rotation = shaped_sprite(
        &mut world,
        LocalTransform {
            translation: Vec2::new(50.0, 50.0),
            rotation: f32::NAN,
            scale: Vec2::ONE,
        },
        14.0,
        None,
    );
    assert_eq!(
        world.pick(99.0, 100.0),
        Some(drawn),
        "a NaN rotation leaves no inverse matrix, so the sprite misses"
    );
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
fn snapshot_carries_the_drawn_sprite_quad() {
    let mut world = EngineWorld::new();
    let entity = still_sprite(&mut world, 100.0, 100.0, 20.0, RenderOrder::default());
    // A foot anchor puts the quad's centre half a size above the position.
    world
        .world_mut()
        .entity_mut(entity)
        .insert(SpriteAnchor(Vec2::new(0.5, 1.0)));
    let snap = world.snapshot(entity).expect("the sprite snapshots");
    let quad = snap.quad.expect("a sized sprite has a quad");
    assert!((quad.cx - 100.0).abs() < 1e-5);
    assert!((quad.cy - 90.0).abs() < 1e-5);
    assert!((quad.half_x - Vec2::new(10.0, 0.0)).length() < 1e-5);
    assert!((quad.half_y - Vec2::new(0.0, 10.0)).length() < 1e-5);

    // Rotation and scale ride the same linear part the renderer draws with.
    world.world_mut().entity_mut(entity).insert(LocalTransform {
        translation: Vec2::new(100.0, 100.0),
        rotation: std::f32::consts::FRAC_PI_2,
        scale: Vec2::new(2.0, 1.0),
    });
    propagate_transforms(world.world_mut());
    let snap = world.snapshot(entity).expect("the sprite snapshots again");
    let quad = snap.quad.expect("still sized");
    assert!(
        (quad.half_x - Vec2::new(0.0, 20.0)).length() < 1e-4,
        "{quad:?}"
    );
    assert!(
        (quad.half_y - Vec2::new(-10.0, 0.0)).length() < 1e-4,
        "{quad:?}"
    );
    assert!(
        (quad.cx - 110.0).abs() < 1e-4,
        "the anchored centre turns: {quad:?}"
    );
    assert!(
        (quad.cy - 100.0).abs() < 1e-4,
        "the anchored centre turns: {quad:?}"
    );

    // Without the sprite marker there is nothing to frame.
    world.world_mut().entity_mut(entity).remove::<Team>();
    assert!(world.snapshot(entity).expect("still live").quad.is_none());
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
