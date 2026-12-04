//! Transform red tests: y-down coordinates, clockwise positive rotation,
//! three-layer propagation, shear preservation, root fast path, reparent and
//! world-position inverse, determinism across runs.
//!
//! Coordinates pinned by 01-Foundation §5: top-left origin, y down, positive
//! rotation is clockwise on screen.

use bevy_ecs::prelude::*;
use colina_engine::transform::{
    global_of, propagate_transforms, reparent_preserving_world, set_world_position,
    GlobalTransform, LocalTransform,
};
use glam::{Affine2, Vec2};

fn spawn_node(world: &mut World, local: LocalTransform, parent: Option<Entity>) -> Entity {
    let mut entity = world.spawn((local, GlobalTransform::default()));
    if let Some(parent) = parent {
        entity.insert(ChildOf(parent));
    }
    entity.id()
}

fn assert_close(got: Vec2, want: Vec2, context: &str) {
    assert!(
        (got - want).length() < 1e-5,
        "{context}: got {got:?}, want {want:?}"
    );
}

#[test]
fn y_down_translation_composes() {
    let local = LocalTransform::from_translation(Vec2::new(10.0, 20.0));
    assert_eq!(local.transform_point(Vec2::ZERO), Vec2::new(10.0, 20.0));
    // +y is down, so a point above the origin stays above.
    assert_eq!(
        local.transform_point(Vec2::new(1.0, -1.0)),
        Vec2::new(11.0, 19.0)
    );
}

#[test]
fn positive_rotation_is_clockwise_on_screen() {
    let rotated = LocalTransform {
        rotation: std::f32::consts::FRAC_PI_2,
        ..LocalTransform::default()
    };

    // y-down: +90 degrees maps local +X to screen +Y (visually clockwise).
    let x_axis = rotated.transform_point(Vec2::X);
    assert!(x_axis.x.abs() < 1e-6, "unexpected x drift: {x_axis:?}");
    assert!(
        (x_axis.y - 1.0).abs() < 1e-6,
        "+90 degrees must map +X to screen +Y, got {x_axis:?}"
    );

    let y_axis = rotated.transform_point(Vec2::Y);
    assert!(
        (y_axis.x + 1.0).abs() < 1e-6 && y_axis.y.abs() < 1e-6,
        "+90 degrees must map +Y to screen -X, got {y_axis:?}"
    );
}

#[test]
fn three_layer_hierarchy_propagates_parent_before_child() {
    let mut world = World::new();
    let root = spawn_node(
        &mut world,
        LocalTransform {
            translation: Vec2::new(100.0, 50.0),
            ..LocalTransform::default()
        },
        None,
    );
    let mid = spawn_node(
        &mut world,
        LocalTransform {
            translation: Vec2::new(10.0, 0.0),
            ..LocalTransform::default()
        },
        Some(root),
    );
    let leaf = spawn_node(
        &mut world,
        LocalTransform {
            translation: Vec2::new(0.0, 5.0),
            ..LocalTransform::default()
        },
        Some(mid),
    );
    // Stale cache must be overwritten, not added to.
    *world.get_mut::<GlobalTransform>(leaf).expect("leaf global") =
        GlobalTransform(Affine2::from_translation(Vec2::new(-999.0, -999.0)));

    propagate_transforms(&mut world);

    assert_eq!(
        global_of(&world, root).expect("root global").translation(),
        Vec2::new(100.0, 50.0)
    );
    assert_eq!(
        global_of(&world, mid).expect("mid global").translation(),
        Vec2::new(110.0, 50.0)
    );
    assert_eq!(
        global_of(&world, leaf).expect("leaf global").translation(),
        Vec2::new(110.0, 55.0)
    );
}

#[test]
fn non_uniform_scale_preserves_affine_shear() {
    let mut world = World::new();
    let parent = spawn_node(
        &mut world,
        LocalTransform {
            scale: Vec2::new(2.0, 1.0),
            ..LocalTransform::default()
        },
        None,
    );
    let child = spawn_node(
        &mut world,
        LocalTransform {
            rotation: std::f32::consts::FRAC_PI_4,
            ..LocalTransform::default()
        },
        Some(parent),
    );

    propagate_transforms(&mut world);

    let global = global_of(&world, child).expect("child global");
    let expected =
        Affine2::from_scale(Vec2::new(2.0, 1.0)) * Affine2::from_angle(std::f32::consts::FRAC_PI_4);
    for point in [
        Vec2::ZERO,
        Vec2::X,
        Vec2::Y,
        Vec2::new(3.0, -2.0),
        Vec2::new(-1.5, 4.0),
    ] {
        assert_close(
            global.transform_point(point),
            expected.transform_point2(point),
            "sheared point",
        );
    }
}

#[test]
fn root_fast_path_matches_general_path() {
    let local = LocalTransform {
        translation: Vec2::new(5.0, -3.0),
        rotation: 0.3,
        scale: Vec2::new(2.0, 0.5),
    };

    let mut flat = World::new();
    let flat_root = spawn_node(&mut flat, local, None);
    propagate_transforms(&mut flat);
    let flat_global = global_of(&flat, flat_root).expect("flat global").affine();

    let mut nested = World::new();
    let origin = spawn_node(&mut nested, LocalTransform::default(), None);
    let nested_child = spawn_node(&mut nested, local, Some(origin));
    propagate_transforms(&mut nested);
    let nested_global = global_of(&nested, nested_child)
        .expect("nested global")
        .affine();

    assert_eq!(
        flat_global, nested_global,
        "a root must produce the same global as a child of an identity parent"
    );
}

#[test]
fn reparent_preserves_world_transform() {
    let mut world = World::new();
    let root_a = spawn_node(
        &mut world,
        LocalTransform {
            translation: Vec2::new(100.0, 0.0),
            ..LocalTransform::default()
        },
        None,
    );
    let child = spawn_node(
        &mut world,
        LocalTransform {
            translation: Vec2::new(10.0, 5.0),
            rotation: 0.4,
            scale: Vec2::new(1.0, 0.5),
        },
        Some(root_a),
    );
    propagate_transforms(&mut world);
    let before = global_of(&world, child).expect("child global before reparent");

    let new_parent = spawn_node(
        &mut world,
        LocalTransform {
            translation: Vec2::new(-40.0, 25.0),
            rotation: 0.7,
            scale: Vec2::new(2.0, 2.0),
        },
        None,
    );
    reparent_preserving_world(&mut world, child, Some(new_parent))
        .expect("reparent onto new parent");
    propagate_transforms(&mut world);

    assert_eq!(
        world
            .get::<ChildOf>(child)
            .expect("child relation")
            .parent(),
        new_parent
    );
    let after = global_of(&world, child).expect("child global after reparent");
    assert_close(
        after.translation(),
        before.translation(),
        "world translation must survive reparenting",
    );
    for point in [Vec2::ZERO, Vec2::X, Vec2::Y, Vec2::new(2.0, -3.0)] {
        assert_close(
            after.transform_point(point),
            before.transform_point(point),
            "world affine must survive reparenting",
        );
    }
}

#[test]
fn set_world_position_inverse_transforms() {
    let mut world = World::new();
    let parent = spawn_node(
        &mut world,
        LocalTransform {
            translation: Vec2::new(100.0, 0.0),
            scale: Vec2::new(2.0, 4.0),
            ..LocalTransform::default()
        },
        None,
    );
    let child = spawn_node(
        &mut world,
        LocalTransform::from_translation(Vec2::new(1.0, 0.5)),
        Some(parent),
    );
    propagate_transforms(&mut world);

    set_world_position(&mut world, child, Vec2::new(140.0, 10.0)).expect("set world position");
    propagate_transforms(&mut world);

    let global = global_of(&world, child).expect("child global");
    assert_close(
        global.translation(),
        Vec2::new(140.0, 10.0),
        "global translation must equal the requested world position",
    );
    let local = world
        .get::<LocalTransform>(child)
        .expect("child local")
        .translation;
    assert_close(
        local,
        Vec2::new((140.0 - 100.0) / 2.0, 10.0 / 4.0),
        "local translation must be the inverse-transformed world position",
    );
}

fn build_hierarchy() -> (World, Vec<Entity>) {
    let mut world = World::new();
    let root = spawn_node(
        &mut world,
        LocalTransform {
            translation: Vec2::new(10.0, 20.0),
            rotation: 0.4,
            scale: Vec2::new(1.5, 0.75),
        },
        None,
    );
    let mid = spawn_node(
        &mut world,
        LocalTransform {
            translation: Vec2::new(-3.0, 6.0),
            rotation: -0.9,
            scale: Vec2::new(2.0, 2.0),
        },
        Some(root),
    );
    let leaf = spawn_node(
        &mut world,
        LocalTransform {
            translation: Vec2::new(0.5, -1.5),
            rotation: 1.7,
            scale: Vec2::new(0.5, 3.0),
        },
        Some(mid),
    );
    propagate_transforms(&mut world);
    (world, vec![root, mid, leaf])
}

fn affine_bits(world: &World, order: &[Entity]) -> Vec<[u32; 6]> {
    order
        .iter()
        .map(|entity| {
            let columns = global_of(world, *entity)
                .expect("propagated global")
                .affine()
                .to_cols_array();
            [
                columns[0].to_bits(),
                columns[1].to_bits(),
                columns[2].to_bits(),
                columns[3].to_bits(),
                columns[4].to_bits(),
                columns[5].to_bits(),
            ]
        })
        .collect()
}

#[test]
fn propagation_hash_is_stable_across_runs() {
    let (first_world, first_order) = build_hierarchy();
    let (second_world, second_order) = build_hierarchy();

    assert_eq!(
        affine_bits(&first_world, &first_order),
        affine_bits(&second_world, &second_order),
        "identical hierarchies must propagate to bit-identical globals"
    );
}
