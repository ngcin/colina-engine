//! Render-ordering red tests: layer / z / y-sort / OrderSerial keys, 10k
//! reproducible permutation, SoA row stability and prev/current columns.
//!
//! Sort keys must never use runtime `Entity` indices or archetype order:
//! `(layer, y_sort ? global.y : z, OrderSerial)` is the whole contract.

use std::cmp::Ordering;

use colina_engine::identity::OrderSerial;
use colina_engine::ordering::{build_render_index, RenderKey, RenderOrder};
use colina_engine::EngineWorld;

fn key(layer: i16, z: i32, serial: u64) -> RenderKey {
    RenderKey::for_row(
        RenderOrder {
            layer,
            z,
            y_sort: false,
        },
        12_345.0,
        OrderSerial(serial),
    )
}

#[test]
fn render_order_keys_layer_then_z_then_serial() {
    // Layer dominates z and serial.
    assert_eq!(
        key(0, 1_000, 99).cmp_total(&key(1, -1_000, 0)),
        Ordering::Less
    );
    // Within a layer, z dominates serial.
    assert_eq!(key(1, 2, 99).cmp_total(&key(1, 3, 0)), Ordering::Less);
    assert_eq!(key(1, 3, 0).cmp_total(&key(1, 2, 99)), Ordering::Greater);
    // Serial is the unique final tie-break.
    assert_eq!(key(1, 2, 1).cmp_total(&key(1, 2, 2)), Ordering::Less);
    assert_eq!(key(1, 2, 2).cmp_total(&key(1, 2, 2)), Ordering::Equal);
}

#[test]
fn y_sort_uses_global_y_not_local_y() {
    let y_sorted = RenderKey::for_row(
        RenderOrder {
            layer: 0,
            z: 500,
            y_sort: true,
        },
        42.0,
        OrderSerial(1),
    );
    assert_eq!(y_sorted.depth, 42.0, "y-sort depth is global y, never z");

    let z_sorted = RenderKey::for_row(
        RenderOrder {
            layer: 0,
            z: 500,
            y_sort: false,
        },
        42.0,
        OrderSerial(1),
    );
    assert_eq!(
        z_sorted.depth, 500.0,
        "z-sort depth is z, global y is ignored"
    );

    let lower_on_screen = RenderKey::for_row(
        RenderOrder {
            layer: 0,
            z: 0,
            y_sort: true,
        },
        7.0,
        OrderSerial(9),
    );
    assert_eq!(
        y_sorted.cmp_total(&lower_on_screen),
        Ordering::Greater,
        "y-sorted rows order by global y"
    );

    let closer = RenderKey::for_row(
        RenderOrder {
            layer: 0,
            z: 499,
            y_sort: false,
        },
        7.0,
        OrderSerial(9),
    );
    assert_eq!(
        z_sorted.cmp_total(&closer),
        Ordering::Greater,
        "z-sorted rows order by z"
    );
}

#[test]
fn render_index_is_permutation_and_reproducible_10k() {
    let mut rows = Vec::with_capacity(10_000);
    for i in 0..10_000u32 {
        let order = RenderOrder {
            layer: (i % 4) as i16 - 1,
            z: (i as i32 * 37) % 500 - 250,
            y_sort: i % 3 == 0,
        };
        let global_y = (i as f32 * 0.5) % 720.0;
        rows.push((i, order, global_y, OrderSerial(i as u64 * 7 + 3)));
    }

    let first = build_render_index(&rows);
    let second = build_render_index(&rows);
    assert_eq!(first, second, "two runs must produce the same index");
    assert_eq!(first.len(), rows.len());

    let mut permutation = first.clone();
    permutation.sort_unstable();
    assert_eq!(
        permutation,
        (0..10_000u32).collect::<Vec<_>>(),
        "index must be a permutation of every SoA row"
    );

    for pair in first.windows(2) {
        let a = &rows[pair[0] as usize];
        let b = &rows[pair[1] as usize];
        let key_a = RenderKey::for_row(a.1, a.2, a.3);
        let key_b = RenderKey::for_row(b.1, b.2, b.3);
        assert_ne!(
            key_a.cmp_total(&key_b),
            Ordering::Greater,
            "index is not sorted at rows {pair:?}"
        );
    }
}

#[test]
fn soa_rows_stable_across_render_sort() {
    let mut world = EngineWorld::new();
    let mut entities = Vec::new();
    for i in 0..48u32 {
        entities.push(world.spawn_monster((i * 3) as f32, (i % 7) as f32 * 10.0));
    }
    world.tick(1.0 / 60.0);

    let before: Vec<u32> = entities
        .iter()
        .map(|entity| {
            world
                .sprites()
                .row_of(*entity)
                .expect("spawned sprite has a stable SoA row")
        })
        .collect();
    assert_eq!(before.len(), world.sprites().len());

    {
        let soa = world.sprites();
        let columns = soa.cols();
        let rows: Vec<(u32, RenderOrder, f32, OrderSerial)> = before
            .iter()
            .map(|row| {
                let index = *row as usize;
                (
                    *row,
                    RenderOrder {
                        layer: 0,
                        z: 0,
                        y_sort: true,
                    },
                    columns.y[index] as f32,
                    OrderSerial(*row as u64),
                )
            })
            .collect();
        let render_index = build_render_index(&rows);
        assert_eq!(render_index.len(), rows.len());
    }

    for (entity, row) in entities.iter().zip(before.iter()) {
        assert_eq!(
            world.sprites().row_of(*entity),
            Some(*row),
            "sorting must not renumber SoA rows"
        );
    }
}

#[test]
fn soa_prev_current_columns_exist() {
    let mut world = EngineWorld::new();
    for i in 0..12u32 {
        world.spawn_monster(i as f32, i as f32 * 2.0);
    }
    world.tick(1.0 / 60.0); // structural frame: prev = current
    world.tick(1.0 / 60.0); // steady frame: prev < current

    let soa = world.sprites();
    assert!(!soa.is_empty());
    assert_eq!(
        soa.prev_x().len(),
        soa.cols().x.len(),
        "prev_x and current x must have the same row count"
    );
    assert_eq!(
        soa.prev_y().len(),
        soa.cols().y.len(),
        "prev_y and current y must have the same row count"
    );
    assert!(
        !soa.prev_x().is_empty(),
        "prev columns must be populated after the first tick"
    );
}

#[test]
fn generation_bumps_only_on_structure_change() {
    let mut world = EngineWorld::new();
    world.spawn_monster(0.0, 0.0);
    let generation = world.tick(1.0 / 60.0).generation();
    assert!(generation > 0, "the initial spawn is a structure change");

    for _ in 0..5 {
        assert_eq!(
            world.tick(1.0 / 60.0).generation(),
            generation,
            "steady ticks must not bump the structure generation"
        );
    }

    let rows: Vec<(u32, RenderOrder, f32, OrderSerial)> = (0..world.sprites().len())
        .map(|index| {
            (
                index as u32,
                RenderOrder {
                    layer: 0,
                    z: index as i32,
                    y_sort: false,
                },
                0.0,
                OrderSerial(index as u64),
            )
        })
        .collect();
    let render_index = build_render_index(&rows);
    assert_eq!(render_index.len(), rows.len());
    assert_eq!(
        world.refresh_sprites().generation(),
        generation,
        "a render sort must not bump the structure generation"
    );

    world.spawn_monster(10.0, 10.0);
    assert_eq!(
        world.tick(1.0 / 60.0).generation(),
        generation + 1,
        "spawning an entity bumps the structure generation exactly once"
    );
}
