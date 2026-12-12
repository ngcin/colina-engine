//! Column-store criteria test: refresh budget (10k entities) + generation/lend semantics.
//! Budget basis = the column-store subset of the "10k full sim @60fps, cpu p99 <= 6ms" budget: steady
//! refresh (unchanged structure, zero-alloc path) median; one-off structural frames excluded.

use std::f32::consts::{FRAC_PI_2, FRAC_PI_4};
use std::time::Instant;

use bevy_ecs::prelude::ChildOf;
use bevy_scene::prelude::bsn;
use colina_engine::components::{SpriteAnchor, Team};
use colina_engine::{
    ComponentRegistry, EngineWorld, EntityHandle, EntityId, FieldValue, GlobalTransform,
    LocalTransform, Refresh,
};
use glam::{Mat2, Vec2};

fn spawn_lattice(world: &mut EngineWorld, n: usize) {
    for i in 0..n {
        let x = ((i.wrapping_mul(71)) % 1280) as f32;
        let y = ((i.wrapping_mul(113)) % 720) as f32;
        world.spawn_monster(x, y);
    }
}

/// Median (milliseconds).
fn median_ms(samples: &mut [std::time::Duration]) -> f64 {
    samples.sort();
    let us = samples[samples.len() / 2].as_micros() as f64;
    us / 1000.0
}

#[test]
fn soa_columns_match_ecs_and_generation_semantics() {
    let mut w = EngineWorld::new();
    spawn_lattice(&mut w, 100);
    // Refresh the column store without systems (monsters carry Velocity; reconcile before any tick).
    assert!(matches!(w.refresh_sprites(), Refresh::Structural(_)));
    assert_eq!(w.sprites().len(), 100);

    // Content reconcile: column value set == generated lattice (archetype order, so compare sums).
    let cols = w.sprites().cols();
    let sx: f64 = cols.x.iter().sum();
    let sy: f64 = cols.y.iter().sum();
    let (ex, ey): (f64, f64) = (0..100)
        .map(|i: usize| {
            (
                (((i.wrapping_mul(71)) % 1280) as f64),
                (((i.wrapping_mul(113)) % 720) as f64),
            )
        })
        .fold((0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));
    assert!((sx - ex).abs() < 1e-6, "x sum mismatch: {sx} != {ex}");
    assert!((sy - ey).abs() < 1e-6, "y sum mismatch: {sy} != {ey}");
    let g1 = w.sprites().generation();

    // Steady state: generation unchanged.
    for _ in 0..10 {
        assert!(matches!(w.tick(1.0 / 60.0), Refresh::Steady(g) if g == g1));
    }
    assert_eq!(w.sprites().generation(), g1);

    // Structural change: spawn / clear bumps the generation by one each.
    w.spawn_monster(5.0, 5.0);
    assert!(matches!(w.tick(1.0 / 60.0), Refresh::Structural(g) if g == g1 + 1));
    assert_eq!(w.sprites().len(), 101);
    w.clear_monsters();
    assert!(matches!(w.tick(1.0 / 60.0), Refresh::Structural(g) if g == g1 + 2));
    assert_eq!(w.sprites().len(), 0);
}

#[test]
fn soa_take_write_restore_rebuild() {
    let mut w = EngineWorld::new();
    spawn_lattice(&mut w, 50);
    w.tick(1.0 / 60.0);

    // Lend: x/y ownership moves out, cols() x/y are empty (consumers use the borrower window).
    let (mut x, mut y) = w.sprites_mut().take_xy();
    assert!(w.sprites().lent());
    assert!(w.sprites().cols().x.is_empty());

    // Lent-state write window: ECS -> slices (mirrors the binding's no-JS window path).
    w.sprites_write_xy(&mut x, &mut y).unwrap();
    assert_eq!(x.len(), 50);

    // Return: lengths align, data preserved.
    w.sprites_mut().restore_xy(x, y);
    assert!(!w.sprites().lent());
    assert_eq!(w.sprites().cols().x.len(), 50);

    // Lend + structural change -> rebuild: fresh columns, generation +1, lent state reset.
    let g = w.sprites().generation();
    w.sprites_mut().take_xy();
    spawn_lattice(&mut w, 10);
    let _ = w.tick(1.0 / 60.0); // structural frame (lent scale/team wait for rebuild)
    let g2 = w.sprites_rebuild();
    assert_eq!(g2, g + 1);
    assert!(!w.sprites().lent());
    assert_eq!(w.sprites().len(), 60);
    assert_eq!(w.sprites().cols().x.len(), 60);
}

#[test]
fn soa_refresh_budget_10k() {
    let mut w = EngineWorld::new();
    spawn_lattice(&mut w, 10_000);
    let _ = w.tick(1.0 / 60.0); // first structural refresh (one-off, outside the steady budget)
    for _ in 0..10 {
        let _ = w.tick(1.0 / 60.0); // warmup
    }
    assert_eq!(w.sprites().len(), 10_000);

    // Steady-state column refresh (zero-alloc path) median: assert < 2.0ms (column-store subset
    // of the 6ms frame budget; 5-10x headroom against jitter; full-sim basis = cpu p99 <= 6ms).
    let mut samples = Vec::with_capacity(100);
    for _ in 0..100 {
        let t = Instant::now();
        w.refresh_sprites();
        samples.push(t.elapsed());
    }
    let refresh_med = median_ms(&mut samples);
    assert!(
        refresh_med < 2.0,
        "10k steady refresh median {refresh_med:.3}ms exceeds the 2.0ms budget"
    );

    // Full tick (systems + refresh) median: frame-budget reference (reporting, loose assert < 6ms).
    let mut samples = Vec::with_capacity(100);
    for _ in 0..100 {
        let t = Instant::now();
        let _ = w.tick(1.0 / 60.0);
        samples.push(t.elapsed());
    }
    let tick_med = median_ms(&mut samples);
    assert!(
        tick_med < 6.0,
        "10k full-tick median {tick_med:.3}ms exceeds the 6.0ms frame budget"
    );
    println!("10k budget: refresh={refresh_med:.3}ms tick={tick_med:.3}ms (median)");
}

/// One-off hardening measurement (run at close-out in release; the median goes
/// into the batch file): the steady column refresh at 50k rows — the ECS
/// query, the column write and the render sort in one per-tick pass.
/// `cargo test -p colina-engine --release --test soa soa_steady_refresh_50k -- --ignored --nocapture`
#[test]
#[ignore = "one-off measurement; run in release and record the median"]
fn soa_steady_refresh_50k() {
    let mut w = EngineWorld::new();
    spawn_lattice(&mut w, 50_000);
    let _ = w.tick(1.0 / 60.0); // structural refresh, outside the steady budget
    for _ in 0..10 {
        let _ = w.tick(1.0 / 60.0); // warmup
    }
    assert_eq!(w.sprites().render_index().len(), 50_000);

    let mut samples = Vec::with_capacity(50);
    for _ in 0..50 {
        let t = Instant::now();
        w.refresh_sprites();
        samples.push(t.elapsed());
    }
    let median = median_ms(&mut samples);
    println!("50k steady refresh (columns + render sort): {median:.3} ms (median)");
}

#[test]
fn columns_stale_reports_an_edit_no_tick_has_published() {
    let mut w = EngineWorld::new();
    spawn_lattice(&mut w, 10);
    assert!(w.columns_stale(), "never refreshed");
    assert!(matches!(w.refresh_sprites(), Refresh::Structural(_)));
    assert!(!w.columns_stale());
    w.tick(1.0 / 60.0);
    assert!(!w.columns_stale());

    w.spawn_monster(5.0, 5.0); // an edit outside tick
    assert!(w.columns_stale());
    assert_eq!(
        w.sprites().len(),
        10,
        "the columns did not follow by themselves"
    );
    w.tick(1.0 / 60.0);
    assert!(!w.columns_stale());
    assert_eq!(w.sprites().len(), 11);

    w.clear_monsters();
    assert!(w.columns_stale());
}

/// The column store carries each sprite's normalized anchor; a sprite without
/// the component reads the centre, and an edit reaches the owned and the lent
/// path alike.
#[test]
fn columns_carry_the_sprite_anchor_and_follow_edits() {
    let mut w = EngineWorld::new();
    let registry = ComponentRegistry::with_builtins();
    let centred = w.spawn_monster(10.0, 20.0);
    let footed = w.spawn_monster(30.0, 40.0);
    w.world_mut()
        .entity_mut(footed)
        .insert(SpriteAnchor(Vec2::new(0.5, 1.0)));
    let _ = w.tick(1.0 / 60.0);

    let anchor_of = |w: &EngineWorld, entity| -> [f32; 2] {
        let row = w.sprites().row_of(entity).expect("the sprite has a row") as usize;
        w.sprites().cols().anchor[row]
    };
    assert_eq!(anchor_of(&w, centred), [0.5, 0.5]);
    assert_eq!(anchor_of(&w, footed), [0.5, 1.0]);

    let handle = EntityHandle::Runtime(EntityId::from_entity(footed));
    w.set_field(
        &registry,
        handle,
        "SpriteAnchor",
        "anchor.y",
        FieldValue::F32(0.0),
    )
    .unwrap();
    w.refresh_sprites();
    assert_eq!(
        anchor_of(&w, footed),
        [0.5, 0.0],
        "a steady refresh publishes an anchor edit"
    );

    let (mut x, mut y) = w.sprites_mut().take_xy();
    w.set_field(
        &registry,
        handle,
        "SpriteAnchor",
        "anchor.x",
        FieldValue::F32(0.25),
    )
    .unwrap();
    w.sprites_write_xy(&mut x, &mut y).unwrap();
    w.refresh_sprites();
    assert_eq!(
        anchor_of(&w, footed),
        [0.25, 0.0],
        "the lent path publishes the anchor too"
    );
    w.sprites_mut().restore_xy(x, y);
}

/// The renderer places a sprite's corners by the `linear` column, so the
/// column is the sprite's `GlobalTransform` linear part — own rotation and
/// scale, the parent's included — and follows an edit at once, on the owned
/// path and on the lent one alike.
#[test]
fn columns_carry_the_global_linear_part_and_follow_edits() {
    let mut w = EngineWorld::new();
    let registry = ComponentRegistry::with_builtins();
    let parent = w.spawn_scene(bsn! {
        LocalTransform {
            translation: { Vec2::new(100.0, 50.0) },
            rotation: { 0.0f32 },
            scale: { Vec2::new(2.0, 0.5) }
        }
        Team(0)
    });
    let child = w.spawn_scene(bsn! {
        LocalTransform {
            translation: { Vec2::new(10.0, 0.0) },
            rotation: { FRAC_PI_4 },
            scale: { Vec2::ONE }
        }
        Team(0)
    });
    w.world_mut().entity_mut(child).insert(ChildOf(parent));
    let _ = w.tick(1.0 / 60.0);

    let linear_of = |w: &EngineWorld, entity| -> Mat2 {
        let row = w.sprites().row_of(entity).expect("the sprite has a row") as usize;
        w.sprites().cols().linear[row]
    };
    for entity in [parent, child] {
        assert_eq!(
            linear_of(&w, entity),
            w.world().get::<GlobalTransform>(entity).unwrap().linear(),
            "columns disagree with the global transform of {entity}"
        );
    }
    // The parent's stretch shears the turned child: its axes are not perpendicular.
    let sheared = linear_of(&w, child);
    assert!(sheared.x_axis.dot(sheared.y_axis).abs() > 0.1);

    // An edit while the simulation stands still (a paused editor): the owned
    // steady refresh publishes it without a tick.
    let handle = EntityHandle::Runtime(EntityId::from_entity(parent));
    w.set_field(
        &registry,
        handle,
        "Transform",
        "rotation",
        FieldValue::F32(FRAC_PI_2),
    )
    .unwrap();
    w.refresh_sprites();
    assert_close_axes(
        linear_of(&w, parent),
        Vec2::new(0.0, 2.0),
        Vec2::new(-0.5, 0.0),
    );

    // The same on the lent path, where x/y live in the script's buffers.
    let (x, y) = w.sprites_mut().take_xy();
    w.set_field(
        &registry,
        handle,
        "Transform",
        "scale.x",
        FieldValue::F32(3.0),
    )
    .unwrap();
    w.refresh_sprites();
    assert_close_axes(
        linear_of(&w, parent),
        Vec2::new(0.0, 3.0),
        Vec2::new(-0.5, 0.0),
    );
    w.sprites_mut().restore_xy(x, y);
}

/// `libm` trigonometry leaves a rounding residue, so the axes are compared with a tolerance.
fn assert_close_axes(got: Mat2, x_axis: Vec2, y_axis: Vec2) {
    assert!((got.x_axis - x_axis).length() < 1e-5, "x axis is {got:?}");
    assert!((got.y_axis - y_axis).length() < 1e-5, "y axis is {got:?}");
}

/// The tint column carries the final linear colour of every row, and the
/// flash column starts at zero with a clamped host write.
#[test]
fn tint_is_the_final_linear_color_and_flash_starts_at_zero() {
    use colina_engine::color::{sprite_color_linear, team_color_linear};
    use colina_engine::components::SpriteColor;
    use colina_engine::{AssetGuid, SpriteTexture, TextureSlots};

    let mut w = EngineWorld::new();
    let solid = w.spawn_monster(10.0, 10.0);
    let textured = w.spawn_monster(30.0, 10.0);
    let guid = AssetGuid::from_u128(9);
    w.world_mut()
        .entity_mut(textured)
        .insert(SpriteTexture { guid, region: 0 });
    let mut slots = TextureSlots::new();
    slots.set(guid, 2);
    w.world_mut().insert_resource(slots);
    assert!(matches!(w.refresh_sprites(), Refresh::Structural(_)));

    let cols = w.sprites().cols();
    let solid_row = w.sprites().row_of(solid).expect("solid row") as usize;
    let textured_row = w.sprites().row_of(textured).expect("textured row") as usize;
    let (r, g, b) = team_color_linear(1);
    assert_eq!(
        cols.tint[solid_row],
        [r, g, b, 1.0],
        "a solid row paints the team color"
    );
    assert_eq!(
        cols.tint[textured_row],
        [1.0, 1.0, 1.0, 1.0],
        "a textured row without a color stays white"
    );
    assert!(
        cols.flash.iter().all(|amount| *amount == 0.0),
        "no sprite flashes by default"
    );

    let color = SpriteColor {
        r: 64,
        g: 128,
        b: 255,
        a: 128,
    };
    w.world_mut().entity_mut(solid).insert(color);
    assert!(matches!(w.refresh_sprites(), Refresh::Steady(_)));
    let cols = w.sprites().cols();
    assert_eq!(
        cols.tint[solid_row],
        sprite_color_linear(color),
        "the component replaces the team color on a solid row"
    );

    w.sprites_mut().set_flash(solid_row as u32, 0.5);
    assert_eq!(w.sprites().cols().flash[solid_row], 0.5);
    w.sprites_mut().set_flash(solid_row as u32, 4.0);
    assert_eq!(w.sprites().cols().flash[solid_row], 1.0, "clamped");
    w.sprites_mut().set_flash(solid_row as u32, f32::NAN);
    assert_eq!(w.sprites().cols().flash[solid_row], 0.0, "no flash");
}

/// A textured sprite multiplies its sampled texture by the component, so its
/// tint is the component's linear color rather than the white default.
#[test]
fn a_textured_row_takes_its_tint_from_the_component() {
    use colina_engine::color::sprite_color_linear;
    use colina_engine::components::SpriteColor;
    use colina_engine::{AssetGuid, SpriteTexture, TextureSlots};

    let mut w = EngineWorld::new();
    let entity = w.spawn_monster(10.0, 10.0);
    let guid = AssetGuid::from_u128(11);
    w.world_mut()
        .entity_mut(entity)
        .insert(SpriteTexture { guid, region: 0 });
    let mut slots = TextureSlots::new();
    slots.set(guid, 3);
    w.world_mut().insert_resource(slots);
    let color = SpriteColor {
        r: 255,
        g: 128,
        b: 0,
        a: 255,
    };
    w.world_mut().entity_mut(entity).insert(color);
    assert!(matches!(w.refresh_sprites(), Refresh::Structural(_)));

    let row = w.sprites().row_of(entity).expect("the entity has a row") as usize;
    let cols = w.sprites().cols();
    assert_ne!(cols.texture[row], 0, "the row samples its uploaded texture");
    assert_eq!(
        cols.tint[row],
        sprite_color_linear(color),
        "a textured row multiplies the component color"
    );
}

/// The owned steady path moves the previous tick into `prev` before the new
/// values land, so a frame can interpolate between the two.
#[test]
fn prev_columns_hold_the_tick_before_the_current_one() {
    let mut w = EngineWorld::new();
    w.spawn_monster(10.0, 20.0);
    let _ = w.tick(1.0 / 60.0);
    let after_first = w.sprites().cols().x[0];
    let _ = w.tick(1.0 / 60.0);
    let cols = w.sprites().cols();
    assert_eq!(
        cols.prev_x[0], after_first,
        "prev_x must be the position the previous tick published"
    );
    assert!(
        cols.x[0] < cols.prev_x[0],
        "the monster moves left between ticks"
    );
    assert_eq!(cols.prev_y.len(), cols.x.len());
}

/// The lent path carries no owned x/y, so the write window must keep the
/// buffer's old values as the previous tick before overwriting them.
#[test]
fn the_lent_write_window_keeps_the_previous_tick() {
    let mut w = EngineWorld::new();
    let entity = w.spawn_monster(10.0, 20.0);
    let _ = w.tick(1.0 / 60.0);
    let _ = w.tick(1.0 / 60.0);

    let (mut x, mut y) = w.sprites_mut().take_xy();
    let before = (x[0], y[0]);
    let _ = w.tick(1.0 / 60.0);
    w.sprites_write_xy(&mut x, &mut y).unwrap();

    let cols = w.sprites().cols();
    assert_eq!(
        (cols.prev_x[0], cols.prev_y[0]),
        before,
        "the buffer's old values must become the previous tick"
    );
    let current = w
        .world()
        .get::<GlobalTransform>(entity)
        .unwrap()
        .translation();
    assert_eq!(x[0], current.x as f64);
    assert_eq!(y[0], current.y as f64);
    assert_ne!((x[0], y[0]), before, "the tick moved the monster");
}

/// A structural rebuild has no previous tick to lean on: it restarts with
/// `prev = current` instead of interpolating across the change.
#[test]
fn a_structural_rebuild_restarts_the_previous_tick() {
    let mut w = EngineWorld::new();
    w.spawn_monster(10.0, 20.0);
    let _ = w.tick(1.0 / 60.0);
    let _ = w.sprites_mut().take_xy();

    w.spawn_monster(-30.0, 40.0);
    let _ = w.tick(1.0 / 60.0); // structural while lent: waits for the borrower
    w.sprites_rebuild();

    let cols = w.sprites().cols();
    assert_eq!(cols.prev_x, cols.x, "a rebuild starts with prev = current");
    assert_eq!(cols.prev_y, cols.y);
}
