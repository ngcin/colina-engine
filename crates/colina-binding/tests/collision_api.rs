//! Collision query surface through the real QuickJS binding: argument types
//! are English throws, refused values answer `false` with one log line, the
//! queries see the tick that just ran, the result shapes are the documented
//! ones, and every native call (refused included) is charged against the
//! watchdog budget.

use std::cell::Cell;
use std::rc::Rc;

use colina_binding::{AppSim, STEP};
use colina_engine::{AssetGuid, Collider, EngineWorld, SpriteKeyTable};

const SHEET: u128 = 0x0000_5A17;

/// A world a host hands a play session: the item sheet installed in the
/// runtime table, so `engine.spawn_sprite` resolves.
fn sprite_world() -> EngineWorld {
    let mut world = EngineWorld::new();
    let mut keys = SpriteKeyTable::new();
    keys.insert(
        AssetGuid::from_u128(SHEET),
        "assets/hero.png",
        2,
        vec!["walk".to_owned()],
    );
    world.world_mut().insert_resource(keys);
    world
}

/// `count` players at one point, each with the default 16 x 16 box.
fn crowded_world(count: usize) -> (EngineWorld, i64) {
    let mut world = EngineWorld::new();
    let mut first = 0;
    for index in 0..count {
        let entity = world.spawn_player(100.0, 100.0);
        world
            .world_mut()
            .entity_mut(entity)
            .insert(Collider::default());
        if index == 0 {
            first = entity.to_bits() as i64;
        }
    }
    (world, first)
}

#[test]
fn wrong_argument_types_throw_english_errors() {
    let mut sim = AppSim::boot("function update(dt) {}");
    for (snippet, needle) in [
        (
            "engine.collider('7', 'box', 4, 4)",
            "engine.collider: id must be a number",
        ),
        (
            "engine.collider(7, 2, 4, 4)",
            "engine.collider: shape must be a string",
        ),
        (
            "engine.collider(7, 'box', '4', 4)",
            "engine.collider: a must be a number",
        ),
        (
            "engine.collider(7, 'box', 4, '4')",
            "engine.collider: b must be a number",
        ),
        (
            "engine.overlaps_with('7')",
            "engine.overlaps_with: id must be a number",
        ),
        (
            // A fraction would truncate onto another entity's bits.
            "engine.collider(1.5, 'box', 4, 4)",
            "engine.collider: id must be an integer",
        ),
        (
            "engine.overlaps_with(1.5)",
            "engine.overlaps_with: id must be an integer",
        ),
    ] {
        let error = sim.eval_script(snippet).expect_err(snippet);
        assert!(error.contains(needle), "{snippet}: {error}");
    }
    assert_eq!(
        sim.script_error_count(),
        0,
        "REPL type errors must not count toward the fuse"
    );
}

#[test]
fn refused_collider_values_answer_false_with_one_log_line() {
    let mut sim = AppSim::boot(
        "globalThis.hero = engine.spawn('player', 100, 100);\n\
         function update(dt) {}",
    );
    for (snippet, needle) in [
        ("engine.collider(hero, 'hexagon', 4, 4)", "shape must be"),
        ("engine.collider(hero, 'box', 4)", "full width and height"),
        ("engine.collider(hero, 'box', 4, 0)", "positive finite"),
        ("engine.collider(hero, 'circle', -1)", "positive finite"),
        ("engine.collider(hero, 'none', 4, 4)", "takes no size"),
        ("engine.collider(0, 'box', 4, 4)", "0 is not an entity id"),
    ] {
        let accepted = sim
            .eval_script_f64(&format!("({snippet}) ? 1 : 0"))
            .unwrap_or_else(|error| panic!("{snippet}: {error}"));
        assert_eq!(accepted, 0.0, "{snippet} must answer false");
        let lines = sim.drain_script_log();
        assert_eq!(lines.len(), 1, "{snippet}: one log line, got {lines:?}");
        assert!(
            lines[0].starts_with("engine.collider: ") && lines[0].contains(needle),
            "{snippet}: {lines:?}"
        );
        assert!(
            sim.eval_script_f64("engine.overlaps().length")
                .expect("an empty world answers an empty list")
                == 0.0,
            "{snippet}: a refused value must not attach a collider"
        );
    }
    assert_eq!(
        sim.eval_script_f64("engine.collider(hero, 'none') ? 1 : 0")
            .expect("none answers a boolean"),
        1.0,
        "none on an entity without a collider is the idempotent unload"
    );
    assert_eq!(
        sim.eval_script_f64("engine.collider(hero, 'box', 20, 20) ? 1 : 0")
            .expect("a valid box answers a boolean"),
        1.0
    );
}

#[test]
fn spawn_sprite_and_collider_in_one_update_overlap_at_once() {
    let script = r#"
function update(dt) {
  if (globalThis.phase !== undefined) return;
  globalThis.phase = 1;
  const a = engine.spawn_sprite("assets/hero.png", "walk", 100, 100);
  const b = engine.spawn_sprite("assets/hero.png", "walk", 110, 100);
  globalThis.attached =
    (engine.collider(a, "box", 20, 20) ? 1 : 0) + (engine.collider(b, "box", 20, 20) ? 1 : 0);
  globalThis.pairs = engine.overlaps().length;
  globalThis.partners = engine.overlaps_with(a).length;
}
"#;
    let mut sim = AppSim::resume(sprite_world(), script);
    sim.tick(STEP);
    assert_eq!(sim.script_error_count(), 0, "{:?}", sim.last_script_error());
    assert_eq!(
        sim.eval_script_f64("attached")
            .expect("the globals are readable"),
        2.0
    );
    assert_eq!(
        sim.eval_script_f64("pairs")
            .expect("the globals are readable"),
        2.0,
        "one overlapping pair flattens to two ids in the same update"
    );
    assert_eq!(
        sim.eval_script_f64("partners")
            .expect("the globals are readable"),
        1.0
    );
}

#[test]
fn a_velocity_written_this_update_moves_the_next_tick_only() {
    let script = r#"
function update(dt) {
  if (globalThis.phase === undefined) {
    globalThis.phase = 1;
    const a = engine.spawn("player", 100, 100);
    const b = engine.spawn("player", 140, 100);
    engine.collider(a, "box", 20, 20);
    engine.collider(b, "box", 20, 20);
    engine.velocity([b], [-2400], [0]);
    globalThis.before = engine.overlaps().length;
  } else if (globalThis.after === undefined) {
    globalThis.after = engine.overlaps().length;
  }
}
"#;
    let mut sim = AppSim::boot_with_seed(script, 1);
    sim.tick(STEP);
    assert_eq!(
        sim.eval_script_f64("before")
            .expect("the globals are readable"),
        0.0,
        "the query in the update that wrote the velocity sees the old position"
    );
    sim.tick(STEP);
    assert_eq!(
        sim.eval_script_f64("after")
            .expect("the globals are readable"),
        2.0,
        "the next tick integrates the velocity before the query"
    );
}

#[test]
fn overlaps_flattens_pairs_and_overlaps_with_orders_partners() {
    let script = r#"
function update(dt) {
  if (globalThis.done !== undefined) return;
  globalThis.done = 1;
  const a = engine.spawn("player", 100, 100);
  const b = engine.spawn("player", 110, 100);
  const c = engine.spawn("player", 100, 110);
  engine.collider(a, "box", 20, 20);
  engine.collider(b, "box", 20, 20);
  engine.collider(c, "box", 20, 20);
  const flat = engine.overlaps();
  globalThis.shape_ok =
    flat.length === 6 && flat[0] === a && flat[1] === b &&
    flat[2] === a && flat[3] === c && flat[4] === b && flat[5] === c ? 1 : 0;
  const partners = engine.overlaps_with(b);
  globalThis.order_ok =
    partners.length === 2 && partners[0] === a && partners[1] === c ? 1 : 0;
  globalThis.empty_ok = engine.overlaps_with(0).length === 0 ? 1 : 0;
}
"#;
    let mut sim = AppSim::boot_with_seed(script, 1);
    sim.tick(STEP);
    assert_eq!(sim.script_error_count(), 0, "{:?}", sim.last_script_error());
    for (field, expected) in [("shape_ok", 1.0), ("order_ok", 1.0), ("empty_ok", 1.0)] {
        assert_eq!(
            sim.eval_script_f64(field)
                .expect("the globals are readable"),
            expected,
            "{field}"
        );
    }
}

#[test]
fn a_query_past_the_pair_cap_throws_english_and_counts_on_the_fuse() {
    let (world, _) = crowded_world(92);
    let mut sim = AppSim::resume(world, "function update(dt) { engine.overlaps(); }");
    let error = sim
        .eval_script("engine.overlaps()")
        .expect_err("92 mutually overlapping boxes exceed 4096 pairs");
    assert!(
        error.contains("engine.overlaps:") && error.contains("4096"),
        "{error}"
    );
    assert_eq!(
        sim.take_script_metrics().collision_queries,
        0,
        "a refused query is not an accepted call"
    );

    sim.tick(STEP);
    assert_eq!(
        sim.script_error_count(),
        1,
        "a throwing query counts toward the fuse like any script error"
    );
    let line = sim.last_script_error().expect("the throw is recorded");
    assert!(
        line.contains("engine.overlaps:") && line.contains("4096"),
        "{line}"
    );
}

#[test]
fn overlaps_with_past_the_partner_cap_throws_english() {
    let (world, first) = crowded_world(4098);
    let mut sim = AppSim::resume(world, "function update(dt) {}");
    let error = sim
        .eval_script(&format!("engine.overlaps_with({first})"))
        .expect_err("4097 partners exceed the 4096-partner cap");
    assert!(
        error.contains("engine.overlaps_with:") && error.contains("4096"),
        "{error}"
    );
}

#[test]
fn collision_meters_report_queries_tests_and_host_time() {
    let script = r#"
globalThis.a = 0;
function init() {
  a = engine.spawn("player", 100, 100);
  const b = engine.spawn("player", 110, 100);
  engine.collider(a, "box", 20, 20);
  engine.collider(b, "box", 20, 20);
}
function update(dt) {
  engine.overlaps();
  engine.overlaps_with(a);
}
"#;
    let mut sim = AppSim::boot(script);
    sim.tick(STEP);
    let clockless = sim.take_script_metrics();
    assert_eq!(clockless.collision_queries, 2, "one overlaps, one with");
    assert_eq!(
        clockless.collision_pair_tests, 2,
        "one pair in each accepted query"
    );
    assert_eq!(clockless.collision_ms, 0.0, "no clock, no wall time");

    let clock = Rc::new(Cell::new(0.0));
    let ticker = Rc::clone(&clock);
    sim.set_clock(Box::new(move || {
        ticker.set(ticker.get() + 0.5);
        ticker.get()
    }));
    sim.tick(STEP);
    let timed = sim.take_script_metrics();
    assert_eq!(timed.collision_queries, 2);
    assert!(
        timed.collision_ms > 0.0,
        "the host clock measured the queries: {timed:?}"
    );

    let quiet = sim.take_script_metrics();
    assert_eq!(quiet.collision_queries, 0, "taking resets the window");
    assert_eq!(quiet.collision_pair_tests, 0);
    assert_eq!(quiet.collision_ms, 0.0);
}

#[test]
fn collision_natives_charge_the_structural_step_budget_even_when_refused() {
    // Sixteen polls of 10k steps. Without the native charge a loop whose work
    // is one native call runs about 80k turns; with it the cut lands near 15k.
    const BUDGET: u64 = 160_000;
    const CEILING: f64 = 40_000.0;
    let rows: [(&str, &str); 5] = [
        (
            "collider",
            "const hero = engine.spawn('player', 10, 10);\n\
             function update(dt) { for (let i = 1; ; i++) { engine.collider(hero, 'box', 8, 8); globalThis.calls = i; } }",
        ),
        (
            "collider refused",
            "function update(dt) { for (let i = 1; ; i++) { engine.collider(-1, 'box', 8, 8); globalThis.calls = i; } }",
        ),
        (
            "overlaps",
            "function update(dt) { for (let i = 1; ; i++) { engine.overlaps(); globalThis.calls = i; } }",
        ),
        (
            "overlaps refused",
            // A box past the per-row cell cap refuses the whole query in the
            // broad phase; the throw is caught so the loop keeps going.
            "const oops = engine.spawn('player', 100, 100);\n\
             engine.collider(oops, 'box', 20000, 20000);\n\
             function update(dt) { for (let i = 1; ; i++) { try { engine.overlaps(); } catch (e) {} globalThis.calls = i; } }",
        ),
        (
            "overlaps_with",
            "function update(dt) { for (let i = 1; ; i++) { engine.overlaps_with(-1); globalThis.calls = i; } }",
        ),
    ];
    for (name, source) in rows {
        let mut sim = AppSim::boot_with_seed(source, 1);
        sim.set_script_step_budget(BUDGET);
        sim.tick(STEP);
        assert!(
            sim.fuse_tripped(),
            "{name}: the cut must fuse, last error: {:?}",
            sim.last_script_error()
        );
        let line = sim.last_script_error().expect("the cut is reported in red");
        assert!(line.contains("step budget"), "{name}: {line}");
        let calls = sim.eval_script_f64("globalThis.calls").unwrap();
        assert!(calls > 0.0, "{name}: the loop must have run");
        assert!(
            calls < CEILING,
            "{name}: {calls} native calls before the cut, the charge is missing"
        );
    }
}
