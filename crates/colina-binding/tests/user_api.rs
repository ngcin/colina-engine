//! Per-entity user component surface through the real QuickJS binding:
//! argument types are English throws, refused values answer `false` with one
//! `engine.user:` log line, values written and read in one tick are visible at
//! once, a dead entity reads as `null`, detach is idempotent, and every native
//! call (refused included) is charged against the watchdog budget.

use colina_binding::{AppSim, STEP};

/// A live player id in a world with one declared schema. Declarations are a
/// script-level act, so they sit at the top level like a real boot script.
const HERO: &str = "globalThis.hero = engine.spawn('player', 100, 100);\n\
                    engine.user.declare('hero', { score: 0, alive: true, tag: 'a' });\n\
                    function update(dt) {}";

fn hero_sim() -> AppSim {
    AppSim::boot(HERO)
}

#[test]
fn wrong_argument_types_throw_english_errors() {
    let mut sim = hero_sim();
    for (snippet, needle) in [
        (
            "engine.user.declare(7, { score: 0 })",
            "engine.user.declare: name must be a string",
        ),
        (
            "engine.user.declare('s', 7)",
            "engine.user.declare: defaults must be an object",
        ),
        (
            "engine.user.declare('s', [1])",
            "engine.user.declare: defaults must be an object",
        ),
        (
            "engine.user.declare('s', { score: {} })",
            "engine.user.declare: 'score' must be a number, a boolean or a string, got object",
        ),
        (
            "engine.user.attach('1', 'hero')",
            "engine.user.attach: id must be a number",
        ),
        (
            // A fraction would truncate onto another entity's bits.
            "engine.user.attach(1.5, 'hero')",
            "engine.user.attach: id must be an integer",
        ),
        (
            "engine.user.attach(hero, 7)",
            "engine.user.attach: name must be a string",
        ),
        (
            "engine.user.attach(hero, 'hero', [1])",
            "engine.user.attach: values must be an object",
        ),
        (
            "engine.user.attach(hero, 'hero', { score: {} })",
            "engine.user.attach: 'score' must be a number, a boolean or a string, got object",
        ),
        (
            "engine.user.detach('1', 'hero')",
            "engine.user.detach: id must be a number",
        ),
        (
            "engine.user.has(hero, 7)",
            "engine.user.has: name must be a string",
        ),
        (
            "engine.user.get(hero, 'hero', 7)",
            "engine.user.get: field must be a string",
        ),
        (
            "engine.user.set(hero, 'hero', 7, 1)",
            "engine.user.set: field must be a string",
        ),
        (
            "engine.user.set(hero, 'hero', 'score', {})",
            "engine.user.set: value must be a number, a boolean or a string, got object",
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
fn refused_values_answer_false_with_one_log_line() {
    let mut sim = hero_sim();
    for (snippet, needle) in [
        ("engine.user.attach(0, 'hero')", "0 is not an entity id"),
        ("engine.user.attach(hero, 'missing')", "is not declared"),
        (
            "engine.user.attach(hero, 'hero', { score: 'high' })",
            "declared as number, not string",
        ),
        (
            "engine.user.set(hero, 'hero', 'score', 'high')",
            "declared as number, not string",
        ),
        (
            "engine.user.set(hero, 'hero', 'score', Infinity)",
            "must be a finite number",
        ),
        (
            "engine.user.set(hero, 'hero', 'tag', 'x'.repeat(2000))",
            "limit 1024",
        ),
        (
            "engine.user.set(0, 'hero', 'score', 1)",
            "0 is not an entity id",
        ),
    ] {
        let accepted = sim
            .eval_script_f64(&format!("({snippet}) ? 1 : 0"))
            .unwrap_or_else(|error| panic!("{snippet}: {error}"));
        assert_eq!(accepted, 0.0, "{snippet} must answer false");
        let lines = sim.drain_script_log();
        assert_eq!(lines.len(), 1, "{snippet}: one log line, got {lines:?}");
        assert!(
            lines[0].starts_with("engine.user: ") && lines[0].contains(needle),
            "{snippet}: {lines:?}"
        );
    }
}

#[test]
fn attach_get_and_set_are_visible_in_the_same_tick() {
    let mut sim = hero_sim();
    assert_eq!(
        sim.eval_script_f64("engine.user.attach(hero, 'hero') ? 1 : 0")
            .expect("attach answers a boolean"),
        1.0
    );
    assert_eq!(
        sim.eval_script_f64("engine.user.get(hero, 'hero', 'score')")
            .expect("a declared default is readable"),
        0.0,
        "a fresh attach starts from the declared defaults"
    );
    assert_eq!(
        sim.eval_script_f64(
            "engine.user.set(hero, 'hero', 'score', 7) && \
             engine.user.set(hero, 'hero', 'alive', false) && \
             engine.user.set(hero, 'hero', 'tag', 'b') ? 1 : 0"
        )
        .expect("valid writes answer true"),
        1.0
    );
    for (expression, expected) in [
        ("engine.user.get(hero, 'hero', 'score')", 7.0),
        (
            "engine.user.get(hero, 'hero', 'alive') === false ? 1 : 0",
            1.0,
        ),
        (
            "typeof engine.user.get(hero, 'hero', 'tag') === 'string' && \
             engine.user.get(hero, 'hero', 'tag') === 'b' ? 1 : 0",
            1.0,
        ),
    ] {
        assert_eq!(
            sim.eval_script_f64(expression)
                .unwrap_or_else(|error| panic!("{expression}: {error}")),
            expected,
            "{expression}"
        );
    }
    assert_eq!(
        sim.eval_script_f64("engine.user.has(hero, 'hero') ? 1 : 0")
            .expect("has answers a boolean"),
        1.0
    );
    // A second attach without values keeps the written values.
    assert_eq!(
        sim.eval_script_f64(
            "engine.user.attach(hero, 'hero') ? engine.user.get(hero, 'hero', 'score') : -1"
        )
        .expect("attach answers a boolean"),
        7.0,
        "attach on an attached schema keeps its values"
    );
    // Values merge: only the named field changes.
    assert_eq!(
        sim.eval_script_f64("engine.user.attach(hero, 'hero', { score: 5 }) ? 1 : 0")
            .expect("a values object merges"),
        1.0
    );
    assert_eq!(
        sim.eval_script_f64("engine.user.get(hero, 'hero', 'score')")
            .expect("the merge is visible at once"),
        5.0
    );
    assert_eq!(
        sim.eval_script_f64("engine.user.get(hero, 'hero', 'tag') === 'b' ? 1 : 0")
            .expect("the other fields are untouched"),
        1.0
    );
}

#[test]
fn a_killed_entity_reads_as_null_and_detach_is_idempotent() {
    let mut sim = hero_sim();
    sim.eval_script(
        "engine.user.attach(hero, 'hero', { score: 9 });\n\
         engine.user.detach(hero, 'hero');",
    )
    .expect("attach and detach must not throw");
    assert_eq!(
        sim.eval_script_f64("engine.user.has(hero, 'hero') ? 1 : 0")
            .expect("has answers a boolean"),
        0.0
    );
    assert_eq!(
        sim.eval_script_f64("engine.user.get(hero, 'hero', 'score') === null ? 1 : 0")
            .expect("an unreadable field is null"),
        1.0
    );
    assert_eq!(
        sim.eval_script_f64("engine.user.detach(hero, 'hero') ? 1 : 0")
            .expect("a second detach answers a boolean"),
        1.0,
        "detach on an entity without the schema is an idempotent unload"
    );
    sim.eval_script(
        "engine.user.attach(hero, 'hero', { score: 3 });\n\
         engine.kill(hero);",
    )
    .expect("kill must not throw");
    assert_eq!(
        sim.eval_script_f64("engine.user.get(hero, 'hero', 'score') === null ? 1 : 0")
            .expect("a dead entity answers null"),
        1.0
    );
    assert_eq!(
        sim.eval_script_f64("engine.user.has(hero, 'hero') ? 1 : 0")
            .expect("has on a dead entity answers false"),
        0.0
    );
}

#[test]
fn user_natives_charge_the_structural_step_budget_even_when_refused() {
    // Sixteen polls of 10k steps. Without the native charge a loop whose work
    // is one native call runs about 80k turns; with it the cut lands near 15k.
    const BUDGET: u64 = 160_000;
    const CEILING: f64 = 40_000.0;
    const SETUP: &str = "const hero = engine.spawn('player', 10, 10);\n\
                         engine.user.declare('hero', { score: 0 });\n";
    let rows: [(&str, &str); 9] = [
        ("declare", "engine.user.declare('hero', { score: 0 })"),
        ("declare refused", "engine.user.declare('', { score: 0 })"),
        ("attach", "engine.user.attach(hero, 'hero')"),
        ("attach refused", "engine.user.attach(0, 'hero')"),
        ("detach refused", "engine.user.detach(0, 'hero')"),
        ("has", "engine.user.has(hero, 'hero')"),
        ("get", "engine.user.get(hero, 'hero', 'score')"),
        ("set", "engine.user.set(hero, 'hero', 'score', 1)"),
        ("set refused", "engine.user.set(0, 'hero', 'score', 1)"),
    ];
    for (name, call) in rows {
        let source = format!(
            "{SETUP}function update(dt) {{ for (let i = 1; ; i++) {{ {call}; globalThis.calls = i; }} }}"
        );
        let mut sim = AppSim::boot_with_seed(&source, 1);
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
