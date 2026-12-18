//! `engine.state.extend`, `engine.node`, `engine.exists` and the data-plane
//! `engine.user.raw` / `engine.user.find` through the real QuickJS binding:
//! views that share one table, atomic refusal, declaration-free reads, ordered
//! search, liveness answers and watchdog charges by entry count.

use std::collections::BTreeMap;

use colina_binding::{AppSim, STEP};
use colina_engine::{EngineWorld, OrderSerial, StateValue, UserFields, UserValue};

fn spawn_user(
    world: &mut EngineWorld,
    serial: Option<u64>,
    schema: &str,
    field: &str,
    value: UserValue,
) -> i64 {
    let entity = world
        .world_mut()
        .spawn(UserFields {
            entries: BTreeMap::from([(schema.into(), BTreeMap::from([(field.into(), value)]))]),
        })
        .id();
    if let Some(serial) = serial {
        world
            .world_mut()
            .entity_mut(entity)
            .insert(OrderSerial(serial));
    }
    entity.to_bits() as i64
}

fn world_calls(world: EngineWorld, script: &str, budget: u64) -> f64 {
    let mut sim = AppSim::resume(world, script);
    assert_eq!(
        sim.script_error_count(),
        0,
        "the setup must not throw: {:?}",
        sim.last_script_error()
    );
    sim.set_script_step_budget(budget);
    sim.tick(STEP);
    assert!(
        sim.fuse_tripped(),
        "the cut must fuse, last error: {:?}",
        sim.last_script_error()
    );
    let line = sim.last_script_error().expect("the cut is reported in red");
    assert!(line.contains("step budget"), "{line}");
    sim.eval_script_f64("globalThis.calls").unwrap()
}

#[test]
fn extend_keeps_values_and_old_and_new_views_read_the_same_table() {
    let mut sim = AppSim::boot(
        "globalThis.S = engine.state.declare({ gold: 0, title: 'run' });\n\
         S.gold = 5;\n\
         globalThis.T = engine.state.extend({ gold: 99, title: 'other', fresh: 3, flag: false });",
    );
    assert_eq!(sim.script_error_count(), 0, "{:?}", sim.last_script_error());
    for expression in [
        "S.gold === 5 && T.gold === 5",
        "S.title === 'run' && T.title === 'run'",
        "T.fresh === 3 && T.flag === false",
    ] {
        assert_eq!(
            sim.eval_script_f64(&format!("({expression}) ? 1 : 0"))
                .expect("the expression evaluates"),
            1.0,
            "{expression}"
        );
    }
    sim.eval_script("S.gold = 7; T.title = 'arena';")
        .expect("writes through both views succeed");
    assert_eq!(
        sim.eval_script_f64("(T.gold === 7 && S.title === 'arena') ? 1 : 0")
            .expect("both views see the writes"),
        1.0,
        "old and new views read and write the same underlying values"
    );

    sim.eval_script("globalThis.U = engine.state.extend({ fresh: 0, extra: 'x' });")
        .expect("a second extension succeeds");
    assert_eq!(
        sim.eval_script_f64(
            "(U.gold === 7 && U.title === 'arena' && U.fresh === 3 && U.extra === 'x') ? 1 : 0"
        )
        .expect("the new view reads every field"),
        1.0,
        "a later extension keeps the values of all existing fields"
    );
}

#[test]
fn a_kind_mismatch_refuses_the_whole_extension_and_leaves_the_table_alone() {
    let mut sim = AppSim::boot(
        "globalThis.S = engine.state.declare({ gold: 0, title: 'run' });\n\
         S.gold = 5;",
    );
    let before = sim
        .engine
        .borrow()
        .script_state()
        .expect("the world has script state")
        .clone();
    let error = sim
        .eval_script("engine.state.extend({ fresh: 1, gold: 'text' })")
        .expect_err("a kind change must refuse the extension");
    assert!(
        error.contains("'gold' is declared as number, not string"),
        "{error}"
    );
    let after = sim
        .engine
        .borrow()
        .script_state()
        .expect("the world has script state")
        .clone();
    assert_eq!(after, before, "a refused extension changes nothing");
    assert_eq!(after.len(), 2);
    assert!(after.get("fresh").is_none());
    assert_eq!(after.read("gold"), Ok(&StateValue::Number(5.0)));

    sim.eval_script("globalThis.T = engine.state.extend({ fresh: 2 });")
        .expect("a compatible extension still works");
    assert_eq!(
        sim.eval_script_f64("(S.gold === 5 && T.gold === 5 && T.fresh === 2) ? 1 : 0")
            .expect("the valid extension reads old and new values"),
        1.0
    );
}

#[test]
fn extend_caps_the_table_at_256_fields_atomically() {
    let mut sim = AppSim::boot(
        "const many = {};\n\
         for (let i = 0; i < 255; i++) many['f' + i] = 0;\n\
         globalThis.S = engine.state.declare(many);\n\
         globalThis.T = engine.state.extend({ last: 5 });",
    );
    assert_eq!(sim.script_error_count(), 0, "{:?}", sim.last_script_error());
    let before = sim
        .engine
        .borrow()
        .script_state()
        .expect("the world has script state")
        .clone();
    assert_eq!(before.len(), 256, "255 declared plus one extended field");

    let error = sim
        .eval_script("engine.state.extend({ overflow: 1 })")
        .expect_err("a field past the bound must be refused");
    assert!(
        error.contains("257 fields") && error.contains("limit 256"),
        "{error}"
    );
    let after = sim
        .engine
        .borrow()
        .script_state()
        .expect("the world has script state")
        .clone();
    assert_eq!(after, before, "the refused extension is atomic");
    assert_eq!(after.len(), 256);
    assert!(after.get("overflow").is_none());
    assert_eq!(
        sim.eval_script_f64("T.last")
            .expect("the extended field reads"),
        5.0
    );

    sim.eval_script("globalThis.U = engine.state.extend({ last: 0, f0: 9 });")
        .expect("extending only existing fields fits at the limit");
    assert_eq!(
        sim.eval_script_f64("(U.last === 5 && U.f0 === 0 && T.last === 5) ? 1 : 0")
            .expect("existing values survive"),
        1.0,
        "existing field defaults do not overwrite current values"
    );
    assert_eq!(
        sim.engine
            .borrow()
            .script_state()
            .expect("the world has script state")
            .len(),
        256,
        "redeclaring existing fields does not grow the table"
    );
}

#[test]
fn user_raw_reads_stored_blocks_without_a_declaration() {
    let mut world = EngineWorld::new();
    let raw = world
        .world_mut()
        .spawn(UserFields {
            entries: BTreeMap::from([(
                "hero".into(),
                BTreeMap::from([
                    ("score".into(), UserValue::Number(7.0)),
                    ("alive".into(), UserValue::Bool(true)),
                    ("tag".into(), UserValue::String("run".into())),
                ]),
            )]),
        })
        .id();
    let raw_id = raw.to_bits() as i64;
    let mut sim = AppSim::resume(
        world,
        &format!(
            "globalThis.id = {raw_id};\n\
             function update(dt) {{}}"
        ),
    );
    assert_eq!(
        sim.eval_script_f64(
            "(() => { const r = engine.user.raw(id, 'hero'); \
             return r && r.score === 7 && r.alive === true && r.tag === 'run' && \
               Object.keys(r).length === 3 ? 1 : 0; })()"
        )
        .expect("raw returns an object"),
        1.0,
        "the stored data block reads without a declaration"
    );
    assert_eq!(
        sim.eval_script_f64("engine.user.raw(id, 'hero').score")
            .expect("the raw field reads as a number"),
        7.0
    );
    assert_eq!(
        sim.eval_script_f64("engine.user.get(id, 'hero', 'score') === null ? 1 : 0")
            .expect("get answers null on an undeclared schema"),
        1.0,
        "the typed read still requires a declaration"
    );
    assert_eq!(
        sim.eval_script_f64("engine.user.raw(id, 'missing') === null ? 1 : 0")
            .expect("missing schema answers null"),
        1.0
    );
    assert_eq!(
        sim.eval_script_f64("engine.user.raw(0, 'hero') === null ? 1 : 0")
            .expect("a bogus id answers null"),
        1.0
    );

    sim.eval_script("engine.user.declare('hero', { score: 'text' });")
        .expect("a conflicting declaration installs");
    assert_eq!(
        sim.eval_script_f64("engine.user.raw(id, 'hero').score")
            .expect("raw still reads the stored block"),
        7.0,
        "raw ignores the declared field kind"
    );

    sim.engine.borrow_mut().kill(raw_id);
    assert_eq!(
        sim.eval_script_f64("engine.user.raw(id, 'hero') === null ? 1 : 0")
            .expect("a dead entity answers null"),
        1.0
    );
}

#[test]
fn user_find_orders_by_serial_then_bits_and_matches_each_value_kind() {
    let mut world = EngineWorld::new();
    let late = spawn_user(&mut world, Some(9), "hero", "score", UserValue::Number(7.0));
    let tie_first = spawn_user(&mut world, Some(2), "hero", "score", UserValue::Number(7.0));
    let tie_second = spawn_user(&mut world, Some(2), "hero", "score", UserValue::Number(7.0));
    let no_serial = spawn_user(&mut world, None, "hero", "score", UserValue::Number(7.0));
    let _other_value = spawn_user(&mut world, Some(1), "hero", "score", UserValue::Number(8.0));
    let _other_field = spawn_user(&mut world, Some(2), "hero", "hp", UserValue::Number(7.0));
    let _other_schema = spawn_user(&mut world, Some(3), "loot", "score", UserValue::Number(7.0));
    let ready = spawn_user(&mut world, Some(4), "hero", "ready", UserValue::Bool(true));
    let tag = spawn_user(
        &mut world,
        Some(5),
        "hero",
        "tag",
        UserValue::String("run".into()),
    );
    let mut tied = [tie_first, tie_second];
    tied.sort_unstable();
    let expected = [tied[0], tied[1], late, no_serial];

    let mut sim = AppSim::resume(world, "function update(dt) {}");
    let expression = format!(
        "(() => {{ const r = engine.user.find('hero', 'score', 7); \
         return r.length === 4 && r[0] === {} && r[1] === {} && r[2] === {} && r[3] === {} ? 1 : 0; }})()",
        expected[0], expected[1], expected[2], expected[3]
    );
    assert_eq!(
        sim.eval_script_f64(&expression).expect("find runs"),
        1.0,
        "find orders by serial then entity bits, with missing serials last"
    );
    assert_eq!(
        sim.eval_script_f64(&format!(
            "(() => {{ const r = engine.user.find('hero', 'ready', true); \
             return r.length === 1 && r[0] === {ready} ? 1 : 0; }})()"
        ))
        .expect("boolean find runs"),
        1.0
    );
    assert_eq!(
        sim.eval_script_f64(&format!(
            "(() => {{ const r = engine.user.find('hero', 'tag', 'run'); \
             return r.length === 1 && r[0] === {tag} ? 1 : 0; }})()"
        ))
        .expect("string find runs"),
        1.0
    );
    for expression in [
        "engine.user.find('hero', 'score', 7.5).length === 0",
        "engine.user.find('hero', 'missing', 7).length === 0",
        "engine.user.find('missing', 'score', 7).length === 0",
        "engine.user.find('hero', 'ready', false).length === 0",
    ] {
        assert_eq!(
            sim.eval_script_f64(&format!("({expression}) ? 1 : 0"))
                .expect("the miss expression runs"),
            1.0,
            "{expression}"
        );
    }

    let _ = sim.take_script_metrics();
    sim.eval_script_f64("engine.user.find('hero', 'score', 7).length")
        .expect("one find read");
    assert_eq!(
        sim.take_script_metrics().entity_calls,
        1,
        "one find is one entity call regardless of the match count"
    );
}

#[test]
fn node_and_exists_answer_positions_and_liveness() {
    let mut world = EngineWorld::new();
    let hero = world.spawn_player(12.5, -4.0);
    let monster = world.spawn_monster(3.0, 8.0);
    let dead = world.spawn_monster(1.0, 1.0);
    let dead_id = dead.to_bits() as i64;
    world.kill(dead_id);
    let bare = world.world_mut().spawn_empty().id();
    let mut sim = AppSim::resume(
        world,
        &format!(
            "globalThis.hero = {};\n\
             globalThis.monster = {};\n\
             globalThis.dead = {dead_id};\n\
             globalThis.bare = {};\n\
             function update(dt) {{}}",
            hero.to_bits() as i64,
            monster.to_bits() as i64,
            bare.to_bits() as i64,
        ),
    );
    assert_eq!(
        sim.eval_script_f64("engine.node(hero).x === 12.5 && engine.node(hero).y === -4 ? 1 : 0")
            .expect("node answers"),
        1.0
    );
    assert_eq!(
        sim.eval_script_f64("engine.node(monster).x === 3 && engine.node(monster).y === 8 ? 1 : 0")
            .expect("node answers"),
        1.0
    );
    for expression in [
        "engine.node(dead).x === 0 && engine.node(dead).y === 0",
        "engine.node(bare).x === 0 && engine.node(bare).y === 0",
        "engine.node(0).x === 0 && engine.node(0).y === 0",
        "Object.keys(engine.node(dead)).length === 2",
    ] {
        assert_eq!(
            sim.eval_script_f64(&format!("({expression}) ? 1 : 0"))
                .expect("the zero answer runs"),
            1.0,
            "{expression}"
        );
    }
    assert_eq!(
        sim.eval_script_f64(
            "(() => { const r = engine.exists([hero, dead, 0, bare, monster, -1]); \
             const expected = [true, false, false, true, true, false]; \
             return r.length === expected.length && expected.every((flag, i) => r[i] === flag) ? 1 : 0; })()"
        )
        .expect("exists answers per id"),
        1.0,
        "exists follows liveness and rejects invalid ids as false"
    );
    assert_eq!(
        sim.eval_script_f64("engine.exists([]).length === 0 ? 1 : 0")
            .expect("an empty batch runs"),
        1.0
    );

    let _ = sim.take_script_metrics();
    sim.eval_script_f64("engine.node(hero).x")
        .expect("one node read");
    assert_eq!(
        sim.take_script_metrics().entity_calls,
        1,
        "one node read is one entity call"
    );
    sim.eval_script_f64("engine.exists([hero, monster]) ? 1 : 0")
        .expect("one exists read");
    assert_eq!(
        sim.take_script_metrics().entity_calls,
        1,
        "exists is one entity call per batch, not per id"
    );
}

#[test]
fn wrong_argument_types_throw_english_errors() {
    let mut sim = AppSim::boot(
        "globalThis.hero = engine.spawn('player', 0, 0);\n\
         engine.user.declare('hero', { score: 0 });\n\
         engine.state.declare({ gold: 0 });\n\
         function update(dt) {}",
    );
    let cases: [(&str, &str); 17] = [
        (
            "engine.state.extend('x')",
            "engine.state.extend: defaults must be an object",
        ),
        (
            "engine.state.extend(null)",
            "engine.state.extend: defaults must be an object",
        ),
        (
            "engine.state.extend([1])",
            "engine.state.extend: defaults must be an object",
        ),
        (
            "engine.state.extend({ fresh: {} })",
            "engine.state.extend: 'fresh' must default to a finite number, a boolean or a string, got object",
        ),
        (
            "engine.state.extend({ fresh: 0 / 0 })",
            "engine.state.extend: 'fresh' must default to a finite number, a boolean or a string",
        ),
        (
            "engine.user.raw('1', 'hero')",
            "engine.user.raw: id must be a number",
        ),
        (
            "engine.user.raw(hero + 0.5, 'hero')",
            "engine.user.raw: id must be an integer",
        ),
        (
            "engine.user.raw(hero, 7)",
            "engine.user.raw: schema must be a string",
        ),
        (
            "engine.user.find(7, 'score', 1)",
            "engine.user.find: schema must be a string",
        ),
        (
            "engine.user.find('hero', 7, 1)",
            "engine.user.find: field must be a string",
        ),
        (
            "engine.user.find('hero', 'score', {})",
            "engine.user.find: value must be a number, a boolean or a string, got object",
        ),
        (
            "engine.user.find('hero', 'score', null)",
            "engine.user.find: value must be a number, a boolean or a string, got null",
        ),
        (
            "engine.user.find('hero', 'score', [1])",
            "engine.user.find: value must be a number, a boolean or a string, got array",
        ),
        (
            "engine.node('1')",
            "engine.node: id must be a number",
        ),
        (
            "engine.node(hero + 0.5)",
            "engine.node: id must be an integer",
        ),
        (
            "engine.exists('x')",
            "engine.exists: ids must be an array",
        ),
        (
            "engine.exists([1, '2'])",
            "engine.exists: ids must be an array of numbers",
        ),
    ];
    for (snippet, needle) in cases {
        let error = sim.eval_script(snippet).expect_err(snippet);
        assert!(error.contains(needle), "{snippet}: {error}");
    }
    assert_eq!(
        sim.script_error_count(),
        0,
        "REPL type errors must not count toward the fuse"
    );
    assert_eq!(
        sim.take_script_metrics().entity_calls,
        0,
        "type throws must not reach the engine call counter"
    );
}

#[test]
fn exists_and_user_find_charge_steps_by_entry_count() {
    // Sixteen polls of 10k interpreter steps. The base charge and the loop
    // overhead cancel between counts, so the increment is what grows by ids.
    const BUDGET: u64 = 1_000_000;
    let exists_source = |count: usize| {
        format!(
            "const ids = [];\n\
             for (let i = 0; i < {count}; i++) ids.push(engine.spawn('monster', i, 0));\n\
             function update(dt) {{ for (let i = 1; ; i++) {{ engine.exists(ids); globalThis.calls = i; }} }}"
        )
    };
    let base = world_calls(EngineWorld::new(), &exists_source(0), BUDGET);
    let calls16 = world_calls(EngineWorld::new(), &exists_source(16), BUDGET);
    let calls128 = world_calls(EngineWorld::new(), &exists_source(128), BUDGET);
    let inc16 = BUDGET as f64 / calls16 - BUDGET as f64 / base;
    let inc128 = BUDGET as f64 / calls128 - BUDGET as f64 / base;
    let ratio = inc16 / inc128;
    assert!(
        (0.08..0.20).contains(&ratio),
        "exists 16/128 charge ratio {ratio} (inc16 {inc16}, inc128 {inc128})"
    );

    let find_source = |count: usize| {
        format!(
            "engine.user.declare('hero', {{ score: 0 }});\n\
             for (let i = 0; i < {count}; i++) {{\n\
               const id = engine.spawn('monster', i, 0);\n\
               engine.user.attach(id, 'hero', {{ score: 7 }});\n\
             }}\n\
             function update(dt) {{ for (let i = 1; ; i++) {{ engine.user.find('hero', 'score', 7); globalThis.calls = i; }} }}"
        )
    };
    let base = world_calls(EngineWorld::new(), &find_source(0), BUDGET);
    let calls16 = world_calls(EngineWorld::new(), &find_source(16), BUDGET);
    let calls128 = world_calls(EngineWorld::new(), &find_source(128), BUDGET);
    let inc16 = BUDGET as f64 / calls16 - BUDGET as f64 / base;
    let inc128 = BUDGET as f64 / calls128 - BUDGET as f64 / base;
    let ratio = inc16 / inc128;
    assert!(
        (0.08..0.20).contains(&ratio),
        "user.find 16/128 charge ratio {ratio} (inc16 {inc16}, inc128 {inc128})"
    );
}
