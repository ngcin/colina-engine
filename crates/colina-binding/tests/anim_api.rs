//! `engine.anim.*` through the real QuickJS binding: the first frame shows on
//! the tick of `play`, pause and resume hold and continue, an `once` clip
//! reports its end, a bound set answers its segment names, and a wrong id or
//! key is an answer, never a throw.

use colina_binding::{AppSim, STEP};
use colina_engine::{
    AnimSetDef, AnimSetTable, AssetGuid, ClipDef, ClipTable, EngineWorld, LoopMode, TextureBinding,
    TextureSlots,
};

const SHEET: u128 = 0x000A_11CE;
const WALK: u128 = 0x000A_11CE_0002;
const HIT: u128 = 0x000A_11CE_0003;
/// The set that names both clips, as `anims/hero.ani`.
const SET: u128 = 0x000A_11CE_0004;
/// The renderer slot the sheet holds in this fixture.
const SLOT: u32 = 7;

fn guid(value: u128) -> AssetGuid {
    AssetGuid::from_u128(value)
}

/// An empty world with two clips and the set that names them loaded, and its
/// sheet bound to a slot: what a host hands a play session.
fn world() -> EngineWorld {
    let sheet = guid(SHEET);
    let mut world = EngineWorld::new();
    let mut table = ClipTable::new();
    table.insert(
        guid(WALK),
        "anims/hero-walk.clip",
        ClipDef {
            sheet,
            frames: (0..6).collect(),
            fps: 8,
            r#loop: LoopMode::Loop,
        },
    );
    table.insert(
        guid(HIT),
        "anims/hero-hit.clip",
        ClipDef {
            sheet,
            frames: (6..10).collect(),
            fps: 60,
            r#loop: LoopMode::Once,
        },
    );
    world.world_mut().insert_resource(table);
    let mut sets = AnimSetTable::new();
    sets.insert(
        guid(SET),
        "anims/hero.ani",
        AnimSetDef {
            segments: vec![
                ("walk".to_owned(), guid(WALK)),
                ("hit".to_owned(), guid(HIT)),
            ],
        },
    );
    world.world_mut().insert_resource(sets);
    let mut slots = TextureSlots::new();
    slots.set_binding(
        sheet,
        TextureBinding::with_regions(
            SLOT,
            (0..10)
                .map(|region| [region as f32 / 10.0, 0.0, (region + 1) as f32 / 10.0, 1.0])
                .collect(),
        ),
    );
    world.world_mut().insert_resource(slots);
    world
}

/// The columns of the one sprite of the fixture: `(renderer slot, uv)`.
fn columns_of(sim: &mut AppSim) -> (u32, [f32; 4]) {
    sim.with_sprite_columns(|cols| (cols.texture[0], cols.uv[0]))
}

fn number(sim: &mut AppSim, expression: &str) -> f64 {
    sim.eval_script_f64(expression)
        .unwrap_or_else(|error| panic!("{expression}: {error}"))
}

fn tick(sim: &mut AppSim) {
    sim.tick(STEP);
    assert_eq!(sim.script_error_count(), 0, "{:?}", sim.last_script_error());
}

#[test]
fn play_shows_the_first_frame_at_once_and_the_frames_follow_the_clip() {
    const SCRIPT: &str = r#"
globalThis.buddy = engine.spawn("monster", 400, 300);
function update(dt) {
    if (engine.tick() === 1) {
        globalThis.played = engine.anim.play(buddy, "anims/hero-walk.clip");
    }
}
"#;
    let mut sim = AppSim::resume(world(), SCRIPT);
    sim.refresh_columns();
    assert_eq!(
        columns_of(&mut sim),
        (0, [0.0, 0.0, 1.0, 1.0]),
        "a sprite without a binding draws the whole default texture"
    );

    tick(&mut sim);
    assert_eq!(number(&mut sim, "played ? 1 : 0"), 1.0);
    assert_eq!(
        number(&mut sim, "engine.anim.frame(buddy)"),
        0.0,
        "the phase is still zero on the tick of the call"
    );
    assert!(
        !sim.engine.borrow().bindings_dirty(),
        "the columns were read again after the script ran"
    );
    assert_eq!(
        columns_of(&mut sim),
        (SLOT, [0.0, 0.0, 0.1, 1.0]),
        "the first frame is in the columns on the tick of the call"
    );

    // One lap, read by the script after each tick's engine step. The phase is
    // zero on the tick of the call and grows from the next tick on, so the
    // first frame lasts eight ticks here and the others seven or eight.
    let mut frames = Vec::new();
    for _ in 0..45 {
        tick(&mut sim);
        frames.push(number(&mut sim, "engine.anim.frame(buddy)") as usize);
    }
    assert_eq!(
        frames,
        [
            0, 0, 0, 0, 0, 0, 0, // ticks 2-8; tick 1 read 0 too
            1, 1, 1, 1, 1, 1, 1, // ticks 9-15
            2, 2, 2, 2, 2, 2, 2, 2, // ticks 16-23
            3, 3, 3, 3, 3, 3, 3, // ticks 24-30
            4, 4, 4, 4, 4, 4, 4, 4, // ticks 31-38
            5, 5, 5, 5, 5, 5, 5, // ticks 39-45
            0, // tick 46: the lap starts over
        ],
        "8 fps at 60 ticks a second walks six frames in 45 ticks"
    );
    assert_eq!(columns_of(&mut sim), (SLOT, [0.0, 0.0, 0.1, 1.0]));
}

#[test]
fn pause_holds_the_frame_and_an_once_clip_reports_its_end() {
    const SCRIPT: &str = r#"
globalThis.buddy = engine.spawn("monster", 400, 300);
globalThis.rows = 1;
globalThis.last = 0;
function update(dt) {
    const t = engine.tick();
    if (t === 1) engine.anim.play(buddy, "anims/hero-hit.clip");
    if (t === 2) globalThis.paused = engine.anim.pause(buddy);
    if (t === 4) globalThis.resumed = engine.anim.resume(buddy);
    // one digit per tick: frame * 2 + finished
    last = engine.anim.frame(buddy) * 2 + (engine.anim.finished(buddy) ? 1 : 0);
    if (t <= 9) rows = rows * 10 + last;
}
"#;
    let mut sim = AppSim::resume(world(), SCRIPT);
    for _ in 0..9 {
        tick(&mut sim);
    }
    assert_eq!(number(&mut sim, "paused ? 1 : 0"), 1.0);
    assert_eq!(number(&mut sim, "resumed ? 1 : 0"), 1.0);
    assert_eq!(
        number(&mut sim, "rows"),
        1_022_246_777.0,
        "tick 1 plays frame 0; 2 advances; 3 and 4 hold; 5 and 6 advance; 7 ends; 8 and 9 hold"
    );
    for _ in 0..20 {
        tick(&mut sim);
    }
    assert_eq!(
        number(&mut sim, "last"),
        7.0,
        "an ended clip stays on its last frame and keeps reporting finished"
    );
}

#[test]
fn a_wrong_id_or_key_answers_false_and_never_throws() {
    const SCRIPT: &str = r#"
globalThis.buddy = engine.spawn("monster", 400, 300);
globalThis.answers = [];
function update(dt) {
    if (engine.tick() !== 1) return;
    answers.push(engine.anim.play(buddy, "anims/none.clip"));
    answers.push(engine.anim.play(0, "anims/hero-walk.clip"));
    answers.push(engine.anim.pause(-1));
    answers.push(engine.anim.frame(0));
    answers.push(engine.anim.finished(1.5));
    // shapes the shim refuses before they reach the engine
    answers.push(engine.anim.play("x", 5));
    answers.push(engine.anim.play(1.5, "anims/hero-walk.clip"));
    answers.push(engine.anim.pause());
    answers.push(engine.anim.frame(null));
    answers.push(engine.anim.resume(undefined));
    globalThis.reached = true;
}
"#;
    let mut sim = AppSim::resume(world(), SCRIPT);
    tick(&mut sim);
    assert_eq!(number(&mut sim, "reached ? 1 : 0"), 1.0);
    // One digit per answer: 0 is `false`, 2 is `-1`, 9 is anything else.
    assert_eq!(
        number(
            &mut sim,
            "answers.reduce((acc, v) => acc * 10 + (v === false ? 0 : v === -1 ? 2 : 9), 1)"
        ),
        10_002_000_020.0
    );
    assert_eq!(
        number(&mut sim, "engine.anim.frame(buddy)"),
        -1.0,
        "a refused call attaches nothing"
    );
    let lines = sim.drain_script_log();
    assert_eq!(
        lines.len(),
        2,
        "one line per refusal the engine saw: {lines:?}"
    );
    assert!(
        lines
            .iter()
            .any(|line| line.contains("names no loaded clip: \"anims/none.clip\"")),
        "{lines:?}"
    );
    assert!(
        lines
            .iter()
            .any(|line| line.contains("engine.anim.play: 0 is not")),
        "{lines:?}"
    );
}

#[test]
fn a_bound_set_answers_its_segment_names() {
    const SCRIPT: &str = r#"
globalThis.buddy = engine.spawn("monster", 400, 300);
globalThis.answers = [];
function update(dt) {
    const t = engine.tick();
    if (t === 1) {
        answers.push(engine.anim.bind(buddy, "anims/hero.ani"));
        answers.push(engine.anim.play(buddy, "hit"));
        answers.push(engine.anim.play(buddy, "walk"));
        // a name that is neither a segment nor a clip path
        answers.push(engine.anim.play(buddy, "idle"));
        answers.push(engine.anim.bind(buddy, "anims/none.ani"));
        // shapes the shim refuses before they reach the engine
        answers.push(engine.anim.bind("x", "anims/hero.ani"));
        answers.push(engine.anim.bind(1.5, "anims/hero.ani"));
        answers.push(engine.anim.bind(buddy, 5));
    }
    if (t === 9) globalThis.frame = engine.anim.frame(buddy);
}
"#;
    let mut sim = AppSim::resume(world(), SCRIPT);
    tick(&mut sim);
    // One digit per answer: 1 is `true`, 0 is `false`.
    assert_eq!(
        number(
            &mut sim,
            "answers.reduce((acc, v) => acc * 10 + (v === true ? 1 : 0), 1)"
        ),
        111_100_000.0,
        "bind and two segment names answer, everything else is refused"
    );
    for _ in 0..8 {
        tick(&mut sim);
    }
    assert_eq!(
        number(&mut sim, "frame"),
        1.0,
        "the walk segment plays through the bound set: frame 1 from tick 9"
    );
    assert_eq!(
        columns_of(&mut sim),
        (SLOT, [0.1, 0.0, 0.2, 1.0]),
        "and its frame reaches the sprite"
    );
    let lines = sim.drain_script_log();
    assert_eq!(lines.len(), 2, "{lines:?}");
    assert!(
        lines
            .iter()
            .any(|line| line.contains("names no loaded clip: \"idle\"")),
        "{lines:?}"
    );
    assert!(
        lines
            .iter()
            .any(|line| line.contains("names no loaded set: \"anims/none.ani\"")),
        "{lines:?}"
    );
}
