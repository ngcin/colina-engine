//! `engine.log` sink: lines drain oldest-first through the world, the buffer
//! is bounded, and a loss is reported instead of silent.

use colina_engine::{EngineWorld, ScriptApi};

#[test]
fn engine_log_lines_drain_oldest_first_and_are_taken() {
    let mut world = EngineWorld::new();
    world.api_log("a");
    world.api_log("b");
    assert_eq!(world.drain_script_log(), ["a", "b"]);
    assert!(
        world.drain_script_log().is_empty(),
        "a drained log is empty"
    );
    world.api_log("c");
    assert_eq!(world.drain_script_log(), ["c"]);
}

#[test]
fn a_flood_keeps_the_newest_lines_and_reports_the_loss() {
    let mut world = EngineWorld::new();
    for i in 0..(colina_engine::script::ScriptLog::CAPACITY as u32 + 3) {
        world.api_log(&i.to_string());
    }
    let drained = world.drain_script_log();
    // one notice + the newest CAPACITY lines
    assert_eq!(drained.len(), 257);
    assert_eq!(
        drained[0],
        "[colina] 3 engine.log line(s) dropped (the log keeps 256)"
    );
    assert_eq!(drained[1], "3");
    assert_eq!(drained[256], "258");
    // the loss is reported once; later lines come without a notice
    world.api_log("late");
    assert_eq!(world.drain_script_log(), ["late"]);
}

#[test]
fn a_long_line_is_cut_on_a_char_boundary() {
    let mut world = EngineWorld::new();
    // 5000 two-byte characters = 10_000 bytes
    world.api_log(&"é".repeat(5000));
    let line = world.drain_script_log().pop().expect("one line");
    assert!(line.ends_with('…'), "{line:?}");
    let kept = &line[..line.len() - '…'.len_utf8()];
    assert!(kept.len() <= 4096, "{} bytes kept", kept.len());
    assert!(kept.chars().all(|c| c == 'é'));
}
