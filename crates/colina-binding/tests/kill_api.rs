//! `engine.kill`: the id crosses the native boundary as an f64, so a
//! fractional id is a script error instead of a silent truncation that could
//! despawn another entity; an integer id kills exactly as before.

use colina_binding::{AppSim, STEP};

#[test]
fn a_fractional_id_throws_an_english_error() {
    let mut sim = AppSim::boot("function update(dt) { engine.kill(1.5); }");
    sim.tick(STEP);
    let line = sim.last_script_error().expect("the throw is red text");
    assert!(
        line.contains("engine.kill: id must be an integer"),
        "{line}"
    );
    assert_eq!(sim.script_error_count(), 1, "one throw counts once");
    assert!(!sim.fuse_tripped(), "a throw is not a watchdog cut");
}

#[test]
fn an_integer_id_still_kills_the_entity() {
    let mut sim = AppSim::boot("var spawned = engine.spawn('monster', 10, 10);");
    assert_eq!(sim.monsters(), 1);
    sim.eval_script("engine.kill(spawned)")
        .expect("an integer id is accepted");
    assert_eq!(sim.monsters(), 0, "the entity is gone");
    assert_eq!(sim.script_error_count(), 0);
}
