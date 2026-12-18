//! Script state is simulation state: it moves the world digest, survives a
//! play-session snapshot and never depends on the order a script declared it.

use colina_engine::{state_hash, EngineWorld, ScriptApi, ScriptState, StateValue};

fn declare(world: &mut EngineWorld, json: &str) {
    world
        .world_mut()
        .resource_mut::<ScriptState>()
        .declare_from_json(json)
        .expect("the fixture declaration is valid");
}

fn write(world: &mut EngineWorld, name: &str, value: StateValue) {
    world
        .world_mut()
        .resource_mut::<ScriptState>()
        .write(name, value)
        .expect("the fixture write is valid");
}

fn digest(world: &EngineWorld) -> String {
    state_hash(world.world())
        .expect("the fixture hashes cleanly")
        .to_hex()
}

#[test]
fn state_moves_the_world_digest() {
    let mut first = EngineWorld::with_seed(9);
    let mut second = EngineWorld::with_seed(9);
    assert_eq!(digest(&first), digest(&second));

    declare(
        &mut first,
        r#"{"gold": 3, "level": 1, "title": "run", "muted": false}"#,
    );
    assert_ne!(
        digest(&first),
        digest(&second),
        "declaring a field must change the digest"
    );

    declare(
        &mut second,
        r#"{"muted": false, "title": "run", "level": 1, "gold": 3}"#,
    );
    assert_eq!(
        digest(&first),
        digest(&second),
        "declaration order is not state"
    );

    write(&mut first, "gold", StateValue::Number(4.0));
    assert_ne!(digest(&first), digest(&second), "a value change moves it");
    write(&mut first, "gold", StateValue::Number(3.0));
    assert_eq!(digest(&first), digest(&second));
}

#[test]
fn a_snapshot_carries_state_values_and_digest() {
    let mut source = EngineWorld::with_seed(11);
    declare(
        &mut source,
        r#"{"gold": 12.5, "level": 2, "title": "arena", "muted": true}"#,
    );
    let before = digest(&source);
    let copy = source.snapshot_world().expect("the source snapshots");

    assert_eq!(digest(&copy), before, "the copy hashes like the source");
    let state = copy.script_state().expect("the copy has the resource");
    assert_eq!(state.read("gold"), Ok(&StateValue::Number(12.5)));
    assert_eq!(state.read("level"), Ok(&StateValue::Number(2.0)));
    assert_eq!(state.read("title"), Ok(&StateValue::String("arena".into())));
    assert_eq!(state.read("muted"), Ok(&StateValue::Bool(true)));
}

#[test]
fn extend_keeps_state_values_and_returns_the_whole_table() {
    let mut world = EngineWorld::with_seed(5);
    declare(&mut world, r#"{"gold": 3, "title": "run"}"#);
    write(&mut world, "gold", StateValue::Number(10.0));

    let text = world
        .api_state_extend(r#"{"gold": 0, "title": "other", "fresh": false}"#)
        .expect("a compatible extension applies");
    let view: serde_json::Value = serde_json::from_str(&text).expect("the view is JSON");
    assert_eq!(view["gold"], 10.0);
    assert_eq!(view["title"], "run");
    assert_eq!(view["fresh"], false);
    assert_eq!(view.as_object().expect("object").len(), 3);

    let before = digest(&world);
    let error = world
        .api_state_extend(r#"{"fresh": 1}"#)
        .expect_err("a kind change refuses the extension");
    assert!(error.contains("declared as boolean"), "{error}");
    assert!(world.api_state_extend("not json").is_err());
    assert_eq!(
        digest(&world),
        before,
        "a refused extension leaves the state untouched"
    );
}

#[test]
fn a_world_without_state_still_hashes_and_starts_empty() {
    let world = EngineWorld::with_seed(3);
    let state = world
        .script_state()
        .expect("every EngineWorld has the resource");
    assert!(state.is_empty());
    assert_eq!(state.digest().to_hex().len(), 32);
}
