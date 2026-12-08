//! Script state is simulation state: it moves the world digest, survives a
//! play-session snapshot and never depends on the order a script declared it.

use colina_engine::{state_hash, EngineWorld, ScriptState, StateValue};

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
fn a_world_without_state_still_hashes_and_starts_empty() {
    let world = EngineWorld::with_seed(3);
    let state = world
        .script_state()
        .expect("every EngineWorld has the resource");
    assert!(state.is_empty());
    assert_eq!(state.digest().to_hex().len(), 32);
}
