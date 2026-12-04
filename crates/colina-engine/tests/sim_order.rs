//! Simulation schedule audit tests: the positive total-order gate and one
//! counterexample per violation class.

use bevy_ecs::prelude::*;
use bevy_ecs::schedule::{Schedule, ScheduleLabel, Schedules};
use colina_engine::sim_order::{
    audit_schedule, Sim, SimOrderViolation, SystemPin, SIM_SYSTEM_NAMES,
};
use colina_engine::EngineWorld;

#[derive(ScheduleLabel, Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Fixture;

fn a() {}

fn b() {}

fn c() {}

#[derive(Component)]
struct Mark;

fn write_mark(_: Query<&mut Mark>) {}

#[test]
fn engine_sim_schedule_is_total_order() {
    let mut engine = EngineWorld::new();
    assert_eq!(engine.sim_order_violation(), None);
    assert_eq!(engine.sim_system_order(), SIM_SYSTEM_NAMES);
    assert!(engine.world().resource::<Schedules>().contains(Sim));

    for _ in 0..3 {
        engine.tick(1.0 / 60.0);
        assert_eq!(engine.sim_order_violation(), None);
    }
    assert_eq!(engine.sim_system_order(), SIM_SYSTEM_NAMES);
}

#[test]
fn unchained_systems_are_ambiguous() {
    let mut world = World::new();
    let mut schedule = Schedule::new(Fixture);
    schedule.add_systems((a, b));

    let pins = [SystemPin::new(a, "a"), SystemPin::new(b, "b")];
    let err = audit_schedule(&mut schedule, &mut world, &pins)
        .expect_err("an unchained pair has no total order");
    assert!(
        matches!(&err, SimOrderViolation::Ambiguous { first, second } if first == "a" && second == "b"),
        "expected Ambiguous(a, b), got {err:?}"
    );
}

#[test]
fn run_conditions_are_rejected() {
    let mut world = World::new();
    let mut schedule = Schedule::new(Fixture);
    schedule.add_systems((a, b).chain().run_if(|| true));

    let pins = [SystemPin::new(a, "a"), SystemPin::new(b, "b")];
    let err = audit_schedule(&mut schedule, &mut world, &pins)
        .expect_err("a condition on the tuple is suspicious");
    assert!(
        matches!(&err, SimOrderViolation::Condition { .. }),
        "expected Condition on the anonymous set, got {err:?}"
    );

    let mut world = World::new();
    let mut schedule = Schedule::new(Fixture);
    schedule.add_systems(a.run_if(|| true));

    let pins = [SystemPin::new(a, "a")];
    let err = audit_schedule(&mut schedule, &mut world, &pins)
        .expect_err("a condition on a system is suspicious");
    assert!(
        matches!(&err, SimOrderViolation::Condition { .. }),
        "expected Condition on the system, got {err:?}"
    );
}

#[test]
fn pinned_order_mismatch_is_reported() {
    let mut world = World::new();
    let mut schedule = Schedule::new(Fixture);
    schedule.add_systems((a, b).chain());

    let pins = [SystemPin::new(b, "b"), SystemPin::new(a, "a")];
    let err = audit_schedule(&mut schedule, &mut world, &pins)
        .expect_err("the pinned list disagrees with the graph order");
    match err {
        SimOrderViolation::UnexpectedOrder { expected, actual } => {
            assert_eq!(expected, ["b", "a"]);
            assert_eq!(actual, ["a", "b"]);
        }
        other => panic!("expected UnexpectedOrder, got {other:?}"),
    }
}

#[test]
fn unpinned_system_is_reported() {
    let mut world = World::new();
    let mut schedule = Schedule::new(Fixture);
    schedule.add_systems((a, b).chain());
    schedule.add_systems(c);

    let pins = [SystemPin::new(a, "a"), SystemPin::new(b, "b")];
    let err =
        audit_schedule(&mut schedule, &mut world, &pins).expect_err("c is not in the pinned list");
    match err {
        SimOrderViolation::UnexpectedOrder { expected, actual } => {
            assert_eq!(expected, ["a", "b"]);
            assert_eq!(actual, ["a", "b", "?"]);
        }
        other => panic!("expected UnexpectedOrder, got {other:?}"),
    }
}

#[test]
fn ambiguity_opt_out_is_rejected() {
    let mut world = World::new();
    let mut schedule = Schedule::new(Fixture);
    schedule.add_systems(a.ambiguous_with_all());

    let pins = [SystemPin::new(a, "a")];
    let err = audit_schedule(&mut schedule, &mut world, &pins)
        .expect_err("ambiguity opt-out cannot be audited");
    assert!(
        matches!(&err, SimOrderViolation::AmbiguityIgnored { .. }),
        "expected AmbiguityIgnored, got {err:?}"
    );
}

#[test]
fn audit_refuses_an_already_built_schedule() {
    let mut world = World::new();
    let mut schedule = Schedule::new(Fixture);
    schedule.add_systems((a, b).chain());

    let pins = [SystemPin::new(a, "a"), SystemPin::new(b, "b")];
    let report = audit_schedule(&mut schedule, &mut world, &pins).expect("first audit passes");
    assert_eq!(report.systems, ["a", "b"]);

    let err = audit_schedule(&mut schedule, &mut world, &pins)
        .expect_err("a built schedule cannot be audited again");
    assert_eq!(err, SimOrderViolation::AlreadyBuilt);
}

#[test]
fn conflicting_unchained_pair_is_reported_before_build() {
    let mut world = World::new();
    let mut schedule = Schedule::new(Fixture);
    schedule.add_systems((write_mark, a));

    let pins = [
        SystemPin::new(write_mark, "write_mark"),
        SystemPin::new(a, "a"),
    ];
    let err = audit_schedule(&mut schedule, &mut world, &pins)
        .expect_err("conflicting systems without an edge are ambiguous");
    assert!(
        matches!(&err, SimOrderViolation::Ambiguous { .. }),
        "expected Ambiguous from the reachability check, got {err:?}"
    );
}

#[test]
fn missing_pinned_system_is_reported() {
    let mut world = World::new();
    let mut schedule = Schedule::new(Fixture);
    schedule.add_systems((a, b).chain());

    let pins = [
        SystemPin::new(a, "a"),
        SystemPin::new(b, "b"),
        SystemPin::new(c, "c"),
    ];
    let err = audit_schedule(&mut schedule, &mut world, &pins)
        .expect_err("c is pinned but absent from the schedule");
    match err {
        SimOrderViolation::UnexpectedOrder { expected, actual } => {
            assert_eq!(expected, ["a", "b", "c"]);
            assert_eq!(actual, ["a", "b"]);
        }
        other => panic!("expected UnexpectedOrder, got {other:?}"),
    }
}

#[test]
fn explicit_after_edge_is_a_total_order() {
    let mut world = World::new();
    let mut schedule = Schedule::new(Fixture);
    // `a` is registered exactly once: `a.after(b)` would add a second node of
    // the same system type, and only the second node would carry the edge.
    schedule.add_systems(b);
    schedule.add_systems(a.after(b));

    let pins = [SystemPin::new(b, "b"), SystemPin::new(a, "a")];
    let report = audit_schedule(&mut schedule, &mut world, &pins)
        .expect("an explicit after edge is a total order");
    assert_eq!(report.systems, ["b", "a"]);
}
