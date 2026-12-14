//! Audited total order for the engine's own simulation schedule.
//!
//! Engine systems live in the dedicated [`Sim`] schedule instead of bevy's
//! `Update`: `Update` also carries plugin-internal systems (assets and friends),
//! so no assertion can be made over the whole graph, and those systems are not
//! part of the deterministic path anyway.
//!
//! [`audit_schedule`] proves six properties before `EngineWorld` installs the
//! schedule: not yet built, no run conditions, no ambiguity opt-outs, every
//! system pinned and pairwise ordered in the configured dependency graph,
//! builds with ambiguity detection at `Error`, and finally runs in exactly the
//! pinned order. A failed audit is reported, never panicked.
//!
//! Known boundary: weak edges (`before_weak` / `after_weak` / `chain_weak`) are
//! resolved inside bevy's build and never written back to the configured graph,
//! so this audit cannot see them; the `redline_sim_order` grep gate covers them.

use std::any::TypeId;
use std::collections::HashSet;
use std::fmt;

use bevy_ecs::prelude::*;
use bevy_ecs::schedule::graph::Direction::{Incoming, Outgoing};
use bevy_ecs::schedule::{
    ApplyDeferred, LogLevel, NodeId, ScheduleBuildSettings, ScheduleGraph, ScheduleLabel,
};

/// The only schedule engine simulation systems are registered in.
#[derive(ScheduleLabel, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Sim;

/// Pinned execution order of the simulation systems (names are for diagnostics only).
pub const SIM_SYSTEM_NAMES: [&str; 6] = [
    "movement",
    "wrap_bounds",
    "propagate_transforms",
    "animate",
    "swarm",
    "despawn_dead",
];

/// A system pinned by its type identity. Names are for diagnostics only: bevy's
/// `System::name()` is a placeholder unless its `debug` feature is enabled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SystemPin {
    pub type_id: TypeId,
    pub name: &'static str,
}

impl SystemPin {
    /// `system` must be passed as the plain function item so the pin records that item's type.
    pub fn new<In: SystemInput, Out, M>(
        system: impl IntoSystem<In, Out, M>,
        name: &'static str,
    ) -> Self {
        Self {
            type_id: system.system_type_id(),
            name,
        }
    }
}

/// Execution order observed on a built schedule.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SimOrderReport {
    pub systems: Vec<String>,
}

/// Why a schedule is not a verified total order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SimOrderViolation {
    /// The schedule was already built; run conditions can no longer be inspected. Fail closed.
    AlreadyBuilt,
    /// `Schedule::initialize` failed.
    Build(String),
    /// Execution order or system set differs from the pinned list.
    UnexpectedOrder {
        expected: Vec<String>,
        actual: Vec<String>,
    },
    /// No dependency path orders `first` against `second` in either direction.
    Ambiguous { first: String, second: String },
    /// A run condition is attached to a system or a set.
    Condition { target: String },
    /// A node opts out of ambiguity checking entirely.
    AmbiguityIgnored { target: String },
    /// The installed schedule failed to run.
    Run(String),
}

impl fmt::Display for SimOrderViolation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AlreadyBuilt => write!(
                f,
                "schedule was already built, so its run conditions can no longer be inspected"
            ),
            Self::Build(message) => write!(f, "schedule failed to build: {message}"),
            Self::UnexpectedOrder { expected, actual } => write!(
                f,
                "execution order differs from the pinned list: expected {expected:?}, actual {actual:?}"
            ),
            Self::Ambiguous { first, second } => {
                write!(f, "no dependency path orders '{first}' against '{second}'")
            }
            Self::Condition { target } => {
                write!(f, "run condition attached to '{target}'")
            }
            Self::AmbiguityIgnored { target } => {
                write!(f, "'{target}' opts out of ambiguity checking")
            }
            Self::Run(message) => write!(f, "installed schedule failed to run: {message}"),
        }
    }
}

impl std::error::Error for SimOrderViolation {}

/// Audits `schedule` against `expected` and builds the schedule on `world`.
/// Must be called before the schedule has ever been built.
pub fn audit_schedule(
    schedule: &mut Schedule,
    world: &mut World,
    expected: &[SystemPin],
) -> Result<SimOrderReport, SimOrderViolation> {
    // (1) A built schedule has moved its systems and conditions out of the
    // graph, so the condition check below would pass vacuously. Fail closed.
    if schedule.systems().is_ok() {
        return Err(SimOrderViolation::AlreadyBuilt);
    }

    // (2) Run conditions are hidden control flow: a deterministic schedule may
    // carry none, neither on systems nor on sets.
    for (_, system, conditions) in schedule.graph().systems.iter() {
        if !conditions.is_empty() {
            return Err(SimOrderViolation::Condition {
                target: pinned_name(expected, system.system_type()).to_string(),
            });
        }
    }
    for (_, set, conditions) in schedule.graph().system_sets.iter() {
        if !conditions.is_empty() {
            return Err(SimOrderViolation::Condition {
                target: format!("{set:?}"),
            });
        }
    }

    // (3) `ambiguous_with_all` opts a node out of ambiguity checking entirely.
    if let Some(node) = schedule.graph().ambiguous_with_all.iter().next() {
        return Err(SimOrderViolation::AmbiguityIgnored {
            target: schedule.graph().get_node_name(node),
        });
    }

    // (4) Every system node is pinned and every pinned pair is ordered in the
    // configured dependency graph. Data-conflict detection cannot cover this:
    // two systems touching disjoint data are still unordered without an edge.
    {
        let graph = schedule.graph();
        let nodes: Vec<_> = graph
            .systems
            .iter()
            .map(|(key, system, _)| (key, system.system_type()))
            .collect();
        let actual: Vec<String> = nodes
            .iter()
            .map(|(_, type_id)| pinned_name(expected, *type_id).to_string())
            .collect();
        if actual.iter().any(|name| name == UNPINNED) {
            return Err(SimOrderViolation::UnexpectedOrder {
                expected: expected_names(expected),
                actual,
            });
        }
        let keys: Vec<_> = expected
            .iter()
            .map(|pin| {
                nodes
                    .iter()
                    .find(|(_, type_id)| *type_id == pin.type_id)
                    .map(|(key, _)| *key)
            })
            .collect();
        // A pinned system that never reached the schedule is a missing node,
        // not an unordered pair: report the real cause before the pair walk.
        if keys.iter().any(Option::is_none) {
            return Err(SimOrderViolation::UnexpectedOrder {
                expected: expected_names(expected),
                actual,
            });
        }
        // The pair check is symmetric (an unordered pair is ambiguous either
        // way); the final check below pins the direction. Weak edges are not
        // visible on the configured graph and are covered by the grep gate.
        for (i, (pin_i, key_i)) in expected.iter().zip(keys.iter()).enumerate() {
            for (pin_j, key_j) in expected.iter().zip(keys.iter()).skip(i + 1) {
                let ordered = match (key_i, key_j) {
                    (Some(first), Some(second)) => {
                        reaches(graph, NodeId::System(*first), NodeId::System(*second))
                            || reaches(graph, NodeId::System(*second), NodeId::System(*first))
                    }
                    _ => false,
                };
                if !ordered {
                    return Err(SimOrderViolation::Ambiguous {
                        first: pin_i.name.to_string(),
                        second: pin_j.name.to_string(),
                    });
                }
            }
        }
    }

    // (5) The schedule must build, with bevy's own conflict detection at the
    // strictest level as a second line of defence.
    schedule.set_build_settings(ScheduleBuildSettings {
        ambiguity_detection: LogLevel::Error,
        ..Default::default()
    });
    if let Err(error) = schedule.initialize(world) {
        return Err(SimOrderViolation::Build(
            error.to_string(schedule.graph(), world),
        ));
    }

    // (6) Built execution order must equal the pinned order. Bevy-inserted
    // `ApplyDeferred` sync points are not user systems and are filtered out.
    let Ok(systems) = schedule.systems() else {
        return Err(SimOrderViolation::Build(
            "schedule reported uninitialized after a successful build".to_string(),
        ));
    };
    let mut actual: Vec<String> = Vec::new();
    for (_, system) in systems {
        if system.system_type() == TypeId::of::<ApplyDeferred>() {
            continue;
        }
        actual.push(pinned_name(expected, system.system_type()).to_string());
    }
    let expected = expected_names(expected);
    if actual != expected {
        return Err(SimOrderViolation::UnexpectedOrder { expected, actual });
    }
    Ok(SimOrderReport { systems: actual })
}

/// Placeholder name recorded for a system node that is not in the pinned list.
const UNPINNED: &str = "?";

/// Pinned name of the system identified by `type_id`, or [`UNPINNED`].
fn pinned_name(expected: &[SystemPin], type_id: TypeId) -> &str {
    expected
        .iter()
        .find(|pin| pin.type_id == type_id)
        .map_or(UNPINNED, |pin| pin.name)
}

/// Pinned names in pinned order.
fn expected_names(expected: &[SystemPin]) -> Vec<String> {
    expected.iter().map(|pin| pin.name.to_string()).collect()
}

/// True when `to` is reachable from `from` along configured ordering edges.
///
/// Ordering against a set applies to its members, so the walk has to follow the
/// hierarchy in both directions: it climbs from a system to the sets containing
/// it (`.after(set)` stores its edge on the set) and expands a set that was
/// reached through a dependency edge to its members. Climbing never descends
/// again: members of a shared set are not ordered relative to each other.
fn reaches(graph: &ScheduleGraph, from: NodeId, to: NodeId) -> bool {
    // `true` = reached through a dependency edge, so a set may expand to its
    // members; `false` = reached by climbing, so only the set's own outgoing
    // dependencies may be followed.
    let mut visited: HashSet<(NodeId, bool)> = HashSet::new();
    let mut stack = vec![(from, false)];
    while let Some((node, expand_members)) = stack.pop() {
        if node == to {
            return true;
        }
        if !visited.insert((node, expand_members)) {
            continue;
        }
        for next in graph.dependency().neighbors_directed(node, Outgoing) {
            stack.push((next, true));
        }
        if node.is_set() && expand_members {
            for member in graph.hierarchy().neighbors_directed(node, Outgoing) {
                stack.push((member, true));
            }
        } else {
            for parent in graph.hierarchy().neighbors_directed(node, Incoming) {
                stack.push((parent, false));
            }
        }
    }
    false
}
