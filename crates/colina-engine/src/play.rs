//! Play session entry, exit and exit reconciliation.
//!
//! A play session runs on a world snapshot ([`crate::EngineWorld::snapshot_world`]).
//! Entering reports the audited entity count and any soft warning; leaving
//! compares the per-entity digests taken on entry and exit and the GPU resource
//! counts taken at the same two moments. Reconciliation is a pure function so
//! the rule is testable without a world or a GPU.
//!
//! Every report is plain JSON text: a host reads one string and never sees a
//! Rust type.

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::Serialize;
use ts_rs::TS;

use crate::state_hash::EntityHash;
use crate::stats::GpuCounts;

/// Audited entity count above which entering a play session warns.
///
/// The snapshot copies the whole world, so the cost grows with the entity
/// count; the limit is soft (the session still starts).
pub const PLAY_ENTITY_SOFT_LIMIT: usize = 10_000;

/// Warnings for entering a play session with `entities` audited entities, of
/// which `swarm_members` carry [`SwarmMember`](crate::components::SwarmMember).
///
/// Swarm members are exempt from the soft limit: the decision counts
/// `entities.saturating_sub(swarm_members)`. At most one warning is returned;
/// above [`PLAY_ENTITY_SOFT_LIMIT`] counted entities the text asks for batching
/// static content instead of one entity per sprite. The limit itself passes.
pub fn enter_warnings(entities: usize, swarm_members: usize) -> Vec<String> {
    let counted = entities.saturating_sub(swarm_members);
    if counted <= PLAY_ENTITY_SOFT_LIMIT {
        return Vec::new();
    }
    vec![format!(
        "{counted} entities exceed the {PLAY_ENTITY_SOFT_LIMIT} soft limit; the play session copies the whole world, so consider batching static content"
    )]
}

/// A play session that started: the audited entity count and soft warnings.
#[derive(Serialize, JsonSchema, TS)]
pub struct PlayEnter {
    #[ts(type = "true")]
    pub ok: bool,
    pub entities: usize,
    pub warnings: Vec<String>,
}

/// A play session that ended cleanly: both entity digests and both GPU counts.
#[derive(Serialize, JsonSchema, TS)]
pub struct PlayExit {
    #[ts(type = "true")]
    pub ok: bool,
    pub entities: usize,
    pub gpu_enter: GpuCounts,
    pub gpu_exit: GpuCounts,
}

/// A play session that failed to start or failed its exit reconciliation.
#[derive(Serialize, JsonSchema, TS)]
pub struct PlayFailure {
    #[ts(type = "false")]
    pub ok: bool,
    pub error: String,
}

/// Serialization-failure fallback: a play session of no entities.
const EMPTY_PLAY_ENTER: &str = r#"{"ok":true,"entities":0,"warnings":[]}"#;

/// Serialization-failure fallback: an unchanged world and an empty GPU ledger.
const EMPTY_PLAY_EXIT: &str = concat!(
    r#"{"ok":true,"entities":0,"#,
    r#""gpu_enter":{"buffers":0,"bind_groups":0,"bind_group_layouts":0,"pipeline_layouts":0,"render_pipelines":0,"shader_modules":0},"#,
    r#""gpu_exit":{"buffers":0,"bind_groups":0,"bind_group_layouts":0,"pipeline_layouts":0,"render_pipelines":0,"shader_modules":0}}"#
);

/// Serialization-failure fallback: a failed play session with no detail.
const FAILED_PLAY: &str = r#"{"ok":false,"error":"play session failed"}"#;

/// JSON form of a started play session.
pub fn play_enter_json(payload: &PlayEnter) -> String {
    serde_json::to_string(payload).unwrap_or_else(|_| EMPTY_PLAY_ENTER.to_owned())
}

/// JSON form of a clean play session exit.
pub fn play_exit_json(payload: &PlayExit) -> String {
    serde_json::to_string(payload).unwrap_or_else(|_| EMPTY_PLAY_EXIT.to_owned())
}

/// JSON form of a failed play session.
pub fn play_failure_json(payload: &PlayFailure) -> String {
    serde_json::to_string(payload).unwrap_or_else(|_| FAILED_PLAY.to_owned())
}

/// Compare the entry and exit readings of a play session.
///
/// Entity tables reconcile as multisets of `(handle, hash)`, so duplicate rows
/// pair up and order never matters: a row only in `before` is missing, a row
/// only in `after` is added. Either one fails, and the text names the counts
/// and at most the first eight handles of each side. The GPU counts must match
/// category by category; the text names each mismatch with both readings.
pub fn reconcile_play_exit(
    before: &[EntityHash],
    after: &[EntityHash],
    gpu_enter: GpuCounts,
    gpu_exit: GpuCounts,
) -> Result<PlayExit, PlayFailure> {
    let missing = excess_handles(before, after);
    let added = excess_handles(after, before);
    let mut reasons = Vec::new();
    if !missing.is_empty() || !added.is_empty() {
        reasons.push(format!(
            "entity state differs: missing {} [{}], added {} [{}]",
            missing.len(),
            handle_list(&missing),
            added.len(),
            handle_list(&added)
        ));
    }
    let differences = gpu_differences(gpu_enter, gpu_exit);
    if !differences.is_empty() {
        reasons.push(format!("GPU resources differ: {}", differences.join(", ")));
    }
    if !reasons.is_empty() {
        return Err(PlayFailure {
            ok: false,
            error: reasons.join("; "),
        });
    }
    Ok(PlayExit {
        ok: true,
        entities: after.len(),
        gpu_enter,
        gpu_exit,
    })
}

/// Handles with no counterpart in `other` (multiset difference, input order).
fn excess_handles(rows: &[EntityHash], other: &[EntityHash]) -> Vec<String> {
    let mut counts: BTreeMap<(&str, &str), usize> = BTreeMap::new();
    for row in other {
        *counts
            .entry((row.handle.as_str(), row.hash.as_str()))
            .or_default() += 1;
    }
    let mut excess = Vec::new();
    for row in rows {
        match counts.get_mut(&(row.handle.as_str(), row.hash.as_str())) {
            Some(count) if *count > 0 => *count -= 1,
            _ => excess.push(row.handle.clone()),
        }
    }
    excess
}

/// At most the first eight handles, comma separated.
fn handle_list(handles: &[String]) -> String {
    handles
        .iter()
        .take(8)
        .cloned()
        .collect::<Vec<_>>()
        .join(", ")
}

/// One entry per GPU category whose counts differ, with both readings.
fn gpu_differences(enter: GpuCounts, exit: GpuCounts) -> Vec<String> {
    let categories = [
        ("buffers", enter.buffers, exit.buffers),
        ("bind_groups", enter.bind_groups, exit.bind_groups),
        (
            "bind_group_layouts",
            enter.bind_group_layouts,
            exit.bind_group_layouts,
        ),
        (
            "pipeline_layouts",
            enter.pipeline_layouts,
            exit.pipeline_layouts,
        ),
        (
            "render_pipelines",
            enter.render_pipelines,
            exit.render_pipelines,
        ),
        ("shader_modules", enter.shader_modules, exit.shader_modules),
        ("textures", enter.textures, exit.textures),
        ("texture_views", enter.texture_views, exit.texture_views),
        ("samplers", enter.samplers, exit.samplers),
    ];
    categories
        .iter()
        .filter(|(_, before, after)| before != after)
        .map(|(name, before, after)| format!("{name} {before} -> {after}"))
        .collect()
}
