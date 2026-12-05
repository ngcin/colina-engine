//! colina-engine-wasm — the **engine host** a UI application talks to.
//!
//! This crate deliberately contains **no UI**: every widget and panel lives in
//! the host application. Here we only expose:
//!
//! * the headless simulation (`colina_binding::AppSim`: bevy ECS + QuickJS),
//! * a wgpu sprite viewport bound to a `<canvas>`,
//! * a small JS-facing command surface (spawn / clear / tick / eval / stats /
//!   authoring edits).
//!
//! The wasm-facing modules are `#[cfg(target_arch = "wasm32")]`: the desktop
//! runtime binary (`crates/runtime`) stays the native, shipping path.

/// The leaf value table has no target dependency, so native tests can pin it.
/// Only the wasm host calls it, hence crate-private.
#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
mod field_value;

/// The GPU resource ledger wraps no wgpu type, so native tests can pin its
/// counting; only the wasm renderer instantiates it.
#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
mod gpu_ledger;

#[cfg(target_arch = "wasm32")]
mod host;
#[cfg(target_arch = "wasm32")]
mod renderer;

#[cfg(target_arch = "wasm32")]
pub use host::{create_host, EngineHost};
