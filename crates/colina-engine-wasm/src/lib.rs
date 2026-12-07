//! colina-engine-wasm — the **engine host** a UI application talks to.
//!
//! This crate deliberately contains **no UI**: every widget and panel lives in
//! the host application. Here we only expose:
//!
//! * the headless simulation (`colina_binding::AppSim`: bevy ECS + QuickJS),
//! * a wgpu sprite viewport bound to a `<canvas>`, drawn by `colina-render`,
//! * a small JS-facing command surface (spawn / clear / tick / eval / stats /
//!   authoring edits).
//!
//! The wasm-facing modules are `#[cfg(target_arch = "wasm32")]`: the desktop
//! runtime binary (`crates/runtime`) stays the native, shipping path.

/// The leaf value table has no target dependency, so native tests can pin it.
/// Only the wasm host calls it, hence crate-private.
#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
mod camera_state;
#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
mod field_value;
/// Play-exit texture accounting has no target dependency either, so native
/// tests can pin the shifting rule. Only the wasm host calls it.
#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
mod play_shift;
/// Host-side text display state has no target dependency either, so a native
/// lint still sees it even though only the wasm host drives it.
#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
mod text_state;

#[cfg(target_arch = "wasm32")]
mod capture;
#[cfg(target_arch = "wasm32")]
mod host;
#[cfg(target_arch = "wasm32")]
mod renderer;

#[cfg(target_arch = "wasm32")]
pub use capture::{
    capture_reference_frame, capture_reference_frame_with_backend, reference_frame_size,
    CapturedFrame,
};
#[cfg(target_arch = "wasm32")]
pub use host::{create_host, create_host_with_backend, EngineHost};
