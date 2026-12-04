//! colina-engine-wasm — the **engine host** a UI application talks to.
//!
//! This crate deliberately contains **no UI**: every widget and panel lives in
//! the host application. Here we only expose:
//!
//! * the headless simulation (`colina_binding::AppSim`: bevy ECS + QuickJS),
//! * a wgpu sprite viewport bound to a `<canvas>`,
//! * a small JS-facing command surface (spawn / clear / tick / eval / stats).
//!
//! Everything is `#[cfg(target_arch = "wasm32")]`: the desktop runtime binary
//! (`crates/runtime`) stays the native, shipping path.

#[cfg(target_arch = "wasm32")]
mod host;
#[cfg(target_arch = "wasm32")]
mod renderer;

#[cfg(target_arch = "wasm32")]
pub use host::{create_host, EngineHost};
