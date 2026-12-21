//! colina-engine-wasm — the **engine host** a UI application talks to.
//!
//! The crate simulates and draws; the application owns every pixel of chrome
//! around the canvas. What a game draws over its own world is the runtime
//! panel layer — a node tree its script drives through `engine.ui.*` — and
//! that lives here, as host display data:
//!
//! * the headless simulation (`colina_binding::AppSim`: bevy ECS + QuickJS),
//! * a wgpu viewport bound to a `<canvas>`, drawn by `colina-render`: sprites,
//!   world text, then the panel layer,
//! * a small JS-facing command surface (spawn / clear / tick / eval / stats /
//!   authoring edits / panel-layer scale and reports).
//!
//! The runtime half (per-frame flow, session assembly, display state) lives
//! in `colina-host`; this crate is the JS-facing shell plus the authoring half.
//! The wasm-facing modules are `#[cfg(target_arch = "wasm32")]`: the desktop
//! runtime binary (`crates/colina-runtime`) stays the native, shipping path.

#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
mod field_value;
/// User-component block parsing and world mutation have no target dependency,
/// so native tests can pin the bounds and refusals.
#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
mod user_block;

#[cfg(target_arch = "wasm32")]
mod capture;
#[cfg(target_arch = "wasm32")]
mod host;
#[cfg(target_arch = "wasm32")]
mod renderer;
#[cfg(target_arch = "wasm32")]
mod web_audio;

#[cfg(target_arch = "wasm32")]
pub use capture::{
    capture_reference_frame, capture_reference_frame_with_backend, reference_frame_size,
    CapturedFrame,
};
#[cfg(target_arch = "wasm32")]
pub use host::{create_host, create_host_with_backend, EngineHost};
