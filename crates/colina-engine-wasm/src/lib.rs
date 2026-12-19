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
//! The wasm-facing modules are `#[cfg(target_arch = "wasm32")]`: the desktop
//! runtime binary (`crates/runtime`) stays the native, shipping path.

/// The host audio registry and session policy have no target dependency, so
/// native tests can pin the index, the tick walk and the session lifecycle.
#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
mod audio_state;
/// The leaf value table has no target dependency, so native tests can pin it.
/// Only the wasm host calls it, hence crate-private.
#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
mod camera_state;
/// The clip library a host owns has no target dependency either.
#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
mod clip_state;
#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
mod field_value;
/// The session's particle pool is display data with no target dependency, so
/// native tests can pin draining, stepping and rebuilding.
#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
mod fx_state;
/// Caps on the host's direct-call debug helpers, testable natively.
#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
mod limits;
/// Play-exit texture accounting has no target dependency either, so native
/// tests can pin the shifting rule. Only the wasm host calls it.
#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
mod play_shift;
/// The session's scale-layer pools have no target dependency, so native tests
/// can pin event draining, stepping and bar packing.
#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
mod scale_state;
/// Sandbox validation of the authoring script has no target dependency: it
/// assembles a throwaway world and evaluates there, so native tests pin it.
#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
mod session;
/// Host-side text display state has no target dependency either, so a native
/// lint still sees it even though only the wasm host drives it.
#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
mod text_state;
/// The same goes for the panel-layer state the text state feeds.
#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
mod ui_state;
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
