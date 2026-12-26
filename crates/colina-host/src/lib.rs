//! colina-host — the runtime half both host shells share.
//!
//! Display state and session logic live here with no platform dependency:
//! the wasm engine host and the native shell each provide their own surface,
//! platform services and audio sink around this common state.

mod audio_state;
mod camera_state;
mod clip_state;
mod fx_state;
mod limits;
// Native shell only: the build manifest reader stays out of the wasm hand-off.
#[cfg(not(target_arch = "wasm32"))]
mod package;
mod play_shift;
mod runtime;
mod scale_state;
mod session;
mod text_state;
mod ui_state;

// Native shell only: these manifest entry points stay out of the wasm hand-off.
#[cfg(not(target_arch = "wasm32"))]
pub use package::{
    is_safe_file_ref, parse_manifest, validate_manifest, BuildManifest, FileRef, GuidFileRow,
    IndexRow, ManifestCheck, ManifestKind, PackRow, ProjectRef, SceneRow, TextRow,
};
pub use play_shift::shift_for_uploads;
pub use runtime::{FrameHooks, PrefWriteIn, Runtime, Services, SessionReadings, View};
