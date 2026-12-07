//! colina-render — the 2D sprite renderer every colina host draws through.
//!
//! The crate owns the instanced quad pipeline, the column-store packing, the
//! draw encoding, the GPU resource ledger and the offscreen capture path. It
//! is surface-agnostic: it creates no surface and requests no adapter; a host
//! hands it a device, a queue and a target view.
//!
//! `reference` describes the fixed frame the screenshot golden pins, and
//! `palette` holds the colours every viewport paints with, so a capture can be
//! checked against the same definitions the renderer uses.

pub mod capture;
pub mod ledger;
pub mod palette;
pub mod reference;
pub mod renderer;
pub mod ui;

pub use capture::{backend_label, Captured};
pub use ledger::{GpuKind, GpuLedger, Tracked};
pub use renderer::{Renderer, Target, TextureFilter};
pub use ui::{pack_ui_quads, UiRun, UiTextureKey, UI_INSTANCE_FLOATS};
