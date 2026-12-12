//! Tool entries: capture the reference frame to RGBA8 bytes through the shared
//! renderer.
//!
//! The capture runs on an offscreen `rgba8unorm` texture; the fragment shader
//! encodes linear output to sRGB for that target, so the stored bytes are the
//! display values the baseline checks. Reads it back with
//! `copy_texture_to_buffer` and returns tightly packed pixels plus the end
//! name of the backend from the adapter info. Browsers map buffers
//! asynchronously, so the entry is a future.

use colina_render::reference;
use colina_render::Renderer;
use wasm_bindgen::prelude::*;
use web_sys::HtmlCanvasElement;

use crate::renderer::{BackendChoice, CanvasRenderer};

/// One captured frame, laid out as tightly packed RGBA8 every row.
#[wasm_bindgen]
pub struct CapturedFrame {
    pixels: Vec<u8>,
    width: u32,
    height: u32,
    end: String,
}

impl CapturedFrame {
    fn new(pixels: Vec<u8>, width: u32, height: u32, end: String) -> Self {
        Self {
            pixels,
            width,
            height,
            end,
        }
    }
}

#[wasm_bindgen]
impl CapturedFrame {
    #[wasm_bindgen(getter)]
    pub fn pixels(&self) -> Vec<u8> {
        self.pixels.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn width(&self) -> u32 {
        self.width
    }

    #[wasm_bindgen(getter)]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// The end that produced the pixels (`wasm-webgpu`, …), from the adapter.
    #[wasm_bindgen(getter)]
    pub fn backend(&self) -> String {
        self.end.clone()
    }
}

/// The reference frame's size in pixels, so the harness page sizes its canvas
/// from the engine instead of repeating the numbers.
#[wasm_bindgen]
pub fn reference_frame_size() -> Vec<u32> {
    vec![reference::FRAME_WIDTH, reference::FRAME_HEIGHT]
}

/// Render the reference frame offscreen and return its pixels. `canvas` is a
/// detached canvas at the reference size; its device and queue are used for
/// the capture, no surface frame is presented. The backend is the default
/// selection (`auto`).
#[wasm_bindgen]
pub async fn capture_reference_frame(canvas: HtmlCanvasElement) -> Result<CapturedFrame, JsValue> {
    capture_reference_frame_on(canvas, BackendChoice::Auto).await
}

/// The same capture on an explicit backend: `auto`, `webgpu` or `webgl2`. An
/// explicit backend never falls back; if it cannot be acquired the capture
/// fails instead of answering with another end.
#[wasm_bindgen]
pub async fn capture_reference_frame_with_backend(
    canvas: HtmlCanvasElement,
    backend: &str,
) -> Result<CapturedFrame, JsValue> {
    let choice = BackendChoice::parse(backend).map_err(|error| JsValue::from_str(&error))?;
    capture_reference_frame_on(canvas, choice).await
}

async fn capture_reference_frame_on(
    canvas: HtmlCanvasElement,
    backend: BackendChoice,
) -> Result<CapturedFrame, JsValue> {
    let canvas_renderer = CanvasRenderer::with_backend(
        canvas,
        reference::FRAME_WIDTH,
        reference::FRAME_HEIGHT,
        backend,
    )
    .await
    .map_err(|error| JsValue::from_str(&error))?;
    let mut renderer = Renderer::new(
        canvas_renderer.device().clone(),
        canvas_renderer.queue().clone(),
        wgpu::TextureFormat::Rgba8Unorm,
    )
    .map_err(|error| JsValue::from_str(&error))?;
    reference::upload_texture(&mut renderer).map_err(|error| JsValue::from_str(&error))?;
    let view = reference::VIEW.set_view_args();
    renderer.set_view(
        view[0], view[1], view[2], view[3], view[4], view[5], view[6], view[7],
    );
    let frame = reference::RefFrame::build();
    let captured = renderer
        .capture(
            reference::FRAME_WIDTH,
            reference::FRAME_HEIGHT,
            frame.cols(),
            Some(frame.overlay),
            None,
            None,
        )
        .await
        .map_err(|error| JsValue::from_str(&error))?;
    Ok(CapturedFrame::new(
        captured.rgba,
        captured.width,
        captured.height,
        format!("wasm-{}", captured.backend),
    ))
}
