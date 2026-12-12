//! Offscreen capture: draw a frame into a fresh `rgba8unorm` texture and read
//! it back as tightly packed RGBA8, through the same drawing code every
//! viewport uses.
//!
//! The target is plain unorm, not sRGB, so the fragment shader encodes its
//! linear output for this end; the readback bytes are display values. On
//! native the readback blocks on the device poll; on the web the map callback
//! runs from the page's event loop, so the call is a future.

use colina_engine::{OverlayQuad, ParticleCols, SpriteCols, TextCols};

use crate::renderer::{buffer_within, texture_within, Renderer, Target};

/// One captured frame, with the backend label taken from the adapter info.
pub struct Captured {
    pub width: u32,
    pub height: u32,
    /// Tightly packed rows: `width * height * 4` bytes of RGBA8.
    pub rgba: Vec<u8>,
    /// The wgpu backend that produced the pixels (`metal`, `webgpu`, `webgl2`, …).
    pub backend: &'static str,
}

/// The backend label used in capture names. wgpu calls the browser's GL
/// backend `gl`; on the web that is WebGL2.
pub fn backend_label(backend: wgpu::Backend) -> &'static str {
    match backend {
        wgpu::Backend::Gl => "webgl2",
        other => other.to_str(),
    }
}

/// The readback row stride: `width` RGBA8 pixels padded up to the copy
/// alignment `copy_texture_to_buffer` requires.
fn readback_stride(width: u32) -> u32 {
    let unpadded = width * 4;
    unpadded.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT
}

impl Renderer {
    /// The wgpu backend this renderer's device came from.
    pub fn backend_name(&self) -> &'static str {
        backend_label(self.device.adapter_info().backend)
    }

    /// Capture one frame into a new offscreen `rgba8unorm` texture.
    ///
    /// The target is unorm, so the shader encodes its output and blending
    /// happens in gamma space. Semi-transparent content therefore differs
    /// systematically from the sRGB display path; every golden so far is
    /// fully opaque, which hides the offset.
    ///
    /// The readback blocks on a device poll. Per WebGPU the map callback is
    /// delivered even when the device is lost, so the wait needs no timeout:
    /// colina-render has no clock source and gains no timer dependency.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn capture(
        &mut self,
        width: u32,
        height: u32,
        cols: SpriteCols<'_>,
        overlay: Option<OverlayQuad>,
        particles: Option<ParticleCols<'_>>,
        text: Option<TextCols<'_>>,
    ) -> Result<Captured, String> {
        let (readback, padded_row) =
            self.encode_capture(width, height, cols, overlay, particles, text)?;
        let (sender, receiver) = std::sync::mpsc::channel();
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|error| format!("poll capture device: {error}"))?;
        receiver
            .recv()
            .map_err(|_| "capture map callback was dropped".to_owned())?
            .map_err(|error| format!("map capture buffer: {error}"))?;
        self.read_back(&readback, padded_row, width, height)
    }

    /// Capture one frame into a new offscreen `rgba8unorm` texture. The map
    /// callback runs from the page's event loop, so the result is awaited.
    ///
    /// As in the native capture, the unorm target blends in gamma space,
    /// unlike the sRGB display path, so semi-transparent content carries a
    /// systematic offset the all-opaque goldens never exercise.
    ///
    /// Per WebGPU the map callback is delivered even on device loss, so the
    /// future needs no timeout: colina-render has no clock source and gains
    /// no timer dependency.
    #[cfg(target_arch = "wasm32")]
    pub async fn capture(
        &mut self,
        width: u32,
        height: u32,
        cols: SpriteCols<'_>,
        overlay: Option<OverlayQuad>,
        particles: Option<ParticleCols<'_>>,
        text: Option<TextCols<'_>>,
    ) -> Result<Captured, String> {
        use std::future::poll_fn;
        use std::sync::{Arc, Mutex};
        use std::task::{Poll, Waker};

        /// Where the buffer map callback leaves its result for the future.
        #[derive(Default)]
        struct MapState {
            result: Option<Result<(), wgpu::BufferAsyncError>>,
            waker: Option<Waker>,
        }

        let (readback, padded_row) =
            self.encode_capture(width, height, cols, overlay, particles, text)?;
        let slice = readback.slice(..);
        let state = Arc::new(Mutex::new(MapState::default()));
        {
            let state = Arc::clone(&state);
            slice.map_async(wgpu::MapMode::Read, move |result| {
                let mut state = state.lock().unwrap_or_else(|poison| poison.into_inner());
                state.result = Some(result);
                if let Some(waker) = state.waker.take() {
                    waker.wake();
                }
            });
        }
        // On WebGPU this is a no-op: the map callback runs from the event loop
        // and wakes the future below.
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|error| format!("poll capture device: {error}"))?;
        poll_fn(|context| {
            let mut state = state.lock().unwrap_or_else(|poison| poison.into_inner());
            match state.result.take() {
                Some(result) => Poll::Ready(result),
                None => {
                    state.waker = Some(context.waker().clone());
                    Poll::Pending
                }
            }
        })
        .await
        .map_err(|error| format!("map capture buffer: {error}"))?;
        self.read_back(&readback, padded_row, width, height)
    }

    /// Draw the frame, then copy it into a readback buffer. Returns that buffer
    /// and its row stride (RGB8 rows are padded to the copy alignment).
    fn encode_capture(
        &mut self,
        width: u32,
        height: u32,
        cols: SpriteCols<'_>,
        overlay: Option<OverlayQuad>,
        particles: Option<ParticleCols<'_>>,
        text: Option<TextCols<'_>>,
    ) -> Result<(wgpu::Buffer, u32), String> {
        if self.format != wgpu::TextureFormat::Rgba8Unorm {
            return Err(format!(
                "capture needs a renderer with an rgba8unorm target, this one draws {:?}",
                self.format
            ));
        }
        if width == 0 || height == 0 {
            return Err("capture target has a zero dimension".to_owned());
        }
        // An oversize target would be a wgpu validation error, which reaches
        // the default handler as a panic; report it instead.
        let max_dimension = self.device.limits().max_texture_dimension_2d;
        if !texture_within(width, height, max_dimension) {
            return Err(format!(
                "capture target is {width}x{height}, the device allows at most {max_dimension} per dimension"
            ));
        }

        let extent = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("capture target"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let target = texture.create_view(&wgpu::TextureViewDescriptor::default());
        self.render(
            Target {
                view: &target,
                width,
                height,
            },
            cols,
            overlay,
            particles,
            text,
            None,
        )?;

        let padded_row = readback_stride(width);
        let readback_size = u64::from(padded_row) * u64::from(height);
        // The readback buffer is created at the padded size: past the device
        // cap that is a wgpu validation error, which would panic.
        let limit = self.device.limits().max_buffer_size;
        if !buffer_within(readback_size, limit) {
            return Err(format!(
                "capture readback buffer needs {readback_size} bytes but the device allows {limit}"
            ));
        }
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("capture readback"),
            size: readback_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("capture copy"),
            });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_row),
                    rows_per_image: Some(height),
                },
            },
            extent,
        );
        self.queue.submit(Some(encoder.finish()));
        Ok((readback, padded_row))
    }

    /// Copy the mapped rows into a tightly packed RGBA8 buffer.
    fn read_back(
        &self,
        readback: &wgpu::Buffer,
        padded_row: u32,
        width: u32,
        height: u32,
    ) -> Result<Captured, String> {
        let slice = readback.slice(..);
        let data = slice
            .get_mapped_range()
            .map_err(|error| format!("read mapped capture buffer: {error}"))?;
        let row_bytes = width as usize * 4;
        let mut rgba = Vec::with_capacity(row_bytes * height as usize);
        for row in 0..height as usize {
            let start = row * padded_row as usize;
            rgba.extend_from_slice(&data[start..start + row_bytes]);
        }
        drop(data);
        readback.unmap();
        Ok(Captured {
            width,
            height,
            rgba,
            backend: self.backend_name(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn readback_rows_are_padded_to_the_copy_alignment() {
        let alignment = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        assert_eq!(readback_stride(1), alignment);
        assert_eq!(
            readback_stride(64),
            alignment,
            "64 RGBA8 pixels are 256 bytes"
        );
        assert_eq!(readback_stride(65), 2 * alignment);
    }

    #[test]
    fn a_capture_target_at_the_device_limit_fits_but_one_pixel_over_does_not() {
        let limit = 8192;
        assert!(texture_within(limit, limit, limit));
        assert!(!texture_within(limit + 1, limit, limit));
        assert!(!texture_within(limit, limit + 1, limit));
    }

    #[test]
    fn a_readback_at_the_device_limit_fits_but_one_row_over_does_not() {
        let row = u64::from(readback_stride(1));
        let limit = row * 64;
        assert!(buffer_within(row * 64, limit));
        assert!(!buffer_within(row * 65, limit));
    }
}
