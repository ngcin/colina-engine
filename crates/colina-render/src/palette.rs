//! The fixed colours every colina viewport paints with.
//!
//! The sRGB transfer functions and the team colours live in the engine core
//! (`colina_engine::color`); this module forwards them so a renderer keeps one
//! import for the palette and the clear colour.

pub use colina_engine::color::{
    srgb_to_linear, srgb_to_linear_channel, team_color, team_color_linear,
};

/// Framebuffer clear colour (`r`, `g`, `b`, `a`) as `wgpu::Color` takes it.
/// The value is #19191B — the editor's canvas token — so the viewport stage
/// matches the panels around it; the same bytes land on an unorm target and
/// on an sRGB target (linearized here, encoded back by the hardware).
pub const CLEAR_COLOR: (f64, f64, f64, f64) = (25.0 / 255.0, 25.0 / 255.0, 27.0 / 255.0, 1.0);

/// The clear colour in linear space, for a target whose format is sRGB (the
/// hardware encodes it back to [`CLEAR_COLOR`]).
pub fn clear_color_linear() -> (f64, f64, f64, f64) {
    fn channel(value: f64) -> f64 {
        if value <= 0.04045 {
            value / 12.92
        } else {
            libm::pow((value + 0.055) / 1.055, 2.4)
        }
    }
    (
        channel(CLEAR_COLOR.0),
        channel(CLEAR_COLOR.1),
        channel(CLEAR_COLOR.2),
        CLEAR_COLOR.3,
    )
}

/// The byte an `rgba8unorm` target stores for one 0..=1 channel.
pub fn unorm8(channel: f32) -> u8 {
    (channel.clamp(0.0, 1.0) * 255.0).round() as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn srgb_midpoint_maps_to_the_linear_midpoint() {
        // 128/255 sRGB is 0.2159 linear, not 0.502: the test that catches a
        // missing sRGB conversion.
        let linear = srgb_to_linear_channel(128.0 / 255.0);
        assert!(
            (linear - 0.2159).abs() < 1e-4,
            "128 gray became {linear}, expected about 0.2159"
        );
    }

    #[test]
    fn team_colors_are_the_linear_images_of_the_display_colors() {
        for team in 0..=2 {
            let display = team_color(team);
            let linear = team_color_linear(team);
            for (display, linear) in [display.0, display.1, display.2]
                .into_iter()
                .zip([linear.0, linear.1, linear.2])
            {
                assert!((linear - srgb_to_linear_channel(display)).abs() < 1e-6);
            }
        }
    }
}
