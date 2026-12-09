//! The fixed colours every colina viewport paints with.

/// Framebuffer clear colour (`r`, `g`, `b`, `a`) as `wgpu::Color` takes it.
/// The value is #19191B — the editor's canvas token — so the viewport stage
/// matches the panels around it; the same bytes land on an unorm target and
/// on an sRGB target (linearized here, encoded back by the hardware).
pub const CLEAR_COLOR: (f64, f64, f64, f64) = (25.0 / 255.0, 25.0 / 255.0, 27.0 / 255.0, 1.0);

/// `team` -> rgb. Team 0 is blue, team 1 red, and every other team is the
/// yellow the selection ring uses.
pub fn team_color(team: u8) -> (f32, f32, f32) {
    match team {
        0 => (0.212, 0.541, 0.867),
        1 => (0.886, 0.294, 0.290),
        _ => (1.0, 0.827, 0.239),
    }
}

/// `team` -> linear rgb, the space the shader multiplies and blends in.
pub fn team_color_linear(team: u8) -> (f32, f32, f32) {
    srgb_to_linear(team_color(team))
}

/// One sRGB channel -> linear. Exact IEEE ops plus `libm::powf`, so native
/// and wasm pack the same bits (redline 4).
pub fn srgb_to_linear_channel(channel: f32) -> f32 {
    if channel <= 0.04045 {
        channel / 12.92
    } else {
        libm::powf((channel + 0.055) / 1.055, 2.4)
    }
}

/// sRGB rgb -> linear rgb.
pub fn srgb_to_linear(rgb: (f32, f32, f32)) -> (f32, f32, f32) {
    (
        srgb_to_linear_channel(rgb.0),
        srgb_to_linear_channel(rgb.1),
        srgb_to_linear_channel(rgb.2),
    )
}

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
