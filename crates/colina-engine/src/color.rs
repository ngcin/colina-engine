//! sRGB color conversion shared by the engine core and every renderer.
//!
//! Sprite colors are authored as display sRGB bytes; the sprite pipeline
//! multiplies and blends in linear space, so each channel goes through the
//! transfer function below. The 8-bit form reads a table computed once with
//! the pure-Rust `libm` crate, so native and wasm pack the same bits and the
//! per-tick column refresh never runs a `powf` per sprite.

use std::sync::OnceLock;

use crate::components::SpriteColor;

/// Linear value of one display sRGB channel byte, read from the 256-entry
/// table.
pub fn srgb8_to_linear(value: u8) -> f32 {
    srgb8_table()[value as usize]
}

fn srgb8_table() -> &'static [f32; 256] {
    static TABLE: OnceLock<[f32; 256]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = [0.0; 256];
        for (value, slot) in table.iter_mut().enumerate() {
            *slot = srgb_to_linear_channel(value as f32 / 255.0);
        }
        table
    })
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

/// `team` -> rgb. Team 0 is blue, team 1 red, and every other team is the
/// yellow the selection ring uses.
pub fn team_color(team: u8) -> (f32, f32, f32) {
    match team {
        0 => (0.212, 0.541, 0.867),
        1 => (0.886, 0.294, 0.290),
        _ => (1.0, 0.827, 0.239),
    }
}

/// `team` -> linear rgb, the space the sprite shader multiplies and blends in.
///
/// The three values are precomputed, so a column refresh that gives every
/// solid sprite its team color runs no `powf` per row; the table is built by
/// the same transfer function the display colors always went through, so the
/// values stay bit-for-bit what the renderer used to compute.
pub fn team_color_linear(team: u8) -> (f32, f32, f32) {
    fn table() -> &'static [(f32, f32, f32); 3] {
        static TABLE: OnceLock<[(f32, f32, f32); 3]> = OnceLock::new();
        TABLE.get_or_init(|| {
            let mut table = [(0.0, 0.0, 0.0); 3];
            for (team, slot) in table.iter_mut().enumerate() {
                *slot = srgb_to_linear(team_color(team as u8));
            }
            table
        })
    }
    match team {
        0 => table()[0],
        1 => table()[1],
        _ => table()[2],
    }
}

/// Final linear RGBA of one sprite color: every rgb channel through the
/// table, alpha kept as a straight `0..=1` opacity.
pub fn sprite_color_linear(color: SpriteColor) -> [f32; 4] {
    [
        srgb8_to_linear(color.r),
        srgb8_to_linear(color.g),
        srgb8_to_linear(color.b),
        f32::from(color.a) / 255.0,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_table_is_the_transfer_function_of_every_byte() {
        for value in 0..=255u8 {
            let expected = srgb_to_linear_channel(f32::from(value) / 255.0);
            assert_eq!(
                srgb8_to_linear(value).to_bits(),
                expected.to_bits(),
                "table entry {value} must equal the transfer function"
            );
        }
        assert_eq!(srgb8_to_linear(0), 0.0, "black stays black");
        assert_eq!(srgb8_to_linear(255), 1.0, "white stays white");
    }

    #[test]
    fn the_mid_gray_is_linear_dark() {
        let linear = srgb8_to_linear(128);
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
                assert_eq!(linear.to_bits(), srgb_to_linear_channel(display).to_bits());
            }
        }
    }

    #[test]
    fn a_sprite_color_keeps_alpha_as_opacity() {
        let color = SpriteColor {
            r: 255,
            g: 0,
            b: 128,
            a: 128,
        };
        let linear = sprite_color_linear(color);
        assert_eq!(linear[0], 1.0);
        assert_eq!(linear[1], 0.0);
        assert_eq!(linear[2], srgb8_to_linear(128));
        assert_eq!(linear[3], 128.0 / 255.0);
    }
}
