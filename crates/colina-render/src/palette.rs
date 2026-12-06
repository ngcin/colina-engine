//! The fixed colours every colina viewport paints with.

/// Framebuffer clear colour (`r`, `g`, `b`, `a`) as `wgpu::Color` takes it.
pub const CLEAR_COLOR: (f64, f64, f64, f64) = (0.055, 0.063, 0.078, 1.0);

/// `team` -> rgb. Team 0 is blue, team 1 red, and every other team is the
/// yellow the selection ring uses.
pub fn team_color(team: u8) -> (f32, f32, f32) {
    match team {
        0 => (0.212, 0.541, 0.867),
        1 => (0.886, 0.294, 0.290),
        _ => (1.0, 0.827, 0.239),
    }
}

/// The byte an `rgba8unorm` target stores for one 0..=1 channel.
pub fn unorm8(channel: f32) -> u8 {
    (channel.clamp(0.0, 1.0) * 255.0).round() as u8
}
