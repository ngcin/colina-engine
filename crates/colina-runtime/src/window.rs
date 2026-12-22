//! Window size math shared by the native runner's resize paths.

/// The device pixel ratio cap, matching the web host's `MAX_DPR`.
pub(crate) const MAX_SCALE_FACTOR: f64 = 2.0;

/// A usable raw scale factor: non-finite or non-positive values fall back
/// to 1.
pub(crate) fn safe_scale(scale_factor: f64) -> f64 {
    if scale_factor.is_finite() && scale_factor > 0.0 {
        scale_factor
    } else {
        1.0
    }
}

/// The scale factor used for surfaces and the panel layer: capped at 2, with
/// unusable values falling back to 1.
pub(crate) fn capped_scale(scale_factor: f64) -> f64 {
    safe_scale(scale_factor).min(MAX_SCALE_FACTOR)
}

/// Backing-store pixels for a logical window size; the scale factor is
/// capped at 2, as the web host caps `devicePixelRatio`.
pub(crate) fn surface_size(logical: (f64, f64), scale_factor: f64) -> (u32, u32) {
    let scale = capped_scale(scale_factor);
    let pixel = |value: f64| -> u32 {
        if !value.is_finite() || value <= 0.0 {
            return 1;
        }
        (value * scale).round().clamp(1.0, f64::from(u32::MAX)) as u32
    };
    (pixel(logical.0), pixel(logical.1))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn surface_size_at_one_times_is_the_logical_size() {
        assert_eq!(surface_size((1280.0, 720.0), 1.0), (1280, 720));
    }

    #[test]
    fn surface_size_at_two_times_doubles_the_logical_size() {
        assert_eq!(surface_size((1280.0, 720.0), 2.0), (2560, 1440));
    }

    #[test]
    fn surface_size_caps_three_times_at_two() {
        assert_eq!(surface_size((1280.0, 720.0), 3.0), (2560, 1440));
    }

    #[test]
    fn surface_size_falls_back_on_unusable_inputs() {
        assert_eq!(surface_size((1280.0, 720.0), f64::NAN), (1280, 720));
        assert_eq!(surface_size((1280.0, 720.0), -2.0), (1280, 720));
        assert_eq!(surface_size((0.0, -4.0), 2.0), (1, 1));
        assert_eq!(surface_size((f64::INFINITY, f64::NAN), 1.0), (1, 1));
    }
}
