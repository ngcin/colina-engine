//! Play-exit texture accounting.
//!
//! The host itself uploads textures while a play session runs, so the exit
//! reading carries those objects on top of the entry reading. Shifting the
//! entry reading by the session's net upload count lets the existing
//! reconciliation compare the two readings against the same baseline.
//!
//! No wasm or GPU type is involved, so native tests pin the arithmetic.

use colina_engine::GpuCounts;

/// Shift the entry GPU readings by `net_textures`, the number of texture
/// assets the host bound during a play session.
///
/// One bound texture is one texture, one view, one sampler and one bind group;
/// every other category stays as it was. A negative net (the host can unload
/// texture slots during a session, so it may end with fewer bound textures than
/// it started) saturates each shifted count at zero.
pub(crate) fn shift_for_uploads(enter: GpuCounts, net_textures: i64) -> GpuCounts {
    fn shift(count: u32, delta: i64) -> u32 {
        let shifted = i64::from(count).saturating_add(delta).max(0);
        u32::try_from(shifted).unwrap_or(u32::MAX)
    }

    GpuCounts {
        textures: shift(enter.textures, net_textures),
        texture_views: shift(enter.texture_views, net_textures),
        samplers: shift(enter.samplers, net_textures),
        bind_groups: shift(enter.bind_groups, net_textures),
        ..enter
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn readings() -> GpuCounts {
        GpuCounts {
            buffers: 3,
            bind_groups: 3,
            bind_group_layouts: 2,
            pipeline_layouts: 1,
            render_pipelines: 1,
            shader_modules: 1,
            textures: 2,
            texture_views: 2,
            samplers: 2,
        }
    }

    #[test]
    fn no_net_upload_keeps_the_entry_reading() {
        assert_eq!(shift_for_uploads(readings(), 0), readings());
    }

    #[test]
    fn uploads_shift_exactly_the_four_texture_categories() {
        let shifted = shift_for_uploads(readings(), 3);
        assert_eq!(shifted.textures, 5);
        assert_eq!(shifted.texture_views, 5);
        assert_eq!(shifted.samplers, 5);
        assert_eq!(shifted.bind_groups, 6);
        assert_eq!(shifted.buffers, 3);
        assert_eq!(shifted.bind_group_layouts, 2);
        assert_eq!(shifted.pipeline_layouts, 1);
        assert_eq!(shifted.render_pipelines, 1);
        assert_eq!(shifted.shader_modules, 1);
    }

    #[test]
    fn a_negative_net_saturates_at_zero() {
        let shifted = shift_for_uploads(readings(), -5);
        assert_eq!(shifted.textures, 0);
        assert_eq!(shifted.texture_views, 0);
        assert_eq!(shifted.samplers, 0);
        assert_eq!(shifted.bind_groups, 0);
        assert_eq!(shifted.buffers, 3);
        assert_eq!(shifted.bind_group_layouts, 2);
    }
}
