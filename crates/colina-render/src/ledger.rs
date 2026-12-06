//! GPU resource ledger: how many GPU objects the renderer created and still
//! owns, by kind. A play session has to leave these counts where it found
//! them, so every handle the renderer creates is wrapped: the wrapper counts
//! up on creation and down on drop, and a replacement is simply the old
//! handle dropping.
//!
//! The wrapper knows no wgpu type, so it compiles and tests on every target;
//! the renderer instantiates it.

use std::cell::Cell;
use std::fmt;
use std::ops::{Deref, DerefMut};
use std::rc::Rc;

use colina_engine::GpuCounts;

/// The kinds of GPU object the renderer creates, one per field of [`GpuCounts`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuKind {
    Buffer,
    BindGroup,
    BindGroupLayout,
    PipelineLayout,
    RenderPipeline,
    ShaderModule,
    Texture,
    TextureView,
    Sampler,
}

impl GpuKind {
    fn slot(self, counts: &mut GpuCounts) -> &mut u32 {
        match self {
            Self::Buffer => &mut counts.buffers,
            Self::BindGroup => &mut counts.bind_groups,
            Self::BindGroupLayout => &mut counts.bind_group_layouts,
            Self::PipelineLayout => &mut counts.pipeline_layouts,
            Self::RenderPipeline => &mut counts.render_pipelines,
            Self::ShaderModule => &mut counts.shader_modules,
            Self::Texture => &mut counts.textures,
            Self::TextureView => &mut counts.texture_views,
            Self::Sampler => &mut counts.samplers,
        }
    }
}

/// One counter set, shared between the renderer and every wrapper it handed out.
#[derive(Clone, Default)]
pub struct GpuLedger(Rc<Cell<GpuCounts>>);

impl GpuLedger {
    /// Live objects by kind.
    pub fn counts(&self) -> GpuCounts {
        self.0.get()
    }

    /// Wrap `value` as one live object of its kind.
    pub fn track<T>(self, kind: GpuKind, value: T) -> Tracked<T> {
        self.bump(kind, 1);
        Tracked {
            value,
            ledger: self,
            kind,
        }
    }

    fn bump(&self, kind: GpuKind, delta: i32) {
        let mut counts = self.0.get();
        // Every wrapper is counted up before it can drop, so the sum never
        // goes below zero; saturating keeps a stray drop from wrapping.
        *kind.slot(&mut counts) = kind.slot(&mut counts).saturating_add_signed(delta);
        self.0.set(counts);
    }
}

/// A GPU handle the ledger counts for as long as it lives.
pub struct Tracked<T> {
    value: T,
    ledger: GpuLedger,
    kind: GpuKind,
}

impl<T> Deref for Tracked<T> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.value
    }
}

impl<T> DerefMut for Tracked<T> {
    fn deref_mut(&mut self) -> &mut T {
        &mut self.value
    }
}

impl<T> Drop for Tracked<T> {
    fn drop(&mut self) {
        self.ledger.bump(self.kind, -1);
    }
}

impl<T> fmt::Debug for Tracked<T>
where
    T: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Tracked")
            .field("value", &self.value)
            .field("kind", &self.kind)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const KINDS: [GpuKind; 9] = [
        GpuKind::Buffer,
        GpuKind::BindGroup,
        GpuKind::BindGroupLayout,
        GpuKind::PipelineLayout,
        GpuKind::RenderPipeline,
        GpuKind::ShaderModule,
        GpuKind::Texture,
        GpuKind::TextureView,
        GpuKind::Sampler,
    ];

    /// `counts` with exactly one object of `kind` and nothing else.
    fn one(kind: GpuKind) -> GpuCounts {
        let mut counts = GpuCounts::default();
        *kind.slot(&mut counts) = 1;
        counts
    }

    #[test]
    fn every_kind_counts_from_creation_to_drop() {
        for kind in KINDS {
            let ledger = GpuLedger::default();
            let held = ledger.clone().track(kind, ());
            assert_eq!(ledger.counts(), one(kind), "{kind:?} is live while held");
            drop(held);
            assert_eq!(
                ledger.counts(),
                GpuCounts::default(),
                "{kind:?} is gone once dropped"
            );
        }
    }

    #[test]
    fn a_replacement_and_a_move_keep_the_count() {
        struct Owner {
            buffer: Tracked<u32>,
        }
        let ledger = GpuLedger::default();
        let mut owner = Owner {
            buffer: ledger.clone().track(GpuKind::Buffer, 1),
        };
        // a grown buffer: the new handle is counted up before the assignment
        // drops the old one, so the count nets to one
        owner.buffer = ledger.clone().track(GpuKind::Buffer, 2);
        assert_eq!(ledger.counts(), one(GpuKind::Buffer));
        assert_eq!(
            *owner.buffer, 2,
            "the wrapped value is reached through the wrapper"
        );
        let Owner { buffer } = owner; // moving the wrapper is not a drop
        assert_eq!(ledger.counts(), one(GpuKind::Buffer));
        drop(buffer);
        assert_eq!(ledger.counts(), GpuCounts::default());
    }

    #[test]
    fn kinds_never_bleed_into_each_other() {
        let ledger = GpuLedger::default();
        let buffer = ledger.clone().track(GpuKind::Buffer, ());
        let group = ledger.clone().track(GpuKind::BindGroup, ());
        let pipeline = ledger.clone().track(GpuKind::RenderPipeline, ());
        assert_eq!(
            ledger.counts(),
            GpuCounts {
                buffers: 1,
                bind_groups: 1,
                bind_group_layouts: 0,
                pipeline_layouts: 0,
                render_pipelines: 1,
                shader_modules: 0,
                ..GpuCounts::default()
            }
        );
        drop(group);
        assert_eq!(ledger.counts().bind_groups, 0);
        drop((buffer, pipeline));
        assert_eq!(ledger.counts(), GpuCounts::default());
    }
}
