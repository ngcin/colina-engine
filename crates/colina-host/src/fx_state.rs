//! Host-owned presentation particles: one pool per play session.
//!
//! The pool is display data: the host steps it by its own frame delta (frozen
//! while the document is paused), drains the bursts the tick queued and hands
//! the columns to the renderer. It is dropped when the session ends, and a
//! loaded save rebuilds it from zero.

use colina_engine::{EngineWorld, ParticleCols};
use colina_fx::ParticlePool;

/// The running session's particle pool and its queue-drop counter.
pub struct FxState {
    pool: ParticlePool,
    /// Particles refused by a full engine burst queue since the pool was made.
    queue_dropped: u64,
}

impl FxState {
    /// A fresh pool for one session. The seed is the session world's seed, so
    /// the same run of script calls paints the same particles.
    pub fn new(seed: u64) -> Self {
        Self {
            pool: ParticlePool::new(seed),
            queue_dropped: 0,
        }
    }

    /// One host frame: advance the pool by `dt` when the document runs (a
    /// paused frame passes `None`, so the particles keep their place), then
    /// drain the bursts the tick queued. A drained burst shows this frame at
    /// its starting position; it moves from the next step on.
    pub fn frame(&mut self, world: &mut EngineWorld, dt: Option<f32>) {
        if let Some(dt) = dt {
            self.pool.step(dt);
        }
        let (bursts, dropped) = world.take_fx_bursts();
        self.queue_dropped += dropped;
        for burst in &bursts {
            self.pool.burst(burst.x, burst.y, burst);
        }
    }

    /// This frame's columns for the renderer.
    pub fn cols(&mut self) -> ParticleCols<'_> {
        self.pool.cols()
    }

    /// Particles alive and particles dropped since the session started. Both
    /// the pool cap and a full burst queue count in particles.
    pub fn counts(&self) -> (usize, u64) {
        let (alive, dropped) = self.pool.counts();
        (alive, dropped + self.queue_dropped)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use colina_engine::{FxBurstOptions, ScriptApi};

    fn burst(world: &mut EngineWorld, count: f64) -> bool {
        world.api_fx_burst(
            10.0,
            20.0,
            Some(FxBurstOptions {
                count: Some(count),
                ..FxBurstOptions::default()
            }),
        )
    }

    #[test]
    fn a_frame_drains_queued_bursts_into_the_pool() {
        let mut world = EngineWorld::new();
        assert!(burst(&mut world, 16.0));
        let mut fx = FxState::new(world.seed());
        assert_eq!(fx.counts(), (0, 0), "nothing drains before the frame");
        fx.frame(&mut world, Some(0.05));
        assert_eq!(fx.counts(), (16, 0));
        assert_eq!(fx.cols().x.len(), 16);
        assert!(world.take_fx_bursts().0.is_empty(), "the queue is drained");
    }

    #[test]
    fn a_paused_frame_drains_without_moving_the_particles() {
        let mut world = EngineWorld::new();
        assert!(burst(&mut world, 8.0));
        let mut fx = FxState::new(world.seed());
        fx.frame(&mut world, None);
        assert_eq!(fx.counts(), (8, 0));
        {
            let cols = fx.cols();
            assert!(
                cols.x.iter().all(|x| *x == 10.0) && cols.y.iter().all(|y| *y == 20.0),
                "a paused burst stays at its origin"
            );
        }
        // One second of running time is longer than any default lifetime:
        // every particle from that burst is gone.
        fx.frame(&mut world, Some(1.0));
        assert_eq!(fx.counts(), (0, 0));
    }

    #[test]
    fn a_rebuilt_pool_starts_from_zero() {
        let mut world = EngineWorld::new();
        assert!(burst(&mut world, 32.0));
        let mut fx = FxState::new(world.seed());
        fx.frame(&mut world, Some(0.01));
        assert_eq!(fx.counts(), (32, 0));
        fx = FxState::new(world.seed());
        assert_eq!(fx.counts(), (0, 0), "a new session starts empty");
    }
}
