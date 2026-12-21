//! Host-owned scale-layer pools: one set per play session.
//!
//! The pools are display data: the host drains the swarm combat events the
//! tick queued, steps corpses and floats by its own frame delta (frozen while
//! the document is paused) and asks the engine for the current health-bar
//! buffer every frame. Nothing here enters the ECS, the digest or a save; a
//! new session, Stop and a loaded save rebuild it from zero.

use colina_engine::{
    EngineWorld, ScaleCols, SpriteCols, SwarmBar, SwarmBarScratch, SwarmEventKind,
};
use colina_fx::{BarQuads, FloatTexts, GhostRing};

/// The running session's scale-layer pools and the reused bar buffer.
pub struct ScaleState {
    bars: BarQuads,
    ghosts: GhostRing,
    floats: FloatTexts,
    /// The damaged live members from the last [`Self::frame`], reused across
    /// frames so the query allocates nothing once warm.
    bars_buf: Vec<SwarmBar>,
    /// Row-indexed scratch for the health-bar fill, reused across frames.
    bar_scratch: SwarmBarScratch,
    /// Swarm events refused by a full engine queue since the session started.
    queue_dropped: u64,
}

impl ScaleState {
    /// Fresh empty pools for one session. The seed is the session world's
    /// seed, so the same events paint the same numbers and corpses.
    pub fn new(seed: u64) -> Self {
        Self {
            bars: BarQuads::new(),
            ghosts: GhostRing::new(),
            floats: FloatTexts::new(seed),
            bars_buf: Vec::new(),
            bar_scratch: SwarmBarScratch::new(),
            queue_dropped: 0,
        }
    }

    /// One host frame: drain the swarm events the tick queued into the float
    /// and corpse pools, step both pools by `dt` when the document runs (a
    /// paused frame passes `None`, so the pools keep their place), then
    /// refresh the health-bar buffer from the live members.
    pub fn frame(&mut self, world: &mut EngineWorld, dt: Option<f32>) {
        let (events, dropped) = world.take_swarm_events();
        self.queue_dropped += dropped;
        for event in events {
            match event.kind {
                SwarmEventKind::Damage => {
                    self.floats.push(event.x, event.y, event.amount, event.team);
                }
                SwarmEventKind::Death => {
                    self.ghosts.push(event.x, event.y, event.team);
                }
                SwarmEventKind::Leak => {
                    // A leaked member leaves no float and no corpse; its zero
                    // hp also keeps it out of the health-bar buffer.
                }
            }
        }
        if let Some(dt) = dt {
            self.ghosts.step(dt);
            self.floats.step(dt);
        }
        world.fill_swarm_bars_with_scratch(&mut self.bar_scratch, &mut self.bars_buf);
    }

    /// Pack this frame's health-bar quads from the sprite columns.
    pub fn pack(&mut self, cols: &SpriteCols<'_>) {
        self.bars.pack(&self.bars_buf, cols);
    }

    /// This frame's two scale runs: fading corpses first, health bars second.
    pub fn cols(&mut self) -> ScaleCols<'_> {
        ScaleCols {
            ghosts: self.ghosts.cols(),
            bars: self.bars.cols(),
        }
    }

    /// Test-only readout: bars drawn by the last pack, live corpses, live
    /// floats, and dropped items since the session started (full queues and
    /// pool caps). The sample batch may surface it in Stats.
    #[cfg(test)]
    pub fn counts(&self) -> (usize, usize, usize, u64) {
        let (bars_drawn, bars_dropped, _) = self.bars.counts();
        let (ghosts_alive, _) = self.ghosts.counts();
        let (floats_alive, floats_dropped, _) = self.floats.counts();
        (
            bars_drawn,
            ghosts_alive,
            floats_alive,
            self.queue_dropped + bars_dropped + floats_dropped,
        )
    }

    /// The float pool, so the text state can lay its numbers out.
    pub fn floats_mut(&mut self) -> &mut FloatTexts {
        &mut self.floats
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use colina_engine::components::{SwarmMember, SwarmProfile, Team};
    use colina_engine::identity::OrderSerial;
    use colina_engine::ordering::RenderOrder;
    use colina_engine::transform::{GlobalTransform, LocalTransform};
    use colina_engine::{SwarmEvent, SwarmEvents, TextQuad, SWARM_EVENT_CAPACITY};
    use colina_fx::FLOAT_LIFE;
    use glam::Vec2;

    fn event(kind: SwarmEventKind) -> SwarmEvent {
        SwarmEvent {
            kind,
            x: 10.0,
            y: 20.0,
            amount: 5.0,
            team: 0,
            profile: 1,
        }
    }

    fn push_event(world: &mut EngineWorld, event: SwarmEvent) -> bool {
        world.world_mut().resource_mut::<SwarmEvents>().push(event)
    }

    fn float_quad() -> TextQuad {
        TextQuad {
            x0: 0.0,
            y0: 0.0,
            x1: 6.0,
            y1: 10.0,
            page: 0,
            atlas: [0.0, 0.0, 6.0, 10.0],
            color: [1.0; 4],
        }
    }

    #[test]
    fn events_land_in_the_float_and_corpse_pools() {
        let mut world = EngineWorld::with_seed(1);
        let mut scale = ScaleState::new(world.seed());
        assert!(push_event(&mut world, event(SwarmEventKind::Damage)));
        assert!(push_event(&mut world, event(SwarmEventKind::Death)));
        scale.frame(&mut world, Some(0.01));
        assert_eq!(scale.counts(), (0, 1, 1, 0));
        assert!(world.take_swarm_events().0.is_empty(), "the queue drained");
        assert_eq!(scale.floats.pending_layout().count(), 1);
        let ghosts = scale.ghosts.cols();
        assert_eq!(ghosts.x, [10.0]);
        assert_eq!(ghosts.y, [20.0]);
        // The float carries the formatted damage amount.
        let (index, text) = scale.floats.pending_layout().next().expect("one float");
        assert_eq!((index, text), (0, "5"));
    }

    #[test]
    fn a_paused_frame_drains_events_without_stepping_the_pools() {
        let mut world = EngineWorld::with_seed(2);
        let mut scale = ScaleState::new(world.seed());
        assert!(push_event(&mut world, event(SwarmEventKind::Damage)));
        assert!(push_event(&mut world, event(SwarmEventKind::Death)));
        scale.frame(&mut world, None);
        assert_eq!(scale.counts(), (0, 1, 1, 0), "events still drain");
        assert!(scale.floats.pending_layout().count() == 1 && scale.ghosts.alive() == 1);
        // Lay the float out so its anchor and fade are observable.
        scale.floats.store_layout(0, &[float_quad()]);
        assert_eq!(scale.floats.quads().len(), 2, "outline then glyph");
        let before_outline = scale.floats.quads()[0];
        let before = scale.floats.quads()[1];
        let ghosts_before = scale.ghosts.cols().color[0][3];
        assert_eq!(ghosts_before, 1.0, "a fresh corpse keeps full alpha");
        scale.frame(&mut world, None);
        assert_eq!(
            scale.floats.quads()[1],
            before,
            "a paused frame freezes floats"
        );
        assert_eq!(scale.floats.quads()[0], before_outline);
        assert_eq!(scale.ghosts.cols().color[0][3], 1.0);

        let half_life = FLOAT_LIFE / 2.0;
        scale.frame(&mut world, Some(half_life));
        let after = scale.floats.quads()[1];
        assert_eq!(after.x0, before.x0);
        assert!(after.y0 < before.y0, "a running frame lifts the number");
        assert!(
            (after.color[3] - 0.5).abs() < 1e-6,
            "half the lifetime elapsed"
        );
        let outline = scale.floats.quads()[0];
        assert!((outline.color[3] - 0.85 * 0.5).abs() < 1e-6);
        assert_eq!(outline.x0, after.x0 + 1.5);
        assert_eq!(outline.y0, after.y0 + 1.5);
        let ghost_alpha = 1.0 - half_life / colina_fx::GHOST_LIFE;
        assert!((scale.ghosts.cols().color[0][3] - ghost_alpha).abs() < 1e-6);
        scale.frame(&mut world, Some(FLOAT_LIFE));
        assert_eq!(scale.counts(), (0, 0, 0, 0), "both pools expired");
    }

    fn damaged_member_world() -> EngineWorld {
        let mut world = EngineWorld::with_seed(3);
        let profile = SwarmProfile {
            health: 10.0,
            ..SwarmProfile::DEFAULT
        };
        world.world_mut().spawn((OrderSerial(100), profile));
        let local = LocalTransform::from_translation(Vec2::new(50.0, 60.0));
        world.world_mut().spawn((
            local,
            GlobalTransform::from_local(local),
            RenderOrder::default(),
            OrderSerial(1),
            Team(0),
            SwarmMember {
                profile: 100,
                hp: 5.0,
                cooldown: 0,
            },
        ));
        world.refresh_sprites();
        world
    }

    #[test]
    fn a_frame_refreshes_the_bar_buffer_and_pack_draws_it() {
        let mut world = damaged_member_world();
        let mut scale = ScaleState::new(world.seed());
        scale.frame(&mut world, Some(0.01));
        assert_eq!(scale.bars_buf.len(), 1, "one damaged live member");
        assert_eq!(scale.bars_buf[0].row, 0);
        assert_eq!(scale.bars_buf[0].ratio, 0.5);
        assert_eq!(scale.bars_buf[0].team, 0);
        assert_eq!(scale.counts(), (0, 0, 0, 0), "nothing drawn before pack");

        let cols = world.sprites().cols();
        scale.pack(&cols);
        assert_eq!(scale.counts(), (1, 0, 0, 0));
        let output = scale.cols();
        assert_eq!(output.bars.x.len(), 2, "plate plus fill");
        assert!(output.ghosts.x.is_empty());
        // Plate and fill sit above the member's centre.
        assert_eq!(output.bars.y[0], 60.0 - colina_fx::BAR_LIFT);
    }

    fn fill_queue(world: &mut EngineWorld) {
        for _ in 0..SWARM_EVENT_CAPACITY {
            assert!(push_event(world, event(SwarmEventKind::Death)));
        }
    }

    #[test]
    fn queue_drops_accumulate_across_frames() {
        let mut world = EngineWorld::with_seed(4);
        let mut scale = ScaleState::new(world.seed());
        fill_queue(&mut world);
        assert!(!push_event(&mut world, event(SwarmEventKind::Death)));
        assert!(!push_event(&mut world, event(SwarmEventKind::Death)));
        scale.frame(&mut world, None);
        assert_eq!(scale.counts().3, 2, "two events the queue refused");
        assert_eq!(scale.counts().1, colina_fx::GHOST_CAP, "the ring is full");

        fill_queue(&mut world);
        for _ in 0..3 {
            assert!(!push_event(&mut world, event(SwarmEventKind::Death)));
        }
        scale.frame(&mut world, None);
        assert_eq!(scale.counts().3, 5, "the queue drop count keeps adding");
        assert_eq!(scale.counts().1, colina_fx::GHOST_CAP);
    }

    #[test]
    fn a_rebuilt_state_starts_empty() {
        let mut world = damaged_member_world();
        let mut scale = ScaleState::new(world.seed());
        push_event(&mut world, event(SwarmEventKind::Death));
        scale.frame(&mut world, Some(0.01));
        assert_eq!(scale.counts(), (0, 1, 0, 0));
        scale = ScaleState::new(world.seed());
        assert_eq!(scale.counts(), (0, 0, 0, 0));
        assert!(scale.bars_buf.is_empty());
        let cols = world.sprites().cols();
        scale.pack(&cols);
        assert!(scale.cols().bars.x.is_empty());
    }

    #[test]
    fn bar_scratch_follows_structural_changes_and_resets_with_a_new_session() {
        let mut world = damaged_member_world();
        let local = LocalTransform::from_translation(Vec2::new(70.0, 80.0));
        world.world_mut().spawn((
            local,
            GlobalTransform::from_local(local),
            RenderOrder::default(),
            OrderSerial(2),
            Team(1),
            SwarmMember {
                profile: 100,
                hp: 2.5,
                cooldown: 0,
            },
        ));
        world.refresh_sprites();
        let mut scale = ScaleState::new(world.seed());
        scale.frame(&mut world, None);
        assert_eq!(scale.bars_buf.len(), 2);
        assert_eq!(
            scale.bars_buf.iter().map(|bar| bar.row).collect::<Vec<_>>(),
            vec![0, 1]
        );

        let first = world
            .world()
            .iter_entities()
            .find(|entity| {
                entity
                    .get::<OrderSerial>()
                    .is_some_and(|serial| serial.0 == 1)
            })
            .map(|entity| entity.id())
            .expect("first member");
        world.world_mut().entity_mut(first).despawn();
        world.refresh_sprites();
        scale.frame(&mut world, None);
        assert_eq!(scale.bars_buf.len(), 1);
        assert_eq!(scale.bars_buf[0].row, 0);
        assert_eq!(scale.bars_buf[0].ratio, 0.25);
        assert_eq!(scale.bars_buf[0].team, 1);

        scale = ScaleState::new(world.seed());
        assert!(scale.bars_buf.is_empty());
        scale.frame(&mut world, None);
        assert_eq!(scale.bars_buf.len(), 1);
        assert_eq!(scale.bars_buf[0].row, 0);
        let cols = world.sprites().cols();
        scale.pack(&cols);
        assert_eq!(scale.counts().0, 1);
    }

    #[test]
    fn leak_events_produce_no_float_corpse_or_bar() {
        let mut world = damaged_member_world();
        let entity = world
            .world()
            .iter_entities()
            .find(|entity| entity.contains::<SwarmMember>())
            .map(|entity| entity.id())
            .expect("the damaged member is live");
        world
            .world_mut()
            .get_mut::<SwarmMember>(entity)
            .expect("the member carries SwarmMember")
            .hp = 0.0;
        world.refresh_sprites();
        let mut scale = ScaleState::new(world.seed());
        assert!(push_event(&mut world, event(SwarmEventKind::Leak)));
        scale.frame(&mut world, Some(0.01));
        assert_eq!(
            scale.counts(),
            (0, 0, 0, 0),
            "a leak event draws no float and no corpse"
        );
        assert!(
            scale.bars_buf.is_empty(),
            "a zero-hp leaked member draws no health bar"
        );
        assert_eq!(scale.floats.pending_layout().count(), 0);
        assert!(world.take_swarm_events().0.is_empty(), "the queue drained");
    }

    #[test]
    fn pack_keeps_cap_and_out_of_range_row_accounting() {
        let mut scale = ScaleState::new(9);
        scale.bars_buf = vec![
            SwarmBar {
                row: 0,
                ratio: 0.5,
                team: 0,
            };
            colina_fx::BAR_CAP + 3
        ];
        let x = [10.0f64];
        let y = [20.0f64];
        let cols = SpriteCols {
            x: &x,
            y: &y,
            prev_x: &[],
            prev_y: &[],
            linear: &[],
            width: &[],
            height: &[],
            team: &[],
            texture: &[],
            uv: &[],
            anchor: &[],
            tint: &[],
            flash: &[],
            render_index: &[],
            generation: 0,
            alpha: 1.0,
        };
        scale.pack(&cols);
        assert_eq!(scale.bars.counts(), (colina_fx::BAR_CAP, 3, 0));

        scale.bars_buf = vec![
            SwarmBar {
                row: 5,
                ratio: 0.5,
                team: 0,
            },
            SwarmBar {
                row: 0,
                ratio: 0.5,
                team: 0,
            },
        ];
        scale.pack(&cols);
        assert_eq!(scale.bars.counts(), (1, 3, 1));
    }
}
