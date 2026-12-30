//! Bounds for the host entry points a page can call directly.
//!
//! `eval`, `spawn_burst` and `tick_n` are tooling helpers, not the simulation
//! surface: they run synchronously on the page's main thread and a smoke test
//! may drive them. Their caps live here, away from the wasm-only host, so a
//! native test can pin them.

use colina_binding::{AppSim, STEP};
use colina_engine::PLAY_ENTITY_SOFT_LIMIT;

/// Project script source cap (the built JS text), shared by `set_script` and
/// `eval`. Well above a single-file script and the UI library's first cut,
/// well below a runaway paste.
pub(crate) const MAX_SCRIPT_BYTES: usize = 4 * 1024 * 1024;

/// Most monsters one `spawn_burst` call may add: the play-session soft limit,
/// so a mistyped host stress test cannot grow the world without bound.
pub(crate) const MAX_BURST_ENTITIES: u32 = PLAY_ENTITY_SOFT_LIMIT as u32;

/// Most frames one `tick_n` call may step: a debug helper, not the
/// simulation surface.
pub(crate) const MAX_TICK_N_TICKS: u32 = 100_000;

/// Refuse a source over [`MAX_SCRIPT_BYTES`] before it reaches the VM; the
/// caller's current script and state stay as they were.
pub(crate) fn check_script_source(src: &str) -> Result<(), String> {
    if src.len() > MAX_SCRIPT_BYTES {
        return Err(format!(
            "script source is {} bytes (limit {MAX_SCRIPT_BYTES})",
            src.len()
        ));
    }
    Ok(())
}

/// The host `eval` path: the size gate first, then the tooling evaluation.
pub(crate) fn eval_script(sim: &mut AppSim, src: &str) -> Result<(), String> {
    check_script_source(src)?;
    sim.eval_script(src)
}

/// `n`, capped so one host call cannot spawn past the play soft limit.
pub(crate) fn clamp_burst(n: u32) -> u32 {
    n.min(MAX_BURST_ENTITIES)
}

/// `n`, capped so one host call cannot step unbounded frames.
pub(crate) fn clamp_tick_n(n: u32) -> u32 {
    n.min(MAX_TICK_N_TICKS)
}

/// Spawn the capped count on the host's deterministic lattice and refresh the
/// columns now, not only on the next tick. Returns the number spawned.
/// The lattice spans the reference 1280 x 720 frame as a debug pressure
/// layout, not a world boundary (world bounds come from `WorldWrap`).
pub(crate) fn spawn_burst(sim: &mut AppSim, n: u32) -> u32 {
    let n = clamp_burst(n);
    {
        let mut engine = sim.engine.borrow_mut();
        for i in 0..n {
            let x = ((i.wrapping_mul(71)) % 1280) as f32;
            let y = ((i.wrapping_mul(113)) % 720) as f32;
            engine.spawn_monster(x, y);
        }
    }
    sim.refresh_columns();
    n
}

/// Step the capped count of fixed frames. Returns the number stepped.
pub(crate) fn tick_n(sim: &mut AppSim, n: u32) -> u32 {
    let n = clamp_tick_n(n);
    for _ in 0..n {
        sim.step_fixed(STEP);
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eval_over_the_cap_is_refused_and_keeps_the_context() {
        let mut sim = AppSim::boot("");
        sim.eval_script("var kept = 7;")
            .expect("the seed source evaluates");
        let over = "x".repeat(MAX_SCRIPT_BYTES + 1);
        let error = eval_script(&mut sim, &over).expect_err("the cap refuses the source");
        assert_eq!(
            error,
            format!(
                "script source is {} bytes (limit {MAX_SCRIPT_BYTES})",
                over.len()
            )
        );
        assert_eq!(
            sim.eval_script_f64("kept").expect("the context still runs"),
            7.0,
            "a refused source leaves the running context as it was"
        );
    }

    #[test]
    fn the_script_cap_is_inclusive() {
        assert!(check_script_source(&"x".repeat(MAX_SCRIPT_BYTES)).is_ok());
        assert!(check_script_source(&"x".repeat(MAX_SCRIPT_BYTES + 1)).is_err());
    }

    #[test]
    fn a_max_burst_stops_at_the_soft_limit() {
        let mut sim = AppSim::boot("");
        sim.engine.borrow_mut().clear_monsters();
        let entities = sim.entities();
        let spawned = spawn_burst(&mut sim, u32::MAX);
        assert_eq!(spawned, MAX_BURST_ENTITIES);
        assert_eq!(sim.monsters(), u64::from(MAX_BURST_ENTITIES));
        assert!(
            sim.entities() <= entities + 2 * MAX_BURST_ENTITIES as usize,
            "a monster prefab is a root plus its hitbox child"
        );
        assert_eq!(spawn_burst(&mut sim, 3), 3, "a small burst is untouched");
    }

    #[test]
    fn a_max_tick_n_is_clamped_and_still_steps() {
        assert_eq!(clamp_tick_n(u32::MAX), MAX_TICK_N_TICKS);
        let mut sim = AppSim::boot("");
        let stepped = tick_n(&mut sim, u32::MAX);
        assert_eq!(stepped, MAX_TICK_N_TICKS);
        assert_eq!(sim.frames, u64::from(MAX_TICK_N_TICKS));
        assert_eq!(tick_n(&mut sim, 2), 2);
        assert_eq!(sim.frames, u64::from(MAX_TICK_N_TICKS) + 2);
    }

    #[test]
    fn tick_n_authoring_animates_without_moving_and_boot_steps_play() {
        use colina_engine::{
            Animator, AssetGuid, ClipDef, ClipTable, EngineWorld, LocalTransform, LoopMode,
            SpriteTexture,
        };

        let clip_guid = AssetGuid::from_u128(7);
        let sheet = AssetGuid::from_u128(9);
        let mut world = EngineWorld::new();
        world.world_mut().resource_mut::<ClipTable>().insert(
            clip_guid,
            "anims/walk.clip",
            ClipDef {
                sheet,
                frames: vec![0, 1, 2],
                fps: 60,
                r#loop: LoopMode::Loop,
            },
        );
        let entity = world.spawn_monster(10.0, 20.0);
        world
            .world_mut()
            .entity_mut(entity)
            .insert((Animator::start(clip_guid), SpriteTexture::new(sheet)));
        let before = {
            let transform = world.world().get::<LocalTransform>(entity).unwrap();
            (transform.translation.x, transform.translation.y)
        };

        let mut sim = AppSim::without_script(world);
        assert_eq!(tick_n(&mut sim, 2), 2);
        assert_eq!(sim.frames, 2, "authoring steps count frames");
        assert_eq!(sim.elapsed(), 2.0 * STEP, "authoring steps advance SimTime");
        {
            let engine = sim.engine.borrow();
            let transform = engine.world().get::<LocalTransform>(entity).unwrap();
            assert_eq!(
                (transform.translation.x, transform.translation.y),
                before,
                "velocity must not move a scriptless entity on fixed steps"
            );
            let animator = engine.world().get::<Animator>(entity).unwrap();
            assert_eq!(
                animator.phase, 200,
                "each fixed step runs one animation tick"
            );
            let texture = engine.world().get::<SpriteTexture>(entity).unwrap();
            assert_eq!(texture.region, 2, "the animation frame advanced twice");
        }

        let mut play = AppSim::boot("");
        let play_entity = play.engine.borrow_mut().spawn_monster(10.0, 20.0);
        let play_before = {
            let engine = play.engine.borrow();
            let transform = engine.world().get::<LocalTransform>(play_entity).unwrap();
            (transform.translation.x, transform.translation.y)
        };
        assert_eq!(tick_n(&mut play, 1), 1);
        let play_after = {
            let engine = play.engine.borrow();
            let transform = engine.world().get::<LocalTransform>(play_entity).unwrap();
            (transform.translation.x, transform.translation.y)
        };
        assert_ne!(
            play_after, play_before,
            "a play session still steps the sim"
        );
    }
}
