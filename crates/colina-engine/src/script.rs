//! The native API surface that scripting VMs bind against.
//!
//! The rule: **one API definition.** Scripts see the same `engine.*` table on
//! the QuickJS runtime VM (all platforms; editor tooling runs on the host (wasm)
//! side, and game scripts stay on this single VM for fidelity).

use crate::rng::RngDomain;
use crate::world::EngineWorld;

pub trait ScriptApi {
    /// `engine.spawn(kind, x, y) -> id`
    fn api_spawn(&mut self, kind: &str, x: f32, y: f32) -> i64;
    /// `engine.kill(id)`
    fn api_kill(&mut self, id: i64);
    /// `engine.count(kind) -> n`
    fn api_count(&self, kind: &str) -> u64;
    /// `engine.log(msg)` <!-- libm-exempt: script API doc line, not a math call -->
    fn api_log(&mut self, msg: &str);
    /// `engine.rand(domain, key) -> number` in `[0, 1)`; the counter is the
    /// current engine tick. `key` is used as its i64 bit pattern; the script
    /// surface only admits safe integers (see the binding).
    fn api_rand(&self, domain: &str, key: i64) -> f64;
    /// `engine.tick() -> number`: the current simulation tick counter.
    fn api_tick(&self) -> u32;
    /// `engine.positions()` column-store lending channel: current column-store generation; empty
    /// scene -> `None` (empty column vs "byteLength==0 invalid" is ambiguous, so the precheck rejects).
    fn api_soa_generation(&self) -> Option<u64>;
    /// Take x/y column ownership (-> zero-copy JS ArrayBuffer handoff; the store enters lent state).
    fn api_soa_take_xy(&mut self) -> Option<(Vec<f64>, Vec<f64>)>;
}

impl ScriptApi for EngineWorld {
    fn api_spawn(&mut self, kind: &str, x: f32, y: f32) -> i64 {
        let entity = match kind {
            "player" => self.spawn_player(x, y),
            _ => self.spawn_monster(x, y),
        };
        entity.to_bits() as i64
    }

    fn api_kill(&mut self, id: i64) {
        self.kill(id);
    }

    fn api_count(&self, kind: &str) -> u64 {
        match kind {
            "monster" => self.count_monsters(),
            "player" => self.count_players(),
            _ => self.entity_count() as u64,
        }
    }

    fn api_log(&mut self, msg: &str) {
        println!("[js] {msg}");
    }

    fn api_rand(&self, domain: &str, key: i64) -> f64 {
        self.rand(RngDomain::from_name(domain), key as u64)
    }

    fn api_tick(&self) -> u32 {
        self.sim_tick().tick
    }

    fn api_soa_generation(&self) -> Option<u64> {
        (!self.sprites().is_empty()).then(|| self.sprites().generation())
    }

    fn api_soa_take_xy(&mut self) -> Option<(Vec<f64>, Vec<f64>)> {
        if self.sprites().is_empty() {
            return None;
        }
        Some(self.sprites_mut().take_xy())
    }
}
