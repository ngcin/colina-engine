//! Frame probe: per-frame samples, timing summary and JSON report.

use std::path::PathBuf;
use std::time::Instant;

use colina_binding::STEP;
use colina_engine::StatsPayload;

/// How long the probe may run from process start before it ends, sampled or not.
const MIN_LIVE_TIMEOUT_SECONDS: f64 = 180.0;

/// Probe command-line options.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProbeOptions {
    pub frames: u32,
    pub min_live: u32,
    pub ticks: Option<u64>,
    pub out: Option<PathBuf>,
}

impl Default for ProbeOptions {
    fn default() -> Self {
        Self {
            frames: 300,
            min_live: 0,
            ticks: None,
            out: None,
        }
    }
}

/// One frame sample, in report key order.
#[derive(Debug, Clone, PartialEq)]
pub struct Sample {
    pub wall: f64,
    pub frame_ms: f64,
    pub script_frame_ms: f64,
    pub elapsed: f64,
    pub frames: f64,
    pub live: u32,
    pub visible: f64,
    pub sprites: f64,
    pub particles_alive: u32,
    pub structure: f64,
    pub entities: f64,
    pub calls: f64,
    pub allocs: f64,
    pub render_ms: f64,
    pub draw_runs: f64,
    pub sprite_rows: f64,
    pub sprite_sorts: f64,
    pub sprite_structural: f64,
    pub swarm_rebuilds: f64,
    pub swarm_rows: f64,
    pub swarm_phase_rows: f64,
}

/// Timing report built from the collected samples.
#[derive(Debug, Clone, PartialEq)]
pub struct ProbeReport {
    pub frames: u64,
    pub live_start: u32,
    pub live_end: u32,
    pub frame_ms_p50: f64,
    pub frame_ms_p95: f64,
    pub frame_ms_mean: f64,
    pub script_frame_ms_p50: f64,
    pub script_frame_ms_p95: f64,
    pub script_frame_ms_mean: f64,
    /// Mean per-frame host render time in milliseconds.
    pub render_ms: f64,
    /// Mean per-frame sprite texture draw runs.
    pub draw_runs: f64,
    /// Mean per-frame sprite column-store rows.
    pub sprite_rows: f64,
    /// Mean per-frame column-store render-order sorts.
    pub sprite_sorts: f64,
    /// Mean per-frame structural column-store refreshes.
    pub sprite_structural: f64,
    /// Mean per-frame swarm tick rebuilds.
    pub swarm_rebuilds: f64,
    /// Mean per-frame swarm rebuild row count.
    pub swarm_rows: f64,
    /// Mean per-frame swarm phase rows.
    pub swarm_phase_rows: f64,
    pub ticks_per_frame: f64,
    pub per_tick_ms: f64,
    pub script_per_tick_ms: f64,
    pub zero_tick_frames: f64,
    pub settles: u64,
    pub dpr: f64,
    pub width: u32,
    pub height: u32,
    pub state_hash: Option<Result<String, String>>,
}

/// Per-frame sample collector and probe state machine.
pub struct Probe {
    options: ProbeOptions,
    start: Instant,
    samples: Vec<Sample>,
    sampling: bool,
    settles: u64,
    timed_out: bool,
}

impl Probe {
    pub fn new(options: ProbeOptions, start: Instant) -> Self {
        Self {
            options,
            start,
            samples: Vec::new(),
            sampling: false,
            settles: 0,
            timed_out: false,
        }
    }

    pub fn options(&self) -> &ProbeOptions {
        &self.options
    }

    /// True when sampling ended on the timeout before reaching the target.
    pub fn timed_out(&self) -> bool {
        self.timed_out
    }

    /// Record one frame after `Runtime::frame`. Returns true when sampling is
    /// done and the frame loop should stop.
    pub fn after_frame(&mut self, stats: &StatsPayload, _dpr: f64, _size: (u32, u32)) -> bool {
        if self.start.elapsed().as_secs_f64() >= MIN_LIVE_TIMEOUT_SECONDS {
            self.timed_out = true;
            return true;
        }
        if !self.sampling {
            if stats.swarm_live < self.options.min_live {
                return false;
            }
            self.sampling = true;
        }
        if stats.swarm_live < self.options.min_live {
            return false;
        }
        let sample = Sample {
            wall: self.start.elapsed().as_secs_f64() * 1000.0,
            frame_ms: stats.frame_ms,
            script_frame_ms: stats.script_frame_ms,
            elapsed: f64::from(stats.elapsed),
            frames: stats.frames,
            live: stats.swarm_live,
            visible: stats.visible,
            sprites: stats.sprites,
            particles_alive: stats.particles_alive,
            structure: stats.structure,
            entities: stats.entities,
            calls: stats.script_entity_calls,
            allocs: stats.script_allocs,
            render_ms: stats.render_ms,
            draw_runs: stats.draw_runs,
            sprite_rows: stats.sprite_rows,
            sprite_sorts: stats.sprite_sorts,
            sprite_structural: stats.sprite_structural,
            swarm_rebuilds: stats.swarm_rebuilds,
            swarm_rows: stats.swarm_rows,
            swarm_phase_rows: stats.swarm_phase_rows,
        };
        let elapsed = sample.elapsed;
        self.samples.push(sample);
        if let Some(ticks) = self.options.ticks {
            elapsed / f64::from(STEP) >= ticks as f64
        } else {
            self.samples.len() >= self.options.frames as usize
        }
    }

    /// Count one suspended-frame settle triggered by the frame loop.
    pub fn settle(&mut self) {
        self.settles += 1;
    }

    /// Finish the probe and return the report plus the raw samples.
    pub fn finish(
        self,
        state_hash: Option<Result<String, String>>,
        dpr: f64,
        size: (u32, u32),
    ) -> (ProbeReport, Vec<Sample>) {
        let report = summarize(&self.samples, self.settles, state_hash, dpr, size);
        (report, self.samples)
    }
}

impl ProbeReport {
    /// The final stdout timing line.
    pub fn timing_line(&self) -> String {
        let mut line = format!(
            "NATIVE TIMING: frames={} live={}->{} frame_ms p50={:.2} p95={:.2} mean={:.2} script_frame_ms p50={:.2} p95={:.2} mean={:.2} ticks_per_frame={:.2} per_tick_ms={:.2} script_per_tick_ms={:.2} zero_tick_frames={:.2} settles={} dpr={:.2} size={}x{} render_ms={:.2} draw_runs={:.2} sprite_rows={:.2} sprite_sorts={:.2} sprite_structural={:.2} swarm_rebuilds={:.2} swarm_rows={:.2} swarm_phase_rows={:.2}",
            self.frames,
            self.live_start,
            self.live_end,
            self.frame_ms_p50,
            self.frame_ms_p95,
            self.frame_ms_mean,
            self.script_frame_ms_p50,
            self.script_frame_ms_p95,
            self.script_frame_ms_mean,
            self.ticks_per_frame,
            self.per_tick_ms,
            self.script_per_tick_ms,
            self.zero_tick_frames,
            self.settles,
            self.dpr,
            self.width,
            self.height,
            self.render_ms,
            self.draw_runs,
            self.sprite_rows,
            self.sprite_sorts,
            self.sprite_structural,
            self.swarm_rebuilds,
            self.swarm_rows,
            self.swarm_phase_rows,
        );
        if let Some(hash) = &self.state_hash {
            line.push_str(&format!(" state_hash={}", hash_text(hash)));
        }
        line
    }

    /// The full JSON document with samples, timing and the optional state hash.
    pub fn json(&self, samples: &[Sample]) -> String {
        let mut out = String::from("{\"samples\":[");
        for (index, sample) in samples.iter().enumerate() {
            if index > 0 {
                out.push(',');
            }
            out.push_str(&sample_json(sample));
        }
        out.push_str("],\"timing\":{");
        out.push_str(&format!(
            "\"frames\":{},\"live_start\":{},\"live_end\":{},\"frame_ms_p50\":{},\"frame_ms_p95\":{},\"frame_ms_mean\":{},\"script_frame_ms_p50\":{},\"script_frame_ms_p95\":{},\"script_frame_ms_mean\":{},\"ticks_per_frame\":{},\"per_tick_ms\":{},\"script_per_tick_ms\":{},\"zero_tick_frames\":{},\"settles\":{},\"dpr\":{},\"width\":{},\"height\":{},\"render_ms\":{},\"draw_runs\":{},\"sprite_rows\":{},\"sprite_sorts\":{},\"sprite_structural\":{},\"swarm_rebuilds\":{},\"swarm_rows\":{},\"swarm_phase_rows\":{}",
            self.frames,
            self.live_start,
            self.live_end,
            json_f64(self.frame_ms_p50),
            json_f64(self.frame_ms_p95),
            json_f64(self.frame_ms_mean),
            json_f64(self.script_frame_ms_p50),
            json_f64(self.script_frame_ms_p95),
            json_f64(self.script_frame_ms_mean),
            json_f64(self.ticks_per_frame),
            json_f64(self.per_tick_ms),
            json_f64(self.script_per_tick_ms),
            json_f64(self.zero_tick_frames),
            self.settles,
            json_f64(self.dpr),
            self.width,
            self.height,
            json_f64(self.render_ms),
            json_f64(self.draw_runs),
            json_f64(self.sprite_rows),
            json_f64(self.sprite_sorts),
            json_f64(self.sprite_structural),
            json_f64(self.swarm_rebuilds),
            json_f64(self.swarm_rows),
            json_f64(self.swarm_phase_rows),
        ));
        out.push('}');
        if let Some(hash) = &self.state_hash {
            out.push_str(",\"state_hash\":");
            out.push_str(&json_string(&hash_text(hash)));
        }
        out.push('}');
        out
    }
}

fn hash_text(hash: &Result<String, String>) -> String {
    match hash {
        Ok(hex) => hex.clone(),
        Err(reason) => format!("error:{reason}"),
    }
}

fn json_f64(value: f64) -> String {
    serde_json::to_string(&value).unwrap_or_else(|_| "null".to_owned())
}

fn json_string(value: &str) -> String {
    serde_json::to_string(value).unwrap_or_else(|_| "\"\"".to_owned())
}

fn sample_json(sample: &Sample) -> String {
    format!(
        "{{\"wall\":{},\"frame_ms\":{},\"script_frame_ms\":{},\"elapsed\":{},\"frames\":{},\"live\":{},\"visible\":{},\"sprites\":{},\"particles_alive\":{},\"structure\":{},\"entities\":{},\"calls\":{},\"allocs\":{},\"render_ms\":{},\"draw_runs\":{},\"sprite_rows\":{},\"sprite_sorts\":{},\"sprite_structural\":{},\"swarm_rebuilds\":{},\"swarm_rows\":{},\"swarm_phase_rows\":{}}}",
        json_f64(sample.wall),
        json_f64(sample.frame_ms),
        json_f64(sample.script_frame_ms),
        json_f64(sample.elapsed),
        json_f64(sample.frames),
        sample.live,
        json_f64(sample.visible),
        json_f64(sample.sprites),
        sample.particles_alive,
        json_f64(sample.structure),
        json_f64(sample.entities),
        json_f64(sample.calls),
        json_f64(sample.allocs),
        json_f64(sample.render_ms),
        json_f64(sample.draw_runs),
        json_f64(sample.sprite_rows),
        json_f64(sample.sprite_sorts),
        json_f64(sample.sprite_structural),
        json_f64(sample.swarm_rebuilds),
        json_f64(sample.swarm_rows),
        json_f64(sample.swarm_phase_rows),
    )
}

fn percentile(sorted: &[f64], p: usize) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let n = sorted.len();
    let index = (p * n).div_ceil(100).saturating_sub(1).min(n - 1);
    sorted[index]
}

fn summarize(
    samples: &[Sample],
    settles: u64,
    state_hash: Option<Result<String, String>>,
    dpr: f64,
    size: (u32, u32),
) -> ProbeReport {
    let frames = samples.len() as u64;
    let live_start = samples.first().map_or(0, |sample| sample.live);
    let live_end = samples.last().map_or(0, |sample| sample.live);

    let step = f64::from(STEP);
    let mut total_frames = 0u64;
    let mut total_ticks = 0.0f64;
    let mut zero_tick_frames = 0u64;
    let mut per_tick_sum = 0.0f64;
    let mut script_per_tick_sum = 0.0f64;
    let mut per_tick_count = 0u64;
    for pair in samples.windows(2) {
        let previous = &pair[0];
        let current = &pair[1];
        let frames_delta = current.frames - previous.frames;
        let ticks = (current.elapsed - previous.elapsed) / step;
        if frames_delta != 1.0 || ticks < 0.0 {
            continue;
        }
        total_frames += 1;
        total_ticks += ticks;
        if ticks > 0.0 {
            per_tick_sum += (current.frame_ms - current.script_frame_ms) / ticks;
            script_per_tick_sum += current.script_frame_ms / ticks;
            per_tick_count += 1;
        } else {
            zero_tick_frames += 1;
        }
    }

    let mut report = ProbeReport {
        frames,
        live_start,
        live_end,
        frame_ms_p50: 0.0,
        frame_ms_p95: 0.0,
        frame_ms_mean: 0.0,
        script_frame_ms_p50: 0.0,
        script_frame_ms_p95: 0.0,
        script_frame_ms_mean: 0.0,
        render_ms: 0.0,
        draw_runs: 0.0,
        sprite_rows: 0.0,
        sprite_sorts: 0.0,
        sprite_structural: 0.0,
        swarm_rebuilds: 0.0,
        swarm_rows: 0.0,
        swarm_phase_rows: 0.0,
        ticks_per_frame: 0.0,
        per_tick_ms: 0.0,
        script_per_tick_ms: 0.0,
        zero_tick_frames: 0.0,
        settles,
        dpr,
        width: size.0,
        height: size.1,
        state_hash,
    };
    if total_frames == 0 {
        return report;
    }

    let mut frame_values: Vec<f64> = samples.iter().map(|sample| sample.frame_ms).collect();
    frame_values.sort_by(|a, b| a.total_cmp(b));
    let mut script_values: Vec<f64> = samples
        .iter()
        .map(|sample| sample.script_frame_ms)
        .collect();
    script_values.sort_by(|a, b| a.total_cmp(b));
    let count = samples.len() as f64;
    report.frame_ms_p50 = percentile(&frame_values, 50);
    report.frame_ms_p95 = percentile(&frame_values, 95);
    report.frame_ms_mean = frame_values.iter().sum::<f64>() / count;
    report.script_frame_ms_p50 = percentile(&script_values, 50);
    report.script_frame_ms_p95 = percentile(&script_values, 95);
    report.script_frame_ms_mean = script_values.iter().sum::<f64>() / count;
    let mean = |pick: fn(&Sample) -> f64| samples.iter().map(pick).sum::<f64>() / count;
    report.render_ms = mean(|sample| sample.render_ms);
    report.draw_runs = mean(|sample| sample.draw_runs);
    report.sprite_rows = mean(|sample| sample.sprite_rows);
    report.sprite_sorts = mean(|sample| sample.sprite_sorts);
    report.sprite_structural = mean(|sample| sample.sprite_structural);
    report.swarm_rebuilds = mean(|sample| sample.swarm_rebuilds);
    report.swarm_rows = mean(|sample| sample.swarm_rows);
    report.swarm_phase_rows = mean(|sample| sample.swarm_phase_rows);
    report.ticks_per_frame = total_ticks / total_frames as f64;
    if per_tick_count > 0 {
        report.per_tick_ms = per_tick_sum / per_tick_count as f64;
        report.script_per_tick_ms = script_per_tick_sum / per_tick_count as f64;
    }
    report.zero_tick_frames = zero_tick_frames as f64 / total_frames as f64;
    report
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    fn stats(
        live: u32,
        elapsed: f32,
        frames: f64,
        frame_ms: f64,
        script_frame_ms: f64,
    ) -> StatsPayload {
        StatsPayload {
            entities: 0.0,
            monsters: 0.0,
            players: 0.0,
            sprites: 0.0,
            visible: 0.0,
            structure: 0.0,
            script_available: true,
            elapsed,
            frames,
            paused: false,
            playing: true,
            frame_ms,
            script_errors: 0,
            fuse_tripped: false,
            script_error: None,
            script_entity_calls: 0.0,
            script_frame_ms,
            script_allocs: 0.0,
            collision_queries: 0.0,
            collision_pair_tests: 0.0,
            collision_ms: 0.0,
            particles_alive: 0,
            particles_dropped: 0,
            swarm_live: live,
            swarm_unresolved: 0,
            swarm_beats: 0.0,
            swarm_candidate_tests: 0.0,
            swarm_dropped: 0.0,
            render_ms: 0.0,
            draw_runs: 0.0,
            sprite_rows: 0.0,
            sprite_sorts: 0.0,
            sprite_structural: 0.0,
            tile_chunks: 0.0,
            tile_dirty: 0.0,
            swarm_rebuilds: 0.0,
            swarm_rows: 0.0,
            swarm_phase_rows: 0.0,
            gpu: Default::default(),
        }
    }

    fn sample(frames: f64, elapsed: f64, live: u32, frame_ms: f64, script_frame_ms: f64) -> Sample {
        Sample {
            wall: 0.0,
            frame_ms,
            script_frame_ms,
            elapsed,
            frames,
            live,
            visible: 0.0,
            sprites: 0.0,
            particles_alive: 0,
            structure: 0.0,
            entities: 0.0,
            calls: 0.0,
            allocs: 0.0,
            render_ms: 0.0,
            draw_runs: 0.0,
            sprite_rows: 0.0,
            sprite_sorts: 0.0,
            sprite_structural: 0.0,
            swarm_rebuilds: 0.0,
            swarm_rows: 0.0,
            swarm_phase_rows: 0.0,
        }
    }

    fn options(frames: u32, min_live: u32, ticks: Option<u64>) -> ProbeOptions {
        ProbeOptions {
            frames,
            min_live,
            ticks,
            out: None,
        }
    }

    fn probe(options: ProbeOptions) -> Probe {
        Probe::new(options, Instant::now())
    }

    #[test]
    fn timing_skips_zero_tick_and_gapped_samples() {
        let step = f64::from(STEP);
        let samples = vec![
            sample(10.0, 0.0, 100, 10.0, 2.0),
            sample(11.0, step * 2.0, 120, 14.0, 4.0),
            sample(12.0, step * 2.0, 110, 30.0, 6.0),
            sample(15.0, step * 6.0, 90, 99.0, 9.0),
            sample(16.0, step * 8.0, 80, 20.0, 2.0),
        ];
        let probe = Probe {
            options: options(300, 0, None),
            start: Instant::now(),
            samples,
            sampling: true,
            settles: 2,
            timed_out: false,
        };
        let (report, samples) = probe.finish(None, 2.0, (1280, 720));
        assert_eq!(report.frames, 5);
        assert_eq!(samples.len(), 5);
        assert_eq!(report.live_start, 100);
        assert_eq!(report.live_end, 80);
        assert_eq!(report.settles, 2);
        assert_eq!((report.width, report.height), (1280, 720));
        assert_eq!(report.dpr, 2.0);
        assert!((report.ticks_per_frame - 4.0 / 3.0).abs() < 1e-9);
        assert!((report.zero_tick_frames - 1.0 / 3.0).abs() < 1e-9);
        assert!((report.per_tick_ms - 7.0).abs() < 1e-9);
        assert!((report.script_per_tick_ms - 1.5).abs() < 1e-9);
        assert_eq!(report.frame_ms_p50, 20.0);
        assert_eq!(report.frame_ms_p95, 99.0);
        assert!((report.frame_ms_mean - 34.6).abs() < 1e-9);
        assert_eq!(report.script_frame_ms_p50, 4.0);
        assert_eq!(report.script_frame_ms_p95, 9.0);
        assert!((report.script_frame_ms_mean - 4.6).abs() < 1e-9);
    }

    #[test]
    fn timing_is_zero_without_valid_frames() {
        let probe = Probe {
            options: options(300, 0, None),
            start: Instant::now(),
            samples: vec![sample(1.0, 0.0, 7, 12.0, 1.0)],
            sampling: true,
            settles: 0,
            timed_out: false,
        };
        let (report, _) = probe.finish(None, 1.0, (100, 200));
        assert_eq!(report.frames, 1);
        assert_eq!(report.live_start, 7);
        assert_eq!(report.live_end, 7);
        assert_eq!(report.frame_ms_p50, 0.0);
        assert_eq!(report.frame_ms_p95, 0.0);
        assert_eq!(report.frame_ms_mean, 0.0);
        assert_eq!(report.script_frame_ms_p50, 0.0);
        assert_eq!(report.script_frame_ms_p95, 0.0);
        assert_eq!(report.script_frame_ms_mean, 0.0);
        assert_eq!(report.ticks_per_frame, 0.0);
        assert_eq!(report.per_tick_ms, 0.0);
        assert_eq!(report.script_per_tick_ms, 0.0);
        assert_eq!(report.zero_tick_frames, 0.0);
    }

    #[test]
    fn percentile_uses_ceil_index_and_clamps() {
        let values = [10.0, 20.0, 30.0, 40.0];
        assert_eq!(percentile(&values, 50), 20.0);
        assert_eq!(percentile(&values, 95), 40.0);
        assert_eq!(percentile(&values, 100), 40.0);
        assert_eq!(percentile(&values, 0), 10.0);
        assert_eq!(percentile(&[5.0], 95), 5.0);
    }

    #[test]
    fn after_frame_waits_for_min_live() {
        let mut probe = probe(options(2, 100, None));
        assert!(!probe.after_frame(&stats(99, 0.0, 1.0, 5.0, 1.0), 1.0, (10, 10)));
        assert!(probe.samples.is_empty());
        assert!(!probe.sampling);

        assert!(!probe.after_frame(&stats(100, STEP, 2.0, 5.0, 1.0), 1.0, (10, 10)));
        assert_eq!(probe.samples.len(), 1);
        assert!(probe.sampling);

        assert!(!probe.after_frame(&stats(99, STEP * 2.0, 3.0, 5.0, 1.0), 1.0, (10, 10)));
        assert_eq!(probe.samples.len(), 1);

        assert!(probe.after_frame(&stats(120, STEP * 3.0, 4.0, 5.0, 1.0), 1.0, (10, 10)));
        assert_eq!(probe.samples.len(), 2);
        assert_eq!(probe.samples[0].live, 100);
        assert_eq!(probe.samples[1].live, 120);
    }

    #[test]
    fn after_frame_stops_after_frame_count() {
        let mut probe = probe(options(3, 0, None));
        assert!(!probe.after_frame(&stats(5, STEP, 1.0, 10.0, 1.0), 1.0, (10, 10)));
        assert!(!probe.after_frame(&stats(5, STEP * 2.0, 2.0, 10.0, 1.0), 1.0, (10, 10)));
        assert_eq!(probe.samples.len(), 2);
        assert!(probe.after_frame(&stats(5, STEP * 3.0, 3.0, 10.0, 1.0), 1.0, (10, 10)));
        assert_eq!(probe.samples.len(), 3);
    }

    #[test]
    fn after_frame_ticks_stop_ignores_frames() {
        let mut probe = probe(options(1, 0, Some(5)));
        assert!(!probe.after_frame(&stats(5, STEP * 2.0, 1.0, 10.0, 1.0), 1.0, (10, 10)));
        assert_eq!(probe.samples.len(), 1);
        assert!(probe.after_frame(&stats(5, STEP * 6.0, 2.0, 10.0, 1.0), 1.0, (10, 10)));
        assert_eq!(probe.samples.len(), 2);
    }

    #[test]
    fn after_frame_times_out_after_sampling_started() {
        let mut probe = Probe::new(
            options(300, 100, None),
            Instant::now() - Duration::from_secs(181),
        );
        probe.sampling = true;
        assert!(probe.after_frame(&stats(99, STEP * 2.0, 3.0, 5.0, 1.0), 1.0, (10, 10)));
        assert!(probe.timed_out());
        assert!(probe.samples.is_empty());
    }

    #[test]
    fn after_frame_keeps_sampling_below_min_live_within_timeout() {
        let mut probe = Probe::new(options(300, 100, None), Instant::now());
        probe.sampling = true;
        assert!(!probe.after_frame(&stats(99, STEP * 2.0, 3.0, 5.0, 1.0), 1.0, (10, 10)));
        assert!(!probe.timed_out());
        assert!(probe.samples.is_empty());
    }

    #[test]
    fn after_frame_target_is_not_flagged_as_timeout() {
        let mut probe = probe(options(2, 0, None));
        assert!(!probe.after_frame(&stats(5, STEP, 1.0, 10.0, 1.0), 1.0, (10, 10)));
        assert!(probe.after_frame(&stats(5, STEP * 2.0, 2.0, 10.0, 10.0), 1.0, (10, 10)));
        assert!(!probe.timed_out());
    }

    #[test]
    fn report_carries_work_meter_keys_and_means() {
        let step = f64::from(STEP);
        let mut first = sample(1.0, 0.0, 10, 10.0, 2.0);
        first.render_ms = 1.5;
        first.draw_runs = 4.0;
        first.sprite_rows = 100.0;
        first.sprite_sorts = 1.0;
        first.sprite_structural = 0.0;
        first.swarm_rebuilds = 1.0;
        first.swarm_rows = 50.0;
        first.swarm_phase_rows = 9.0;
        let mut second = sample(2.0, step, 10, 12.0, 3.0);
        second.render_ms = 2.5;
        second.draw_runs = 6.0;
        second.sprite_rows = 110.0;
        second.sprite_sorts = 2.0;
        second.sprite_structural = 1.0;
        second.swarm_rebuilds = 3.0;
        second.swarm_rows = 70.0;
        second.swarm_phase_rows = 5.0;
        let probe = Probe {
            options: options(300, 0, None),
            start: Instant::now(),
            samples: vec![first, second],
            sampling: true,
            settles: 0,
            timed_out: false,
        };
        let (report, samples) = probe.finish(None, 1.0, (800, 600));
        assert_eq!(report.render_ms, 2.0);
        assert_eq!(report.draw_runs, 5.0);
        assert_eq!(report.sprite_rows, 105.0);
        assert_eq!(report.sprite_sorts, 1.5);
        assert_eq!(report.sprite_structural, 0.5);
        assert_eq!(report.swarm_rebuilds, 2.0);
        assert_eq!(report.swarm_rows, 60.0);
        assert_eq!(report.swarm_phase_rows, 7.0);
        let keys = [
            "render_ms",
            "draw_runs",
            "sprite_rows",
            "sprite_sorts",
            "sprite_structural",
            "swarm_rebuilds",
            "swarm_rows",
            "swarm_phase_rows",
        ];
        let json = report.json(&samples);
        assert!(json.contains("\"render_ms\":1.5"), "sample carries the key");
        assert!(
            json.contains("\"render_ms\":2.0"),
            "timing carries the mean"
        );
        let timing = json
            .split("\"timing\":{")
            .nth(1)
            .expect("the report has a timing object");
        for key in keys {
            assert!(timing.contains(&format!("\"{key}\":")), "{key}");
        }
        let line = report.timing_line();
        for key in keys {
            assert!(line.contains(&format!("{key}=")), "{key}");
        }
        assert!(line.contains("render_ms=2.00"));
        assert!(line.contains("sprite_rows=105.00"));
    }

    #[test]
    fn report_json_shape_and_state_hash() {
        let step = f64::from(STEP);
        let samples = vec![
            sample(1.0, 0.0, 10, 10.0, 2.0),
            sample(2.0, step, 10, 12.0, 3.0),
        ];
        let probe = Probe {
            options: options(300, 0, None),
            start: Instant::now(),
            samples: samples.clone(),
            sampling: true,
            settles: 0,
            timed_out: false,
        };
        let (report, samples) = probe.finish(None, 1.0, (800, 600));
        let json = report.json(&samples);
        let keys = [
            "wall",
            "frame_ms",
            "script_frame_ms",
            "elapsed",
            "frames",
            "live",
            "visible",
            "sprites",
            "particles_alive",
            "structure",
            "entities",
            "calls",
            "allocs",
            "render_ms",
            "draw_runs",
            "sprite_rows",
            "sprite_sorts",
            "sprite_structural",
            "swarm_rebuilds",
            "swarm_rows",
            "swarm_phase_rows",
        ];
        let mut cursor = 0;
        for key in keys {
            let needle = format!("\"{key}\":");
            let at = json[cursor..].find(&needle).expect(key);
            cursor += at + needle.len();
        }
        assert!(json.starts_with("{\"samples\":[{\"wall\":"));
        assert!(json.contains(
            "\"timing\":{\"frames\":2,\"live_start\":10,\"live_end\":10,\"frame_ms_p50\":"
        ));
        assert!(!json.contains("\"state_hash\""));

        let line = report.timing_line();
        assert!(line.starts_with("NATIVE TIMING: frames=2 live=10->10 frame_ms p50="));
        assert!(!line.contains("state_hash="));

        let probe = Probe {
            options: options(300, 0, Some(5)),
            start: Instant::now(),
            samples,
            sampling: true,
            settles: 0,
            timed_out: false,
        };
        let (report, samples) = probe.finish(Some(Ok("abc123".to_owned())), 1.0, (800, 600));
        let json = report.json(&samples);
        assert!(json.ends_with(",\"state_hash\":\"abc123\"}"));
        let line = report.timing_line();
        assert!(line.ends_with(" state_hash=abc123"));

        let probe = Probe {
            options: options(300, 0, Some(5)),
            start: Instant::now(),
            samples: Vec::new(),
            sampling: true,
            settles: 0,
            timed_out: false,
        };
        let (report, _) = probe.finish(Some(Err("no state".to_owned())), 1.0, (800, 600));
        assert!(report.timing_line().ends_with(" state_hash=error:no state"));
    }
}
