//! The audio policy's determinism golden: one fixed 3000-tick command script,
//! its output-stream digest on every checkpoint, and the final counters. The
//! native test compares against the checked-in fixture; wasm (Node) checks that
//! two runs on the same host agree. Native and wasm are not required to match.

#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};

#[cfg(not(target_arch = "wasm32"))]
use core::prelude::v1::test;
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

use colina_audio::{AudioPolicy, AudioReport, AudioRequest, ClipId, SinkOp};
use colina_engine::splitmix64_out;
use colina_engine::AudioBus;

const GOLDEN: &str = include_str!("fixtures/det_audio_golden.txt");
const FORMAT: u64 = 1;
const TICKS: u32 = 3000;
const CHECKPOINT_EVERY: u32 = 300;

#[cfg(not(target_arch = "wasm32"))]
fn fixture_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/det_audio_golden.txt")
}

fn fold(digest: u64, word: u64) -> u64 {
    splitmix64_out(digest ^ word)
}

fn digest_ops(ops: &[(u32, SinkOp)]) -> u64 {
    let mut digest = 0u64;
    for (tick, op) in ops {
        digest = fold(digest, u64::from(*tick));
        match op {
            SinkOp::Start {
                voice,
                clip,
                bus,
                gain,
                rate,
                looping,
            } => {
                digest = fold(digest, 1);
                digest = fold(digest, u64::from(*voice));
                digest = fold(digest, clip.0);
                digest = fold(digest, bus.index() as u64);
                digest = fold(digest, u64::from(gain.to_bits()));
                digest = fold(digest, u64::from(rate.to_bits()));
                digest = fold(digest, u64::from(*looping));
            }
            SinkOp::Stop { voice } => {
                digest = fold(digest, 2);
                digest = fold(digest, u64::from(*voice));
            }
            SinkOp::Suspend { voice } => {
                digest = fold(digest, 3);
                digest = fold(digest, u64::from(*voice));
            }
            SinkOp::Resume { voice } => {
                digest = fold(digest, 4);
                digest = fold(digest, u64::from(*voice));
            }
            SinkOp::BusGain { bus, gain } => {
                digest = fold(digest, 5);
                digest = fold(digest, bus.index() as u64);
                digest = fold(digest, u64::from(gain.to_bits()));
            }
        }
    }
    digest
}

fn play(handle: u32, clip: u64, bus: AudioBus, volume: f32, pitch: f32) -> AudioRequest {
    AudioRequest::Play {
        handle,
        clip: Some(ClipId(clip)),
        bus,
        volume,
        pitch,
    }
}

fn bgm(handle: u32, clip: u64) -> AudioRequest {
    AudioRequest::Bgm {
        handle,
        clip: Some(ClipId(clip)),
    }
}

/// The fixed script. Everything is an integer tick or a literal value, so the
/// stream is a pure function of this source text.
fn run_scenario() -> (Vec<(u32, u64)>, AudioReport) {
    let mut policy = AudioPolicy::new(0x005E_ED0A_0D10);
    for clip in 1..=4 {
        policy
            .register_clip(ClipId(clip), 0.2 + 0.15 * clip as f32)
            .expect("valid clip");
    }
    for clip in 10..=29 {
        policy.register_clip(ClipId(clip), 2.0).expect("valid clip");
    }
    let mut ops: Vec<(u32, SinkOp)> = Vec::new();
    let mut checkpoints = Vec::new();

    for tick in 0..TICKS {
        // Structural events happen just before the tick advances.
        match tick {
            250 => {
                policy
                    .register_clip(ClipId(40), 0.3)
                    .expect("valid late clip");
            }
            60 => policy.set_paused(true, &mut ops),
            80 => policy.set_paused(false, &mut ops),
            800 => policy.reset(&mut ops),
            _ => {}
        }
        // The fixed request script.
        match tick {
            0 => policy.submit(0, bgm(1, 3)),
            10 => policy.submit(10, play(2, 1, AudioBus::Sfx, 0.8, 1.0)),
            11 => policy.submit(11, play(3, 1, AudioBus::Sfx, 1.0, 1.0)),
            12 => policy.submit(12, play(4, 1, AudioBus::Ui, 1.0, 1.0)),
            13 => policy.submit(13, play(5, 1, AudioBus::Sfx, 1.0, 1.0)),
            20 => policy.submit(20, play(6, 2, AudioBus::Ui, 0.9, 1.2)),
            25 => policy.submit(
                25,
                AudioRequest::Bus {
                    bus: AudioBus::Sfx,
                    volume: 0.5,
                },
            ),
            40 => policy.submit(40, play(7, 2, AudioBus::Sfx, 1.0, 1.0)),
            43 => policy.submit(43, play(8, 2, AudioBus::Sfx, 1.0, 1.0)),
            46 => policy.submit(46, play(9, 2, AudioBus::Sfx, 1.0, 1.0)),
            49 => policy.submit(49, play(10, 2, AudioBus::Sfx, 1.0, 1.0)),
            50 => policy.submit(50, play(11, 10, AudioBus::Sfx, 0.7, 0.9)),
            52 => policy.submit(52, play(12, 2, AudioBus::Sfx, 1.0, 1.0)),
            61 => policy.submit(61, play(13, 1, AudioBus::Sfx, 1.0, 1.0)),
            62 => policy.submit(62, play(14, 1, AudioBus::Ui, 1.0, 1.0)),
            70 => policy.submit(70, bgm(15, 2)),
            900 => policy.submit(900, bgm(16, 3)),
            100..=119 => {
                let clip = 10 + u64::from(tick - 100);
                for slot in 0..4 {
                    let handle = 1000 + (tick - 100) * 4 + slot;
                    policy.submit(tick, play(handle, clip, AudioBus::Sfx, 1.0, 1.0));
                }
            }
            240 => policy.submit(240, play(500, 40, AudioBus::Sfx, 1.0, 1.0)),
            400 => policy.submit(400, play(501, 41, AudioBus::Sfx, 1.0, 1.0)),
            600 => policy.submit(600, AudioRequest::Stop { handle: 15 }),
            700 => policy.submit(700, bgm(700, 3)),
            1000..=1100 if (tick - 1000) % 3 == 0 => {
                policy.submit(tick, play(tick, 1, AudioBus::Sfx, 1.0, 1.0));
            }
            1200 => {
                policy.submit(
                    1200,
                    AudioRequest::Bus {
                        bus: AudioBus::Bgm,
                        volume: 0.0,
                    },
                );
                policy.submit(
                    1200,
                    AudioRequest::Bus {
                        bus: AudioBus::Sfx,
                        volume: 1.0,
                    },
                );
            }
            1300 => policy.submit(
                1300,
                AudioRequest::Play {
                    handle: 1300,
                    clip: None,
                    bus: AudioBus::Sfx,
                    volume: 1.0,
                    pitch: 1.0,
                },
            ),
            1500 => {
                policy.submit(1500, AudioRequest::Stop { handle: 900 });
                policy.submit(1500, bgm(901, 3));
            }
            2000..=2100 => {
                policy.submit(tick, play(2000 + tick, 4, AudioBus::Ui, 1.0, 1.0));
            }
            _ => {}
        }
        policy.advance(tick, &mut ops);
        if tick % CHECKPOINT_EVERY == CHECKPOINT_EVERY - 1 {
            checkpoints.push((tick, digest_ops(&ops)));
        }
    }
    (checkpoints, policy.report())
}

fn render() -> String {
    let (checkpoints, report) = run_scenario();
    let mut text = String::new();
    text.push_str("# colina audio determinism golden. Policy stream format 1.\n");
    text.push_str("# Regenerate (native only) after an intentional change to the policy rules,\n");
    text.push_str(
        "# the jitter address or the scenario, and record the reason in the commit message:\n",
    );
    text.push_str(
        "#   cargo test -p colina-audio --test det_audio -- --ignored regenerate_golden\n",
    );
    text.push_str("# Then confirm the wasm side: bash tools/det-check.sh\n");
    text.push_str(&format!("format {FORMAT}\n"));
    for (tick, digest) in &checkpoints {
        text.push_str(&format!("checkpoint tick={tick} 0x{digest:016x}\n"));
    }
    text.push_str(&format!(
        "report tick={} started={} stolen={} ended={} cooldown={} paused={} unknown={} dropped={} active={} suspended={} waiting={} clips={}\n",
        report.ticks,
        report.started,
        report.stolen,
        report.ended,
        report.rejected_cooldown,
        report.rejected_paused,
        report.rejected_unknown_clip,
        report.dropped,
        report.active,
        report.suspended,
        report.waiting,
        report.ready_clips
    ));
    text
}

#[test]
fn the_policy_stream_matches_golden() {
    let actual = render();
    #[cfg(not(target_arch = "wasm32"))]
    assert_eq!(
        actual.trim_end(),
        GOLDEN.trim_end(),
        "the audio policy stream diverges from tests/fixtures/det_audio_golden.txt; \
         re-record it only for an intentional rule change"
    );
    #[cfg(target_arch = "wasm32")]
    assert_eq!(actual, render(), "two wasm audio renders must agree");
}

#[test]
fn the_scenario_replays_identically() {
    assert_eq!(run_scenario(), run_scenario(), "two runs must be identical");
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
#[ignore = "regenerates tests/fixtures/det_audio_golden.txt (native only)"]
fn regenerate_golden() {
    let path = fixture_path();
    std::fs::write(&path, render()).unwrap_or_else(|err| panic!("write {}: {err}", path.display()));
    println!("wrote {}", path.display());
}
