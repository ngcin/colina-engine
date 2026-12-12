//! `engine.audio.*`: the display-only sound commands — what each call
//! queues, the defaults an omitted option fills, typed errors, value
//! refusals, and the queue tick each command carries.

use colina_binding::{AppSim, STEP};
use colina_engine::{AudioBus, AudioCommand};

fn drain(sim: &mut AppSim) -> (Vec<AudioCommand>, u64) {
    sim.engine.borrow_mut().take_audio_commands()
}

#[test]
fn every_call_queues_one_command_with_its_defaults() {
    let mut sim = AppSim::boot("");
    sim.eval_script(
        "engine.audio.play('sfx/pickup.wav');\n\
         engine.audio.play('ui/click.wav', { volume: 0.5, pitch: 1.5, bus: 'ui' });\n\
         engine.audio.play('sfx/hit.wav', { volume: 0.8 });\n\
         engine.audio.bgm('audio/bgm.ogg');\n\
         engine.audio.bus('sfx', 0.25);\n",
    )
    .expect("the calls type-check");
    let (commands, dropped) = drain(&mut sim);
    assert_eq!(dropped, 0);
    assert_eq!(
        commands,
        vec![
            AudioCommand::Play {
                handle: 1,
                tick: 0,
                path: "sfx/pickup.wav".into(),
                bus: AudioBus::Sfx,
                volume: 1.0,
                pitch: 1.0,
            },
            AudioCommand::Play {
                handle: 2,
                tick: 0,
                path: "ui/click.wav".into(),
                bus: AudioBus::Ui,
                volume: 0.5,
                pitch: 1.5,
            },
            AudioCommand::Play {
                handle: 3,
                tick: 0,
                path: "sfx/hit.wav".into(),
                bus: AudioBus::Sfx,
                volume: 0.8,
                pitch: 1.0,
            },
            AudioCommand::Bgm {
                handle: 4,
                tick: 0,
                path: "audio/bgm.ogg".into(),
            },
            AudioCommand::Bus {
                tick: 0,
                bus: AudioBus::Sfx,
                volume: 0.25,
            },
        ]
    );
}

#[test]
fn a_command_carries_the_tick_it_was_queued_at() {
    let mut sim = AppSim::boot("");
    let first = sim.eval_script_f64("engine.tick()").expect("a tick");
    assert_eq!(
        sim.eval_script_f64("engine.audio.play('a.wav')")
            .expect("a valid call"),
        1.0
    );
    sim.advance(STEP);
    let second = sim.eval_script_f64("engine.tick()").expect("a tick");
    assert!(second > first, "the tick advanced: {first} -> {second}");
    assert_eq!(
        sim.eval_script_f64("engine.audio.stop(1) ? 1 : 0")
            .expect("a valid stop"),
        1.0
    );
    assert_eq!(
        sim.eval_script_f64("engine.audio.stop(1) ? 1 : 0")
            .expect("a second stop"),
        0.0,
        "a handle stops once"
    );
    let (commands, _) = drain(&mut sim);
    assert_eq!(
        commands,
        vec![
            AudioCommand::Play {
                handle: 1,
                tick: first as u32,
                path: "a.wav".into(),
                bus: AudioBus::Sfx,
                volume: 1.0,
                pitch: 1.0,
            },
            AudioCommand::Stop {
                tick: second as u32,
                handle: 1,
            },
        ]
    );
}

#[test]
fn wrong_argument_types_throw_english_errors_and_queue_nothing() {
    let mut sim = AppSim::boot("");
    let cases = [
        (
            "engine.audio.play(3)",
            "engine.audio.play: path must be a string",
        ),
        (
            "engine.audio.play('a.wav', 3)",
            "engine.audio.play: opts must be an object",
        ),
        (
            "engine.audio.play('a.wav', { volume: '1' })",
            "engine.audio.play: volume must be a number",
        ),
        (
            "engine.audio.play('a.wav', { bus: 2 })",
            "engine.audio.play: bus must be a string",
        ),
        (
            "engine.audio.bgm(3)",
            "engine.audio.bgm: path must be a string",
        ),
        (
            "engine.audio.stop('1')",
            "engine.audio.stop: handle must be a number",
        ),
        (
            "engine.audio.bus(3, 1)",
            "engine.audio.bus: bus must be a string",
        ),
        (
            "engine.audio.bus('sfx', '1')",
            "engine.audio.bus: volume must be a number",
        ),
    ];
    for (src, needle) in cases {
        let error = sim.eval_script(src).expect_err(src);
        assert!(error.contains(needle), "{src}: {error}");
    }
    assert!(drain(&mut sim).0.is_empty(), "a throw queues nothing");
}

#[test]
fn bad_values_answer_zero_or_false_and_queue_nothing() {
    let mut sim = AppSim::boot("");
    let cases = [
        "engine.audio.play('')",
        "engine.audio.play('a.wav', { volume: 2 })",
        "engine.audio.play('a.wav', { pitch: 0.4 })",
        "engine.audio.play('a.wav', { bus: 'bgm' })",
        "engine.audio.bgm('')",
    ];
    for src in cases {
        assert_eq!(
            sim.eval_script_f64(src).expect(src),
            0.0,
            "{src} answers the 0 refusal"
        );
    }
    for src in [
        "engine.audio.bus('master', 1)",
        "engine.audio.bus('sfx', 2)",
    ] {
        assert_eq!(
            sim.eval_script_f64(&format!("{src} ? 1 : 0")).expect(src),
            0.0,
            "{src} answers false"
        );
    }
    assert!(drain(&mut sim).0.is_empty());
}
