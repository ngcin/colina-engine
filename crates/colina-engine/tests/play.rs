//! Play session payloads: entry warnings and the exit reconciliation rule.

use colina_engine::play::{
    enter_warnings, play_enter_json, play_exit_json, play_failure_json, reconcile_play_exit,
    PlayEnter, PlayExit, PlayFailure, PLAY_ENTITY_SOFT_LIMIT,
};
use colina_engine::state_hash::EntityHash;
use colina_engine::stats::GpuCounts;
use serde_json::{json, Value};

fn row(handle: &str, hash: &str) -> EntityHash {
    EntityHash {
        handle: handle.to_owned(),
        hash: hash.to_owned(),
    }
}

/// The payloads derive no `Debug` (they only cross a serializer), so the tests
/// unwrap their two arms by hand.
fn pass(result: Result<PlayExit, PlayFailure>) -> PlayExit {
    match result {
        Ok(exit) => exit,
        Err(failure) => panic!("unexpected play failure: {}", failure.error),
    }
}

fn fail(result: Result<PlayExit, PlayFailure>) -> PlayFailure {
    match result {
        Ok(_) => panic!("expected a play failure"),
        Err(failure) => failure,
    }
}

#[test]
fn identical_tables_and_gpu_counts_pass() {
    let before = vec![row("local:1", "aa"), row("entity:2", "bb")];
    let gpu = GpuCounts {
        buffers: 3,
        bind_groups: 2,
        ..GpuCounts::default()
    };
    let exit = pass(reconcile_play_exit(&before, &before, gpu, gpu));
    assert!(exit.ok);
    assert_eq!(exit.entities, 2);
    assert_eq!(exit.gpu_enter, gpu);
    assert_eq!(exit.gpu_exit, gpu);
}

#[test]
fn texture_objects_are_reconciled_with_the_other_gpu_counts() {
    // A texture upload during a session moves three ledger categories; a
    // reconciliation that only watched the first six object kinds would pass
    // silently (the asset loader can finish a read while Play runs).
    let before = vec![row("local:1", "aa")];
    let exit_gpu = GpuCounts {
        textures: 1,
        texture_views: 1,
        samplers: 1,
        ..GpuCounts::default()
    };
    let failure = fail(reconcile_play_exit(
        &before,
        &before,
        GpuCounts::default(),
        exit_gpu,
    ));
    for category in ["textures 0 -> 1", "texture_views 0 -> 1", "samplers 0 -> 1"] {
        assert!(failure.error.contains(category), "{}", failure.error);
    }
}

#[test]
fn duplicate_rows_pair_up_as_a_multiset() {
    let doubled = vec![row("local:1", "aa"), row("local:1", "aa")];
    let single = vec![row("local:1", "aa")];
    pass(reconcile_play_exit(
        &single,
        &single,
        GpuCounts::default(),
        GpuCounts::default(),
    ));

    let failure = fail(reconcile_play_exit(
        &doubled,
        &single,
        GpuCounts::default(),
        GpuCounts::default(),
    ));
    assert!(failure.error.contains("missing 1"), "{}", failure.error);
    assert!(failure.error.contains("added 0"), "{}", failure.error);
}

#[test]
fn exit_mismatches_are_reported_with_counts_and_handles() {
    struct ExitCase<'a> {
        label: &'a str,
        after: &'a [EntityHash],
        gpu_enter: GpuCounts,
        gpu_exit: GpuCounts,
        needles: &'a [&'a str],
    }

    let before = vec![
        row("local:1", "aa"),
        row("local:2", "bb"),
        row("local:3", "cc"),
    ];
    let changed = vec![
        row("local:1", "aa"),
        row("local:2", "dd"),
        row("local:3", "cc"),
    ];
    let dropped = vec![row("local:1", "aa"), row("local:2", "bb")];
    let added = vec![
        row("local:1", "aa"),
        row("local:2", "bb"),
        row("local:3", "cc"),
        row("local:9", "ee"),
    ];
    let gpu = GpuCounts::default();
    let leased_buffers = GpuCounts { buffers: 4, ..gpu };
    let cases = [
        ExitCase {
            label: "changed value",
            after: &changed,
            gpu_enter: gpu,
            gpu_exit: gpu,
            needles: &["missing 1", "added 1", "local:2"],
        },
        ExitCase {
            label: "dropped entity",
            after: &dropped,
            gpu_enter: gpu,
            gpu_exit: gpu,
            needles: &["missing 1", "added 0", "local:3"],
        },
        ExitCase {
            label: "added entity",
            after: &added,
            gpu_enter: gpu,
            gpu_exit: gpu,
            needles: &["missing 0", "added 1", "local:9"],
        },
        ExitCase {
            label: "gpu count",
            after: &before,
            gpu_enter: gpu,
            gpu_exit: leased_buffers,
            needles: &["buffers", "0 -> 4"],
        },
    ];
    for case in cases {
        let failure = fail(reconcile_play_exit(
            &before,
            case.after,
            case.gpu_enter,
            case.gpu_exit,
        ));
        assert!(!failure.ok, "{}: a mismatch must fail", case.label);
        for needle in case.needles {
            assert!(
                failure.error.contains(needle),
                "{}: {needle:?} missing in {:?}",
                case.label,
                failure.error
            );
        }
    }
}

#[test]
fn exit_failure_names_at_most_eight_handles() {
    let before: Vec<EntityHash> = (0..10)
        .map(|index| row(&format!("local:{index}"), "aa"))
        .collect();
    let failure = fail(reconcile_play_exit(
        &before,
        &[],
        GpuCounts::default(),
        GpuCounts::default(),
    ));
    assert!(failure.error.contains("missing 10"), "{}", failure.error);
    assert!(failure.error.contains("local:0"), "{}", failure.error);
    assert!(failure.error.contains("local:7"), "{}", failure.error);
    assert!(
        !failure.error.contains("local:8"),
        "only the first eight handles: {}",
        failure.error
    );
}

#[test]
fn enter_warnings_start_above_the_soft_limit() {
    for entities in [0, PLAY_ENTITY_SOFT_LIMIT - 1, PLAY_ENTITY_SOFT_LIMIT] {
        assert!(
            enter_warnings(entities, 0).is_empty(),
            "{entities} entities are within the limit"
        );
    }
    let warnings = enter_warnings(PLAY_ENTITY_SOFT_LIMIT + 1, 0);
    assert_eq!(warnings.len(), 1, "exactly one warning above the limit");
    assert!(warnings[0].contains("10001"), "{}", warnings[0]);
    assert!(warnings[0].contains("soft limit"), "{}", warnings[0]);
}

#[test]
fn enter_warnings_exempt_swarm_members_from_the_soft_limit() {
    assert!(
        enter_warnings(16_000, 6_000).is_empty(),
        "16000 entities with 6000 swarm members count 10000 and pass"
    );
    assert!(
        enter_warnings(200_000, 190_000).is_empty(),
        "a large swarm keeps the counted total at the limit"
    );
    assert!(
        enter_warnings(PLAY_ENTITY_SOFT_LIMIT + 1, 200_000).is_empty(),
        "swarm members beyond the total never underflow the count"
    );
    let warnings = enter_warnings(16_001, 6_000);
    assert_eq!(warnings.len(), 1, "exactly one warning above the limit");
    assert!(
        warnings[0].starts_with("10001 entities exceed"),
        "the text names the non-swarm count: {}",
        warnings[0]
    );
    assert!(warnings[0].contains("soft limit"), "{}", warnings[0]);
    let warnings = enter_warnings(20_000, 5_000);
    assert_eq!(warnings.len(), 1);
    assert!(warnings[0].contains("15000"), "{}", warnings[0]);
}

#[test]
fn play_reports_pin_their_json_shape() {
    let enter = PlayEnter {
        ok: true,
        entities: 3,
        warnings: vec!["careful".to_owned()],
    };
    assert_eq!(
        play_enter_json(&enter),
        r#"{"ok":true,"entities":3,"warnings":["careful"]}"#,
        "key order and spelling are part of the host contract"
    );

    let exit = pass(reconcile_play_exit(
        &[],
        &[],
        GpuCounts::default(),
        GpuCounts::default(),
    ));
    let parsed: Value =
        serde_json::from_str(&play_exit_json(&exit)).expect("the exit report is JSON");
    assert_eq!(
        parsed,
        json!({
            "ok": true,
            "entities": 0,
            "gpu_enter": {
                "buffers": 0,
                "bind_groups": 0,
                "bind_group_layouts": 0,
                "pipeline_layouts": 0,
                "render_pipelines": 0,
                "shader_modules": 0,
                "textures": 0,
                "texture_views": 0,
                "samplers": 0,
            },
            "gpu_exit": {
                "buffers": 0,
                "bind_groups": 0,
                "bind_group_layouts": 0,
                "pipeline_layouts": 0,
                "render_pipelines": 0,
                "shader_modules": 0,
                "textures": 0,
                "texture_views": 0,
                "samplers": 0,
            },
        })
    );
    assert_eq!(
        play_failure_json(&PlayFailure {
            ok: false,
            error: "no play session".to_owned(),
        }),
        r#"{"ok":false,"error":"no play session"}"#
    );
}
