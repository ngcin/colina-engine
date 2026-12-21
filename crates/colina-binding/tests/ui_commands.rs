//! `engine.ui.*`: the script-facing table over the engine's command queue —
//! what each call queues, what a wrong argument does, and that nothing a
//! script asks for reaches the simulation.

use colina_binding::{AppSim, STEP};
use colina_engine::{state_hash, UiCommands, UiEdit, UiOp};

type Queued = (Vec<UiOp>, Vec<Option<String>>, u64);

fn queued(sim: &mut AppSim) -> Queued {
    let (commands, dropped) = sim.drain_ui_commands();
    let mut ops = Vec::new();
    let mut payloads = Vec::new();
    for command in commands {
        ops.push(command.op);
        payloads.push(command.payload);
    }
    (ops, payloads, dropped)
}

#[test]
fn every_call_queues_one_command_and_an_add_returns_its_id() {
    let mut sim = AppSim::boot(
        "var root = engine.ui.panel(0, { width: '100%', direction: 'column', gap: 8 });\n\
         var title = engine.ui.label(root, { px: 18, color: '#E6EDF1' }, 'VESPER');\n\
         var icon = engine.ui.image(root, { width: 16 }, { asset: 'abc', region: 2 });\n\
         engine.ui.patch(title, { px: 20 });\n\
         engine.ui.text(title, [{ t: 'HP ', px: 12 }, { icon: 'fire', size: 14 }]);\n\
         engine.ui.setImage(icon, { asset: 'def' });\n\
         engine.ui.remove(icon);\n",
    );
    assert_eq!(sim.script_error_count(), 0, "{:?}", sim.last_script_error());
    assert_eq!(sim.eval_script_f64("root").unwrap(), 1.0);
    assert_eq!(sim.eval_script_f64("title").unwrap(), 2.0);
    assert_eq!(sim.eval_script_f64("icon").unwrap(), 3.0);
    assert_eq!(
        sim.eval_script_f64("engine.ui.patch(title, {}) ? 1 : 0")
            .unwrap(),
        1.0,
        "an edit answers whether it was queued"
    );

    let (ops, payloads, dropped) = queued(&mut sim);
    assert_eq!(dropped, 0);
    assert_eq!(
        ops,
        vec![
            UiOp::Add { id: 1, parent: 0 },
            UiOp::Add { id: 2, parent: 1 },
            UiOp::Add { id: 3, parent: 1 },
            UiOp::Edit {
                edit: UiEdit::Style,
                id: 2
            },
            UiOp::Edit {
                edit: UiEdit::Text,
                id: 2
            },
            UiOp::Edit {
                edit: UiEdit::Image,
                id: 3
            },
            UiOp::Edit {
                edit: UiEdit::Remove,
                id: 3
            },
            UiOp::Edit {
                edit: UiEdit::Style,
                id: 2
            },
        ]
    );
    assert_eq!(
        payloads[0].as_deref(),
        Some(r#"{"style":{"width":"100%","direction":"column","gap":8}}"#)
    );
    assert_eq!(
        payloads[1].as_deref(),
        Some(r##"{"style":{"px":18,"color":"#E6EDF1"},"text":"VESPER"}"##)
    );
    assert_eq!(
        payloads[2].as_deref(),
        Some(r#"{"style":{"width":16},"image":{"asset":"abc","region":2}}"#)
    );
    assert_eq!(
        payloads[4].as_deref(),
        Some(r#"[{"t":"HP ","px":12},{"icon":"fire","size":14}]"#),
        "spans cross as the script wrote them"
    );
    assert_eq!(payloads[6].as_deref(), None, "a remove carries no payload");
    assert_eq!(
        queued(&mut sim).0.len(),
        0,
        "the drain leaves nothing behind"
    );
}

#[test]
fn a_wrong_argument_is_a_script_error_with_an_english_message() {
    let mut sim = AppSim::boot(
        "function update(dt) { engine.ui.label(0, [], 'x'); }\n\
         var built = engine.ui.panel(engine, {});\n",
    );
    assert_eq!(sim.script_error_count(), 1, "the throw at top level counts");
    let error = sim.last_script_error().unwrap().to_owned();
    assert!(
        error.contains("engine.ui.panel: parent must be an integer node id"),
        "{error}"
    );
    assert!(
        sim.eval_script_f64("built").is_err(),
        "the throw left the assignment undone"
    );

    // A throw inside a callback is caught and counted; the engine keeps going.
    sim.tick(STEP);
    assert_eq!(sim.script_error_count(), 2);
    assert!(sim
        .last_script_error()
        .unwrap()
        .contains("engine.ui.label: style must be an object"));
    assert!(!sim.fuse_tripped());
    let (ops, _, _) = queued(&mut sim);
    assert!(ops.is_empty(), "a refused call queues nothing");
}

#[test]
fn a_fractional_node_id_throws_before_any_command_is_queued() {
    let mut sim = AppSim::boot("");
    for (call, expected) in [
        (
            "engine.ui.panel(1.5, {})",
            "engine.ui.panel: parent must be an integer node id",
        ),
        (
            "engine.ui.patch(2.5, {})",
            "engine.ui.patch: id must be an integer node id",
        ),
        (
            "engine.ui.remove(3.5)",
            "engine.ui.remove: id must be an integer node id",
        ),
    ] {
        let error = sim.eval_script(call).expect_err(call);
        assert!(error.contains(expected), "{call}: {error}");
    }
    assert_eq!(sim.script_error_count(), 0, "REPL errors do not count");
    assert!(queued(&mut sim).0.is_empty(), "no command was queued");
}

#[test]
fn a_refused_command_throws_and_spends_no_id() {
    let mut sim = AppSim::boot(
        "var message = '';\n\
         try { for (;;) engine.ui.panel(0, {}); } catch (error) { message = error.message; }\n\
         try { engine.ui.panel(0, { bg: '#' + 'a'.repeat(5000) }); } catch (error) { message = error.message; }\n",
    );
    assert_eq!(
        sim.script_error_count(),
        0,
        "the script caught both refusals"
    );
    let (ops, _, dropped) = queued(&mut sim);
    assert_eq!(ops.len(), UiCommands::CAPACITY, "the queue filled up");
    assert_eq!(dropped, 2, "the add past the cap, then the oversized one");
    assert!(
        sim.last_script_error().is_none(),
        "a refusal the script handles is not an error"
    );
    assert_eq!(
        sim.eval_script_f64("message.indexOf('the command was refused') >= 0 ? 1 : 0")
            .unwrap(),
        1.0,
        "the refusal says what happened"
    );
    assert_eq!(
        sim.eval_script_f64("engine.ui.panel(0, {})").unwrap(),
        UiCommands::CAPACITY as f64 + 1.0,
        "a refused add spends no id: the next one continues the row"
    );
}

#[test]
fn ui_commands_never_reach_the_state_digest() {
    // The boot world with its script, and the same world whose script also
    // drives a panel layer: after the same ticks both must hash alike.
    let mut quiet = AppSim::new();
    let mut loud = AppSim::boot(&format!(
        "{}\n\
         var root = engine.ui.panel(0, {{}});\n\
         var hp = engine.ui.label(root, {{ px: 14 }}, 'HP');\n\
         var plain_update = update;\n\
         update = function (dt) {{\n\
             plain_update(dt);\n\
             engine.ui.patch(root, {{ width: (engine.tick() % 60) + 'px' }});\n\
             engine.ui.text(hp, 'HP ' + engine.tick());\n\
         }};\n",
        colina_binding::BOOT_JS
    ));
    assert_eq!(
        loud.script_error_count(),
        0,
        "{:?}",
        loud.last_script_error()
    );
    for _ in 0..30 {
        quiet.tick(STEP);
        loud.tick(STEP);
    }
    let (ops, _, dropped) = queued(&mut loud);
    assert_eq!(dropped, 0);
    assert_eq!(
        ops.iter()
            .filter(|op| matches!(op, UiOp::Edit { .. }))
            .count(),
        60,
        "a patch and a text edit per tick, after the two adds"
    );
    assert_eq!(
        state_hash(quiet.engine.borrow().world()).unwrap(),
        state_hash(loud.engine.borrow().world()).unwrap()
    );
}

#[test]
fn a_new_script_context_never_reuses_an_id() {
    let mut sim = AppSim::boot("var first = engine.ui.panel(0, {});");
    let _ = queued(&mut sim);
    sim.reload_script("var second = engine.ui.panel(0, {});")
        .expect("the replacement evaluates");
    assert_eq!(sim.eval_script_f64("second").unwrap(), 2.0);
    let (ops, _, _) = queued(&mut sim);
    assert_eq!(
        ops,
        vec![UiOp::Add { id: 2, parent: 0 }],
        "the id space belongs to the world, not to the script"
    );
}

#[test]
fn ui_events_cross_the_shim_once_with_state_diffs_then_actions() {
    let mut sim = AppSim::boot("");
    // An empty batch reuses one frozen array, so polling every tick allocates nothing.
    assert_eq!(
        sim.eval_script_f64("engine.ui.events() === engine.ui.events() ? 1 : 0")
            .unwrap(),
        1.0
    );
    sim.set_ui_hover(Some(colina_engine::UiHover {
        node: 5,
        path: vec![5, 2],
        x: 1.0,
        y: 2.0,
    }));
    sim.set_ui_scroll(colina_engine::UiScroll {
        node: 9,
        path: vec![9],
        x: 0.0,
        y: 0.0,
        offset: [0.0, 30.0],
        wheel: [0.0, 0.0],
    });
    sim.push_ui_pointer(
        colina_engine::UiPointerKind::Down,
        5,
        vec![5, 2],
        1.0,
        2.0,
        0,
    );
    let checked = sim
        .eval_script_f64(
            "(() => {
                const e = engine.ui.events();
                return e.length === 3
                    && e[0].type === 'enter' && e[0].node === 5 && e[0].path.join(',') === '5,2'
                    && typeof e[0].tick === 'number'
                    && e[1].type === 'scroll' && e[1].node === 9 && e[1].dy === 30
                    && e[2].type === 'down' && e[2].node === 5 && e[2].button === 0
                    ? 1 : 0;
            })()",
        )
        .unwrap();
    assert_eq!(checked, 1.0, "the batch carries state first, actions after");
    // The batch was taken once; the same states do not echo.
    assert_eq!(
        sim.eval_script_f64("engine.ui.events().length").unwrap(),
        0.0
    );
    assert_eq!(sim.ui_event_counts(), (0, 0));
    sim.clear_ui_events();
    sim.set_ui_hover(Some(colina_engine::UiHover {
        node: 6,
        path: vec![6],
        x: 0.0,
        y: 0.0,
    }));
    assert_eq!(
        sim.eval_script_f64("engine.ui.events()[0].type === 'enter' ? 1 : 0")
            .unwrap(),
        1.0,
        "clear forgets the reported state"
    );
}
