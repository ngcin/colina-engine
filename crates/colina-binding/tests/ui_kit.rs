//! The preinstalled UI kit over a real QuickJS context: what the builders
//! queue, how one tick dispatches a batch to a button, that a number queues an
//! edit only when its text changes, and that a throwing callback is a counted
//! script failure that does not stop the tick.

use colina_binding::{AppSim, STEP};
use colina_engine::{UiEdit, UiOp, UiPointerKind};

type Queued = (UiOp, Option<String>);

fn queued(sim: &mut AppSim) -> Vec<Queued> {
    sim.drain_ui_commands()
        .0
        .into_iter()
        .map(|command| (command.op, command.payload))
        .collect()
}

fn add(id: u32, parent: u32) -> UiOp {
    UiOp::Add { id, parent }
}

fn edit(edit: UiEdit, id: u32) -> UiOp {
    UiOp::Edit { edit, id }
}

const TEXT: UiEdit = UiEdit::Text;

#[test]
fn a_button_queues_a_panel_with_a_text_child_and_the_states() {
    let mut sim = AppSim::boot(
        "var root = engine.ui.panel(0, {});\n\
         var mute = engine.ui.button(root, {\n\
             panel: { bg: '#20242C', hover: { bg: '#2A2F3A' }, active: { bg: '#353B47' } },\n\
             label: { px: 16, color: '#E6EDF1' },\n\
         }, 'Mute', () => {});\n\
         engine.ui.setText(mute, 'Unmute');\n",
    );
    assert_eq!(sim.script_error_count(), 0, "{:?}", sim.last_script_error());
    assert_eq!(
        sim.eval_script_f64("engine.ui.button ? 1 : 0").unwrap(),
        1.0,
        "the kit is installed before the project script"
    );
    assert_eq!(
        sim.eval_script_f64("mute").unwrap(),
        2.0,
        "the button returns its panel id"
    );

    let queued = queued(&mut sim);
    assert_eq!(queued[0].0, add(1, 0), "the parent panel");
    assert_eq!(queued[1].0, add(2, 1), "the button panel");
    assert_eq!(queued[2].0, add(3, 2), "the text child");
    let panel = queued[1].1.as_deref().unwrap();
    assert!(panel.contains(r##""bg":"#20242C""##), "{panel}");
    assert!(
        panel.contains(r##""hover":{"bg":"#2A2F3A"}"##),
        "hover stays on the panel: {panel}"
    );
    assert!(
        panel.contains(r##""active":{"bg":"#353B47"}"##),
        "active stays on the panel: {panel}"
    );
    assert_eq!(
        queued[2].1.as_deref(),
        Some(r##"{"style":{"px":16,"color":"#E6EDF1"},"text":"Mute"}"##),
        "the label carries only its own style"
    );
    assert_eq!(queued[3].0, edit(TEXT, 3), "setText edits the text child");
    assert_eq!(queued[3].1.as_deref(), Some(r#""Unmute""#));
}

#[test]
fn a_background_image_fills_the_panel_before_the_text_is_added() {
    let mut sim = AppSim::boot(
        "engine.ui.button(0, { panel: {}, label: {}, background: { asset: 'abc', slice: [4, 4, 4, 4] } }, 'X', () => {});",
    );
    assert_eq!(sim.script_error_count(), 0, "{:?}", sim.last_script_error());
    let queued = queued(&mut sim);
    assert_eq!(queued[0].0, add(1, 0), "the button panel");
    assert_eq!(queued[1].0, add(2, 1), "the background image");
    let image = queued[1].1.as_deref().unwrap();
    assert!(
        image.contains(
            r#"{"position":"absolute","inset":[0,0,0,0],"width":"100%","height":"100%"}"#
        ),
        "the image fills the panel: {image}"
    );
    assert!(image.contains(r#""slice":[4,4,4,4]"#), "{image}");
    assert_eq!(
        queued[2].0,
        add(3, 1),
        "the label comes after the image, so the text paints over it"
    );
}

#[test]
fn a_click_on_the_text_fires_the_callback_once_and_the_script_still_sees_the_batch() {
    let mut sim = AppSim::boot(
        "var S = engine.state.declare({ clicks: 0, seen: -1 });\n\
         var mute = engine.ui.button(0, { panel: { bg: '#20242C' }, label: { px: 16 } }, 'Mute', () => {\n\
             S.clicks += 1;\n\
         });\n\
         function update(dt) { S.seen = engine.ui.events().length; }\n",
    );
    assert_eq!(sim.script_error_count(), 0, "{:?}", sim.last_script_error());
    let panel = sim.eval_script_f64("mute").unwrap() as u32;
    let label = panel + 1;
    let _ = queued(&mut sim);

    // The host hit-tests the text; the path carries the panel above it.
    sim.push_ui_pointer(UiPointerKind::Click, label, vec![label, panel], 4.0, 4.0, 0);
    sim.tick(STEP);
    assert_eq!(
        sim.eval_script_f64("S.clicks").unwrap(),
        1.0,
        "the callback ran exactly once"
    );
    assert_eq!(
        sim.eval_script_f64("S.seen").unwrap(),
        1.0,
        "the script's events() during update still saw the batch"
    );
    assert_eq!(
        sim.eval_script_f64("engine.ui.events().length").unwrap(),
        0.0,
        "the batch crossed once"
    );

    // A click whose path misses the panel does nothing; the next update still
    // runs and sees an empty batch.
    sim.push_ui_pointer(UiPointerKind::Click, 99, vec![99], 0.0, 0.0, 0);
    sim.tick(STEP);
    assert_eq!(sim.eval_script_f64("S.clicks").unwrap(), 1.0);
    assert_eq!(
        sim.eval_script_f64("S.seen").unwrap(),
        1.0,
        "the click was still reported"
    );
    sim.tick(STEP);
    assert_eq!(sim.eval_script_f64("S.seen").unwrap(), 0.0);
}

#[test]
fn a_number_queues_one_edit_per_change_and_formats_half_away_from_zero() {
    let mut sim = AppSim::boot(
        "var value = 0;\n\
         var units = 0;\n\
         engine.ui.number(0, { px: 18 }, () => value, { decimals: 2 });\n\
         engine.ui.number(0, { px: 12 }, () => units, {});\n",
    );
    assert_eq!(sim.script_error_count(), 0, "{:?}", sim.last_script_error());
    let created = queued(&mut sim);
    assert_eq!(created.len(), 2, "one label per number");
    assert_eq!(
        created[0].1.as_deref(),
        Some(r#"{"style":{"px":18},"text":"0.00"}"#),
        "the initial text is already formatted"
    );
    assert_eq!(
        created[1].1.as_deref(),
        Some(r#"{"style":{"px":12},"text":"0"}"#)
    );

    sim.eval_script("value = 1234.5; units = 2.5;").unwrap();
    sim.tick(STEP);
    assert_eq!(
        queued(&mut sim),
        vec![
            (edit(TEXT, 1), Some(r#""1,234.50""#.to_owned())),
            (edit(TEXT, 2), Some(r#""3""#.to_owned())),
        ],
        "thousands grouping, two decimals, half away from zero"
    );
    sim.tick(STEP);
    assert!(
        queued(&mut sim).is_empty(),
        "unchanged values queue nothing"
    );

    sim.eval_script("value = NaN; units = -2.5;").unwrap();
    sim.tick(STEP);
    assert_eq!(
        queued(&mut sim),
        vec![
            (edit(TEXT, 1), Some(r#""-""#.to_owned())),
            (edit(TEXT, 2), Some(r#""-3""#.to_owned())),
        ],
        "NaN shows '-'; a negative half rounds away from zero"
    );
    sim.tick(STEP);
    assert!(
        queued(&mut sim).is_empty(),
        "consecutive NaN queues nothing"
    );

    sim.eval_script("value = -0;").unwrap();
    sim.tick(STEP);
    assert_eq!(
        queued(&mut sim),
        vec![(edit(TEXT, 1), Some(r#""0.00""#.to_owned()))],
        "negative zero is zero, and the unchanged number queues nothing"
    );

    sim.eval_script("value = 1.005;").unwrap();
    sim.tick(STEP);
    assert_eq!(
        queued(&mut sim),
        vec![(edit(TEXT, 1), Some(r#""1.01""#.to_owned()))],
        "the decimal string rounds the half a float scale would lose"
    );
}

#[test]
fn a_throwing_callback_counts_and_does_not_stop_the_rest_of_the_batch() {
    let mut sim = AppSim::boot(
        "var S = engine.state.declare({ good: 0, updates: 0 });\n\
         var value = 0;\n\
         var bad = engine.ui.button(0, { panel: {}, label: {} }, 'Bad', () => {\n\
             throw new Error('boom');\n\
         });\n\
         var good = engine.ui.button(0, { panel: {}, label: {} }, 'Good', () => {\n\
             S.good += 1;\n\
         });\n\
         var shown = engine.ui.number(0, {}, () => value, {});\n\
         function update(dt) { S.updates += 1; }\n",
    );
    assert_eq!(sim.script_error_count(), 0, "{:?}", sim.last_script_error());
    let bad = sim.eval_script_f64("bad").unwrap() as u32;
    let good = sim.eval_script_f64("good").unwrap() as u32;
    sim.eval_script("value = 7;").unwrap();
    let _ = queued(&mut sim);

    sim.push_ui_pointer(
        UiPointerKind::Click,
        bad + 1,
        vec![bad + 1, bad],
        0.0,
        0.0,
        0,
    );
    sim.push_ui_pointer(
        UiPointerKind::Click,
        good + 1,
        vec![good + 1, good],
        0.0,
        0.0,
        0,
    );
    sim.tick(STEP);

    assert_eq!(
        sim.script_error_count(),
        1,
        "one dispatch pass reports one failure: {:?}",
        sim.last_script_error()
    );
    assert!(
        sim.last_script_error().unwrap().contains("boom"),
        "{:?}",
        sim.last_script_error()
    );
    assert!(!sim.fuse_tripped());
    assert_eq!(
        sim.eval_script_f64("S.good").unwrap(),
        1.0,
        "the later callback still ran"
    );
    assert_eq!(
        queued(&mut sim),
        vec![(edit(TEXT, 5), Some(r#""7""#.to_owned()))],
        "the number still refreshed"
    );

    sim.tick(STEP);
    assert_eq!(
        sim.eval_script_f64("S.updates").unwrap(),
        2.0,
        "the next tick's update still runs"
    );
    assert_eq!(sim.script_error_count(), 1, "no click, no new failure");
}

#[test]
fn a_removed_button_or_number_stops_receiving() {
    let mut sim = AppSim::boot(
        "var S = engine.state.declare({ clicks: 0 });\n\
         var value = 0;\n\
         var mute = engine.ui.button(0, { panel: {}, label: {} }, 'Mute', () => {\n\
             S.clicks += 1;\n\
         });\n\
         var shown = engine.ui.number(0, {}, () => value, {});\n\
         engine.ui.remove(mute);\n\
         engine.ui.remove(shown);\n",
    );
    assert_eq!(sim.script_error_count(), 0, "{:?}", sim.last_script_error());
    let mute = sim.eval_script_f64("mute").unwrap() as u32;
    let _ = queued(&mut sim);

    sim.push_ui_pointer(
        UiPointerKind::Click,
        mute + 1,
        vec![mute + 1, mute],
        0.0,
        0.0,
        0,
    );
    sim.tick(STEP);
    assert_eq!(
        sim.eval_script_f64("S.clicks").unwrap(),
        0.0,
        "a removed button has no callback"
    );
    sim.eval_script("value = 42;").unwrap();
    sim.tick(STEP);
    assert!(
        queued(&mut sim).is_empty(),
        "a removed number queues no edit"
    );
}

#[test]
fn removing_an_ancestor_unregisters_the_buttons_and_numbers_beneath_it() {
    let mut sim = AppSim::boot(
        "var S = engine.state.declare({ clicks: 0 });\n\
         var value = 0;\n\
         var close = false;\n\
         var dialog = engine.ui.panel(0, {});\n\
         var layer = engine.ui.panel(dialog, {});\n\
         var inner = engine.ui.panel(layer, {});\n\
         var mute = engine.ui.button(inner, { panel: {}, label: {} }, 'Mute', () => {\n\
             S.clicks += 1;\n\
         });\n\
         var shown = engine.ui.number(inner, {}, () => value, {});\n\
         function update(dt) {\n\
             if (close) {\n\
                 close = false;\n\
                 engine.ui.remove(dialog);\n\
             }\n\
         }\n",
    );
    assert_eq!(sim.script_error_count(), 0, "{:?}", sim.last_script_error());
    let _ = queued(&mut sim); // the host applies the tree the links come from

    // Close the dialog on one tick; the host drains the remove command after it.
    sim.eval_script("close = true;").unwrap();
    sim.tick(STEP);
    let _ = queued(&mut sim);

    // The next tick already knows the subtree: the click in its batch must not
    // reach the button, and the number must not track a dead node.
    let mute = sim.eval_script_f64("mute").unwrap() as u32;
    sim.push_ui_pointer(
        UiPointerKind::Click,
        mute + 1,
        vec![mute + 1, mute],
        0.0,
        0.0,
        0,
    );
    sim.eval_script("value = 7;").unwrap();
    sim.tick(STEP);
    assert_eq!(
        sim.eval_script_f64("S.clicks").unwrap(),
        0.0,
        "a click under the removed dialog reaches no callback"
    );
    assert!(
        queued(&mut sim).is_empty(),
        "the removed number queues no edit"
    );
    sim.tick(STEP);
    assert!(
        queued(&mut sim).is_empty(),
        "and it stays quiet on later ticks"
    );
}

#[test]
fn preserved_batches_merge_old_first_and_stay_bounded_like_the_event_queue() {
    let script = "var S = engine.state.declare({ length: -1, first: -1, last: -1 });\n\
                  var poll = false;\n\
                  function update(dt) {\n\
                      if (!poll) return;\n\
                      poll = false;\n\
                      const events = engine.ui.events();\n\
                      S.length = events.length;\n\
                      if (events.length > 0) {\n\
                          S.first = events[0].node;\n\
                          S.last = events[events.length - 1].node;\n\
                      }\n\
                  }\n";

    // A script polling every other tick gets both batches, oldest first.
    let mut sim = AppSim::boot(script);
    for node in [11, 22] {
        sim.push_ui_pointer(UiPointerKind::Click, node, vec![node], 0.0, 0.0, 0);
        sim.tick(STEP);
    }
    sim.eval_script("poll = true;").unwrap();
    sim.tick(STEP);
    assert_eq!(sim.eval_script_f64("S.length").unwrap(), 2.0);
    assert_eq!(sim.eval_script_f64("S.first").unwrap(), 11.0);
    assert_eq!(sim.eval_script_f64("S.last").unwrap(), 22.0);
    sim.eval_script("poll = true;").unwrap();
    sim.tick(STEP);
    assert_eq!(
        sim.eval_script_f64("S.length").unwrap(),
        0.0,
        "the merged batch crosses once"
    );

    // A script that never polls keeps the newest 64 batches (UiEvents::CAPACITY
    // reports), not an unbounded stream.
    let mut sim = AppSim::boot(script);
    for node in 1..=70 {
        sim.push_ui_pointer(UiPointerKind::Click, node, vec![node], 0.0, 0.0, 0);
        sim.tick(STEP);
    }
    sim.eval_script("poll = true;").unwrap();
    sim.tick(STEP);
    assert_eq!(sim.eval_script_f64("S.length").unwrap(), 64.0);
    assert_eq!(sim.eval_script_f64("S.first").unwrap(), 7.0);
    assert_eq!(sim.eval_script_f64("S.last").unwrap(), 70.0);
}

#[test]
fn a_self_parented_node_removal_terminates_and_dispatch_continues() {
    // The first add spends id 1, so a parent of 1 makes it its own parent. The
    // subtree walk must terminate, and the batch after it must still dispatch.
    let mut sim = AppSim::boot(
        "var S = engine.state.declare({ clicks: 0 });\n\
         var loop = engine.ui.panel(1, {});\n\
         var go = engine.ui.button(0, { panel: {}, label: {} }, 'Go', () => {\n\
             S.clicks += 1;\n\
         });\n\
         engine.ui.remove(loop);\n\
         function update(dt) {}\n",
    );
    assert_eq!(sim.script_error_count(), 0, "{:?}", sim.last_script_error());
    let _ = queued(&mut sim); // the self-parented remove must terminate here

    let go = sim.eval_script_f64("go").unwrap() as u32;
    sim.push_ui_pointer(UiPointerKind::Click, go + 1, vec![go + 1, go], 0.0, 0.0, 0);
    sim.tick(STEP);
    assert_eq!(
        sim.eval_script_f64("S.clicks").unwrap(),
        1.0,
        "the dispatch after the removal still ran"
    );
}

#[test]
fn a_script_without_kit_registrations_never_enters_the_dispatch_entry() {
    // With nothing registered the tick must not enter the kit: a dispatch
    // entry a script replaced with a thrower proves the entry is not called.
    let mut sim = AppSim::boot(
        "globalThis.__colina_ui_kit_dispatch = () => { throw new Error('entered'); };\n\
         function update(dt) {}\n",
    );
    for _ in 0..3 {
        sim.tick(STEP);
    }
    assert_eq!(sim.script_error_count(), 0, "{:?}", sim.last_script_error());
}

#[test]
fn the_kit_source_stays_within_its_budget() {
    const SOURCE: &str = include_str!("../../../assets/scripts/ui_kit.js");
    assert!(
        SOURCE.len() <= 6 * 1024,
        "ui_kit.js is {} bytes (limit 6144)",
        SOURCE.len()
    );
    for assignment in ["ui.button =", "ui.number =", "ui.setText ="] {
        assert!(SOURCE.contains(assignment), "missing {assignment}");
    }
    assert!(
        !SOURCE.contains("toLocaleString"),
        "the kit formats deterministically"
    );
}
