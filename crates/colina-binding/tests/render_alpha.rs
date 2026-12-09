//! The render host's interpolation factor: the fraction of the next fixed
//! tick the accumulator already covers, read off the column view.

use colina_binding::{AppSim, STEP};

#[test]
fn an_authoring_edit_draws_the_current_tick_until_the_next_tick() {
    let mut sim = AppSim::boot("function update(dt) {}");
    sim.tick(STEP);
    sim.advance(STEP * 0.5);
    sim.sync_after_edit();
    let mut alpha = -1.0;
    sim.with_sprite_columns(|cols| alpha = cols.alpha);
    assert_eq!(
        alpha, 1.0,
        "the edit is drawn now, not interpolated from before it"
    );

    sim.tick(STEP);
    sim.with_sprite_columns(|cols| alpha = cols.alpha);
    assert_eq!(
        alpha, 0.0,
        "the next real tick resumes the accumulator share"
    );
}

#[test]
fn a_paused_host_can_pin_the_current_tick() {
    let mut sim = AppSim::boot("function update(dt) {}");
    sim.advance(STEP * 0.5);
    sim.set_draw_current(true);
    let mut alpha = -1.0;
    sim.with_sprite_columns(|cols| alpha = cols.alpha);
    assert_eq!(alpha, 1.0);
}

#[test]
fn the_column_view_carries_the_accumulator_share() {
    let mut sim = AppSim::boot("function update(dt) {}");
    sim.tick(STEP);
    let mut alpha = -1.0;
    sim.with_sprite_columns(|cols| alpha = cols.alpha);
    assert_eq!(alpha, 0.0, "an exact tick ends at the previous tick");

    sim.advance(STEP * 0.5);
    sim.with_sprite_columns(|cols| alpha = cols.alpha);
    assert!(
        (alpha - 0.5).abs() < 1e-6,
        "half a tick draws halfway: {alpha}"
    );

    sim.advance(STEP * 1.25);
    sim.with_sprite_columns(|cols| alpha = cols.alpha);
    assert!(
        (alpha - 0.75).abs() < 1e-6,
        "one tick and a quarter leaves 0.75: {alpha}"
    );
}
