//! The render host's interpolation factor: the fraction of the next fixed
//! tick the accumulator already covers, read off the column view.

use colina_binding::{AppSim, STEP};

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
