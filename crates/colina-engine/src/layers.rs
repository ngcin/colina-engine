//! Visibility-layer registry and view mask.
//!
//! Visibility is separate from draw order: [`crate::ordering::RenderOrder`]
//! decides where an entity is drawn, [`VisibilityLayer`] decides whether it is
//! drawn at all. One static name table, one mask, one answer: the sprite
//! columns, host picking and the selection ring all read visibility through
//! this module, so they never disagree about what is hidden.
//!
//! Slot order is the mask bit order: bit `i` (LSB first) covers slot `i`. Only
//! slots below [`LAYER_COUNT`] have a bit — any other number is always visible,
//! so content authored outside the slot range can never be lost by a mask.

use bevy_ecs::prelude::*;
use schemars::JsonSchema;
use serde::Serialize;
use ts_rs::TS;

/// One named visibility-layer slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, JsonSchema, TS)]
pub struct LayerDef {
    pub slot: u8,
    pub name: &'static str,
}

/// Fixed number of visibility-layer slots; the view mask has one bit per slot.
pub const LAYER_COUNT: u8 = 32;

/// Slot an entity belongs to unless it carries another [`VisibilityLayer`].
pub const DEFAULT_LAYER: u8 = 0;

/// Every visibility-layer slot visible.
pub const LAYER_MASK_ALL: u32 = u32::MAX;

/// Named slots, ascending by slot. A slot's mask bit is its own number, never
/// its position in this table.
///
/// Slot 0 is reserved for `default`; a project names the remaining slots. The
/// table is deliberately short until project-level naming exists.
pub const LAYERS: [LayerDef; 1] = [LayerDef {
    slot: DEFAULT_LAYER,
    name: "default",
}];

// The table is hand-maintained: refuse to compile if it stops being strictly
// ascending, repeats a slot or names a slot the mask cannot cover, because bit
// order and the exported table would drift.
const _: () = {
    let mut i = 0;
    while i < LAYERS.len() {
        assert!(LAYERS[i].slot < LAYER_COUNT);
        if i > 0 {
            assert!(LAYERS[i - 1].slot < LAYERS[i].slot);
        }
        i += 1;
    }
};

/// Visibility mask over the slots (bit `i` = slot `i` visible). A bevy
/// resource so the column store, picking and hosts read the same value.
#[derive(Resource, Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerMask(pub u32);

impl Default for LayerMask {
    fn default() -> Self {
        Self(LAYER_MASK_ALL)
    }
}

/// Which visibility-layer slot an entity belongs to.
///
/// An entity without this component belongs to [`DEFAULT_LAYER`]; the column
/// store, picking and the selection ring all apply that fallback themselves.
#[derive(Component, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VisibilityLayer(pub u8);

/// Whether visibility-layer slot `layer` is visible under `mask`: a slot in
/// `0..LAYER_COUNT` follows its bit, any other number is always visible.
pub fn layer_visible(layer: u8, mask: u32) -> bool {
    layer >= LAYER_COUNT || mask & (1 << layer) != 0
}

/// The mask stored in `world`, falling back to [`LAYER_MASK_ALL`] when the
/// resource is absent (an absent mask hides nothing, never panics).
pub fn layer_mask_of(world: &World) -> u32 {
    world
        .get_resource::<LayerMask>()
        .map(|mask| mask.0)
        .unwrap_or(LAYER_MASK_ALL)
}
