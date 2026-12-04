//! Render ordering contract.
//!
//! Sort key = `(layer, y_sort ? global.y : z, OrderSerial)`. Runtime entity
//! indices / archetype order must never enter the key. `RenderIndex: Vec<u32>`
//! holds SoA row numbers, so sorting only permutes the index, never the rows.

use std::cmp::Ordering;

use bevy_ecs::prelude::*;

use crate::identity::OrderSerial;

/// Explicit render order component; `z` is order, not a coordinate.
#[derive(Component, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RenderOrder {
    pub layer: i16,
    pub z: i32,
    pub y_sort: bool,
}

/// One row's evaluated sort key.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RenderKey {
    pub layer: i16,
    /// `global.y` for y-sorted rows, `z` cast to `f32` otherwise.
    pub depth: f32,
    pub serial: OrderSerial,
}

impl RenderKey {
    pub fn for_row(order: RenderOrder, global_y: f32, serial: OrderSerial) -> Self {
        Self {
            layer: order.layer,
            depth: if order.y_sort {
                global_y
            } else {
                order.z as f32
            },
            serial,
        }
    }

    /// Total order: layer, then depth, then `OrderSerial` as the unique tie-break.
    /// `f32::total_cmp` keeps NaN / -0.0 deterministic.
    pub fn cmp_total(&self, other: &Self) -> Ordering {
        self.layer
            .cmp(&other.layer)
            .then_with(|| self.depth.total_cmp(&other.depth))
            .then_with(|| self.serial.cmp(&other.serial))
    }
}

/// Sort `(soa_row, order, global_y, serial)` rows into a render permutation.
///
/// Row ids may be any `u32`; keys are evaluated once, then sorted with a stable
/// sort so identical inputs produce identical permutations.
pub fn build_render_index(rows: &[(u32, RenderOrder, f32, OrderSerial)]) -> Vec<u32> {
    let keys: Vec<RenderKey> = rows
        .iter()
        .map(|(_, order, global_y, serial)| RenderKey::for_row(*order, *global_y, *serial))
        .collect();
    let mut positions: Vec<u32> = (0..rows.len() as u32).collect();
    positions.sort_by(|a, b| keys[*a as usize].cmp_total(&keys[*b as usize]));
    positions
        .iter()
        .map(|&position| rows[position as usize].0)
        .collect()
}
