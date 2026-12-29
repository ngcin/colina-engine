//! Pure double-grid terrain derivation.
//!
//! A terrain layer stores one terrain id (`0` = unset) per world cell on a
//! `width x height` grid. Its display grid is `(width + 1) x (height + 1)`:
//! display cell `(vx, vy)` sits on the corner shared by the world cells
//! `(vx - 1, vy - 1)`, `(vx, vy - 1)`, `(vx - 1, vy)` and `(vx, vy)`. For one
//! terrain of level `L`, each of those four corners sets a mask bit when the
//! world cell is inside the map and holds a terrain whose level is at least
//! `L` (bit 0 for `(vx - 1, vy - 1)`, bit 1 for `(vx, vy - 1)`, bit 2 for
//! `(vx - 1, vy)`, bit 3 for `(vx, vy)`). Code `0` draws nothing; any other
//! code draws that terrain's `tiles[code]`.
//!
//! Output is ordered by level ascending, then `vy`, then `vx`. The function is
//! pure integer math with fixed traversal order; derived tiles are display
//! data and are never stored or hashed.

use std::collections::BTreeMap;

use crate::data::{TerrainEntry, TerrainTileRef};

/// One display tile produced by the derivation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DerivedTile {
    /// Terrain id whose mask selected the tile.
    pub terrain_id: u16,
    /// Stack level of that terrain.
    pub level: u16,
    /// Zero-based position of the terrain in ascending level order.
    pub level_index: u16,
    /// Display column (`0..=width`).
    pub vx: u32,
    /// Display row (`0..=height`).
    pub vy: u32,
    /// Atlas cell to draw at the display position.
    pub tile: TerrainTileRef,
}

/// Terrain definitions ordered for derivation, with the level of each id.
pub struct TerrainIndex<'a> {
    ordered: Vec<&'a TerrainEntry>,
    levels: BTreeMap<u16, u16>,
}

impl<'a> TerrainIndex<'a> {
    /// Sort the terrains by ascending level (id breaks ties deterministically)
    /// and build the id-to-level lookup. Id zero is never a terrain and is
    /// ignored.
    pub fn new(terrains: &'a [TerrainEntry]) -> Self {
        let mut ordered: Vec<&TerrainEntry> =
            terrains.iter().filter(|terrain| terrain.id != 0).collect();
        ordered.sort_by_key(|terrain| (terrain.level, terrain.id));
        let mut levels = BTreeMap::new();
        for terrain in &ordered {
            levels.entry(terrain.id).or_insert(terrain.level);
        }
        Self { ordered, levels }
    }

    /// Terrains in ascending level order.
    pub fn ordered(&self) -> &[&'a TerrainEntry] {
        &self.ordered
    }

    /// Stack level of one terrain id, if the tile set declares it.
    pub fn level_of(&self, id: u16) -> Option<u16> {
        self.levels.get(&id).copied()
    }

    /// Four-corner mask of display cell `(vx, vy)` for one level threshold.
    pub fn corner_mask(
        &self,
        width: u32,
        height: u32,
        cells: &[u16],
        vx: u32,
        vy: u32,
        threshold: u16,
    ) -> u8 {
        let corner = |dx: i64, dy: i64| -> bool {
            let x = i64::from(vx) + dx;
            let y = i64::from(vy) + dy;
            if x < 0 || y < 0 {
                return false;
            }
            let (Ok(x), Ok(y)) = (u32::try_from(x), u32::try_from(y)) else {
                return false;
            };
            if x >= width || y >= height {
                return false;
            }
            let Some(index) = (y as usize)
                .checked_mul(width as usize)
                .and_then(|row| row.checked_add(x as usize))
            else {
                return false;
            };
            let Some(id) = cells.get(index).copied() else {
                return false;
            };
            self.levels
                .get(&id)
                .is_some_and(|level| *level >= threshold)
        };
        let mut mask = 0u8;
        if corner(-1, -1) {
            mask |= 1;
        }
        if corner(0, -1) {
            mask |= 2;
        }
        if corner(-1, 0) {
            mask |= 4;
        }
        if corner(0, 0) {
            mask |= 8;
        }
        mask
    }
}

/// Derive every display tile ordered by level ascending, then `vy`, then `vx`.
pub fn derive_tiles(
    width: u32,
    height: u32,
    cells: &[u16],
    terrains: &[TerrainEntry],
) -> Vec<DerivedTile> {
    derive_tiles_in_bounds(
        width,
        height,
        cells,
        terrains,
        (0, 0, width.saturating_add(1), height.saturating_add(1)),
    )
}

/// Derive the display tiles of one half-open display rectangle
/// `(x0, y0)..(x1, y1)`, ordered by level ascending, then `vy`, then `vx`.
pub fn derive_tiles_in_bounds(
    width: u32,
    height: u32,
    cells: &[u16],
    terrains: &[TerrainEntry],
    bounds: (u32, u32, u32, u32),
) -> Vec<DerivedTile> {
    let index = TerrainIndex::new(terrains);
    let (x0, y0, x1, y1) = bounds;
    let mut out = Vec::new();
    for (level_index, terrain) in index.ordered().iter().enumerate() {
        let level_index = u16::try_from(level_index).unwrap_or(u16::MAX);
        for vy in y0..y1 {
            for vx in x0..x1 {
                let code = index.corner_mask(width, height, cells, vx, vy, terrain.level) as usize;
                if code == 0 {
                    continue;
                }
                let Some(tile) = terrain.tiles.get(code).copied().flatten() else {
                    continue;
                };
                out.push(DerivedTile {
                    terrain_id: terrain.id,
                    level: terrain.level,
                    level_index,
                    vx,
                    vy,
                    tile,
                });
            }
        }
    }
    out
}

/// Derive the display tiles of one display cell `(vx, vy)`, ordered by level
/// ascending.
pub fn derive_display_cell(
    width: u32,
    height: u32,
    cells: &[u16],
    terrains: &[TerrainEntry],
    vx: u32,
    vy: u32,
) -> Vec<DerivedTile> {
    derive_tiles_in_bounds(
        width,
        height,
        cells,
        terrains,
        (vx, vy, vx.saturating_add(1), vy.saturating_add(1)),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One terrain whose tile for code `c` encodes `c` in its column, so the
    /// selected code is visible from the derived tile alone.
    fn terrain(id: u16, level: u16, blocking: bool) -> TerrainEntry {
        let mut tiles = [None; 16];
        for (code, slot) in tiles.iter_mut().enumerate().skip(1) {
            *slot = Some(TerrainTileRef {
                source: 0,
                col: code as u8,
                row: 0,
            });
        }
        TerrainEntry {
            id,
            name: format!("Terrain {id}"),
            level,
            blocking,
            tiles,
        }
    }

    fn code_of(tile: TerrainTileRef) -> u8 {
        tile.col
    }

    #[test]
    fn the_sixteen_codes_follow_the_four_corner_bits() {
        let terrains = [terrain(7, 0, false)];
        // Four corner cells of display (1, 1) in bit order: bit0 (0, 0),
        // bit1 (1, 0), bit2 (0, 1), bit3 (1, 1).
        let corners = [(0usize, 0usize), (1, 0), (0, 1), (1, 1)];
        let cases: [(u8, &str); 16] = [
            (0, "empty"),
            (1, "convex corner top-left"),
            (2, "convex corner top-right"),
            (3, "straight edge top"),
            (4, "convex corner bottom-left"),
            (5, "straight edge left"),
            (6, "diagonal top-right / bottom-left"),
            (7, "concave corner missing bottom-right"),
            (8, "convex corner bottom-right"),
            (9, "diagonal top-left / bottom-right"),
            (10, "straight edge right"),
            (11, "concave corner missing bottom-left"),
            (12, "straight edge bottom"),
            (13, "concave corner missing top-right"),
            (14, "concave corner missing top-left"),
            (15, "full"),
        ];
        for (mask, label) in cases {
            let mut cells = vec![0u16; 4];
            for (bit, (x, y)) in corners.iter().enumerate() {
                if mask & (1 << bit) != 0 {
                    cells[y * 2 + x] = 7;
                }
            }
            let derived = derive_display_cell(2, 2, &cells, &terrains, 1, 1);
            if mask == 0 {
                assert!(derived.is_empty(), "{label}: code 0 draws nothing");
            } else {
                assert_eq!(derived.len(), 1, "{label}");
                assert_eq!(
                    code_of(derived[0].tile),
                    mask,
                    "{label}: code {mask} selects tiles[{mask}]"
                );
                assert_eq!((derived[0].vx, derived[0].vy), (1, 1));
            }
        }
    }

    #[test]
    fn out_of_map_corners_set_nothing_and_edges_use_only_inside_cells() {
        let terrains = [terrain(1, 0, false)];
        let cells = vec![1u16; 4];
        let index = TerrainIndex::new(&terrains);
        assert_eq!(index.corner_mask(2, 2, &cells, 0, 0, 0), 8);
        assert_eq!(index.corner_mask(2, 2, &cells, 2, 0, 0), 4);
        assert_eq!(index.corner_mask(2, 2, &cells, 0, 2, 0), 2);
        assert_eq!(index.corner_mask(2, 2, &cells, 2, 2, 0), 1);
        assert_eq!(index.corner_mask(2, 2, &cells, 1, 1, 0), 15);
        assert!(derive_display_cell(2, 2, &cells, &terrains, 3, 3).is_empty());
        assert!(derive_display_cell(2, 2, &cells, &terrains, 1, 1).len() == 1);
    }

    #[test]
    fn levels_derive_ascending_and_higher_levels_count_for_lower_ones() {
        // Levels: water 0, dirt 1, grass 2.
        let terrains = [
            terrain(1, 0, true),
            terrain(2, 1, false),
            terrain(3, 2, false),
        ];
        // 2 x 1 world strip: grass (level 2) beside dirt (level 1).
        let cells = vec![3u16, 2];
        let derived = derive_tiles(2, 1, &cells, &terrains);
        assert!(!derived.is_empty());
        let mut last_key = (0u16, 0u32, 0u32);
        for tile in &derived {
            let key = (tile.level_index, tile.vy, tile.vx);
            assert!(key >= last_key, "ordered by level, vy, vx: {derived:?}");
            last_key = key;
        }
        // Display cell (1, 1) corners: (0, 0) grass level 2 and (1, 0) dirt
        // level 1 -> bits 0 and 1; at water (level 0) and dirt (level 1) both
        // corners count, at grass (level 2) only the grass corner counts.
        let cell = derive_display_cell(2, 1, &cells, &terrains, 1, 1);
        let codes: Vec<(u16, u8)> = cell
            .iter()
            .map(|tile| (tile.terrain_id, code_of(tile.tile)))
            .collect();
        assert_eq!(codes, vec![(1, 3), (2, 3), (3, 1)]);
    }

    #[test]
    fn changing_one_world_cell_changes_only_the_four_adjacent_display_cells() {
        let terrains = [terrain(1, 0, false), terrain(2, 1, true)];
        let width = 5u32;
        let height = 4u32;
        let mut before = vec![2u16; (width * height) as usize];
        before[(width + 2) as usize] = 1;
        let mut after = before.clone();
        after[(width + 2) as usize] = 0;
        let map = |cells: &[u16]| {
            derive_tiles(width, height, cells, &terrains)
                .into_iter()
                .map(|tile| {
                    (
                        (tile.terrain_id, tile.level_index, tile.vx, tile.vy),
                        tile.tile,
                    )
                })
                .collect::<BTreeMap<_, _>>()
        };
        let left = map(&before);
        let right = map(&after);
        let mut changed: Vec<(u32, u32)> = left
            .iter()
            .map(|(&key, _)| (key.2, key.3))
            .chain(right.iter().map(|(&key, _)| (key.2, key.3)))
            .filter(|&(vx, vy)| {
                let same = |id: u16, level_index: u16| {
                    left.get(&(id, level_index, vx, vy)) == right.get(&(id, level_index, vx, vy))
                };
                !(same(1, 0) && same(2, 1))
            })
            .collect();
        changed.sort_unstable();
        changed.dedup();
        assert_eq!(
            changed,
            vec![(2, 1), (2, 2), (3, 1), (3, 2)],
            "only display cells (x..=x+1, y..=y+1) move"
        );
    }
}
