//! Overlap queries over `Collider` shapes.
//!
//! One query builds a throw-away uniform grid, tests the candidate pairs in a
//! canonical order and drops the grid. Nothing is cached and nothing changes
//! the world except the display-only [`CollisionMeters`]: the queries are a
//! read of the simulation, not a physics step, so there is no response system,
//! no contact manifold and no event stream.
//!
//! Order is keyed on `OrderSerial` only, never on raw entity bits: the same
//! serial and shape layout answers the same pairs whatever the archetype
//! iteration order is. The narrow phase is closed-interval (touching edges
//! count) and uses only multiplies, adds and compares, so it needs no libm
//! exemption and stays bit-identical on native and wasm.

use std::collections::HashMap;

use bevy_ecs::prelude::*;
use glam::Vec2;

use crate::components::{Collider, ColliderShape};
use crate::identity::OrderSerial;
use crate::script::script_entity;
use crate::transform::GlobalTransform;
use crate::world::EngineWorld;

/// Broad-phase cell edge, in world units.
pub const COLLISION_CELL: f32 = 64.0;
/// Most cells one shape may cover; a bigger span is refused instead of
/// allocating from authoring data.
pub const MAX_COLLISION_CELLS: usize = 4096;
/// Cap on one query's output: pair count for `overlaps`, partner count for
/// `overlaps_with`.
pub const MAX_COLLISION_PAIRS: usize = 4096;

/// Display-only counters for the host's performance page. Every field is
/// taken and reset by `EngineWorld::take_collision_meters`; none of them enters
/// the state digest, a snapshot or a save.
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq)]
pub struct CollisionMeters {
    /// Accepted queries since the last take.
    pub queries: u64,
    /// Narrow-phase tests performed since the last take.
    pub pair_tests: u64,
    /// Wall time the host measured; the engine never reads a clock.
    pub query_ms: f64,
}

/// Why a query was refused. Reported as English text, never a panic.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CollisionError {
    /// The shape's extent or the entity position is not a finite number.
    NonFinite { entity: Entity, field: &'static str },
    /// The shape carries a non-positive or non-finite extent.
    InvalidGeometry { entity: Entity },
    /// One shape covers more grid cells than [`MAX_COLLISION_CELLS`].
    TooManyCells { entity: Entity, cells: usize },
    /// `overlaps` found more pairs than [`MAX_COLLISION_PAIRS`].
    TooManyPairs { pairs: usize },
    /// `overlaps_with` found more partners than [`MAX_COLLISION_PAIRS`].
    TooManyPartners { partners: usize },
}

impl std::fmt::Display for CollisionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NonFinite { entity, field } => write!(
                f,
                "entity {} has a non-finite {field}",
                entity.to_bits()
            ),
            Self::InvalidGeometry { entity } => write!(
                f,
                "the collider of entity {} has non-positive or non-finite extents",
                entity.to_bits()
            ),
            Self::TooManyCells { entity, cells } => write!(
                f,
                "the collider of entity {} covers {cells} grid cells (limit {MAX_COLLISION_CELLS})",
                entity.to_bits()
            ),
            Self::TooManyPairs { pairs } => write!(
                f,
                "{pairs} overlapping pairs exceed the {MAX_COLLISION_PAIRS}-pair cap, narrow the query with engine.overlaps_with"
            ),
            Self::TooManyPartners { partners } => write!(
                f,
                "{partners} overlaps exceed the {MAX_COLLISION_PAIRS}-partner cap, narrow the query with engine.overlaps_with"
            ),
        }
    }
}

impl std::error::Error for CollisionError {}

/// One participating entity in canonical (`OrderSerial`) order.
struct QueryRow {
    entity: Entity,
    serial: u64,
    center: Vec2,
    shape: ColliderShape,
}

/// Uniform grid of canonical row indices; insertion order is canonical order.
struct Grid {
    buckets: HashMap<(i64, i64), Vec<usize>>,
    spans: Vec<(i64, i64, i64, i64)>,
}

impl Grid {
    fn build(rows: &[QueryRow]) -> Result<Self, CollisionError> {
        let mut grid = Self {
            buckets: HashMap::new(),
            spans: Vec::with_capacity(rows.len()),
        };
        for (index, row) in rows.iter().enumerate() {
            if !row.shape.is_valid() {
                return Err(CollisionError::InvalidGeometry { entity: row.entity });
            }
            let half = row.shape.half_extents();
            let (x0, y0, x1, y1) = cell_span(row.entity, row.center - half, row.center + half)?;
            for x in x0..=x1 {
                for y in y0..=y1 {
                    grid.buckets.entry((x, y)).or_default().push(index);
                }
            }
            grid.spans.push((x0, y0, x1, y1));
        }
        Ok(grid)
    }

    /// Every row sharing at least one cell with `index`, including itself and
    /// rows before it. Order follows the insertion (canonical) order.
    fn candidates(&self, index: usize) -> Vec<usize> {
        let (x0, y0, x1, y1) = self.spans[index];
        let mut out = Vec::new();
        for x in x0..=x1 {
            for y in y0..=y1 {
                if let Some(rows) = self.buckets.get(&(x, y)) {
                    out.extend_from_slice(rows);
                }
            }
        }
        out
    }
}

/// Cell range a shape covers, refused above the per-row cap. A non-finite
/// bound is reported as such; a span so far from the origin that it cannot be
/// addressed is refused with the same cap error.
fn cell_span(entity: Entity, min: Vec2, max: Vec2) -> Result<(i64, i64, i64, i64), CollisionError> {
    let (x0, x1) = (floor_cell(entity, min.x)?, floor_cell(entity, max.x)?);
    let (y0, y1) = (floor_cell(entity, min.y)?, floor_cell(entity, max.y)?);
    let cells = (x1 - x0 + 1.0) * (y1 - y0 + 1.0);
    if !cells.is_finite() || cells > MAX_COLLISION_CELLS as f64 {
        let cells = cells.min(usize::MAX as f64) as usize;
        return Err(CollisionError::TooManyCells { entity, cells });
    }
    Ok((x0 as i64, y0 as i64, x1 as i64, y1 as i64))
}

/// Floor cell coordinate as `f64`; the caller bounds it before narrowing.
fn floor_cell(entity: Entity, value: f32) -> Result<f64, CollisionError> {
    if !value.is_finite() {
        return Err(CollisionError::NonFinite {
            entity,
            field: "position",
        });
    }
    let cell = (value as f64 / f64::from(COLLISION_CELL)).floor();
    if cell < i64::MIN as f64 || cell > i64::MAX as f64 {
        return Err(CollisionError::TooManyCells {
            entity,
            cells: usize::MAX,
        });
    }
    Ok(cell)
}

/// Participating rows (`Collider` + `GlobalTransform` + `OrderSerial`) in
/// canonical order. Raw entity bits never enter the ordering.
fn collect_rows(world: &World) -> Vec<QueryRow> {
    let mut rows: Vec<QueryRow> =
        match QueryState::<(Entity, &Collider, &GlobalTransform, &OrderSerial)>::try_new(world) {
            Some(query) => query
                .iter_manual(world)
                .map(|(entity, collider, global, serial)| QueryRow {
                    entity,
                    serial: serial.0,
                    center: global.translation() + collider.offset,
                    shape: collider.shape,
                })
                .collect(),
            None => Vec::new(),
        };
    rows.sort_unstable_by_key(|row| row.serial);
    rows
}

/// Closed-interval narrow phase. Only multiplies, adds and compares: no
/// `sqrt`, no transcendental function.
fn shapes_overlap(a: &QueryRow, b: &QueryRow) -> bool {
    match (a.shape, b.shape) {
        (ColliderShape::Aabb { half: ha }, ColliderShape::Aabb { half: hb }) => {
            let dx = (a.center.x - b.center.x).abs();
            let dy = (a.center.y - b.center.y).abs();
            dx <= ha.x + hb.x && dy <= ha.y + hb.y
        }
        (ColliderShape::Circle { radius: ra }, ColliderShape::Circle { radius: rb }) => {
            let dx = a.center.x - b.center.x;
            let dy = a.center.y - b.center.y;
            let sum = ra + rb;
            dx * dx + dy * dy <= sum * sum
        }
        (circle, boxed) => {
            let (circle_center, radius, box_center, half) = match (circle, boxed) {
                (ColliderShape::Circle { radius }, ColliderShape::Aabb { half }) => {
                    (a.center, radius, b.center, half)
                }
                (ColliderShape::Aabb { half }, ColliderShape::Circle { radius }) => {
                    (b.center, radius, a.center, half)
                }
                _ => unreachable!("the outer match has only circle/box and box/circle here"),
            };
            let min = box_center - half;
            let max = box_center + half;
            let closest_x = clamp(circle_center.x, min.x, max.x);
            let closest_y = clamp(circle_center.y, min.y, max.y);
            let dx = circle_center.x - closest_x;
            let dy = circle_center.y - closest_y;
            dx * dx + dy * dy <= radius * radius
        }
    }
}

/// `f32::clamp` without its panic on an inverted range; the extents are
/// validated positive before a query reaches here.
fn clamp(value: f32, min: f32, max: f32) -> f32 {
    if value < min {
        min
    } else if value > max {
        max
    } else {
        value
    }
}

/// Every overlapping pair in canonical order, flattened as entity ids, two
/// per pair; each pair opens with the smaller serial and pairs sort by
/// `(serial_a, serial_b)`.
pub fn query_overlaps(world: &mut World) -> Result<Vec<Entity>, CollisionError> {
    let rows = collect_rows(world);
    let grid = Grid::build(&rows)?;
    let mut pairs = Vec::new();
    let mut pair_tests = 0u64;
    for (index, row) in rows.iter().enumerate() {
        let mut candidates = grid.candidates(index);
        candidates.sort_unstable();
        candidates.dedup();
        for other in candidates {
            // The pair is produced once, at the smaller serial side.
            if other <= index {
                continue;
            }
            pair_tests += 1;
            if shapes_overlap(row, &rows[other]) {
                if pairs.len() >= MAX_COLLISION_PAIRS * 2 {
                    return Err(CollisionError::TooManyPairs {
                        pairs: MAX_COLLISION_PAIRS + 1,
                    });
                }
                pairs.push(row.entity);
                pairs.push(rows[other].entity);
            }
        }
    }
    record(world, pair_tests);
    Ok(pairs)
}

/// Partners of `target` in ascending `OrderSerial`; an absent id, a dead
/// entity or one without a collider answers an empty list.
pub fn query_overlaps_with(
    world: &mut World,
    target: Option<Entity>,
) -> Result<Vec<Entity>, CollisionError> {
    let Some(target) = target else {
        record(world, 0);
        return Ok(Vec::new());
    };
    let rows = collect_rows(world);
    let grid = Grid::build(&rows)?;
    let Some(index) = rows.iter().position(|row| row.entity == target) else {
        record(world, 0);
        return Ok(Vec::new());
    };
    let mut candidates = grid.candidates(index);
    candidates.sort_unstable();
    candidates.dedup();
    let mut partners = Vec::new();
    let mut pair_tests = 0u64;
    for other in candidates {
        if other == index {
            continue;
        }
        pair_tests += 1;
        if shapes_overlap(&rows[index], &rows[other]) {
            if partners.len() >= MAX_COLLISION_PAIRS {
                return Err(CollisionError::TooManyPartners {
                    partners: MAX_COLLISION_PAIRS + 1,
                });
            }
            partners.push(rows[other].entity);
        }
    }
    record(world, pair_tests);
    Ok(partners)
}

fn record(world: &mut World, pair_tests: u64) {
    if let Some(mut meters) = world.get_resource_mut::<CollisionMeters>() {
        meters.queries += 1;
        meters.pair_tests += pair_tests;
    }
}

/// Parse the script surface's `(shape, a, b)` triple. `None` is the idempotent
/// `"none"` unload; a bad word, a missing size or a non-positive / non-finite
/// size is an English reason and leaves the component untouched.
pub fn parse_script_shape(
    shape: &str,
    a: Option<f32>,
    b: Option<f32>,
) -> Result<Option<ColliderShape>, String> {
    match shape {
        "none" => {
            if a.is_some() || b.is_some() {
                return Err("\"none\" takes no size arguments".to_owned());
            }
            Ok(None)
        }
        "box" => {
            let (width, height) = match (a, b) {
                (Some(width), Some(height)) => (width, height),
                _ => return Err("a box collider needs a full width and height".to_owned()),
            };
            let half = Vec2::new(width * 0.5, height * 0.5);
            if !width.is_finite()
                || !height.is_finite()
                || !half.is_finite()
                || half.x <= 0.0
                || half.y <= 0.0
            {
                return Err(format!(
                    "box width and height must be positive finite numbers, got ({width}, {height})"
                ));
            }
            Ok(Some(ColliderShape::Aabb { half }))
        }
        "circle" => {
            let radius = a.ok_or_else(|| "a circle collider needs a radius".to_owned())?;
            if !radius.is_finite() || radius <= 0.0 {
                return Err(format!(
                    "circle radius must be a positive finite number, got {radius}"
                ));
            }
            Ok(Some(ColliderShape::Circle { radius }))
        }
        other => Err(format!(
            "shape must be \"box\", \"circle\" or \"none\", got \"{other}\""
        )),
    }
}

impl EngineWorld {
    /// `engine.collider(id, shape, a?, b?)`: attach, resize or remove the
    /// entity's collider. The offset of an existing collider is kept; the
    /// script surface never writes it.
    pub fn set_collider(
        &mut self,
        id: i64,
        shape: &str,
        a: Option<f32>,
        b: Option<f32>,
    ) -> Result<(), String> {
        let entity = script_entity(id).ok_or_else(|| format!("{id} is not an entity id"))?;
        let world = self.world();
        if world.get_entity(entity).is_err() {
            return Err(format!("{id} is not a live entity"));
        }
        if world.get::<GlobalTransform>(entity).is_none() {
            return Err(format!("{id} has no global transform"));
        }
        let shape = parse_script_shape(shape, a, b)?;
        let world = self.world_mut();
        match shape {
            Some(shape) => {
                let offset = world
                    .get::<Collider>(entity)
                    .map_or(Vec2::ZERO, |collider| collider.offset);
                world.entity_mut(entity).insert(Collider { shape, offset });
            }
            None => {
                world.entity_mut(entity).remove::<Collider>();
            }
        }
        Ok(())
    }

    /// `engine.overlaps()`: every overlapping pair as a flat list of entity
    /// ids, two per pair, canonically ordered. Refused above the pair or cell
    /// cap with English text.
    pub fn overlaps(&mut self) -> Result<Vec<i64>, String> {
        query_overlaps(self.world_mut())
            .map(|entities| {
                entities
                    .iter()
                    .map(|entity| entity.to_bits() as i64)
                    .collect()
            })
            .map_err(|error| format!("engine.overlaps: {error}"))
    }

    /// `engine.overlaps_with(id)`: the entity's partners in ascending
    /// `OrderSerial`; an unknown id or an entity without a collider answers an
    /// empty list.
    pub fn overlaps_with(&mut self, id: i64) -> Result<Vec<i64>, String> {
        query_overlaps_with(self.world_mut(), script_entity(id))
            .map(|entities| {
                entities
                    .iter()
                    .map(|entity| entity.to_bits() as i64)
                    .collect()
            })
            .map_err(|error| format!("engine.overlaps_with: {error}"))
    }

    /// Take and reset the display counters of the collision queries.
    pub fn take_collision_meters(&mut self) -> CollisionMeters {
        self.world_mut()
            .get_resource_mut::<CollisionMeters>()
            .map(|mut meters| std::mem::take(&mut *meters))
            .unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::components::{Collider, ColliderShape, Hitbox, Monster, Player};
    use crate::layers::{LayerMask, VisibilityLayer};
    use crate::script::ScriptApi;
    use crate::transform::LocalTransform;

    fn spawn_at(world: &mut EngineWorld, x: f32, y: f32) -> Entity {
        world.spawn_player(x, y)
    }

    fn put_collider(world: &mut EngineWorld, entity: Entity, shape: ColliderShape) {
        put_offset_collider(world, entity, shape, Vec2::ZERO);
    }

    fn put_offset_collider(
        world: &mut EngineWorld,
        entity: Entity,
        shape: ColliderShape,
        offset: Vec2,
    ) {
        world
            .world_mut()
            .entity_mut(entity)
            .insert(Collider { shape, offset });
    }

    fn boxed(half_x: f32, half_y: f32) -> ColliderShape {
        ColliderShape::Aabb {
            half: Vec2::new(half_x, half_y),
        }
    }

    fn circle(radius: f32) -> ColliderShape {
        ColliderShape::Circle { radius }
    }

    fn serial(world: &EngineWorld, entity: Entity) -> u64 {
        world
            .world()
            .get::<OrderSerial>(entity)
            .expect("a spawned node has a serial")
            .0
    }

    fn entity_of(id: i64) -> Entity {
        Entity::try_from_bits(id as u64).expect("the query answers live entity ids")
    }

    /// Flat query output as `(serial_a, serial_b)` pairs.
    fn serial_pairs(world: &EngineWorld, flat: &[i64]) -> Vec<(u64, u64)> {
        flat.as_chunks::<2>()
            .0
            .iter()
            .map(|pair| {
                let a = serial(world, entity_of(pair[0]));
                let b = serial(world, entity_of(pair[1]));
                assert!(a < b, "each pair opens with the smaller serial");
                (a, b)
            })
            .collect()
    }

    fn serial_list(world: &EngineWorld, ids: &[i64]) -> Vec<u64> {
        ids.iter().map(|id| serial(world, entity_of(*id))).collect()
    }

    fn overlap_of(a: ColliderShape, ax: f32, ay: f32, b: ColliderShape, bx: f32, by: f32) -> bool {
        let mut world = EngineWorld::new();
        let first = spawn_at(&mut world, ax, ay);
        let second = spawn_at(&mut world, bx, by);
        put_collider(&mut world, first, a);
        put_collider(&mut world, second, b);
        let pairs = world.overlaps().expect("small query fits every cap");
        assert!(pairs.len() <= 2);
        !pairs.is_empty()
    }

    #[test]
    fn box_boxes_touch_at_the_edge_and_separate_by_a_gap() {
        assert!(overlap_of(
            boxed(10.0, 10.0),
            0.0,
            0.0,
            boxed(10.0, 10.0),
            20.0,
            0.0
        ));
        assert!(!overlap_of(
            boxed(10.0, 10.0),
            0.0,
            0.0,
            boxed(10.0, 10.0),
            20.001,
            0.0
        ));
        assert!(overlap_of(
            boxed(10.0, 10.0),
            0.0,
            0.0,
            boxed(10.0, 10.0),
            20.0,
            20.0
        ));
        assert!(!overlap_of(
            boxed(10.0, 10.0),
            0.0,
            0.0,
            boxed(10.0, 10.0),
            0.0,
            20.001
        ));
    }

    #[test]
    fn circles_touch_at_the_edge_and_separate_by_a_gap() {
        assert!(overlap_of(circle(10.0), 0.0, 0.0, circle(5.0), 15.0, 0.0));
        assert!(!overlap_of(
            circle(10.0),
            0.0,
            0.0,
            circle(5.0),
            15.001,
            0.0
        ));
        // The squared-distance test works on the diagonal too.
        assert!(overlap_of(circle(5.0), 0.0, 0.0, circle(5.0), 8.0, 6.0));
        assert!(!overlap_of(circle(5.0), 0.0, 0.0, circle(5.0), 8.0, 6.001));
    }

    #[test]
    fn circle_against_box_clamps_the_circle_centre() {
        assert!(overlap_of(
            boxed(10.0, 10.0),
            0.0,
            0.0,
            circle(5.0),
            14.0,
            0.0
        ));
        assert!(overlap_of(
            circle(5.0),
            14.0,
            0.0,
            boxed(10.0, 10.0),
            0.0,
            0.0
        ));
        assert!(!overlap_of(
            boxed(10.0, 10.0),
            0.0,
            0.0,
            circle(5.0),
            16.0,
            0.0
        ));
        // Inside the box the closest point is the centre itself.
        assert!(overlap_of(
            boxed(10.0, 10.0),
            0.0,
            0.0,
            circle(0.5),
            2.0,
            3.0
        ));
        // Corner region: the closest point is the box corner.
        assert!(overlap_of(
            boxed(10.0, 10.0),
            0.0,
            0.0,
            circle(5.0),
            13.0,
            12.0
        ));
        assert!(!overlap_of(
            boxed(10.0, 10.0),
            0.0,
            0.0,
            circle(4.0),
            13.0,
            13.0
        ));
    }

    #[test]
    fn offset_moves_the_shape_but_scale_and_rotation_do_not() {
        let mut world = EngineWorld::new();
        let first = spawn_at(&mut world, 30.0, 0.0);
        let second = spawn_at(&mut world, 0.0, 0.0);
        put_offset_collider(&mut world, first, boxed(10.0, 10.0), Vec2::new(-20.0, 0.0));
        put_collider(&mut world, second, boxed(10.0, 10.0));
        assert_eq!(
            world.overlaps().expect("the pair fits"),
            vec![first.to_bits() as i64, second.to_bits() as i64],
            "offset -20 puts both centres ten units apart, a touching pair"
        );

        // A rotated and scaled local transform only moves the entity; the
        // collider stays axis-aligned and absolute.
        let mut scaled = EngineWorld::new();
        let a = spawn_at(&mut scaled, 0.0, 0.0);
        scaled.world_mut().entity_mut(a).insert(LocalTransform {
            translation: Vec2::ZERO,
            rotation: 0.7,
            scale: Vec2::splat(4.0),
        });
        let b = spawn_at(&mut scaled, 16.0, 0.0);
        put_collider(&mut scaled, a, boxed(8.0, 8.0));
        put_collider(&mut scaled, b, boxed(8.0, 8.0));
        assert_eq!(
            scaled.overlaps().expect("the pair fits").len(),
            2,
            "scale does not grow the box; the centres are exactly touching"
        );
    }

    #[test]
    fn queries_are_repeatable_and_ignore_the_visibility_layer() {
        let mut world = EngineWorld::new();
        let a = spawn_at(&mut world, 0.0, 0.0);
        let b = spawn_at(&mut world, 4.0, 0.0);
        let c = spawn_at(&mut world, -4.0, 0.0);
        for entity in [a, b, c] {
            put_collider(&mut world, entity, boxed(8.0, 8.0));
            world
                .world_mut()
                .entity_mut(entity)
                .insert(VisibilityLayer(3));
        }
        world.world_mut().insert_resource(LayerMask(0));
        let first = world.overlaps().expect("the pairs fit");
        let second = world.overlaps().expect("the pairs fit");
        assert_eq!(first, second, "two calls answer element for element");
        assert_eq!(serial_pairs(&world, &first).len(), 3, "all three touch");

        let partners = world
            .overlaps_with(b.to_bits() as i64)
            .expect("the pair fits");
        assert_eq!(
            serial_list(&world, &partners),
            vec![serial(&world, a), serial(&world, c)]
        );
    }

    #[test]
    fn pairs_are_canonical_and_listed_once() {
        let mut world = EngineWorld::new();
        let a = spawn_at(&mut world, 0.0, 0.0);
        let b = spawn_at(&mut world, 4.0, 0.0);
        let c = spawn_at(&mut world, -4.0, 0.0);
        for entity in [a, b, c] {
            put_collider(&mut world, entity, boxed(8.0, 8.0));
        }
        let pairs = world.overlaps().expect("the pairs fit");
        let expected = vec![
            (serial(&world, a), serial(&world, b)),
            (serial(&world, a), serial(&world, c)),
            (serial(&world, b), serial(&world, c)),
        ];
        assert_eq!(serial_pairs(&world, &pairs), expected);
        assert_eq!(pairs.len(), 6, "each pair appears once");
    }

    /// Two worlds assign the same serials to the same shapes but store them in
    /// different archetypes; the pairs by serial must match exactly.
    #[test]
    fn archetype_layout_does_not_change_the_pairs() {
        fn build(extra: bool) -> EngineWorld {
            let mut world = EngineWorld::new();
            let a = spawn_at(&mut world, 0.0, 0.0);
            let b = spawn_at(&mut world, 4.0, 0.0);
            let c = spawn_at(&mut world, 8.0, 0.0);
            put_collider(&mut world, a, boxed(8.0, 8.0));
            put_collider(&mut world, b, circle(8.0));
            put_collider(&mut world, c, boxed(8.0, 8.0));
            if extra {
                // Distinct component sets put the three roots in different
                // archetypes, changing the query's iteration order.
                world.world_mut().entity_mut(a).insert(Hitbox);
                world.world_mut().entity_mut(b).insert(Monster);
                world.world_mut().entity_mut(c).insert(Hitbox);
            }
            world
        }

        let mut plain = build(false);
        let mut shuffled = build(true);
        let plain_pairs = plain.overlaps().expect("the pairs fit");
        let shuffled_pairs = shuffled.overlaps().expect("the pairs fit");
        assert_eq!(
            serial_pairs(&plain, &plain_pairs),
            serial_pairs(&shuffled, &shuffled_pairs)
        );
        let partner = plain
            .world()
            .iter_entities()
            .find(|entity| entity.contains::<Player>() && entity.contains::<Collider>())
            .map(|entity| entity.id())
            .expect("the first root carries a collider");
        let plain_partners = plain
            .overlaps_with(partner.to_bits() as i64)
            .expect("the partners fit");
        let shuffled_partners = shuffled
            .overlaps_with(partner.to_bits() as i64)
            .expect("the partners fit");
        assert_eq!(
            serial_list(&plain, &plain_partners),
            serial_list(&shuffled, &shuffled_partners)
        );
    }

    #[test]
    fn overlaps_with_sorts_by_serial_not_by_entity_bits() {
        let mut world = EngineWorld::new();
        let a = spawn_at(&mut world, 0.0, 0.0);
        let retired = spawn_at(&mut world, 0.0, 0.0);
        let c = spawn_at(&mut world, 4.0, 0.0);
        // Free the second entity's index, then spawn again: the new entity
        // takes the freed index, so its raw bits sort before `c` while its
        // serial sorts after it.
        world.world_mut().entity_mut(retired).despawn();
        let d = spawn_at(&mut world, -4.0, 0.0);
        put_collider(&mut world, a, boxed(8.0, 8.0));
        put_collider(&mut world, c, boxed(8.0, 8.0));
        put_collider(&mut world, d, boxed(8.0, 8.0));

        assert!(
            d.to_bits() < c.to_bits(),
            "the recycled index must sort before the later one"
        );
        assert!(
            serial(&world, c) < serial(&world, d),
            "the serials must order the other way"
        );

        let partners = world.overlaps_with(a.to_bits() as i64).expect("the fit");
        assert_eq!(
            serial_list(&world, &partners),
            vec![serial(&world, c), serial(&world, d)],
            "partners ascend by OrderSerial, never by id"
        );
    }

    #[test]
    fn a_recycled_index_keeps_the_pair_order_canonical() {
        let mut world = EngineWorld::new();
        let a = spawn_at(&mut world, 0.0, 0.0);
        let retired = spawn_at(&mut world, 0.0, 0.0);
        let c = spawn_at(&mut world, 0.0, 0.0);
        world.world_mut().entity_mut(retired).despawn();
        let d = spawn_at(&mut world, 0.0, 0.0);
        for entity in [a, c, d] {
            put_collider(&mut world, entity, boxed(8.0, 8.0));
        }
        assert!(
            d.to_bits() < c.to_bits(),
            "the recycled entity id sorts before the later spawn"
        );
        assert!(
            serial(&world, c) < serial(&world, d),
            "the recycled entity serial sorts after the later spawn"
        );
        let pairs = world.overlaps().expect("the pairs fit");
        assert_eq!(
            serial_pairs(&world, &pairs),
            vec![
                (serial(&world, a), serial(&world, c)),
                (serial(&world, a), serial(&world, d)),
                (serial(&world, c), serial(&world, d)),
            ]
        );
    }

    #[test]
    fn the_pair_cap_and_the_cell_cap_are_refused_in_english() {
        let mut world = EngineWorld::new();
        let entities: Vec<Entity> = (0..92).map(|_| spawn_at(&mut world, 0.0, 0.0)).collect();
        for entity in entities {
            put_collider(&mut world, entity, boxed(8.0, 8.0));
        }
        let error = world.overlaps().expect_err("92 boxes exceed the pair cap");
        assert!(error.starts_with("engine.overlaps: "), "{error}");
        assert!(error.contains("4096"), "{error}");

        let mut huge = EngineWorld::new();
        let entity = spawn_at(&mut huge, 0.0, 0.0);
        put_collider(&mut huge, entity, boxed(1_000_000.0, 1_000_000.0));
        let error = huge
            .overlaps()
            .expect_err("one huge box exceeds the cell cap");
        assert!(error.contains("grid cells"), "{error}");
        assert!(error.contains("4096"), "{error}");
    }

    #[test]
    fn the_partner_cap_is_refused() {
        let mut world = EngineWorld::new();
        let target = spawn_at(&mut world, 0.0, 0.0);
        put_collider(&mut world, target, boxed(8.0, 8.0));
        for _ in 0..=MAX_COLLISION_PAIRS {
            let partner = spawn_at(&mut world, 0.0, 0.0);
            put_collider(&mut world, partner, boxed(8.0, 8.0));
        }
        let error = world
            .overlaps_with(target.to_bits() as i64)
            .expect_err("4097 partners exceed the partner cap");
        assert!(error.starts_with("engine.overlaps_with: "), "{error}");
        assert!(error.contains("4096"), "{error}");
    }

    #[test]
    fn invalid_script_sizes_are_refused_and_keep_the_component() {
        let mut world = EngineWorld::new();
        let entity = spawn_at(&mut world, 0.0, 0.0);
        let id = entity.to_bits() as i64;
        let dead = {
            let temporary = world.world_mut().spawn_empty().id();
            world.world_mut().entity_mut(temporary).despawn();
            temporary.to_bits() as i64
        };
        let no_transform = world.world_mut().spawn_empty().id().to_bits() as i64;

        for (shape, a, b) in [
            ("box", None, None),
            ("box", Some(16.0), None),
            ("box", Some(0.0), Some(16.0)),
            ("box", Some(-16.0), Some(16.0)),
            ("box", Some(f32::NAN), Some(16.0)),
            ("box", Some(f32::INFINITY), Some(16.0)),
            ("circle", None, None),
            ("circle", Some(0.0), None),
            ("circle", Some(-2.0), None),
            ("circle", Some(f32::NAN), None),
            ("none", Some(1.0), None),
            ("blob", None, None),
        ] {
            assert!(
                world.set_collider(id, shape, a, b).is_err(),
                "{shape} {a:?} {b:?} must be refused"
            );
            assert!(
                world.world().get::<Collider>(entity).is_none(),
                "a refused call attaches nothing"
            );
        }
        assert!(world.set_collider(0, "box", Some(8.0), Some(8.0)).is_err());
        assert!(world
            .set_collider(dead, "box", Some(8.0), Some(8.0))
            .is_err());
        assert!(
            world
                .set_collider(no_transform, "box", Some(8.0), Some(8.0))
                .is_err(),
            "a collider needs a global transform"
        );

        world
            .set_collider(id, "box", Some(16.0), Some(8.0))
            .expect("a valid box attaches");
        assert_eq!(
            world.world().get::<Collider>(entity),
            Some(&Collider {
                shape: boxed(8.0, 4.0),
                offset: Vec2::ZERO,
            })
        );
        assert!(
            world.set_collider(id, "circle", Some(0.0), None).is_err(),
            "a refused resize keeps the old shape"
        );
        assert_eq!(
            world.world().get::<Collider>(entity).map(|c| c.shape),
            Some(boxed(8.0, 4.0))
        );
        world
            .set_collider(id, "none", None, None)
            .expect("none unloads");
        assert!(world.world().get::<Collider>(entity).is_none());
        world
            .set_collider(id, "none", None, None)
            .expect("a second none is a no-op");
    }

    #[test]
    fn set_collider_keeps_an_existing_offset() {
        let mut world = EngineWorld::new();
        let entity = spawn_at(&mut world, 0.0, 0.0);
        put_offset_collider(&mut world, entity, boxed(4.0, 4.0), Vec2::new(3.0, -2.0));
        world
            .set_collider(entity.to_bits() as i64, "circle", Some(6.0), None)
            .expect("a valid resize");
        assert_eq!(
            world.world().get::<Collider>(entity),
            Some(&Collider {
                shape: circle(6.0),
                offset: Vec2::new(3.0, -2.0),
            })
        );
    }

    #[test]
    fn unknown_ids_and_colliderless_entities_answer_empty() {
        let mut world = EngineWorld::new();
        assert!(world.overlaps().expect("an empty world fits").is_empty());
        assert!(world
            .overlaps_with(0)
            .expect("an unknown id fits")
            .is_empty());
        let entity = spawn_at(&mut world, 0.0, 0.0);
        assert!(world
            .overlaps_with(entity.to_bits() as i64)
            .expect("no collider answers empty")
            .is_empty());
        // A shape without a serial (or a global transform) never participates.
        world
            .world_mut()
            .spawn((GlobalTransform::default(), Collider::default()));
        assert!(world.overlaps().expect("the query fits").is_empty());
    }

    #[test]
    fn meters_count_accepted_queries_and_reset_on_take() {
        let mut world = EngineWorld::new();
        let a = spawn_at(&mut world, 0.0, 0.0);
        let b = spawn_at(&mut world, 4.0, 0.0);
        put_collider(&mut world, a, boxed(8.0, 8.0));
        put_collider(&mut world, b, boxed(8.0, 8.0));
        assert_eq!(world.take_collision_meters(), CollisionMeters::default());
        world.overlaps().expect("the pair fits");
        let meters = world.take_collision_meters();
        assert_eq!(meters.queries, 1);
        assert_eq!(meters.pair_tests, 1);
        assert_eq!(meters.query_ms, 0.0, "the engine never reads a clock");
        assert_eq!(
            world.take_collision_meters(),
            CollisionMeters::default(),
            "taking resets the window"
        );
        world
            .overlaps_with(a.to_bits() as i64)
            .expect("the partner fits");
        let meters = world.take_collision_meters();
        assert_eq!(meters.queries, 1);
        assert_eq!(meters.pair_tests, 1);
    }

    #[test]
    fn the_script_face_logs_refusals_and_returns_false() {
        let mut world = EngineWorld::new();
        let entity = spawn_at(&mut world, 0.0, 0.0);
        let id = entity.to_bits() as i64;
        assert!(world.api_collider(id, "box", Some(16.0), Some(16.0)));
        assert!(!world.api_collider(id, "circle", None, None));
        let log = world.drain_script_log();
        assert_eq!(log.len(), 1);
        assert!(log[0].starts_with("engine.collider: "), "{log:?}");
        assert!(
            world
                .world()
                .get::<Collider>(entity)
                .is_some_and(|collider| collider.shape == boxed(8.0, 8.0)),
            "the refused call kept the box"
        );
    }
}
