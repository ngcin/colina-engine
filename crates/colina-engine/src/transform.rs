//! Transform contract: local truth + derived global cache.
//!
//! Coordinates: top-left origin, y down, 1 unit = 1 logical px at zoom 1.
//! Rotation is in radians; positive rotation is clockwise **on screen** (the
//! visual effect of the standard matrix under y-down). Negative scale mirrors;
//! zero scale is invalid and reported through [`TransformError`].
//!
//! The propagation system is the only writer of [`GlobalTransform`]; user code
//! writes [`LocalTransform`] (the runtime facade sits above both).
//!
//! Trigonometry goes through the pure-Rust `libm` crate so results are
//! bit-identical across platforms (determinism pillar #3, redline ④).

use bevy_ecs::entity::EntityHashMap;
use bevy_ecs::prelude::*;
use glam::{Affine2, Mat2, Vec2};

/// Local (authoring) transform: the source of truth for one node.
#[derive(Component, Clone, Copy, Debug, PartialEq)]
pub struct LocalTransform {
    pub translation: Vec2,
    pub rotation: f32,
    pub scale: Vec2,
}

impl Default for LocalTransform {
    fn default() -> Self {
        Self {
            translation: Vec2::ZERO,
            rotation: 0.0,
            scale: Vec2::ONE,
        }
    }
}

impl LocalTransform {
    pub fn from_translation(translation: Vec2) -> Self {
        Self {
            translation,
            ..Self::default()
        }
    }

    /// Compose as translation * rotation * scale.
    ///
    /// A zero rotation (either sign) skips the libm calls: `sinf(±0.0)` is
    /// `±0.0` and `cosf(±0.0)` is `1.0`, and keeping the same multiply
    /// expressions preserves the sign of zero bit for bit.
    pub fn to_affine(self) -> Affine2 {
        let (sin, cos) = if self.rotation == 0.0 {
            (self.rotation, 1.0)
        } else {
            (libm::sinf(self.rotation), libm::cosf(self.rotation))
        };
        let x_axis = Vec2::new(cos * self.scale.x, sin * self.scale.x);
        let y_axis = Vec2::new(-sin * self.scale.y, cos * self.scale.y);
        Affine2::from_mat2_translation(Mat2::from_cols(x_axis, y_axis), self.translation)
    }

    pub fn transform_point(self, point: Vec2) -> Vec2 {
        self.to_affine().transform_point2(point)
    }
}

/// Derived world transform; written only by [`propagate_transforms`].
#[derive(Component, Clone, Copy, Debug, PartialEq)]
pub struct GlobalTransform(pub Affine2);

impl Default for GlobalTransform {
    fn default() -> Self {
        Self(Affine2::IDENTITY)
    }
}

impl GlobalTransform {
    pub fn from_local(local: LocalTransform) -> Self {
        Self(local.to_affine())
    }

    pub fn affine(self) -> Affine2 {
        self.0
    }

    /// Linear part: the image of the unit x axis and of the unit y axis. A
    /// local corner `c` lands at `translation() + linear() * c`.
    pub fn linear(self) -> Mat2 {
        self.0.matrix2
    }

    pub fn translation(self) -> Vec2 {
        self.0.translation
    }

    /// Rotation extracted from the x axis; `libm::atan2f` keeps this deterministic.
    pub fn rotation(self) -> f32 {
        let x_axis = self.0.matrix2.x_axis;
        libm::atan2f(x_axis.y, x_axis.x)
    }

    /// Axis lengths (always non-negative; mirrors are not representable here).
    pub fn scale(self) -> Vec2 {
        Vec2::new(
            self.0.matrix2.x_axis.length(),
            self.0.matrix2.y_axis.length(),
        )
    }

    pub fn transform_point(self, point: Vec2) -> Vec2 {
        self.0.transform_point2(point)
    }
}

impl std::ops::Mul for GlobalTransform {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self {
        Self(self.0 * rhs.0)
    }
}

/// Transform failures are recoverable: callers report red text, never panic.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransformError {
    ZeroScale,
    MissingParent(Entity),
    MissingEntity(Entity),
    InverseFailed,
    /// The world affine keeps a shear / mirror that a TRS local cannot express.
    NonDecomposable,
}

impl std::fmt::Display for TransformError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TransformError::ZeroScale => write!(f, "transform has zero scale"),
            TransformError::MissingParent(entity) => {
                write!(f, "transform parent {entity} does not exist")
            }
            TransformError::MissingEntity(entity) => {
                write!(
                    f,
                    "transform entity {entity} does not exist or has no local transform"
                )
            }
            TransformError::InverseFailed => write!(f, "transform is not invertible"),
            TransformError::NonDecomposable => {
                write!(
                    f,
                    "world transform cannot be decomposed into translation/rotation/scale"
                )
            }
        }
    }
}

impl std::error::Error for TransformError {}

/// The inverse affine, or `None` when the linear part has no finite inverse
/// (zero scale, non-finite entries).
pub(crate) fn try_invert(affine: Affine2) -> Option<Affine2> {
    let matrix2 = affine.matrix2.try_inverse()?;
    Some(Affine2::from_mat2_translation(
        matrix2,
        -(matrix2 * affine.translation),
    ))
}

fn write_global(world: &mut World, entity: Entity, global: GlobalTransform) {
    if let Some(mut slot) = world.get_mut::<GlobalTransform>(entity) {
        *slot = global;
    } else if let Ok(mut entity_mut) = world.get_entity_mut(entity) {
        entity_mut.insert(global);
    }
}

/// Recompute every `GlobalTransform` from `LocalTransform` + hierarchy,
/// parents before children.
///
/// Roots (no `ChildOf`) are written first, then children in dependency waves:
/// a child is ready once its parent's global is fresh for this tick. Cycles are
/// never entered: whatever is left after the last wave degrades to
/// `Global = Local` (root semantics), so propagation always terminates.
pub fn propagate_transforms(world: &mut World) {
    let mut missing: Vec<(Entity, GlobalTransform)> = Vec::new();
    {
        let mut query = world.query_filtered::<
            (Entity, &LocalTransform, Option<&mut GlobalTransform>),
            Without<ChildOf>,
        >();
        for (entity, local, global) in query.iter_mut(world) {
            let derived = GlobalTransform::from_local(*local);
            if let Some(mut global) = global {
                *global = derived;
            } else {
                missing.push((entity, derived));
            }
        }
    }
    for (entity, global) in missing {
        if let Ok(mut entity_mut) = world.get_entity_mut(entity) {
            entity_mut.insert(global);
        }
    }

    let children: Vec<(Entity, LocalTransform, Entity)> = {
        let mut query = world.query::<(Entity, &LocalTransform, &ChildOf)>();
        query
            .iter(world)
            .map(|(entity, local, child_of)| (entity, *local, child_of.parent()))
            .collect()
    };
    if children.is_empty() {
        return;
    }

    let mut slot_of: EntityHashMap<u32> = EntityHashMap::default();
    for (slot, (entity, _, _)) in children.iter().enumerate() {
        slot_of.insert(*entity, slot as u32);
    }
    let mut resolved = vec![false; children.len()];
    let mut remaining = children.len();
    while remaining > 0 {
        let mut progressed = false;
        for (slot, (entity, local, parent)) in children.iter().enumerate() {
            if resolved[slot] {
                continue;
            }
            // A parent that is not a child this tick (root or no local transform)
            // has its final global already; a child parent must have been resolved.
            let ready = match slot_of.get(parent) {
                Some(&parent_slot) => resolved[parent_slot as usize],
                None => true,
            };
            if !ready {
                continue;
            }
            let parent_global = world
                .get::<GlobalTransform>(*parent)
                .copied()
                .unwrap_or_default();
            write_global(
                world,
                *entity,
                parent_global * GlobalTransform::from_local(*local),
            );
            resolved[slot] = true;
            remaining -= 1;
            progressed = true;
        }
        if !progressed {
            break;
        }
    }
    // Cycle members (and anything only reachable through them) degrade to roots.
    for (slot, (entity, local, _)) in children.iter().enumerate() {
        if !resolved[slot] {
            write_global(world, *entity, GlobalTransform::from_local(*local));
        }
    }
}

/// Read the propagated global transform of an entity, if any.
pub fn global_of(world: &World, entity: Entity) -> Option<GlobalTransform> {
    world.get::<GlobalTransform>(entity).copied()
}

fn parent_global(world: &World, entity: Entity) -> GlobalTransform {
    match world.get::<ChildOf>(entity) {
        Some(child_of) => world
            .get::<GlobalTransform>(child_of.parent())
            .copied()
            .unwrap_or_default(),
        None => GlobalTransform::default(),
    }
}

/// Move an entity so its world translation becomes `world_pos` (inverse
/// transform into local space). Fails on zero scale / missing parent.
pub fn set_world_position(
    world: &mut World,
    entity: Entity,
    world_pos: Vec2,
) -> Result<(), TransformError> {
    if world.get::<LocalTransform>(entity).is_none() {
        return Err(TransformError::MissingEntity(entity));
    }
    propagate_transforms(world);
    let inverse =
        try_invert(parent_global(world, entity).affine()).ok_or(TransformError::ZeroScale)?;
    let local = inverse.transform_point2(world_pos);
    if let Some(mut local_transform) = world.get_mut::<LocalTransform>(entity) {
        local_transform.translation = local;
    }
    propagate_transforms(world);
    Ok(())
}

fn decompose(affine: Affine2) -> Result<LocalTransform, TransformError> {
    let x_axis = affine.matrix2.x_axis;
    let y_axis = affine.matrix2.y_axis;
    let scale = Vec2::new(x_axis.length(), y_axis.length());
    if !(scale.x > 0.0 && scale.y > 0.0) || !scale.x.is_finite() || !scale.y.is_finite() {
        return Err(TransformError::ZeroScale);
    }
    let local = LocalTransform {
        translation: affine.translation,
        rotation: libm::atan2f(x_axis.y, x_axis.x),
        scale,
    };
    let rebuilt = local.to_affine();
    let expected = affine.to_cols_array();
    let actual = rebuilt.to_cols_array();
    let tolerance = 1e-4;
    if expected
        .iter()
        .zip(actual.iter())
        .any(|(want, got)| (want - got).abs() > tolerance)
    {
        return Err(TransformError::NonDecomposable);
    }
    Ok(local)
}

/// Reparent a child while keeping its world transform unchanged.
///
/// The new local is `inverse(new_parent_global) * old_global`, decomposed back
/// to TRS and verified by recomposition (tolerance 1e-4). Shear, mirrors and
/// zero scale report [`TransformError`] instead of corrupting the hierarchy.
pub fn reparent_preserving_world(
    world: &mut World,
    child: Entity,
    new_parent: Option<Entity>,
) -> Result<(), TransformError> {
    if world.get::<LocalTransform>(child).is_none() {
        return Err(TransformError::MissingEntity(child));
    }
    if let Some(parent) = new_parent {
        if world.get_entity(parent).is_err() {
            return Err(TransformError::MissingParent(parent));
        }
    }
    propagate_transforms(world);
    let old_global = world
        .get::<GlobalTransform>(child)
        .copied()
        .ok_or(TransformError::MissingEntity(child))?;
    let new_parent_global = match new_parent {
        Some(parent) => world
            .get::<GlobalTransform>(parent)
            .copied()
            .unwrap_or_default(),
        None => GlobalTransform::default(),
    };
    let inverse = try_invert(new_parent_global.affine()).ok_or(TransformError::ZeroScale)?;
    let new_local = decompose(inverse * old_global.affine())?;

    if let Ok(mut entity_mut) = world.get_entity_mut(child) {
        match new_parent {
            Some(parent) => {
                entity_mut.insert(ChildOf(parent));
            }
            None => {
                entity_mut.remove::<ChildOf>();
            }
        }
        entity_mut.insert(new_local);
    }
    propagate_transforms(world);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn affine_bits(global: GlobalTransform) -> [u32; 6] {
        let cols = global.affine().to_cols_array();
        [
            cols[0].to_bits(),
            cols[1].to_bits(),
            cols[2].to_bits(),
            cols[3].to_bits(),
            cols[4].to_bits(),
            cols[5].to_bits(),
        ]
    }

    fn assert_same_global(world: &World, entity: Entity, expected: GlobalTransform, context: &str) {
        let got = global_of(world, entity).unwrap_or_else(|| panic!("{context}: missing global"));
        assert_eq!(
            affine_bits(got),
            affine_bits(expected),
            "{context}: got {got:?}, want {expected:?}"
        );
    }

    #[test]
    fn roots_are_written_from_local_and_missing_globals_are_inserted() {
        let local = LocalTransform {
            translation: Vec2::new(12.5, -7.25),
            rotation: 0.37,
            scale: Vec2::new(1.5, 0.75),
        };
        let mut world = World::new();
        let root = world.spawn((local, GlobalTransform::default())).id();
        *world.get_mut::<GlobalTransform>(root).expect("global") =
            GlobalTransform(Affine2::from_translation(Vec2::new(999.0, 999.0)));
        let missing = world.spawn(local).id();

        propagate_transforms(&mut world);

        let expected = GlobalTransform::from_local(local);
        assert_same_global(&world, root, expected, "existing root global");
        assert_same_global(&world, missing, expected, "inserted root global");
        assert!(
            world.get::<GlobalTransform>(missing).is_some(),
            "a root without GlobalTransform gains one"
        );
    }

    #[test]
    fn children_follow_parents_in_dependency_order_and_insert_missing_globals() {
        let root_local = LocalTransform {
            translation: Vec2::new(10.0, 20.0),
            rotation: 0.4,
            scale: Vec2::new(1.5, 0.75),
        };
        let child_local = LocalTransform {
            translation: Vec2::new(-3.0, 6.0),
            rotation: -0.9,
            scale: Vec2::new(2.0, 2.0),
        };
        let leaf_local = LocalTransform {
            translation: Vec2::new(0.5, -1.5),
            rotation: 1.7,
            scale: Vec2::new(0.5, 3.0),
        };
        let mut world = World::new();
        let root = world.spawn((root_local, GlobalTransform::default())).id();
        let child = world.spawn((child_local, ChildOf(root))).id();
        let leaf = world
            .spawn((leaf_local, GlobalTransform::default(), ChildOf(child)))
            .id();

        propagate_transforms(&mut world);

        let root_global = GlobalTransform::from_local(root_local);
        let child_global = root_global * GlobalTransform::from_local(child_local);
        let leaf_global = child_global * GlobalTransform::from_local(leaf_local);
        assert_same_global(&world, root, root_global, "root");
        assert_same_global(&world, child, child_global, "child with inserted global");
        assert_same_global(&world, leaf, leaf_global, "leaf");
        assert!(
            world.get::<GlobalTransform>(child).is_some(),
            "a child without GlobalTransform gains one"
        );
    }

    #[test]
    fn cycles_degrade_to_root_semantics_and_insert_missing_globals() {
        let a_local = LocalTransform {
            translation: Vec2::new(5.0, 6.0),
            rotation: 0.2,
            scale: Vec2::new(1.0, 2.0),
        };
        let b_local = LocalTransform {
            translation: Vec2::new(-8.0, 3.0),
            rotation: -0.6,
            scale: Vec2::new(0.5, 1.0),
        };
        let hanging_local = LocalTransform {
            translation: Vec2::new(2.0, 2.0),
            rotation: 0.1,
            scale: Vec2::ONE,
        };
        let normal_root_local = LocalTransform::from_translation(Vec2::new(100.0, 50.0));
        let normal_child_local = LocalTransform::from_translation(Vec2::new(10.0, 0.0));
        let mut world = World::new();
        let a = world.spawn(a_local).id();
        let b = world.spawn(b_local).id();
        let hanging = world.spawn((hanging_local, ChildOf(a))).id();
        let normal_root = world
            .spawn((normal_root_local, GlobalTransform::default()))
            .id();
        let normal_child = world.spawn((normal_child_local, ChildOf(normal_root))).id();
        world.entity_mut(a).insert(ChildOf(b));
        world.entity_mut(b).insert(ChildOf(a));

        propagate_transforms(&mut world);

        assert_same_global(
            &world,
            a,
            GlobalTransform::from_local(a_local),
            "cycle member a",
        );
        assert_same_global(
            &world,
            b,
            GlobalTransform::from_local(b_local),
            "cycle member b",
        );
        assert_same_global(
            &world,
            hanging,
            GlobalTransform::from_local(hanging_local),
            "entity only reachable through the cycle",
        );
        let root_global = GlobalTransform::from_local(normal_root_local);
        let child_global = root_global * GlobalTransform::from_local(normal_child_local);
        assert_same_global(&world, normal_root, root_global, "normal root");
        assert_same_global(&world, normal_child, child_global, "normal child");
        for entity in [a, b, hanging] {
            assert!(
                world.get::<GlobalTransform>(entity).is_some(),
                "cycle fallback inserts a missing GlobalTransform"
            );
        }
    }

    fn legacy_propagate_transforms(world: &mut World) {
        let roots: Vec<(Entity, LocalTransform)> = {
            let mut query = world.query_filtered::<(Entity, &LocalTransform), Without<ChildOf>>();
            query
                .iter(world)
                .map(|(entity, local)| (entity, *local))
                .collect()
        };
        for (entity, local) in roots {
            write_global(world, entity, GlobalTransform::from_local(local));
        }

        let children: Vec<(Entity, LocalTransform, Entity)> = {
            let mut query = world.query::<(Entity, &LocalTransform, &ChildOf)>();
            query
                .iter(world)
                .map(|(entity, local, child_of)| (entity, *local, child_of.parent()))
                .collect()
        };
        if children.is_empty() {
            return;
        }
        let mut slot_of: EntityHashMap<u32> = EntityHashMap::default();
        for (slot, (entity, _, _)) in children.iter().enumerate() {
            slot_of.insert(*entity, slot as u32);
        }
        let mut resolved = vec![false; children.len()];
        let mut remaining = children.len();
        while remaining > 0 {
            let mut progressed = false;
            for (slot, (entity, local, parent)) in children.iter().enumerate() {
                if resolved[slot] {
                    continue;
                }
                let ready = match slot_of.get(parent) {
                    Some(&parent_slot) => resolved[parent_slot as usize],
                    None => true,
                };
                if !ready {
                    continue;
                }
                let parent_global = world
                    .get::<GlobalTransform>(*parent)
                    .copied()
                    .unwrap_or_default();
                write_global(
                    world,
                    *entity,
                    parent_global * GlobalTransform::from_local(*local),
                );
                resolved[slot] = true;
                remaining -= 1;
                progressed = true;
            }
            if !progressed {
                break;
            }
        }
        for (slot, (entity, local, _)) in children.iter().enumerate() {
            if !resolved[slot] {
                write_global(world, *entity, GlobalTransform::from_local(*local));
            }
        }
    }

    fn build_mixed_world() -> (World, Vec<Entity>) {
        let mut world = World::new();
        let root = world
            .spawn((
                LocalTransform {
                    translation: Vec2::new(10.0, 20.0),
                    rotation: 0.4,
                    scale: Vec2::new(1.5, 0.75),
                },
                GlobalTransform::default(),
            ))
            .id();
        let child = world
            .spawn((
                LocalTransform {
                    translation: Vec2::new(-3.0, 6.0),
                    rotation: -0.9,
                    scale: Vec2::new(2.0, 2.0),
                },
                ChildOf(root),
            ))
            .id();
        let leaf = world
            .spawn((
                LocalTransform {
                    translation: Vec2::new(0.5, -1.5),
                    rotation: 1.7,
                    scale: Vec2::new(0.5, 3.0),
                },
                GlobalTransform::default(),
                ChildOf(child),
            ))
            .id();
        let missing_root = world
            .spawn(LocalTransform::from_translation(Vec2::new(-7.0, 4.0)))
            .id();
        let cycle_a = world
            .spawn(LocalTransform {
                translation: Vec2::new(5.0, 6.0),
                rotation: 0.2,
                scale: Vec2::new(1.0, 2.0),
            })
            .id();
        let cycle_b = world
            .spawn(LocalTransform {
                translation: Vec2::new(-8.0, 3.0),
                rotation: -0.6,
                scale: Vec2::new(0.5, 1.0),
            })
            .id();
        world.entity_mut(cycle_a).insert(ChildOf(cycle_b));
        world.entity_mut(cycle_b).insert(ChildOf(cycle_a));
        (
            world,
            vec![root, child, leaf, missing_root, cycle_a, cycle_b],
        )
    }

    #[test]
    fn propagation_matches_the_legacy_implementation_bit_for_bit() {
        let (mut current, current_order) = build_mixed_world();
        let (mut legacy, legacy_order) = build_mixed_world();
        assert_eq!(current_order, legacy_order, "the fixture builds twice");

        propagate_transforms(&mut current);
        legacy_propagate_transforms(&mut legacy);

        for (entity, legacy_entity) in current_order.iter().zip(legacy_order.iter()) {
            let got = global_of(&current, *entity);
            let want = global_of(&legacy, *legacy_entity);
            assert_eq!(
                got.is_some(),
                want.is_some(),
                "global presence for {entity}"
            );
            if let (Some(got), Some(want)) = (got, want) {
                assert_eq!(
                    affine_bits(got),
                    affine_bits(want),
                    "global bits for {entity} disagree with the legacy path"
                );
            }
        }
    }

    fn libm_reference_affine(local: LocalTransform) -> Affine2 {
        let (sin, cos) = (libm::sinf(local.rotation), libm::cosf(local.rotation));
        let x_axis = Vec2::new(cos * local.scale.x, sin * local.scale.x);
        let y_axis = Vec2::new(-sin * local.scale.y, cos * local.scale.y);
        Affine2::from_mat2_translation(Mat2::from_cols(x_axis, y_axis), local.translation)
    }

    #[test]
    fn zero_rotation_fast_path_matches_the_libm_path_bit_for_bit() {
        let translations = [Vec2::ZERO, Vec2::new(12.5, -7.25)];
        let rotations = [0.0f32, -0.0f32, 0.3, -1.7, std::f32::consts::FRAC_PI_2];
        let scales = [
            Vec2::ONE,
            Vec2::new(2.0, 0.5),
            Vec2::new(-3.0, 1.5),
            Vec2::new(-0.25, -4.0),
            Vec2::new(0.0, 2.0),
        ];
        for translation in translations {
            for rotation in rotations {
                for scale in scales {
                    let local = LocalTransform {
                        translation,
                        rotation,
                        scale,
                    };
                    let got = GlobalTransform(local.to_affine());
                    let want = GlobalTransform(libm_reference_affine(local));
                    assert_eq!(
                        affine_bits(got),
                        affine_bits(want),
                        "rotation {rotation} scale {scale:?} diverged from libm"
                    );
                }
            }
        }
        let positive = LocalTransform::from_translation(Vec2::ZERO);
        let negative = LocalTransform {
            rotation: -0.0,
            ..positive
        };
        assert_eq!(
            positive.to_affine().matrix2.x_axis.y.to_bits(),
            0.0f32.to_bits(),
            "positive zero rotation keeps a positive zero sine"
        );
        assert_eq!(
            negative.to_affine().matrix2.x_axis.y.to_bits(),
            (-0.0f32).to_bits(),
            "negative zero rotation keeps a negative zero sine"
        );
    }
}
