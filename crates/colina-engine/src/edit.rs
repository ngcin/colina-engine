//! Authoring edits: field writes, component add/remove, node spawn/despawn.
//!
//! These are the host-called editing entry points, not simulation systems. A
//! successful edit leaves the world consistent: global transforms are
//! recomputed and component set changes bump the structure version. Every
//! failure is returned as [`EditError`] (English text) with the world untouched;
//! nothing here panics on data-driven input. Column stores stay with the
//! presentation layer, which refreshes after an edit.

use std::fmt;

use bevy_ecs::prelude::*;
use serde_json::Map;

use crate::component::{ComponentDescriptor, ComponentError, ComponentRegistry, FieldValue};
use crate::identity::{AssetGuid, EntityHandle, OrderSerialAllocator};
use crate::pick::resolve_handle;
use crate::scene::{PrefabLibrary, PrefabRef, SceneError, SceneFile, SceneKind, SceneNode};
use crate::scene_runtime::{self, SceneLoadReport, SceneNodeMeta};
use crate::soa::StructureRev;
use crate::transform::propagate_transforms;
use crate::world::LocalIdAllocator;

/// One generated root node. `id` comes from the host's node-id high-water mark
/// and becomes the node's `local:` handle; an optional prefab expands below the
/// new root the same way a scene-file instance does.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NewNode {
    pub id: u32,
    pub name: String,
    /// Prefab to expand as the new node; a missing prefab degrades to a
    /// placeholder plus a warning, never a failure.
    pub prefab: Option<AssetGuid>,
}

/// Why an authoring edit refused to run. Displayed as red text, never panics,
/// and the world stays exactly as it was before the call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EditError {
    /// The handle resolves to no live entity.
    NoLiveEntity(EntityHandle),
    /// No component is registered under that id.
    UnknownComponent(String),
    /// The registry does not allow adding or removing the component.
    NotAttachable(String),
    /// The entity already carries the component.
    ComponentPresent(String),
    /// The entity does not carry the component.
    ComponentAbsent(String),
    /// The registry write surface rejected the leaf (unknown, read-only) or the
    /// value kind.
    Component(ComponentError),
    /// The component's writer rejected the value; the world is unchanged.
    Write(String),
    /// The generated node's scene could not be built or expanded.
    Scene(SceneError),
    /// The requested node id is already held by a live node.
    NodeIdInUse(u32),
}

impl fmt::Display for EditError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoLiveEntity(handle) => {
                write!(f, "no live entity for handle \"{}\"", handle.to_text())
            }
            Self::UnknownComponent(id) => write!(f, "unknown component \"{id}\""),
            Self::NotAttachable(id) => {
                write!(f, "component \"{id}\" cannot be added or removed")
            }
            Self::ComponentPresent(id) => write!(f, "entity already has component \"{id}\""),
            Self::ComponentAbsent(id) => write!(f, "entity has no component \"{id}\""),
            Self::Component(error) => write!(f, "{error}"),
            Self::Write(message) => write!(f, "{message}"),
            Self::Scene(error) => write!(f, "{error}"),
            Self::NodeIdInUse(id) => write!(f, "node id {id} is already in use"),
        }
    }
}

impl std::error::Error for EditError {}

/// Write one writable leaf of a component the entity carries.
pub fn set_field(
    world: &mut World,
    registry: &ComponentRegistry,
    handle: EntityHandle,
    component: &str,
    field: &str,
    value: FieldValue,
) -> Result<(), EditError> {
    let entity = resolve_handle(world, handle).ok_or(EditError::NoLiveEntity(handle))?;
    let descriptor = registry
        .get(component)
        .ok_or_else(|| EditError::UnknownComponent(component.to_owned()))?;
    registry
        .leaf_kind(component, field)
        .map_err(EditError::Component)?;
    if !component_present(world, entity, descriptor) {
        return Err(EditError::ComponentAbsent(component.to_owned()));
    }
    {
        let mut entity_mut = world
            .get_entity_mut(entity)
            .map_err(|_| EditError::NoLiveEntity(handle))?;
        (descriptor.write)(&mut entity_mut, field, value).map_err(EditError::Write)?;
    }
    propagate_transforms(world);
    Ok(())
}

/// Add one attachable component, built from the registry default.
pub fn add_component(
    world: &mut World,
    registry: &ComponentRegistry,
    handle: EntityHandle,
    component: &str,
) -> Result<(), EditError> {
    let entity = resolve_handle(world, handle).ok_or(EditError::NoLiveEntity(handle))?;
    let descriptor = registry
        .get(component)
        .ok_or_else(|| EditError::UnknownComponent(component.to_owned()))?;
    let insert = descriptor
        .insert
        .ok_or_else(|| EditError::NotAttachable(component.to_owned()))?;
    if component_present(world, entity, descriptor) {
        return Err(EditError::ComponentPresent(component.to_owned()));
    }
    {
        let mut entity_mut = world
            .get_entity_mut(entity)
            .map_err(|_| EditError::NoLiveEntity(handle))?;
        insert(&mut entity_mut).map_err(EditError::Write)?;
    }
    bump_structure(world);
    propagate_transforms(world);
    Ok(())
}

/// Remove one attachable component the entity carries.
pub fn remove_component(
    world: &mut World,
    registry: &ComponentRegistry,
    handle: EntityHandle,
    component: &str,
) -> Result<(), EditError> {
    let entity = resolve_handle(world, handle).ok_or(EditError::NoLiveEntity(handle))?;
    let descriptor = registry
        .get(component)
        .ok_or_else(|| EditError::UnknownComponent(component.to_owned()))?;
    let remove = descriptor
        .remove
        .ok_or_else(|| EditError::NotAttachable(component.to_owned()))?;
    if !component_present(world, entity, descriptor) {
        return Err(EditError::ComponentAbsent(component.to_owned()));
    }
    {
        let mut entity_mut = world
            .get_entity_mut(entity)
            .map_err(|_| EditError::NoLiveEntity(handle))?;
        remove(&mut entity_mut);
    }
    bump_structure(world);
    propagate_transforms(world);
    Ok(())
}

/// Spawn one generated root node through the scene resolver, so prefab
/// expansion, component parsing and spawn metadata stay on one path.
///
/// The new root sorts after every existing root (`max order + 1`, `0` when the
/// world has no root nodes yet).
pub fn spawn_node(
    world: &mut World,
    node: NewNode,
    prefabs: &PrefabLibrary,
) -> Result<SceneLoadReport, EditError> {
    if resolve_handle(world, EntityHandle::Local(node.id)).is_some() {
        return Err(EditError::NodeIdInUse(node.id));
    }
    let order = next_root_order(world);
    let file = single_root_scene(&node, order);
    let resolved = file
        .resolve(AssetGuid::nil(), prefabs)
        .map_err(|errors| EditError::Scene(first_scene_error(errors)))?;

    // The allocator resource is taken out so scene spawning can borrow the
    // world mutably while still handing out unique serials.
    let mut serials = world
        .get_resource_mut::<OrderSerialAllocator>()
        .map(|mut allocator| std::mem::take(&mut *allocator))
        .unwrap_or_default();
    let spawned = scene_runtime::spawn_resolved_scene(world, &resolved, &mut serials);
    world.insert_resource(serials);
    observe_local_id(world, node.id.saturating_add(1));

    Ok(SceneLoadReport {
        nodes: spawned.by_local_id.len(),
        warnings: spawned.warnings.iter().map(ToString::to_string).collect(),
    })
}

/// Despawn one live node entity; its descendants go with it.
pub fn despawn_node(world: &mut World, handle: EntityHandle) -> Result<(), EditError> {
    let entity = resolve_handle(world, handle).ok_or(EditError::NoLiveEntity(handle))?;
    world
        .get_entity_mut(entity)
        .map_err(|_| EditError::NoLiveEntity(handle))?
        .despawn();
    Ok(())
}

/// Whether `descriptor`'s component is present on `entity`; the read surface is
/// the only generic presence probe a descriptor carries.
fn component_present(world: &World, entity: Entity, descriptor: &ComponentDescriptor) -> bool {
    world
        .get_entity(entity)
        .is_ok_and(|entity_ref| (descriptor.read)(&entity_ref).is_some())
}

/// One successful add/remove changes the sprite set from the column store's
/// point of view, so the structure version advances exactly once.
fn bump_structure(world: &mut World) {
    if let Some(mut revision) = world.get_resource_mut::<StructureRev>() {
        revision.0 += 1;
    }
}

/// Root order for the next generated node: one above the largest order among
/// live scene nodes without a parent, zero when there is no root yet.
fn next_root_order(world: &mut World) -> u32 {
    let mut query = world.query::<(&SceneNodeMeta, Option<&ChildOf>)>();
    let max = query
        .iter(world)
        .filter(|(_, parent)| parent.is_none())
        .map(|(meta, _)| meta.order)
        .max();
    max.map_or(0, |order| order.saturating_add(1))
}

/// Single-root scene file standing in for one generated node; resolving it is
/// the same path a loaded scene takes.
fn single_root_scene(node: &NewNode, order: u32) -> SceneFile {
    let mut file = SceneFile::new(SceneKind::Scene);
    // `validate` requires the high-water mark to stay above every node id.
    file.next_local_id = node.id.saturating_add(1);
    file.nodes.push(SceneNode {
        id: node.id,
        parent: None,
        order,
        name: node.name.clone(),
        components: Map::new(),
        prefab: node.prefab.map(|guid| PrefabRef {
            guid,
            overrides: Vec::new(),
            extra: Map::new(),
        }),
        extra: Map::new(),
    });
    file
}

/// First reported expansion error, mirroring the loader's single-error report.
fn first_scene_error(errors: Vec<SceneError>) -> SceneError {
    errors.into_iter().next().unwrap_or_else(|| {
        SceneError::Json("scene expansion failed without a reported error".to_owned())
    })
}

/// Raise the generated-node high-water mark to at least `used`.
fn observe_local_id(world: &mut World, used: u32) {
    let next = world
        .get_resource::<LocalIdAllocator>()
        .copied()
        .unwrap_or_default()
        .next
        .max(used);
    world.insert_resource(LocalIdAllocator { next });
}
