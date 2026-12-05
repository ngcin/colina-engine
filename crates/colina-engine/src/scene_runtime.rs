//! Scene runtime mapping: [`ResolvedScene`] -> live ECS entities.
//!
//! Authoring component ids (`"Transform"`, `"SpriteSize"`, …) map to the
//! runtime components; `GlobalTransform` is always derived, never authored.
//! Every failure degrades to a warning plus a default value and the spawn keeps
//! going: unknown components are skipped, malformed ones keep their
//! default, and a missing parent only drops the parent link.
//!
//! Every spawned node entity carries its authoring identity in
//! [`SceneNodeMeta`], the projection source for node tables and local handles.

use std::collections::BTreeMap;

use bevy_ecs::prelude::*;
use glam::Vec2;
use serde_json::Value;

use crate::components::{Health, Hitbox, Monster, Player, SpriteSize, Team, Velocity};
use crate::identity::{AssetGuid, OrderSerialAllocator};
use crate::layers::{VisibilityLayer, LAYER_COUNT};
use crate::ordering::RenderOrder;
use crate::scene::{ResolvedScene, SceneWarning};
use crate::transform::{propagate_transforms, GlobalTransform, LocalTransform};

/// Authoring identity of a scene-file node, carried by its live entity — the
/// projection source for node tables and local handles.
#[derive(Component, Clone, Debug, PartialEq, Eq)]
pub struct SceneNodeMeta {
    /// Node id in the declaring file (a `local:` handle).
    pub source_id: u32,
    /// Asset that declares the node (scene or prefab file).
    pub source_asset: AssetGuid,
    /// Scene-local id after prefab expansion (`ResolvedNode::local_id`).
    pub local_id: u32,
    pub name: String,
    pub order: u32,
}

/// Result of spawning one resolved scene.
#[derive(Clone, Debug)]
pub struct SpawnedScene {
    /// Entities mapped 1:1 from `ResolvedScene::roots`.
    pub roots: Vec<Entity>,
    /// Every resolved `local_id` -> spawned entity.
    pub by_local_id: BTreeMap<u32, Entity>,
    /// Resolve warnings first, then spawn-time warnings in node order.
    pub warnings: Vec<SceneWarning>,
}

/// Outcome of loading one scene file into a world.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SceneLoadReport {
    /// Number of nodes spawned by the file.
    pub nodes: usize,
    /// Resolve warnings first, then spawn-time warnings, as display text.
    pub warnings: Vec<String>,
}

/// Spawn every resolved node (DFS order, parents before children) into `world`,
/// then propagate transforms once.
///
/// The caller owns serial allocation so scene spawning composes with the
/// world's [`OrderSerialAllocator`] resource without borrowing it twice.
pub fn spawn_resolved_scene(
    world: &mut World,
    resolved: &ResolvedScene,
    serials: &mut OrderSerialAllocator,
) -> SpawnedScene {
    let mut report = SpawnedScene {
        roots: Vec::new(),
        by_local_id: BTreeMap::new(),
        warnings: resolved.warnings.clone(),
    };

    // `resolved.nodes` is parent-before-child, so a node's parent entity is
    // already in `by_local_id` when its own node is spawned.
    for node in &resolved.nodes {
        let mut bundle = NodeBundle::default();
        for (component, value) in &node.components {
            let outcome: Result<(), String> = match component.as_str() {
                "Transform" => parse_transform(value).map(|parsed| bundle.local = parsed),
                "SpriteSize" => {
                    parse_sprite_size(value).map(|parsed| bundle.sprite_size = Some(parsed))
                }
                "RenderOrder" => {
                    parse_render_order(value).map(|parsed| bundle.render_order = parsed)
                }
                "VisibilityLayer" => {
                    parse_visibility_layer(value).map(|parsed| bundle.visibility_layer = parsed)
                }
                "Team" => parse_team(value).map(|parsed| bundle.team = Some(parsed)),
                "Health" => parse_health(value).map(|parsed| bundle.health = Some(parsed)),
                "Velocity" => parse_velocity(value).map(|parsed| bundle.velocity = Some(parsed)),
                "Player" => {
                    bundle.player = true;
                    Ok(())
                }
                "Monster" => {
                    bundle.monster = true;
                    Ok(())
                }
                "Hitbox" => {
                    bundle.hitbox = true;
                    Ok(())
                }
                _ => {
                    report.warnings.push(SceneWarning::UnknownComponent {
                        node: node.source_id,
                        component: component.clone(),
                    });
                    continue;
                }
            };
            // A malformed recognized component keeps its default (or is
            // skipped) and is reported; the node still spawns.
            if let Err(message) = outcome {
                report.warnings.push(SceneWarning::MalformedComponent {
                    node: node.source_id,
                    component: component.clone(),
                    message,
                });
            }
        }

        let mut entity = world.spawn_empty();
        // Every node carries the full transform/order metadata so renderers and
        // the SoA do not have to special-case scene-owned entities.
        entity.insert(bundle.local);
        entity.insert(GlobalTransform::from_local(bundle.local));
        entity.insert(serials.alloc());
        entity.insert(bundle.render_order);
        entity.insert(bundle.visibility_layer);
        entity.insert(SceneNodeMeta {
            source_id: node.source_id,
            source_asset: node.source_asset,
            local_id: node.local_id,
            name: node.name.clone(),
            order: node.order,
        });
        if let Some(size) = bundle.sprite_size {
            entity.insert(size);
            // The sprite SoA query requires Team; defaulting keeps a sprite
            // from silently disappearing when the author omitted it.
            entity.insert(bundle.team.unwrap_or_default());
        } else if let Some(team) = bundle.team {
            entity.insert(team);
        }
        if let Some(health) = bundle.health {
            entity.insert(health);
        }
        if let Some(velocity) = bundle.velocity {
            entity.insert(velocity);
        }
        if bundle.player {
            entity.insert(Player);
        }
        if bundle.monster {
            entity.insert(Monster);
        }
        if bundle.hitbox {
            entity.insert(Hitbox);
        }

        let entity_id = entity.id();
        if let Some(parent_local) = node.parent {
            if let Some(parent) = report.by_local_id.get(&parent_local).copied() {
                entity.insert(ChildOf(parent));
            } else {
                report.warnings.push(SceneWarning::MalformedComponent {
                    node: node.source_id,
                    component: "ChildOf".to_owned(),
                    message: format!("parent local id {parent_local} is not present in the scene"),
                });
            }
        }
        report.by_local_id.insert(node.local_id, entity_id);
    }

    report.roots = resolved
        .roots
        .iter()
        .filter_map(|local_id| report.by_local_id.get(local_id).copied())
        .collect();
    propagate_transforms(world);
    report
}

/// Runtime patch harvested from one node's authoring component map.
#[derive(Default)]
struct NodeBundle {
    local: LocalTransform,
    render_order: RenderOrder,
    visibility_layer: VisibilityLayer,
    sprite_size: Option<SpriteSize>,
    team: Option<Team>,
    health: Option<Health>,
    velocity: Option<Velocity>,
    player: bool,
    monster: bool,
    hitbox: bool,
}

/// The component registry builds an added component from its descriptor
/// default through parsers in this family, so an edit and a scene load share
/// one value shape.
fn parse_f32(value: &Value) -> Result<f32, String> {
    let number = value
        .as_f64()
        .ok_or_else(|| format!("expected a number, got {value}"))?;
    if !number.is_finite() {
        return Err(format!("expected a finite number, got {number}"));
    }
    let number = number as f32;
    if !number.is_finite() {
        return Err(format!("number overflows f32: {number}"));
    }
    Ok(number)
}

/// `[x, y]` array or `{ "x": .., "y": .. }` object.
fn parse_pair(value: &Value, field: &str) -> Result<Vec2, String> {
    match value {
        Value::Array(items) if items.len() == 2 => {
            Ok(Vec2::new(parse_f32(&items[0])?, parse_f32(&items[1])?))
        }
        Value::Object(map) => {
            let x = map
                .get("x")
                .ok_or_else(|| format!("\"{field}\" is missing \"x\""))?;
            let y = map
                .get("y")
                .ok_or_else(|| format!("\"{field}\" is missing \"y\""))?;
            Ok(Vec2::new(parse_f32(x)?, parse_f32(y)?))
        }
        other => Err(format!(
            "\"{field}\" expects [x, y] or {{x, y}}, got {other}"
        )),
    }
}

fn parse_transform(value: &Value) -> Result<LocalTransform, String> {
    let Value::Object(map) = value else {
        return Err(format!("expected an object, got {value}"));
    };
    let mut local = LocalTransform::default();
    if let Some(translation) = map.get("translation") {
        local.translation = parse_pair(translation, "translation")?;
    }
    if let Some(rotation) = map.get("rotation") {
        local.rotation = parse_f32(rotation)?;
    }
    if let Some(scale) = map.get("scale") {
        local.scale = parse_pair(scale, "scale")?;
    }
    Ok(local)
}

pub(crate) fn parse_sprite_size(value: &Value) -> Result<SpriteSize, String> {
    match value {
        Value::Object(map) => {
            let size = map
                .get("size")
                .ok_or("\"SpriteSize\" is missing \"size\"")?;
            Ok(SpriteSize(parse_f32(size)?))
        }
        _ => Ok(SpriteSize(parse_f32(value)?)),
    }
}

fn parse_render_order(value: &Value) -> Result<RenderOrder, String> {
    let Value::Object(map) = value else {
        return Err(format!("expected an object, got {value}"));
    };
    let mut order = RenderOrder::default();
    if let Some(layer) = map.get("layer") {
        let raw = layer
            .as_i64()
            .ok_or_else(|| format!("layer expects an integer, got {layer}"))?;
        order.layer =
            i16::try_from(raw).map_err(|_| format!("layer {raw} is outside the i16 range"))?;
    }
    if let Some(z) = map.get("z") {
        let raw = z
            .as_i64()
            .ok_or_else(|| format!("z expects an integer, got {z}"))?;
        order.z = i32::try_from(raw).map_err(|_| format!("z {raw} is outside the i32 range"))?;
    }
    if let Some(y_sort) = map.get("y_sort") {
        order.y_sort = y_sort
            .as_bool()
            .ok_or_else(|| format!("y_sort expects a bool, got {y_sort}"))?;
    }
    Ok(order)
}

/// A visibility-layer slot is a bare integer in `0..LAYER_COUNT`; anything
/// else is malformed and keeps the default slot.
fn parse_visibility_layer(value: &Value) -> Result<VisibilityLayer, String> {
    let raw = value
        .as_i64()
        .ok_or_else(|| format!("visibility layer expects an integer, got {value}"))?;
    let layer = u8::try_from(raw)
        .ok()
        .filter(|layer| *layer < LAYER_COUNT)
        .ok_or_else(|| {
            format!(
                "visibility layer {raw} is outside the 0..{} slot range",
                LAYER_COUNT
            )
        })?;
    Ok(VisibilityLayer(layer))
}

pub(crate) fn parse_team(value: &Value) -> Result<Team, String> {
    let raw = value
        .as_i64()
        .ok_or_else(|| format!("team expects an integer, got {value}"))?;
    let team = u8::try_from(raw).map_err(|_| format!("team {raw} is outside the u8 range"))?;
    Ok(Team(team))
}

pub(crate) fn parse_health(value: &Value) -> Result<Health, String> {
    match value {
        Value::Array(items) if items.len() == 2 => {
            Ok(Health(parse_f32(&items[0])?, parse_f32(&items[1])?))
        }
        Value::Object(map) => {
            let current = map.get("current").ok_or("health is missing \"current\"")?;
            let max = map.get("max").ok_or("health is missing \"max\"")?;
            Ok(Health(parse_f32(current)?, parse_f32(max)?))
        }
        other => Err(format!(
            "health expects [current, max] or {{current, max}}, got {other}"
        )),
    }
}

pub(crate) fn parse_velocity(value: &Value) -> Result<Velocity, String> {
    parse_pair(value, "velocity").map(Velocity)
}
