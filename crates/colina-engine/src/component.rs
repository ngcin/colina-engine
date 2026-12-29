//! Component registry: stable string ids, versions, defaults and schema.
//!
//! The registry is the single source for authoring data validation and
//! Inspector generation. Unknown components and unknown fields are preserved by
//! [`crate::scene::SceneFile`], never silently dropped.

use std::collections::BTreeMap;
use std::fmt;

use bevy_ecs::component::Component;
use bevy_ecs::world::{EntityRef, EntityWorldMut, World};
use glam::Vec2;
use schemars::JsonSchema;
use serde::Serialize;
use serde_json::Value;
use ts_rs::TS;

use crate::anim::{Animator, ClipTable, MAX_ANIM_SPEED};
use crate::assets::SpriteTexture;
use crate::components::{
    Collider, ColliderShape, CollisionLayer, Health, Hitbox, Monster, Player, SpriteAnchor,
    SpriteColor, SwarmProfile, Team, TerrainLayer, TileLayer, Tilemap, Velocity, WorldWrap,
};
use crate::identity::AssetGuid;
use crate::layers::{VisibilityLayer, LAYER_COUNT};
use crate::ordering::RenderOrder;
use crate::scene_runtime::{
    parse_animator, parse_collider, parse_health, parse_sprite_anchor, parse_sprite_color,
    parse_swarm_profile, parse_team, parse_terrain_layer, parse_tile_layer, parse_tilemap,
    parse_velocity, parse_world_wrap, SceneNodeMeta,
};
use crate::transform::{GlobalTransform, LocalTransform};

/// Field kind used to generate schemas / inspectors and to validate values.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, JsonSchema, TS)]
#[serde(rename_all = "lowercase")]
pub enum FieldKind {
    F32,
    Vec2,
    Bool,
    I32,
    I16,
    U8,
    String,
}

impl FieldKind {
    /// Stable snake_case id used by generated schemas and host payloads.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::Vec2 => "vec2",
            Self::Bool => "bool",
            Self::I32 => "i32",
            Self::I16 => "i16",
            Self::U8 => "u8",
            Self::String => "string",
        }
    }

    /// Inclusive display range for the integer kinds; `None` when unconstrained.
    /// `f64` keeps the i32 bounds exact (they do not fit an `f32` significand).
    pub fn range(self) -> Option<(f64, f64)> {
        match self {
            Self::U8 => Some((0.0, 255.0)),
            Self::I16 => Some((-32768.0, 32767.0)),
            Self::I32 => Some((-2147483648.0, 2147483647.0)),
            _ => None,
        }
    }
}

/// One serializable field of an engine component.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FieldSchema {
    pub name: &'static str,
    pub kind: FieldKind,
    pub required: bool,
    /// Derived value: shown by the Inspector, never written to files.
    pub read_only: bool,
}

/// Inspector grouping; the variant order is the display order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, JsonSchema, TS)]
#[serde(rename_all = "snake_case")]
pub enum ComponentCategory {
    Transform,
    Render,
    Physics,
    Gameplay,
    ScriptData,
    EditorMeta,
}

impl ComponentCategory {
    /// Stable snake_case id used by generated schemas and host payloads.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Transform => "transform",
            Self::Render => "render",
            Self::Physics => "physics",
            Self::Gameplay => "gameplay",
            Self::ScriptData => "script_data",
            Self::EditorMeta => "editor_meta",
        }
    }

    /// Sort key for the Inspector grouping order.
    pub fn order(self) -> u8 {
        self as u8
    }
}

/// One field value read from a live entity. It serializes as the payload
/// itself (`3.5`, not `{"F32":3.5}`), so the generators describe it as the
/// union of the bare payloads; only they read those attributes, the manual
/// `Serialize` impl keeps writing the bare payload.
#[derive(Clone, Debug, PartialEq, JsonSchema, TS)]
#[schemars(untagged)]
#[ts(type = "number | boolean | string")]
pub enum FieldValue {
    F32(f32),
    /// A user-component number; `f32` would narrow a stored `f64` value.
    F64(f64),
    Bool(bool),
    I32(i32),
    I16(i16),
    U8(u8),
    String(String),
}

impl serde::Serialize for FieldValue {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        match self {
            Self::F32(value) if value.is_finite() => serializer.serialize_f32(*value),
            // A non-finite float has no JSON number; the host sees "no value".
            Self::F32(_) => serializer.serialize_none(),
            Self::F64(value) if value.is_finite() => serializer.serialize_f64(*value),
            Self::F64(_) => serializer.serialize_none(),
            Self::Bool(value) => serializer.serialize_bool(*value),
            Self::I32(value) => serializer.serialize_i32(*value),
            Self::I16(value) => serializer.serialize_i16(*value),
            Self::U8(value) => serializer.serialize_u8(*value),
            Self::String(value) => serializer.serialize_str(value),
        }
    }
}

/// Reads one component present on a live entity into leaf values (paths like
/// `"translation.x"`); an entity without the component reads `None`. The
/// world is handed in for a derived leaf that needs a resource: the
/// animator's frame is looked up in the clip table.
pub type ReadFn = fn(&World, &EntityRef) -> Option<Vec<(&'static str, FieldValue)>>;

/// Writes one writable leaf of a component present on one entity. A missing
/// component, an unknown leaf and a value of another kind each fail without
/// touching the world.
pub type WriteFn = fn(&mut EntityWorldMut, &str, FieldValue) -> Result<(), String>;

/// Adds the component to one entity, built from the descriptor's own default
/// through the same parser the scene loader uses.
pub type InsertFn = fn(&mut EntityWorldMut) -> Result<(), String>;

/// Removes the component from one entity.
pub type RemoveFn = fn(&mut EntityWorldMut);

/// Migration callback from an older component version to the current one.
pub type MigrateFn = fn(u32, &mut Value) -> Result<(), String>;

/// Metadata for one registered component type.
#[derive(Clone, Copy)]
pub struct ComponentDescriptor {
    /// Stable component id as written in scene JSON (e.g. `"Transform"`).
    pub id: &'static str,
    /// Version used by the migration chain.
    pub version: u32,
    /// Fresh default value for a newly added component.
    pub default: fn() -> Value,
    /// Inspector field table in display order; `read_only` entries are derived
    /// values and never appear in files.
    pub schema: fn() -> &'static [FieldSchema],
    /// Inspector grouping.
    pub category: ComponentCategory,
    /// Live read of this component's fields (leaf paths) from one entity.
    pub read: ReadFn,
    /// Writes one writable leaf; a descriptor without writable fields rejects
    /// every write.
    pub write: WriteFn,
    /// Adds the component from [`ComponentDescriptor::default`]; `None` means
    /// the component is not attachable.
    pub insert: Option<InsertFn>,
    /// Removes the component; `None` means the component is not attachable.
    pub remove: Option<RemoveFn>,
    /// Optional migration from an older version; `None` means no migration path.
    pub migrate: Option<MigrateFn>,
}

impl ComponentDescriptor {
    /// Whether an authoring edit may add and remove this component. Insert and
    /// remove always travel together, so one of them answers for both.
    pub fn attachable(&self) -> bool {
        self.insert.is_some()
    }
}

/// Registry of engine component descriptors, keyed by stable string id.
#[derive(Default)]
pub struct ComponentRegistry {
    descriptors: BTreeMap<&'static str, ComponentDescriptor>,
}

impl ComponentRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Registry with the built-in engine components registered at version 1.
    pub fn with_builtins() -> Self {
        let mut registry = Self::new();
        for descriptor in [
            transform_descriptor(),
            sprite_anchor_descriptor(),
            render_order_descriptor(),
            visibility_layer_descriptor(),
            team_descriptor(),
            sprite_color_descriptor(),
            health_descriptor(),
            velocity_descriptor(),
            collider_descriptor(),
            world_wrap_descriptor(),
            swarm_profile_descriptor(),
            tilemap_descriptor(),
            tile_layer_descriptor(),
            terrain_layer_descriptor(),
            collision_layer_descriptor(),
            sprite_texture_descriptor(),
            animator_descriptor(),
            tag_descriptor::<Player>("Player"),
            tag_descriptor::<Monster>("Monster"),
            tag_descriptor::<Hitbox>("Hitbox"),
            scene_node_descriptor(),
        ] {
            // Builtin ids are distinct compile-time constants, so a duplicate
            // cannot happen; stay fail-soft instead of panicking on it.
            let _ = registry.register(descriptor);
        }
        registry
    }

    /// Descriptors in Inspector display order: category order first, component
    /// id lexicographic inside a category.
    pub fn ordered(&self) -> Vec<&ComponentDescriptor> {
        let mut ordered: Vec<&ComponentDescriptor> = self.descriptors.values().collect();
        ordered.sort_by_key(|descriptor| (descriptor.category.order(), descriptor.id));
        ordered
    }

    pub fn register(&mut self, d: ComponentDescriptor) -> Result<(), ComponentError> {
        if self.descriptors.contains_key(d.id) {
            return Err(ComponentError::DuplicateId(d.id.to_owned()));
        }
        self.descriptors.insert(d.id, d);
        Ok(())
    }

    pub fn get(&self, id: &str) -> Option<&ComponentDescriptor> {
        self.descriptors.get(id)
    }

    pub fn default_value(&self, id: &str) -> Option<Value> {
        self.descriptors.get(id).map(|d| (d.default)())
    }

    /// Kind of one writable leaf of component `id`.
    ///
    /// A scalar field's writable leaf is its name; a vector field writes one
    /// axis at a time as `"<name>.x"` / `"<name>.y"` and reports `f32`. A
    /// derived (read-only) field, an unknown field and an unknown component
    /// each fail.
    pub fn leaf_kind(&self, id: &str, field: &str) -> Result<FieldKind, ComponentError> {
        let descriptor = self
            .descriptors
            .get(id)
            .ok_or_else(|| ComponentError::UnknownComponent(id.to_owned()))?;
        leaf_kind_of(descriptor, field)
    }

    pub fn migrate(
        &self,
        id: &str,
        from_version: u32,
        value: &mut Value,
    ) -> Result<(), ComponentError> {
        let descriptor = self
            .descriptors
            .get(id)
            .ok_or_else(|| ComponentError::UnknownComponent(id.to_owned()))?;

        if from_version == descriptor.version {
            return Ok(());
        }

        let fail = |message: String| ComponentError::MigrationFailed {
            id: id.to_owned(),
            from: from_version,
            message,
        };

        if from_version > descriptor.version {
            return Err(fail(format!(
                "data version {from_version} is newer than component version {}",
                descriptor.version
            )));
        }

        match descriptor.migrate {
            Some(migrate) => migrate(from_version, value)
                .map_err(|message| fail(format!("from version {from_version}: {message}"))),
            None => Err(fail(format!(
                "no migration path from version {from_version} to {}",
                descriptor.version
            ))),
        }
    }

    pub fn ids(&self) -> impl Iterator<Item = &'static str> + '_ {
        self.descriptors.keys().copied()
    }
}

/// Registration / lookup / write-plane failures. Displayed as red text, never panics.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ComponentError {
    DuplicateId(String),
    UnknownComponent(String),
    UnknownField {
        id: String,
        field: String,
    },
    ReadOnlyField {
        id: String,
        field: String,
    },
    MigrationFailed {
        id: String,
        from: u32,
        message: String,
    },
}

impl fmt::Display for ComponentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ComponentError::DuplicateId(id) => {
                write!(f, "component id \"{id}\" is registered twice")
            }
            ComponentError::UnknownComponent(id) => write!(f, "unknown component \"{id}\""),
            ComponentError::UnknownField { id, field } => {
                write!(f, "component \"{id}\" has no field \"{field}\"")
            }
            ComponentError::ReadOnlyField { id, field } => {
                write!(f, "field \"{field}\" of component \"{id}\" is read-only")
            }
            ComponentError::MigrationFailed { id, from, message } => {
                write!(
                    f,
                    "migration of component \"{id}\" from version {from} failed: {message}"
                )
            }
        }
    }
}

impl std::error::Error for ComponentError {}

fn transform_descriptor() -> ComponentDescriptor {
    ComponentDescriptor {
        id: "Transform",
        version: 1,
        default: || {
            serde_json::json!({
                "translation": [0.0, 0.0],
                "rotation": 0.0,
                "scale": [1.0, 1.0],
            })
        },
        schema: || {
            static FIELDS: &[FieldSchema] = &[
                FieldSchema {
                    name: "translation",
                    kind: FieldKind::Vec2,
                    required: true,
                    read_only: false,
                },
                FieldSchema {
                    name: "rotation",
                    kind: FieldKind::F32,
                    required: true,
                    read_only: false,
                },
                FieldSchema {
                    name: "scale",
                    kind: FieldKind::Vec2,
                    required: true,
                    read_only: false,
                },
                // World-space values are derived; they never enter a file.
                FieldSchema {
                    name: "world_translation",
                    kind: FieldKind::Vec2,
                    required: false,
                    read_only: true,
                },
                FieldSchema {
                    name: "world_rotation",
                    kind: FieldKind::F32,
                    required: false,
                    read_only: true,
                },
                FieldSchema {
                    name: "world_scale",
                    kind: FieldKind::Vec2,
                    required: false,
                    read_only: true,
                },
            ];
            FIELDS
        },
        category: ComponentCategory::Transform,
        read: read_transform,
        write: write_transform,
        insert: None,
        remove: None,
        migrate: None,
    }
}

/// Where the entity position sits inside the sprite quad: a normalized
/// `[x, y]` pair, y growing downward like the texture. Both axes are written
/// one at a time, like every vector field.
fn sprite_anchor_descriptor() -> ComponentDescriptor {
    ComponentDescriptor {
        id: "SpriteAnchor",
        version: 1,
        default: || serde_json::json!([0.5, 0.5]),
        schema: || {
            static FIELDS: &[FieldSchema] = &[FieldSchema {
                name: "anchor",
                kind: FieldKind::Vec2,
                required: true,
                read_only: false,
            }];
            FIELDS
        },
        category: ComponentCategory::Render,
        read: read_sprite_anchor,
        write: write_sprite_anchor,
        insert: Some(insert_sprite_anchor),
        remove: Some(remove_sprite_anchor),
        migrate: None,
    }
}

fn render_order_descriptor() -> ComponentDescriptor {
    ComponentDescriptor {
        id: "RenderOrder",
        version: 1,
        default: || serde_json::json!({ "layer": 0, "z": 0, "y_sort": false }),
        schema: || {
            static FIELDS: &[FieldSchema] = &[
                FieldSchema {
                    name: "layer",
                    kind: FieldKind::I16,
                    required: true,
                    read_only: false,
                },
                FieldSchema {
                    name: "z",
                    kind: FieldKind::I32,
                    required: true,
                    read_only: false,
                },
                FieldSchema {
                    name: "y_sort",
                    kind: FieldKind::Bool,
                    required: true,
                    read_only: false,
                },
            ];
            FIELDS
        },
        category: ComponentCategory::Render,
        read: read_render_order,
        write: write_render_order,
        insert: None,
        remove: None,
        migrate: None,
    }
}

/// Visibility-layer slot as a plain integer; draw order stays on
/// `RenderOrder`. Every spawned node carries the component, so the slot is
/// writable but the component is not attachable.
fn visibility_layer_descriptor() -> ComponentDescriptor {
    ComponentDescriptor {
        id: "VisibilityLayer",
        version: 1,
        default: || serde_json::json!(0),
        schema: || {
            static FIELDS: &[FieldSchema] = &[FieldSchema {
                name: "value",
                kind: FieldKind::U8,
                required: true,
                read_only: false,
            }];
            FIELDS
        },
        category: ComponentCategory::Render,
        read: read_visibility_layer,
        write: write_visibility_layer,
        insert: None,
        remove: None,
        migrate: None,
    }
}

fn team_descriptor() -> ComponentDescriptor {
    ComponentDescriptor {
        id: "Team",
        version: 1,
        default: || serde_json::json!(1),
        schema: || {
            static FIELDS: &[FieldSchema] = &[FieldSchema {
                name: "value",
                kind: FieldKind::U8,
                required: true,
                read_only: false,
            }];
            FIELDS
        },
        category: ComponentCategory::Gameplay,
        read: read_team,
        write: write_team,
        insert: Some(insert_team),
        remove: Some(remove_team),
        migrate: None,
    }
}

/// Authoring sprite color: four display sRGB bytes. A solid sprite trades its
/// team color for this one; a textured sprite multiplies its texture by it.
fn sprite_color_descriptor() -> ComponentDescriptor {
    ComponentDescriptor {
        id: "SpriteColor",
        version: 1,
        default: || serde_json::json!({ "r": 255, "g": 255, "b": 255, "a": 255 }),
        schema: || {
            static FIELDS: &[FieldSchema] = &[
                FieldSchema {
                    name: "r",
                    kind: FieldKind::U8,
                    required: true,
                    read_only: false,
                },
                FieldSchema {
                    name: "g",
                    kind: FieldKind::U8,
                    required: true,
                    read_only: false,
                },
                FieldSchema {
                    name: "b",
                    kind: FieldKind::U8,
                    required: true,
                    read_only: false,
                },
                FieldSchema {
                    name: "a",
                    kind: FieldKind::U8,
                    required: true,
                    read_only: false,
                },
            ];
            FIELDS
        },
        category: ComponentCategory::Render,
        read: read_sprite_color,
        write: write_sprite_color,
        insert: Some(insert_sprite_color),
        remove: Some(remove_sprite_color),
        migrate: None,
    }
}

fn health_descriptor() -> ComponentDescriptor {
    ComponentDescriptor {
        id: "Health",
        version: 1,
        default: || serde_json::json!([10.0, 10.0]),
        schema: || {
            static FIELDS: &[FieldSchema] = &[
                FieldSchema {
                    name: "current",
                    kind: FieldKind::F32,
                    required: true,
                    read_only: false,
                },
                FieldSchema {
                    name: "max",
                    kind: FieldKind::F32,
                    required: true,
                    read_only: false,
                },
            ];
            FIELDS
        },
        category: ComponentCategory::Gameplay,
        read: read_health,
        write: write_health,
        insert: Some(insert_health),
        remove: Some(remove_health),
        migrate: None,
    }
}

fn velocity_descriptor() -> ComponentDescriptor {
    ComponentDescriptor {
        id: "Velocity",
        version: 1,
        default: || serde_json::json!([0.0, 0.0]),
        schema: || {
            static FIELDS: &[FieldSchema] = &[FieldSchema {
                name: "value",
                kind: FieldKind::Vec2,
                required: true,
                read_only: false,
            }];
            FIELDS
        },
        category: ComponentCategory::Gameplay,
        read: read_velocity,
        write: write_velocity,
        insert: Some(insert_velocity),
        remove: Some(remove_velocity),
        migrate: None,
    }
}

/// Collision shape: `shape` plus the geometry that shape owns and the centre
/// offset. `half` and `radius` are shape-exclusive: only the active one is
/// read, and writing `shape` converts the pair (min half <-> radius) so the
/// other leaf never appears beside it in a file.
fn collider_descriptor() -> ComponentDescriptor {
    ComponentDescriptor {
        id: "Collider",
        version: 1,
        default: || {
            serde_json::json!({
                "shape": "box",
                "half": [8.0, 8.0],
                "offset": [0.0, 0.0],
            })
        },
        schema: || {
            static FIELDS: &[FieldSchema] = &[
                FieldSchema {
                    name: "shape",
                    kind: FieldKind::String,
                    required: true,
                    read_only: false,
                },
                FieldSchema {
                    name: "half",
                    kind: FieldKind::Vec2,
                    required: false,
                    read_only: false,
                },
                FieldSchema {
                    name: "radius",
                    kind: FieldKind::F32,
                    required: false,
                    read_only: false,
                },
                FieldSchema {
                    name: "offset",
                    kind: FieldKind::Vec2,
                    required: false,
                    read_only: false,
                },
            ];
            FIELDS
        },
        category: ComponentCategory::Physics,
        read: read_collider,
        write: write_collider,
        insert: Some(insert_collider),
        remove: Some(remove_collider),
        migrate: None,
    }
}

/// World wrap: the extents a root entity folds its translation back into.
/// Both fields are required in the first version; a future field may be
/// omitted and take its default (field evolution), so only these two require
/// a value.
fn world_wrap_descriptor() -> ComponentDescriptor {
    ComponentDescriptor {
        id: "WorldWrap",
        version: 1,
        default: || {
            serde_json::json!({
                "width": 1280.0,
                "height": 720.0,
            })
        },
        schema: || {
            static FIELDS: &[FieldSchema] = &[
                FieldSchema {
                    name: "width",
                    kind: FieldKind::F32,
                    required: true,
                    read_only: false,
                },
                FieldSchema {
                    name: "height",
                    kind: FieldKind::F32,
                    required: true,
                    read_only: false,
                },
            ];
            FIELDS
        },
        category: ComponentCategory::Gameplay,
        read: read_world_wrap,
        write: write_world_wrap,
        insert: Some(insert_world_wrap),
        remove: Some(remove_world_wrap),
        migrate: None,
    }
}

/// Swarm profile: the authoring parameters of one swarm unit kind. The first
/// eight fields are required and the five combat leaves are optional: an old
/// block without them reads the defaults and an export only writes them when
/// non-default.
fn swarm_profile_descriptor() -> ComponentDescriptor {
    ComponentDescriptor {
        id: "SwarmProfile",
        version: 1,
        default: || {
            serde_json::json!({
                "speed": 60.0,
                "health": 10.0,
                "damage": 1.0,
                "reach": 16.0,
                "attack_ticks": 10,
                "radius": 8.0,
                "separation": 16.0,
                "sight": 256.0,
            })
        },
        schema: || {
            static FIELDS: &[FieldSchema] = &[
                FieldSchema {
                    name: "speed",
                    kind: FieldKind::F32,
                    required: true,
                    read_only: false,
                },
                FieldSchema {
                    name: "health",
                    kind: FieldKind::F32,
                    required: true,
                    read_only: false,
                },
                FieldSchema {
                    name: "damage",
                    kind: FieldKind::F32,
                    required: true,
                    read_only: false,
                },
                FieldSchema {
                    name: "reach",
                    kind: FieldKind::F32,
                    required: true,
                    read_only: false,
                },
                FieldSchema {
                    name: "attack_ticks",
                    kind: FieldKind::I32,
                    required: true,
                    read_only: false,
                },
                FieldSchema {
                    name: "radius",
                    kind: FieldKind::F32,
                    required: true,
                    read_only: false,
                },
                FieldSchema {
                    name: "separation",
                    kind: FieldKind::F32,
                    required: true,
                    read_only: false,
                },
                FieldSchema {
                    name: "sight",
                    kind: FieldKind::F32,
                    required: true,
                    read_only: false,
                },
                FieldSchema {
                    name: "splash",
                    kind: FieldKind::F32,
                    required: false,
                    read_only: false,
                },
                FieldSchema {
                    name: "damage_type",
                    kind: FieldKind::U8,
                    required: false,
                    read_only: false,
                },
                FieldSchema {
                    name: "armor",
                    kind: FieldKind::U8,
                    required: false,
                    read_only: false,
                },
                FieldSchema {
                    name: "leak_damage",
                    kind: FieldKind::F32,
                    required: false,
                    read_only: false,
                },
                FieldSchema {
                    name: "leak_x",
                    kind: FieldKind::F32,
                    required: false,
                    read_only: false,
                },
            ];
            FIELDS
        },
        category: ComponentCategory::Gameplay,
        read: read_swarm_profile,
        write: write_swarm_profile,
        insert: Some(insert_swarm_profile),
        remove: Some(remove_swarm_profile),
        migrate: None,
    }
}

/// Tilemap grid: the map dimensions and tile size. All three fields are
/// integers; out-of-range values clamp to the nearest legal value on load
/// (with one warning) and on the write plane.
fn tilemap_descriptor() -> ComponentDescriptor {
    ComponentDescriptor {
        id: "Tilemap",
        version: 1,
        default: || {
            serde_json::json!({
                "width": 64,
                "height": 64,
                "tile_size": 16,
            })
        },
        schema: || {
            static FIELDS: &[FieldSchema] = &[
                FieldSchema {
                    name: "width",
                    kind: FieldKind::I32,
                    required: true,
                    read_only: false,
                },
                FieldSchema {
                    name: "height",
                    kind: FieldKind::I32,
                    required: true,
                    read_only: false,
                },
                FieldSchema {
                    name: "tile_size",
                    kind: FieldKind::I32,
                    required: true,
                    read_only: false,
                },
            ];
            FIELDS
        },
        category: ComponentCategory::Gameplay,
        read: read_tilemap,
        write: write_tilemap,
        insert: Some(insert_tilemap),
        remove: Some(remove_tilemap),
        migrate: None,
    }
}

/// Tile layer: the bound tileset GUID text and the collision flag. The dense
/// cell data is the node-level `cells` field, not a component leaf.
fn tile_layer_descriptor() -> ComponentDescriptor {
    ComponentDescriptor {
        id: "TileLayer",
        version: 1,
        default: || {
            serde_json::json!({
                "tileset": "00000000-0000-0000-0000-000000000000",
                "collision": true,
            })
        },
        schema: || {
            static FIELDS: &[FieldSchema] = &[
                FieldSchema {
                    name: "tileset",
                    kind: FieldKind::String,
                    required: true,
                    read_only: false,
                },
                FieldSchema {
                    name: "collision",
                    kind: FieldKind::Bool,
                    required: false,
                    read_only: false,
                },
            ];
            FIELDS
        },
        category: ComponentCategory::Gameplay,
        read: read_tile_layer,
        write: write_tile_layer,
        insert: Some(insert_tile_layer),
        remove: Some(remove_tile_layer),
        migrate: None,
    }
}

/// Terrain layer: the bound tileset GUID text and the collision flag, the
/// same authoring shape as `TileLayer`. The dense cell data is the node-level
/// `cells` field and the display tiles are derived, never stored.
fn terrain_layer_descriptor() -> ComponentDescriptor {
    ComponentDescriptor {
        id: "TerrainLayer",
        version: 1,
        default: || {
            serde_json::json!({
                "tileset": "00000000-0000-0000-0000-000000000000",
                "collision": true,
            })
        },
        schema: || {
            static FIELDS: &[FieldSchema] = &[
                FieldSchema {
                    name: "tileset",
                    kind: FieldKind::String,
                    required: true,
                    read_only: false,
                },
                FieldSchema {
                    name: "collision",
                    kind: FieldKind::Bool,
                    required: false,
                    read_only: false,
                },
            ];
            FIELDS
        },
        category: ComponentCategory::Gameplay,
        read: read_terrain_layer,
        write: write_terrain_layer,
        insert: Some(insert_terrain_layer),
        remove: Some(remove_terrain_layer),
        migrate: None,
    }
}

/// Collision layer marker: presence only, no authoring payload and no
/// writable leaf. The dense cells are the node-level `cells` field.
fn collision_layer_descriptor() -> ComponentDescriptor {
    static NO_FIELDS: &[FieldSchema] = &[];
    ComponentDescriptor {
        id: "CollisionLayer",
        version: 1,
        default: || Value::Null,
        schema: || NO_FIELDS,
        category: ComponentCategory::Gameplay,
        read: read_tag::<CollisionLayer>,
        write: write_label,
        insert: Some(insert_tag::<CollisionLayer>),
        remove: Some(remove_collision_layer),
        migrate: None,
    }
}

/// Texture binding: the asset GUID and the sliced-atlas region index. Both
/// fields are writable (the asset browser journals them through the writing
/// plane); a fresh component is the nil GUID, which draws the white default.
fn sprite_texture_descriptor() -> ComponentDescriptor {
    ComponentDescriptor {
        id: "SpriteTexture",
        version: 1,
        default: || {
            serde_json::json!({
                "guid": "00000000-0000-0000-0000-000000000000",
                "region": 0,
            })
        },
        schema: || {
            static FIELDS: &[FieldSchema] = &[
                FieldSchema {
                    name: "guid",
                    kind: FieldKind::String,
                    required: true,
                    read_only: false,
                },
                FieldSchema {
                    name: "region",
                    kind: FieldKind::I32,
                    required: true,
                    read_only: false,
                },
            ];
            FIELDS
        },
        category: ComponentCategory::Render,
        read: read_sprite_texture,
        write: write_sprite_texture,
        insert: Some(insert_sprite_texture),
        remove: Some(remove_sprite_texture),
        migrate: None,
    }
}

/// Animation: which clip the sprite plays, how fast and whether it rolls, and
/// the animation set whose segment names a script resolves against first.
/// `frame` is derived from the phase through the clip table: the Inspector
/// shows it and no file carries it.
fn animator_descriptor() -> ComponentDescriptor {
    ComponentDescriptor {
        id: "Animator",
        version: 1,
        default: || {
            serde_json::json!({
                "clip": "00000000-0000-0000-0000-000000000000",
                "set": "00000000-0000-0000-0000-000000000000",
                "speed": 100,
                "playing": true,
            })
        },
        schema: || {
            static FIELDS: &[FieldSchema] = &[
                FieldSchema {
                    name: "clip",
                    kind: FieldKind::String,
                    required: true,
                    read_only: false,
                },
                FieldSchema {
                    name: "set",
                    kind: FieldKind::String,
                    required: true,
                    read_only: false,
                },
                FieldSchema {
                    name: "speed",
                    kind: FieldKind::I32,
                    required: true,
                    read_only: false,
                },
                FieldSchema {
                    name: "playing",
                    kind: FieldKind::Bool,
                    required: true,
                    read_only: false,
                },
                FieldSchema {
                    name: "frame",
                    kind: FieldKind::I32,
                    required: false,
                    read_only: true,
                },
            ];
            FIELDS
        },
        category: ComponentCategory::Render,
        read: read_animator,
        write: write_animator,
        insert: Some(insert_animator),
        remove: Some(remove_animator),
        migrate: None,
    }
}

/// Label components carry presence only: no fields, no authoring payload and no
/// writable leaf. They are attachable; adding one inserts the marker component.
fn tag_descriptor<T: Component + Default>(id: &'static str) -> ComponentDescriptor {
    static NO_FIELDS: &[FieldSchema] = &[];
    ComponentDescriptor {
        id,
        version: 1,
        default: || Value::Null,
        schema: || NO_FIELDS,
        category: ComponentCategory::Gameplay,
        read: read_tag::<T>,
        write: write_label,
        insert: Some(insert_tag::<T>),
        remove: Some(remove_tag::<T>),
        migrate: None,
    }
}

/// Scene-node metadata: editor-facing rows over [`SceneNodeMeta`].
///
/// The name and the two authoring flags are written through the same plane as
/// every component leaf; `hidden` stays derived and read from the entity.
fn scene_node_descriptor() -> ComponentDescriptor {
    ComponentDescriptor {
        id: "SceneNode",
        version: 1,
        default: || serde_json::json!({}),
        schema: || {
            static FIELDS: &[FieldSchema] = &[
                FieldSchema {
                    name: "name",
                    kind: FieldKind::String,
                    required: true,
                    read_only: false,
                },
                FieldSchema {
                    name: "visible",
                    kind: FieldKind::Bool,
                    required: true,
                    read_only: false,
                },
                FieldSchema {
                    name: "locked",
                    kind: FieldKind::Bool,
                    required: true,
                    read_only: false,
                },
            ];
            FIELDS
        },
        category: ComponentCategory::EditorMeta,
        read: read_scene_node,
        write: write_scene_node,
        insert: None,
        remove: None,
        migrate: None,
    }
}

fn read_transform(_world: &World, entity: &EntityRef) -> Option<Vec<(&'static str, FieldValue)>> {
    let local = *entity.get::<LocalTransform>()?;
    let world = entity
        .get::<GlobalTransform>()
        .copied()
        .unwrap_or_else(|| GlobalTransform::from_local(local));
    let world_translation = world.translation();
    let world_scale = world.scale();
    Some(vec![
        ("translation.x", FieldValue::F32(local.translation.x)),
        ("translation.y", FieldValue::F32(local.translation.y)),
        ("rotation", FieldValue::F32(local.rotation)),
        ("scale.x", FieldValue::F32(local.scale.x)),
        ("scale.y", FieldValue::F32(local.scale.y)),
        ("world_translation.x", FieldValue::F32(world_translation.x)),
        ("world_translation.y", FieldValue::F32(world_translation.y)),
        ("world_rotation", FieldValue::F32(world.rotation())),
        ("world_scale.x", FieldValue::F32(world_scale.x)),
        ("world_scale.y", FieldValue::F32(world_scale.y)),
    ])
}

fn read_sprite_anchor(
    _world: &World,
    entity: &EntityRef,
) -> Option<Vec<(&'static str, FieldValue)>> {
    entity.get::<SpriteAnchor>().map(|anchor| {
        vec![
            ("anchor.x", FieldValue::F32(anchor.0.x)),
            ("anchor.y", FieldValue::F32(anchor.0.y)),
        ]
    })
}

fn read_render_order(
    _world: &World,
    entity: &EntityRef,
) -> Option<Vec<(&'static str, FieldValue)>> {
    entity.get::<RenderOrder>().map(|order| {
        vec![
            ("layer", FieldValue::I16(order.layer)),
            ("z", FieldValue::I32(order.z)),
            ("y_sort", FieldValue::Bool(order.y_sort)),
        ]
    })
}

fn read_visibility_layer(
    _world: &World,
    entity: &EntityRef,
) -> Option<Vec<(&'static str, FieldValue)>> {
    entity
        .get::<VisibilityLayer>()
        .map(|layer| vec![("value", FieldValue::U8(layer.0))])
}

fn read_team(_world: &World, entity: &EntityRef) -> Option<Vec<(&'static str, FieldValue)>> {
    entity
        .get::<Team>()
        .map(|team| vec![("value", FieldValue::U8(team.0))])
}

fn read_sprite_color(
    _world: &World,
    entity: &EntityRef,
) -> Option<Vec<(&'static str, FieldValue)>> {
    entity.get::<SpriteColor>().map(|color| {
        vec![
            ("r", FieldValue::U8(color.r)),
            ("g", FieldValue::U8(color.g)),
            ("b", FieldValue::U8(color.b)),
            ("a", FieldValue::U8(color.a)),
        ]
    })
}

fn read_health(_world: &World, entity: &EntityRef) -> Option<Vec<(&'static str, FieldValue)>> {
    entity.get::<Health>().map(|health| {
        vec![
            ("current", FieldValue::F32(health.0)),
            ("max", FieldValue::F32(health.1)),
        ]
    })
}

fn read_velocity(_world: &World, entity: &EntityRef) -> Option<Vec<(&'static str, FieldValue)>> {
    entity.get::<Velocity>().map(|velocity| {
        vec![
            ("value.x", FieldValue::F32(velocity.0.x)),
            ("value.y", FieldValue::F32(velocity.0.y)),
        ]
    })
}

fn read_world_wrap(_world: &World, entity: &EntityRef) -> Option<Vec<(&'static str, FieldValue)>> {
    entity.get::<WorldWrap>().map(|wrap| {
        vec![
            ("width", FieldValue::F32(wrap.width)),
            ("height", FieldValue::F32(wrap.height)),
        ]
    })
}

fn read_swarm_profile(
    _world: &World,
    entity: &EntityRef,
) -> Option<Vec<(&'static str, FieldValue)>> {
    entity.get::<SwarmProfile>().map(|profile| {
        vec![
            ("speed", FieldValue::F32(profile.speed)),
            ("health", FieldValue::F32(profile.health)),
            ("damage", FieldValue::F32(profile.damage)),
            ("reach", FieldValue::F32(profile.reach)),
            ("attack_ticks", FieldValue::I32(profile.attack_ticks)),
            ("radius", FieldValue::F32(profile.radius)),
            ("separation", FieldValue::F32(profile.separation)),
            ("sight", FieldValue::F32(profile.sight)),
            ("splash", FieldValue::F32(profile.splash)),
            ("damage_type", FieldValue::U8(profile.damage_type)),
            ("armor", FieldValue::U8(profile.armor)),
            ("leak_damage", FieldValue::F32(profile.leak_damage)),
            ("leak_x", FieldValue::F32(profile.leak_x)),
        ]
    })
}

fn read_tilemap(_world: &World, entity: &EntityRef) -> Option<Vec<(&'static str, FieldValue)>> {
    entity.get::<Tilemap>().map(|tilemap| {
        vec![
            (
                "width",
                FieldValue::I32(i32::try_from(tilemap.width).unwrap_or(i32::MAX)),
            ),
            (
                "height",
                FieldValue::I32(i32::try_from(tilemap.height).unwrap_or(i32::MAX)),
            ),
            (
                "tile_size",
                FieldValue::I32(i32::try_from(tilemap.tile_size).unwrap_or(i32::MAX)),
            ),
        ]
    })
}

fn read_tile_layer(_world: &World, entity: &EntityRef) -> Option<Vec<(&'static str, FieldValue)>> {
    entity.get::<TileLayer>().map(|layer| {
        vec![
            ("tileset", FieldValue::String(layer.tileset.clone())),
            ("collision", FieldValue::Bool(layer.collision)),
        ]
    })
}

fn read_terrain_layer(
    _world: &World,
    entity: &EntityRef,
) -> Option<Vec<(&'static str, FieldValue)>> {
    entity.get::<TerrainLayer>().map(|layer| {
        vec![
            ("tileset", FieldValue::String(layer.tileset.clone())),
            ("collision", FieldValue::Bool(layer.collision)),
        ]
    })
}

/// Only the active shape's geometry is read; the Inspector shows the other
/// side as "—" and cannot edit it.
fn read_collider(_world: &World, entity: &EntityRef) -> Option<Vec<(&'static str, FieldValue)>> {
    let collider = *entity.get::<Collider>()?;
    let mut leaves = vec![(
        "shape",
        FieldValue::String(
            match collider.shape {
                ColliderShape::Aabb { .. } => "box",
                ColliderShape::Circle { .. } => "circle",
            }
            .to_owned(),
        ),
    )];
    match collider.shape {
        ColliderShape::Aabb { half } => {
            leaves.push(("half.x", FieldValue::F32(half.x)));
            leaves.push(("half.y", FieldValue::F32(half.y)));
        }
        ColliderShape::Circle { radius } => {
            leaves.push(("radius", FieldValue::F32(radius)));
        }
    }
    leaves.push(("offset.x", FieldValue::F32(collider.offset.x)));
    leaves.push(("offset.y", FieldValue::F32(collider.offset.y)));
    Some(leaves)
}

fn read_sprite_texture(
    _world: &World,
    entity: &EntityRef,
) -> Option<Vec<(&'static str, FieldValue)>> {
    entity.get::<SpriteTexture>().map(|texture| {
        vec![
            ("guid", FieldValue::String(texture.guid.to_string())),
            (
                "region",
                FieldValue::I32(i32::try_from(texture.region).unwrap_or(i32::MAX)),
            ),
        ]
    })
}

/// The current frame reads `-1` without a clip or when the clip is not loaded.
fn read_animator(world: &World, entity: &EntityRef) -> Option<Vec<(&'static str, FieldValue)>> {
    let animator = *entity.get::<Animator>()?;
    let frame = world
        .get_resource::<ClipTable>()
        .and_then(|table| table.get(animator.clip))
        .map_or(-1, |def| animator.frame(def) as i32);
    Some(vec![
        ("clip", FieldValue::String(animator.clip.to_string())),
        ("set", FieldValue::String(animator.set.to_string())),
        ("speed", FieldValue::I32(i32::from(animator.speed))),
        ("playing", FieldValue::Bool(animator.playing)),
        ("frame", FieldValue::I32(frame)),
    ])
}

/// A present label reads an empty field list; an absent one reads `None`.
fn read_tag<T: Component>(
    _world: &World,
    entity: &EntityRef,
) -> Option<Vec<(&'static str, FieldValue)>> {
    entity.get::<T>().map(|_| Vec::new())
}

/// Scene-node rows read their display name; a generated entity reads `None`.
fn read_scene_node(_world: &World, entity: &EntityRef) -> Option<Vec<(&'static str, FieldValue)>> {
    entity.get::<SceneNodeMeta>().map(|meta| {
        vec![
            ("name", FieldValue::String(meta.name.clone())),
            ("visible", FieldValue::Bool(meta.visible)),
            ("locked", FieldValue::Bool(meta.locked)),
        ]
    })
}

/// Stable id of a leaf value as it travels through the write plane. A vector
/// field writes one axis at a time, so `Vec2` has no leaf form here; an f64 is
/// a user-component number and no builtin leaf kind names it.
fn value_kind(value: &FieldValue) -> &'static str {
    match value {
        FieldValue::F32(_) => FieldKind::F32.as_str(),
        FieldValue::F64(_) => "f64",
        FieldValue::Bool(_) => FieldKind::Bool.as_str(),
        FieldValue::I32(_) => FieldKind::I32.as_str(),
        FieldValue::I16(_) => FieldKind::I16.as_str(),
        FieldValue::U8(_) => FieldKind::U8.as_str(),
        FieldValue::String(_) => FieldKind::String.as_str(),
    }
}

/// Writable leaf kind of `field` inside `descriptor`; the shared rule behind
/// [`ComponentRegistry::leaf_kind`] and every write function.
fn leaf_kind_of(
    descriptor: &ComponentDescriptor,
    field: &str,
) -> Result<FieldKind, ComponentError> {
    for entry in (descriptor.schema)() {
        let leaf = match entry.kind {
            // A vector field writes one axis at a time, as an f32.
            FieldKind::Vec2 => is_axis_leaf(field, entry.name).then_some(FieldKind::F32),
            kind => (field == entry.name).then_some(kind),
        };
        let Some(kind) = leaf else { continue };
        if entry.read_only {
            return Err(ComponentError::ReadOnlyField {
                id: descriptor.id.to_owned(),
                field: field.to_owned(),
            });
        }
        return Ok(kind);
    }
    Err(ComponentError::UnknownField {
        id: descriptor.id.to_owned(),
        field: field.to_owned(),
    })
}

/// Whether `field` is `"<name>.x"` or `"<name>.y"` for the vector `name`.
fn is_axis_leaf(field: &str, name: &str) -> bool {
    field
        .strip_prefix(name)
        .and_then(|rest| rest.strip_prefix('.'))
        .is_some_and(|axis| axis == "x" || axis == "y")
}

/// Rejects a field that is not a writable leaf of `descriptor`.
fn accept_writable_leaf(descriptor: &ComponentDescriptor, field: &str) -> Result<(), String> {
    leaf_kind_of(descriptor, field)
        .map(|_| ())
        .map_err(|error| error.to_string())
}

fn kind_mismatch(id: &'static str, field: &str, expected: FieldKind, got: &FieldValue) -> String {
    format!(
        "field \"{field}\" of component \"{id}\" expects {}, got {}",
        expected.as_str(),
        value_kind(got)
    )
}

fn absent_component(id: &'static str) -> String {
    format!("entity has no component \"{id}\"")
}

fn unknown_leaf(id: &'static str, field: &str) -> String {
    format!("component \"{id}\" has no writable field \"{field}\"")
}

fn expect_f32(id: &'static str, field: &str, value: FieldValue) -> Result<f32, String> {
    match value {
        FieldValue::F32(value) => Ok(value),
        other => Err(kind_mismatch(id, field, FieldKind::F32, &other)),
    }
}

fn expect_i32(id: &'static str, field: &str, value: FieldValue) -> Result<i32, String> {
    match value {
        FieldValue::I32(value) => Ok(value),
        other => Err(kind_mismatch(id, field, FieldKind::I32, &other)),
    }
}

fn expect_i16(id: &'static str, field: &str, value: FieldValue) -> Result<i16, String> {
    match value {
        FieldValue::I16(value) => Ok(value),
        other => Err(kind_mismatch(id, field, FieldKind::I16, &other)),
    }
}

fn expect_u8(id: &'static str, field: &str, value: FieldValue) -> Result<u8, String> {
    match value {
        FieldValue::U8(value) => Ok(value),
        other => Err(kind_mismatch(id, field, FieldKind::U8, &other)),
    }
}

fn expect_bool(id: &'static str, field: &str, value: FieldValue) -> Result<bool, String> {
    match value {
        FieldValue::Bool(value) => Ok(value),
        other => Err(kind_mismatch(id, field, FieldKind::Bool, &other)),
    }
}

fn expect_string(id: &'static str, field: &str, value: FieldValue) -> Result<String, String> {
    match value {
        FieldValue::String(value) => Ok(value),
        other => Err(kind_mismatch(id, field, FieldKind::String, &other)),
    }
}

fn write_transform(
    entity: &mut EntityWorldMut,
    field: &str,
    value: FieldValue,
) -> Result<(), String> {
    accept_writable_leaf(&transform_descriptor(), field)?;
    let value = expect_f32("Transform", field, value)?;
    let mut local = entity
        .get_mut::<LocalTransform>()
        .ok_or_else(|| absent_component("Transform"))?;
    match field {
        "translation.x" => local.translation.x = value,
        "translation.y" => local.translation.y = value,
        "rotation" => local.rotation = value,
        "scale.x" => local.scale.x = value,
        "scale.y" => local.scale.y = value,
        other => return Err(unknown_leaf("Transform", other)),
    }
    Ok(())
}

fn write_sprite_anchor(
    entity: &mut EntityWorldMut,
    field: &str,
    value: FieldValue,
) -> Result<(), String> {
    accept_writable_leaf(&sprite_anchor_descriptor(), field)?;
    let value = expect_f32("SpriteAnchor", field, value)?;
    let mut anchor = entity
        .get_mut::<SpriteAnchor>()
        .ok_or_else(|| absent_component("SpriteAnchor"))?;
    match field {
        "anchor.x" => anchor.0.x = value,
        "anchor.y" => anchor.0.y = value,
        other => return Err(unknown_leaf("SpriteAnchor", other)),
    }
    Ok(())
}

fn write_render_order(
    entity: &mut EntityWorldMut,
    field: &str,
    value: FieldValue,
) -> Result<(), String> {
    accept_writable_leaf(&render_order_descriptor(), field)?;
    let mut order = entity
        .get_mut::<RenderOrder>()
        .ok_or_else(|| absent_component("RenderOrder"))?;
    match field {
        "layer" => order.layer = expect_i16("RenderOrder", field, value)?,
        "z" => order.z = expect_i32("RenderOrder", field, value)?,
        "y_sort" => order.y_sort = expect_bool("RenderOrder", field, value)?,
        other => return Err(unknown_leaf("RenderOrder", other)),
    }
    Ok(())
}

fn write_visibility_layer(
    entity: &mut EntityWorldMut,
    field: &str,
    value: FieldValue,
) -> Result<(), String> {
    accept_writable_leaf(&visibility_layer_descriptor(), field)?;
    let slot = expect_u8("VisibilityLayer", field, value)?;
    // The same range the scene loader accepts: a wider slot has no mask bit.
    if slot >= LAYER_COUNT {
        return Err(format!(
            "visibility layer {slot} is outside the 0..{LAYER_COUNT} slot range"
        ));
    }
    let mut layer = entity
        .get_mut::<VisibilityLayer>()
        .ok_or_else(|| absent_component("VisibilityLayer"))?;
    layer.0 = slot;
    Ok(())
}

fn write_team(entity: &mut EntityWorldMut, field: &str, value: FieldValue) -> Result<(), String> {
    accept_writable_leaf(&team_descriptor(), field)?;
    let value = expect_u8("Team", field, value)?;
    let mut team = entity
        .get_mut::<Team>()
        .ok_or_else(|| absent_component("Team"))?;
    team.0 = value;
    Ok(())
}

fn write_sprite_color(
    entity: &mut EntityWorldMut,
    field: &str,
    value: FieldValue,
) -> Result<(), String> {
    accept_writable_leaf(&sprite_color_descriptor(), field)?;
    let value = expect_u8("SpriteColor", field, value)?;
    let mut color = entity
        .get_mut::<SpriteColor>()
        .ok_or_else(|| absent_component("SpriteColor"))?;
    match field {
        "r" => color.r = value,
        "g" => color.g = value,
        "b" => color.b = value,
        "a" => color.a = value,
        other => return Err(unknown_leaf("SpriteColor", other)),
    }
    Ok(())
}

fn write_health(entity: &mut EntityWorldMut, field: &str, value: FieldValue) -> Result<(), String> {
    accept_writable_leaf(&health_descriptor(), field)?;
    let value = expect_f32("Health", field, value)?;
    let mut health = entity
        .get_mut::<Health>()
        .ok_or_else(|| absent_component("Health"))?;
    match field {
        "current" => health.0 = value,
        "max" => health.1 = value,
        other => return Err(unknown_leaf("Health", other)),
    }
    Ok(())
}

fn write_velocity(
    entity: &mut EntityWorldMut,
    field: &str,
    value: FieldValue,
) -> Result<(), String> {
    accept_writable_leaf(&velocity_descriptor(), field)?;
    let value = expect_f32("Velocity", field, value)?;
    let mut velocity = entity
        .get_mut::<Velocity>()
        .ok_or_else(|| absent_component("Velocity"))?;
    match field {
        "value.x" => velocity.0.x = value,
        "value.y" => velocity.0.y = value,
        other => return Err(unknown_leaf("Velocity", other)),
    }
    Ok(())
}

/// `WorldWrap`: both extents must stay positive and finite; a refused write
/// leaves the component untouched.
fn write_world_wrap(
    entity: &mut EntityWorldMut,
    field: &str,
    value: FieldValue,
) -> Result<(), String> {
    accept_writable_leaf(&world_wrap_descriptor(), field)?;
    let value = expect_f32("WorldWrap", field, value)?;
    if !value.is_finite() || value <= 0.0 {
        return Err(format!(
            "WorldWrap.{field} must be a positive finite number, got {value}"
        ));
    }
    let mut wrap = entity
        .get_mut::<WorldWrap>()
        .ok_or_else(|| absent_component("WorldWrap"))?;
    match field {
        "width" => wrap.width = value,
        "height" => wrap.height = value,
        other => return Err(unknown_leaf("WorldWrap", other)),
    }
    Ok(())
}

/// `Tilemap`: every leaf is an integer that clamps into its documented range,
/// so the component invariant holds after any write.
fn write_tilemap(
    entity: &mut EntityWorldMut,
    field: &str,
    value: FieldValue,
) -> Result<(), String> {
    accept_writable_leaf(&tilemap_descriptor(), field)?;
    let raw = expect_i32("Tilemap", field, value)? as i64;
    let current = entity
        .get::<Tilemap>()
        .copied()
        .ok_or_else(|| absent_component("Tilemap"))?;
    let (tilemap, _) = Tilemap::clamped(
        if field == "width" {
            raw
        } else {
            i64::from(current.width)
        },
        if field == "height" {
            raw
        } else {
            i64::from(current.height)
        },
        if field == "tile_size" {
            raw
        } else {
            i64::from(current.tile_size)
        },
    );
    if !matches!(field, "width" | "height" | "tile_size") {
        return Err(unknown_leaf("Tilemap", field));
    }
    let changed = tilemap.width != current.width || tilemap.height != current.height;
    {
        let mut stored = entity
            .get_mut::<Tilemap>()
            .ok_or_else(|| absent_component("Tilemap"))?;
        *stored = tilemap;
    }
    if changed {
        let tilemap_entity = entity.id();
        entity.world_scope(|world| {
            let warnings = crate::scene_runtime::degrade_mismatched_layers(world, tilemap_entity);
            crate::scene_runtime::push_edit_warnings(world, &warnings);
        });
    }
    Ok(())
}

/// `TileLayer`: the tileset leaf must be GUID text and the collision leaf a
/// bool; a refused write leaves the component untouched.
fn write_tile_layer(
    entity: &mut EntityWorldMut,
    field: &str,
    value: FieldValue,
) -> Result<(), String> {
    accept_writable_leaf(&tile_layer_descriptor(), field)?;
    let mut layer = entity
        .get::<TileLayer>()
        .cloned()
        .ok_or_else(|| absent_component("TileLayer"))?;
    match field {
        "tileset" => {
            let text = expect_string("TileLayer", field, value)?;
            layer.tileset = AssetGuid::parse(&text)
                .map_err(|err| format!("tileset {text:?} is not a UUID: {err}"))?
                .to_string();
        }
        "collision" => layer.collision = expect_bool("TileLayer", field, value)?,
        other => return Err(unknown_leaf("TileLayer", other)),
    }
    let mut stored = entity
        .get_mut::<TileLayer>()
        .ok_or_else(|| absent_component("TileLayer"))?;
    *stored = layer;
    Ok(())
}

/// `TerrainLayer`: the tileset leaf must be GUID text and the collision leaf a
/// bool; a refused write leaves the component untouched.
fn write_terrain_layer(
    entity: &mut EntityWorldMut,
    field: &str,
    value: FieldValue,
) -> Result<(), String> {
    accept_writable_leaf(&terrain_layer_descriptor(), field)?;
    let mut layer = entity
        .get::<TerrainLayer>()
        .cloned()
        .ok_or_else(|| absent_component("TerrainLayer"))?;
    match field {
        "tileset" => {
            let text = expect_string("TerrainLayer", field, value)?;
            layer.tileset = AssetGuid::parse(&text)
                .map_err(|err| format!("tileset {text:?} is not a UUID: {err}"))?
                .to_string();
        }
        "collision" => layer.collision = expect_bool("TerrainLayer", field, value)?,
        other => return Err(unknown_leaf("TerrainLayer", other)),
    }
    let mut stored = entity
        .get_mut::<TerrainLayer>()
        .ok_or_else(|| absent_component("TerrainLayer"))?;
    *stored = layer;
    Ok(())
}

/// `SwarmProfile`: every leaf must stay inside the profile's documented range;
/// a refused write leaves the component untouched.
fn write_swarm_profile(
    entity: &mut EntityWorldMut,
    field: &str,
    value: FieldValue,
) -> Result<(), String> {
    accept_writable_leaf(&swarm_profile_descriptor(), field)?;
    let mut profile = entity
        .get::<SwarmProfile>()
        .copied()
        .ok_or_else(|| absent_component("SwarmProfile"))?;
    match field {
        "speed" => profile.speed = expect_f32("SwarmProfile", field, value)?,
        "health" => profile.health = expect_f32("SwarmProfile", field, value)?,
        "damage" => profile.damage = expect_f32("SwarmProfile", field, value)?,
        "reach" => profile.reach = expect_f32("SwarmProfile", field, value)?,
        "attack_ticks" => profile.attack_ticks = expect_i32("SwarmProfile", field, value)?,
        "radius" => profile.radius = expect_f32("SwarmProfile", field, value)?,
        "separation" => profile.separation = expect_f32("SwarmProfile", field, value)?,
        "sight" => profile.sight = expect_f32("SwarmProfile", field, value)?,
        "splash" => profile.splash = expect_f32("SwarmProfile", field, value)?,
        "damage_type" => profile.damage_type = expect_u8("SwarmProfile", field, value)?,
        "armor" => profile.armor = expect_u8("SwarmProfile", field, value)?,
        "leak_damage" => profile.leak_damage = expect_f32("SwarmProfile", field, value)?,
        "leak_x" => profile.leak_x = expect_f32("SwarmProfile", field, value)?,
        other => return Err(unknown_leaf("SwarmProfile", other)),
    }
    profile.validate()?;
    let mut stored = entity
        .get_mut::<SwarmProfile>()
        .ok_or_else(|| absent_component("SwarmProfile"))?;
    *stored = profile;
    Ok(())
}

/// `Collider`: a shape word is a conversion, a geometry leaf is a size, and
/// an offset axis moves the centre. Every size must stay positive and finite,
/// every offset finite; a refused write leaves the component untouched.
fn write_collider(
    entity: &mut EntityWorldMut,
    field: &str,
    value: FieldValue,
) -> Result<(), String> {
    accept_writable_leaf(&collider_descriptor(), field)?;
    let mut collider = entity
        .get_mut::<Collider>()
        .ok_or_else(|| absent_component("Collider"))?;
    match field {
        "shape" => {
            let word = expect_string("Collider", field, value)?;
            collider.shape = match word.as_str() {
                "box" => match collider.shape {
                    ColliderShape::Aabb { .. } => collider.shape,
                    ColliderShape::Circle { radius } => ColliderShape::Aabb {
                        half: Vec2::splat(radius),
                    },
                },
                "circle" => match collider.shape {
                    ColliderShape::Aabb { half } => ColliderShape::Circle {
                        radius: half.x.min(half.y),
                    },
                    ColliderShape::Circle { .. } => collider.shape,
                },
                other => {
                    return Err(format!(
                        "shape must be \"box\" or \"circle\", got \"{other}\""
                    ))
                }
            };
        }
        "half.x" | "half.y" => {
            let value = expect_f32("Collider", field, value)?;
            let half = match &mut collider.shape {
                ColliderShape::Aabb { half } => half,
                ColliderShape::Circle { .. } => {
                    return Err(format!(
                        "field \"{field}\" belongs to a box collider, this one is a circle"
                    ))
                }
            };
            if !value.is_finite() || value <= 0.0 {
                return Err(format!(
                    "half extents must be positive finite numbers, got {value}"
                ));
            }
            if field == "half.x" {
                half.x = value;
            } else {
                half.y = value;
            }
        }
        "radius" => {
            let value = expect_f32("Collider", field, value)?;
            let radius = match &mut collider.shape {
                ColliderShape::Circle { radius } => radius,
                ColliderShape::Aabb { .. } => {
                    return Err(
                        "field \"radius\" belongs to a circle collider, this one is a box"
                            .to_owned(),
                    )
                }
            };
            if !value.is_finite() || value <= 0.0 {
                return Err(format!(
                    "circle radius must be a positive finite number, got {value}"
                ));
            }
            *radius = value;
        }
        "offset.x" | "offset.y" => {
            let value = expect_f32("Collider", field, value)?;
            if !value.is_finite() {
                return Err(format!("collider offset must be finite, got {value}"));
            }
            if field == "offset.x" {
                collider.offset.x = value;
            } else {
                collider.offset.y = value;
            }
        }
        other => return Err(unknown_leaf("Collider", other)),
    }
    Ok(())
}

fn write_sprite_texture(
    entity: &mut EntityWorldMut,
    field: &str,
    value: FieldValue,
) -> Result<(), String> {
    accept_writable_leaf(&sprite_texture_descriptor(), field)?;
    let mut texture = entity
        .get_mut::<SpriteTexture>()
        .ok_or_else(|| absent_component("SpriteTexture"))?;
    match field {
        "guid" => {
            let FieldValue::String(text) = value else {
                return Err(kind_mismatch(
                    "SpriteTexture",
                    field,
                    FieldKind::String,
                    &value,
                ));
            };
            texture.guid = AssetGuid::parse(&text)
                .map_err(|err| format!("guid {text:?} is not a UUID: {err}"))?;
        }
        "region" => {
            let region = expect_i32("SpriteTexture", field, value)?;
            if region < 0 {
                return Err(format!("region must be non-negative, got {region}"));
            }
            texture.region = region as u32;
        }
        other => return Err(unknown_leaf("SpriteTexture", other)),
    }
    Ok(())
}

fn write_animator(
    entity: &mut EntityWorldMut,
    field: &str,
    value: FieldValue,
) -> Result<(), String> {
    accept_writable_leaf(&animator_descriptor(), field)?;
    let mut animator = entity
        .get_mut::<Animator>()
        .ok_or_else(|| absent_component("Animator"))?;
    match field {
        "clip" => {
            let FieldValue::String(text) = value else {
                return Err(kind_mismatch("Animator", field, FieldKind::String, &value));
            };
            animator.clip = AssetGuid::parse(&text)
                .map_err(|err| format!("clip {text:?} is not a UUID: {err}"))?;
        }
        "set" => {
            let FieldValue::String(text) = value else {
                return Err(kind_mismatch("Animator", field, FieldKind::String, &value));
            };
            animator.set = AssetGuid::parse(&text)
                .map_err(|err| format!("set {text:?} is not a UUID: {err}"))?;
        }
        "speed" => {
            let speed = expect_i32("Animator", field, value)?;
            if !(0..=i32::from(MAX_ANIM_SPEED)).contains(&speed) {
                return Err(format!(
                    "speed must be in 0..={MAX_ANIM_SPEED}, got {speed}"
                ));
            }
            animator.speed = speed as u16;
        }
        "playing" => animator.playing = expect_bool("Animator", field, value)?,
        other => return Err(unknown_leaf("Animator", other)),
    }
    Ok(())
}

/// Labels carry presence only: no leaf exists to write.
fn write_label(
    _entity: &mut EntityWorldMut,
    field: &str,
    _value: FieldValue,
) -> Result<(), String> {
    Err(format!(
        "label components have no writable field \"{field}\""
    ))
}

/// The display name and the two authoring flags; the effective `hidden` flag is
/// derived by the edit plane after a `visible` write.
fn write_scene_node(
    entity: &mut EntityWorldMut,
    field: &str,
    value: FieldValue,
) -> Result<(), String> {
    accept_writable_leaf(&scene_node_descriptor(), field)?;
    let mut meta = entity
        .get_mut::<SceneNodeMeta>()
        .ok_or_else(|| absent_component("SceneNode"))?;
    match field {
        "name" => {
            let name = expect_string("SceneNode", field, value)?;
            if name.trim().is_empty() {
                return Err("\"SceneNode.name\" must not be empty".to_owned());
            }
            meta.name = name;
        }
        "visible" => meta.visible = expect_bool("SceneNode", field, value)?,
        "locked" => meta.locked = expect_bool("SceneNode", field, value)?,
        other => return Err(unknown_leaf("SceneNode", other)),
    }
    Ok(())
}

fn insert_sprite_anchor(entity: &mut EntityWorldMut) -> Result<(), String> {
    let anchor = parse_sprite_anchor(&(sprite_anchor_descriptor().default)())?;
    entity.insert(anchor);
    Ok(())
}

fn insert_team(entity: &mut EntityWorldMut) -> Result<(), String> {
    let team = parse_team(&(team_descriptor().default)())?;
    entity.insert(team);
    Ok(())
}

fn insert_sprite_color(entity: &mut EntityWorldMut) -> Result<(), String> {
    let color = parse_sprite_color(&(sprite_color_descriptor().default)())?;
    entity.insert(color);
    Ok(())
}

fn insert_health(entity: &mut EntityWorldMut) -> Result<(), String> {
    let health = parse_health(&(health_descriptor().default)())?;
    entity.insert(health);
    Ok(())
}

fn insert_velocity(entity: &mut EntityWorldMut) -> Result<(), String> {
    let velocity = parse_velocity(&(velocity_descriptor().default)())?;
    entity.insert(velocity);
    Ok(())
}

fn insert_world_wrap(entity: &mut EntityWorldMut) -> Result<(), String> {
    let wrap = parse_world_wrap(&(world_wrap_descriptor().default)())?;
    entity.insert(wrap);
    Ok(())
}

fn insert_swarm_profile(entity: &mut EntityWorldMut) -> Result<(), String> {
    let profile = parse_swarm_profile(&(swarm_profile_descriptor().default)())?;
    entity.insert(profile);
    Ok(())
}

fn insert_tilemap(entity: &mut EntityWorldMut) -> Result<(), String> {
    let (tilemap, _) = parse_tilemap(&(tilemap_descriptor().default)())?;
    entity.insert(tilemap);
    Ok(())
}

fn insert_tile_layer(entity: &mut EntityWorldMut) -> Result<(), String> {
    let layer = parse_tile_layer(&(tile_layer_descriptor().default)())?;
    entity.remove::<TerrainLayer>();
    entity.remove::<crate::components::TerrainCells>();
    entity.insert(layer);
    Ok(())
}

fn insert_terrain_layer(entity: &mut EntityWorldMut) -> Result<(), String> {
    let layer = parse_terrain_layer(&(terrain_layer_descriptor().default)())?;
    entity.remove::<TileLayer>();
    entity.remove::<crate::components::TileCells>();
    entity.insert(layer);
    Ok(())
}

fn insert_collider(entity: &mut EntityWorldMut) -> Result<(), String> {
    let collider = parse_collider(&(collider_descriptor().default)())?;
    entity.insert(collider);
    Ok(())
}

fn insert_sprite_texture(entity: &mut EntityWorldMut) -> Result<(), String> {
    entity.insert(SpriteTexture::default());
    // Team marks a sprite; the default keeps an added texture visible.
    if entity.get::<Team>().is_none() {
        entity.insert(Team::default());
    }
    Ok(())
}

fn insert_animator(entity: &mut EntityWorldMut) -> Result<(), String> {
    let animator = parse_animator(&(animator_descriptor().default)())?;
    entity.insert(animator);
    Ok(())
}

fn insert_tag<T: Component + Default>(entity: &mut EntityWorldMut) -> Result<(), String> {
    entity.insert(T::default());
    Ok(())
}

fn remove_sprite_anchor(entity: &mut EntityWorldMut) {
    entity.remove::<SpriteAnchor>();
}

fn remove_team(entity: &mut EntityWorldMut) {
    entity.remove::<Team>();
}

fn remove_sprite_color(entity: &mut EntityWorldMut) {
    entity.remove::<SpriteColor>();
}

fn remove_health(entity: &mut EntityWorldMut) {
    entity.remove::<Health>();
}

fn remove_velocity(entity: &mut EntityWorldMut) {
    entity.remove::<Velocity>();
}

fn remove_world_wrap(entity: &mut EntityWorldMut) {
    entity.remove::<WorldWrap>();
}

fn remove_swarm_profile(entity: &mut EntityWorldMut) {
    entity.remove::<SwarmProfile>();
}

fn remove_tilemap(entity: &mut EntityWorldMut) {
    entity.remove::<Tilemap>();
}

/// Removing a tile layer drops its dense cells with it.
fn remove_tile_layer(entity: &mut EntityWorldMut) {
    entity.remove::<TileLayer>();
    entity.remove::<crate::components::TileCells>();
}

/// Removing a terrain layer drops its dense cells with it.
fn remove_terrain_layer(entity: &mut EntityWorldMut) {
    entity.remove::<TerrainLayer>();
    entity.remove::<crate::components::TerrainCells>();
}

/// Removing a collision layer drops its dense cells with it.
fn remove_collision_layer(entity: &mut EntityWorldMut) {
    entity.remove::<CollisionLayer>();
    entity.remove::<crate::components::CollisionCells>();
}

fn remove_collider(entity: &mut EntityWorldMut) {
    entity.remove::<Collider>();
}

fn remove_sprite_texture(entity: &mut EntityWorldMut) {
    entity.remove::<SpriteTexture>();
}

/// The last frame an animator wrote stays bound: from here on the sprite
/// texture is the author's binding again.
fn remove_animator(entity: &mut EntityWorldMut) {
    entity.remove::<Animator>();
}

fn remove_tag<T: Component>(entity: &mut EntityWorldMut) {
    entity.remove::<T>();
}
