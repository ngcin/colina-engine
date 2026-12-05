//! Component registry: stable string ids, versions, defaults and schema.
//!
//! The registry is the single source for authoring data validation and
//! Inspector generation. Unknown components and unknown fields are preserved by
//! [`crate::scene::SceneFile`], never silently dropped.

use std::collections::BTreeMap;
use std::fmt;

use bevy_ecs::component::Component;
use bevy_ecs::world::EntityRef;
use serde_json::Value;

use crate::components::{Health, Hitbox, Monster, Player, SpriteSize, Team, Velocity};
use crate::layers::VisibilityLayer;
use crate::ordering::RenderOrder;
use crate::scene_runtime::SceneNodeMeta;
use crate::transform::{GlobalTransform, LocalTransform};

/// Field kind used to generate schemas / inspectors and to validate values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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

/// One field value read from a live entity.
#[derive(Clone, Debug, PartialEq)]
pub enum FieldValue {
    F32(f32),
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
            Self::Bool(value) => serializer.serialize_bool(*value),
            Self::I32(value) => serializer.serialize_i32(*value),
            Self::I16(value) => serializer.serialize_i16(*value),
            Self::U8(value) => serializer.serialize_u8(*value),
            Self::String(value) => serializer.serialize_str(value),
        }
    }
}

/// Reads one component present on a live entity into leaf values (paths like
/// `"translation.x"`); an entity without the component reads `None`.
pub type ReadFn = fn(&EntityRef) -> Option<Vec<(&'static str, FieldValue)>>;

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
    /// Optional migration from an older version; `None` means no migration path.
    pub migrate: Option<MigrateFn>,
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
            sprite_size_descriptor(),
            render_order_descriptor(),
            visibility_layer_descriptor(),
            team_descriptor(),
            health_descriptor(),
            velocity_descriptor(),
            tag_descriptor("Player", read_tag::<Player>),
            tag_descriptor("Monster", read_tag::<Monster>),
            tag_descriptor("Hitbox", read_tag::<Hitbox>),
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

/// Registration / lookup / migration failures. Displayed as red text, never panics.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ComponentError {
    DuplicateId(String),
    UnknownComponent(String),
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
        migrate: None,
    }
}

fn sprite_size_descriptor() -> ComponentDescriptor {
    ComponentDescriptor {
        id: "SpriteSize",
        version: 1,
        default: || serde_json::json!({ "size": 16.0 }),
        schema: || {
            static FIELDS: &[FieldSchema] = &[FieldSchema {
                name: "size",
                kind: FieldKind::F32,
                required: true,
                read_only: false,
            }];
            FIELDS
        },
        category: ComponentCategory::Render,
        read: read_sprite_size,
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
        migrate: None,
    }
}

/// Visibility-layer slot as a plain integer; draw order stays on
/// `RenderOrder`.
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
        migrate: None,
    }
}

/// Label components carry presence only: no fields and no authoring payload.
fn tag_descriptor(id: &'static str, read: ReadFn) -> ComponentDescriptor {
    static NO_FIELDS: &[FieldSchema] = &[];
    ComponentDescriptor {
        id,
        version: 1,
        default: || Value::Null,
        schema: || NO_FIELDS,
        category: ComponentCategory::Gameplay,
        read,
        migrate: None,
    }
}

/// Scene-node metadata: editor-facing rows over [`SceneNodeMeta`].
///
/// The name comes from the file and this read surface cannot write it, so its
/// only field is read-only.
fn scene_node_descriptor() -> ComponentDescriptor {
    ComponentDescriptor {
        id: "SceneNode",
        version: 1,
        default: || serde_json::json!({}),
        schema: || {
            static FIELDS: &[FieldSchema] = &[FieldSchema {
                name: "name",
                kind: FieldKind::String,
                required: true,
                read_only: true,
            }];
            FIELDS
        },
        category: ComponentCategory::EditorMeta,
        read: read_scene_node,
        migrate: None,
    }
}

fn read_transform(entity: &EntityRef) -> Option<Vec<(&'static str, FieldValue)>> {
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

fn read_sprite_size(entity: &EntityRef) -> Option<Vec<(&'static str, FieldValue)>> {
    entity
        .get::<SpriteSize>()
        .map(|size| vec![("size", FieldValue::F32(size.0))])
}

fn read_render_order(entity: &EntityRef) -> Option<Vec<(&'static str, FieldValue)>> {
    entity.get::<RenderOrder>().map(|order| {
        vec![
            ("layer", FieldValue::I16(order.layer)),
            ("z", FieldValue::I32(order.z)),
            ("y_sort", FieldValue::Bool(order.y_sort)),
        ]
    })
}

fn read_visibility_layer(entity: &EntityRef) -> Option<Vec<(&'static str, FieldValue)>> {
    entity
        .get::<VisibilityLayer>()
        .map(|layer| vec![("value", FieldValue::U8(layer.0))])
}

fn read_team(entity: &EntityRef) -> Option<Vec<(&'static str, FieldValue)>> {
    entity
        .get::<Team>()
        .map(|team| vec![("value", FieldValue::U8(team.0))])
}

fn read_health(entity: &EntityRef) -> Option<Vec<(&'static str, FieldValue)>> {
    entity.get::<Health>().map(|health| {
        vec![
            ("current", FieldValue::F32(health.0)),
            ("max", FieldValue::F32(health.1)),
        ]
    })
}

fn read_velocity(entity: &EntityRef) -> Option<Vec<(&'static str, FieldValue)>> {
    entity.get::<Velocity>().map(|velocity| {
        vec![
            ("value.x", FieldValue::F32(velocity.0.x)),
            ("value.y", FieldValue::F32(velocity.0.y)),
        ]
    })
}

/// A present label reads an empty field list; an absent one reads `None`.
fn read_tag<T: Component>(entity: &EntityRef) -> Option<Vec<(&'static str, FieldValue)>> {
    entity.get::<T>().map(|_| Vec::new())
}

/// Scene-node rows read their display name; a generated entity reads `None`.
fn read_scene_node(entity: &EntityRef) -> Option<Vec<(&'static str, FieldValue)>> {
    entity
        .get::<SceneNodeMeta>()
        .map(|meta| vec![("name", FieldValue::String(meta.name.clone()))])
}
