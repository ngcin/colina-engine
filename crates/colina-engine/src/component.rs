//! Component registry: stable string ids, versions, defaults and schema.
//!
//! The registry is the single source for authoring data validation and
//! Inspector generation. Unknown components and unknown fields are preserved by
//! [`crate::scene::SceneFile`], never silently dropped.

use std::collections::BTreeMap;
use std::fmt;

use serde_json::Value;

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

/// One serializable field of an engine component.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FieldSchema {
    pub name: &'static str,
    pub kind: FieldKind,
    pub required: bool,
}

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
    /// Authoring schema (field order is the Inspector order).
    pub schema: fn() -> &'static [FieldSchema],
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
        ] {
            // Builtin ids are distinct compile-time constants, so a duplicate
            // cannot happen; stay fail-soft instead of panicking on it.
            let _ = registry.register(descriptor);
        }
        registry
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
                },
                FieldSchema {
                    name: "rotation",
                    kind: FieldKind::F32,
                    required: true,
                },
                FieldSchema {
                    name: "scale",
                    kind: FieldKind::Vec2,
                    required: true,
                },
            ];
            FIELDS
        },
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
            }];
            FIELDS
        },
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
                },
                FieldSchema {
                    name: "z",
                    kind: FieldKind::I32,
                    required: true,
                },
                FieldSchema {
                    name: "y_sort",
                    kind: FieldKind::Bool,
                    required: true,
                },
            ];
            FIELDS
        },
        migrate: None,
    }
}
