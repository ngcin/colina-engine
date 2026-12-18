//! Per-entity user components: script-declared schemas and their values.
//!
//! A script declares named schemas at its top level
//! (`engine.user.declare("hero", { score: 0 })`), attaches a schema to one
//! entity (`engine.user.attach(id, "hero")`) and reads or writes its fields by
//! name. Values are a data component ([`UserFields`]) and the declarations are
//! a world resource ([`UserSchemas`]): the schema table is script state, never
//! saved, and is rebuilt by the top-level declarations when a play session
//! resumes. The component itself is simulation state: it enters the digest,
//! a play snapshot and a save.
//!
//! The declaration gate is deliberately narrower than the data component. A
//! value whose stored kind differs from the declaration is not readable
//! (`get` answers `null`) and a write of the wrong kind is refused; the bytes
//! stay in place, because data outlives a declaration. A schema the script no
//! longer declares is dropped from the table, but the attached values survive
//! as lazy data and become readable again when the schema is re-declared.

use std::collections::BTreeMap;

use bevy_ecs::prelude::*;
use serde_json::Value;

use crate::components::{UserFields, UserValue};
use crate::identity::{EntityHandle, OrderSerial};
use crate::pick::resolve_handle;
use crate::script::script_entity;
use crate::script_state::StateKind;
use crate::world::EngineWorld;

/// Schemas the declaration table holds at most.
pub const MAX_USER_SCHEMAS: usize = 128;
/// Fields one schema declares at most; each block keeps its own limit.
pub const MAX_USER_FIELDS: usize = 64;
/// Schemas one entity may carry at most.
pub const MAX_ENTITY_SCHEMAS: usize = 8;
/// Longest schema or field name, in bytes.
pub const MAX_USER_NAME_BYTES: usize = 64;
/// Longest string value, in bytes; the same bound as `ScriptState`.
pub const MAX_USER_STRING_BYTES: usize = 1024;
/// Longest declaration JSON accepted from a script, in bytes.
pub const MAX_USER_DECLARE_BYTES: usize = 256 * 1024;

/// One entity's user-component values: schema -> field -> value. Byte order is
/// canonical, so the digest, the save and a host report never depend on
/// attachment order.
pub(crate) type UserFieldEntries = BTreeMap<Box<str>, BTreeMap<Box<str>, UserValue>>;

/// One field of a declared schema: its kind and the default an attach fills.
#[derive(Clone, Debug, PartialEq)]
pub struct UserFieldSchema {
    pub kind: StateKind,
    pub default: UserValue,
}

/// One script-declared schema: field name -> kind and default. Ordered by
/// name, so the digest and the host report never depend on declaration order.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct UserSchema {
    pub fields: BTreeMap<Box<str>, UserFieldSchema>,
}

impl UserSchema {
    /// The values a fresh attach starts from (the declared defaults).
    fn defaults(&self) -> BTreeMap<Box<str>, UserValue> {
        self.fields
            .iter()
            .map(|(name, field)| (name.clone(), field.default.clone()))
            .collect()
    }
}

/// The world's declared user schemas. The only source is a script's top-level
/// `declare`; the table is never saved.
#[derive(Resource, Clone, Debug, Default, PartialEq)]
pub struct UserSchemas {
    pub schemas: BTreeMap<Box<str>, UserSchema>,
}

impl UserSchemas {
    pub fn get(&self, name: &str) -> Option<&UserSchema> {
        self.schemas.get(name)
    }

    /// Register or replace one schema. The named schema's field table is
    /// replaced in one step, mirroring [`ScriptState::declare`]:
    ///
    /// - the same field set with the same kinds is idempotent (the stored
    ///   schema, defaults included, is left as it is);
    /// - a field that survives with another kind refuses the whole
    ///   declaration and leaves the previous schema untouched;
    /// - a field set that changed is replaced as a whole (dropped fields
    ///   leave the schema; entity values are not touched).
    ///
    /// [`ScriptState::declare`]: crate::script_state::ScriptState::declare
    pub fn declare(
        &mut self,
        name: &str,
        declarations: Vec<(Box<str>, UserValue)>,
    ) -> Result<(), String> {
        validate_user_name(name)?;
        if declarations.len() > MAX_USER_FIELDS {
            return Err(format!(
                "schema '{name}' declares {} fields (limit {MAX_USER_FIELDS})",
                declarations.len()
            ));
        }
        let mut fields = BTreeMap::new();
        for (field, default) in declarations {
            validate_user_name(&field)?;
            validate_user_value(&field, &default)?;
            if fields.contains_key(&field) {
                return Err(format!("schema '{name}' declares field '{field}' twice"));
            }
            let kind = default.kind();
            fields.insert(
                field,
                UserFieldSchema {
                    kind,
                    default: default.canonical(),
                },
            );
        }
        match self.schemas.get(name) {
            Some(existing) => {
                for (field, next) in &fields {
                    if let Some(previous) = existing.fields.get(field) {
                        if previous.kind != next.kind {
                            return Err(format!(
                                "schema '{name}' field '{field}' is declared as {}, not {}",
                                previous.kind.as_str(),
                                next.kind.as_str()
                            ));
                        }
                    }
                }
                if existing.fields.len() == fields.len() && existing.fields.keys().eq(fields.keys())
                {
                    return Ok(());
                }
                self.schemas.insert(name.into(), UserSchema { fields });
                Ok(())
            }
            None => {
                if self.schemas.len() >= MAX_USER_SCHEMAS {
                    return Err(format!(
                        "the user schema table is full ({MAX_USER_SCHEMAS} schemas)"
                    ));
                }
                self.schemas.insert(name.into(), UserSchema { fields });
                Ok(())
            }
        }
    }
}

fn validate_user_name(name: &str) -> Result<(), String> {
    if name.is_empty() {
        return Err("a user schema or field name must not be empty".to_owned());
    }
    if name.len() > MAX_USER_NAME_BYTES {
        return Err(format!(
            "a user schema or field name is {} bytes (limit {MAX_USER_NAME_BYTES})",
            name.len()
        ));
    }
    Ok(())
}

fn validate_user_value(field: &str, value: &UserValue) -> Result<(), String> {
    match value {
        UserValue::Number(number) if !number.is_finite() => Err(format!(
            "'{field}' must be a finite number (NaN and Infinity are not user values)"
        )),
        UserValue::String(text) if text.len() > MAX_USER_STRING_BYTES => Err(format!(
            "'{field}' is {} bytes (limit {MAX_USER_STRING_BYTES})",
            text.len()
        )),
        _ => Ok(()),
    }
}

fn json_kind(value: &serde_json::Value) -> &'static str {
    match value {
        serde_json::Value::Null => "null",
        serde_json::Value::Bool(_) => "a boolean",
        serde_json::Value::Number(_) => "a number",
        serde_json::Value::String(_) => "a string",
        serde_json::Value::Array(_) => "an array",
        serde_json::Value::Object(_) => "an object",
    }
}

/// JSON form of one stored user value. Validated paths never store a
/// non-finite number; one handed in outside them writes `null` instead of
/// panicking.
fn user_value_to_json(value: &UserValue) -> Value {
    match value {
        UserValue::Number(number) if number.is_finite() => Value::from(*number),
        UserValue::Number(_) => Value::Null,
        UserValue::Bool(flag) => Value::from(*flag),
        UserValue::String(text) => Value::from(text.to_string()),
    }
}

/// The entity a script id names, or the English reason it is not usable.
fn live_entity(world: &World, id: i64) -> Result<Entity, String> {
    let entity = script_entity(id).ok_or_else(|| format!("{id} is not an entity id"))?;
    if world.get_entity(entity).is_err() {
        return Err(format!("{id} is not a live entity"));
    }
    Ok(entity)
}

/// Parse one scene-file `"UserFields"` block: `schema -> field -> value`.
///
/// The block is external data: one bad field refuses the whole block with
/// English text (the scene loader degrades it to an empty map plus a warning).
/// A JSON number is stored as f64, a string must stay inside the string bound
/// and every name inside the name bound; `-0` becomes `+0`, so a loaded value
/// has the same form a script write produces.
pub(crate) fn parse_user_fields_block(value: &Value) -> Result<UserFieldEntries, String> {
    let schemas = value.as_object().ok_or_else(|| {
        format!(
            "\"UserFields\" must be an object of schemas, got {}",
            json_kind(value)
        )
    })?;
    if schemas.len() > MAX_ENTITY_SCHEMAS {
        return Err(format!(
            "\"UserFields\" carries {} schemas (limit {MAX_ENTITY_SCHEMAS})",
            schemas.len()
        ));
    }
    let mut entries = BTreeMap::new();
    for (schema, fields) in schemas {
        validate_user_name(schema).map_err(|error| format!("schema \"{schema}\": {error}"))?;
        let fields = fields.as_object().ok_or_else(|| {
            format!(
                "schema \"{schema}\" must be an object of fields, got {}",
                json_kind(fields)
            )
        })?;
        if fields.len() > MAX_USER_FIELDS {
            return Err(format!(
                "schema \"{schema}\" carries {} fields (limit {MAX_USER_FIELDS})",
                fields.len()
            ));
        }
        let mut values = BTreeMap::new();
        for (field, raw) in fields {
            validate_user_name(field)
                .map_err(|error| format!("field \"{schema}.{field}\": {error}"))?;
            let value = match raw {
                Value::Number(number) => {
                    let number = number
                        .as_f64()
                        .ok_or_else(|| format!("field \"{schema}.{field}\" is not a number"))?;
                    UserValue::Number(number)
                }
                Value::Bool(flag) => UserValue::Bool(*flag),
                Value::String(text) => UserValue::String(text.as_str().into()),
                other => {
                    return Err(format!(
                    "field \"{schema}.{field}\" is {}; use a finite number, a boolean or a string",
                    json_kind(other)
                ))
                }
            };
            validate_user_value(field, &value)
                .map_err(|error| format!("schema \"{schema}\": {error}"))?;
            values.insert(field.as_str().into(), value.canonical());
        }
        entries.insert(schema.as_str().into(), values);
    }
    Ok(entries)
}

impl EngineWorld {
    /// `engine.user.declare`: parse one schema's default object and install it
    /// through [`UserSchemas::declare`]. The declaration text is external
    /// script input: malformed or oversized text is a readable error, never a
    /// panic, and a refused declaration changes nothing.
    pub fn set_user_schema(&mut self, name: &str, defaults: &str) -> Result<(), String> {
        validate_user_name(name)?;
        if defaults.len() > MAX_USER_DECLARE_BYTES {
            return Err(format!(
                "the declaration is {} bytes (limit {MAX_USER_DECLARE_BYTES})",
                defaults.len()
            ));
        }
        let value: serde_json::Value = serde_json::from_str(defaults)
            .map_err(|error| format!("the declaration is not valid JSON: {error}"))?;
        let object = value
            .as_object()
            .ok_or_else(|| "the declaration must be a JSON object of field defaults".to_owned())?;
        let mut declarations = Vec::with_capacity(object.len());
        for (field, default) in object {
            let value = match default {
                serde_json::Value::Number(number) => {
                    let number = number
                        .as_f64()
                        .ok_or_else(|| format!("field '{field}' is not a finite number"))?;
                    UserValue::Number(number)
                }
                serde_json::Value::Bool(flag) => UserValue::Bool(*flag),
                serde_json::Value::String(text) => UserValue::String(text.as_str().into()),
                other => {
                    return Err(format!(
                    "field '{field}' defaults to {}; use a finite number, a boolean or a string",
                    json_kind(other)
                ))
                }
            };
            declarations.push((field.as_str().into(), value));
        }
        let mut schemas = self
            .world_mut()
            .get_resource_mut::<UserSchemas>()
            .ok_or_else(|| "the world has no user schema table".to_owned())?;
        schemas.declare(name, declarations)
    }

    /// `engine.user.attach`: attach one declared schema to a live entity.
    ///
    /// A new attachment starts from the declared defaults; an entity that
    /// already carries the schema keeps its values unless `values` names
    /// fields to overwrite. A refused attach (unknown field, wrong kind, an
    /// invalid value or a ninth schema) changes nothing.
    pub fn user_attach(
        &mut self,
        id: i64,
        name: &str,
        values: Option<&[(Box<str>, UserValue)]>,
    ) -> Result<(), String> {
        let entity = live_entity(self.world(), id)?;
        let schema = {
            let schemas = self
                .world()
                .get_resource::<UserSchemas>()
                .ok_or_else(|| "the world has no user schema table".to_owned())?;
            schemas
                .get(name)
                .cloned()
                .ok_or_else(|| format!("schema '{name}' is not declared"))?
        };
        if let Some(values) = values {
            for (field, value) in values {
                let declared = schema
                    .fields
                    .get(&**field)
                    .ok_or_else(|| format!("schema '{name}' declares no field '{field}'"))?;
                if declared.kind != value.kind() {
                    return Err(format!(
                        "'{field}' is declared as {}, not {}",
                        declared.kind.as_str(),
                        value.kind().as_str()
                    ));
                }
                validate_user_value(field, value)?;
            }
        }
        let defaults = schema.defaults();
        let world = self.world_mut();
        if world.get::<UserFields>(entity).is_none() {
            world.entity_mut(entity).insert(UserFields::default());
        }
        let mut fields = world
            .get_mut::<UserFields>(entity)
            .expect("the component was just inserted");
        if !fields.entries.contains_key(name) {
            if fields.entries.len() >= MAX_ENTITY_SCHEMAS {
                return Err(format!(
                    "entity {id} already has {MAX_ENTITY_SCHEMAS} user schemas"
                ));
            }
            fields.entries.insert(name.into(), defaults);
        }
        if let Some(values) = values {
            let entry = fields.entries.get_mut(name).expect("the entry exists");
            for (field, value) in values {
                entry.insert(field.clone(), value.clone().canonical());
            }
        }
        Ok(())
    }

    /// `engine.user.detach`: remove one schema from a live entity. An entity
    /// without that schema is a no-op; removing the last one removes the
    /// component, so the digest returns to what a world without it hashes.
    pub fn user_detach(&mut self, id: i64, name: &str) -> Result<(), String> {
        let entity = live_entity(self.world(), id)?;
        let world = self.world_mut();
        let empty = {
            let Some(mut fields) = world.get_mut::<UserFields>(entity) else {
                return Ok(());
            };
            fields.entries.remove(name);
            fields.entries.is_empty()
        };
        if empty {
            world.entity_mut(entity).remove::<UserFields>();
        }
        Ok(())
    }

    /// `engine.user.has`: whether the live entity carries one schema. Data
    /// question, not a declaration question: an undeclared schema whose values
    /// survived still answers `true`. An unknown id answers `false`.
    pub fn user_has(&self, id: i64, name: &str) -> bool {
        script_entity(id)
            .filter(|entity| self.world().get_entity(*entity).is_ok())
            .and_then(|entity| self.world().get::<UserFields>(entity))
            .is_some_and(|fields| fields.entries.contains_key(name))
    }

    /// `engine.user.raw`: one schema block of a live entity as a JSON object
    /// of its stored fields. This is the data plane: no declaration is
    /// consulted, so a value loaded from a scene or kept after its declaration
    /// was dropped stays visible. `None` when the id names no live entity or
    /// the entity carries no such block.
    pub fn user_raw(&self, id: i64, schema: &str) -> Option<String> {
        let world = self.world();
        let entity = script_entity(id)?;
        if world.get_entity(entity).is_err() {
            return None;
        }
        let block = world.get::<UserFields>(entity)?.entries.get(schema)?;
        let mut object = serde_json::Map::new();
        for (field, value) in block {
            object.insert(field.to_string(), user_value_to_json(value));
        }
        serde_json::to_string(&Value::Object(object)).ok()
    }

    /// `engine.user.find`: script entity ids of live entities carrying
    /// `schema` with `field` equal to `value`, ordered by `(OrderSerial,
    /// entity bits)` ascending; an entity without an `OrderSerial` sorts last.
    /// Values compare as stored.
    pub fn user_find(&self, schema: &str, field: &str, value: &UserValue) -> Vec<i64> {
        let world = self.world();
        let Some(query) = QueryState::<(Entity, &UserFields, Option<&OrderSerial>)>::try_new(world)
        else {
            return Vec::new();
        };
        let mut matches: Vec<(u64, u64)> = query
            .iter_manual(world)
            .filter_map(|(entity, fields, serial)| {
                if fields.entries.get(schema)?.get(field)? != value {
                    return None;
                }
                Some((serial.map_or(u64::MAX, |serial| serial.0), entity.to_bits()))
            })
            .collect();
        matches.sort_unstable();
        matches.into_iter().map(|(_, bits)| bits as i64).collect()
    }

    /// `engine.user.get`: one declared field of a live entity. Anything that
    /// cannot be read — a dead entity, an undeclared schema, an undeclared
    /// field, or a stored value of another kind — answers `None`.
    pub fn user_get(&self, id: i64, name: &str, field: &str) -> Option<UserValue> {
        let world = self.world();
        let entity = script_entity(id)?;
        if world.get_entity(entity).is_err() {
            return None;
        }
        let declared = world
            .get_resource::<UserSchemas>()?
            .get(name)?
            .fields
            .get(field)?;
        let stored = world
            .get::<UserFields>(entity)?
            .entries
            .get(name)?
            .get(field)?;
        (stored.kind() == declared.kind).then(|| stored.clone().canonical())
    }

    /// `engine.user.set`: write one declared field of a live entity. The value
    /// must match the declared kind, be finite (for a number) and stay inside
    /// the string bound; a refused write changes nothing.
    pub fn user_set(
        &mut self,
        id: i64,
        name: &str,
        field: &str,
        value: UserValue,
    ) -> Result<(), String> {
        let entity = live_entity(self.world(), id)?;
        let declared_kind = {
            let schemas = self
                .world()
                .get_resource::<UserSchemas>()
                .ok_or_else(|| "the world has no user schema table".to_owned())?;
            let schema = schemas
                .get(name)
                .ok_or_else(|| format!("schema '{name}' is not declared"))?;
            schema
                .fields
                .get(field)
                .ok_or_else(|| format!("schema '{name}' declares no field '{field}'"))?
                .kind
        };
        if declared_kind != value.kind() {
            return Err(format!(
                "'{field}' is declared as {}, not {}",
                declared_kind.as_str(),
                value.kind().as_str()
            ));
        }
        validate_user_value(field, &value)?;
        let value = value.canonical();
        let world = self.world_mut();
        let mut fields = world
            .get_mut::<UserFields>(entity)
            .ok_or_else(|| format!("entity {id} has no schema '{name}'"))?;
        let entry = fields
            .entries
            .get_mut(name)
            .ok_or_else(|| format!("entity {id} has no schema '{name}'"))?;
        entry.insert(field.into(), value);
        Ok(())
    }

    /// Read every user schema and field attached to one live entity, with each
    /// value's kind. This is the data plane: `UserSchemas` is never consulted,
    /// so a value loaded from a scene or kept after its declaration was
    /// dropped stays visible. `None` when the handle names no live entity; a
    /// live entity without user components reads an empty component.
    pub fn user_fields(&self, handle: EntityHandle) -> Option<&UserFields> {
        static EMPTY: UserFields = UserFields {
            entries: BTreeMap::new(),
        };
        let entity = resolve_handle(self.world(), handle)?;
        Some(self.world().get::<UserFields>(entity).unwrap_or(&EMPTY))
    }

    /// Write one user leaf through the authoring host: no declaration is
    /// consulted and a missing schema entry is created. The value must be a
    /// finite number, a boolean or a string inside the name, string and count
    /// bounds; a refused write changes nothing.
    pub fn set_user_field(
        &mut self,
        handle: EntityHandle,
        schema: &str,
        field: &str,
        value: UserValue,
    ) -> Result<(), String> {
        validate_user_name(schema)?;
        validate_user_name(field)?;
        validate_user_value(field, &value)?;
        let value = value.canonical();
        let entity = resolve_handle(self.world(), handle)
            .ok_or_else(|| format!("no live entity for handle \"{}\"", handle.to_text()))?;
        let world = self.world_mut();
        if world.get::<UserFields>(entity).is_none() {
            world.entity_mut(entity).insert(UserFields::default());
        }
        let mut fields = world
            .get_mut::<UserFields>(entity)
            .expect("the component was just inserted");
        let entry = match fields.entries.get_mut(schema) {
            Some(entry) => entry,
            None => {
                if fields.entries.len() >= MAX_ENTITY_SCHEMAS {
                    return Err(format!(
                        "entity \"{}\" already has {MAX_ENTITY_SCHEMAS} user schemas",
                        handle.to_text()
                    ));
                }
                fields.entries.insert(schema.into(), BTreeMap::new());
                fields
                    .entries
                    .get_mut(schema)
                    .expect("the entry was just inserted")
            }
        };
        if !entry.contains_key(field) && entry.len() >= MAX_USER_FIELDS {
            return Err(format!(
                "schema '{schema}' already has {MAX_USER_FIELDS} fields"
            ));
        }
        entry.insert(field.into(), value);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::EngineWorld;
    use bevy_ecs::entity::Entity;

    fn number(value: f64) -> UserValue {
        UserValue::Number(value)
    }

    fn text(value: &str) -> UserValue {
        UserValue::String(value.into())
    }

    fn values(pairs: &[(&str, UserValue)]) -> Vec<(Box<str>, UserValue)> {
        pairs
            .iter()
            .map(|(name, value)| ((*name).into(), value.clone()))
            .collect()
    }

    fn declared(name: &str, json: &str) -> EngineWorld {
        let mut world = EngineWorld::new();
        world
            .set_user_schema(name, json)
            .expect("the schema declares");
        world
    }

    fn spawn(world: &mut EngineWorld) -> (Entity, i64) {
        let entity = world.spawn_monster(1.0, 2.0);
        (entity, entity.to_bits() as i64)
    }

    #[test]
    fn declare_is_idempotent_and_replaces_one_schema_wholesale() {
        let mut world = EngineWorld::new();
        let (entity, id) = spawn(&mut world);
        world
            .set_user_schema("hero", r#"{"score": 0, "hp": 10}"#)
            .expect("hero declares");
        world.user_attach(id, "hero", None).expect("hero attaches");
        world
            .user_set(id, "hero", "score", number(5.0))
            .expect("write");

        // Declaring another schema does not disturb the first one.
        world
            .set_user_schema("loot", r#"{"value": 10}"#)
            .expect("loot declares");
        let schemas = world.world().resource::<UserSchemas>();
        assert!(schemas.get("hero").is_some());
        assert!(schemas.get("loot").is_some());

        // The same field set and kinds is idempotent: no value is reset.
        world
            .set_user_schema("hero", r#"{"score": 0, "hp": 10}"#)
            .expect("the same declaration is a no-op");
        assert_eq!(world.user_get(id, "hero", "score"), Some(number(5.0)));

        // A changed field set is replaced as a whole; a dropped field leaves
        // the schema but its data stays in the component as lazy data.
        world
            .set_user_schema("hero", r#"{"score": 0, "name": "x"}"#)
            .expect("the field set is replaced");
        assert_eq!(world.user_get(id, "hero", "hp"), None);
        let stored = world
            .world()
            .get::<UserFields>(entity)
            .expect("the component stays");
        assert_eq!(stored.entries["hero"]["hp"], number(10.0));

        // A schema deleted from the table leaves the entity's values in
        // place; re-declaring it makes them readable again.
        world.world_mut().insert_resource(UserSchemas::default());
        assert_eq!(world.user_get(id, "hero", "score"), None);
        assert!(world.user_has(id, "hero"), "the data survives the schema");
        world
            .set_user_schema("hero", r#"{"score": 0}"#)
            .expect("hero declares again");
        assert_eq!(world.user_get(id, "hero", "score"), Some(number(5.0)));
    }

    #[test]
    fn a_kind_change_is_refused_atomically() {
        let mut world = declared("hero", r#"{"score": 0, "hp": 10}"#);
        let (_, id) = spawn(&mut world);
        world.user_attach(id, "hero", None).expect("hero attaches");
        world
            .user_set(id, "hero", "score", number(3.0))
            .expect("write");

        let error = world
            .set_user_schema("hero", r#"{"score": "zero", "fresh": 1}"#)
            .expect_err("a kind change refuses the whole declaration");
        assert!(error.contains("declared as number, not string"), "{error}");

        let schema = world
            .world()
            .resource::<UserSchemas>()
            .get("hero")
            .expect("the previous schema stays");
        assert!(
            !schema.fields.contains_key("fresh"),
            "the refused declaration added nothing"
        );
        assert_eq!(schema.fields["score"].kind, StateKind::Number);
        assert_eq!(world.user_get(id, "hero", "score"), Some(number(3.0)));
    }

    #[test]
    fn attach_fills_defaults_keeps_values_and_merges_given_fields() {
        let mut world = declared("hero", r#"{"score": 0, "hp": 10}"#);
        let (_, id) = spawn(&mut world);
        world.user_attach(id, "hero", None).expect("hero attaches");
        assert_eq!(world.user_get(id, "hero", "score"), Some(number(0.0)));
        assert_eq!(world.user_get(id, "hero", "hp"), Some(number(10.0)));

        world
            .user_set(id, "hero", "score", number(5.0))
            .expect("write");
        world
            .user_attach(id, "hero", None)
            .expect("a second attach is idempotent");
        assert_eq!(
            world.user_get(id, "hero", "score"),
            Some(number(5.0)),
            "an attach without values keeps the current values"
        );

        let merged = values(&[("hp", number(3.0)), ("score", number(7.0))]);
        world
            .user_attach(id, "hero", Some(&merged))
            .expect("values merge");
        assert_eq!(world.user_get(id, "hero", "score"), Some(number(7.0)));
        assert_eq!(world.user_get(id, "hero", "hp"), Some(number(3.0)));

        // A new field on an already attached schema is not backfilled by an
        // attach without values; a values attach merges just the named field.
        world
            .set_user_schema("hero", r#"{"score": 0, "hp": 10, "name": "x"}"#)
            .expect("the field is added");
        world.user_attach(id, "hero", None).expect("kept as is");
        assert_eq!(world.user_get(id, "hero", "name"), None);
        let named = values(&[("name", text("run"))]);
        world
            .user_attach(id, "hero", Some(&named))
            .expect("name merges");
        assert_eq!(world.user_get(id, "hero", "name"), Some(text("run")));
        assert_eq!(world.user_get(id, "hero", "score"), Some(number(7.0)));

        // A fresh entity starts from the defaults, then takes the overrides.
        let (_, other) = spawn(&mut world);
        let override_hp = values(&[("hp", number(1.0))]);
        world
            .user_attach(other, "hero", Some(&override_hp))
            .expect("a fresh attach merges");
        assert_eq!(world.user_get(other, "hero", "score"), Some(number(0.0)));
        assert_eq!(world.user_get(other, "hero", "hp"), Some(number(1.0)));
        assert_eq!(world.user_get(other, "hero", "name"), Some(text("x")));

        // A refused merge is atomic.
        let other_entity = Entity::try_from_bits(other as u64).expect("the id names an entity");
        let before = world.world().get::<UserFields>(other_entity).cloned();
        let refused = values(&[("hp", number(2.0)), ("nope", number(1.0))]);
        assert!(world.user_attach(other, "hero", Some(&refused)).is_err());
        let after = world.world().get::<UserFields>(other_entity).cloned();
        assert_eq!(before, after, "a refused attach changed nothing");
        assert_eq!(world.user_get(other, "hero", "hp"), Some(number(1.0)));
    }

    #[test]
    fn detach_is_idempotent_and_drops_the_component_when_empty() {
        let mut world = declared("hero", r#"{"score": 0}"#);
        let (entity, id) = spawn(&mut world);
        world.user_attach(id, "hero", None).expect("hero attaches");
        assert!(world.user_has(id, "hero"));

        world.user_detach(id, "hero").expect("detach");
        assert!(!world.user_has(id, "hero"));
        assert!(
            world.world().get::<UserFields>(entity).is_none(),
            "the empty component goes away, so the digest returns to baseline"
        );
        world
            .user_detach(id, "hero")
            .expect("a second detach is a no-op");

        assert!(
            world.user_detach(0, "hero").is_err(),
            "an unknown id is an error"
        );
        world.kill(id);
        assert!(
            world.user_detach(id, "hero").is_err(),
            "a dead entity fails"
        );
    }

    #[test]
    fn get_and_set_follow_the_declaration_gate() {
        let mut world = declared("hero", r#"{"score": 0}"#);
        let (entity, id) = spawn(&mut world);

        assert_eq!(world.user_get(id, "hero", "score"), None, "no attach yet");
        assert!(world.user_set(id, "hero", "score", number(1.0)).is_err());
        world.user_attach(id, "hero", None).expect("hero attaches");

        assert_eq!(world.user_get(0, "hero", "score"), None);
        assert_eq!(world.user_get(id, "missing", "score"), None);
        assert_eq!(world.user_get(id, "hero", "missing"), None);

        // Wrong-typed data in the component is lazy, not readable; a write of
        // the declared kind repairs it.
        world
            .world_mut()
            .get_mut::<UserFields>(entity)
            .expect("the component")
            .entries
            .get_mut("hero")
            .expect("the schema")
            .insert("score".into(), text("oops"));
        assert_eq!(world.user_get(id, "hero", "score"), None);
        world
            .user_set(id, "hero", "score", number(2.0))
            .expect("write");
        assert_eq!(world.user_get(id, "hero", "score"), Some(number(2.0)));

        assert!(world
            .user_set(0, "hero", "score", number(1.0))
            .expect_err("not an entity id")
            .contains("entity id"));
        assert!(world.user_set(id, "missing", "score", number(1.0)).is_err());
        assert!(world.user_set(id, "hero", "missing", number(1.0)).is_err());
        assert!(world.user_set(id, "hero", "score", text("x")).is_err());
        assert!(world
            .user_set(id, "hero", "score", number(f64::NAN))
            .is_err());
        assert!(world
            .user_set(id, "hero", "score", number(f64::INFINITY))
            .is_err());
        assert_eq!(
            world.user_get(id, "hero", "score"),
            Some(number(2.0)),
            "a refused write changes nothing"
        );

        world.kill(id);
        assert_eq!(world.user_get(id, "hero", "score"), None);
        assert!(world.user_set(id, "hero", "score", number(1.0)).is_err());
    }

    #[test]
    fn negative_zero_is_stored_as_positive_zero() {
        let mut world = declared("cold", r#"{"score": -0.0}"#);
        let (_, id) = spawn(&mut world);
        world.user_attach(id, "cold", None).expect("attach");
        assert!(matches!(
            world.user_get(id, "cold", "score"),
            Some(UserValue::Number(value)) if !value.is_sign_negative()
        ));
        world
            .user_set(id, "cold", "score", number(-0.0))
            .expect("write");
        assert!(matches!(
            world.user_get(id, "cold", "score"),
            Some(UserValue::Number(value)) if value == 0.0 && !value.is_sign_negative()
        ));
    }

    #[test]
    fn the_declared_limits_are_enforced() {
        let mut full = EngineWorld::new();
        for index in 0..128 {
            full.set_user_schema(&format!("s{index}"), "{\"n\": 0}")
                .expect("the 128th schema fits");
        }
        assert_eq!(
            full.world().resource::<UserSchemas>().schemas.len(),
            MAX_USER_SCHEMAS
        );
        assert!(
            full.set_user_schema("s128", "{\"n\": 0}").is_err(),
            "the 129th schema is refused"
        );
        assert!(
            full.set_user_schema("s0", "{\"n\": 0}").is_ok(),
            "replacing one schema at a full table fits"
        );

        let mut world = EngineWorld::new();
        let wide = |count: usize| {
            let mut json = String::from("{");
            for index in 0..count {
                if index > 0 {
                    json.push(',');
                }
                json.push_str(&format!("\"f{index}\": 0"));
            }
            json.push('}');
            json
        };
        world
            .set_user_schema("wide", &wide(MAX_USER_FIELDS))
            .expect("the field limit itself fits");
        assert!(world
            .set_user_schema("wider", &wide(MAX_USER_FIELDS + 1))
            .is_err());

        let name = "n".repeat(MAX_USER_NAME_BYTES);
        world
            .set_user_schema(&name, "{\"f\": 0}")
            .expect("the name limit itself fits");
        assert!(world
            .set_user_schema(&"n".repeat(MAX_USER_NAME_BYTES + 1), "{}")
            .is_err());
        assert!(world.set_user_schema("", "{}").is_err());
        assert!(world
            .set_user_schema(
                "fields",
                &format!("{{\"{}\": 0}}", "f".repeat(MAX_USER_NAME_BYTES + 1))
            )
            .is_err());

        let longest = "x".repeat(MAX_USER_STRING_BYTES);
        world
            .set_user_schema("strings", &format!("{{\"ok\": \"{longest}\"}}"))
            .expect("the string limit itself fits");
        assert!(world
            .set_user_schema("longer", &format!("{{\"bad\": \"{longest}x\"}}"))
            .is_err());

        let oversized = format!("{{\"f\": \"{}\"}}", "x".repeat(MAX_USER_DECLARE_BYTES));
        assert!(world.set_user_schema("big", &oversized).is_err());
    }

    #[test]
    fn one_entity_holds_at_most_eight_schemas() {
        let mut world = EngineWorld::new();
        for index in 0..=MAX_ENTITY_SCHEMAS {
            world
                .set_user_schema(&format!("s{index}"), "{\"n\": 0}")
                .expect("the schema declares");
        }
        let (_, id) = spawn(&mut world);
        for index in 0..MAX_ENTITY_SCHEMAS {
            world
                .user_attach(id, &format!("s{index}"), None)
                .expect("the first eight attach");
        }
        assert!(
            world.user_attach(id, "s8", None).is_err(),
            "a ninth schema is refused"
        );
        world
            .user_attach(id, "s0", None)
            .expect("re-attaching a present schema is not a new one");
    }

    #[test]
    fn a_malformed_declaration_is_refused_without_touching_the_table() {
        let mut world = declared("hero", r#"{"score": 0}"#);
        for bad in [
            "not json",
            "[1,2]",
            "{\"score\": null}",
            "{\"score\": [1]}",
            "{\"score\": {}}",
            "{\"\": 1}",
            "{\"x\": 1e999}",
        ] {
            assert!(
                world.set_user_schema("other", bad).is_err(),
                "{bad:?} must be refused"
            );
            assert!(!world.user_has(0, "other"));
            assert!(
                world
                    .world()
                    .resource::<UserSchemas>()
                    .get("other")
                    .is_none(),
                "{bad:?} must add no schema"
            );
        }
        assert!(world
            .world()
            .resource::<UserSchemas>()
            .get("hero")
            .is_some());

        let mut schemas = UserSchemas::default();
        assert!(schemas
            .declare("bad", vec![("n".into(), number(f64::NAN))])
            .is_err());
        assert!(schemas.schemas.is_empty());
    }

    #[test]
    fn the_data_plane_reads_and_writes_without_a_declaration() {
        use crate::identity::EntityId;

        let mut world = EngineWorld::new();
        let entity = world.spawn_monster(1.0, 2.0);
        let handle = EntityHandle::Runtime(EntityId::from_entity(entity));
        assert!(
            world.user_fields(handle).expect("live").entries.is_empty(),
            "an entity without user components reads an empty component"
        );

        // No `set_user_schema` / `user_attach`: the inspector path creates both
        // the schema entry and the component.
        world
            .set_user_field(handle, "hero", "score", number(0.1))
            .expect("an undeclared schema and field are created");
        assert_eq!(
            world.user_fields(handle).expect("live").entries["hero"]["score"],
            number(0.1),
            "the f64 value keeps its precision"
        );
        world
            .set_user_field(handle, "hero", "name", text("run"))
            .expect("write");
        world
            .set_user_field(handle, "hero", "alive", UserValue::Bool(true))
            .expect("write");
        world
            .set_user_field(handle, "cold", "zero", number(-0.0))
            .expect("write");
        let fields = world.user_fields(handle).expect("live");
        assert!(matches!(
            fields.entries["cold"]["zero"],
            UserValue::Number(value) if value == 0.0 && !value.is_sign_negative()
        ));

        // A refused write is atomic.
        let before = world.world().get::<UserFields>(entity).cloned();
        for bad in [
            number(f64::NAN),
            number(f64::INFINITY),
            text(&"x".repeat(MAX_USER_STRING_BYTES + 1)),
        ] {
            assert!(
                world.set_user_field(handle, "hero", "score", bad).is_err(),
                "an invalid value is refused"
            );
        }
        assert!(world
            .set_user_field(
                handle,
                "hero",
                &"f".repeat(MAX_USER_NAME_BYTES + 1),
                number(1.0)
            )
            .is_err());
        assert!(world
            .set_user_field(handle, "", "score", number(1.0))
            .is_err());
        assert_eq!(
            world.world().get::<UserFields>(entity).cloned(),
            before,
            "a refused write changes nothing"
        );

        // The caps keep a scene-written component saveable.
        let capped = world.spawn_monster(3.0, 4.0);
        let capped = EntityHandle::Runtime(EntityId::from_entity(capped));
        for index in 0..MAX_ENTITY_SCHEMAS {
            world
                .set_user_field(capped, &format!("s{index}"), "n", number(1.0))
                .expect("the eighth schema fits");
        }
        assert!(world
            .set_user_field(capped, "overflow", "n", number(1.0))
            .is_err());
        for index in 1..MAX_USER_FIELDS {
            world
                .set_user_field(capped, "s0", &format!("f{index}"), number(1.0))
                .expect("the field limit itself fits");
        }
        assert!(world
            .set_user_field(capped, "s0", "overflow", number(1.0))
            .is_err());
        world
            .set_user_field(capped, "s0", "f1", number(2.0))
            .expect("overwriting a present field is not a new one");

        // Dead and unknown handles are errors, and the read answers `None`.
        assert!(world.user_fields(EntityHandle::Local(9)).is_none());
        world.kill(entity.to_bits() as i64);
        assert!(world.user_fields(handle).is_none());
        assert!(world
            .set_user_field(handle, "hero", "score", number(1.0))
            .is_err());
    }
}
