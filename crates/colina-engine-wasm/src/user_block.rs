//! User-component block editing for the wasm host.
//!
//! The wasm32 host cannot be exercised by native tests, so the block JSON
//! parsing and world mutation live here, free of `JsValue` and wasm modules:
//! the host only resolves the handle and calls these functions. Every refusal
//! is English text and leaves the world untouched.

use std::collections::BTreeMap;

use colina_engine::components::{UserFields, UserValue};
use colina_engine::identity::EntityHandle;
use colina_engine::pick::resolve_handle;
use colina_engine::{
    EditError, EngineWorld, MAX_ENTITY_SCHEMAS, MAX_USER_FIELDS, MAX_USER_NAME_BYTES,
    MAX_USER_STRING_BYTES,
};

/// Validate one user schema or field name against the engine data plane's
/// bounds. English error text; no mutation.
fn checked_user_name(name: &str, what: &str) -> Result<(), String> {
    if name.is_empty() {
        return Err(format!("a user {what} name must not be empty"));
    }
    if name.len() > MAX_USER_NAME_BYTES {
        return Err(format!(
            "a user {what} name is {} bytes (limit {MAX_USER_NAME_BYTES})",
            name.len()
        ));
    }
    Ok(())
}

/// Parse one user block JSON text (`field -> number | boolean | string`) into
/// the component's stored map. The block is external data: every name, count
/// and value is checked before anything is written, so a refused block leaves
/// the world untouched. `-0` is stored as `+0`, matching the engine data plane.
fn parse_user_block(schema: &str, json: &str) -> Result<BTreeMap<Box<str>, UserValue>, String> {
    checked_user_name(schema, "schema")?;
    let value: serde_json::Value = serde_json::from_str(json)
        .map_err(|error| format!("user block '{schema}' is not valid JSON: {error}"))?;
    let object = value
        .as_object()
        .ok_or_else(|| format!("user block '{schema}' must be a JSON object of fields"))?;
    if object.len() > MAX_USER_FIELDS {
        return Err(format!(
            "user block '{schema}' has {} fields (limit {MAX_USER_FIELDS})",
            object.len()
        ));
    }
    let mut fields = BTreeMap::new();
    for (field, value) in object {
        checked_user_name(field, "field")?;
        let stored = match value {
            serde_json::Value::Number(number) => {
                let number = number
                    .as_f64()
                    .filter(|number| number.is_finite())
                    .ok_or_else(|| {
                        format!("user field '{schema}.{field}' must be a finite number")
                    })?;
                UserValue::Number(if number == 0.0 { 0.0 } else { number })
            }
            serde_json::Value::Bool(flag) => UserValue::Bool(*flag),
            serde_json::Value::String(text) => {
                if text.len() > MAX_USER_STRING_BYTES {
                    return Err(format!(
                        "user field '{schema}.{field}' is {} bytes (limit {MAX_USER_STRING_BYTES})",
                        text.len()
                    ));
                }
                UserValue::String(text.clone().into_boxed_str())
            }
            other => {
                let kind = match other {
                    serde_json::Value::Null => "null",
                    serde_json::Value::Array(_) => "an array",
                    serde_json::Value::Object(_) => "an object",
                    _ => "an unsupported value",
                };
                return Err(format!(
                    "user field '{schema}.{field}' must be a finite number, a boolean or a string, got {kind}"
                ));
            }
        };
        fields.insert(field.clone().into_boxed_str(), stored);
    }
    Ok(fields)
}

/// Replace (or create) one user-component block on the entity behind a handle.
/// The schema, block cap and field map are validated before any component is
/// inserted or changed: a refused call leaves the node exactly as it was.
pub(crate) fn set_user_block(
    engine: &mut EngineWorld,
    handle: EntityHandle,
    schema: &str,
    json: &str,
) -> Result<(), EditError> {
    let block = parse_user_block(schema, json).map_err(EditError::Write)?;
    let world = engine.world_mut();
    let entity = resolve_handle(world, handle).ok_or(EditError::NoLiveEntity(handle))?;
    let (is_new, block_count, has_component) = match world.get::<UserFields>(entity) {
        Some(fields) => (
            !fields.entries.contains_key(schema),
            fields.entries.len(),
            true,
        ),
        None => (true, 0, false),
    };
    if is_new && block_count >= MAX_ENTITY_SCHEMAS {
        return Err(EditError::Write(format!(
            "entity \"{}\" already has {MAX_ENTITY_SCHEMAS} user schemas",
            handle.to_text()
        )));
    }
    if !has_component {
        world.entity_mut(entity).insert(UserFields::default());
    }
    let mut fields = world
        .get_mut::<UserFields>(entity)
        .expect("the component was just inserted");
    fields.entries.insert(schema.into(), block);
    Ok(())
}

/// Remove one user-component block from the entity behind a handle; a missing
/// entity or block is an English error and changes nothing. Removing the last
/// block removes the `UserFields` component with it.
pub(crate) fn remove_user_block(
    engine: &mut EngineWorld,
    handle: EntityHandle,
    schema: &str,
) -> Result<(), EditError> {
    checked_user_name(schema, "schema").map_err(EditError::Write)?;
    let world = engine.world_mut();
    let entity = resolve_handle(world, handle).ok_or(EditError::NoLiveEntity(handle))?;
    let empty = {
        let mut fields = world.get_mut::<UserFields>(entity).ok_or_else(|| {
            EditError::Write(format!(
                "entity \"{}\" has no user schema \"{schema}\"",
                handle.to_text()
            ))
        })?;
        if fields.entries.remove(schema).is_none() {
            return Err(EditError::Write(format!(
                "entity \"{}\" has no user schema \"{schema}\"",
                handle.to_text()
            )));
        }
        fields.entries.is_empty()
    };
    if empty {
        world.entity_mut(entity).remove::<UserFields>();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use colina_engine::identity::EntityId;

    fn spawn(engine: &mut EngineWorld) -> (bevy_ecs::entity::Entity, EntityHandle) {
        let entity = engine.spawn_monster(1.0, 2.0);
        (entity, EntityHandle::Runtime(EntityId::from_entity(entity)))
    }

    #[test]
    fn ninth_block_is_refused_without_changing_the_node() {
        let mut engine = EngineWorld::new();
        let (_, handle) = spawn(&mut engine);
        for index in 0..MAX_ENTITY_SCHEMAS {
            set_user_block(&mut engine, handle, &format!("s{index}"), "{\"n\":1}")
                .expect("the eighth block fits");
        }
        let before = engine.user_fields(handle).expect("live").entries.clone();
        let error = set_user_block(&mut engine, handle, "overflow", "{\"n\":1}")
            .expect_err("the ninth block is refused");
        assert!(
            error.to_string().contains("already has 8 user schemas"),
            "{error}"
        );
        assert_eq!(
            engine.user_fields(handle).expect("live").entries,
            before,
            "a refused ninth block changes nothing"
        );
    }

    #[test]
    fn a_refused_block_leaves_a_component_free_node_component_free() {
        let mut engine = EngineWorld::new();
        let (entity, handle) = spawn(&mut engine);
        assert!(set_user_block(&mut engine, handle, "kit", "{not json").is_err());
        assert!(engine.world().get::<UserFields>(entity).is_none());
        assert!(remove_user_block(&mut engine, handle, "kit").is_err());
        assert!(engine.world().get::<UserFields>(entity).is_none());
    }
}
