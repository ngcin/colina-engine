//! Declarative script state: named fields the engine stores, hashes and copies.
//!
//! A project script declares a flat shape at the top level
//! (`engine.state.declare({ gold: 0, level: 0 })`); the engine owns the values,
//! so they can enter the simulation digest, survive a hot reload and travel
//! into a play-session snapshot. P1 keeps one global table per world; the same
//! field/value pair is the building block per-entity user components will
//! reuse later.
//!
//! Number semantics (P1): a value is a finite `f64`, exactly what JavaScript
//! calls a number. Integers up to 2^53 are exact; larger values keep f64
//! precision. `-0` is stored as `+0`. Non-finite values are rejected at the
//! write boundary, so a value never becomes a NaN/Infinity in the digest;
//! fixed-point and unbounded integers are a later milestone.

use std::collections::BTreeMap;
use std::fmt;

use bevy_ecs::prelude::Resource;
use serde::Serialize;

use crate::state_hash::{StateDigest, StateHasher};

/// Domain tag of [`ScriptState::digest`]; the world digest uses
/// [`crate::state_hash::STATE_HASH_FORMAT`] instead, so the two can never be
/// confused with each other.
pub const SCRIPT_STATE_FORMAT: u64 = 1;

/// Declared fields kept at most. A shape is a game's vocabulary, not a store:
/// two hundred fifty-six named values give a full slice room to spare.
pub const MAX_FIELDS: usize = 256;
/// Longest field name, in bytes.
pub const MAX_NAME_BYTES: usize = 64;
/// Longest string value, in bytes.
pub const MAX_STRING_BYTES: usize = 1024;
/// Longest declaration JSON accepted from a script, in bytes.
pub const MAX_DECLARE_BYTES: usize = 256 * 1024;

/// The type of one declared field, named the way JavaScript names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StateKind {
    Number,
    Bool,
    String,
}

impl StateKind {
    /// Stable id used by errors and the host report (`typeof` names).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Number => "number",
            Self::Bool => "boolean",
            Self::String => "string",
        }
    }

    /// Stable digest tag; never renumber an existing kind.
    pub(crate) fn tag(self) -> u8 {
        match self {
            Self::Number => 1,
            Self::Bool => 2,
            Self::String => 3,
        }
    }
}

/// One declared value. Serializes as the bare JSON payload, so the host report
/// can embed it without a conversion table.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(untagged)]
pub enum StateValue {
    Number(f64),
    Bool(bool),
    String(String),
}

impl StateValue {
    pub fn kind(&self) -> StateKind {
        match self {
            Self::Number(_) => StateKind::Number,
            Self::Bool(_) => StateKind::Bool,
            Self::String(_) => StateKind::String,
        }
    }

    /// `-0` has the same game meaning as `+0`; storing one form keeps the
    /// digest and a later save from splitting on a sign bit no script reads.
    fn canonical(self) -> Self {
        match self {
            Self::Number(0.0) => Self::Number(0.0),
            other => other,
        }
    }
}

/// One field: its declared type and current value.
#[derive(Clone, Debug, PartialEq)]
pub struct StateField {
    pub kind: StateKind,
    pub value: StateValue,
}

/// Why a declaration or write was refused. Every message is user-facing text:
/// the binding throws it into the script, the host logs it, nothing panics.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StateError {
    TooManyFields {
        count: usize,
    },
    EmptyName,
    NameTooLong {
        name: String,
        bytes: usize,
    },
    StringTooLong {
        name: String,
        bytes: usize,
    },
    NotFinite {
        name: String,
    },
    KindMismatch {
        name: String,
        declared: StateKind,
        found: StateKind,
    },
    DuplicateField {
        name: String,
    },
    UnknownField {
        name: String,
    },
    BadDeclaration {
        detail: String,
    },
}

impl fmt::Display for StateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooManyFields { count } => write!(
                f,
                "engine.state.declare: {count} fields (limit {MAX_FIELDS})"
            ),
            Self::EmptyName => f.write_str("engine.state.declare: a field name must not be empty"),
            Self::NameTooLong { name, bytes } => write!(
                f,
                "engine.state.declare: field name '{name}' is {bytes} bytes (limit {MAX_NAME_BYTES})"
            ),
            Self::StringTooLong { name, bytes } => write!(
                f,
                "engine.state: '{name}' is {bytes} bytes (limit {MAX_STRING_BYTES})"
            ),
            Self::NotFinite { name } => write!(
                f,
                "engine.state: '{name}' must be a finite number (NaN and Infinity are not state)"
            ),
            Self::KindMismatch {
                name,
                declared,
                found,
            } => write!(
                f,
                "engine.state: '{name}' is declared as {}, not {}",
                declared.as_str(),
                found.as_str()
            ),
            Self::DuplicateField { name } => {
                write!(f, "engine.state: '{name}' is declared twice")
            }
            Self::UnknownField { name } => {
                write!(f, "engine.state: '{name}' is not a declared field")
            }
            Self::BadDeclaration { detail } => {
                write!(f, "engine.state.declare: {detail}")
            }
        }
    }
}

impl std::error::Error for StateError {}

/// The world's declared script state. Ordered by name so the digest and the
/// host report never depend on declaration order.
#[derive(Resource, Clone, Debug, Default, PartialEq)]
pub struct ScriptState {
    fields: BTreeMap<String, StateField>,
}

impl ScriptState {
    pub fn len(&self) -> usize {
        self.fields.len()
    }

    pub fn is_empty(&self) -> bool {
        self.fields.is_empty()
    }

    /// Declared fields in name order.
    pub fn fields(&self) -> impl Iterator<Item = (&str, &StateField)> {
        self.fields
            .iter()
            .map(|(name, field)| (name.as_str(), field))
    }

    pub fn get(&self, name: &str) -> Option<&StateField> {
        self.fields.get(name)
    }

    /// Read one value; an undeclared name is an error, never a default.
    pub fn read(&self, name: &str) -> Result<&StateValue, StateError> {
        self.fields
            .get(name)
            .map(|field| &field.value)
            .ok_or_else(|| StateError::UnknownField {
                name: name.to_owned(),
            })
    }

    /// Replace the schema in one step. A field that survives with the same
    /// kind keeps its current value; a new field takes its default; a removed
    /// field is dropped. A kind change refuses the whole declaration and
    /// leaves the previous schema and values untouched.
    pub fn declare(&mut self, declarations: Vec<(String, StateValue)>) -> Result<(), StateError> {
        if declarations.len() > MAX_FIELDS {
            return Err(StateError::TooManyFields {
                count: declarations.len(),
            });
        }
        let mut next = BTreeMap::new();
        for (name, default) in declarations {
            validate_name(&name)?;
            validate_value(&name, &default)?;
            let field = match self.fields.get(&name) {
                Some(existing) if existing.kind == default.kind() => StateField {
                    kind: existing.kind,
                    value: existing.value.clone(),
                },
                Some(existing) => {
                    return Err(StateError::KindMismatch {
                        name,
                        declared: existing.kind,
                        found: default.kind(),
                    })
                }
                None => StateField {
                    kind: default.kind(),
                    value: default.canonical(),
                },
            };
            next.insert(name, field);
        }
        self.fields = next;
        Ok(())
    }

    /// Add or define fields without dropping the rest of the schema. An
    /// existing field of the same kind keeps its current value; a new field
    /// takes its default; a field already declared with another kind refuses
    /// the whole extension. Fields not named here stay as they are, and the
    /// merged table is bounded by [`MAX_FIELDS`]. A refused extension leaves
    /// the previous table untouched.
    pub fn extend(&mut self, declarations: Vec<(String, StateValue)>) -> Result<(), StateError> {
        let mut next = self.fields.clone();
        for (name, default) in declarations {
            validate_name(&name)?;
            validate_value(&name, &default)?;
            match next.get(&name) {
                Some(existing) if existing.kind == default.kind() => {}
                Some(existing) => {
                    return Err(StateError::KindMismatch {
                        name,
                        declared: existing.kind,
                        found: default.kind(),
                    })
                }
                None => {
                    next.insert(
                        name,
                        StateField {
                            kind: default.kind(),
                            value: default.canonical(),
                        },
                    );
                }
            }
        }
        if next.len() > MAX_FIELDS {
            return Err(StateError::TooManyFields { count: next.len() });
        }
        self.fields = next;
        Ok(())
    }

    /// Parse the declaration object the script shim stringified, then apply it
    /// through [`declare`](Self::declare). This is external script input: a
    /// malformed or oversized document is a readable error, never a panic.
    pub fn declare_from_json(&mut self, json: &str) -> Result<(), StateError> {
        let declarations = parse_declarations_json(json)?;
        self.declare(declarations)
    }

    /// Parse an extension object with the same bounds as
    /// [`declare_from_json`](Self::declare_from_json), then apply it through
    /// [`extend`](Self::extend).
    pub fn extend_from_json(&mut self, json: &str) -> Result<(), StateError> {
        let declarations = parse_declarations_json(json)?;
        self.extend(declarations)
    }

    /// Build a state table from a decoded save.
    ///
    /// The save body is external data: every name and value goes through the
    /// same bounds as a script write, duplicate names are refused, and `-0`
    /// is canonicalized. The caller has already checked that the wire kind
    /// matches the value; this function derives the kind from the value.
    pub(crate) fn restore(fields: Vec<(String, StateValue)>) -> Result<Self, StateError> {
        if fields.len() > MAX_FIELDS {
            return Err(StateError::TooManyFields {
                count: fields.len(),
            });
        }
        let mut next = BTreeMap::new();
        for (name, value) in fields {
            validate_name(&name)?;
            validate_value(&name, &value)?;
            if next.contains_key(&name) {
                return Err(StateError::DuplicateField { name });
            }
            let value = value.canonical();
            next.insert(
                name,
                StateField {
                    kind: value.kind(),
                    value,
                },
            );
        }
        Ok(Self { fields: next })
    }

    /// Write one field. The kind must match the declaration; numbers are
    /// finite and `-0` becomes `+0`; strings are bounded on every write.
    pub fn write(&mut self, name: &str, value: StateValue) -> Result<(), StateError> {
        let field = self
            .fields
            .get_mut(name)
            .ok_or_else(|| StateError::UnknownField {
                name: name.to_owned(),
            })?;
        if field.kind != value.kind() {
            return Err(StateError::KindMismatch {
                name: name.to_owned(),
                declared: field.kind,
                found: value.kind(),
            });
        }
        validate_value(name, &value)?;
        field.value = value.canonical();
        Ok(())
    }

    /// Digest of the schema and values alone, independent of the world.
    pub fn digest(&self) -> StateDigest {
        let mut hasher = StateHasher::new();
        hasher.write_u64(SCRIPT_STATE_FORMAT);
        self.hash_into(&mut hasher);
        hasher.finish()
    }

    /// The same walk [`digest`](Self::digest) performs, folded into a caller's
    /// hasher (the world digest writes it in its head).
    pub(crate) fn hash_into(&self, hasher: &mut StateHasher) {
        hasher.write_usize(self.fields.len());
        for (name, field) in &self.fields {
            hasher.write_str(name);
            hasher.write_u8(field.kind.tag());
            match &field.value {
                StateValue::Number(value) => hasher.write_f64(*value),
                StateValue::Bool(flag) => hasher.write_u8(u8::from(*flag)),
                StateValue::String(text) => hasher.write_str(text),
            }
        }
    }
}

fn parse_declarations_json(json: &str) -> Result<Vec<(String, StateValue)>, StateError> {
    if json.len() > MAX_DECLARE_BYTES {
        return Err(StateError::BadDeclaration {
            detail: format!(
                "the declaration is {} bytes (limit {MAX_DECLARE_BYTES})",
                json.len()
            ),
        });
    }
    let value: serde_json::Value =
        serde_json::from_str(json).map_err(|error| StateError::BadDeclaration {
            detail: format!("the declaration is not valid JSON: {error}"),
        })?;
    let object = value
        .as_object()
        .ok_or_else(|| StateError::BadDeclaration {
            detail: "the declaration must be a JSON object of field defaults".to_owned(),
        })?;
    let mut declarations = Vec::with_capacity(object.len());
    for (name, default) in object {
        let value = match default {
            serde_json::Value::Number(number) => {
                let number = number.as_f64().ok_or_else(|| StateError::BadDeclaration {
                    detail: format!("field '{name}' is not a finite number"),
                })?;
                StateValue::Number(number)
            }
            serde_json::Value::Bool(flag) => StateValue::Bool(*flag),
            serde_json::Value::String(text) => StateValue::String(text.clone()),
            other => {
                let detail = format!(
                    "field '{name}' defaults to {}; use a finite number, a boolean or a string",
                    json_kind(other)
                );
                return Err(StateError::BadDeclaration { detail });
            }
        };
        declarations.push((name.clone(), value));
    }
    Ok(declarations)
}

fn validate_name(name: &str) -> Result<(), StateError> {
    if name.is_empty() {
        return Err(StateError::EmptyName);
    }
    if name.len() > MAX_NAME_BYTES {
        return Err(StateError::NameTooLong {
            name: name.to_owned(),
            bytes: name.len(),
        });
    }
    Ok(())
}

fn validate_value(name: &str, value: &StateValue) -> Result<(), StateError> {
    match value {
        StateValue::Number(number) if !number.is_finite() => Err(StateError::NotFinite {
            name: name.to_owned(),
        }),
        StateValue::String(text) if text.len() > MAX_STRING_BYTES => {
            Err(StateError::StringTooLong {
                name: name.to_owned(),
                bytes: text.len(),
            })
        }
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

#[cfg(test)]
mod tests {
    use super::*;

    fn number(value: f64) -> StateValue {
        StateValue::Number(value)
    }

    fn declare(state: &mut ScriptState, pairs: &[(&str, StateValue)]) -> Result<(), StateError> {
        state.declare(
            pairs
                .iter()
                .map(|(name, value)| ((*name).to_owned(), value.clone()))
                .collect(),
        )
    }

    #[test]
    fn a_surviving_field_keeps_its_value() {
        let mut state = ScriptState::default();
        declare(
            &mut state,
            &[
                ("gold", number(7.0)),
                ("level", number(2.0)),
                ("title", StateValue::String("run".into())),
            ],
        )
        .expect("first declaration");
        state.write("gold", number(42.0)).expect("write");

        declare(
            &mut state,
            &[
                ("gold", number(0.0)),
                ("title", StateValue::String("default".into())),
                ("auto", StateValue::Bool(false)),
            ],
        )
        .expect("schema keeps gold and title, drops level, adds auto");

        assert_eq!(state.read("gold"), Ok(&number(42.0)));
        assert_eq!(state.read("title"), Ok(&StateValue::String("run".into())));
        assert_eq!(state.read("auto"), Ok(&StateValue::Bool(false)));
        assert_eq!(state.get("level"), None);
        assert_eq!(state.len(), 3);
    }

    #[test]
    fn a_kind_change_is_refused_atomically() {
        let mut state = ScriptState::default();
        declare(&mut state, &[("gold", number(3.0))]).expect("first declaration");
        let err = declare(&mut state, &[("gold", StateValue::String("3".into()))])
            .expect_err("a kind change must be refused");
        assert!(matches!(err, StateError::KindMismatch { .. }), "{err}");
        assert_eq!(state.read("gold"), Ok(&number(3.0)));
    }

    #[test]
    fn limits_refuse_without_touching_the_schema() {
        let mut state = ScriptState::default();
        declare(&mut state, &[("gold", number(1.0))]).expect("first declaration");

        let many: Vec<(String, StateValue)> = (0..=MAX_FIELDS)
            .map(|i| (format!("f{i}"), number(0.0)))
            .collect();
        assert!(matches!(
            state.declare(many),
            Err(StateError::TooManyFields { .. })
        ));
        assert_eq!(state.len(), 1, "a refused declaration changes nothing");

        assert!(state
            .write("gold", number(f64::NAN))
            .expect_err("NaN is not state")
            .to_string()
            .contains("finite"));
        assert!(state
            .write("gold", number(f64::INFINITY))
            .expect_err("Infinity is not state")
            .to_string()
            .contains("finite"));
        assert_eq!(state.read("gold"), Ok(&number(1.0)));

        let long = "x".repeat(MAX_STRING_BYTES + 1);
        declare(&mut state, &[("text", StateValue::String(String::new()))]).expect("string field");
        assert!(matches!(
            state.write("text", StateValue::String(long.clone())),
            Err(StateError::StringTooLong { .. })
        ));
        let err = declare(&mut state, &[("text", StateValue::String(long))])
            .expect_err("the default is bounded too");
        assert!(matches!(err, StateError::StringTooLong { .. }), "{err}");
    }

    #[test]
    fn a_declaration_from_json_is_fail_soft() {
        let mut state = ScriptState::default();
        assert!(state.declare_from_json("{\"gold\": 1}").is_ok());
        for bad in [
            "not json",
            "[1,2]",
            "{\"gold\": null}",
            "{\"gold\": [1]}",
            "{\"gold\": {\"n\":1}}",
            "{\"\": 1}",
            "{\"x\": 1e999}",
        ] {
            assert!(
                state.declare_from_json(bad).is_err(),
                "{bad:?} must be refused"
            );
        }
        assert_eq!(state.read("gold"), Ok(&number(1.0)));

        let oversized = format!("{{\"x\": \"{}\"}}", "y".repeat(MAX_DECLARE_BYTES));
        assert!(matches!(
            state.declare_from_json(&oversized),
            Err(StateError::BadDeclaration { .. })
        ));
    }

    #[test]
    fn the_digest_covers_schema_order_and_values() {
        let mut first = ScriptState::default();
        declare(
            &mut first,
            &[
                ("gold", number(3.0)),
                ("title", StateValue::String("run".into())),
            ],
        )
        .unwrap();
        let mut second = ScriptState::default();
        declare(
            &mut second,
            &[
                ("title", StateValue::String("run".into())),
                ("gold", number(3.0)),
            ],
        )
        .unwrap();
        assert_eq!(
            first.digest(),
            second.digest(),
            "declaration order is not state"
        );

        second.write("gold", number(4.0)).unwrap();
        assert_ne!(first.digest(), second.digest(), "a value change moves it");
        second.write("gold", number(3.0)).unwrap();
        assert_eq!(first.digest(), second.digest());
        second
            .write("title", StateValue::String("other".into()))
            .unwrap();
        assert_ne!(first.digest(), second.digest(), "a string change moves it");
    }

    #[test]
    fn restore_validates_a_decoded_table() {
        let state = ScriptState::restore(vec![
            ("gold".to_owned(), number(-0.0)),
            ("muted".to_owned(), StateValue::Bool(true)),
            ("title".to_owned(), StateValue::String("run".into())),
        ])
        .expect("a valid table restores");
        assert_eq!(state.len(), 3);
        assert_eq!(state.read("gold"), Ok(&number(0.0)), "-0 is canonicalized");
        assert_eq!(state.read("muted"), Ok(&StateValue::Bool(true)));

        assert!(matches!(
            ScriptState::restore(vec![
                ("gold".to_owned(), number(1.0)),
                ("gold".to_owned(), number(2.0)),
            ]),
            Err(StateError::DuplicateField { .. })
        ));
        assert!(matches!(
            ScriptState::restore(vec![("x".repeat(MAX_NAME_BYTES + 1), number(1.0))]),
            Err(StateError::NameTooLong { .. })
        ));
        assert!(matches!(
            ScriptState::restore(vec![(
                "text".to_owned(),
                StateValue::String("x".repeat(MAX_STRING_BYTES + 1))
            )]),
            Err(StateError::StringTooLong { .. })
        ));
        assert!(matches!(
            ScriptState::restore(vec![("gold".to_owned(), number(f64::INFINITY))]),
            Err(StateError::NotFinite { .. })
        ));
        let many = (0..=MAX_FIELDS)
            .map(|index| (format!("f{index}"), number(0.0)))
            .collect();
        assert!(matches!(
            ScriptState::restore(many),
            Err(StateError::TooManyFields { .. })
        ));
    }

    #[test]
    fn negative_zero_is_stored_as_positive_zero() {
        let mut state = ScriptState::default();
        declare(&mut state, &[("gold", number(-0.0))]).unwrap();
        assert_eq!(state.read("gold"), Ok(&number(0.0)));
        assert!(
            !matches!(state.read("gold"), Ok(StateValue::Number(value)) if value.is_sign_negative()),
            "-0 must not survive"
        );
        state.write("gold", number(-0.0)).unwrap();
        assert!(
            !matches!(state.read("gold"), Ok(StateValue::Number(value)) if value.is_sign_negative())
        );
    }

    #[test]
    fn extend_keeps_current_values_and_keeps_unmentioned_fields() {
        let mut state = ScriptState::default();
        declare(
            &mut state,
            &[
                ("gold", number(1.0)),
                ("title", StateValue::String("run".into())),
            ],
        )
        .unwrap();
        state.write("gold", number(9.0)).unwrap();

        state
            .extend(vec![
                ("gold".to_owned(), number(0.0)),
                ("title".to_owned(), StateValue::String("default".into())),
                ("fresh".to_owned(), StateValue::Bool(false)),
                ("count".to_owned(), number(3.0)),
            ])
            .expect("an extension keeps values and adds defaults");
        assert_eq!(state.read("gold"), Ok(&number(9.0)));
        assert_eq!(state.read("title"), Ok(&StateValue::String("run".into())));
        assert_eq!(state.read("fresh"), Ok(&StateValue::Bool(false)));
        assert_eq!(state.read("count"), Ok(&number(3.0)));
        assert_eq!(state.len(), 4);

        state
            .extend(vec![("extra".to_owned(), number(1.0))])
            .expect("a later extension leaves earlier fields alone");
        assert_eq!(state.read("gold"), Ok(&number(9.0)));
        assert_eq!(state.read("fresh"), Ok(&StateValue::Bool(false)));
        assert_eq!(state.read("extra"), Ok(&number(1.0)));
        assert_eq!(state.len(), 5);
    }

    #[test]
    fn a_kind_change_on_extend_is_refused_atomically() {
        let mut state = ScriptState::default();
        declare(&mut state, &[("gold", number(4.0))]).unwrap();
        let before = state.clone();
        let err = state
            .extend(vec![
                ("fresh".to_owned(), StateValue::Bool(true)),
                ("gold".to_owned(), StateValue::String("4".into())),
            ])
            .expect_err("a kind change must be refused");
        assert!(matches!(err, StateError::KindMismatch { .. }), "{err}");
        assert_eq!(
            state, before,
            "a refused extension leaves the table untouched"
        );
        assert_eq!(state.get("fresh"), None);
        assert_eq!(state.read("gold"), Ok(&number(4.0)));
    }

    #[test]
    fn an_extension_over_the_limit_is_refused_atomically() {
        let mut state = ScriptState::default();
        let first: Vec<(String, StateValue)> = (0..MAX_FIELDS - 1)
            .map(|index| (format!("f{index}"), number(0.0)))
            .collect();
        state.declare(first).expect("the first fields fit");
        let before = state.clone();
        let err = state
            .extend(vec![
                ("newA".to_owned(), number(0.0)),
                ("newB".to_owned(), number(0.0)),
            ])
            .expect_err("the merged table exceeds the limit");
        assert!(matches!(err, StateError::TooManyFields { .. }), "{err}");
        assert_eq!(state, before, "a refused extension changes nothing");

        state
            .extend(vec![("last".to_owned(), number(0.0))])
            .expect("the last slot fits");
        assert_eq!(state.len(), MAX_FIELDS);
        state
            .extend(vec![
                ("last".to_owned(), number(5.0)),
                ("f0".to_owned(), number(1.0)),
            ])
            .expect("extending existing fields at the limit fits");
        assert_eq!(state.len(), MAX_FIELDS);
        assert!(matches!(
            state.extend(vec![("overflow".to_owned(), number(0.0))]),
            Err(StateError::TooManyFields { .. })
        ));
        assert_eq!(state.len(), MAX_FIELDS);
        assert_eq!(state.read("last"), Ok(&number(0.0)));
    }

    #[test]
    fn declare_then_extend_accumulates_fifty_one_fields() {
        let mut state = ScriptState::default();
        let declared: Vec<(String, StateValue)> = (0..31)
            .map(|index| (format!("d{index}"), number(index as f64)))
            .collect();
        state.declare(declared).expect("thirty-one fields fit");
        let extended: Vec<(String, StateValue)> = (0..20)
            .map(|index| (format!("e{index}"), number(0.0)))
            .collect();
        state.extend(extended).expect("twenty more fields fit");
        assert_eq!(state.len(), 51);
        for index in 0..31 {
            assert_eq!(state.read(&format!("d{index}")), Ok(&number(index as f64)));
        }
        for index in 0..20 {
            assert_eq!(state.read(&format!("e{index}")), Ok(&number(0.0)));
        }
    }

    #[test]
    fn the_field_bound_accepts_the_limit_and_refuses_one_more() {
        let mut state = ScriptState::default();
        let limit: Vec<(String, StateValue)> = (0..MAX_FIELDS)
            .map(|index| (format!("f{index}"), number(0.0)))
            .collect();
        state.declare(limit).expect("the limit itself declares");
        assert_eq!(state.len(), MAX_FIELDS);

        let over: Vec<(String, StateValue)> = (0..=MAX_FIELDS)
            .map(|index| (format!("g{index}"), number(0.0)))
            .collect();
        assert!(matches!(
            state.declare(over),
            Err(StateError::TooManyFields { .. })
        ));
        assert_eq!(
            state.len(),
            MAX_FIELDS,
            "a refused declaration changes nothing"
        );

        let restored = ScriptState::restore(
            (0..MAX_FIELDS)
                .map(|index| (format!("r{index}"), number(0.0)))
                .collect(),
        )
        .expect("the limit restores");
        assert_eq!(restored.len(), MAX_FIELDS);
        let too_many = ScriptState::restore(
            (0..=MAX_FIELDS)
                .map(|index| (format!("r{index}"), number(0.0)))
                .collect(),
        );
        assert!(matches!(too_many, Err(StateError::TooManyFields { .. })));
    }

    #[test]
    fn an_extension_from_json_shares_the_declaration_bounds() {
        let mut state = ScriptState::default();
        declare(&mut state, &[("gold", number(5.0))]).unwrap();
        state
            .extend_from_json(r#"{"gold": 0, "title": "run"}"#)
            .expect("a compatible object extends");
        assert_eq!(state.read("gold"), Ok(&number(5.0)));
        assert_eq!(state.read("title"), Ok(&StateValue::String("run".into())));
        for bad in ["not json", "[1]", r#"{"gold": "5"}"#, r#"{"x": 1e999}"#] {
            assert!(
                state.extend_from_json(bad).is_err(),
                "{bad:?} must be refused"
            );
        }
        let oversized = format!("{{\"x\": \"{}\"}}", "y".repeat(MAX_DECLARE_BYTES));
        assert!(matches!(
            state.extend_from_json(&oversized),
            Err(StateError::BadDeclaration { .. })
        ));
        assert_eq!(state.read("gold"), Ok(&number(5.0)));
        assert_eq!(state.read("title"), Ok(&StateValue::String("run".into())));
    }
}
