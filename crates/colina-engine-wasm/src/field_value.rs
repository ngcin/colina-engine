//! JS-side values -> writable field leaves.
//!
//! The wasm host cannot be exercised by native tests, so the decision table
//! (which input shapes each writable field kind accepts) lives here, free of
//! `JsValue`: the host only reduces a `JsValue` to a [`LeafInput`] and calls
//! [`to_field_value`]. Every rejection carries the English text the host
//! returns as red text; nothing here panics.

use colina_engine::component::{FieldKind, FieldValue};
use colina_engine::components::UserValue;

/// A host value reduced to the shapes one field write can carry. Everything
/// else keeps a short label so the rejection can name what arrived.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum LeafInput {
    Number(f64),
    Bool(bool),
    String(String),
    Other(&'static str),
}

/// Convert one leaf input to the registry value of `kind`, or explain why it
/// cannot be written.
///
/// `Vec2` has no whole-field leaf form (a vector field writes one axis at a
/// time and the registry reports that leaf as `F32`), so every input is
/// rejected for it. Integers must be numbers, integral and inside the kind's
/// inclusive range; booleans and strings never coerce from another shape.
pub(crate) fn to_field_value(kind: FieldKind, input: LeafInput) -> Result<FieldValue, String> {
    match kind {
        FieldKind::F32 => {
            let value = expect_number(kind, &input)?;
            // The registry stores an f32; a finite f64 that overflows it would
            // silently turn into an infinity on write.
            let narrowed = value as f32;
            if !narrowed.is_finite() {
                return Err(format!(
                    "field kind \"f32\" value {} is out of f32 range",
                    number_text(value)
                ));
            }
            Ok(FieldValue::F32(narrowed))
        }
        FieldKind::I32 => Ok(FieldValue::I32(expect_integer(kind, &input)? as i32)),
        FieldKind::I16 => Ok(FieldValue::I16(expect_integer(kind, &input)? as i16)),
        FieldKind::U8 => Ok(FieldValue::U8(expect_integer(kind, &input)? as u8)),
        FieldKind::Bool => match input {
            LeafInput::Bool(value) => Ok(FieldValue::Bool(value)),
            other => Err(format!(
                "field kind \"bool\" expects a boolean, got {}",
                describe(&other)
            )),
        },
        FieldKind::String => match input {
            LeafInput::String(value) => Ok(FieldValue::String(value)),
            other => Err(format!(
                "field kind \"string\" expects a string, got {}",
                describe(&other)
            )),
        },
        FieldKind::Vec2 => Err(
            "field kind \"vec2\" has no writable leaf: write one axis (\"<name>.x\" / \"<name>.y\")"
                .to_owned(),
        ),
    }
}

/// Convert one host input to a user-component value. The JS shape picks the
/// kind: a number (finite), a boolean or a string. The name, string-length and
/// count bounds are the engine data plane's, applied when the write lands.
pub(crate) fn to_user_value(input: LeafInput) -> Result<UserValue, String> {
    match input {
        LeafInput::Number(value) if value.is_finite() => Ok(UserValue::Number(value)),
        LeafInput::Number(value) => Err(format!(
            "a user field number must be finite, got {}",
            number_text(value)
        )),
        LeafInput::Bool(value) => Ok(UserValue::Bool(value)),
        LeafInput::String(value) => Ok(UserValue::String(value.into_boxed_str())),
        LeafInput::Other(label) => Err(format!(
            "a user field takes a finite number, a boolean or a string, got {label}"
        )),
    }
}

/// The number behind `input`, rejecting non-finite values and other shapes.
fn expect_number(kind: FieldKind, input: &LeafInput) -> Result<f64, String> {
    match input {
        LeafInput::Number(value) if value.is_finite() => Ok(*value),
        LeafInput::Number(value) => Err(format!(
            "field kind \"{}\" expects a finite number, got {}",
            kind.as_str(),
            number_text(*value)
        )),
        other => Err(format!(
            "field kind \"{}\" expects a number, got {}",
            kind.as_str(),
            describe(other)
        )),
    }
}

/// The number behind `input` as an integral value inside the kind's range.
fn expect_integer(kind: FieldKind, input: &LeafInput) -> Result<f64, String> {
    let value = expect_number(kind, input)?;
    let (min, max) = kind
        .range()
        .ok_or_else(|| format!("field kind \"{}\" has no integer range", kind.as_str()))?;
    if value.fract() != 0.0 || value < min || value > max {
        return Err(format!(
            "field kind \"{}\" expects an integer in {min}..={max}, got {}",
            kind.as_str(),
            number_text(value)
        ));
    }
    Ok(value)
}

/// Compact number text for rejection messages: the default formatter would
/// print a magnitude like 1e300 as hundreds of digits.
fn number_text(value: f64) -> String {
    if value.abs() >= 1e15 {
        format!("{value:e}")
    } else {
        format!("{value}")
    }
}

/// Human-readable shape of an input, for rejection text.
fn describe(input: &LeafInput) -> String {
    match input {
        LeafInput::Number(value) => format!("number {}", number_text(*value)),
        LeafInput::Bool(value) => format!("boolean {value}"),
        LeafInput::String(_) => "a string".to_owned(),
        LeafInput::Other(label) => (*label).to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One table row: an input shape and either the value it must produce or
    /// a fragment of the rejection text it must carry.
    struct Row {
        kind: FieldKind,
        input: LeafInput,
        expected: Result<FieldValue, &'static str>,
    }

    fn check(rows: &[Row]) {
        for row in rows {
            let got = to_field_value(row.kind, row.input.clone());
            match &row.expected {
                Ok(expected) => assert_eq!(
                    got.as_ref(),
                    Ok(expected),
                    "{} {} should be accepted",
                    row.kind.as_str(),
                    describe(&row.input)
                ),
                Err(fragment) => {
                    let message = got.expect_err("the value must be rejected");
                    assert!(
                        message.contains(fragment),
                        "{} {}: rejection {message:?} should contain {fragment:?}",
                        row.kind.as_str(),
                        describe(&row.input)
                    );
                }
            }
        }
    }

    #[test]
    fn every_writable_kind_accepts_its_value_shape() {
        check(&[
            Row {
                kind: FieldKind::F32,
                input: LeafInput::Number(1.5),
                expected: Ok(FieldValue::F32(1.5)),
            },
            Row {
                kind: FieldKind::F32,
                input: LeafInput::Number(f64::from(f32::MAX)),
                expected: Ok(FieldValue::F32(f32::MAX)),
            },
            Row {
                kind: FieldKind::I32,
                input: LeafInput::Number(i32::MIN as f64),
                expected: Ok(FieldValue::I32(i32::MIN)),
            },
            Row {
                kind: FieldKind::I32,
                input: LeafInput::Number(i32::MAX as f64),
                expected: Ok(FieldValue::I32(i32::MAX)),
            },
            Row {
                kind: FieldKind::I16,
                input: LeafInput::Number(i16::MIN as f64),
                expected: Ok(FieldValue::I16(i16::MIN)),
            },
            Row {
                kind: FieldKind::I16,
                input: LeafInput::Number(i16::MAX as f64),
                expected: Ok(FieldValue::I16(i16::MAX)),
            },
            Row {
                kind: FieldKind::U8,
                input: LeafInput::Number(0.0),
                expected: Ok(FieldValue::U8(0)),
            },
            Row {
                kind: FieldKind::U8,
                input: LeafInput::Number(255.0),
                expected: Ok(FieldValue::U8(255)),
            },
            Row {
                kind: FieldKind::Bool,
                input: LeafInput::Bool(true),
                expected: Ok(FieldValue::Bool(true)),
            },
            Row {
                kind: FieldKind::Bool,
                input: LeafInput::Bool(false),
                expected: Ok(FieldValue::Bool(false)),
            },
            Row {
                kind: FieldKind::String,
                input: LeafInput::String(String::new()),
                expected: Ok(FieldValue::String(String::new())),
            },
            Row {
                kind: FieldKind::String,
                input: LeafInput::String("text".to_owned()),
                expected: Ok(FieldValue::String("text".to_owned())),
            },
        ]);
    }

    #[test]
    fn every_field_kind_rejects_other_value_shapes() {
        check(&[
            // Non-finite values and f64 values that cannot narrow to f32.
            Row {
                kind: FieldKind::F32,
                input: LeafInput::Number(f64::NAN),
                expected: Err("finite number"),
            },
            Row {
                kind: FieldKind::F32,
                input: LeafInput::Number(f64::INFINITY),
                expected: Err("finite number"),
            },
            Row {
                kind: FieldKind::F32,
                input: LeafInput::Number(f64::from(f32::MAX) * 2.0),
                expected: Err("out of f32 range"),
            },
            Row {
                kind: FieldKind::F32,
                input: LeafInput::Bool(true),
                expected: Err("expects a number"),
            },
            Row {
                kind: FieldKind::F32,
                input: LeafInput::Other("null"),
                expected: Err("got null"),
            },
            // Integral, in-range numbers only, on both ends.
            Row {
                kind: FieldKind::I32,
                input: LeafInput::Number(1.5),
                expected: Err("expects an integer"),
            },
            Row {
                kind: FieldKind::I32,
                input: LeafInput::Number(2147483648.0),
                expected: Err("expects an integer"),
            },
            Row {
                kind: FieldKind::I32,
                input: LeafInput::Number(-2147483649.0),
                expected: Err("expects an integer"),
            },
            Row {
                kind: FieldKind::I32,
                input: LeafInput::String("7".to_owned()),
                expected: Err("expects a number"),
            },
            Row {
                kind: FieldKind::I16,
                input: LeafInput::Number(32768.0),
                expected: Err("expects an integer"),
            },
            Row {
                kind: FieldKind::I16,
                input: LeafInput::Number(-32769.0),
                expected: Err("expects an integer"),
            },
            Row {
                kind: FieldKind::U8,
                input: LeafInput::Number(256.0),
                expected: Err("expects an integer"),
            },
            Row {
                kind: FieldKind::U8,
                input: LeafInput::Number(-1.0),
                expected: Err("expects an integer"),
            },
            Row {
                kind: FieldKind::U8,
                input: LeafInput::Number(1.5),
                expected: Err("expects an integer"),
            },
            // No truthy coercion and no string parsing.
            Row {
                kind: FieldKind::Bool,
                input: LeafInput::Number(1.0),
                expected: Err("expects a boolean"),
            },
            Row {
                kind: FieldKind::Bool,
                input: LeafInput::String("true".to_owned()),
                expected: Err("expects a boolean"),
            },
            Row {
                kind: FieldKind::Bool,
                input: LeafInput::Other("null"),
                expected: Err("got null"),
            },
            Row {
                kind: FieldKind::String,
                input: LeafInput::Number(1.0),
                expected: Err("expects a string"),
            },
            Row {
                kind: FieldKind::String,
                input: LeafInput::Bool(false),
                expected: Err("expects a string"),
            },
            // Vec2 has no whole-field leaf form; an axis write is reported as F32.
            Row {
                kind: FieldKind::Vec2,
                input: LeafInput::Number(1.0),
                expected: Err("no writable leaf"),
            },
            Row {
                kind: FieldKind::Vec2,
                input: LeafInput::String("1,2".to_owned()),
                expected: Err("no writable leaf"),
            },
        ]);
    }

    #[test]
    fn user_values_take_the_input_kind_and_reject_the_rest() {
        assert_eq!(
            to_user_value(LeafInput::Number(0.1)),
            Ok(UserValue::Number(0.1)),
            "a user number keeps its f64 precision"
        );
        assert_eq!(
            to_user_value(LeafInput::Bool(true)),
            Ok(UserValue::Bool(true))
        );
        assert_eq!(
            to_user_value(LeafInput::String("run".to_owned())),
            Ok(UserValue::String("run".into()))
        );
        for (input, fragment) in [
            (LeafInput::Number(f64::NAN), "must be finite"),
            (LeafInput::Number(f64::INFINITY), "must be finite"),
            (LeafInput::Other("null"), "got null"),
            (LeafInput::Other("an array"), "got an array"),
        ] {
            let message = to_user_value(input).expect_err("the input must be rejected");
            assert!(
                message.contains(fragment),
                "rejection {message:?} should contain {fragment:?}"
            );
        }
    }
}
