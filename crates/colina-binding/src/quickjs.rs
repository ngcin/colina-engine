//! QuickJS VM wrapper (default scripting backend).
//!
//! Rationale for QuickJS as the runtime VM: tiny wasm footprint, fast cold
//! start, full-enough ES2020 for game logic. Thick native callbacks are the
//! only bridge point; everything above it looks like plain JS.
//!
//! Fail-soft: every eval/call error is turned into a descriptive string (throw ->
//! `Error: <message>`, ported from the fail-soft prototype's `describe_exception`) — the Debug form
//! of rquickjs's native `Error::Exception` is just a bare "Exception", unreadable as red text.
//!
//! Watchdog: every entry into script code gets a step budget. QuickJS polls an
//! interrupt handler while it interprets, and past the budget the handler makes
//! it unwind with an uncatchable error, so a runaway loop costs one budget per
//! entry instead of never returning.

use std::cell::{Cell, RefCell};
use std::ptr;
use std::rc::Rc;

use colina_engine::{
    pack_save, script_digest, CollisionMeters, EngineWorld, ScriptApi, ScriptEvents, StateValue,
    SwarmProfileOverrides, SwarmProfileStats, SwarmStats, UiEdit, UserValue, MAX_SWARM_SPAWN,
};
use rquickjs::{
    allocator::{Allocator, RustAllocator},
    prelude::{Opt, Rest},
    proxy::{ProxyHandler, ProxyProperty, ProxyReceiver, ProxyTarget},
    Array, Coerced, Context, Ctx, Error as JsError, Exception, FromJs, Function, IntoJs, Object,
    Proxy, Result as JsResult, Runtime, Type, Value,
};

use crate::app::{
    valid_prefs_key, PrefValue, PrefWrite, PrefsState, SaveRequest, SaveSlotInfo, SaveState,
    MAX_PREFS_ENTRIES, MAX_PREFS_VALUE_BYTES, MAX_SAVE_LABEL_BYTES, MAX_SAVE_REQUESTS,
};
use crate::soa::positions_impl;

/// JS `Number.MAX_SAFE_INTEGER` (2^53 - 1): every integer of this magnitude
/// or less is represented exactly by f64.
const MAX_SAFE_INTEGER: f64 = 9_007_199_254_740_991.0;

/// Script-surface keys must be safe integers. Truncation, saturation and
/// modulo conversion would each alias distinct keys onto the same stream, so
/// the binding rejects everything else instead of silently picking one.
fn safe_integer_key(
    ctx: &Ctx<'_>,
    key: Value<'_>,
    interrupted: &Cell<bool>,
) -> Result<i64, JsError> {
    if let Some(number) = key.as_number() {
        if number.fract() == 0.0 && number.abs() <= MAX_SAFE_INTEGER {
            return Ok(number as i64);
        }
    }
    // JS `String(value)` form; a value whose conversion throws (symbols, …)
    // falls back to a placeholder instead of failing the guard itself. The
    // value's own context is the one it can be coerced in.
    let shown = match Coerced::<std::string::String>::from_js(key.ctx(), key.clone()) {
        Ok(shown) => shown.to_string(),
        // A conversion cut by the watchdog is an uncatchable interrupt, not a
        // failed guard: hand it back untouched so the cut propagates to the
        // entry and fuses it. Turning it into the ordinary key error would let
        // a surrounding try/catch swallow the cut and loop forever.
        Err(err) if interrupted.get() => return Err(err),
        Err(_) => "<unprintable>".to_string(),
    };
    let kind = key.type_of();
    let suffix = match kind {
        Type::Int | Type::Float => String::new(),
        // The script-facing name follows JS `typeof` ("boolean", "bigint"),
        // not the internal tag name.
        Type::Bool => " (boolean)".to_string(),
        Type::BigInt => " (bigint)".to_string(),
        other => format!(" ({other})"),
    };
    Err(Exception::throw_message(
        ctx,
        &format!(
            "engine.rand: key must be a safe integer (|key| <= 2^53 - 1), got {shown}{suffix}"
        ),
    ))
}

/// A `engine.ui` id argument as the `u32` the queue takes. The shim already
/// checks the shape; this keeps a value that reaches the native another way
/// from wrapping onto another node.
fn node_id(ctx: &Ctx<'_>, value: f64, name: &str) -> Result<u32, JsError> {
    if (0.0..=f64::from(u32::MAX)).contains(&value) && value.fract() == 0.0 {
        Ok(value as u32)
    } else {
        Err(Exception::throw_message(
            ctx,
            &format!("engine.ui: {name} must be an integer node id"),
        ))
    }
}

/// A `engine.save` slot argument as the `u32` the channel takes. The shim
/// already checks the shape; this keeps a value that reaches the native
/// another way from wrapping onto a slot outside 1..=8.
fn save_slot(ctx: &Ctx<'_>, value: f64, call: &str) -> Result<u32, JsError> {
    if value.is_finite() && value.fract() == 0.0 && (1.0..=8.0).contains(&value) {
        Ok(value as u32)
    } else {
        Err(Exception::throw_message(
            ctx,
            &format!("{call}: slot must be an integer in 1..8"),
        ))
    }
}

/// `text` as a JSON string body: quotes, backslashes, the three short
/// escapes and `\u` for the remaining control bytes. Save labels and prefs
/// text share one rule, so the natives never disagree on escaping.
fn json_escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            control if (control as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", control as u32));
            }
            other => out.push(other),
        }
    }
    out
}

/// The host-pushed slot table as the JSON text `engine.save.list()` parses.
/// Labels are script strings, so quotes and control characters are escaped
/// here; the native keeps the array shape in one place.
fn save_slots_json(slots: &[SaveSlotInfo]) -> String {
    let mut out = String::from("[");
    for (index, entry) in slots.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        out.push_str("{\"slot\":");
        out.push_str(&entry.slot.to_string());
        out.push_str(",\"label\":\"");
        out.push_str(&json_escape(&entry.label));
        out.push_str("\"}");
    }
    out.push(']');
    out
}

/// Count one save call a UI preview session refused and write its one
/// explanatory line on the first refusal only: a script that calls `store`
/// every tick must not flood the ScriptLog with the same sentence.
fn refuse_in_preview(api: &Rc<RefCell<EngineWorld>>, count: &mut u64, line: &str) {
    *count += 1;
    if *count == 1 {
        api.borrow_mut().api_log(line);
    }
}

/// One prefs value as JSON text: a boolean, a number (shortest round-trip
/// digits) or an escaped string. `_get` answers `null` for a missing key.
fn pref_value_json(value: &PrefValue) -> String {
    match value {
        PrefValue::Bool(flag) => flag.to_string(),
        PrefValue::Number(number) => number.to_string(),
        PrefValue::Text(text) => format!("\"{}\"", json_escape(text)),
    }
}

/// The union of the pending and confirmed keys, ascending, as the JSON array
/// text `engine.prefs.keys()` parses.
fn prefs_keys_json(prefs: &PrefsState) -> String {
    let mut keys: Vec<&str> = prefs
        .pending
        .iter()
        .map(|write| write.key.as_str())
        .collect();
    keys.extend(prefs.confirmed.keys().map(String::as_str));
    keys.sort_unstable();
    keys.dedup();
    let mut out = String::from("[");
    for (index, key) in keys.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        out.push('"');
        out.push_str(&json_escape(key));
        out.push('"');
    }
    out.push(']');
    out
}

/// One `engine.prefs.set` after the argument shape checks: key, value range,
/// preview, table capacity, then the write. Every refusal answers `false`
/// plus one English `engine.prefs.set:` line; a preview refusal is counted
/// and writes its line only on the first occurrence (see
/// [`refuse_in_preview`]). The accepted write replaces an existing row in
/// place in both the pending list and the host outbox.
fn prefs_set(
    api: &Rc<RefCell<EngineWorld>>,
    prefs: &mut PrefsState,
    outbox: &mut Vec<PrefWrite>,
    key: String,
    value: PrefValue,
) -> bool {
    if !valid_prefs_key(&key) {
        api.borrow_mut()
            .api_log("engine.prefs.set: key must be 1..64 bytes of [A-Za-z0-9_.-]");
        return false;
    }
    match &value {
        PrefValue::Text(text) if text.len() > MAX_PREFS_VALUE_BYTES => {
            api.borrow_mut().api_log(&format!(
                "engine.prefs.set: value is {} bytes (limit {MAX_PREFS_VALUE_BYTES})",
                text.len()
            ));
            return false;
        }
        PrefValue::Number(number) if !number.is_finite() => {
            api.borrow_mut()
                .api_log("engine.prefs.set: value must be a finite number");
            return false;
        }
        _ => {}
    }
    if prefs.ui_preview {
        refuse_in_preview(
            api,
            &mut prefs.set_refusals,
            "engine.prefs.set: refused, a UI preview session does not write prefs",
        );
        return false;
    }
    let known =
        prefs.confirmed.contains_key(&key) || prefs.pending.iter().any(|write| write.key == key);
    // A pending row that rewrites a confirmed key adds no key to the table, so
    // the live count is the confirmed keys plus the pending rows naming a key
    // the confirmed table does not hold.
    let pending_new = prefs
        .pending
        .iter()
        .filter(|write| !prefs.confirmed.contains_key(&write.key))
        .count();
    if !known && prefs.confirmed.len() + pending_new >= MAX_PREFS_ENTRIES {
        api.borrow_mut().api_log(&format!(
            "engine.prefs.set: the table is full (limit {MAX_PREFS_ENTRIES} keys)"
        ));
        return false;
    }
    let write = PrefWrite { key, value };
    match prefs
        .pending
        .iter_mut()
        .find(|queued| queued.key == write.key)
    {
        Some(queued) => queued.value = write.value.clone(),
        None => prefs.pending.push(write.clone()),
    }
    match outbox.iter_mut().find(|queued| queued.key == write.key) {
        Some(queued) => queued.value = write.value,
        None => outbox.push(write),
    }
    true
}

/// The typed readers share one error shape: a field of another kind or a
/// refused read is a script exception with the engine's text.
fn read_number(
    ctx: &Ctx<'_>,
    value: &Result<StateValue, String>,
    field: &str,
) -> Result<f64, JsError> {
    match value {
        Ok(StateValue::Number(number)) => Ok(*number),
        Ok(other) => Err(kind_error(ctx, field, other, "number")),
        Err(message) => Err(Exception::throw_message(ctx, message)),
    }
}

fn read_bool(
    ctx: &Ctx<'_>,
    value: &Result<StateValue, String>,
    field: &str,
) -> Result<bool, JsError> {
    match value {
        Ok(StateValue::Bool(flag)) => Ok(*flag),
        Ok(other) => Err(kind_error(ctx, field, other, "boolean")),
        Err(message) => Err(Exception::throw_message(ctx, message)),
    }
}

fn read_string(
    ctx: &Ctx<'_>,
    value: &Result<StateValue, String>,
    field: &str,
) -> Result<String, JsError> {
    match value {
        Ok(StateValue::String(text)) => Ok(text.clone()),
        Ok(other) => Err(kind_error(ctx, field, other, "string")),
        Err(message) => Err(Exception::throw_message(ctx, message)),
    }
}

fn kind_error(ctx: &Ctx<'_>, field: &str, value: &StateValue, expected: &str) -> JsError {
    Exception::throw_message(
        ctx,
        &format!(
            "engine.state: '{field}' is {}, not {expected}",
            value.kind().as_str()
        ),
    )
}

/// Installed before any user script. `Math.random` is the runtime entry point
/// for persistent RNG state and a time-based seed; the grep gate can only see
/// scripts checked into the repository, never scripts a game loads at runtime.
/// Banning (not silently substituting) is deliberate: a silent value would
/// need a per-tick draw ordinal, which is persistent simulation state again.
const DISABLE_MATH_RANDOM: &str = r#"Object.defineProperty(Math, "random", {
    value: function random() {
        throw new Error("Math.random() is disabled in the deterministic simulation VM; use engine.rand(domain, key)");
    },
    writable: false, enumerable: false, configurable: false
});
"#;

/// `Date` reads the host wall clock, so a script could stamp a timestamp into
/// persistent state or seed its own RNG from it; two runs would diverge. The
/// whole global is replaced by one stub: calling it (with or without `new`)
/// and `Date.now()` throw the same message. The binding is non-writable and
/// non-configurable so script code cannot put a working clock back.
const DISABLE_DATE: &str = r#"{
    const MSG = "Date is disabled in the deterministic simulation VM; use engine.tick()";
    const Disabled = function Date() { throw new Error(MSG); };
    Disabled.now = function now() { throw new Error(MSG); };
    Object.defineProperty(globalThis, "Date", {
        value: Disabled, writable: false, enumerable: false, configurable: false
    });
}
"#;

/// `engine.emit(name, payload)`: the native half receives JSON text, so the JS
/// wrapper stringifies the value here (undefined -> `null`). A value JSON
/// cannot encode (BigInt, a throwing `toJSON`, a cycle) raises a readable
/// script error; the native half checks the byte caps and returns false when
/// the host queue is full.
const EMIT_SHIM: &str = r#"{
    const nativeEmit = engine.emit;
    engine.emit = (name, payload) => {
        let json;
        if (payload === undefined) {
            json = "null";
        } else {
            try {
                json = JSON.stringify(payload);
            } catch (e) {
                throw new Error("engine.emit: payload is not JSON-serializable: " + (e && e.message !== undefined ? e.message : String(e)));
            }
            if (json === undefined) json = "null";
        }
        return nativeEmit(String(name), json);
    };
}
"#;

/// `engine.ui.*`: the public table over the natives that take JSON. The shim
/// checks the shape of every argument — a wrong one is a script error, caught
/// and counted like any other — and an add that the queue refused throws,
/// because a script needs its handle the moment it asks. `events()` takes the
/// pointer batch since the last call; an empty batch answers one frozen array
/// so a script polling every tick allocates nothing.
const UI_SHIM: &str = r#"{
    const ui = engine.ui;
    const add = ui._add, edit = ui._set, takeEvents = ui._events;
    const viewportNative = ui._viewport;
    delete ui._add;
    delete ui._set;
    delete ui._events;
    delete ui._viewport;
    const EMPTY = Object.freeze([]);
    const STYLE = 0, TEXT = 1, IMAGE = 2, REMOVE = 3;
    const id = (value, call, name) => {
        if (typeof value !== "number" || !Number.isInteger(value) || value < 0 || value > 4294967295) {
            throw new Error("engine.ui." + call + ": " + name + " must be an integer node id");
        }
        return value;
    };
    const object = (value, call, name) => {
        if (typeof value !== "object" || value === null || Array.isArray(value)) {
            throw new Error("engine.ui." + call + ": " + name + " must be an object");
        }
        return value;
    };
    const text = (value, call) => {
        if (typeof value === "string" || Array.isArray(value)) return value;
        throw new Error("engine.ui." + call + ": content must be a string or an array of spans");
    };
    const queued = (call, result) => {
        if (result === 0) throw new Error("engine.ui." + call + ": the command was refused (the queue is full, or the payload is over 4096 bytes)");
        return result;
    };
    ui.panel = (parent, style) =>
        queued("panel", add(id(parent, "panel", "parent"), JSON.stringify({ style: object(style, "panel", "style") })));
    ui.label = (parent, style, content) =>
        queued("label", add(id(parent, "label", "parent"), JSON.stringify({ style: object(style, "label", "style"), text: text(content, "label") })));
    ui.image = (parent, style, image) =>
        queued("image", add(id(parent, "image", "parent"), JSON.stringify({ style: object(style, "image", "style"), image: object(image, "image", "image") })));
    ui.patch = (node, style) => edit(STYLE, id(node, "patch", "id"), JSON.stringify(object(style, "patch", "style")));
    ui.text = (node, content) => edit(TEXT, id(node, "text", "id"), JSON.stringify(text(content, "text")));
    ui.setImage = (node, image) => edit(IMAGE, id(node, "setImage", "id"), JSON.stringify(object(image, "setImage", "image")));
    ui.remove = (node) => edit(REMOVE, id(node, "remove", "id"), null);
    ui.events = () => {
        const json = takeEvents();
        return json === "" ? EMPTY : JSON.parse(json);
    };
    ui.viewport = () => {
        const size = viewportNative();
        return { w: size[0], h: size[1] };
    };
}
"#;

/// The UI kit source, evaluated after [`UI_SHIM`] and before any project
/// script. It defines `engine.ui.button`, `engine.ui.number` and
/// `engine.ui.setText` over the public table. The binding layer provides two
/// globals: `__colina_ui_kit_active`, which the kit calls when its
/// registrations appear or disappear, and `__colina_ui_kit_dispatch`, the
/// entry the tick calls with two string arguments: the batch and the node ids
/// a remove took out since the last pass.
const UI_KIT_JS: &str = include_str!("../../../assets/scripts/ui_kit.js");

/// `engine.state.*`: the public table over the declaration and typed accessor
/// natives. The shim checks `typeof` before a write (QuickJS would otherwise
/// coerce a number into a string argument) and builds one accessor pair per
/// declared field. `declare` and `extend` share the same validation and view
/// builder; the raw natives are removed so the surface is exactly those two
/// calls plus the frozen views they return.
const STATE_SHIM: &str = r#"{
    const state = engine.state;
    const declareNative = state._declare;
    const extendNative = state._extend;
    const readNumber = state._readNumber;
    const readBool = state._readBool;
    const readString = state._readString;
    const write = state._write;
    delete state._declare;
    delete state._extend;
    delete state._readNumber;
    delete state._readBool;
    delete state._readString;
    delete state._write;
    const readers = { number: readNumber, boolean: readBool, string: readString };
    const kindOf = (value) => value === null ? "null" : Array.isArray(value) ? "array" : typeof value;
    const declarations = (defaults, call) => {
        if (typeof defaults !== "object" || defaults === null || Array.isArray(defaults)) {
            throw new Error(call + ": defaults must be an object");
        }
        const declaration = Object.create(null);
        for (const name of Object.keys(defaults)) {
            const value = defaults[name];
            if (typeof value === "number") {
                if (!Number.isFinite(value)) {
                    throw new Error(call + ": '" + name + "' must default to a finite number, a boolean or a string");
                }
            } else if (typeof value !== "boolean" && typeof value !== "string") {
                throw new Error(call + ": '" + name + "' must default to a finite number, a boolean or a string, got " + kindOf(value));
            }
            declaration[name] = value;
        }
        return declaration;
    };
    const view = (current, call) => {
        const view = Object.create(null);
        for (const name of Object.keys(current)) {
            const kind = typeof current[name];
            const read = readers[kind];
            if (read === undefined) {
                throw new Error(call + ": the engine returned an unsupported value for '" + name + "'");
            }
            Object.defineProperty(view, name, {
                enumerable: true,
                get: () => read(name),
                set: (value) => write(name, value),
            });
        }
        return Object.freeze(view);
    };
    state.declare = (defaults) => {
        const declaration = declarations(defaults, "engine.state.declare");
        const current = JSON.parse(declareNative(JSON.stringify(declaration)));
        return view(current, "engine.state.declare");
    };
    state.extend = (defaults) => {
        const declaration = declarations(defaults, "engine.state.extend");
        const current = JSON.parse(extendNative(JSON.stringify(declaration)));
        return view(current, "engine.state.extend");
    };
}
"#;

/// `engine.anim.*`: the public table over the six natives. A script id is
/// the number `engine.spawn` returned; a wrong-shaped id or a key that is no
/// string answers `false` (`-1` for `frame`) instead of a throw, the same as
/// an id that is no live entity or a key no loaded clip or set is keyed by.
const ANIM_SHIM: &str = r#"{
    const anim = engine.anim;
    const play = anim._play, pause = anim._pause, resume = anim._resume;
    const frame = anim._frame, finished = anim._finished, bind = anim._bind;
    delete anim._play;
    delete anim._pause;
    delete anim._resume;
    delete anim._frame;
    delete anim._finished;
    delete anim._bind;
    const entity = (id) => {
        if (typeof id !== "number" || !Number.isSafeInteger(id) || id < 0) return null;
        return id;
    };
    anim.bind = (id, key) => {
        const value = entity(id);
        return value !== null && typeof key === "string" && bind(value, key);
    };
    anim.play = (id, key) => {
        const value = entity(id);
        return value !== null && typeof key === "string" && play(value, key);
    };
    anim.pause = (id) => {
        const value = entity(id);
        return value !== null && pause(value);
    };
    anim.resume = (id) => {
        const value = entity(id);
        return value !== null && resume(value);
    };
    anim.frame = (id) => {
        const value = entity(id);
        return value === null ? -1 : frame(value);
    };
    anim.finished = (id) => {
        const value = entity(id);
        return value !== null && finished(value);
    };
}
"#;

/// `engine.camera.set(x, y, zoom?)`: the public shape over the native. Wrong
/// argument types are English throws; a value the engine refuses answers
/// `false` with one log line instead of a throw.
const CAMERA_SHIM: &str = r#"{
    const camera = engine.camera;
    const set = camera._set;
    delete camera._set;
    camera.set = (x, y, zoom) => {
        if (typeof x !== "number") throw new Error("engine.camera.set: x must be a number");
        if (typeof y !== "number") throw new Error("engine.camera.set: y must be a number");
        if (zoom !== undefined && typeof zoom !== "number") throw new Error("engine.camera.set: zoom must be a number");
        return zoom === undefined ? set(x, y) : set(x, y, zoom);
    };
}
"#;

/// `engine.input.*`, `engine.find`, `engine.velocity`, `engine.rotation`,
/// `engine.node` and `engine.exists`: the public shapes over the natives.
/// Wrong argument types are English throws; a key that is not held is `false`,
/// a pointer outside the drawn world is `null`, and an unknown node answers
/// `{ x: 0, y: 0 }`.
const INPUT_SHIM: &str = r#"{
    const input = engine.input;
    const down = input._down, pointer = input._pointer, screenPointer = input._screenPointer;
    delete input._down;
    delete input._pointer;
    delete input._screenPointer;
    input.down = (code) => {
        if (typeof code !== "string") throw new Error("engine.input.down: code must be a string");
        return code.length > 32 ? false : down(code);
    };
    input.pointer = () => {
        const p = pointer();
        return p === undefined ? null : p;
    };
    input.screenPointer = () => {
        const p = screenPointer();
        return p === undefined ? null : p;
    };
    const find = engine._find, velocity = engine._velocity, rotation = engine._rotation;
    const nodeNative = engine._node, existsNative = engine._exists;
    delete engine._find;
    delete engine._velocity;
    delete engine._rotation;
    delete engine._node;
    delete engine._exists;
    engine.find = (name) => {
        if (typeof name !== "string") throw new Error("engine.find: name must be a string");
        return name.length > 256 ? 0 : find(name);
    };
    engine.velocity = (ids, vxs, vys) => {
        if (!Array.isArray(ids) || !Array.isArray(vxs) || !Array.isArray(vys))
            throw new Error("engine.velocity: ids, vxs and vys must be arrays");
        if (ids.length > 1024 || vxs.length > 1024 || vys.length > 1024)
            throw new Error("engine.velocity: at most 1024 entities per call");
        return velocity(ids, vxs, vys);
    };
    engine.rotation = (ids, angles) => {
        if (!Array.isArray(ids) || !Array.isArray(angles))
            throw new Error("engine.rotation: ids and angles must be arrays");
        if (ids.length > 1024 || angles.length > 1024)
            throw new Error("engine.rotation: at most 1024 entities per call");
        return rotation(ids, angles);
    };
    engine.node = (id) => {
        if (typeof id !== "number") throw new Error("engine.node: id must be a number");
        const p = nodeNative(id);
        return p === undefined || p === null ? { x: 0, y: 0 } : { x: p[0], y: p[1] };
    };
    engine.exists = (ids) => {
        if (!Array.isArray(ids)) throw new Error("engine.exists: ids must be an array");
        for (const id of ids) {
            if (typeof id !== "number") throw new Error("engine.exists: ids must be an array of numbers");
        }
        return existsNative(ids);
    };
}
"#;

/// `engine.spawn_sprite(path, region, x, y)` and `engine.sprite.*`:
/// argument types are English throws, like `engine.find` / `engine.velocity`.
/// A value the engine refuses answers `0` (spawn), `false` (set_color /
/// flash) or `null` (color) with one `engine.sprite:` log line instead of a
/// throw.
const SPRITE_SHIM: &str = r#"{
    const spawnSprite = engine._spawn_sprite;
    delete engine._spawn_sprite;
    engine.spawn_sprite = (path, region, x, y) => {
        if (typeof path !== "string") throw new Error("engine.spawn_sprite: path must be a string");
        if (typeof region !== "string") throw new Error("engine.spawn_sprite: region must be a string");
        if (typeof x !== "number") throw new Error("engine.spawn_sprite: x must be a number");
        if (typeof y !== "number") throw new Error("engine.spawn_sprite: y must be a number");
        return spawnSprite(path, region, x, y);
    };
    const colorNative = engine._sprite_color, setColorNative = engine._sprite_set_color;
    const flashNative = engine._sprite_flash;
    delete engine._sprite_color;
    delete engine._sprite_set_color;
    delete engine._sprite_flash;
    const sprite = {};
    engine.sprite = sprite;
    sprite.color = (id) => {
        if (typeof id !== "number") throw new Error("engine.sprite.color: id must be a number");
        const value = colorNative(id);
        return value === undefined ? null : value;
    };
    sprite.set_color = (id, r, g, b, a) => {
        if (typeof id !== "number") throw new Error("engine.sprite.set_color: id must be a number");
        if (typeof r !== "number") throw new Error("engine.sprite.set_color: r must be a number");
        if (typeof g !== "number") throw new Error("engine.sprite.set_color: g must be a number");
        if (typeof b !== "number") throw new Error("engine.sprite.set_color: b must be a number");
        if (typeof a !== "number") throw new Error("engine.sprite.set_color: a must be a number");
        return setColorNative(id, r, g, b, a);
    };
    sprite.flash = (id, seconds) => {
        if (typeof id !== "number") throw new Error("engine.sprite.flash: id must be a number");
        if (typeof seconds !== "number") throw new Error("engine.sprite.flash: seconds must be a number");
        return flashNative(id, seconds);
    };
}
"#;

/// `engine.fx.burst(x, y, opts?)`: the presentation particle command.
/// Argument types are English throws; a value the engine refuses answers
/// `false` with one `engine.fx.burst:` log line. Omitted options are passed
/// to the native as undefined so the engine core fills its defaults.
const FX_SHIM: &str = r#"{
    const burst = engine._fx_burst;
    delete engine._fx_burst;
    const fx = {};
    engine.fx = fx;
    fx.burst = (x, y, opts) => {
        if (typeof x !== "number") throw new Error("engine.fx.burst: x must be a number");
        if (typeof y !== "number") throw new Error("engine.fx.burst: y must be a number");
        if (opts === undefined) return burst(x, y);
        if (opts === null || typeof opts !== "object" || Array.isArray(opts))
            throw new Error("engine.fx.burst: opts must be an object");
        const { count, color, speed, life, size } = opts;
        if (count !== undefined && typeof count !== "number")
            throw new Error("engine.fx.burst: count must be a number");
        if (speed !== undefined && typeof speed !== "number")
            throw new Error("engine.fx.burst: speed must be a number");
        if (life !== undefined && typeof life !== "number")
            throw new Error("engine.fx.burst: life must be a number");
        if (size !== undefined && typeof size !== "number")
            throw new Error("engine.fx.burst: size must be a number");
        if (color !== undefined) {
            if (!Array.isArray(color) || color.length !== 4)
                throw new Error("engine.fx.burst: color must be an array of four numbers");
            for (const channel of color)
                if (typeof channel !== "number")
                    throw new Error("engine.fx.burst: color must be an array of four numbers");
        }
        return burst(x, y, opts);
    };
}
"#;

/// `engine.audio.play / bgm / stop / bus`: the display-only sound commands.
/// Argument types are English throws; a value the engine refuses answers
/// `0` / `false` with one `engine.audio.*:` log line. Omitted play options
/// are passed to the native as undefined so the engine core fills its
/// defaults.
const AUDIO_SHIM: &str = r#"{
    const playNative = engine._audio_play;
    const bgmNative = engine._audio_bgm;
    const stopNative = engine._audio_stop;
    const busNative = engine._audio_bus;
    delete engine._audio_play;
    delete engine._audio_bgm;
    delete engine._audio_stop;
    delete engine._audio_bus;
    const audio = {};
    engine.audio = audio;
    audio.play = (path, opts) => {
        if (typeof path !== "string") throw new Error("engine.audio.play: path must be a string");
        if (opts === undefined) return playNative(path);
        if (opts === null || typeof opts !== "object" || Array.isArray(opts))
            throw new Error("engine.audio.play: opts must be an object");
        const { volume, pitch, bus } = opts;
        if (volume !== undefined && typeof volume !== "number")
            throw new Error("engine.audio.play: volume must be a number");
        if (pitch !== undefined && typeof pitch !== "number")
            throw new Error("engine.audio.play: pitch must be a number");
        if (bus !== undefined && typeof bus !== "string")
            throw new Error("engine.audio.play: bus must be a string");
        return playNative(path, opts);
    };
    audio.bgm = (path) => {
        if (typeof path !== "string") throw new Error("engine.audio.bgm: path must be a string");
        return bgmNative(path);
    };
    audio.stop = (handle) => {
        if (typeof handle !== "number") throw new Error("engine.audio.stop: handle must be a number");
        return stopNative(handle);
    };
    audio.bus = (bus, volume) => {
        if (typeof bus !== "string") throw new Error("engine.audio.bus: bus must be a string");
        if (typeof volume !== "number") throw new Error("engine.audio.bus: volume must be a number");
        return busNative(bus, volume);
    };
}
"#;

/// `engine.collider(id, shape, a?, b?)`, `engine.overlaps()` and
/// `engine.overlaps_with(id)`: argument types are English throws. A value the
/// engine refuses answers `false` with one log line for `collider`; a query
/// past its cap throws from the native with the English limit text.
const COLLISION_SHIM: &str = r#"{
    const collider = engine._collider, overlaps = engine._overlaps;
    const overlapsWith = engine._overlaps_with;
    delete engine._collider;
    delete engine._overlaps;
    delete engine._overlaps_with;
    engine.collider = (id, shape, a, b) => {
        if (typeof id !== "number") throw new Error("engine.collider: id must be a number");
        if (typeof shape !== "string") throw new Error("engine.collider: shape must be a string");
        if (a !== undefined && typeof a !== "number") throw new Error("engine.collider: a must be a number");
        if (b !== undefined && typeof b !== "number") throw new Error("engine.collider: b must be a number");
        return collider(id, shape, a, b);
    };
    engine.overlaps = overlaps;
    engine.overlaps_with = (id) => {
        if (typeof id !== "number") throw new Error("engine.overlaps_with: id must be a number");
        return overlapsWith(id);
    };
}
"#;

/// `engine.user.*`: the public table over the per-entity component natives,
/// including the data-plane `raw` / `find` reads. Wrong argument types and
/// wrong field value types are English throws; a value the engine refuses
/// answers `false` with one `engine.user:` log line (the native half logs it).
/// `get` and `raw` answer `null` for anything they cannot read, so a missing
/// field or block never throws.
const USER_SHIM: &str = r#"{
    const user = engine.user;
    const declareNative = user._declare, attachNative = user._attach;
    const detachNative = user._detach, hasNative = user._has;
    const getNative = user._get, setNative = user._set;
    const rawNative = user._raw, findNative = user._find;
    delete user._declare;
    delete user._attach;
    delete user._detach;
    delete user._has;
    delete user._get;
    delete user._set;
    delete user._raw;
    delete user._find;
    const kindOf = (value) => value === null ? "null" : Array.isArray(value) ? "array" : typeof value;
    const fields = (values, call) => {
        const checked = Object.create(null);
        for (const name of Object.keys(values)) {
            const value = values[name];
            if (typeof value !== "number" && typeof value !== "boolean" && typeof value !== "string")
                throw new Error(call + ": '" + name + "' must be a number, a boolean or a string, got " + kindOf(value));
            checked[name] = value;
        }
        return checked;
    };
    user.declare = (name, defaults) => {
        if (typeof name !== "string") throw new Error("engine.user.declare: name must be a string");
        if (typeof defaults !== "object" || defaults === null || Array.isArray(defaults))
            throw new Error("engine.user.declare: defaults must be an object");
        return declareNative(name, JSON.stringify(fields(defaults, "engine.user.declare")));
    };
    user.attach = (id, name, values) => {
        if (typeof id !== "number") throw new Error("engine.user.attach: id must be a number");
        if (typeof name !== "string") throw new Error("engine.user.attach: name must be a string");
        if (values === undefined || values === null) return attachNative(id, name, null);
        if (typeof values !== "object" || Array.isArray(values))
            throw new Error("engine.user.attach: values must be an object");
        return attachNative(id, name, fields(values, "engine.user.attach"));
    };
    user.detach = (id, name) => {
        if (typeof id !== "number") throw new Error("engine.user.detach: id must be a number");
        if (typeof name !== "string") throw new Error("engine.user.detach: name must be a string");
        return detachNative(id, name);
    };
    user.has = (id, name) => {
        if (typeof id !== "number") throw new Error("engine.user.has: id must be a number");
        if (typeof name !== "string") throw new Error("engine.user.has: name must be a string");
        return hasNative(id, name);
    };
    user.get = (id, name, field) => {
        if (typeof id !== "number") throw new Error("engine.user.get: id must be a number");
        if (typeof name !== "string") throw new Error("engine.user.get: name must be a string");
        if (typeof field !== "string") throw new Error("engine.user.get: field must be a string");
        const value = getNative(id, name, field);
        return value === undefined ? null : value;
    };
    user.set = (id, name, field, value) => {
        if (typeof id !== "number") throw new Error("engine.user.set: id must be a number");
        if (typeof name !== "string") throw new Error("engine.user.set: name must be a string");
        if (typeof field !== "string") throw new Error("engine.user.set: field must be a string");
        if (typeof value !== "number" && typeof value !== "boolean" && typeof value !== "string")
            throw new Error("engine.user.set: value must be a number, a boolean or a string, got " + kindOf(value));
        return setNative(id, name, field, value);
    };
    user.raw = (id, schema) => {
        if (typeof id !== "number") throw new Error("engine.user.raw: id must be a number");
        if (typeof schema !== "string") throw new Error("engine.user.raw: schema must be a string");
        return JSON.parse(rawNative(id, schema));
    };
    user.find = (schema, field, value) => {
        if (typeof schema !== "string") throw new Error("engine.user.find: schema must be a string");
        if (typeof field !== "string") throw new Error("engine.user.find: field must be a string");
        if (typeof value !== "number" && typeof value !== "boolean" && typeof value !== "string")
            throw new Error("engine.user.find: value must be a number, a boolean or a string, got " + kindOf(value));
        return findNative(schema, field, value);
    };
}
"#;

/// `engine.swarm.*`: the public table over the swarm natives — bulk commands,
/// explicit profile tracking, runtime profile variants, meters, statuses,
/// batch hit / heal primitives, queries and the event ring. Argument types are
/// English throws; a value the engine refuses answers `false` / `0` (or an
/// all-zero object for `query` / `densest`) with one `engine.swarm.<call>:`
/// log line. Filters, status values and hit / heal shapes are checked here and
/// passed to the natives as JSON or scalars; the engine owns the value ranges.
const SWARM_SHIM: &str = r#"{
    const spawnSwarm = engine._swarm_spawn;
    const recycleSwarm = engine._swarm_recycle;
    const trackSwarm = engine._swarm_track;
    const variantSwarm = engine._swarm_variant;
    const statsSwarm = engine._swarm_stats;
    const profileStatsSwarm = engine._swarm_profile_stats;
    const stateSwarm = engine._swarm_state;
    const applySwarm = engine._swarm_apply;
    const clearSwarm = engine._swarm_clear;
    const hitSwarm = engine._swarm_hit;
    const healSwarm = engine._swarm_heal;
    const querySwarm = engine._swarm_query;
    const densestSwarm = engine._swarm_densest;
    const eventsSwarm = engine._swarm_events;
    const profileSwarm = engine._swarm_profile;
    const lineageSwarm = engine._swarm_lineage;
    delete engine._swarm_spawn;
    delete engine._swarm_recycle;
    delete engine._swarm_track;
    delete engine._swarm_variant;
    delete engine._swarm_stats;
    delete engine._swarm_profile_stats;
    delete engine._swarm_state;
    delete engine._swarm_apply;
    delete engine._swarm_clear;
    delete engine._swarm_hit;
    delete engine._swarm_heal;
    delete engine._swarm_query;
    delete engine._swarm_densest;
    delete engine._swarm_events;
    delete engine._swarm_profile;
    delete engine._swarm_lineage;
    const swarm = {};
    engine.swarm = swarm;
    const FILTER_FIELDS = ["team", "profile", "lineage", "circles", "cap"];
    const STATUS_FIELDS = ["speed", "damage", "attackRate", "reach", "armor"];
    const HIT_FIELDS = ["damage", "pct", "damageType", "by", "byTeam"];
    const HEAL_FIELDS = ["damage", "pct"];
    const filterJson = (value, call) => {
        if (typeof value !== "object" || value === null || Array.isArray(value))
            throw new Error(call + ": filter must be an object");
        for (const key of Object.keys(value)) {
            if (FILTER_FIELDS.indexOf(key) < 0)
                throw new Error(call + ": unknown filter field '" + key + "'");
        }
        if (typeof value.team !== "number")
            throw new Error(call + ": team must be a number");
        if (value.profile !== undefined && typeof value.profile !== "number")
            throw new Error(call + ": profile must be a number");
        if (value.lineage !== undefined && typeof value.lineage !== "boolean")
            throw new Error(call + ": lineage must be a boolean");
        if (value.circles !== undefined) {
            if (!Array.isArray(value.circles))
                throw new Error(call + ": circles must be an array");
            if (value.circles.length > 16)
                throw new Error(call + ": circles must have at most 16 entries");
            for (const circle of value.circles) {
                if (!Array.isArray(circle) || circle.length !== 3 ||
                    typeof circle[0] !== "number" || typeof circle[1] !== "number" || typeof circle[2] !== "number")
                    throw new Error(call + ": circles must be an array of three numbers");
            }
        }
        if (value.cap !== undefined && typeof value.cap !== "number")
            throw new Error(call + ": cap must be a number");
        return JSON.stringify(value);
    };
    const statusValues = (values) => {
        const call = "engine.swarm.state";
        if (values === undefined) return "{}";
        if (typeof values !== "object" || values === null || Array.isArray(values))
            throw new Error(call + ": values must be an object");
        for (const key of Object.keys(values)) {
            if (STATUS_FIELDS.indexOf(key) < 0)
                throw new Error(call + ": unknown status value field '" + key + "'");
            const value = values[key];
            if (typeof value !== "number")
                throw new Error(call + ": " + key + " must be a number");
            if (key === "armor" && !Number.isInteger(value))
                throw new Error(call + ": armor must be an integer");
        }
        return JSON.stringify(values);
    };
    swarm.spawn = (profileId, team, count, x, y, cols, gap) => {
        if (typeof profileId !== "number") throw new Error("engine.swarm.spawn: profileId must be a number");
        if (typeof team !== "number") throw new Error("engine.swarm.spawn: team must be a number");
        if (typeof count !== "number") throw new Error("engine.swarm.spawn: count must be a number");
        if (typeof x !== "number") throw new Error("engine.swarm.spawn: x must be a number");
        if (typeof y !== "number") throw new Error("engine.swarm.spawn: y must be a number");
        if (cols !== undefined && typeof cols !== "number") throw new Error("engine.swarm.spawn: cols must be a number");
        if (gap !== undefined && typeof gap !== "number") throw new Error("engine.swarm.spawn: gap must be a number");
        return spawnSwarm(profileId, team, count, x, y, cols, gap);
    };
    swarm.recycle = (team) => {
        if (team !== undefined && typeof team !== "number") throw new Error("engine.swarm.recycle: team must be a number");
        return recycleSwarm(team);
    };
    swarm.track = (profileId) => {
        if (typeof profileId !== "number") throw new Error("engine.swarm.track: profileId must be a number");
        return trackSwarm(profileId);
    };
    swarm.variant = (baseId, overrides) => {
        if (typeof baseId !== "number") throw new Error("engine.swarm.variant: baseId must be a number");
        if (overrides === undefined) return variantSwarm(baseId, "{}");
        if (overrides === null || typeof overrides !== "object" || Array.isArray(overrides))
            throw new Error("engine.swarm.variant: overrides must be an object");
        const fields = ["speed", "health", "damage", "reach", "attack_ticks", "radius", "separation", "sight", "splash", "damage_type", "armor", "leak_damage", "leak_x"];
        for (const key of Object.keys(overrides)) {
            if (fields.indexOf(key) < 0) throw new Error("engine.swarm.variant: unknown override field '" + key + "'");
            const value = overrides[key];
            if (typeof value !== "number") throw new Error("engine.swarm.variant: " + key + " must be a number");
            if ((key === "attack_ticks" || key === "damage_type" || key === "armor") && !Number.isInteger(value))
                throw new Error("engine.swarm.variant: " + key + " must be an integer");
        }
        return variantSwarm(baseId, JSON.stringify(overrides));
    };
    swarm.stats = (profileId) => {
        if (profileId === undefined) return statsSwarm();
        if (typeof profileId !== "number") throw new Error("engine.swarm.stats: profileId must be a number");
        return profileStatsSwarm(profileId);
    };
    swarm.state = (slot, values) => {
        if (typeof slot !== "number") throw new Error("engine.swarm.state: slot must be a number");
        return stateSwarm(slot, statusValues(values));
    };
    swarm.apply = (filter, slot, ticks) => {
        const text = filterJson(filter, "engine.swarm.apply");
        if (typeof slot !== "number") throw new Error("engine.swarm.apply: slot must be a number");
        if (typeof ticks !== "number") throw new Error("engine.swarm.apply: ticks must be a number");
        return applySwarm(text, slot, ticks);
    };
    swarm.clear = (filter, slot) => {
        const text = filterJson(filter, "engine.swarm.clear");
        if (slot !== undefined && typeof slot !== "number")
            throw new Error("engine.swarm.clear: slot must be a number");
        return clearSwarm(text, slot);
    };
    swarm.hit = (filter, hit) => {
        const text = filterJson(filter, "engine.swarm.hit");
        if (typeof hit !== "object" || hit === null || Array.isArray(hit))
            throw new Error("engine.swarm.hit: hit must be an object");
        for (const key of Object.keys(hit)) {
            if (HIT_FIELDS.indexOf(key) < 0)
                throw new Error("engine.swarm.hit: unknown hit field '" + key + "'");
            if (typeof hit[key] !== "number")
                throw new Error("engine.swarm.hit: " + key + " must be a number");
        }
        const damage = hit.damage === undefined ? 0 : hit.damage;
        const pct = hit.pct === undefined ? 0 : hit.pct;
        const damageType = hit.damageType === undefined ? 0 : hit.damageType;
        const by = hit.by === undefined ? -1 : hit.by;
        const byTeam = hit.byTeam === undefined ? -1 : hit.byTeam;
        return hitSwarm(text, damage, pct, damageType, by, byTeam);
    };
    swarm.heal = (filter, heal) => {
        const text = filterJson(filter, "engine.swarm.heal");
        if (typeof heal !== "object" || heal === null || Array.isArray(heal))
            throw new Error("engine.swarm.heal: heal must be an object");
        for (const key of Object.keys(heal)) {
            if (HEAL_FIELDS.indexOf(key) < 0)
                throw new Error("engine.swarm.heal: unknown heal field '" + key + "'");
            if (typeof heal[key] !== "number")
                throw new Error("engine.swarm.heal: " + key + " must be a number");
        }
        const damage = heal.damage === undefined ? 0 : heal.damage;
        const pct = heal.pct === undefined ? 0 : heal.pct;
        return healSwarm(text, damage, pct);
    };
    swarm.query = (filter) => JSON.parse(querySwarm(filterJson(filter, "engine.swarm.query")));
    swarm.densest = (team, radius) => {
        if (typeof team !== "number") throw new Error("engine.swarm.densest: team must be a number");
        if (typeof radius !== "number") throw new Error("engine.swarm.densest: radius must be a number");
        return JSON.parse(densestSwarm(team, radius));
    };
    swarm.events = (cursor, limit) => {
        let value = cursor;
        if (value === undefined) value = -1;
        else if (typeof value !== "number" || !Number.isSafeInteger(value) || value < 0)
            throw new Error("engine.swarm.events: cursor must be a non-negative safe integer");
        if (limit !== undefined &&
            (typeof limit !== "number" || !Number.isSafeInteger(limit) || limit < 1))
            throw new Error("engine.swarm.events: limit must be a positive safe integer");
        return JSON.parse(limit === undefined ? eventsSwarm(value)[0] : eventsSwarm(value, limit)[0]);
    };
    swarm.profile = (id) => {
        if (typeof id !== "number") throw new Error("engine.swarm.profile: id must be a number");
        return JSON.parse(profileSwarm(id));
    };
    swarm.lineage = (id) => {
        if (typeof id !== "number") throw new Error("engine.swarm.lineage: id must be a number");
        return lineageSwarm(id);
    };
}
"#;

/// `engine.save.*`: the public table over the three save natives. The shim
/// checks argument shapes (slot is an integer in 1..8, label is a string) as
/// English throws; a store the channel refuses (over-long label, a second
/// store in the same tick, a full queue, an engine that cannot save) answers
/// `false` with one `engine.save.store:` log line. `load` answers whether the
/// request was accepted, not whether the load succeeded (the apply happens at
/// the next tick boundary); `list` returns the host-confirmed slot table.
const SAVE_SHIM: &str = r#"{
    const save = engine.save;
    const storeNative = save._store, loadNative = save._load, listNative = save._list;
    delete save._store;
    delete save._load;
    delete save._list;
    const slot = (value, call) => {
        if (typeof value !== "number" || !Number.isInteger(value) || value < 1 || value > 8)
            throw new Error("engine.save." + call + ": slot must be an integer in 1..8");
        return value;
    };
    save.store = (value, label) => {
        if (typeof label !== "string") throw new Error("engine.save.store: label must be a string");
        return storeNative(slot(value, "store"), label);
    };
    save.load = (value) => loadNative(slot(value, "load"));
    save.list = () => JSON.parse(listNative());
}
"#;

/// `engine.prefs.*`: the public table over the five prefs natives. The shim
/// checks argument shapes (key is a string, the value is a boolean, a number
/// or a string) as English throws; a `set` the channel refuses (bad key,
/// value range, a preview session, a full table) answers `false` with one
/// `engine.prefs.set:` log line. `get` answers the value, `undefined` for a
/// key the table does not hold, and `keys` the ascending key list.
const PREFS_SHIM: &str = r#"{
    const prefs = engine.prefs;
    const getNative = prefs._get, setBoolNative = prefs._setBool,
        setNumberNative = prefs._setNumber, setTextNative = prefs._setText,
        keysNative = prefs._keys;
    delete prefs._get;
    delete prefs._setBool;
    delete prefs._setNumber;
    delete prefs._setText;
    delete prefs._keys;
    const key = (value, call) => {
        if (typeof value !== "string") throw new Error("engine.prefs." + call + ": key must be a string");
        return value;
    };
    prefs.get = (value) => {
        const text = getNative(key(value, "get"));
        return text === "null" ? undefined : JSON.parse(text);
    };
    prefs.set = (value, item) => {
        const name = key(value, "set");
        if (typeof item === "boolean") return setBoolNative(name, item);
        if (typeof item === "number") return setNumberNative(name, item);
        if (typeof item === "string") return setTextNative(name, item);
        throw new Error("engine.prefs.set: value must be a boolean, a number or a string");
    };
    prefs.keys = () => JSON.parse(keysNative());
}
"#;

/// `engine.data.table(path)`: the public wrapper over the one data native.
/// The shim checks the path type as an English throw, answers `null` for a
/// table the session does not hold, and deep-freezes the object parsed from
/// the pre-serialized entry so script code cannot mutate the session's table.
const DATA_SHIM: &str = r#"{
    const data = engine.data;
    const tableNative = data._table;
    delete data._table;
    const freezeDeep = (value) => {
        if (value !== null && typeof value === "object") {
            for (const key of Object.keys(value)) freezeDeep(value[key]);
            Object.freeze(value);
        }
        return value;
    };
    data.table = (path) => {
        if (typeof path !== "string") throw new Error("engine.data.table: path must be a string");
        const text = tableNative(path);
        if (text === "null") return null;
        return freezeDeep(JSON.parse(text));
    };
}
"#;

/// `engine.prefab.spawn(path, x, y)`: the public wrapper over the spawn
/// native. Argument types are English throws; non-finite coordinates pass
/// the type check and are refused by the engine with one log line and `0`.
const PREFAB_SHIM: &str = r#"{
    const prefab = engine.prefab;
    const spawnNative = prefab._spawn;
    delete prefab._spawn;
    prefab.spawn = (path, x, y) => {
        if (typeof path !== "string") throw new Error("engine.prefab.spawn: path must be a string");
        if (typeof x !== "number" || typeof y !== "number") {
            throw new Error("engine.prefab.spawn: x and y must be numbers");
        }
        return spawnNative(path, x, y);
    };
}
"#;

/// `engine.scene.load(path)`: the public wrapper over the one scene-switch
/// native. The shim checks the path type as an English throw; a path the
/// session does not hold answers `false` from the engine with one log line.
const SCENE_SHIM: &str = r#"{
    const scene = engine.scene;
    const loadNative = scene._load;
    delete scene._load;
    scene.load = (path) => {
        if (typeof path !== "string") throw new Error("engine.scene.load: path must be a string");
        return loadNative(path);
    };
}
"#;

/// `engine.tile.*`: the read-only tilemap queries over three natives. Argument
/// types are English throws; a non-Tilemap entity answers `false` (blocked,
/// blockedAt) or `null` (size), and a cell outside the map is blocked.
/// `blocked` takes cell coordinates while `blockedAt` takes world units.
const TILE_SHIM: &str = r#"{
    const tile = engine.tile;
    const blockedNative = tile._blocked, blockedAtNative = tile._blockedAt,
        sizeNative = tile._size;
    delete tile._blocked;
    delete tile._blockedAt;
    delete tile._size;
    const coord = (value, call, name) => {
        if (typeof value !== "number" || !Number.isFinite(value) || Math.trunc(value) !== value) {
            throw new Error("engine.tile." + call + ": " + name + " must be an integer");
        }
        return value;
    };
    tile.blocked = (id, x, y) => {
        if (typeof id !== "number") throw new Error("engine.tile.blocked: id must be a number");
        return blockedNative(id, coord(x, "blocked", "x"), coord(y, "blocked", "y"));
    };
    tile.blockedAt = (id, worldX, worldY) => {
        if (typeof id !== "number") throw new Error("engine.tile.blockedAt: id must be a number");
        if (typeof worldX !== "number") {
            throw new Error("engine.tile.blockedAt: worldX must be a number");
        }
        if (typeof worldY !== "number") {
            throw new Error("engine.tile.blockedAt: worldY must be a number");
        }
        return blockedAtNative(id, worldX, worldY);
    };
    tile.size = (id) => {
        if (typeof id !== "number") throw new Error("engine.tile.size: id must be a number");
        const size = sizeNative(id);
        return size === undefined || size === null ? null : size;
    };
}
"#;

/// Interpreter steps between two interrupt polls. QuickJS polls its handler
/// once per this many steps (loop back-edges, function entries, array builtins,
/// regexp backtracks), and each poll charges the same number to the budget.
const POLL_STEPS: u64 = 10_000;

/// Steps charged to one structural engine call (`engine.spawn`, `engine.kill`).
/// A poll only sees interpreter steps, so a loop whose work is a native call
/// gets ten thousand costly calls per poll: uncharged, a loop that spawns
/// forever runs for minutes and exhausts memory before the cut. Ten is
/// deliberately far below the call's cost in interpreter steps (hundreds), so
/// a script can still build a scene of tens of thousands of entities call by
/// call.
pub const STRUCTURAL_CALL_STEPS: u64 = 10;

/// Step budget for one entry into script code, in the steps defined above. A
/// step count and not a deadline on purpose: this VM runs inside the
/// deterministic simulation, and a deadline would cut the same script on a
/// slow host but let it finish on a fast one. Generous on purpose too — the
/// watchdog is for runaway loops, and cutting a script that is merely heavy
/// breaks a working game: a per-frame callback that spends a million steps is
/// already too slow for sixty frames a second.
pub const DEFAULT_STEP_BUDGET: u64 = 1_000_000;

/// Hard cap on the QuickJS heap, in bytes. A fixed budget and not a probe of
/// host memory on purpose: scripts run inside the deterministic simulation, so
/// the same script must hit the cap at the same allocation on every run and on
/// every host. 64 MiB covers boot.js, a scene of tens of thousands of entities
/// driven through `engine.spawn` (the entities themselves live in the ECS, not
/// on the JS heap), and ordinary game logic, while a runaway allocator fails
/// fast instead of taking the host down. Exceeding it surfaces as QuickJS's
/// out-of-memory exception, which the existing fail-soft path turns into red
/// text and a fuse strike; it is not a watchdog cut, because the step budget
/// did not run out.
const SCRIPT_MEMORY_LIMIT: usize = 64 * 1024 * 1024;

/// Per-host-frame counters shared by the VM, the native API and the heap
/// allocator. The host takes them once per frame; taking them resets the
/// window, so a later command sees "since the last read", not a lifetime total.
#[derive(Default)]
pub struct ScriptCounters {
    entity_calls: Cell<u64>,
    allocs: Cell<u64>,
    /// The host wall clock, shared by `script_frame_ms` and the collision
    /// queries. Binding code never reads a wall clock itself (the
    /// deterministic simulation redline); a host installs its own, and a
    /// clockless host (tests, a native shell) records zero.
    clock: RefCell<Option<Box<dyn FnMut() -> f64>>>,
}

impl ScriptCounters {
    fn entity_call(&self) {
        self.entity_calls
            .set(self.entity_calls.get().saturating_add(1));
    }

    fn alloc(&self) {
        self.allocs.set(self.allocs.get().saturating_add(1));
    }

    /// Install the host clock for `script_frame_ms` and the collision meters.
    pub(crate) fn set_clock(&self, clock: Box<dyn FnMut() -> f64>) {
        *self.clock.borrow_mut() = Some(clock);
    }

    pub(crate) fn has_clock(&self) -> bool {
        self.clock.borrow().is_some()
    }

    /// One host-clock reading in milliseconds; `None` without a clock.
    pub(crate) fn now_ms(&self) -> Option<f64> {
        self.clock.borrow_mut().as_mut().map(|clock| clock())
    }

    /// Entity-addressed native calls and allocator calls since the last take.
    pub(crate) fn take(&self) -> (u64, u64) {
        (self.entity_calls.replace(0), self.allocs.replace(0))
    }
}

/// The binding's host-side meter channel for [`CollisionMeters::query_ms`].
///
/// The engine never reads a clock, so the query wall time is measured around
/// the native call. `EngineWorld` is the only `ScriptApi` a host binds; the
/// trait keeps [`QuickJsVm::bind_api`] generic while letting the collision
/// natives add the measurement to the world resource the host takes next.
pub trait CollisionMeterHost {
    /// Add `ms` to the world's pending collision query time.
    fn add_collision_ms(&mut self, ms: f64);
}

impl CollisionMeterHost for EngineWorld {
    fn add_collision_ms(&mut self, ms: f64) {
        if let Some(mut meters) = self.world_mut().get_resource_mut::<CollisionMeters>() {
            meters.query_ms += ms;
        }
    }
}

/// Run one collision query and charge its host-measured wall time. A clockless
/// host records zero (the field stays as the engine left it, 0).
fn measure_collision_query<A: ScriptApi + CollisionMeterHost, R>(
    api: &Rc<RefCell<A>>,
    counters: &ScriptCounters,
    query: impl FnOnce(&mut A) -> R,
) -> R {
    let started = counters.now_ms();
    let result = query(&mut *api.borrow_mut());
    if let Some(started) = started {
        if let Some(finished) = counters.now_ms() {
            api.borrow_mut()
                .add_collision_ms((finished - started).max(0.0));
        }
    }
    result
}

/// A script id argument as the `i64` entity bits the engine takes. Fractions
/// would truncate onto another entity; a non-finite or unsafe integer would
/// lose bits, so both are English throws like `engine.kill`.
fn entity_id(ctx: &Ctx<'_>, value: f64, call: &str) -> Result<i64, JsError> {
    if value.is_finite() && value.fract() == 0.0 && value.abs() <= MAX_SAFE_INTEGER {
        Ok(value as i64)
    } else {
        Err(Exception::throw_message(
            ctx,
            &format!("{call}: id must be an integer"),
        ))
    }
}

/// One `engine.swarm` integer argument: finite, whole and within the safe
/// integer range, so narrowing to the engine's integer types never rounds.
fn swarm_integer(ctx: &Ctx<'_>, value: f64, call: &str, name: &str) -> Result<i64, JsError> {
    if value.is_finite() && value.fract() == 0.0 && value.abs() <= MAX_SAFE_INTEGER {
        Ok(value as i64)
    } else {
        Err(Exception::throw_message(
            ctx,
            &format!("{call}: {name} must be an integer"),
        ))
    }
}

/// `engine.swarm.stats()`: the swarm meters as a fresh object.
struct JsSwarmStats(SwarmStats);

impl<'js> IntoJs<'js> for JsSwarmStats {
    fn into_js(self, ctx: &Ctx<'js>) -> JsResult<Value<'js>> {
        let stats = Object::new(ctx.clone())?;
        stats.set("live", self.0.live)?;
        stats.set("live_team0", self.0.live_team0)?;
        stats.set("live_team1", self.0.live_team1)?;
        stats.set("beats", self.0.beats)?;
        stats.set("unresolved", self.0.unresolved)?;
        stats.set("candidate_tests", self.0.candidate_tests)?;
        stats.set("dropped", self.0.dropped)?;
        Ok(stats.into_value())
    }
}

/// `engine.swarm.stats(profileId)`: one tracked profile's tally and latest
/// live readings as a fresh object.
struct JsSwarmProfileStats(SwarmProfileStats);

impl<'js> IntoJs<'js> for JsSwarmProfileStats {
    fn into_js(self, ctx: &Ctx<'js>) -> JsResult<Value<'js>> {
        let stats = Object::new(ctx.clone())?;
        stats.set("kills_team0", self.0.kills_team0)?;
        stats.set("deaths_team0", self.0.deaths_team0)?;
        stats.set("leaks_team0", self.0.leaks_team0)?;
        stats.set("damage_team0", self.0.damage_team0)?;
        stats.set("live_team0", self.0.live_team0)?;
        stats.set("hp_team0", self.0.hp_team0)?;
        stats.set("kills_team1", self.0.kills_team1)?;
        stats.set("deaths_team1", self.0.deaths_team1)?;
        stats.set("leaks_team1", self.0.leaks_team1)?;
        stats.set("damage_team1", self.0.damage_team1)?;
        stats.set("live_team1", self.0.live_team1)?;
        stats.set("hp_team1", self.0.hp_team1)?;
        Ok(stats.into_value())
    }
}

/// `engine.swarm.events(cursor, limit?)`: the page JSON text paired with its
/// record count, so the native charges one step per returned event and the
/// shim parses the page without touching the count.
struct JsSwarmEvents {
    json: String,
    count: usize,
}

impl<'js> IntoJs<'js> for JsSwarmEvents {
    fn into_js(self, ctx: &Ctx<'js>) -> JsResult<Value<'js>> {
        let pair = Array::new(ctx.clone())?;
        pair.set(0, self.json)?;
        pair.set(1, self.count)?;
        Ok(pair.into_value())
    }
}

/// One JS value as a user-component value. The accepted kinds are the
/// field-value surface (number, boolean, string); anything else is an English
/// throw. Numbers pass through whole — the engine owns finiteness and answers
/// `false` with one log line, exactly as the contract says for a bad value.
fn user_value(
    ctx: &Ctx<'_>,
    value: &Value<'_>,
    call: &str,
    field: &str,
) -> Result<UserValue, JsError> {
    if let Some(number) = value.as_number() {
        return Ok(UserValue::Number(number));
    }
    if let Some(flag) = value.as_bool() {
        return Ok(UserValue::Bool(flag));
    }
    if let Some(text) = value.as_string() {
        let text = text.to_string().map_err(|_| {
            Exception::throw_message(ctx, &format!("{call}: '{field}' is not valid UTF-8"))
        })?;
        return Ok(UserValue::String(text.into()));
    }
    Err(Exception::throw_message(
        ctx,
        &format!(
            "{call}: '{field}' must be a number, a boolean or a string, got {}",
            value.type_of()
        ),
    ))
}

/// The optional `values` overrides of one `engine.user.attach` call.
type UserAttachValues = Option<Vec<(Box<str>, UserValue)>>;

/// The optional `values` object of `engine.user.attach`: `undefined` and
/// `null` mean "no overrides", a non-object is an English throw, and every
/// field is read out as a [`UserValue`].
fn user_values(ctx: &Ctx<'_>, value: &Value<'_>, call: &str) -> Result<UserAttachValues, JsError> {
    if value.is_undefined() || value.is_null() {
        return Ok(None);
    }
    if value.is_array() {
        return Err(Exception::throw_message(
            ctx,
            &format!("{call}: values must be an object"),
        ));
    }
    let Some(object) = value.as_object() else {
        return Err(Exception::throw_message(
            ctx,
            &format!("{call}: values must be an object"),
        ));
    };
    let mut values = Vec::new();
    for entry in object.props::<String, Value>() {
        let (field, value) = entry?;
        let value = user_value(ctx, &value, call, &field)?;
        values.push((field.into(), value));
    }
    Ok(Some(values))
}

/// A user-component value on its way back to JS: `null` never reaches this
/// enum (the native answers `undefined`, the shim turns it into the documented
/// `null`), and `-0`/sign bits are already canonical in the stored value.
enum JsUserValue {
    Number(f64),
    Bool(bool),
    String(String),
}

impl<'js> IntoJs<'js> for JsUserValue {
    fn into_js(self, ctx: &Ctx<'js>) -> JsResult<Value<'js>> {
        match self {
            Self::Number(number) => Ok(Value::new_number(ctx.clone(), number)),
            Self::Bool(flag) => Ok(Value::new_bool(ctx.clone(), flag)),
            Self::String(text) => text.into_js(ctx),
        }
    }
}

/// One optional `engine.collider` size argument. `undefined` is an omitted
/// argument (the `Opt<T>` parameter kind cannot take an explicit one); any
/// other non-number is an English throw.
fn optional_number(
    ctx: &Ctx<'_>,
    value: &Value<'_>,
    call: &str,
    name: &str,
) -> Result<Option<f64>, JsError> {
    if value.is_undefined() {
        return Ok(None);
    }
    match value.as_number() {
        Some(number) => Ok(Some(number)),
        None => Err(Exception::throw_message(
            ctx,
            &format!("{call}: {name} must be a number"),
        )),
    }
}

/// QuickJS heap allocator: delegates to the crate's Rust allocator, enforces
/// the fixed cap itself (`Runtime::set_memory_limit` is a noop with a custom
/// allocator) and counts successful allocation calls.
struct TrackingAllocator {
    used: usize,
    limit: usize,
    counters: Rc<ScriptCounters>,
}

impl TrackingAllocator {
    fn new(limit: usize, counters: Rc<ScriptCounters>) -> Self {
        Self {
            used: 0,
            limit,
            counters,
        }
    }

    fn fits(&self, size: usize) -> bool {
        self.used
            .checked_add(size)
            .is_some_and(|total| total <= self.limit)
    }

    fn account(&mut self, ptr: *mut u8) {
        if ptr.is_null() {
            return;
        }
        // unsafe-reason: the pointer was just returned by RustAllocator and is valid for usable_size
        self.used = self
            .used
            .saturating_add(unsafe { RustAllocator::usable_size(ptr) });
        self.counters.alloc();
    }
}

// unsafe-reason: delegates to rquickjs's RustAllocator; every operation keeps its
// pointer/header contract and only adds a size check and a counter around it
unsafe impl Allocator for TrackingAllocator {
    fn alloc(&mut self, size: usize) -> *mut u8 {
        if !self.fits(size) {
            return ptr::null_mut();
        }
        let ptr = RustAllocator.alloc(size);
        self.account(ptr);
        ptr
    }

    fn calloc(&mut self, count: usize, size: usize) -> *mut u8 {
        let Some(total) = count.checked_mul(size) else {
            return ptr::null_mut();
        };
        if !self.fits(total) {
            return ptr::null_mut();
        }
        let ptr = RustAllocator.calloc(count, size);
        self.account(ptr);
        ptr
    }

    // unsafe-reason: QuickJS hands back a live allocation from this same allocator
    unsafe fn dealloc(&mut self, ptr: *mut u8) {
        if ptr.is_null() {
            return;
        }
        // unsafe-reason: the size header belongs to the pointer being freed
        let size = unsafe { RustAllocator::usable_size(ptr) };
        self.used = self.used.saturating_sub(size);
        // unsafe-reason: forwards the same live pointer to the allocator that made it
        unsafe { RustAllocator.dealloc(ptr) };
    }

    // unsafe-reason: a live allocation from this allocator; realloc keeps the
    // header contract and the limit check covers the new size
    unsafe fn realloc(&mut self, ptr: *mut u8, new_size: usize) -> *mut u8 {
        if ptr.is_null() {
            return self.alloc(new_size);
        }
        // unsafe-reason: the size header belongs to the pointer being reallocated
        let old_size = unsafe { RustAllocator::usable_size(ptr) };
        let without_old = self.used.saturating_sub(old_size);
        if without_old
            .checked_add(new_size)
            .is_none_or(|total| total > self.limit)
        {
            return ptr::null_mut();
        }
        // unsafe-reason: forwards the same live pointer to the allocator that made it
        let next = unsafe { RustAllocator.realloc(ptr, new_size) };
        if !next.is_null() {
            // unsafe-reason: the returned pointer is live and carries a size header
            let new_used = unsafe { RustAllocator::usable_size(next) };
            self.used = without_old.saturating_add(new_used);
            self.counters.alloc();
        }
        next
    }

    // unsafe-reason: the pointer must be one this allocator handed out; a null
    // pointer has no size and is reported as zero rather than read
    unsafe fn usable_size(ptr: *mut u8) -> usize {
        if ptr.is_null() {
            return 0;
        }
        // unsafe-reason: the size header belongs to the caller's live pointer
        unsafe { RustAllocator::usable_size(ptr) }
    }
}

/// Why an entry into script code failed.
pub struct ScriptError {
    pub message: String,
    /// The watchdog cut the script: it ran past its step budget.
    pub watchdog: bool,
}

/// What the UI kit needs from the tick loop: whether a registration exists
/// (the tick skips the VM entry while none does), and the `engine.ui.events()`
/// batches the tick took before `update` that no script call has consumed yet.
#[derive(Default)]
struct UiKitState {
    preserved: Vec<String>,
    active: bool,
}

/// Preserved batches kept: the pointer action cap of one report (about a
/// second of clicks at 60 Hz). A script that polls rarely keeps its events;
/// one that never polls is still bounded instead of growing host memory.
const MAX_PRESERVED_UI_BATCHES: usize = colina_engine::UiEvents::CAPACITY;

impl UiKitState {
    /// Hold one tick's batch for the script's next `events()` call.
    fn preserve(&mut self, batch: String) {
        if self.preserved.len() == MAX_PRESERVED_UI_BATCHES {
            self.preserved.remove(0);
        }
        self.preserved.push(batch);
    }

    /// The preserved batches as one array: a script that skipped a tick sees
    /// every event it has not been handed yet, oldest first.
    fn take(&mut self) -> Option<String> {
        let batches = std::mem::take(&mut self.preserved);
        match batches.len() {
            0 => None,
            1 => batches.into_iter().next(),
            _ => Some(merge_batches(&batches)),
        }
    }
}

/// Join report arrays without re-parsing: `UiEvents::report` always returns
/// one JSON array per batch.
fn merge_batches(batches: &[String]) -> String {
    let mut out = String::from("[");
    let mut first = true;
    for batch in batches {
        let inner = batch
            .strip_prefix('[')
            .and_then(|rest| rest.strip_suffix(']'))
            .unwrap_or(batch);
        if inner.is_empty() {
            continue;
        }
        if !first {
            out.push(',');
        }
        out.push_str(inner);
        first = false;
    }
    out.push(']');
    out
}

pub struct QuickJsVm {
    _rt: Runtime,
    ctx: Context,
    /// Steps charged since the current entry began, and how many it may take.
    steps_used: Rc<Cell<u64>>,
    step_budget: Rc<Cell<u64>>,
    /// The interrupt handler answered "cut" in the current entry. A throw that
    /// happens while the step counter merely sits over the budget (charged
    /// native calls past a small budget, no poll since) is not a cut.
    interrupted: Rc<Cell<bool>>,
    counters: Rc<ScriptCounters>,
    /// UI kit dispatch state (see [`UiKitState`]).
    kit: Rc<RefCell<UiKitState>>,
}

impl QuickJsVm {
    pub fn new(counters: Rc<ScriptCounters>) -> Result<Self, JsError> {
        let allocator = TrackingAllocator::new(SCRIPT_MEMORY_LIMIT, Rc::clone(&counters));
        let rt = Runtime::new_with_alloc(allocator)?;
        // Mandatory on wasm32-unknown-unknown: quickjs's default 1MB shadow
        // stack wraps against the wasm 1MB stack and silently loses overflow
        // detection (deep recursion becomes a hard trap instead of RangeError).
        rt.set_max_stack_size(256 * 1024);
        let ctx = Context::full(&rt)?;
        let steps_used = Rc::new(Cell::new(0u64));
        let step_budget = Rc::new(Cell::new(DEFAULT_STEP_BUDGET));
        let interrupted = Rc::new(Cell::new(false));
        {
            let used = Rc::clone(&steps_used);
            let budget = Rc::clone(&step_budget);
            let interrupted = Rc::clone(&interrupted);
            rt.set_interrupt_handler(Some(Box::new(move || {
                used.set(used.get() + POLL_STEPS);
                let cut = used.get() > budget.get();
                if cut {
                    interrupted.set(true);
                }
                cut
            })));
        }
        let vm = Self {
            _rt: rt,
            ctx,
            steps_used,
            step_budget,
            interrupted,
            counters,
            kit: Rc::new(RefCell::new(UiKitState::default())),
        };
        // Fail-soft: a failed guard eval only disables this VM (the caller
        // reports it as red text); it never panics.
        vm.enter(|ctx| ctx.eval::<(), _>(DISABLE_MATH_RANDOM))?;
        vm.enter(|ctx| ctx.eval::<(), _>(DISABLE_DATE))?;
        Ok(vm)
    }

    /// Run `f` inside the context on a fresh step budget and a cleared cut
    /// flag. Every entry into JS goes through here, engine-owned snippets
    /// included: a budget left spent by a cut would otherwise leak into the
    /// next internal eval. A running script cannot renew its own budget —
    /// nothing reachable from script code holds this wrapper, the bound
    /// natives carry the world and the step counter, never the VM.
    fn enter<R>(&self, f: impl FnOnce(Ctx<'_>) -> R) -> R {
        self.steps_used.set(0);
        self.interrupted.set(false);
        self.ctx.with(f)
    }

    /// Step budget for one entry.
    pub fn set_step_budget(&self, steps: u64) {
        self.step_budget.set(steps);
    }

    /// Describe a failed entry. Only the interrupt handler's own flag marks a
    /// cut: charged native calls can push the step counter past a small budget
    /// without any poll, and an ordinary throw that then happens must not be
    /// reported (and fused) as a watchdog cut.
    ///
    /// `describe_exception` is a script eval, and one that reads the thrown
    /// value can loop on its own (a `message` getter). It gets one fixed poll
    /// window from where the entry stopped, not the whole budget: a hostile
    /// throw must cost a cut, not a hang. A description cut inside that window
    /// yields the placeholder text and is not attributed to this failure: the
    /// budget and the cut flag are put back as they were.
    fn failure(&self, ctx: &Ctx<'_>, err: JsError) -> ScriptError {
        if self.interrupted.get() {
            let _ = ctx.catch();
            return ScriptError {
                message: format!(
                    "ran past its step budget of {} steps and was interrupted",
                    self.step_budget.get()
                ),
                watchdog: true,
            };
        }
        let budget = self.step_budget.get();
        let interrupted = self.interrupted.get();
        self.step_budget
            .set(self.steps_used.get().saturating_add(POLL_STEPS));
        let message = describe_err(ctx, err);
        self.step_budget.set(budget);
        self.interrupted.set(interrupted);
        ScriptError {
            message,
            watchdog: false,
        }
    }

    /// Install the global `engine` table bound to a shared native API.
    pub fn bind_api<A: ScriptApi + CollisionMeterHost + 'static>(
        &self,
        api: Rc<RefCell<A>>,
    ) -> Result<(), JsError> {
        self.enter(|ctx| {
            let table = Object::new(ctx.clone())?;

            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let counters = Rc::clone(&self.counters);
                let f = Function::new(ctx.clone(), move |kind: String, x: f64, y: f64| -> i64 {
                    steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                    counters.entity_call();
                    api.borrow_mut().api_spawn(&kind, x as f32, y as f32)
                })?;
                table.set("spawn", f)?;
            }
            {
                // A spawn is structural: charge the step budget and the entity
                // call counter even when the engine refuses the path, region or
                // position.
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let counters = Rc::clone(&self.counters);
                let f = Function::new(
                    ctx.clone(),
                    move |path: String, region: String, x: f64, y: f64| -> i64 {
                        steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                        counters.entity_call();
                        api.borrow_mut()
                            .api_spawn_sprite(&path, &region, x as f32, y as f32)
                    },
                )?;
                table.set("_spawn_sprite", f)?;
            }
            {
                // `engine.sprite.*`: one color read, one color write and the
                // flash request. The shim checks argument shapes; a bad value
                // is the engine's false (or null) plus one log line.
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let f = Function::new(
                    ctx.clone(),
                    move |ctx: Ctx<'_>, id: f64| -> Result<Option<Vec<u8>>, JsError> {
                        steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                        let id = entity_id(&ctx, id, "engine.sprite.color")?;
                        Ok(api.borrow().api_sprite_color(id).map(|color| color.to_vec()))
                    },
                )?;
                table.set("_sprite_color", f)?;
            }
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let f = Function::new(
                    ctx.clone(),
                    move |ctx: Ctx<'_>,
                          id: f64,
                          r: f64,
                          g: f64,
                          b: f64,
                          a: f64|
                          -> Result<bool, JsError> {
                        steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                        let id = entity_id(&ctx, id, "engine.sprite.set_color")?;
                        Ok(api
                            .borrow_mut()
                            .api_sprite_set_color(id, r, g, b, a))
                    },
                )?;
                table.set("_sprite_set_color", f)?;
            }
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let f = Function::new(
                    ctx.clone(),
                    move |ctx: Ctx<'_>, id: f64, seconds: f64| -> Result<bool, JsError> {
                        steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                        let id = entity_id(&ctx, id, "engine.sprite.flash")?;
                        Ok(api.borrow_mut().api_sprite_flash(id, seconds as f32))
                    },
                )?;
                table.set("_sprite_flash", f)?;
            }
            {
                // `engine.fx.burst`: one display write. The shim checked the
                // argument types; the native reads the options the call
                // carried (an omitted field is undefined and reads as None),
                // and the value rules and defaults live in the engine core.
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let f = Function::new(
                    ctx.clone(),
                    move |_ctx: Ctx<'_>, x: f64, y: f64, opts: Opt<Object<'_>>| -> bool {
                        steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                        let number = |name: &str| {
                            opts.0.as_ref().and_then(|object| {
                                object.get::<_, Option<f64>>(name).ok().flatten()
                            })
                        };
                        let color = opts.0.as_ref().and_then(|object| {
                            object
                                .get::<_, Option<Vec<f64>>>("color")
                                .ok()
                                .flatten()
                                .and_then(|channels| <[f64; 4]>::try_from(channels.as_slice()).ok())
                        });
                        let options = colina_engine::FxBurstOptions {
                            count: number("count"),
                            color,
                            speed: number("speed"),
                            life: number("life"),
                            size: number("size"),
                        };
                        api.borrow_mut().api_fx_burst(x, y, Some(options))
                    },
                )?;
                table.set("_fx_burst", f)?;
            }
            {
                // `engine.audio.play`: one display write. The shim checked
                // the argument types; an omitted option is undefined here and
                // reads as None, and the value rules and defaults live in the
                // engine core.
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let f = Function::new(
                    ctx.clone(),
                    move |_ctx: Ctx<'_>, path: String, opts: Opt<Object<'_>>| -> u32 {
                        steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                        let number = |name: &str| {
                            opts.0.as_ref().and_then(|object| {
                                object.get::<_, Option<f64>>(name).ok().flatten()
                            })
                        };
                        let bus = opts.0.as_ref().and_then(|object| {
                            object.get::<_, Option<String>>("bus").ok().flatten()
                        });
                        let options = colina_engine::AudioPlayOptions {
                            volume: number("volume"),
                            pitch: number("pitch"),
                            bus: bus.map(Into::into),
                        };
                        api.borrow_mut().api_audio_play(&path, Some(options))
                    },
                )?;
                table.set("_audio_play", f)?;
            }
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let f = Function::new(ctx.clone(), move |path: String| -> u32 {
                    steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                    api.borrow_mut().api_audio_bgm(&path)
                })?;
                table.set("_audio_bgm", f)?;
            }
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let f = Function::new(ctx.clone(), move |handle: f64| -> bool {
                    steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                    api.borrow_mut().api_audio_stop(handle)
                })?;
                table.set("_audio_stop", f)?;
            }
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let f = Function::new(ctx.clone(), move |bus: String, volume: f64| -> bool {
                    steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                    api.borrow_mut().api_audio_bus(&bus, volume)
                })?;
                table.set("_audio_bus", f)?;
            }
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let counters = Rc::clone(&self.counters);
                let f = Function::new(
                    ctx.clone(),
                    move |ctx: Ctx<'_>, id: f64| -> Result<(), JsError> {
                        steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                        counters.entity_call();
                        if id.fract() != 0.0 {
                            return Err(Exception::throw_message(
                                &ctx,
                                "engine.kill: id must be an integer",
                            ));
                        }
                        // f64 -> i64 saturates; entity bits are exact for the
                        // lifetime of a real session.
                        api.borrow_mut().api_kill(id as i64);
                        Ok(())
                    },
                )?;
                table.set("kill", f)?;
            }
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let f = Function::new(ctx.clone(), move |kind: String| -> u64 {
                    // Native reads are charged too: a loop over natives must be
                    // cut by the step budget, not only by the next poll.
                    steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                    api.borrow_mut().api_count(&kind)
                })?;
                table.set("count", f)?;
            }
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let f = Function::new(ctx.clone(), move |msg: String| {
                    // A log call copies the message; charge it so a loop of
                    // large logs is cut by the budget, not by one poll's work.
                    steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                    api.borrow_mut().api_log(&msg)
                })?;
                table.set("log", f)?;
            }
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let f = Function::new(ctx.clone(), move |msg: String| {
                    // A warning call copies the message too; charge it so a
                    // loop of warnings is cut by the budget, not by one poll.
                    steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                    api.borrow_mut().api_warn(&msg)
                })?;
                table.set("warn", f)?;
            }
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let interrupted = Rc::clone(&self.interrupted);
                let f = Function::new(
                    ctx.clone(),
                    move |ctx: Ctx<'_>, domain: String, key: Value<'_>| -> Result<f64, JsError> {
                        // Native calls are charged even when they only read.
                        steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                        let key = safe_integer_key(&ctx, key, &interrupted)?;
                        Ok(api.borrow().api_rand(&domain, key))
                    },
                )?;
                table.set("rand", f)?;
            }
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let f = Function::new(ctx.clone(), move || -> u32 {
                    // Native reads are charged too: a loop over natives must be
                    // cut by the step budget, not only by the next poll.
                    steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                    api.borrow().api_tick()
                })?;
                table.set("tick", f)?;
            }
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let f = Function::new(
                    ctx.clone(),
                    move |ctx: Ctx<'_>, name: String, payload: String| -> Result<bool, JsError> {
                        steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                        if name.is_empty() {
                            return Err(Exception::throw_message(
                                &ctx,
                                "engine.emit: name must not be empty",
                            ));
                        }
                        if name.len() > ScriptEvents::MAX_NAME_BYTES {
                            return Err(Exception::throw_message(
                                &ctx,
                                &format!(
                                    "engine.emit: name is {} bytes (limit {})",
                                    name.len(),
                                    ScriptEvents::MAX_NAME_BYTES
                                ),
                            ));
                        }
                        if payload.len() > ScriptEvents::MAX_PAYLOAD_BYTES {
                            return Err(Exception::throw_message(
                                &ctx,
                                &format!(
                                    "engine.emit: payload is {} bytes (limit {})",
                                    payload.len(),
                                    ScriptEvents::MAX_PAYLOAD_BYTES
                                ),
                            ));
                        }
                        Ok(api.borrow_mut().api_emit(&name, &payload))
                    },
                )?;
                table.set("emit", f)?;
            }

            // `engine.ui.*`: three natives — one takes a parent id and JSON,
            // one takes a node id and JSON, one takes nothing and returns the
            // input batch. The shim installed below gives them their
            // script-facing shapes and checks every argument.
            let ui = Object::new(ctx.clone())?;
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let f = Function::new(
                    ctx.clone(),
                    move |ctx: Ctx<'_>, parent: f64, payload: String| -> Result<f64, JsError> {
                        steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                        let parent = node_id(&ctx, parent, "parent")?;
                        Ok(f64::from(api.borrow_mut().api_ui_add(parent, &payload)))
                    },
                )?;
                ui.set("_add", f)?;
            }
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let f = Function::new(
                    ctx.clone(),
                    move |ctx: Ctx<'_>,
                          edit: u8,
                          id: f64,
                          payload: Option<String>|
                          -> Result<bool, JsError> {
                        steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                        let edit = match edit {
                            0 => UiEdit::Style,
                            1 => UiEdit::Text,
                            2 => UiEdit::Image,
                            3 => UiEdit::Remove,
                            _ => {
                                return Err(Exception::throw_message(
                                    &ctx,
                                    "engine.ui: unknown edit",
                                ));
                            }
                        };
                        let id = node_id(&ctx, id, "id")?;
                        Ok(api.borrow_mut().api_ui_edit(edit, id, payload.as_deref()))
                    },
                )?;
                ui.set("_set", f)?;
            }
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let kit = Rc::clone(&self.kit);
                let f = Function::new(ctx.clone(), move || -> String {
                    steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                    // A batch the tick took before `update` waits here: the
                    // script's call during that update sees the same events the
                    // kit dispatches after it.
                    if let Some(batch) = kit.borrow_mut().take() {
                        return batch;
                    }
                    api.borrow_mut().api_ui_events()
                })?;
                ui.set("_events", f)?;
            }
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let f = Function::new(ctx.clone(), move || -> Vec<f64> {
                    steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                    let (w, h) = api.borrow().api_ui_viewport();
                    vec![f64::from(w), f64::from(h)]
                })?;
                ui.set("_viewport", f)?;
            }
            table.set("ui", ui)?;
            {
                // The kit reports whether it has a button or number registered:
                // with none the tick never enters the VM for a dispatch pass.
                let kit = Rc::clone(&self.kit);
                let steps = Rc::clone(&self.steps_used);
                let f = Function::new(ctx.clone(), move |active: bool| {
                    steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                    kit.borrow_mut().active = active;
                })?;
                ctx.globals().set("__colina_ui_kit_active", f)?;
            }

            // `engine.state.*`: one declaration call and typed accessor
            // natives. The shim below owns the public object; every native
            // charges the same watchdog steps as a structural call.
            let state = Object::new(ctx.clone())?;
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let f = Function::new(
                    ctx.clone(),
                    move |ctx: Ctx<'_>, json: String| -> Result<String, JsError> {
                        steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                        api.borrow_mut()
                            .api_state_declare(&json)
                            .map_err(|message| Exception::throw_message(&ctx, &message))
                    },
                )?;
                state.set("_declare", f)?;
            }
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let counters = Rc::clone(&self.counters);
                let f = Function::new(
                    ctx.clone(),
                    move |ctx: Ctx<'_>, json: String| -> Result<String, JsError> {
                        steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                        counters.entity_call();
                        api.borrow_mut()
                            .api_state_extend(&json)
                            .map_err(|message| Exception::throw_message(&ctx, &message))
                    },
                )?;
                state.set("_extend", f)?;
            }
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let f = Function::new(
                    ctx.clone(),
                    move |ctx: Ctx<'_>, field: String| -> Result<f64, JsError> {
                        steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                        read_number(&ctx, &api.borrow().api_state_read(&field), &field)
                    },
                )?;
                state.set("_readNumber", f)?;
            }
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let f = Function::new(
                    ctx.clone(),
                    move |ctx: Ctx<'_>, field: String| -> Result<bool, JsError> {
                        steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                        read_bool(&ctx, &api.borrow().api_state_read(&field), &field)
                    },
                )?;
                state.set("_readBool", f)?;
            }
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let f = Function::new(
                    ctx.clone(),
                    move |ctx: Ctx<'_>, field: String| -> Result<String, JsError> {
                        steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                        read_string(&ctx, &api.borrow().api_state_read(&field), &field)
                    },
                )?;
                state.set("_readString", f)?;
            }
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let f = Function::new(
                    ctx.clone(),
                    move |ctx: Ctx<'_>, field: String, value: Value<'_>| -> Result<(), JsError> {
                        steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                        let value = if let Some(number) = value.as_number() {
                            StateValue::Number(number)
                        } else if let Some(flag) = value.as_bool() {
                            StateValue::Bool(flag)
                        } else if let Some(text) = value.as_string() {
                            let text = text.to_string().map_err(|_| {
                                Exception::throw_message(
                                    &ctx,
                                    "engine.state: the string is not valid UTF-8",
                                )
                            })?;
                            StateValue::String(text)
                        } else {
                            return Err(Exception::throw_message(
                                &ctx,
                                &format!(
                                    "engine.state: '{}' must be a number, a boolean or a string, got {}",
                                    field,
                                    value.type_of()
                                ),
                            ));
                        };
                        api.borrow_mut()
                            .api_state_write(&field, value)
                            .map_err(|message| Exception::throw_message(&ctx, &message))
                    },
                )?;
                state.set("_write", f)?;
            }
            table.set("state", state)?;

            // `engine.anim.*`: six natives over the clip and set tables. The
            // shim installed below owns the public table; a state-changing
            // call charges the same watchdog steps as a structural call.
            let anim = Object::new(ctx.clone())?;
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let counters = Rc::clone(&self.counters);
                let f = Function::new(
                    ctx.clone(),
                    move |id: i64, key: String| -> bool {
                        steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                        counters.entity_call();
                        api.borrow_mut().api_anim_bind(id, &key)
                    },
                )?;
                anim.set("_bind", f)?;
            }
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let counters = Rc::clone(&self.counters);
                let f = Function::new(
                    ctx.clone(),
                    move |id: i64, key: String| -> bool {
                        steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                        counters.entity_call();
                        api.borrow_mut().api_anim_play(id, &key)
                    },
                )?;
                anim.set("_play", f)?;
            }
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let f = Function::new(ctx.clone(), move |id: i64| -> bool {
                    steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                    api.borrow_mut().api_anim_pause(id)
                })?;
                anim.set("_pause", f)?;
            }
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let f = Function::new(ctx.clone(), move |id: i64| -> bool {
                    steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                    api.borrow_mut().api_anim_resume(id)
                })?;
                anim.set("_resume", f)?;
            }
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let f = Function::new(ctx.clone(), move |id: i64| -> i32 {
                    // Native reads are charged too: a loop over natives must be
                    // cut by the step budget, not only by the next poll.
                    steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                    api.borrow().api_anim_frame(id)
                })?;
                anim.set("_frame", f)?;
            }
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let f = Function::new(ctx.clone(), move |id: i64| -> bool {
                    // Native reads are charged too: a loop over natives must be
                    // cut by the step budget, not only by the next poll.
                    steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                    api.borrow().api_anim_finished(id)
                })?;
                anim.set("_finished", f)?;
            }
            table.set("anim", anim)?;

            // `engine.camera.*`: one display write. The host applies the last
            // target a frame queued; the call never enters the simulation
            // digest, a snapshot or a save.
            // This deliberately overturns the CameraScript batch's "camera is
            // not charged" rule: the interpreter poll only coarsely limits how
            // many calls run between two checks, not what one call costs, so a
            // loop of camera sets could still run for a long time uncharged.
            let camera = Object::new(ctx.clone())?;
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let f = Function::new(
                    ctx.clone(),
                    move |x: f64, y: f64, zoom: Opt<f64>| -> bool {
                        // Native calls are charged even when they only write a
                        // display target: a native loop must meet the budget.
                        steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                        api.borrow_mut().api_camera_set(
                            x as f32,
                            y as f32,
                            zoom.0.map(|zoom| zoom as f32),
                        )
                    },
                )?;
                camera.set("_set", f)?;
            }
            table.set("camera", camera)?;

            // `engine.input.*`: key state and the pointer's world and screen
            // points. All read host data; none enters the simulation digest.
            // Like the camera, they are charged (the old CameraScript rule is
            // overturned: the poll bounds calls coarsely, never the cost of one
            // call).
            let input = Object::new(ctx.clone())?;
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let f = Function::new(ctx.clone(), move |code: String| -> bool {
                    // Native reads are charged too: a loop over natives must be
                    // cut by the step budget, not only by the next poll.
                    steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                    api.borrow().api_input_down(&code)
                })?;
                input.set("_down", f)?;
            }
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let f = Function::new(ctx.clone(), move || -> Option<Vec<f64>> {
                    // Native reads are charged too: a loop over natives must be
                    // cut by the step budget, not only by the next poll.
                    steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                    api.borrow()
                        .api_input_pointer()
                        .map(|(x, y)| vec![f64::from(x), f64::from(y)])
                })?;
                input.set("_pointer", f)?;
            }
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let f = Function::new(ctx.clone(), move || -> Option<Vec<f64>> {
                    // Native reads are charged too: a loop over natives must be
                    // cut by the step budget, not only by the next poll.
                    steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                    api.borrow()
                        .api_input_screen_pointer()
                        .map(|(x, y)| vec![f64::from(x), f64::from(y)])
                })?;
                input.set("_screenPointer", f)?;
            }
            table.set("input", input)?;

            // `engine.find(name)`, `engine.velocity(ids, vxs, vys)` and
            // `engine.rotation(ids, angles)`: the shim below checks argument
            // shapes; a lookup charges the same watchdog steps as a structural
            // call, a batch call once.
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let f = Function::new(ctx.clone(), move |name: String| -> i64 {
                    steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                    api.borrow_mut().api_find(&name)
                })?;
                table.set("_find", f)?;
            }
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let f = Function::new(
                    ctx.clone(),
                    move |ctx: Ctx<'_>,
                          ids: Vec<f64>,
                          vxs: Vec<f64>,
                          vys: Vec<f64>|
                          -> Result<u32, JsError> {
                        steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                        let mut id_bits = Vec::with_capacity(ids.len());
                        for (index, id) in ids.iter().enumerate() {
                            if !id.is_finite()
                                || id.fract() != 0.0
                                || id.abs() > 9_007_199_254_740_992.0
                            {
                                return Err(Exception::throw_message(
                                    &ctx,
                                    &format!(
                                        "engine.velocity: id {index} must be a safe integer ({id})"
                                    ),
                                ));
                            }
                            id_bits.push(*id as i64);
                        }
                        let mut vx = Vec::with_capacity(vxs.len());
                        for (index, value) in vxs.iter().enumerate() {
                            let narrowed = *value as f32;
                            if !value.is_finite() || !narrowed.is_finite() {
                                return Err(Exception::throw_message(
                                    &ctx,
                                    &format!(
                                        "engine.velocity: vx {index} must be finite ({value})"
                                    ),
                                ));
                            }
                            vx.push(narrowed);
                        }
                        let mut vy = Vec::with_capacity(vys.len());
                        for (index, value) in vys.iter().enumerate() {
                            let narrowed = *value as f32;
                            if !value.is_finite() || !narrowed.is_finite() {
                                return Err(Exception::throw_message(
                                    &ctx,
                                    &format!(
                                        "engine.velocity: vy {index} must be finite ({value})"
                                    ),
                                ));
                            }
                            vy.push(narrowed);
                        }
                        api.borrow_mut()
                            .api_velocity(&id_bits, &vx, &vy)
                            .map_err(|message| Exception::throw_message(&ctx, &message))
                    },
                )?;
                table.set("_velocity", f)?;
            }
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let f = Function::new(
                    ctx.clone(),
                    move |ctx: Ctx<'_>, ids: Vec<f64>, angles: Vec<f64>| -> Result<u32, JsError> {
                        steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                        let mut id_bits = Vec::with_capacity(ids.len());
                        for (index, id) in ids.iter().enumerate() {
                            if !id.is_finite()
                                || id.fract() != 0.0
                                || id.abs() > 9_007_199_254_740_992.0
                            {
                                return Err(Exception::throw_message(
                                    &ctx,
                                    &format!(
                                        "engine.rotation: id {index} must be a safe integer ({id})"
                                    ),
                                ));
                            }
                            id_bits.push(*id as i64);
                        }
                        let mut written = Vec::with_capacity(angles.len());
                        for (index, value) in angles.iter().enumerate() {
                            let narrowed = *value as f32;
                            if !value.is_finite() || !narrowed.is_finite() {
                                return Err(Exception::throw_message(
                                    &ctx,
                                    &format!(
                                        "engine.rotation: angle {index} must be finite ({value})"
                                    ),
                                ));
                            }
                            written.push(narrowed);
                        }
                        api.borrow_mut()
                            .api_rotation(&id_bits, &written)
                            .map_err(|message| Exception::throw_message(&ctx, &message))
                    },
                )?;
                table.set("_rotation", f)?;
            }
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let counters = Rc::clone(&self.counters);
                let f = Function::new(
                    ctx.clone(),
                    move |ctx: Ctx<'_>, id: f64| -> Result<Option<Vec<f64>>, JsError> {
                        steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                        let id = entity_id(&ctx, id, "engine.node")?;
                        counters.entity_call();
                        Ok(api
                            .borrow()
                            .api_node(id)
                            .map(|(x, y)| vec![f64::from(x), f64::from(y)]))
                    },
                )?;
                table.set("_node", f)?;
            }
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let counters = Rc::clone(&self.counters);
                let f = Function::new(
                    ctx.clone(),
                    move |ctx: Ctx<'_>, ids: Vec<f64>| -> Result<Vec<bool>, JsError> {
                        steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                        let mut id_bits = Vec::with_capacity(ids.len());
                        for id in ids {
                            id_bits.push(entity_id(&ctx, id, "engine.exists")?);
                        }
                        steps.set(steps.get().saturating_add(id_bits.len() as u64));
                        counters.entity_call();
                        Ok(api.borrow().api_exists(&id_bits))
                    },
                )?;
                table.set("_exists", f)?;
            }

            // `engine.collider` / `engine.overlaps` / `engine.overlaps_with`:
            // the shim below owns the public shapes and checks every argument
            // type; a query is charged like a structural call and its wall
            // time goes to the world's collision meters.
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let f = Function::new(
                    ctx.clone(),
                    move |ctx: Ctx<'_>,
                          id: f64,
                          shape: String,
                          a: Value<'_>,
                          b: Value<'_>|
                          -> Result<bool, JsError> {
                        // A refused value is charged too: the loop must meet
                        // the budget whatever the call answers.
                        steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                        let id = entity_id(&ctx, id, "engine.collider")?;
                        let a = optional_number(&ctx, &a, "engine.collider", "a")?;
                        let b = optional_number(&ctx, &b, "engine.collider", "b")?;
                        Ok(api.borrow_mut().api_collider(
                            id,
                            &shape,
                            a.map(|value| value as f32),
                            b.map(|value| value as f32),
                        ))
                    },
                )?;
                table.set("_collider", f)?;
            }
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let counters = Rc::clone(&self.counters);
                let f = Function::new(
                    ctx.clone(),
                    move |ctx: Ctx<'_>| -> Result<Vec<f64>, JsError> {
                        steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                        let ids = measure_collision_query(&api, &counters, |api| api.api_overlaps())
                            .map_err(|message| Exception::throw_message(&ctx, &message))?;
                        Ok(ids.into_iter().map(|id| id as f64).collect())
                    },
                )?;
                table.set("_overlaps", f)?;
            }
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let counters = Rc::clone(&self.counters);
                let f = Function::new(
                    ctx.clone(),
                    move |ctx: Ctx<'_>, id: f64| -> Result<Vec<f64>, JsError> {
                        steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                        let id = entity_id(&ctx, id, "engine.overlaps_with")?;
                        let ids =
                            measure_collision_query(&api, &counters, |api| api.api_overlaps_with(id))
                                .map_err(|message| Exception::throw_message(&ctx, &message))?;
                        Ok(ids.into_iter().map(|id| id as f64).collect())
                    },
                )?;
                table.set("_overlaps_with", f)?;
            }

            // `engine.swarm.spawn` / `engine.swarm.recycle`: the shim below
            // owns the public table and checks every argument type; a value
            // the engine refuses answers `false` with the engine's own
            // `engine.swarm.<call>:` log line.
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let counters = Rc::clone(&self.counters);
                let f = Function::new(
                    ctx.clone(),
                    move |ctx: Ctx<'_>,
                          profile: f64,
                          team: f64,
                          count: f64,
                          x: f64,
                          y: f64,
                          optional: Rest<Value<'_>>|
                          -> Result<bool, JsError> {
                        steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                        let call = "engine.swarm.spawn";
                        let profile = swarm_integer(&ctx, profile, call, "profileId")?;
                        let team = swarm_integer(&ctx, team, call, "team")?;
                        let count = swarm_integer(&ctx, count, call, "count")?;
                        if count > i64::from(u32::MAX) {
                            return Err(Exception::throw_message(
                                &ctx,
                                &format!("{call}: count must be at most {}", u32::MAX),
                            ));
                        }
                        steps.set(
                            steps.get()
                                + STRUCTURAL_CALL_STEPS.saturating_mul(count.max(0) as u64),
                        );
                        let cols = match optional.0.first() {
                            Some(value) => optional_number(&ctx, value, call, "cols")?,
                            None => None,
                        };
                        let cols = match cols {
                            Some(value) => Some(swarm_integer(&ctx, value, call, "cols")?),
                            None => None,
                        };
                        let gap = match optional.0.get(1) {
                            Some(value) => optional_number(&ctx, value, call, "gap")?,
                            None => None,
                        }
                        .map(|value| value as f32);
                        counters.entity_call();
                        if count < 0 {
                            api.borrow_mut().api_log(&format!(
                                "{call}: swarm count must be in 1..={MAX_SWARM_SPAWN}, got {count}"
                            ));
                            return Ok(false);
                        }
                        let cols = match cols {
                            Some(cols) if cols < 0 || cols > i64::from(u32::MAX) => {
                                api.borrow_mut().api_log(&format!(
                                    "{call}: swarm cols must be in 1..={count}, got {cols}"
                                ));
                                return Ok(false);
                            }
                            Some(cols) => Some(cols as u32),
                            None => None,
                        };
                        Ok(api.borrow_mut().api_swarm_spawn(
                            profile,
                            team,
                            count as u32,
                            x as f32,
                            y as f32,
                            cols,
                            gap,
                        ))
                    },
                )?;
                table.set("_swarm_spawn", f)?;
            }
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let counters = Rc::clone(&self.counters);
                let f = Function::new(
                    ctx.clone(),
                    move |ctx: Ctx<'_>, team: Value<'_>| -> Result<bool, JsError> {
                        steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                        let call = "engine.swarm.recycle";
                        let team = optional_number(&ctx, &team, call, "team")?;
                        let team = match team {
                            Some(value) => Some(swarm_integer(&ctx, value, call, "team")?),
                            None => None,
                        };
                        counters.entity_call();
                        let team = match team {
                            Some(integer) => {
                                if integer != 0 && integer != 1 {
                                    api.borrow_mut().api_log(&format!(
                                        "{call}: swarm team must be 0 or 1, got {integer}"
                                    ));
                                    return Ok(false);
                                }
                                Some(integer as u8)
                            }
                            None => None,
                        };
                        let recycled = api.borrow_mut().api_swarm_recycle(team);
                        steps.set(
                            steps.get()
                                + STRUCTURAL_CALL_STEPS.saturating_mul(1 + recycled as u64),
                        );
                        Ok(true)
                    },
                )?;
                table.set("_swarm_recycle", f)?;
            }
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let counters = Rc::clone(&self.counters);
                let f = Function::new(
                    ctx.clone(),
                    move |ctx: Ctx<'_>, profile: f64| -> Result<bool, JsError> {
                        steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                        let call = "engine.swarm.track";
                        let profile = swarm_integer(&ctx, profile, call, "profileId")?;
                        counters.entity_call();
                        Ok(api.borrow_mut().api_swarm_track(profile))
                    },
                )?;
                table.set("_swarm_track", f)?;
            }
            {
                // `engine.swarm.variant(baseId, overridesJson) -> id`: the shim
                // below checks every argument shape and sends overrides as
                // JSON; the native parses it fail-soft (bad JSON answers 0 with
                // one log line) and charges one structural step and one entity
                // call once the types pass.
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let counters = Rc::clone(&self.counters);
                let f = Function::new(
                    ctx.clone(),
                    move |ctx: Ctx<'_>, base: f64, overrides: String| -> Result<i64, JsError> {
                        steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                        let call = "engine.swarm.variant";
                        let base = swarm_integer(&ctx, base, call, "baseId")?;
                        counters.entity_call();
                        let overrides = match SwarmProfileOverrides::from_json(&overrides) {
                            Ok(overrides) => overrides,
                            Err(reason) => {
                                api.borrow_mut().api_log(&format!("{call}: {reason}"));
                                return Ok(0);
                            }
                        };
                        Ok(api.borrow_mut().api_swarm_variant(base, &overrides))
                    },
                )?;
                table.set("_swarm_variant", f)?;
            }
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let f = Function::new(ctx.clone(), move || -> JsSwarmStats {
                    steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                    JsSwarmStats(api.borrow_mut().api_swarm_stats())
                })?;
                table.set("_swarm_stats", f)?;
            }
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let f = Function::new(
                    ctx.clone(),
                    move |ctx: Ctx<'_>, profile: f64| -> Result<JsSwarmProfileStats, JsError> {
                        steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                        let call = "engine.swarm.stats";
                        let profile = swarm_integer(&ctx, profile, call, "profileId")?;
                        Ok(JsSwarmProfileStats(
                            api.borrow_mut().api_swarm_profile_stats(profile),
                        ))
                    },
                )?;
                table.set("_swarm_profile_stats", f)?;
            }
            {
                // `engine.swarm.state(slot, valuesJson)`: the shim checked the
                // slot type and values shape; the native checks the slot is an
                // integer and the engine validates the values.
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let counters = Rc::clone(&self.counters);
                let f = Function::new(
                    ctx.clone(),
                    move |ctx: Ctx<'_>, slot: f64, values: String| -> Result<bool, JsError> {
                        steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                        let call = "engine.swarm.state";
                        let slot = swarm_integer(&ctx, slot, call, "slot")?;
                        counters.entity_call();
                        Ok(api.borrow_mut().api_swarm_status(slot, &values))
                    },
                )?;
                table.set("_swarm_state", f)?;
            }
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let counters = Rc::clone(&self.counters);
                let f = Function::new(
                    ctx.clone(),
                    move |ctx: Ctx<'_>,
                          filter: String,
                          slot: f64,
                          ticks: f64|
                          -> Result<u64, JsError> {
                        steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                        let call = "engine.swarm.apply";
                        let slot = swarm_integer(&ctx, slot, call, "slot")?;
                        let ticks = swarm_integer(&ctx, ticks, call, "ticks")?;
                        counters.entity_call();
                        let count = api.borrow_mut().api_swarm_apply(&filter, slot, ticks);
                        steps.set(steps.get().saturating_add(count as u64));
                        Ok(count as u64)
                    },
                )?;
                table.set("_swarm_apply", f)?;
            }
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let counters = Rc::clone(&self.counters);
                let f = Function::new(
                    ctx.clone(),
                    move |ctx: Ctx<'_>, filter: String, slot: Value<'_>| -> Result<u64, JsError> {
                        steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                        let call = "engine.swarm.clear";
                        let slot = optional_number(&ctx, &slot, call, "slot")?;
                        let slot = match slot {
                            Some(value) => Some(swarm_integer(&ctx, value, call, "slot")?),
                            None => None,
                        };
                        counters.entity_call();
                        let count = api.borrow_mut().api_swarm_clear(&filter, slot);
                        steps.set(steps.get().saturating_add(count as u64));
                        Ok(count as u64)
                    },
                )?;
                table.set("_swarm_clear", f)?;
            }
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let counters = Rc::clone(&self.counters);
                let f = Function::new(
                    ctx.clone(),
                    move |ctx: Ctx<'_>,
                          filter: String,
                          damage: f64,
                          pct: f64,
                          damage_type: f64,
                          by: f64,
                          by_team: f64|
                          -> Result<u64, JsError> {
                        steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                        let call = "engine.swarm.hit";
                        let damage_type = swarm_integer(&ctx, damage_type, call, "damageType")?;
                        let by = swarm_integer(&ctx, by, call, "by")?;
                        let by_team = swarm_integer(&ctx, by_team, call, "byTeam")?;
                        counters.entity_call();
                        let count = api.borrow_mut().api_swarm_hit(
                            &filter,
                            damage,
                            pct,
                            damage_type,
                            by,
                            by_team,
                        );
                        steps.set(steps.get().saturating_add(count as u64));
                        Ok(count as u64)
                    },
                )?;
                table.set("_swarm_hit", f)?;
            }
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let counters = Rc::clone(&self.counters);
                let f = Function::new(
                    ctx.clone(),
                    move |filter: String, damage: f64, pct: f64| -> u64 {
                        steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                        counters.entity_call();
                        let count = api
                            .borrow_mut()
                            .api_swarm_heal(&filter, damage, pct);
                        steps.set(steps.get().saturating_add(count as u64));
                        count as u64
                    },
                )?;
                table.set("_swarm_heal", f)?;
            }
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let counters = Rc::clone(&self.counters);
                let f = Function::new(ctx.clone(), move |filter: String| -> String {
                    steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                    counters.entity_call();
                    api.borrow_mut().api_swarm_query(&filter)
                })?;
                table.set("_swarm_query", f)?;
            }
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let counters = Rc::clone(&self.counters);
                let f = Function::new(
                    ctx.clone(),
                    move |ctx: Ctx<'_>, team: f64, radius: f64| -> Result<String, JsError> {
                        steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                        let team =
                            swarm_integer(&ctx, team, "engine.swarm.densest", "team")?;
                        counters.entity_call();
                        Ok(api.borrow_mut().api_swarm_densest(team, radius))
                    },
                )?;
                table.set("_swarm_densest", f)?;
            }
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let counters = Rc::clone(&self.counters);
                let f = Function::new(
                    ctx.clone(),
                    move |ctx: Ctx<'_>, cursor: f64, limit: Opt<f64>| -> Result<
                        JsSwarmEvents,
                        JsError,
                    > {
                        steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                        let cursor =
                            swarm_integer(&ctx, cursor, "engine.swarm.events", "cursor")?;
                        let limit = match limit.0 {
                            Some(limit) => Some(swarm_integer(
                                &ctx,
                                limit,
                                "engine.swarm.events",
                                "limit",
                            )?),
                            None => None,
                        };
                        counters.entity_call();
                        let (json, count) = api.borrow_mut().api_swarm_events(cursor, limit);
                        steps.set(steps.get().saturating_add(count as u64));
                        Ok(JsSwarmEvents { json, count })
                    },
                )?;
                table.set("_swarm_events", f)?;
            }
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let counters = Rc::clone(&self.counters);
                let f = Function::new(
                    ctx.clone(),
                    move |ctx: Ctx<'_>, id: f64| -> Result<String, JsError> {
                        steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                        let id = entity_id(&ctx, id, "engine.swarm.profile")?;
                        counters.entity_call();
                        Ok(api.borrow_mut().api_swarm_profile(id))
                    },
                )?;
                table.set("_swarm_profile", f)?;
            }
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let counters = Rc::clone(&self.counters);
                let f = Function::new(
                    ctx.clone(),
                    move |ctx: Ctx<'_>, id: f64| -> Result<Vec<f64>, JsError> {
                        steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                        let id = entity_id(&ctx, id, "engine.swarm.lineage")?;
                        counters.entity_call();
                        let ids = api.borrow_mut().api_swarm_lineage(id);
                        steps.set(steps.get().saturating_add(ids.len() as u64));
                        Ok(ids.into_iter().map(|id| id as f64).collect())
                    },
                )?;
                table.set("_swarm_lineage", f)?;
            }

            // `engine.user.*`: six per-entity component natives. The shim
            // below owns the public table and checks every argument type; each
            // native charges the structural step budget whether it accepts or
            // refuses, and a refusal answers `false` with the engine's own
            // `engine.user:` log line.
            let user = Object::new(ctx.clone())?;
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let f = Function::new(
                    ctx.clone(),
                    move |name: String, defaults: String| -> bool {
                        steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                        api.borrow_mut().api_user_declare(&name, &defaults)
                    },
                )?;
                user.set("_declare", f)?;
            }
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let f = Function::new(
                    ctx.clone(),
                    move |ctx: Ctx<'_>,
                          id: f64,
                          name: String,
                          values: Value<'_>|
                          -> Result<bool, JsError> {
                        steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                        let id = entity_id(&ctx, id, "engine.user.attach")?;
                        let values = user_values(&ctx, &values, "engine.user.attach")?;
                        Ok(api
                            .borrow_mut()
                            .api_user_attach(id, &name, values.as_deref()))
                    },
                )?;
                user.set("_attach", f)?;
            }
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let f = Function::new(
                    ctx.clone(),
                    move |ctx: Ctx<'_>, id: f64, name: String| -> Result<bool, JsError> {
                        steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                        let id = entity_id(&ctx, id, "engine.user.detach")?;
                        Ok(api.borrow_mut().api_user_detach(id, &name))
                    },
                )?;
                user.set("_detach", f)?;
            }
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let f = Function::new(
                    ctx.clone(),
                    move |ctx: Ctx<'_>, id: f64, name: String| -> Result<bool, JsError> {
                        steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                        let id = entity_id(&ctx, id, "engine.user.has")?;
                        Ok(api.borrow().api_user_has(id, &name))
                    },
                )?;
                user.set("_has", f)?;
            }
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let f = Function::new(
                    ctx.clone(),
                    move |ctx: Ctx<'_>,
                          id: f64,
                          name: String,
                          field: String|
                          -> Result<Option<JsUserValue>, JsError> {
                        // A read is charged too: a loop over gets must meet
                        // the budget, not only the next poll.
                        steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                        let id = entity_id(&ctx, id, "engine.user.get")?;
                        Ok(api.borrow().api_user_get(id, &name, &field).map(
                            |value| match value {
                                UserValue::Number(number) => JsUserValue::Number(number),
                                UserValue::Bool(flag) => JsUserValue::Bool(flag),
                                UserValue::String(text) => JsUserValue::String(text.into()),
                            },
                        ))
                    },
                )?;
                user.set("_get", f)?;
            }
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let f = Function::new(
                    ctx.clone(),
                    move |ctx: Ctx<'_>,
                          id: f64,
                          name: String,
                          field: String,
                          value: Value<'_>|
                          -> Result<bool, JsError> {
                        steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                        let id = entity_id(&ctx, id, "engine.user.set")?;
                        let value = user_value(&ctx, &value, "engine.user.set", &field)?;
                        Ok(api.borrow_mut().api_user_set(id, &name, &field, value))
                    },
                )?;
                user.set("_set", f)?;
            }
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let counters = Rc::clone(&self.counters);
                let f = Function::new(
                    ctx.clone(),
                    move |ctx: Ctx<'_>, id: f64, schema: String| -> Result<String, JsError> {
                        steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                        let id = entity_id(&ctx, id, "engine.user.raw")?;
                        counters.entity_call();
                        Ok(api
                            .borrow()
                            .api_user_raw(id, &schema)
                            .unwrap_or_else(|| "null".to_owned()))
                    },
                )?;
                user.set("_raw", f)?;
            }
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let counters = Rc::clone(&self.counters);
                let f = Function::new(
                    ctx.clone(),
                    move |ctx: Ctx<'_>,
                          schema: String,
                          field: String,
                          value: Value<'_>|
                          -> Result<Vec<f64>, JsError> {
                        steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                        let call = "engine.user.find";
                        let value = user_value(&ctx, &value, call, "value")?;
                        counters.entity_call();
                        let ids = api.borrow().api_user_find(&schema, &field, &value);
                        steps.set(steps.get().saturating_add(ids.len() as u64));
                        Ok(ids.into_iter().map(|id| id as f64).collect())
                    },
                )?;
                user.set("_find", f)?;
            }
            table.set("user", user)?;

            // `engine.data.*`: one lookup native. The shim below owns the
            // public table and checks the path type; the native charges the
            // structural step budget plus the returned text in 16-byte units.
            let data = Object::new(ctx.clone())?;
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let f = Function::new(ctx.clone(), move |path: String| -> String {
                    let result = api.borrow_mut().api_data_table(&path);
                    steps.set(
                        steps.get() + STRUCTURAL_CALL_STEPS + (result.len() as u64) / 16,
                    );
                    result
                })?;
                data.set("_table", f)?;
            }
            table.set("data", data)?;

            // `engine.prefab.spawn(path, x, y)`: one spawn native; the shim
            // owns the public table and its argument type checks.
            let prefab = Object::new(ctx.clone())?;
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let counters = Rc::clone(&self.counters);
                let f = Function::new(
                    ctx.clone(),
                    move |path: String, x: f64, y: f64| -> i64 {
                        let (id, nodes) = api
                            .borrow_mut()
                            .api_prefab_spawn(&path, x as f32, y as f32);
                        steps.set(
                            steps.get() + STRUCTURAL_CALL_STEPS + u64::from(nodes),
                        );
                        counters.entity_call();
                        id
                    },
                )?;
                prefab.set("_spawn", f)?;
            }
            table.set("prefab", prefab)?;

            // `engine.scene.load(path)`: one switch-request native; the shim
            // owns the public table and the path type check.
            let scene = Object::new(ctx.clone())?;
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let f = Function::new(ctx.clone(), move |path: String| -> bool {
                    steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                    api.borrow_mut().api_scene_load(&path)
                })?;
                scene.set("_load", f)?;
            }
            table.set("scene", scene)?;

            // `engine.tile.*`: three read-only queries over the live Tilemap
            // and the world's tile set store; the shim owns the public shapes
            // and checks every argument type.
            let tile = Object::new(ctx.clone())?;
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let f = Function::new(
                    ctx.clone(),
                    move |ctx: Ctx<'_>, id: f64, x: f64, y: f64| -> Result<bool, JsError> {
                        steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                        let id = entity_id(&ctx, id, "engine.tile.blocked")?;
                        let x = swarm_integer(&ctx, x, "engine.tile.blocked", "x")?;
                        let y = swarm_integer(&ctx, y, "engine.tile.blocked", "y")?;
                        Ok(api.borrow().api_tile_blocked(id, x, y))
                    },
                )?;
                tile.set("_blocked", f)?;
            }
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let f = Function::new(
                    ctx.clone(),
                    move |ctx: Ctx<'_>,
                          id: f64,
                          world_x: f64,
                          world_y: f64|
                          -> Result<bool, JsError> {
                        steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                        let id = entity_id(&ctx, id, "engine.tile.blockedAt")?;
                        Ok(api.borrow().api_tile_blocked_at(
                            id,
                            world_x as f32,
                            world_y as f32,
                        ))
                    },
                )?;
                tile.set("_blockedAt", f)?;
            }
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let f = Function::new(
                    ctx.clone(),
                    move |ctx: Ctx<'_>, id: f64| -> Result<Option<Vec<f64>>, JsError> {
                        steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                        let id = entity_id(&ctx, id, "engine.tile.size")?;
                        Ok(api
                            .borrow()
                            .api_tile_size(id)
                            .map(|(w, h)| vec![f64::from(w), f64::from(h)]))
                    },
                )?;
                tile.set("_size", f)?;
            }
            table.set("tile", tile)?;

            ctx.globals().set("engine", table.clone())?;
            crate::soa::install_shim(&ctx)?;
            ctx.eval::<(), _>(EMIT_SHIM)?;
            ctx.eval::<(), _>(UI_SHIM)?;
            // The kit sits on the public UI table the shim just built; it is
            // in place before any project script runs.
            ctx.eval::<(), _>(UI_KIT_JS)?;
            ctx.eval::<(), _>(STATE_SHIM)?;
            ctx.eval::<(), _>(ANIM_SHIM)?;
            ctx.eval::<(), _>(CAMERA_SHIM)?;
            ctx.eval::<(), _>(INPUT_SHIM)?;
            ctx.eval::<(), _>(SPRITE_SHIM)?;
            ctx.eval::<(), _>(FX_SHIM)?;
            ctx.eval::<(), _>(AUDIO_SHIM)?;
            ctx.eval::<(), _>(COLLISION_SHIM)?;
            ctx.eval::<(), _>(USER_SHIM)?;
            ctx.eval::<(), _>(SWARM_SHIM)?;
            ctx.eval::<(), _>(DATA_SHIM)?;
            ctx.eval::<(), _>(PREFAB_SHIM)?;
            ctx.eval::<(), _>(SCENE_SHIM)?;
            ctx.eval::<(), _>(TILE_SHIM)?;
            // Every shim has built its table: an unbound string member names
            // itself in a TypeError at the call site, while existing members
            // and symbol lookups pass through to the table unchanged.
            let handler = ProxyHandler::new(ctx.clone())?.with_getter(
                |target: ProxyTarget<'_>,
                 property: ProxyProperty<'_>,
                 _receiver: ProxyReceiver<'_>|
                 -> JsResult<Value<'_>> {
                    let key = property.0.clone();
                    if !property.is_symbol() && !target.0.contains_key(key.clone())? {
                        let name = property.to_string()?;
                        return Err(Exception::throw_type(
                            target.0.ctx(),
                            &format!("engine.{name} is not a function"),
                        ));
                    }
                    target.0.get::<_, Value>(key)
                },
            )?;
            let engine = Proxy::new(ctx.clone(), table, handler)?;
            ctx.globals().set("engine", engine)?;
            Ok(())
        })
    }

    /// Bind `engine.save.*` to the AppSim's save channel. A separate entry
    /// from [`QuickJsVm::bind_api`] because the channel is host state, not
    /// world state: the store native snapshots the world it borrows, and
    /// `load` only queues (the binding applies the bytes at a tick boundary).
    /// Every native charges the same watchdog steps as a structural call,
    /// refusals included. A UI preview session refuses all three calls after
    /// the argument checks (slot shape, label length) and before the request
    /// queue and the digest work: `store` and `load` answer `false`, `list`
    /// an empty table, nothing is queued, each call counts, and the first
    /// refusal per call writes one English line (`refuse_in_preview`) so a
    /// per-tick caller cannot flood the log. A script error the preview shares
    /// with Play (a long label) is still reported as such.
    pub(crate) fn bind_save(
        &self,
        engine: &Rc<RefCell<EngineWorld>>,
        save: Rc<RefCell<SaveState>>,
    ) -> Result<(), JsError> {
        self.enter(|ctx| {
            let table = Object::new(ctx.clone())?;
            {
                let api = Rc::clone(engine);
                let steps = Rc::clone(&self.steps_used);
                let save = Rc::clone(&save);
                let f = Function::new(
                    ctx.clone(),
                    move |ctx: Ctx<'_>, slot: f64, label: String| -> Result<bool, JsError> {
                        steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                        let slot = save_slot(&ctx, slot, "engine.save.store")?;
                        if label.len() > MAX_SAVE_LABEL_BYTES {
                            api.borrow_mut().api_log(&format!(
                                "engine.save.store: label is {} bytes (limit {MAX_SAVE_LABEL_BYTES})",
                                label.len()
                            ));
                            return Ok(false);
                        }
                        let mut state = save.borrow_mut();
                        if state.ui_preview {
                            refuse_in_preview(
                                &api,
                                &mut state.refusals.store,
                                "engine.save.store: refused, a UI preview session does not write saves",
                            );
                            return Ok(false);
                        }
                        let tick = api.borrow().api_tick();
                        if state.last_store_tick == Some(tick) {
                            api.borrow_mut().api_log("engine.save.store: one save per tick");
                            return Ok(false);
                        }
                        if state.requests.len() >= MAX_SAVE_REQUESTS {
                            api.borrow_mut().api_log(&format!(
                                "engine.save.store: the request queue is full (limit {MAX_SAVE_REQUESTS})"
                            ));
                            return Ok(false);
                        }
                        let Some(src) = state.script_src.clone() else {
                            api.borrow_mut()
                                .api_log("engine.save.store: no script source to digest");
                            return Ok(false);
                        };
                        // One synchronous body generation: the world as this
                        // callback sees it, packed with the running script's
                        // digest. The host only moves the bytes.
                        let body = match api.borrow().save_body() {
                            Ok(body) => body,
                            Err(err) => {
                                api.borrow_mut().api_log(&format!("engine.save.store: {err}"));
                                return Ok(false);
                            }
                        };
                        let table_digest = api.borrow().table_snapshot_digest();
                        let bytes = match pack_save(&body, script_digest(&src), table_digest) {
                            Ok(bytes) => bytes,
                            Err(err) => {
                                api.borrow_mut().api_log(&format!("engine.save.store: {err}"));
                                return Ok(false);
                            }
                        };
                        state.requests.push(SaveRequest::Store {
                            slot,
                            label,
                            bytes,
                        });
                        state.last_store_tick = Some(tick);
                        Ok(true)
                    },
                )?;
                table.set("_store", f)?;
            }
            {
                let api = Rc::clone(engine);
                let steps = Rc::clone(&self.steps_used);
                let save = Rc::clone(&save);
                let f = Function::new(
                    ctx.clone(),
                    move |ctx: Ctx<'_>, slot: f64| -> Result<bool, JsError> {
                        steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                        let slot = save_slot(&ctx, slot, "engine.save.load")?;
                        {
                            let mut state = save.borrow_mut();
                            if state.ui_preview {
                                refuse_in_preview(
                                    &api,
                                    &mut state.refusals.load,
                                    "engine.save.load: refused, a UI preview session does not load saves",
                                );
                                return Ok(false);
                            }
                        }
                        let mut state = save.borrow_mut();
                        if !state.slots.iter().any(|entry| entry.slot == slot) {
                            api.borrow_mut()
                                .api_log(&format!("engine.save.load: slot {slot} is empty"));
                            return Ok(false);
                        }
                        if state.requests.len() >= MAX_SAVE_REQUESTS {
                            api.borrow_mut().api_log(&format!(
                                "engine.save.load: the request queue is full (limit {MAX_SAVE_REQUESTS})"
                            ));
                            return Ok(false);
                        }
                        state.requests.push(SaveRequest::Load { slot });
                        Ok(true)
                    },
                )?;
                table.set("_load", f)?;
            }
            {
                let api = Rc::clone(engine);
                let steps = Rc::clone(&self.steps_used);
                let save = Rc::clone(&save);
                let f = Function::new(ctx.clone(), move || -> String {
                    steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                    let mut state = save.borrow_mut();
                    if state.ui_preview {
                        refuse_in_preview(
                            &api,
                            &mut state.refusals.list,
                            "engine.save.list: refused, a UI preview session lists no saves",
                        );
                        return "[]".to_string();
                    }
                    save_slots_json(&state.slots)
                })?;
                table.set("_list", f)?;
            }
            let engine_table: Object = ctx.globals().get("engine")?;
            engine_table.set("save", table)?;
            ctx.eval::<(), _>(SAVE_SHIM)?;
            Ok(())
        })
    }

    /// Bind `engine.prefs.*` to the AppSim's prefs channel. A separate entry
    /// like [`QuickJsVm::bind_save`] because the table is host state, not
    /// world state. Every native charges the same watchdog steps as a
    /// structural call. Reads see a pending write before the confirmed table:
    /// `get` answers the value as JSON text (`null` for a missing key) and
    /// `keys` the ascending union as a JSON array. A UI preview session still
    /// reads and lists; only `set` is refused (see [`prefs_set`]), so a
    /// preview never writes the host table.
    pub(crate) fn bind_prefs(
        &self,
        engine: &Rc<RefCell<EngineWorld>>,
        prefs: Rc<RefCell<PrefsState>>,
        outbox: Rc<RefCell<Vec<PrefWrite>>>,
    ) -> Result<(), JsError> {
        self.enter(|ctx| {
            let table = Object::new(ctx.clone())?;
            {
                let steps = Rc::clone(&self.steps_used);
                let prefs = Rc::clone(&prefs);
                let f = Function::new(ctx.clone(), move |key: String| -> String {
                    steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                    let prefs = prefs.borrow();
                    let value = prefs
                        .pending
                        .iter()
                        .find(|write| write.key == key)
                        .map(|write| &write.value)
                        .or_else(|| prefs.confirmed.get(&key));
                    match value {
                        Some(value) => pref_value_json(value),
                        None => "null".to_string(),
                    }
                })?;
                table.set("_get", f)?;
            }
            {
                let api = Rc::clone(engine);
                let steps = Rc::clone(&self.steps_used);
                let prefs = Rc::clone(&prefs);
                let outbox = Rc::clone(&outbox);
                let f = Function::new(ctx.clone(), move |key: String, value: bool| -> bool {
                    steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                    prefs_set(
                        &api,
                        &mut prefs.borrow_mut(),
                        &mut outbox.borrow_mut(),
                        key,
                        PrefValue::Bool(value),
                    )
                })?;
                table.set("_setBool", f)?;
            }
            {
                let api = Rc::clone(engine);
                let steps = Rc::clone(&self.steps_used);
                let prefs = Rc::clone(&prefs);
                let outbox = Rc::clone(&outbox);
                let f = Function::new(ctx.clone(), move |key: String, value: f64| -> bool {
                    steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                    prefs_set(
                        &api,
                        &mut prefs.borrow_mut(),
                        &mut outbox.borrow_mut(),
                        key,
                        PrefValue::Number(value),
                    )
                })?;
                table.set("_setNumber", f)?;
            }
            {
                let api = Rc::clone(engine);
                let steps = Rc::clone(&self.steps_used);
                let prefs = Rc::clone(&prefs);
                let outbox = Rc::clone(&outbox);
                let f = Function::new(ctx.clone(), move |key: String, value: String| -> bool {
                    steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                    prefs_set(
                        &api,
                        &mut prefs.borrow_mut(),
                        &mut outbox.borrow_mut(),
                        key,
                        PrefValue::Text(value),
                    )
                })?;
                table.set("_setText", f)?;
            }
            {
                let steps = Rc::clone(&self.steps_used);
                let prefs = Rc::clone(&prefs);
                let f = Function::new(ctx.clone(), move || -> String {
                    steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                    prefs_keys_json(&prefs.borrow())
                })?;
                table.set("_keys", f)?;
            }
            let engine_table: Object = ctx.globals().get("engine")?;
            engine_table.set("prefs", table)?;
            ctx.eval::<(), _>(PREFS_SHIM)?;
            Ok(())
        })
    }

    /// Bind the native half of `engine.positions()` (column-store lending channel); the JS wrapper
    /// lives in the shim (installed by bind_api). Returns () — view assembly stays in JS.
    pub fn bind_positions(&self, engine: &Rc<RefCell<EngineWorld>>) -> Result<(), JsError> {
        self.enter(|ctx| {
            let engine = Rc::clone(engine);
            // Native calls are charged even when they only lend: a loop of
            // positions() must meet the budget, not the poll between lends.
            let steps = Rc::clone(&self.steps_used);
            let f = Function::new(ctx.clone(), move |ctx: Ctx<'_>| {
                steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                positions_impl(ctx, &engine)
            })?;
            ctx.globals().set("__colina_positions_impl", f)?;
            Ok(())
        })
    }

    /// ctx window (host facilities: shim/lending follow-up; no user code — used by the lending protocol).
    pub fn with_ctx<R>(&self, f: impl FnOnce(&Ctx<'_>) -> R) -> R {
        self.enter(|ctx| f(&ctx))
    }

    /// Whether the UI kit has a button or number registered. The tick skips
    /// its dispatch entry (no VM entry at all) while this is false.
    pub(crate) fn ui_kit_active(&self) -> bool {
        self.kit.borrow().active
    }

    /// Hold the batch the tick took before `update` for the script's next
    /// `engine.ui.events()` call.
    pub(crate) fn preserve_ui_events(&self, batch: String) {
        self.kit.borrow_mut().preserve(batch);
    }

    /// Forget the preserved batches (a cleared UI context).
    pub(crate) fn clear_ui_events(&self) {
        self.kit.borrow_mut().preserved.clear();
    }

    /// Run the kit's dispatch pass over one batch: the ids a remove took out
    /// since the last pass, the click callbacks, then the number refresh. The
    /// kit collects a user callback throw and rethrows it after the rest of
    /// the pass, so this is one script failure (red text plus a fuse strike)
    /// and no callback starves a later one.
    pub(crate) fn dispatch_ui_kit(&self, batch: &str, removed: &str) -> Result<(), ScriptError> {
        self.call_strs("__colina_ui_kit_dispatch", batch, removed)
    }

    /// Call a global script function with two string arguments. The UI kit
    /// dispatch entry is the only caller; errors take the same describe chain
    /// as [`QuickJsVm::call`].
    fn call_strs(&self, name: &str, first: &str, second: &str) -> Result<(), ScriptError> {
        self.enter(|ctx| {
            let globals = ctx.globals();
            let func: Option<Function> = match globals.get(name) {
                Ok(func) => func,
                Err(err) => {
                    let failure = self.failure(&ctx, err);
                    // A non-throw error must not leave a pending exception.
                    if ctx.has_exception() {
                        let _ = ctx.catch();
                    }
                    return Err(failure);
                }
            };
            if let Some(func) = func {
                if let Err(err) = func.call::<_, ()>((first, second)) {
                    return Err(self.failure(&ctx, err));
                }
            }
            Ok(())
        })
    }

    /// Evaluate an expression to an f64 result (test/diagnostic; errors use the same describe chain).
    pub fn eval_f64(&self, code: &str) -> Result<f64, String> {
        self.enter(|ctx| match ctx.eval::<f64, _>(code) {
            Ok(v) => Ok(v),
            Err(err) => Err(self.failure(&ctx, err).message),
        })
    }

    /// Evaluate a script (defines globals; does not call anything).
    pub fn eval(&self, code: &str) -> Result<(), ScriptError> {
        self.enter(|ctx| match ctx.eval::<(), _>(code) {
            Ok(()) => Ok(()),
            Err(err) => Err(self.failure(&ctx, err)),
        })
    }

    /// Call a global JS function `name(seconds)` if it exists. The argument is
    /// f64 end to end: a fixed-step dt arrives exact, and a host-measured
    /// suspend gap keeps its bits.
    pub fn call(&self, name: &str, seconds: f64) -> Result<(), ScriptError> {
        self.enter(|ctx| {
            let globals = ctx.globals();
            let func: Option<Function> = match globals.get(name) {
                Ok(func) => func,
                // A throwing getter is a script throw, not a missing callback:
                // describe it while the pending exception is still set, then
                // report it through failure() so it is red text and counts
                // toward the fuse. Swallowing it would skip the callback every
                // frame and leave the exception pending for the next entry.
                Err(err) => {
                    let failure = self.failure(&ctx, err);
                    // failure() takes the exception on the script-throw path;
                    // a non-throw error must not leave a pending one either.
                    if ctx.has_exception() {
                        let _ = ctx.catch();
                    }
                    return Err(failure);
                }
            };
            if let Some(func) = func {
                if let Err(err) = func.call::<_, ()>((seconds,)) {
                    return Err(self.failure(&ctx, err));
                }
            }
            Ok(())
        })
    }
}

/// Error -> description string: throws via `describe_exception`; others (memory/stack) keep Debug.
fn describe_err(js: &Ctx<'_>, err: JsError) -> String {
    match err {
        JsError::Exception => describe_exception(js),
        other => format!("{other:?}"),
    }
}

/// Take and describe the pending exception (fail-soft prototype port). Any failing step yields a
/// placeholder note; no panic, no lost count. JS-side try/catch self-defends: a message/toString that
/// throws again is swallowed in JS, the outer eval does not fail, no pending exception dangles.
fn describe_exception(js: &Ctx<'_>) -> String {
    let v = js.catch();
    if js.globals().set("__colina_exc", v).is_err() {
        return "<exception stash failed, unreadable>".into();
    }
    let described = js.eval::<String, _>(
        r#"(() => { const e = globalThis.__colina_exc;
            try {
                if (!(e && e.message !== undefined)) return String(e);
                const head = `${e.name ?? "Error"}: ${e.message}`;
                let stack;
                try { stack = e.stack; } catch { return head; }
                if (typeof stack !== "string") return head;
                const frames = stack.split("\n").map((line) => line.trim())
                    .filter((line) => line.length > 0);
                if (frames.length === 0) return head;
                let frame = frames[0];
                const at = /^at\s+(.*)$/.exec(frame);
                if (at !== null) frame = at[1];
                const open = frame.lastIndexOf("(");
                if (open >= 0 && frame.endsWith(")")) frame = frame.slice(open + 1, -1);
                const loc = /^(.*):(\d+):(\d+)$/.exec(frame);
                if (loc === null) return head;
                return `${head} at ${loc[1]}:${loc[2]}:${loc[3]}\n` + frames.slice(0, 8).join("\n");
            } catch {
                try { return String(e); } catch { return "<exception not printable>"; }
            } })()"#,
    );
    // The describe snippet is itself a script eval. If it is cut — an entry
    // that failed right at the step budget — its own exception must not stay pending.
    if js.has_exception() {
        let _ = js.catch();
    }
    described.unwrap_or_else(|_| "<exception not printable>".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::app::AppSim;
    use colina_engine::components::Team;

    /// The range check alone admits fractions while the error text promises an
    /// integer; the native rejects them even when the shim is bypassed.
    #[test]
    fn node_id_rejects_fractional_values() {
        let rt = Runtime::new().unwrap();
        let ctx = Context::full(&rt).unwrap();
        ctx.with(|ctx| {
            assert_eq!(node_id(&ctx, 0.0, "parent").unwrap(), 0);
            assert_eq!(node_id(&ctx, 7.0, "parent").unwrap(), 7);
            assert_eq!(node_id(&ctx, f64::from(u32::MAX), "id").unwrap(), u32::MAX);
            for value in [1.5, -0.5, f64::NAN, f64::INFINITY, -1.0, 4_294_967_296.0] {
                assert!(
                    node_id(&ctx, value, "id").is_err(),
                    "{value} must be refused"
                );
                let _ = ctx.catch();
            }
        });
    }

    #[test]
    fn sprite_surface_rejects_argument_types_with_english_throws() {
        let mut sim = AppSim::boot("globalThis.hero = engine.spawn('player', 100, 100);");
        for (snippet, needle) in [
            (
                "engine.sprite.color('7')",
                "engine.sprite.color: id must be a number",
            ),
            (
                "engine.sprite.color(1.5)",
                "engine.sprite.color: id must be an integer",
            ),
            (
                "engine.sprite.set_color(hero, '1', 2, 3, 4)",
                "engine.sprite.set_color: r must be a number",
            ),
            (
                "engine.sprite.set_color(hero, 1, 2, 3, '4')",
                "engine.sprite.set_color: a must be a number",
            ),
            (
                "engine.sprite.flash(hero, '0.1')",
                "engine.sprite.flash: seconds must be a number",
            ),
            (
                "engine.sprite.flash(1.5, 0.1)",
                "engine.sprite.flash: id must be an integer",
            ),
        ] {
            let error = sim.eval_script(snippet).expect_err(snippet);
            assert!(error.contains(needle), "{snippet}: {error}");
        }
        assert_eq!(
            sim.script_error_count(),
            0,
            "REPL type errors must not count toward the fuse"
        );
    }

    #[test]
    fn sprite_surface_refuses_values_with_false_and_one_log_line() {
        let mut sim = AppSim::boot("globalThis.hero = engine.spawn('player', 100, 100);");
        assert_eq!(
            sim.eval_script_f64("engine.sprite.color(hero) === null ? 1 : 0")
                .expect("the read answers"),
            1.0,
            "a sprite without the component reads null"
        );
        for (snippet, needle) in [
            (
                "engine.sprite.set_color(hero, 256, 0, 0, 0)",
                "channel r must be an integer in 0..=255",
            ),
            (
                "engine.sprite.set_color(hero, 0, 1.5, 0, 0)",
                "channel g must be an integer in 0..=255",
            ),
            (
                "engine.sprite.set_color(0, 0, 0, 0, 0)",
                "0 is not an entity id",
            ),
            (
                "engine.sprite.flash(hero, 0)",
                "seconds must be a finite number",
            ),
            (
                "engine.sprite.flash(hero, 2.5)",
                "seconds must be a finite number",
            ),
            ("engine.sprite.flash(0, 0.1)", "0 is not an entity id"),
        ] {
            let accepted = sim
                .eval_script_f64(&format!("({snippet}) ? 1 : 0"))
                .unwrap_or_else(|error| panic!("{snippet}: {error}"));
            assert_eq!(accepted, 0.0, "{snippet} must answer false");
            let lines = sim.drain_script_log();
            assert_eq!(lines.len(), 1, "{snippet}: one log line, got {lines:?}");
            assert!(
                lines[0].starts_with("engine.sprite: ") && lines[0].contains(needle),
                "{snippet}: {lines:?}"
            );
        }

        let accepted = sim
            .eval_script_f64("engine.sprite.set_color(hero, 10, 20, 30, 40) ? 1 : 0")
            .expect("a valid color answers");
        assert_eq!(accepted, 1.0);
        assert_eq!(
            sim.eval_script_f64("engine.sprite.color(hero).join(',') === '10,20,30,40' ? 1 : 0")
                .expect("the read answers"),
            1.0,
            "the four channels read back"
        );
        assert_eq!(
            sim.eval_script_f64("engine.sprite.flash(hero, 0.12) ? 1 : 0")
                .expect("a valid flash answers"),
            1.0
        );
    }

    #[test]
    fn sprite_surface_refuses_an_entity_that_is_not_a_sprite() {
        let mut world = EngineWorld::new();
        let bare = world.spawn_monster(4.0, 4.0);
        world.world_mut().entity_mut(bare).remove::<Team>();
        let bits = bare.to_bits();
        let mut sim = AppSim::resume(world, "function update(dt) {}");
        for call in [
            format!("engine.sprite.set_color({bits}, 1, 2, 3, 4)"),
            format!("engine.sprite.flash({bits}, 0.1)"),
        ] {
            let accepted = sim
                .eval_script_f64(&format!("({call}) ? 1 : 0"))
                .unwrap_or_else(|error| panic!("{call}: {error}"));
            assert_eq!(accepted, 0.0, "{call} must answer false");
            let lines = sim.drain_script_log();
            assert_eq!(lines.len(), 1, "{call}: one log line, got {lines:?}");
            assert!(
                lines[0].contains("is not a sprite (no Team)"),
                "{call}: {lines:?}"
            );
        }
    }

    #[test]
    fn rotation_surface_checks_arguments_and_writes_the_batch() {
        let mut world = EngineWorld::new();
        let hero = world.spawn_player(100.0, 100.0);
        let bits = hero.to_bits();
        let mut sim = AppSim::resume(world, "function update(dt) {}");
        let cases = [
            (
                "engine.rotation('1', [0])".to_string(),
                "engine.rotation: ids and angles must be arrays",
            ),
            (
                format!("engine.rotation([{bits}], 0)"),
                "engine.rotation: ids and angles must be arrays",
            ),
            (
                "engine.rotation([1.5], [0])".to_string(),
                "engine.rotation: id 0 must be a safe integer",
            ),
            (
                format!("engine.rotation([{bits}], [Infinity])"),
                "engine.rotation: angle 0 must be finite",
            ),
            (
                format!("engine.rotation([{bits}], [0, 1])"),
                "engine.rotation: arrays differ in length",
            ),
            (
                format!("engine.rotation([{bits}, 0], [0, 0])"),
                "engine.rotation:",
            ),
        ];
        for (snippet, needle) in &cases {
            let error = sim.eval_script(snippet).expect_err(snippet);
            assert!(error.contains(needle), "{snippet}: {error}");
        }
        assert_eq!(
            sim.script_error_count(),
            0,
            "REPL argument errors must not count toward the fuse"
        );
        let written = sim
            .eval_script_f64(&format!("engine.rotation([{bits}], [0.5])"))
            .expect("a valid rotation batch answers");
        assert_eq!(written, 1.0);
        let rotation = sim
            .engine
            .borrow()
            .world()
            .get::<colina_engine::transform::LocalTransform>(hero)
            .expect("the hero keeps its transform")
            .rotation;
        assert_eq!(rotation, 0.5);
    }

    #[test]
    fn fx_burst_checks_argument_types_with_english_throws() {
        let mut sim = AppSim::boot("function update(dt) {}");
        for (snippet, needle) in [
            (
                "engine.fx.burst('1', 2)",
                "engine.fx.burst: x must be a number",
            ),
            (
                "engine.fx.burst(1, '2')",
                "engine.fx.burst: y must be a number",
            ),
            (
                "engine.fx.burst(1, 2, 3)",
                "engine.fx.burst: opts must be an object",
            ),
            (
                "engine.fx.burst(1, 2, { count: '16' })",
                "engine.fx.burst: count must be a number",
            ),
            (
                "engine.fx.burst(1, 2, { speed: '1' })",
                "engine.fx.burst: speed must be a number",
            ),
            (
                "engine.fx.burst(1, 2, { color: [1, 2, 3] })",
                "engine.fx.burst: color must be an array of four numbers",
            ),
            (
                "engine.fx.burst(1, 2, { color: [1, 2, 3, '4'] })",
                "engine.fx.burst: color must be an array of four numbers",
            ),
        ] {
            let error = sim.eval_script(snippet).expect_err(snippet);
            assert!(error.contains(needle), "{snippet}: {error}");
        }
        assert_eq!(
            sim.script_error_count(),
            0,
            "REPL type errors must not count toward the fuse"
        );
    }

    #[test]
    fn fx_burst_fills_defaults_and_passes_values_to_the_engine() {
        let mut sim = AppSim::boot("function update(dt) {}");
        assert_eq!(
            sim.eval_script_f64("engine.fx.burst(10, 20) ? 1 : 0")
                .expect("a default burst answers"),
            1.0
        );
        let (bursts, dropped) = sim.engine.borrow_mut().take_fx_bursts();
        assert_eq!(dropped, 0);
        assert_eq!(bursts.len(), 1);
        let burst = bursts[0];
        assert_eq!((burst.x, burst.y), (10.0, 20.0));
        assert_eq!(burst.count, colina_engine::FX_DEFAULT_COUNT);
        assert_eq!(burst.speed, colina_engine::FX_DEFAULT_SPEED);
        assert_eq!(burst.life, colina_engine::FX_DEFAULT_LIFE);
        assert_eq!(burst.size, colina_engine::FX_DEFAULT_SIZE);
        assert_eq!(burst.color, [1.0, 1.0, 1.0, 1.0], "default white");

        assert_eq!(
            sim.eval_script_f64(
                "engine.fx.burst(1, 2, { count: 4, color: [0, 128, 255, 128], speed: 100, life: 0.25, size: 9 }) ? 1 : 0",
            )
            .expect("an explicit burst answers"),
            1.0
        );
        let (bursts, _) = sim.engine.borrow_mut().take_fx_bursts();
        assert_eq!(bursts.len(), 1);
        let burst = bursts[0];
        assert_eq!(burst.count, 4);
        assert_eq!(burst.speed, 100.0);
        assert_eq!(burst.life, 0.25);
        assert_eq!(burst.size, 9.0);
        assert_eq!(
            burst.color,
            [
                colina_engine::color::srgb8_to_linear(0),
                colina_engine::color::srgb8_to_linear(128),
                colina_engine::color::srgb8_to_linear(255),
                128.0 / 255.0,
            ],
            "the engine converts sRGB bytes to linear color"
        );
    }

    #[test]
    fn fx_burst_refuses_bad_values_with_false_and_one_log_line() {
        let mut sim = AppSim::boot("function update(dt) {}");
        for (snippet, needle) in [
            ("engine.fx.burst(1, 2, { count: 0 })", "count must be in"),
            ("engine.fx.burst(1, 2, { count: 257 })", "count must be in"),
            (
                "engine.fx.burst(1, 2, { color: [256, 0, 0, 0] })",
                "color channel r must be in",
            ),
            ("engine.fx.burst(1, 2, { life: 0 })", "life must be"),
            ("engine.fx.burst(1, 2, { size: -1 })", "size must be"),
        ] {
            let accepted = sim
                .eval_script_f64(&format!("({snippet}) ? 1 : 0"))
                .unwrap_or_else(|error| panic!("{snippet}: {error}"));
            assert_eq!(accepted, 0.0, "{snippet} must answer false");
            let lines = sim.drain_script_log();
            assert_eq!(lines.len(), 1, "{snippet}: one log line, got {lines:?}");
            assert!(
                lines[0].starts_with("engine.fx.burst: ") && lines[0].contains(needle),
                "{snippet}: {lines:?}"
            );
            assert!(
                sim.engine.borrow_mut().take_fx_bursts().0.is_empty(),
                "{snippet} must not queue a burst"
            );
        }
    }

    #[test]
    fn describe_exception_appends_location_and_first_eight_frames() {
        let mut sim = AppSim::boot("function update(dt) {}");
        let source = [
            "function f0() { throw new Error('boom'); }",
            "function f1() { f0(); }",
            "function f2() { f1(); }",
            "function f3() { f2(); }",
            "function f4() { f3(); }",
            "function f5() { f4(); }",
            "function f6() { f5(); }",
            "function f7() { f6(); }",
            "function f8() { f7(); }",
            "function f9() { f8(); }",
            "f9();",
        ]
        .join("\n");
        let error = sim
            .eval_script(&source)
            .expect_err("the throw must surface");
        let lines: Vec<&str> = error.lines().collect();
        assert_eq!(lines.len(), 9, "head plus eight frames, got: {error}");
        assert!(
            lines[0].starts_with("Error: boom at eval_script:1:"),
            "{error}"
        );
        assert!(lines[1].starts_with("at f0 (eval_script:1:"), "{error}");
        assert!(lines[8].starts_with("at f7 (eval_script:8:"), "{error}");
    }

    #[test]
    fn describe_exception_keeps_plain_text_without_location() {
        let mut sim = AppSim::boot("function update(dt) {}");
        let missing_stack = sim
            .eval_script("throw { name: 'Error', message: 'plain' };")
            .expect_err("the throw must surface");
        assert_eq!(missing_stack, "Error: plain");
        let unparseable = sim
            .eval_script("const e = new Error('plain'); e.stack = 'not a frame'; throw e;")
            .expect_err("the throw must surface");
        assert_eq!(unparseable, "Error: plain");
    }

    #[test]
    fn missing_engine_binding_names_member_and_call_site() {
        let mut sim = AppSim::boot("function update(dt) {}");
        let error = sim
            .eval_script("engine.foo()")
            .expect_err("a missing binding must surface");
        assert!(
            error.contains("TypeError: engine.foo is not a function"),
            "{error}"
        );
        assert!(error.contains("at eval_script:1:"), "{error}");
        let existing = sim
            .eval_script_f64("typeof engine.spawn === 'function' ? 1 : 0")
            .expect("an existing member passes through");
        assert_eq!(existing, 1.0);
        let symbol = sim
            .eval_script_f64("typeof engine[Symbol.iterator] === 'undefined' ? 1 : 0")
            .expect("a symbol lookup passes through");
        assert_eq!(symbol, 1.0);
    }
}
