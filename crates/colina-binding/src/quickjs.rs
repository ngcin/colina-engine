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
use std::rc::Rc;

use colina_engine::{EngineWorld, ScriptApi, ScriptEvents, UiEdit};
use rquickjs::{
    Coerced, Context, Ctx, Error as JsError, Exception, FromJs, Function, Object, Runtime, Type,
    Value,
};

use crate::soa::positions_impl;

/// JS `Number.MAX_SAFE_INTEGER` (2^53 - 1): every integer of this magnitude
/// or less is represented exactly by f64.
const MAX_SAFE_INTEGER: f64 = 9_007_199_254_740_991.0;

/// Script-surface keys must be safe integers. Truncation, saturation and
/// modulo conversion would each alias distinct keys onto the same stream, so
/// the binding rejects everything else instead of silently picking one.
fn safe_integer_key(ctx: &Ctx<'_>, key: Value<'_>) -> Result<i64, JsError> {
    if let Some(number) = key.as_number() {
        if number.fract() == 0.0 && number.abs() <= MAX_SAFE_INTEGER {
            return Ok(number as i64);
        }
    }
    // JS `String(value)` form; a value whose conversion throws (symbols, …)
    // falls back to a placeholder instead of failing the guard itself. The
    // value's own context is the one it can be coerced in.
    let shown = Coerced::<std::string::String>::from_js(key.ctx(), key.clone())
        .map(|shown| shown.to_string())
        .unwrap_or_else(|_| "<unprintable>".to_string());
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
    if (0.0..=f64::from(u32::MAX)).contains(&value) {
        Ok(value as u32)
    } else {
        Err(Exception::throw_message(
            ctx,
            &format!("engine.ui: {name} must be an integer node id"),
        ))
    }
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

/// `engine.ui.*`: the public table over two natives that take JSON. The shim
/// checks the shape of every argument — a wrong one is a script error, caught
/// and counted like any other — and an add that the queue refused throws,
/// because a script needs its handle the moment it asks.
const UI_SHIM: &str = r#"{
    const ui = engine.ui;
    const add = ui._add, edit = ui._set;
    delete ui._add;
    delete ui._set;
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

/// Why an entry into script code failed.
pub struct ScriptError {
    pub message: String,
    /// The watchdog cut the script: it ran past its step budget.
    pub watchdog: bool,
}

pub struct QuickJsVm {
    _rt: Runtime,
    ctx: Context,
    /// Steps charged since the current entry began, and how many it may take.
    steps_used: Rc<Cell<u64>>,
    step_budget: Rc<Cell<u64>>,
}

impl QuickJsVm {
    pub fn new() -> Result<Self, JsError> {
        let rt = Runtime::new()?;
        // Mandatory on wasm32-unknown-unknown: quickjs's default 1MB shadow
        // stack wraps against the wasm 1MB stack and silently loses overflow
        // detection (deep recursion becomes a hard trap instead of RangeError).
        rt.set_max_stack_size(256 * 1024);
        // Applied before the context exists so the cap covers the whole VM
        // (runtime, context and every script allocation), not a warmed-up one.
        rt.set_memory_limit(SCRIPT_MEMORY_LIMIT);
        let ctx = Context::full(&rt)?;
        let steps_used = Rc::new(Cell::new(0u64));
        let step_budget = Rc::new(Cell::new(DEFAULT_STEP_BUDGET));
        {
            let used = Rc::clone(&steps_used);
            let budget = Rc::clone(&step_budget);
            rt.set_interrupt_handler(Some(Box::new(move || {
                used.set(used.get() + POLL_STEPS);
                used.get() > budget.get()
            })));
        }
        let vm = Self {
            _rt: rt,
            ctx,
            steps_used,
            step_budget,
        };
        // Fail-soft: a failed guard eval only disables this VM (the caller
        // reports it as red text); it never panics.
        vm.enter(|ctx| ctx.eval::<(), _>(DISABLE_MATH_RANDOM))?;
        Ok(vm)
    }

    /// Run `f` inside the context on a fresh step budget. Every entry into JS
    /// goes through here, engine-owned snippets included: a budget left spent
    /// by a cut would otherwise leak into the next internal eval. A running
    /// script cannot renew its own budget — nothing reachable from script code
    /// holds this wrapper, the bound natives carry the world and the step
    /// counter, never the VM.
    fn enter<R>(&self, f: impl FnOnce(Ctx<'_>) -> R) -> R {
        self.steps_used.set(0);
        self.ctx.with(f)
    }

    /// Step budget for one entry.
    pub fn set_step_budget(&self, steps: u64) {
        self.step_budget.set(steps);
    }

    /// Describe a failed entry. A cut is reported from the watchdog's own
    /// state: `describe_exception` is a script eval, which a spent budget
    /// would cut again, so its pending exception is only taken and dropped.
    fn failure(&self, ctx: &Ctx<'_>, err: JsError) -> ScriptError {
        if self.over_budget() {
            let _ = ctx.catch();
            return ScriptError {
                message: format!(
                    "ran past its step budget of {} steps and was interrupted",
                    self.step_budget.get()
                ),
                watchdog: true,
            };
        }
        ScriptError {
            message: describe_err(ctx, err),
            watchdog: false,
        }
    }

    /// The handler has been answering "interrupt" since the budget ran out in
    /// the current entry, so what unwound was the watchdog's cut.
    fn over_budget(&self) -> bool {
        self.steps_used.get() > self.step_budget.get()
    }

    /// Install the global `engine` table bound to a shared native API.
    pub fn bind_api<A: ScriptApi + 'static>(&self, api: Rc<RefCell<A>>) -> Result<(), JsError> {
        self.enter(|ctx| {
            let table = Object::new(ctx.clone())?;

            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let f = Function::new(ctx.clone(), move |kind: String, x: f64, y: f64| -> i64 {
                    steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                    api.borrow_mut().api_spawn(&kind, x as f32, y as f32)
                })?;
                table.set("spawn", f)?;
            }
            {
                let api = Rc::clone(&api);
                let steps = Rc::clone(&self.steps_used);
                let f = Function::new(ctx.clone(), move |id: i64| {
                    steps.set(steps.get() + STRUCTURAL_CALL_STEPS);
                    api.borrow_mut().api_kill(id)
                })?;
                table.set("kill", f)?;
            }
            {
                let api = Rc::clone(&api);
                let f = Function::new(ctx.clone(), move |kind: String| -> u64 {
                    api.borrow_mut().api_count(&kind)
                })?;
                table.set("count", f)?;
            }
            {
                let api = Rc::clone(&api);
                let f = Function::new(ctx.clone(), move |msg: String| {
                    api.borrow_mut().api_log(&msg)
                })?;
                table.set("log", f)?;
            }
            {
                let api = Rc::clone(&api);
                let f = Function::new(
                    ctx.clone(),
                    move |ctx: Ctx<'_>, domain: String, key: Value<'_>| -> Result<f64, JsError> {
                        let key = safe_integer_key(&ctx, key)?;
                        Ok(api.borrow().api_rand(&domain, key))
                    },
                )?;
                table.set("rand", f)?;
            }
            {
                let api = Rc::clone(&api);
                let f = Function::new(ctx.clone(), move || -> u32 { api.borrow().api_tick() })?;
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

            // `engine.ui.*`: two natives that take a parent or node id and
            // JSON; the shim installed below gives them their script-facing
            // shapes and checks every argument.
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
            table.set("ui", ui)?;

            ctx.globals().set("engine", table)?;
            crate::soa::install_shim(&ctx)?;
            ctx.eval::<(), _>(EMIT_SHIM)?;
            ctx.eval::<(), _>(UI_SHIM)?;
            Ok(())
        })
    }

    /// Bind the native half of `engine.positions()` (column-store lending channel); the JS wrapper
    /// lives in the shim (installed by bind_api). Returns () — view assembly stays in JS.
    pub fn bind_positions(&self, engine: &Rc<RefCell<EngineWorld>>) -> Result<(), JsError> {
        self.enter(|ctx| {
            let engine = Rc::clone(engine);
            let f = Function::new(ctx.clone(), move |ctx: Ctx<'_>| {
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

    /// Call a global JS function `name(dt)` if it exists.
    pub fn call(&self, name: &str, dt: f32) -> Result<(), ScriptError> {
        self.enter(|ctx| {
            let globals = ctx.globals();
            let func: Option<Function> = globals.get(name).ok();
            if let Some(func) = func {
                if let Err(err) = func.call::<_, ()>((dt as f64,)) {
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
                return (e && e.message !== undefined)
                    ? `${e.name ?? "Error"}: ${e.message}`
                    : String(e);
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
