//! QuickJS lending channel (column-store, ported from the lending-channel prototype's `soa.rs`).
//!
//! Semantic adaptation (differs from the spike): **the ECS is the single source of
//! truth** — lent x/y views are **read-only** (Proxy set rejects in red text), the engine
//! overwrites the same memory every tick via the no-JS window; JS-writes-back is future work.
//!
//! Mechanism (ownership transfer, no resident raw pointers; 2 registered `unsafe` blocks):
//! - **Lend**: `Vec<f64>` moves wholesale to the JS GC via `ArrayBuffer::from_source` (zero copy);
//!   the JS shim registers a read-only Proxy view stamped with the generation.
//! - **Engine write window**: after a tick, a lent column gets ECS values through an `f64_mut`
//!   slice (no JS inside — structurally guaranteed by the closure).
//! - **Structural change**: detach the old buffer + shim tombstone (generation +1 already done
//!   by the refresh) -> `sprites_rebuild` builds fresh columns. Stale views are red-text rejected
//!   by the Proxy check (detached TypedArray access is **silently** undefined/no-op — the check
//!   is the only carrier, a lesson from the lending-channel prototype).

use std::cell::RefCell;
use std::rc::Rc;

use colina_engine::{EngineWorld, ScriptApi};
use rquickjs::{ArrayBuffer, ArrayBufferSource, Ctx, Object, Value};

/// Byte-view source over `Vec<f64>`: hands the same memory to JS untouched (the zero-copy surface).
struct F64Source(Vec<f64>);

// unsafe-reason: ArrayBufferSource contract — the heap memory returned by as_ptr stays valid
// until drop (Vec heap storage is move-invariant), and len is counted in bytes (elements * 8).
unsafe impl ArrayBufferSource for F64Source {
    fn as_ptr(&self) -> *mut u8 {
        self.0.as_ptr().cast_mut().cast()
    }
    fn len(&self) -> usize {
        self.0.len() * 8
    }
}

/// SoA shim (lending-channel prototype port; read-only views): registry + generation check + tombstone.
/// Threat model: user script can tamper with the registry — all outcomes are red text/engine errors, never UB.
/// The Proxy is the only read-only boundary: a direct write through `ta` bypasses it, reaches the
/// renderer as-is for that frame, and the next tick's write window overwrites it from the ECS
/// (self-healing) — "read-only" holds only at the Proxy level.
pub(crate) const SOA_SHIM_SRC: &str = r#"
globalThis.__colina_soa = {};
// View check: generation mismatch / buffer replaced / detached (byteLength==0) -> throw (red text)
globalThis.__colina_check = (t, col, generation) => {
    const cur = globalThis.__colina_soa[col];
    if (!cur || cur.generation !== generation || cur.ta !== t || t.byteLength === 0)
        throw new Error(`SoAView is stale (column ${col}, view generation ${generation}, current ${cur ? cur.generation : "none"}): buffer was reallocated, call engine.positions() again`);
};
// Register a view: the host puts the ArrayBuffer in __colina_ab_tmp, then calls this (the only
// lend entry). View = element-checked Proxy (spot check/safety) + bulk sum() (bare iteration after
// one check; dual-channel rule: batch on hot paths, never per value across the boundary)
globalThis.__colina_mkview = (col, generation) => {
    const e = globalThis.__colina_soa[col] ?? {};
    e.generation = generation;
    e.ab = globalThis.__colina_ab_tmp;
    e.ta = new Float64Array(e.ab);
    e.sumFn = (lo, hi) => {
        globalThis.__colina_check(e.ta, col, generation);
        const a = lo ?? 0, b = hi ?? e.ta.length;
        let s = 0;
        for (let i = a; i < b; i++) s += e.ta[i];
        return s;
    };
    e.view = new Proxy(e.ta, {
        get(t, k) {
            globalThis.__colina_check(t, col, generation);
            if (k === "sum") return e.sumFn;
            const v = t[k];
            return typeof v === "function" ? v.bind(t) : v;
        },
        set(t) {
            globalThis.__colina_check(t, col, generation);
            throw new Error(`SoAView is read-only (column ${col}): the ECS is the single source of truth, the engine overwrites this column every frame`);
        },
    });
    globalThis.__colina_soa[col] = e;
    globalThis.__colina_ab_tmp = null;
    return e.ta.length;
};
// Fetch the current valid view (tombstone phase / missing -> throw, red text)
globalThis.__colina_view = (col) => {
    const e = globalThis.__colina_soa[col];
    if (!e || !e.view)
        throw new Error(`SoA column unavailable: ${col}${e ? " (reclaimed after reallocation, call engine.positions() again)" : " (does not exist)"}`);
    return e.view;
};
// JS wrapper: the native callback only lends (returns 0/throws); view assembly stays in JS (no value copies).
// The third view is the entity id column, the same ids engine.spawn / find / kill use.
engine.positions = () => {
    __colina_positions_impl();
    return [__colina_view('x'), __colina_view('y'), __colina_view('id')];
};
// Tombstone: the only signal invalidating all old views after reallocation (handles cleared)
globalThis.__colina_dead = (col, generation) => {
    const e = globalThis.__colina_soa[col];
    if (e) { e.generation = generation; e.ta = null; e.ab = null; e.view = null; }
    return 0;
};
"#;

/// Install the SoA shim on the ctx (once at bind time).
pub(crate) fn install_shim(ctx: &Ctx<'_>) -> Result<(), rquickjs::Error> {
    if let Err(e) = ctx.eval::<(), _>(SOA_SHIM_SRC) {
        let _ = ctx.catch();
        return Err(e);
    }
    Ok(())
}

/// One row's entity id (the `engine.spawn` / `find` / `kill` encoding) in
/// column order. `SpriteSoa` maps an entity to its row, so the reverse is one
/// pass over the world; a row whose entity is no longer live keeps id 0 and
/// is skipped by a script's rebind loop.
fn row_ids(engine: &EngineWorld) -> Vec<f64> {
    let sprites = engine.sprites();
    let mut ids = vec![0.0; sprites.len()];
    for entity in engine.world().iter_entities() {
        let entity = entity.id();
        if let Some(row) = sprites.row_of(entity) {
            if let Some(id) = ids.get_mut(row as usize) {
                *id = entity.to_bits() as i64 as f64;
            }
        }
    }
    ids
}

/// Native half of `engine.positions()`: lend (or reuse) and register views; view assembly is done
/// by the shim's JS wrapper. No engine borrow is held across the lend steps (eval runs JS; nested
/// callbacks could re-enter the RefCell). On failure, roll back via `restore_xy` with empty columns
/// (the engine self-heals next tick), losing no column (review R1-2). Three columns are lent: x, y
/// and the entity id column.
pub(crate) fn positions_impl(
    ctx: Ctx<'_>,
    engine: &Rc<RefCell<EngineWorld>>,
) -> Result<(), rquickjs::Error> {
    let (gen, lent) = {
        let eng = engine.borrow();
        (eng.sprites().generation(), eng.sprites().lent())
    };
    if !lent {
        let (taken, ids) = {
            let mut eng = engine.borrow_mut();
            let ids = row_ids(&eng);
            let taken = eng.api_soa_take_xy();
            (taken, ids)
        };
        let Some((xv, yv)) = taken else {
            return Err(rquickjs::Exception::throw_message(
                &ctx,
                "engine.positions(): empty scene, no columns to lend (precheck)",
            ));
        };
        // Engine borrow released: hand off to the JS GC + register views (from_source is zero-copy).
        let lend = || -> Result<(), rquickjs::Error> {
            let ab_x = ArrayBuffer::from_source(ctx.clone(), F64Source(xv))?;
            ctx.globals().set("__colina_ab_tmp", ab_x)?;
            ctx.eval::<f64, _>(format!("globalThis.__colina_mkview('x', {gen})"))?;
            let ab_y = ArrayBuffer::from_source(ctx.clone(), F64Source(yv))?;
            ctx.globals().set("__colina_ab_tmp", ab_y)?;
            ctx.eval::<f64, _>(format!("globalThis.__colina_mkview('y', {gen})"))?;
            let ab_id = ArrayBuffer::from_source(ctx.clone(), F64Source(ids))?;
            ctx.globals().set("__colina_ab_tmp", ab_id)?;
            ctx.eval::<f64, _>(format!("globalThis.__colina_mkview('id', {gen})"))?;
            Ok(())
        };
        if let Err(err) = lend() {
            let _ = ctx.catch();
            // Tombstone + engine rollback (empty columns self-heal next tick), then red-text rethrow.
            for col in ["x", "y", "id"] {
                let _ = ctx.eval::<f64, _>(format!("globalThis.__colina_dead('{col}', {gen})"));
            }
            let _ = ctx.catch();
            engine
                .borrow_mut()
                .sprites_mut()
                .restore_xy(Vec::new(), Vec::new());
            return Err(err);
        }
    }
    Ok(())
}

/// no-JS window: a `&mut [f64]` over a lent column (detach/shape checks included, never a panic).
// unsafe-reason: the only raw-pointer slice grant — safety is carried by the no-JS window protocol
// (call site runs inside a with_ctx window, no JS runs there, detach/transfer/GC is impossible)
pub(crate) unsafe fn f64_mut<'a, 'js>(
    ab: &'a mut ArrayBuffer<'js>,
) -> Result<&'a mut [f64], String> {
    let raw = ab
        .as_raw()
        .ok_or_else(|| "ArrayBuffer detached (detach/transfer)".to_string())?;
    let bytes = raw.len();
    let ptr = raw.as_ptr().cast::<u8>() as usize;
    if !bytes.is_multiple_of(8) || !ptr.is_multiple_of(std::mem::align_of::<f64>()) {
        return Err(format!(
            "invalid SoA buffer shape ({bytes} bytes not a multiple of 8 or misaligned): registry looks tampered with"
        ));
    }
    // unsafe-reason: same — slice aliasing safety is guaranteed by the no-JS window protocol
    Ok(unsafe { std::slice::from_raw_parts_mut(raw.as_ptr().cast(), bytes / 8) })
}

/// Fetch a column's ArrayBuffer handle from the registry (missing/tampered -> Err red text).
pub(crate) fn lent_ab<'js>(js: &Ctx<'js>, col: &str) -> Result<ArrayBuffer<'js>, String> {
    // A throwing registry getter leaves a pending exception in the shared
    // context; clear it here so the next entry is not poisoned by it. The
    // engine error text comes from the formatted error, never from the
    // exception, so taking it before returning loses nothing.
    fn registry_error(js: &Ctx<'_>, what: String) -> String {
        let _ = js.catch();
        what
    }
    let reg: Object = js
        .globals()
        .get("__colina_soa")
        .map_err(|e| registry_error(js, format!("soa registry: {e:?}")))?;
    let entry: Object = reg
        .get(col)
        .map_err(|e| registry_error(js, format!("soa column {col}: {e:?}")))?;
    let v: Value = entry
        .get("ab")
        .map_err(|e| registry_error(js, format!("soa ab: {e:?}")))?;
    ArrayBuffer::from_value(v).ok_or_else(|| format!("SoA column {col} buffer handle missing"))
}

/// Lent-state write window: ECS -> the same JS memory (steady tick path; zero JS in the window).
pub(crate) fn write_lent_xy<'js>(
    js: &Ctx<'js>,
    engine: &Rc<RefCell<EngineWorld>>,
) -> Result<usize, String> {
    let mut ab_x = lent_ab(js, "x")?;
    let mut ab_y = lent_ab(js, "y")?;
    // unsafe-reason: f64_mut window protocol — the two slices come from different buffers, no aliasing
    let x = unsafe { f64_mut(&mut ab_x) }?;
    let y = unsafe { f64_mut(&mut ab_y) }?;
    let mut eng = engine.borrow_mut();
    eng.sprites_write_xy(x, y)
        .map_err(|need| format!("SoA write window too short (need {need})"))
}

/// Structural-change cleanup: detach x2 + id + tombstones (engine's new generation).
pub(crate) fn detach_lent(js: &Ctx<'_>, new_gen: u64) -> Result<(), String> {
    for col in ["x", "y", "id"] {
        if let Ok(mut ab) = lent_ab(js, col) {
            ab.detach();
        }
        js.eval::<f64, _>(format!("globalThis.__colina_dead('{col}', {new_gen})"))
            .map_err(|e| format!("tombstone {col}: {e:?}"))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::lent_ab;
    use rquickjs::{Context, Runtime};

    /// A throwing registry getter is an engine error, and `lent_ab` clears the
    /// pending exception it leaves: the same context still evaluates cleanly
    /// afterwards. Without the catch, `has_exception` stays true.
    #[test]
    fn throwing_registry_getter_leaves_no_pending_exception() {
        let rt = Runtime::new().unwrap();
        let ctx = Context::full(&rt).unwrap();
        ctx.with(|ctx| {
            ctx.eval::<(), _>(
                "globalThis.__colina_soa = {};
                 Object.defineProperty(__colina_soa, 'x', {
                     configurable: true,
                     get() { throw new Error('soa boom'); },
                 });",
            )
            .unwrap();
            let err = lent_ab(&ctx, "x").unwrap_err();
            assert!(err.contains("soa column x"), "{err}");
            assert!(
                !ctx.has_exception(),
                "the getter exception must not stay pending"
            );
            assert_eq!(ctx.eval::<f64, _>("6 * 7").unwrap(), 42.0);
        });
    }
}
