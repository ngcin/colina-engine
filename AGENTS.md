# colina engine — workspace guide

**colina** is a pure 2D, high-performance game engine (Rust core + wgpu rendering + QuickJS/TypeScript scripting). Target genres: incremental, survivors, tower defense, RPG. No 3D, no heavy physics, no networking.

This repository holds the engine only: `colina-engine` (core: bevy ECS, BSN prefabs, script API surface) → `colina-binding` (QuickJS facade) → `colina-render` (the one sprite renderer both shells draw through) → `colina-runtime` (native shipping shell) / `colina-engine-wasm` (web engine host: draws a canvas, no UI); `colina-save` (save-file container) sits beside the engine core and depends on no crate in this repository. Applications that consume the engine and internal documentation live in other repositories; files here never name their paths or numbers.

**Data identity**: scene `.scene`, prefab `.prefab`, data asset `.asset`, bake `.baked`, clip `.clip` / set `.ani`; data files carry a required root field `"format": "colina"`; project manifest `project.cln`; GUID = UUID v7; license MIT.

## Hard discipline

- **Criteria first**: no work without machine-verifiable exit criteria. One batch ≤2k lines / ≤3 days; one task card ≤500 lines / half a day (a circuit-breaker line, not a forbidden zone); slice work vertically, not horizontally.
- **Tiered green**: L0 before save/commit (check + fmt + clippy on the affected crate subset, <30s, cold start excepted) → L1 commit (selected tests <2min) → L2 push/batch close (full unit tests + golden family <10min, run in the background, one-line summary) → L3 milestone (bench / stress / soak, hours).
- **Verification budget** (measured 2026-12-05: a 33-minute task spent 6 minutes writing code, every gate together runs under 3 minutes, and the cost unit is a model round trip at about 6 seconds each):
  - One gate, one party, at most 10 gate runs per task. The implementer runs `tools/l0.sh` for the touched crates and quotes the verdict lines; the reviewer runs the full set once at close-out and does not re-run per task. A green gate whose inputs did not change is not re-run.
  - Mutation self-proof (put the bug back, the test must turn red, restore) only for a medium-or-higher defect found in review and for ordering, tie-break and boundary rules: at most 3 per task, one layer, the lowest layer that can observe it, done by one party. When writing a test, first name the wrong rule that would give the same answer; if none can, skip the run.
  - One review pass, unless the diff touches simulation, ordering, identity, serialization or `unsafe`: those get a semantic walk-through and an adversarial scan as two separate passes.
  - Who writes: a change of roughly a hundred product lines or fewer in this repository is written directly by the coordinating session and self-reviewed. Larger or parallel work goes to an implementing agent with a brief that states the contract, the file scope and the exit criteria, never line-level steps or reference code.
- **Architecture redlines** (all machine-checked by scripts in `tools/`; a redline without a check is downgraded to advice in writing):
  1. Dependency closure (`redline_deps.sh`): `colina-game`'s closure must not pull editor frameworks or egui; `colina-engine` must not pull the VM, rendering, UI or the wasm boundary; `colina-binding` must not pull rendering, UI or the wasm boundary; `colina-render` must not pull the VM or UI (the wasm boundary is allowed for its browser capture); `colina-save` must not pull the VM, rendering, UI or the wasm boundary; `colina-engine-wasm` must not pull UI; `colina-engine` must not depend directly on random or entropy crates. Path dependencies must resolve inside this repository: the public build never points at a private sibling checkout.
  2. QuickJS stays on the main thread: handles are `!Send` / `!Sync` newtypes, crossing a thread is a compile error.
  3. The wasm target is part of CI: compile checks per batch, headless smoke per milestone.
  4. Simulation paths must not use platform libm directly (`redline_libm.sh`); use the pure-Rust `libm` crate or LUTs.
  5. `unsafe` is centrally registered: every use site carries `// unsafe-reason: <reason>` within the three lines above it (`redline_unsafe.sh`).
  6. Simulation systems only hang off the audited `Sim` schedule (`redline_sim_order.sh`); render keys carry no runtime entity IDs (`redline_sort_key.sh`); the legacy `Scale` render-size component must not return (`redline_sprite_size.sh`).
  7. Public surface: tracked files must not carry internal identifiers, internal document paths, machine paths, the paths or names of a private consumer (its runtime or its host API), or the project's previous name (`redline_public_surface.sh`).
- **fail-soft (external data only)**: a parse or serialize failure of external data — asset and scene files, user scripts, text a host hands in — degrades with an error message and is skipped, never panics or aborts. Data must not kill the engine. First-party in-process data behind a static type contract is trusted as-is: no field-by-field runtime validation, and malformed-input tests live only at external-data entry points.
- **Determinism four pillars**: fixed timestep + counter-based RNG (u32 counter, no persistent state in the simulation domain) + pure-Rust libm + chunk determinism (chunks derive from entity IDs, never from the worker count; simulation systems write only their own entities). The two goldens (`crates/colina-engine/tests/fixtures/det_golden.txt`, `crates/colina-binding/tests/fixtures/det_script_golden.txt`) must match bit for bit on native and wasm; `bash tools/det-check.sh` runs them.
- **Single dependency source**: crates.io + `Cargo.lock` pinning; new third-party crates go into `THIRD_PARTY.md` and stay in sync with the `deny.toml` license allowlist. Offline builds: `cargo vendor vendor/`, then pass `cargo --config tools/vendor-config.toml build`; do not overwrite `.cargo/config.toml`.
- **Script exceptions**: user callbacks that throw are caught → error message + a counter circuit breaker; fail-soft by default, user scripts can never kill the engine.
- **Test discipline**: unit tests avoid sleep / IO and aim for milliseconds; anything above 1s needs a justification; one rule, one test — variants are table rows, not separate tests; no test reads source text (an architecture rule belongs in a redline script or in a type); pin characterization tests only before changing a module that has none; the golden family = golden replay / screenshot two-stage (per-backend baselines + structural assertions) / serialization round-trip / schema / pub API surface / RNG vectors + statistical smoke; cargo-mutant spot checks per milestone (tooling-phase level).
- **Language split**: source (comments, test names, CLI output / diagnostics, log markers) is English; Chinese appears only in explanatory Markdown.
- **Find it, check it**: a medium-or-higher defect found in review requires a regression machine check with the fix (mutation self-proof: temporarily restore the bug and the test must turn red); the same class appearing twice is a process failure and needs a retrospective.
- **Commits**: Conventional Commits (`type(scope): subject`). Subject is an English imperative, ≤72 characters, no trailing period; types limited to `feat` / `fix` / `perf` / `refactor` / `test` / `docs` / `build` / `ci` / `chore` / `revert`; single line by default, body ≤3 lines stating reason / impact / risk; one task, one green commit.

## Build

```sh
bash tools/l0.sh colina-engine colina-binding     # L0: fmt + check + clippy + test for the affected crate subset
cargo test --workspace                             # L2: full unit tests
cargo clippy --workspace --all-targets -- -D warnings
cargo build --target wasm32-unknown-unknown -p colina-engine-wasm   # wasm compile check (same as CI)
cargo clippy --target wasm32-unknown-unknown -p colina-engine-wasm -- -D warnings   # wasm32 lint gate (the host and renderer modules only exist on that target)
for s in tools/redline_*.sh; do bash "$s" || break; done             # all redlines
```

**Three compile loops** (do not wait on compiles):

1. **Logic loop** (engine / binding edits, most common): `bash tools/l0.sh <crate>…`, or keep `bacon check` running. Engine logic does not touch wasm. A subset that names `colina-engine-wasm` also lints it on wasm32 (its host and renderer modules compile only there).
2. **wasm loop**: terminal A runs `bash tools/dev-wasm.sh` (watches `crates` and `assets`, rebuilds the wasm package incrementally, seconds per crate change); terminal B runs the consumer's own dev loop.
3. **Gate / shipping loop** (occasional, slow by design): `cargo test --workspace`, CI, release builds.

`RUSTC_WRAPPER=sccache` speeds builds up (do not write it into `.cargo/config.toml`). Concurrent cargo runs wait on the package-cache lock: before timing or delivering, make sure no other cargo is running.

## wasm toolchain (Apple hosts)

Apple clang has no wasm32 backend, so the QuickJS C sources are compiled through a zig wrapper (`tools/zig-wasm-cc.sh`, serving as both CC and AR; zig comes from `$ZIG`, else from PATH). CI uses upstream clang and does not need this setup.

```sh
cargo install wasm-bindgen-cli                    # version must match wasm-bindgen in Cargo.lock; provides the test runner
mkdir -p .cargo && cp tools/cargo-config.toml .cargo/config.toml
bash tools/det-check.sh                           # native + wasm against the goldens, four steps
bash tools/save-check.sh                          # native + wasm against the save fixture, three steps
```

`.cargo/` is not tracked. Locally the wasm package goes to `dist/wasm/` by default (not tracked).

## wasm package and hand-off

`bash tools/build-wasm.sh [release|dev]` produces every file a consumer needs. The output directory comes from `COLINA_WASM_OUT` (a relative value resolves against the caller's working directory); without it the script writes `dist/wasm/`:

| file | contents |
|---|---|
| `colina_engine_wasm_bg.wasm` | the module itself |
| `colina_engine_wasm.js` | wasm-bindgen glue (`--target web`), `from "env"` rewritten to `./env.js` |
| `colina_engine_wasm.d.ts`, `colina_engine_wasm_bg.wasm.d.ts` | TypeScript bindings |
| `env.js` | host import for the QuickJS clock |
| `golden/det_golden.txt`, `golden/det_script_golden.txt` | copies of the determinism goldens so consumers can cross-check the module they run |
| `types/*.d.ts` | generated host payload type declarations, copied from `crates/colina-engine/bindings/` |
| `schema/host_payloads.schema.json` | generated JSON Schema of the host payloads, copied from `crates/colina-engine/schema/` |
| `manifest.txt` | engine commit, dirty flag, build profile |

The `types/` and `schema/` files are generated from the Rust host-payload structs and checked in under `crates/colina-engine/`; `cargo test -p colina-engine` fails when they drift from the source types. After an intentional payload type change, run `cargo test -p colina-engine --test type_export -- --ignored regenerate_type_artifacts` and commit the source and the artifacts together.

Consumers only use this directory; they never read this repository's sources, test fixtures or tools. If a wasm-bindgen output change breaks the `env.js` rewrite, the script fails loudly.

## CI

GitHub Actions runs on demand only (`workflow_dispatch`); pushes and pull requests do not start it.

## This file

Overview and redlines only; details live in the scripts this file points to and in `THIRD_PARTY.md`. It shrinks as it grows.
