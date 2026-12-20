# colina engine — workspace guide

**colina** is a pure 2D, high-performance game engine (Rust core + wgpu rendering + QuickJS/TypeScript scripting). Target genres: incremental, survivors, tower defense, RPG. No 3D, no heavy physics, no networking.

This repository holds the engine only: `colina-engine` (core: bevy ECS, BSN prefabs, script API surface) → `colina-binding` (QuickJS facade) → `colina-render` (the one sprite renderer both shells draw through) → `colina-runtime` (native shipping shell) / `colina-engine-wasm` (web engine host: draws a canvas and runtime UI, no editor chrome); `colina-save` (save-file container) sits beside the engine core and depends on no crate in this repository; `colina-asset` (identity, sidecars, generated index, PNG import, baked loader) sits beside the core and depends only on `colina-engine` and `colina-save`; `colina-text` (font bytes, shaping, glyph atlas) sits beside the core and depends only on `colina-engine` and the pure-Rust text stack; `colina-ui` (runtime panel tree, taffy layout, paint commands) is host display glue and depends only on taffy and serde; `colina-fx` (presentation particle pool stepped by host frame time) sits beside the core and depends only on `colina-engine` and libm; `colina-audio` (audio policy: voice ledger, caps, cooldown, sinks) sits beside the core and depends only on `colina-engine`. Applications that consume the engine and internal documentation live in other repositories; files here never name their paths or numbers.

**Data identity**: scene `.scene`, prefab `.prefab`, data asset `.asset`, bake `.baked`, clip `.clip` / set `.ani`; data files carry a required root field `"format": "colina"`; project manifest `project.cln`; GUID = UUID v7; license MIT.

## How work is done
- **A batch is one capability that runs.** It starts from a batch file: the goal, one exit criterion a command can verify, and the risks checked against the source before starting. Sixty lines is a reference size, not a cap: a complex batch may run longer, and context is never dropped to fit a line count. Work is not split by line count and has no time cap.
- **The coordinating session plans and reviews; the implementer writes the code (from M4 on).** The coordinating session writes the batch file and a brief of at most 20 lines (goal, file scope, exit criteria, hard constraints), reviews the diff, runs the closing gate and smoke, records the numbers and lands the merge. An implementer subagent writes the code against the brief; the batch file is a contract the implementer does not edit.
- **One gate per batch, at close-out**: `bash tools/gate.sh`. Green means commit. It is not re-run, and not run a second time by another party. While developing, `bash tools/l0.sh <crate>…` on the crates you touched is enough.
- **One review: read your own diff.** For code that reads external data (scenes, saves, user scripts, text a host hands in) ask one more question: can corrupt or hostile input panic, or be silently accepted? A defect found in review is fixed together with one regression test. There are no mutation proofs.
- **Tests cover a module's main behavior and the boundaries that break easily**: a handful per module, no sleeps, no IO, milliseconds — not one test per rule.
- **Documentation is the batch file and the commit body.** No logs, budget accounting or evidence reports.

## Kept rules
- **Architecture redlines** (machine-checked by the scripts in `tools/`; a redline without a check is advice in writing): `colina-game` never pulls editor frameworks or egui; `colina-engine` never pulls the VM, rendering, runtime UI or the wasm boundary and never depends directly on random or entropy crates; `colina-binding` never rendering, runtime UI or the wasm boundary; `colina-render` never the VM or runtime UI (the wasm boundary is allowed for its browser capture); `colina-save` never the VM, rendering, runtime UI or the wasm boundary; `colina-asset` never the VM, rendering, runtime UI or the wasm boundary on native targets (its wasm32 build intentionally reaches the uuid `js` crypto backend); `colina-text` never the VM, rendering, runtime UI or the wasm boundary; `colina-fx` never the VM, rendering, runtime UI or the wasm boundary (it knows the engine core and libm); `colina-engine-wasm` never editor UI/chrome (the runtime UI crate is host display glue); and path dependencies never leave this repository (`redline_deps.sh`). QuickJS handles are `!Send` / `!Sync` newtypes: crossing a thread is a compile error. Simulation paths use the pure-Rust `libm` crate or LUTs, never platform libm (`redline_libm.sh`). Every `unsafe` carries `// unsafe-reason: <reason>` within the three lines above it (`redline_unsafe.sh`). Simulation systems hang only off the audited `Sim` schedule, render keys carry no runtime entity IDs, and the legacy `Scale` render-size component must not return (`redline_sim_order.sh`, `redline_sort_key.sh`, `redline_sprite_size.sh`). Tracked files carry no internal identifiers, internal or machine paths, the names of a private consumer, or the project's previous name (`redline_public_surface.sh`). The wasm target is part of every batch gate: the `l0` group lints the host crate on wasm32.
- **fail-soft (external data only)**: a parse or serialize failure of external data — asset and scene files, user scripts, text a host hands in — degrades with an error message and is skipped, never panics or aborts. First-party in-process data behind a static type contract is trusted as-is: no field-by-field runtime validation, and malformed-input tests live only at external-data entry points.
- **Determinism**: fixed timestep, counter-based RNG (u32 counter, no persistent state in the simulation domain), pure-Rust libm, and chunks that derive from entity IDs, never from the worker count; simulation systems write only their own entities. Reproducibility is same-host: the same build and platform with the same seed and input produce the same result. Native goldens (`crates/colina-engine/tests/fixtures/det_golden.txt`, `crates/colina-binding/tests/fixtures/det_script_golden.txt`) stay the regression gate and are recorded natively; native and wasm are no longer required to match bit for bit, and the `golden` group of `tools/gate.sh` runs each host's own check.
- **Single dependency source**: crates.io + `Cargo.lock` pinning; new third-party crates go into `THIRD_PARTY.md` and stay in sync with the `deny.toml` license allowlist. Offline builds: `cargo vendor vendor/`, then pass `cargo --config tools/vendor-config.toml build`; do not overwrite `.cargo/config.toml`.
- **Script exceptions**: user callbacks that throw are caught → error message + a counter circuit breaker; user scripts can never kill the engine.
- **Language split**: source (comments, test names, CLI output / diagnostics, log markers) is English; Chinese appears only in explanatory Markdown.
- **Commits**: Conventional Commits (`type(scope): subject`). Subject is an English imperative, ≤72 characters, no trailing period; types limited to `feat` / `fix` / `perf` / `refactor` / `test` / `docs` / `build` / `ci` / `chore` / `revert`; single line by default, body ≤3 lines stating reason / impact / risk; a breaking change marks the type with `!` and adds a `BREAKING CHANGE:` line; one task, one green commit.

## Build
```sh
bash tools/l0.sh colina-engine colina-binding     # while developing: fmt + check + clippy + test for the affected crates
bash tools/gate.sh                                # batch close-out: l0, tests, redlines, golden; one verdict line per group
bash tools/gate.sh l0 tests redlines              # a subset, when the batch cannot affect the goldens
cargo test --workspace                            # full unit tests only
cargo build --release -p colina-binding --bin colina-sim   # headless sim CLI: --scene <file> --script <file> --watch <field>
```

**Three compile loops** (do not wait on compiles): the logic loop (`tools/l0.sh`, or `bacon check`; engine logic never touches wasm), the wasm loop (`bash tools/dev-wasm.sh` watches `crates` and `assets` and rebuilds the wasm package incrementally), and the gate / shipping loop (`tools/gate.sh`, CI, release builds — occasional and slow by design). `RUSTC_WRAPPER=sccache` speeds builds up (do not write it into `.cargo/config.toml`). Concurrent cargo runs wait on the package-cache lock: before timing or delivering, make sure no other cargo is running.

## wasm toolchain (Apple hosts)
Apple clang has no wasm32 backend, so the QuickJS C sources are compiled through a zig wrapper (`tools/zig-wasm-cc.sh`, serving as both CC and AR; zig comes from `$ZIG`, else from PATH). CI uses upstream clang and does not need this setup.

```sh
cargo install wasm-bindgen-cli                    # version must match wasm-bindgen in Cargo.lock; provides the test runner
mkdir -p .cargo && cp tools/cargo-config.toml .cargo/config.toml
bash tools/det-check.sh                           # native against the goldens; wasm same-host reproducibility
bash tools/save-check.sh                          # native against the save fixtures; wasm same-host reproducibility
```
`.cargo/` is not tracked. Locally the wasm package goes to `dist/wasm/` by default (not tracked).

## wasm package and hand-off
`bash tools/build-wasm.sh [release|dev]` writes every file a consumer needs into one directory (`COLINA_WASM_OUT`, relative to the caller's working directory; default `dist/wasm/`): the module, its wasm-bindgen glue (`--target web`, `from "env"` rewritten to `./env.js`) with `env.js`, the two `.d.ts` bindings, the generated host payload types and JSON Schema, copies of the two determinism goldens, and `manifest.txt` (engine commit, dirty flag, build profile). If a wasm-bindgen output change breaks the `env.js` rewrite, the script fails loudly. The types and schema are generated from the Rust host-payload structs and checked in under `crates/colina-engine/`; `cargo test -p colina-engine` fails when they drift. After an intentional payload type change, run `cargo test -p colina-engine --test type_export -- --ignored regenerate_type_artifacts` and commit the source and the artifacts together. Consumers use only this directory; they never read this repository's sources, test fixtures or tools.

## CI
GitHub Actions runs on demand only (`workflow_dispatch`); pushes and pull requests do not start it.
## This file
Overview and redlines only; details live in the scripts this file points to and in `THIRD_PARTY.md`. It shrinks as it grows.
