# colina

[English](#english) · [中文](#中文)

## English

A pure 2D, high-performance game engine: Rust core · wgpu rendering · QuickJS/TypeScript scripting.

Target genres: incremental · survivors · tower defense · RPG. No 3D, no heavy physics, no networking.

| crate | contents |
|---|---|
| `colina-engine` | core: bevy ECS, BSN prefab scenes, script API surface, deterministic simulation |
| `colina-binding` | QuickJS facade: binds the `engine.*` script table to the engine, fail-soft |
| `colina-render` | the 2D sprite renderer every host draws through: pipeline, packing, letterbox, GPU ledger, offscreen capture |
| `colina-runtime` | native shipping shell (winit + wgpu) |
| `colina-engine-wasm` | web engine host: renders to a canvas, no UI |
| `colina-save` | save-file container: one checksummed zstd frame around length-framed, versioned postcard blocks |
| `colina-asset` | asset pipeline: UUID v7 identity, `.meta` sidecars, `project.cln`, the generated index, PNG import, baked textures, the non-blocking loader |
| `colina-text` | text stack: font bytes to shaped glyph quads, a rasterized glyph page (pure Rust on native and wasm) |

Workspace rules and redlines: [AGENTS.md](./AGENTS.md).

### Build

```sh
bash tools/gate.sh                              # batch close-out: lint + tests + redlines + golden, one verdict line per group
bash tools/l0.sh colina-engine colina-binding   # while developing: the affected crates only
```

### wasm package

`bash tools/build-wasm.sh` builds the engine to wasm and writes the JS glue, the generated host payload type declarations and JSON Schema, and the determinism goldens into one directory (default `dist/wasm/`, override with `COLINA_WASM_OUT`). Consumers need only that directory.

On Apple hosts the QuickJS C sources are compiled through zig, and the test runner needs `wasm-bindgen-cli`:

```sh
cargo install wasm-bindgen-cli   # version must match wasm-bindgen in Cargo.lock
mkdir -p .cargo && cp tools/cargo-config.toml .cargo/config.toml
bash tools/det-check.sh
bash tools/save-check.sh
```

### Determinism

Fixed timestep, counter-based RNG, pure-Rust libm and chunk determinism; the two checked-in goldens match bit for bit on native and wasm (`bash tools/det-check.sh`).

### CI

GitHub Actions runs on demand only (`workflow_dispatch`); pushes and pull requests do not start it.

### License

MIT. See [LICENSE-MIT](./LICENSE-MIT).

## 中文

纯 2D 高性能游戏引擎：Rust 内核 · wgpu 渲染 · QuickJS/TypeScript 脚本。

目标品类：增量 · 幸存者 · 塔防 · RPG。不做 3D / 重物理 / 联机。

| crate | 内容 |
|---|---|
| `colina-engine` | 核心：bevy ECS、BSN prefab 场景、脚本 API 面、确定性模拟 |
| `colina-binding` | QuickJS 门面：把 `engine.*` 脚本表绑到引擎上，fail-soft |
| `colina-render` | 所有宿主共用的 2D 精灵渲染器：管线、打包、letterbox、GPU 资源账本、离屏捕获 |
| `colina-runtime` | 原生出货壳（winit + wgpu） |
| `colina-engine-wasm` | Web 引擎宿主：在 canvas 上渲染，零 UI |
| `colina-save` | 存档容器：一帧带 checksum 的 zstd，包住按长度分帧、带版本的 postcard 块 |

工作区规则与红线见 [AGENTS.md](./AGENTS.md)。

### 构建

```sh
bash tools/gate.sh                              # 批收口：lint + 测试 + 红线 + golden，每组一行判决
bash tools/l0.sh colina-engine colina-binding   # 开发中：只跑受影响的 crate
```

### wasm 包

`bash tools/build-wasm.sh` 把引擎编成 wasm 并连同 JS 胶水、生成的宿主载荷类型声明与 JSON Schema、确定性 golden 写进一个目录（默认 `dist/wasm/`，用 `COLINA_WASM_OUT` 另行指定）。消费方只需要这个目录。

Apple 主机上 QuickJS 的 C 源需要 zig 来编译，测试运行器需要 `wasm-bindgen-cli`：

```sh
cargo install wasm-bindgen-cli   # 版本须与 Cargo.lock 的 wasm-bindgen 一致
mkdir -p .cargo && cp tools/cargo-config.toml .cargo/config.toml
bash tools/det-check.sh
bash tools/save-check.sh
```

### 确定性

固定时间步、counter-based RNG、纯 Rust libm 与分块确定性；两份入库 golden 在原生与 wasm 上逐位一致（`bash tools/det-check.sh`）。

### CI

GitHub Actions 只支持手动触发（`workflow_dispatch`）；推送与拉取请求不会启动它。

### 许可

MIT，见 [LICENSE-MIT](./LICENSE-MIT)。
