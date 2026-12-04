# colina

纯 2D 高性能游戏引擎：Rust 内核 · wgpu 渲染 · QuickJS/TypeScript 脚本 · **Web 一等公民**。

目标品类：增量 · 幸存者 · 塔防 · RPG。不做 3D / 重物理 / 联机。

| crate | 内容 |
|---|---|
| `colina-engine` | 核心：bevy ECS、BSN prefab 场景、脚本 API 面、确定性模拟 |
| `colina-binding` | QuickJS 门面：把 `engine.*` 脚本表绑到引擎上，fail-soft |
| `colina-runtime` | 原生出货壳（winit + wgpu） |
| `colina-engine-wasm` | Web 引擎宿主：在 canvas 上渲染，零 UI |

工作区规则与红线见 [AGENTS.md](./AGENTS.md)。

## 构建

```sh
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo build --target wasm32-unknown-unknown -p colina-engine-wasm
for s in tools/redline_*.sh; do bash "$s" || break; done
```

## wasm 包

`bash tools/build-wasm.sh` 把引擎编成 wasm 并连同 JS 胶水、类型声明和确定性 golden 写进一个目录（默认 `dist/wasm/`，用 `COLINA_WASM_OUT` 另行指定）。消费方只需要这个目录。

Apple 主机上 QuickJS 的 C 源需要 zig 来编译，测试运行器需要 `wasm-bindgen-cli`：

```sh
cargo install wasm-bindgen-cli   # version must match wasm-bindgen in Cargo.lock
mkdir -p .cargo && cp tools/cargo-config.toml .cargo/config.toml
bash tools/det-check.sh
```

许可：MIT OR Apache-2.0。
