# colina engine — 工作区说明

**colina**：纯 2D 高性能游戏引擎（Rust 内核 + wgpu 渲染 + QuickJS/TypeScript 脚本，**Web 一等公民**）。目标品类：增量、幸存者、塔防、RPG。不做 3D、不做重物理、不做联机。

本仓只有引擎：`colina-engine`（核心：bevy ECS、BSN prefab、脚本 API 面）→ `colina-binding`（QuickJS 门面）→ `colina-runtime`（原生出货）/ `colina-engine-wasm`（Web 引擎宿主，画 canvas、零 UI）。消费引擎的应用与内部文档都在别的仓，本仓的文件里不出现它们的路径或编号。

**数据身份**：场景 `.scene`、Prefab `.prefab`、数据资产 `.asset`、烘焙 `.baked`、剪辑 `.clip` / 集 `.ani`；数据文件根字段 `"format": "colina"` 必填；项目清单 `project.cln`；GUID = UUID v7；许可 MIT OR Apache-2.0。

## 硬性纪律

- **判据先行**：没有机器可验证的出口判据不得开工。单批 ≤2k 行 / ≤3 天；任务卡 ≤500 行 / 半天（熔断线非禁区）；任务切竖不切横。
- **分级绿**：L0 保存/提交前（check + fmt + clippy，受影响 crate 子集，<30s，冷启动例外）→ L1 提交（选测 <2min）→ L2 push/批收口（全量单测 + golden 家族 <10min，异步后台跑、一行摘要制）→ L3 里程碑（bench / 压测 / soak，小时级）。
- **架构红线**（全部有 CI 机器检查，脚本在 `tools/`；写不出检查的红线明示降级为建议）：
  1. 依赖闭包（`redline_deps.sh`）：`colina-game` 的闭包禁 editor / egui；`colina-engine` 禁 VM、渲染、UI、wasm 边界；`colina-binding` 禁渲染、UI、wasm 边界；`colina-engine-wasm` 禁 UI；`colina-engine` 不直接依赖随机数 / 熵源 crate。
  2. QuickJS 仅主线程：句柄 newtype `!Send` / `!Sync`，越线程即编译错误。
  3. wasm 目标进 CI：编译检查随批，headless smoke 每里程碑。
  4. 模拟路径禁平台 libm 直用（`redline_libm.sh`），统一纯 Rust `libm` 或 LUT。
  5. unsafe 集中登记：每个 unsafe 使用点在其上方 3 行内带 `// unsafe-reason: <原因>`（`redline_unsafe.sh`）。
  6. 模拟系统只挂在受审计的 `Sim` 调度上（`redline_sim_order.sh`）；渲染序键不含运行期实体 ID（`redline_sort_key.sh`）；旧的 `Scale` 渲染尺寸组件不得回流（`redline_sprite_size.sh`）。
  7. 公开面：受跟踪文件里不得出现内部编号、内部文档路径、本机路径、消费方应用的路径或项目曾用名（`redline_public_surface.sh`）。
- **fail-soft**：任何解析 / 序列化失败 = 红字降级跳过，永不 panic / abort。数据不允许杀死引擎。
- **确定性四柱**：固定时间步 + counter-based RNG（u32 counter，模拟域禁持久状态）+ 纯 Rust libm + 分块确定性（chunk 由实体 ID 推导，绝不由 worker 数决定；模拟系统只写自身实体）。两份 golden（`crates/colina-engine/tests/fixtures/det_golden.txt`、`crates/colina-binding/tests/fixtures/det_script_golden.txt`）在原生与 wasm 上必须逐位一致，`bash tools/det-check.sh` 实跑。
- **依赖单源**：crates.io + `Cargo.lock` 钉版；新第三方登记 `THIRD_PARTY.md`，与 `deny.toml` 的许可白名单同步。离线构建：`cargo vendor vendor/` 之后用 `cargo --config tools/vendor-config.toml build` 传参，不覆盖 `.cargo/config.toml`。
- **脚本异常**：用户回调 throw 一律捕获 → 红字 + 计数熔断；fail-soft 默认，用户脚本永远不允许杀死引擎。
- **测试纪律**：单测禁 sleep / IO，毫秒级为纲，超 1s 须说明；改模块前先钉特征测试；golden 家族 = 金回放 / 截图两段式（各后端基线 + 结构断言）/ 序列化往返 / schema / pub API surface / RNG 向量 + 统计冒烟；cargo-mutant 里程碑抽检（工具期档）。
- **语言分账**：源码（注释、测试名、CLI 输出 / 诊断、日志标记）一律英文；中文只进说明性 Markdown。
- **发现即检查**：评审 / 走读发现的中等级别以上缺陷，修复必须附带防回归机器检查（突变自证：临时还原 bug，测试须变红）；同类二次出现 = 流程故障，须复盘。
- **提交**：Conventional Commits（`type(scope): subject`）。主题英文祈使句、≤72 字符、句末无句号；类型限 `feat` / `fix` / `perf` / `refactor` / `test` / `docs` / `build` / `ci` / `chore` / `revert`；默认单行，正文 ≤3 行说明原因 / 影响 / 风险；一任务一提交、绿点提交。

## 构建

```sh
bash tools/l0.sh colina-engine colina-binding     # L0：受影响 crate 子集的 fmt + check + clippy + test
cargo test --workspace                             # L2：全量单测
cargo clippy --workspace --all-targets -- -D warnings
cargo build --target wasm32-unknown-unknown -p colina-engine-wasm   # wasm 编译检查（CI 同款）
for s in tools/redline_*.sh; do bash "$s" || break; done             # 全部红线
```

**编译工作流三回路**（防"等编译"）：

1. **逻辑回路**（改 engine / binding，最常用）：`bash tools/l0.sh <crate>…`，或 `bacon check` 常驻自动重跑。改引擎逻辑不碰 wasm。
2. **wasm 回路**：终端 A `bash tools/dev-wasm.sh`（监听 `crates`、`assets` 的改动，增量重出 wasm 包，单 crate 改动秒级）；终端 B 跑消费方自己的开发回路。
3. **门禁 / 出货回路**（偶发，慢属预期）：`cargo test --workspace`、CI、release 构建。

可用 `RUSTC_WRAPPER=sccache` 加速（不要写进 `.cargo/config.toml`）。cargo 并发会互等包缓存锁：计时或交付前确认没有别的 cargo 在跑。

## wasm 工具链（Apple 主机）

Apple clang 没有 wasm32 后端，QuickJS 的 C 源经 zig 包装编译（`tools/zig-wasm-cc.sh`，同时充当 CC 与 AR；zig 取自 `$ZIG`，否则取 PATH）。CI 用上游 clang，不需要这些配置。

```sh
cargo install wasm-bindgen-cli                    # 版本须与 Cargo.lock 的 wasm-bindgen 一致；提供测试运行器
mkdir -p .cargo && cp tools/cargo-config.toml .cargo/config.toml
bash tools/det-check.sh                           # 原生 + wasm 对 golden，四段
```

`.cargo/` 不入库。本机的 wasm 包默认写到 `dist/wasm/`（不入库）。

## wasm 包与交接

`bash tools/build-wasm.sh [release|dev]` 产出消费方需要的全部文件，输出目录由 `COLINA_WASM_OUT` 指定（相对路径相对调用方的工作目录），不指定则写 `dist/wasm/`：

| 文件 | 内容 |
|---|---|
| `colina_engine_wasm_bg.wasm` | 模块本体 |
| `colina_engine_wasm.js` | wasm-bindgen 胶水（`--target web`），`from "env"` 已改写为 `./env.js` |
| `colina_engine_wasm.d.ts`、`colina_engine_wasm_bg.wasm.d.ts` | TypeScript 绑定 |
| `env.js` | QuickJS 时钟的宿主导入 |
| `golden/det_golden.txt`、`golden/det_script_golden.txt` | 确定性 golden 的副本，供消费方交叉核对自己运行的模块 |
| `manifest.txt` | 引擎提交号、是否带未提交改动、构建档 |

消费方只认这个目录，不读本仓的源码、测试夹具与工具。`wasm-bindgen` 的输出若变了导致 `env.js` 改写失败，脚本直接报错退出。

## 本文件纪律

只放总览与红线，细节住在这份文件指向的脚本注释与 `THIRD_PARTY.md` 里；膨胀即瘦身。
