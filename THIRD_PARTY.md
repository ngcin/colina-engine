# THIRD_PARTY.md — 第三方依赖登记

> 规则：新第三方引入 = 本表加行 + `Cargo.lock` 钉版，同批完成；许可放宽与 `deny.toml` 的白名单同步。
> 只允许 crates.io 注册表源（`deny.toml [sources]` 已锁）；git 源 / 本地路径源须走决策记录。
> 离线构建：`cargo vendor vendor/` 之后用 `cargo --config tools/vendor-config.toml build` 传参，不覆盖 `.cargo/config.toml`。
> 直接依赖 = 各引擎 crate 的 `Cargo.toml` 所列；传递依赖只在需要登记许可放宽时列出。

| crate / 工具 | 版本 | 许可 | 用途 |
|---|---|---|---|
| bevy_ecs / bevy_app / bevy_asset / bevy_scene | 0.20.0 | MIT OR Apache-2.0 | ECS / App 骨架 + BSN prefab + observer；bevy 内部另带 glam 0.33.12 随其钉版，本仓 crate 用 glam 0.34.1 |
| glam | 0.34.1 | MIT OR Apache-2.0 | 数学类型（Vec2 等） |
| wgpu | 30.0.1 | MIT OR Apache-2.0 | 渲染抽象 |
| winit | 0.30.13 | MIT OR Apache-2.0 | 窗口与事件（原生壳） |
| kira | 0.12.6（`colina-audio` 的可选依赖，只在非 wasm32 目标生效，经非默认 feature `kira` 启用；`default-features = false`，只开 `cpal`、`mp3`、`ogg`、`vorbis`、`flac`、`wav`、`pcm`，不开默认的 `cpal-realtime-dbus`，Linux 因此不需要 dbus 头文件） | MIT OR Apache-2.0 | 原生输出层：设备输出加整条解码进内存的静态声部。传递 cpal 0.18.2（Apache-2.0）与 symphonia 0.6.1 全家（MPL-2.0）等共 30 个包，许可都在白名单内，无需放宽；默认构建、wasm32 档与 Linux CI 都不编它，只有带 `--features kira` 的构建参与 |
| pollster | 1.0.1 | MIT OR Apache-2.0 | 阻塞执行 wgpu 异步初始化 |
| bytemuck | 1.25.2（derive） | MIT OR Apache-2.0 | POD 转字节（GPU 缓冲上传，derive 免手写 unsafe） |
| log | 0.4.34 | MIT OR Apache-2.0 | 日志门面 |
| env_logger | 0.11.11 | MIT OR Apache-2.0 | log 后端（wgpu 校验错误可见） |
| libm | 0.2.16 | MIT OR Apache-2.0 | 纯 Rust 数学库（模拟路径统一实现，红线 4） |
| rquickjs | 0.14.0（预生成绑定 `src/bindings/<target>.rs`；内嵌 quickjs-ng 0.16.2 C 源 + wasm32 档 vendor wasi-libc / wasm-shim，版本随 rquickjs-sys 钉进 Cargo.lock） | MIT | QuickJS 绑定（刻意不开 `parallel`，与「QuickJS 仅主线程」的红线相冲） |
| serde | 1.0.229（derive） | MIT OR Apache-2.0 | 序列化框架（场景 / prefab JSON 与存档块体类型面） |
| serde_json | 1.0.154（`Map` 默认 BTreeMap，保确定性键序） | MIT OR Apache-2.0 | 作者态 `.scene` / `.prefab` JSON 解析与 golden 往返（未知字段保留） |
| postcard | 1.2.0（`default-features = false`，只开 `use-std`；硬依赖 `cobs 0.3.0`；可选的 `embedded-io` 进锁文件但不参与构建） | MIT OR Apache-2.0 | 存档体与存档块体的紧凑序列化（`colina-engine` 的 v1 世界存档体；`colina-save` 的容器格式自身是裸字节帧法，不绑 serde schema 演进） |
| zstd | 0.13.6（经 `zstd-safe 7.4.2` 到 `zstd-sys 2.2.0+zstd.1.6.0`，内嵌 libzstd 的 C 源；wasm32 档走 `tools/zig-wasm-cc.sh`） | BSD-3-Clause（三者同）；zstd-sys 另含 BSD-2-Clause | 存档容器整层压缩：单帧、带 content checksum |
| criterion | 0.7.0（`colina-save` 的 dev-dependency，仅非 wasm 目标；关默认特性，只开 `cargo_bench_support`；bench 专用，不进任何发布闭包） | Apache-2.0 OR MIT | 存档往返 microbench 的统计框架（`tools/bench-save.sh` 的判据来源） |
| png | 0.18.1（`colina-asset` 的运行时依赖（纹理导入解码）+ `colina-render` 的 dev-dependency（基准截图编解码）；传递 `flate2` / `miniz_oxide` / `fdeflate` / `crc32fast` 均为宽松许可，无需放宽白名单） | MIT OR Apache-2.0 | PNG 导入解码与截图 golden 的基线读写（`tools/shot-check.sh`） |
| guillotiere | 0.6.2（`colina-asset` 的运行时依赖；传递 `euclid 0.22.14`，同一许可） | MIT OR Apache-2.0 | 多图图集装箱的矩形分配器；解码、留边、区域与 `.baked` 格式仍由本仓实现 |
| cosmic-text | 0.19.0（`default-features = false`，只开 `std` + `swash`；不启 fontconfig、不扫系统字体目录；传递闭包 harfrust 0.5.2（MIT，整形）、skrifa 0.40.0 / 0.44.0、read-fonts 0.37.0 / 0.41.0、font-types 0.11.3 / 0.12.7、zeno 0.3.3、yazi 0.2.2、self_cell 1.3.0（Apache-2.0 OR GPL-2.0-only，走 Apache-2.0 分支）、rangemap 1.9.0、smol_str 0.2.2、rustc-hash 2.1.3、linebender_resource_handle 0.1.1、core_maths 0.1.1、unicode-bidi 0.3.18（段落方向）、unicode-linebreak 0.1.5（断行机会）、unicode-script 0.5.8（文字系统）、sys-locale 0.3.2（`std` 特性带入；本仓不取系统 locale，`Faces::new` 显式传 `en-US`），均在同一白名单内） | MIT OR Apache-2.0 | 文本整形与光栅化的单一实现（`colina-text`），纯 Rust、native 与 wasm32 同源 |
| fontdb | 0.23.0（`default-features = false`，只开 `std`；经 cosmic-text 的 `std` 特性连带启用 `memmap`（含 `fs`），本仓不调文件加载路径，字体只以字节进入；传递 tinyvec 1.13.3） | MIT | 字体面数据库：从宿主字节解析 face、族名与 PostScript 名 |
| swash | 0.2.10（经 cosmic-text 的 `swash` 特性启用；`render` + `scale`，传递 zeno / yazi / ttf-parser 0.25.1） | Apache-2.0 OR MIT | 字形轮廓光栅化成 alpha 位图（glyph 图集的像素来源） |
| ttf-parser | 0.25.1（`colina-text` 的直接依赖；默认特性全开，与 swash / fontdb 闭包里的是同一份） | MIT OR Apache-2.0 | 字体准入校验：在 fontdb 只读表目录之外，解析 face 与逐字形包围盒，拦下会 panic 文本栈的损坏 |
| taffy | 0.16.1（`default-features = false`，只开 `std` + `taffy_tree` + `flexbox`；不开 grid 与 block；传递 slotmap 1.1.1（Zlib）与闭包内已有的 rustc-hash） | MIT | 面板层节点树的 flexbox 布局（`colina-ui` 叶子 crate 的唯一布局实现） |
| colina-placeholder.ttf（`assets/fonts/`，本仓生成） | 由 `tools/make-placeholder-font.py` 生成并入库，1172 B | 无第三方内容（字形矩形由脚本写出） | 富文本行内图标的占位字形：`U+E000+i`，1 em 宽的空字形，只整形不光栅化 |
| schemars | 1.2.3（默认特性 derive + std） | MIT | 宿主载荷类型的 JSON Schema 派生（生成物入库） |
| ts-rs | 12.0.1（`default-features = false`，仅 `serde-compat`） | MIT | 宿主载荷类型的 TypeScript 声明生成（生成物入库） |
| uuid | 1.28.0（workspace 声明 features = serde；`colina-asset` 另开 v7，wasm32 目标再加 js（uuid 的 wasm-bindgen / js-sys 依赖是目标门控）。native 闭包经 v7 传递引入 `getrandom 0.4.3`（此前经 bevy_asset / bevy_reflect / bevy_scene 已在闭包内，可用 `cargo tree -p colina-engine -i getrandom@0.4.3` 查到）。红线只禁 `colina-engine` 直接依赖随机源） | Apache-2.0 OR MIT | `AssetGuid` 资产 GUID 类型（parse / display / serde）与资产管线里的 UUID v7 生成 |
| wasm-bindgen | 0.2.129 | MIT OR Apache-2.0 | wasm / JS 绑定（Web 目标入口） |
| wasm-bindgen-futures | 0.4.79 | MIT OR Apache-2.0 | wasm 侧 async（wgpu 的 WebGPU 初始化不可阻塞） |
| serde-wasm-bindgen | 0.6.5 | MIT OR Apache-2.0 | 宿主载荷结构体（选中快照、统计）直接序列化成 JS 对象（仅 `colina-engine-wasm` 的 wasm32 目标依赖；64 位实体 id 走 `bigint`） |
| web-sys | 0.3.106（Document / Window / HtmlCanvasElement / console） | MIT OR Apache-2.0 | 浏览器 API 绑定（canvas 与 console） |
| js-sys | 0.3.106 | MIT OR Apache-2.0 | JS 内建类型绑定（wasm 档 QuickJS 时钟的宿主导入） |
| console_error_panic_hook | 0.1.7 | MIT OR Apache-2.0 | wasm panic → console 红字 |
| wasm-bindgen-test | 0.3.79 | MIT OR Apache-2.0 | wasm 测试通道：`colina-engine` 的 `det_golden` 与 `colina-binding` 的 `watchdog` 在 wasm32 上经 Node 实跑，仅 wasm32 target 的 dev-dependency，由 `tools/det-check.sh` / `tools/watchdog-check.sh` 调用；配套 wasm-bindgen-cli |
| Roboto Medium（`Latin-subset.ttf`，测试夹具） | 32,480 B 子集，随 `crates/colina-text/tests/fonts/LICENSE-Apache-2.0.txt` 入库 | Apache-2.0 | `colina-text` 测试里的整形与光栅化夹具；生产字体一律作为项目数据运行时加载 |
