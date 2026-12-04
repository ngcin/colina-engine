// Host clock shim for the wasm32-unknown-unknown build.
//
// rquickjs-sys's wasm build imports exactly one host function,
// `env.__rquickjs_host_now_us`, backing Date.now() / new Date(). wasm-bindgen's
// web glue turns that wasm import into `import * as env from "env"`, and the
// import map in index.html resolves the bare specifier "env" to this file.

export function __rquickjs_host_now_us() {
  return Date.now() * 1000; // microseconds since the unix epoch
}
