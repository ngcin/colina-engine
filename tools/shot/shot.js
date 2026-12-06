// Capture the reference frame through the engine's web renderer and hand the
// pixels to the local collector. Served next to the built wasm package.
//
// The backend comes from the page URL (`?backend=auto|webgpu|webgl2`) so a
// round pins exactly one end. The engine entry never falls back for an
// explicit name, so a page cannot quietly answer with another backend.
import init, {
  capture_reference_frame_with_backend,
  reference_frame_size,
} from "./colina_engine_wasm.js";

async function post(body) {
  const response = await fetch("/shot", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!response.ok) {
    throw new Error(`collector answered ${response.status}`);
  }
}

function base64(bytes) {
  let text = "";
  for (let offset = 0; offset < bytes.length; offset += 0x8000) {
    text += String.fromCharCode.apply(null, bytes.subarray(offset, offset + 0x8000));
  }
  return btoa(text);
}

async function main() {
  const backend = new URLSearchParams(window.location.search).get("backend");
  if (backend === null) {
    throw new Error("the shot page needs ?backend=auto|webgpu|webgl2");
  }
  await init();
  // Detached on purpose: only the GPU device and queue are used.
  const [width, height] = reference_frame_size();
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const shot = await capture_reference_frame_with_backend(canvas, backend);
  await post({
    ok: true,
    end: shot.backend,
    width: shot.width,
    height: shot.height,
    rgba: base64(shot.pixels),
  });
}

main().catch(async (error) => {
  const text = error && error.stack ? error.stack : String(error);
  try {
    await post({ ok: false, error: text });
  } catch (_) {
    // The collector is gone; the driver reports the timeout.
  }
});
