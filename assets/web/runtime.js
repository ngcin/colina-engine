// Web embedding runtime: the only page-side implementation of the engine
// host. A page gives it a canvas, the address of a build manifest and an
// optional save backend; the runtime fetches the hand-off package, builds the
// wasm host, installs the project, enters play and runs the frame loop.
//
// The module is plain ES modules with no dependencies and no build step. The
// wasm glue is imported from `boot()`, so the pure helpers below can be
// imported and tested in a process without a window or a DOM. Nothing at this
// level reads `window`, `document` or the network.
//
// The manifest and the bytes it names are external data: a bad row is one red
// line and is skipped, while the four things the page cannot live without
// (manifest root fields, entry scene, script, font) end the boot with an
// English error.

/** Largest device pixel ratio the canvas backing store is sized to. */
export const MAX_DPR = 2;

/** A frame gap longer than this is a host suspend, not a slow frame. */
export const SUSPEND_GAP_SECONDS = 1;

/** Longest error bar kept in memory; the dropped count is shown separately. */
export const ERROR_LINE_LIMIT = 256;

/** Save slot range the script surface uses. */
export const SAVE_SLOT_MIN = 1;
export const SAVE_SLOT_MAX = 8;
/** Longest save label in UTF-8 bytes. */
export const SAVE_MAX_LABEL_BYTES = 64;
/** One save body cap, the same 32 MiB the binary asset reads use. */
export const SAVE_MAX_BODY_BYTES = 32 * 1024 * 1024;

/** Prefs table limits, the same ones the script surface enforces. */
export const PREFS_MAX_KEY_BYTES = 64;
export const PREFS_MAX_VALUE_BYTES = 256;
export const PREFS_MAX_ENTRIES = 64;
export const PREFS_MAX_FILE_BYTES = 64 * 1024;

/** IndexedDB layout of the page's save space: labels and bodies in two object
 *  stores keyed by `[project.name, slot]`, the prefs container keyed by
 *  `project.name` alone. */
export const SAVE_DB_NAME = 'colina-saves';
export const SAVE_DB_VERSION = 2;
export const SAVE_STORE_LABELS = 'labels';
export const SAVE_STORE_SAVES = 'saves';
export const SAVE_STORE_PREFS = 'prefs';

/** A batch of prefs writes is sent this long after the last push, so a slider
 *  drag produces one write instead of one per frame. */
const PREFS_WRITE_DELAY_MS = 200;

/** Monotonic milliseconds for the prefs debounce. */
function nowMs() {
  if (typeof performance !== 'undefined' && typeof performance.now === 'function') return performance.now();
  return Date.now();
}

const STATUS_MS = 500;

// ---- pure helpers (no DOM, no wasm) ----

/** A frame gap longer than one second is a suspend: the whole raw gap is
 *  settled in one script callback and the frame draws at dt 0. A paused host
 *  never settles, so a page left paused does not accrue offline time. */
export function frameTiming(now, last, paused, rate) {
  const raw = (now - last) / 1000;
  if (raw > SUSPEND_GAP_SECONDS) {
    return { dt: 0, settle: paused ? 0 : raw };
  }
  return { dt: Math.min(raw, 0.05) * rate, settle: 0 };
}

const PROTOCOL = /^[A-Za-z][A-Za-z0-9+.-]*:/;

/** One manifest `file` value. It must be a relative address: no protocol or
 *  host, no backslash, no `..` segment after one decode, and no leading `/`.
 *  A malformed escape rejects the path instead of escaping the check. */
export function isSafeFileRef(value) {
  if (typeof value !== 'string' || value.length === 0) return false;
  if (PROTOCOL.test(value)) return false;
  if (value.startsWith('//')) return false;
  if (value.includes('\\')) return false;
  let decoded;
  try {
    decoded = decodeURIComponent(value);
  } catch {
    return false;
  }
  if (decoded.includes('\\')) return false;
  if (decoded.startsWith('/')) return false;
  if (decoded.startsWith('//')) return false;
  if (decoded.split('/').includes('..')) return false;
  return true;
}

function isRecord(value) {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function isNonEmptyString(value) {
  return typeof value === 'string' && value.length > 0;
}

/** Whether `value` is a well-formed Unicode string: no lone surrogate.
 *  `encodeURIComponent` throws URIError on one, so a non-well-formed key is
 *  refused here instead of rejecting the whole `load_scenes` payload. */
function isWellFormedString(value) {
  try {
    encodeURIComponent(value);
    return true;
  } catch {
    return false;
  }
}

/** Whether `value` is a safe project-relative asset key, the same rule the
 *  table library applies: 1..=1024 UTF-8 bytes, forward slashes only, no
 *  `..` segment and not absolute. */
function isSafeAssetKey(value) {
  if (typeof value !== 'string' || value.length === 0) return false;
  if (!isWellFormedString(value)) return false;
  if (new TextEncoder().encode(value).length > 1024) return false;
  if (value.startsWith('/')) return false;
  if (value.includes('\\')) return false;
  if (value.split('/').includes('..')) return false;
  return true;
}

function fileRow(row, field, errors) {
  if (!isRecord(row)) {
    errors.push(`manifest ${field}: missing or not an object`);
    return null;
  }
  if (!isSafeFileRef(row.file)) {
    errors.push(`manifest ${field}.file: not a safe relative path`);
    return null;
  }
  return { file: row.file };
}

function rows(rowsValue, field, errors, validate) {
  const out = [];
  if (rowsValue === undefined) return out;
  if (!Array.isArray(rowsValue)) {
    errors.push(`manifest ${field}: not an array, skipped`);
    return out;
  }
  rowsValue.forEach((row, index) => {
    const kept = validate(row);
    if (kept === null) {
      errors.push(`manifest ${field}[${index}]: skipped, malformed row`);
      return;
    }
    out.push(kept);
  });
  return out;
}

/** Validate and normalize one build manifest. The root fields and the entry
 *  scene, script and font are fatal; every asset list row is checked alone,
 *  so one bad row costs that row and nothing else. */
export function validateManifest(raw) {
  const errors = [];
  if (!isRecord(raw)) {
    return { ok: false, error: 'manifest: root must be a JSON object', errors };
  }
  const fatal = [];
  if (raw.format !== 'colina') fatal.push('manifest format must be "colina"');
  if (raw.kind !== 'web') fatal.push('manifest kind must be "web"');
  if (raw.version !== 1) fatal.push('manifest version must be 1');
  const entryScene = fileRow(raw.entryScene, 'entryScene', fatal);
  const script = fileRow(raw.script, 'script', fatal);
  const font = fileRow(raw.font, 'font', fatal);
  if (fatal.length > 0) return { ok: false, error: fatal.join('; '), errors };

  // Without a name there is no safe save space: two games on one origin
  // would share their slot tables. The page still runs with saves off.
  let project = null;
  if (isRecord(raw.project) && isNonEmptyString(raw.project.name)) {
    project = { name: raw.project.name };
  } else {
    errors.push('manifest project.name: missing or not a string, saves are disabled for this page');
  }

  const manifest = {
    format: 'colina',
    kind: 'web',
    version: 1,
    engine: typeof raw.engine === 'string' ? raw.engine : null,
    project,
    entryScene,
    script,
    font,
    index: rows(raw.index, 'index', errors, (row) => {
      if (!isRecord(row) || !isNonEmptyString(row.key) || typeof row.meta !== 'string') return null;
      return { key: row.key, meta: row.meta };
    }),
    textures: rows(raw.textures, 'textures', errors, (row) => {
      if (
        !isRecord(row) ||
        !isNonEmptyString(row.guid) ||
        !isNonEmptyString(row.key) ||
        !isSafeFileRef(row.file)
      ) {
        return null;
      }
      return { guid: row.guid, key: row.key, file: row.file };
    }),
    packs: rows(raw.packs, 'packs', errors, (row) => {
      if (!isRecord(row) || !Array.isArray(row.guids) || row.guids.length === 0) return null;
      if (!row.guids.every((guid) => isNonEmptyString(guid)) || !isSafeFileRef(row.file)) return null;
      return { guids: [...row.guids], file: row.file };
    }),
    clips: rows(raw.clips, 'clips', errors, (row) => {
      if (!isRecord(row) || !isNonEmptyString(row.key) || !isNonEmptyString(row.guid)) return null;
      if (typeof row.text !== 'string') return null;
      return { key: row.key, guid: row.guid, text: row.text };
    }),
    tables: rows(raw.tables, 'tables', errors, (row) => {
      if (!isRecord(row) || !isNonEmptyString(row.key) || !isNonEmptyString(row.guid)) return null;
      if (typeof row.text !== 'string') return null;
      return { key: row.key, guid: row.guid, text: row.text };
    }),
    prefabs: rows(raw.prefabs, 'prefabs', errors, (row) => {
      if (!isRecord(row) || !isNonEmptyString(row.key) || !isNonEmptyString(row.guid)) return null;
      if (typeof row.text !== 'string') return null;
      return { key: row.key, guid: row.guid, text: row.text };
    }),
    tilesets: rows(raw.tilesets, 'tilesets', errors, (row) => {
      if (!isRecord(row) || !isNonEmptyString(row.key) || !isNonEmptyString(row.guid)) return null;
      if (typeof row.text !== 'string') return null;
      return { key: row.key, guid: row.guid, text: row.text };
    }),
    sets: rows(raw.sets, 'sets', errors, (row) => {
      if (!isRecord(row) || !isNonEmptyString(row.key) || !isNonEmptyString(row.guid)) return null;
      if (typeof row.text !== 'string') return null;
      return { key: row.key, guid: row.guid, text: row.text };
    }),
    scenes: rows(raw.scenes, 'scenes', errors, (row) => {
      if (!isRecord(row) || !isSafeAssetKey(row.key) || !isSafeFileRef(row.file)) return null;
      return { key: row.key, file: row.file };
    }),
    audio: rows(raw.audio, 'audio', errors, (row) => {
      if (
        !isRecord(row) ||
        !isNonEmptyString(row.guid) ||
        !isNonEmptyString(row.key) ||
        !isSafeFileRef(row.file)
      ) {
        return null;
      }
      return { guid: row.guid, key: row.key, file: row.file };
    }),
  };
  return { ok: true, manifest, errors };
}

/** Keys whose default scrolls or moves focus in the page. Only these take
 *  `preventDefault`; the rest of the forwarded keys keep the browser default
 *  (a refresh key must still refresh). */
const PAGE_KEYS = new Set([
  'Space',
  'ArrowUp',
  'ArrowDown',
  'ArrowLeft',
  'ArrowRight',
  'PageUp',
  'PageDown',
  'Home',
  'End',
  'Tab',
]);

/** What one key event does to the play script. A text field owns its keys; a
 *  press with Meta or Ctrl belongs to the browser; a repeated press is not a
 *  second press; a release is always forwarded so a key can never stick.
 *  `typing` blocks both forwarding and the default, because the page's own
 *  field must keep typing. */
export function keyAction(down, metaKey, ctrlKey, repeat, typing, code) {
  if (typing) return { forward: false, preventDefault: false };
  if (!down) return { forward: true, preventDefault: false };
  if (metaKey || ctrlKey) return { forward: false, preventDefault: false };
  const pageKey = PAGE_KEYS.has(code);
  if (repeat) return { forward: false, preventDefault: pageKey };
  return { forward: true, preventDefault: pageKey };
}

/** True when the event target is a field that owns the keyboard. */
function typingIn(target) {
  if (!target || typeof target !== 'object') return false;
  const tag = target.tagName;
  if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return true;
  return target.isContentEditable === true;
}

/** One wheel event's vertical delta in logical pixels: line mode counts 16 px
 *  a line, pixel mode passes through. */
export function wheelDelta(deltaY, deltaMode) {
  return deltaMode === 1 ? deltaY * 16 : deltaY;
}

/** Append one line to the capped error state. Past the limit the line is
 *  dropped and only the dropped count grows; the state is never mutated. */
export function appendError(state, line) {
  const lines = Array.isArray(state?.lines) ? state.lines : [];
  const dropped = Number.isInteger(state?.dropped) ? state.dropped : 0;
  if (lines.length < ERROR_LINE_LIMIT) {
    return { lines: [...lines, String(line)], dropped };
  }
  return { lines, dropped: dropped + 1 };
}

/** Script log lines that are failures: an `engine.*` API refusal, a failed
 *  save call, or a note about a host-invoked script callback. Everything else
 *  is play output and stays a normal line. */
const ENGINE_ERROR_LINE = [
  /^engine\.[a-z0-9_.]+:/,
  /^save (load|write|read) failed\b/,
  /^call_script:/,
];

/** True when one `drain_logs()` line belongs in the page error bar. */
export function engineErrorLine(line) {
  if (typeof line !== 'string') return false;
  return ENGINE_ERROR_LINE.some((pattern) => pattern.test(line));
}

/** The error-bar text of one script event; the same text the editor console
 *  shows for the same event. */
export function scriptEventText(ev) {
  if (ev.kind === 'error') return ev.text ? `[script ${ev.count}] ${ev.text}` : `[script] error #${ev.count}`;
  return `script fuse tripped (${ev.count} errors) — callbacks paused, engine continues`;
}

/** Turns successive `stats()` readouts into script events. The fields are the
 *  raw snake_case ones the page host serializes. An error is reported when the
 *  (count, message) pair changed and a message is present: a count lower than
 *  before means the fuse was reset, so the errors since then are news too. The
 *  fuse is announced once per trip and re-armed while it is not tripped. */
export function createScriptWatch() {
  let seenCount = 0;
  let seenText = null;
  let announced = false;
  return {
    poll(stats) {
      const out = [];
      const count = stats && typeof stats.script_errors === 'number' ? stats.script_errors : 0;
      const text = stats && typeof stats.script_error === 'string' ? stats.script_error : null;
      if ((count !== seenCount || text !== seenText) && text !== null) {
        out.push({ kind: 'error', count, text });
      }
      seenCount = count;
      seenText = text;
      if (stats && stats.fuse_tripped === true) {
        if (!announced) out.push({ kind: 'fuse', count });
        announced = true;
      } else {
        announced = false;
      }
      return out;
    },
  };
}

/** Turns successive `text_report()` readouts into one red line per session.
 *  The host lists the codepoints laid out without a glyph this frame (at most
 *  16, reset every frame); each codepoint is reported once, ascending, with at
 *  least four uppercase hex digits. An absent or empty list answers null. */
export function createMissingGlyphWatch() {
  /** @type {Set<number>} */
  const seen = new Set();
  return {
    poll(report) {
      const missing = report && typeof report === 'object' ? report.missing : undefined;
      if (!Array.isArray(missing) || missing.length === 0) return null;
      /** @type {Set<number>} */
      const fresh = new Set();
      for (const codepoint of missing) {
        if (!Number.isInteger(codepoint) || codepoint < 0 || codepoint > 0x10ffff) continue;
        fresh.add(codepoint);
      }
      /** @type {number[]} */
      const news = [];
      for (const codepoint of fresh) {
        if (!seen.has(codepoint)) news.push(codepoint);
        seen.add(codepoint);
      }
      if (news.length === 0) return null;
      news.sort((a, b) => a - b);
      const text = news.map((codepoint) => `U+${codepoint.toString(16).toUpperCase().padStart(4, '0')}`);
      return `missing glyphs: ${text.join(' ')}`;
    },
  };
}

/** The probe surface is opt-in: only a page addressed with `?probe=1` gets
 *  `window.__colina` and `window.__colinaRuntime`. */
export function probeEnabled(search) {
  if (typeof search !== 'string') return false;
  return new URLSearchParams(search).get('probe') === '1';
}

/** The four checks every `store` passes before a backend writes it. The
 *  messages are part of the page contract; the web smoke matches them. */
function saveWriteRefusal(slot, label, bytes) {
  if (!Number.isInteger(slot) || slot < SAVE_SLOT_MIN || slot > SAVE_SLOT_MAX) {
    return `save slot ${slot} is outside ${SAVE_SLOT_MIN}..${SAVE_SLOT_MAX}`;
  }
  const text = typeof label === 'string' ? label : '';
  if (new TextEncoder().encode(text).length > SAVE_MAX_LABEL_BYTES) {
    return `save label is longer than ${SAVE_MAX_LABEL_BYTES} bytes`;
  }
  if (!(bytes instanceof Uint8Array)) {
    return 'save body is not a byte array';
  }
  if (bytes.length > SAVE_MAX_BODY_BYTES) {
    return `save body is larger than ${SAVE_MAX_BODY_BYTES} bytes`;
  }
  return null;
}

/** A prefs key: 1 to 64 ASCII identifier characters. */
const PREFS_KEY = /^[A-Za-z0-9_.-]{1,64}$/;

/** True when one value meets the prefs value rule: a boolean, a finite number,
 *  or a string of at most 256 UTF-8 bytes. */
function isPrefValue(value) {
  if (typeof value === 'boolean') return true;
  if (typeof value === 'number') return Number.isFinite(value);
  if (typeof value === 'string') return new TextEncoder().encode(value).length <= PREFS_MAX_VALUE_BYTES;
  return false;
}

/** Why one key or value is not a valid prefs entry, or null when it is. */
function prefsRefusal(entry) {
  if (!isRecord(entry)) return 'a prefs entry is not an object';
  if (typeof entry.key !== 'string') return 'a pref key is not a string';
  if (!PREFS_KEY.test(entry.key)) {
    return `pref key ${JSON.stringify(entry.key)} is not a valid key`;
  }
  if (!isPrefValue(entry.value)) {
    return `pref value for ${JSON.stringify(entry.key)} is not a boolean, a finite number or a string of at most ${PREFS_MAX_VALUE_BYTES} bytes`;
  }
  return null;
}

/** The exact bytes of one prefs table: keys ascending, two-space indent, one
 *  trailing newline. The object is built by hand because a JSON object puts
 *  integer-like keys in numeric order, which would break the ascending rule. */
function prefsFileText(entries) {
  const lines = entries.map(
    (entry) => `    ${JSON.stringify(entry.key)}: ${JSON.stringify(entry.value)}`,
  );
  const body = lines.length === 0 ? '{}' : `{\n${lines.join(',\n')}\n  }`;
  return `{\n  "format": "colina",\n  "version": 1,\n  "prefs": ${body}\n}\n`;
}

/** Validate, sort and serialize one prefs table. Repeated keys keep the last
 *  value; more than 64 entries and a serialized record past 64 KiB are
 *  refused with one English line. */
function normalizePrefsTable(prefs) {
  if (!Array.isArray(prefs)) return { ok: false, error: 'prefs table is not an array' };
  const table = new Map();
  for (const entry of prefs) {
    const refusal = prefsRefusal(entry);
    if (refusal !== null) return { ok: false, error: refusal };
    table.set(entry.key, entry.value);
  }
  if (table.size > PREFS_MAX_ENTRIES) {
    return { ok: false, error: `prefs table has more than ${PREFS_MAX_ENTRIES} entries` };
  }
  const entries = [...table.keys()]
    .sort()
    .map((key) => ({ key, value: table.get(key) }));
  const bytes = new TextEncoder().encode(prefsFileText(entries));
  if (bytes.length > PREFS_MAX_FILE_BYTES) {
    return { ok: false, error: `prefs record is larger than ${PREFS_MAX_FILE_BYTES} bytes` };
  }
  return { ok: true, entries, bytes };
}

/** Serialize one prefs table into the container bytes the backends store. */
export function serializePrefsFile(prefs) {
  const normalized = normalizePrefsTable(prefs);
  if (!normalized.ok) return normalized;
  return { ok: true, bytes: normalized.bytes };
}

/** Parse one prefs container. Anything that is not the exact container is a
 *  bad record: oversized, not UTF-8, not JSON, wrong root, version or prefs
 *  field, an invalid key or value, or more than 64 keys. */
export function parsePrefsFile(bytes) {
  if (!(bytes instanceof Uint8Array)) return { ok: false, error: 'prefs record is not a byte array' };
  if (bytes.length > PREFS_MAX_FILE_BYTES) {
    return { ok: false, error: `prefs record is larger than ${PREFS_MAX_FILE_BYTES} bytes` };
  }
  let text;
  try {
    text = new TextDecoder('utf-8', { fatal: true }).decode(bytes);
  } catch {
    return { ok: false, error: 'prefs record is not valid UTF-8' };
  }
  let raw;
  try {
    raw = JSON.parse(text);
  } catch {
    return { ok: false, error: 'prefs record is not valid JSON' };
  }
  if (!isRecord(raw)) return { ok: false, error: 'prefs record root is not an object' };
  if (raw.format !== 'colina') return { ok: false, error: 'prefs record format must be "colina"' };
  if (raw.version !== 1) return { ok: false, error: 'prefs record version must be 1' };
  if (!isRecord(raw.prefs)) return { ok: false, error: 'prefs record prefs is not an object' };
  const keys = Object.keys(raw.prefs);
  if (keys.length > PREFS_MAX_ENTRIES) {
    return { ok: false, error: `prefs record has more than ${PREFS_MAX_ENTRIES} entries` };
  }
  const table = [];
  for (const key of keys) {
    if (typeof key !== 'string' || !PREFS_KEY.test(key)) {
      return { ok: false, error: 'prefs record has an invalid key' };
    }
    if (!isPrefValue(raw.prefs[key])) {
      return { ok: false, error: `prefs record has an invalid value for ${JSON.stringify(key)}` };
    }
    table.push({ key, value: raw.prefs[key] });
  }
  table.sort((a, b) => (a.key < b.key ? -1 : a.key > b.key ? 1 : 0));
  return { ok: true, prefs: table };
}

/** One stored record as `readPrefs` reports it: no record is an empty table,
 *  a damaged one is an empty table plus the reason it was dropped. */
function storedPrefsResult(record) {
  if (record === undefined) return { ok: true, prefs: [], warning: null };
  if (!(record instanceof Uint8Array)) {
    return { ok: true, prefs: [], warning: 'prefs record is not a byte array' };
  }
  const parsed = parsePrefsFile(record);
  if (!parsed.ok) return { ok: true, prefs: [], warning: parsed.error };
  return { ok: true, prefs: parsed.prefs, warning: null };
}

/** The in-page save backend: it keeps slots and the prefs table only while the
 *  page lives. The persistent backend in `createIndexedDbStorage` answers the
 *  same interface. */
export function createMemoryStorage() {
  /** @type {Map<number, { label: string, bytes: Uint8Array }>} */
  const slots = new Map();
  /** @type {Uint8Array | null} */
  let prefs = null;
  const table = () =>
    [...slots.entries()]
      .map(([slot, entry]) => ({ slot, label: entry.label }))
      .sort((a, b) => a.slot - b.slot);
  return {
    async list() {
      return { ok: true, slots: table() };
    },
    async read(slot) {
      if (!Number.isInteger(slot) || slot < SAVE_SLOT_MIN || slot > SAVE_SLOT_MAX) {
        return { ok: false, error: `save slot ${slot} is outside ${SAVE_SLOT_MIN}..${SAVE_SLOT_MAX}` };
      }
      const entry = slots.get(slot);
      if (entry === undefined) return { ok: false, error: `save slot ${slot} is empty` };
      return { ok: true, bytes: new Uint8Array(entry.bytes) };
    },
    async write(slot, label, bytes) {
      const refusal = saveWriteRefusal(slot, label, bytes);
      if (refusal !== null) return { ok: false, error: refusal };
      slots.set(slot, { label: typeof label === 'string' ? label : '', bytes: new Uint8Array(bytes) });
      return { ok: true, slots: table() };
    },
    async readPrefs() {
      return storedPrefsResult(prefs === null ? undefined : prefs);
    },
    async writePrefs(entries) {
      const normalized = normalizePrefsTable(entries);
      if (!normalized.ok) return normalized;
      prefs = new Uint8Array(normalized.bytes);
      return { ok: true, prefs: normalized.entries };
    },
  };
}

/** One IndexedDB open attempt. Resolves to the connection or the reason it
 *  could not be opened; it never rejects. */
function openSaveDatabase() {
  return new Promise((resolve) => {
    let settled = false;
    const fail = (reason) => {
      if (settled) return;
      settled = true;
      resolve({ ok: false, reason });
    };
    if (typeof indexedDB === 'undefined' || indexedDB === null) {
      fail('IndexedDB is not available');
      return;
    }
    let request;
    try {
      request = indexedDB.open(SAVE_DB_NAME, SAVE_DB_VERSION);
    } catch (error) {
      fail(messageOf(error));
      return;
    }
    request.onupgradeneeded = () => {
      try {
        const db = request.result;
        if (!db.objectStoreNames.contains(SAVE_STORE_LABELS)) db.createObjectStore(SAVE_STORE_LABELS);
        if (!db.objectStoreNames.contains(SAVE_STORE_SAVES)) db.createObjectStore(SAVE_STORE_SAVES);
        if (!db.objectStoreNames.contains(SAVE_STORE_PREFS)) db.createObjectStore(SAVE_STORE_PREFS);
      } catch {
        // the request's onerror reports a failed upgrade
      }
    };
    request.onerror = () => fail(failureReason(request.error, 'the database could not be opened'));
    request.onblocked = () => fail('the database is blocked by another tab');
    request.onsuccess = () => {
      if (settled) {
        // a blocked request can still succeed later; do not leak the handle
        try {
          request.result.close();
        } catch {
          // already closed
        }
        return;
      }
      settled = true;
      resolve({ ok: true, db: request.result });
    };
  });
}

/** The message of an IndexedDB error, or a fallback when it carries none. */
function failureReason(error, fallback) {
  if (error && typeof error === 'object' && typeof error.message === 'string' && error.message.length > 0) {
    return error.message;
  }
  return fallback;
}

/** The persistent save backend: two IndexedDB object stores keyed by
 *  `[project.name, slot]`, labels apart from bodies so the slot table never
 *  touches a save body. Every call resolves to a result object; a missing or
 *  refused database is one `storage unavailable:` result per call and the next
 *  call tries to open again. */
export function createIndexedDbStorage(project, onError) {
  const space = isRecord(project) && isNonEmptyString(project.name) ? project.name : null;
  const report = (line) => {
    try {
      onError?.(line);
    } catch {
      // an error sink that throws must not take the storage down
    }
  };
  const unavailable = (reason) => ({ ok: false, error: `storage unavailable: ${reason}` });

  /** The open connection, dropped when an upgrade elsewhere closes it; a
   *  failed open is dropped at once so the next call retries. */
  let opening = null;
  const database = () => {
    if (space === null) return Promise.resolve({ ok: false, reason: 'the manifest names no project' });
    if (opening === null) {
      opening = openSaveDatabase().then((opened) => {
        if (!opened.ok) {
          opening = null;
          return opened;
        }
        opened.db.onversionchange = () => {
          try {
            opened.db.close();
          } catch {
            // already closed
          }
          opening = null;
        };
        return opened;
      });
    }
    return opening;
  };

  /** Read one label per slot on `store`, pushing confirmed rows into `table`.
   *  A missing or malformed record one slot at a time is one red line and is
   *  left out; the table itself is still a success. `failure.error` keeps the
   *  first request error: `tx.error` is still null while a request error event
   *  bubbles, it is only set when the transaction aborts. */
  const readLabels = (store, table, failure) => {
    for (let slot = SAVE_SLOT_MIN; slot <= SAVE_SLOT_MAX; slot += 1) {
      const request = store.get([space, slot]);
      request.onsuccess = () => {
        const label = request.result;
        if (label === undefined) return;
        if (typeof label !== 'string' || new TextEncoder().encode(label).length > SAVE_MAX_LABEL_BYTES) {
          report(`save slot ${slot} holds an invalid label`);
          return;
        }
        table.push({ slot, label });
      };
      request.onerror = () => {
        if (failure.error === null) failure.error = request.error;
      };
    }
  };

  return {
    async list() {
      try {
        const opened = await database();
        if (!opened.ok) return unavailable(opened.reason);
        return await new Promise((resolve) => {
          let done = false;
          const finish = (result) => {
            if (done) return;
            done = true;
            resolve(result);
          };
          const table = [];
          const failure = { error: null };
          let tx;
          try {
            tx = opened.db.transaction(SAVE_STORE_LABELS, 'readonly');
          } catch (error) {
            // the browser closed the connection behind us (storage pressure,
            // a site-data clear): open a fresh one on the next call
            opening = null;
            finish({ ok: false, error: messageOf(error) });
            return;
          }
          try {
            readLabels(tx.objectStore(SAVE_STORE_LABELS), table, failure);
            tx.oncomplete = () => {
              table.sort((a, b) => a.slot - b.slot);
              finish({ ok: true, slots: table });
            };
            tx.onerror = () =>
              finish({
                ok: false,
                error: failureReason(failure.error ?? tx.error, 'the label table could not be read'),
              });
            tx.onabort = () =>
              finish({ ok: false, error: failureReason(failure.error ?? tx.error, 'the label read was aborted') });
          } catch (error) {
            finish({ ok: false, error: messageOf(error) });
          }
        });
      } catch (error) {
        return { ok: false, error: messageOf(error) };
      }
    },
    async read(slot) {
      try {
        const opened = await database();
        if (!opened.ok) return unavailable(opened.reason);
        return await new Promise((resolve) => {
          let done = false;
          const finish = (result) => {
            if (done) return;
            done = true;
            resolve(result);
          };
          const failure = { error: null };
          let tx;
          try {
            tx = opened.db.transaction(SAVE_STORE_SAVES, 'readonly');
          } catch (error) {
            opening = null;
            finish({ ok: false, error: messageOf(error) });
            return;
          }
          try {
            const request = tx.objectStore(SAVE_STORE_SAVES).get([space, slot]);
            request.onsuccess = () => {
              const bytes = request.result;
              if (bytes === undefined) {
                finish({ ok: false, error: `save slot ${slot} is empty` });
                return;
              }
              if (!(bytes instanceof Uint8Array) || bytes.length > SAVE_MAX_BODY_BYTES) {
                finish({ ok: false, error: `save slot ${slot} holds an invalid record` });
                return;
              }
              finish({ ok: true, bytes: new Uint8Array(bytes) });
            };
            request.onerror = () => {
              if (failure.error === null) failure.error = request.error;
            };
            tx.onerror = () =>
              finish({
                ok: false,
                error: failureReason(failure.error ?? tx.error, 'the save body could not be read'),
              });
            tx.onabort = () =>
              finish({ ok: false, error: failureReason(failure.error ?? tx.error, 'the save body read was aborted') });
          } catch (error) {
            finish({ ok: false, error: messageOf(error) });
          }
        });
      } catch (error) {
        return { ok: false, error: messageOf(error) };
      }
    },
    async write(slot, label, bytes) {
      try {
        const refusal = saveWriteRefusal(slot, label, bytes);
        if (refusal !== null) return { ok: false, error: refusal };
        const opened = await database();
        if (!opened.ok) return unavailable(opened.reason);
        const text = typeof label === 'string' ? label : '';
        return await new Promise((resolve) => {
          let done = false;
          const finish = (result) => {
            if (done) return;
            done = true;
            resolve(result);
          };
          const table = [];
          const failure = { error: null };
          let tx;
          try {
            tx = opened.db.transaction([SAVE_STORE_LABELS, SAVE_STORE_SAVES], 'readwrite');
          } catch (error) {
            opening = null;
            finish({ ok: false, error: messageOf(error) });
            return;
          }
          try {
            const key = [space, slot];
            const labels = tx.objectStore(SAVE_STORE_LABELS);
            const labelRequest = labels.put(text, key);
            labelRequest.onerror = () => {
              if (failure.error === null) failure.error = labelRequest.error;
            };
            const bodyRequest = tx.objectStore(SAVE_STORE_SAVES).put(new Uint8Array(bytes), key);
            bodyRequest.onerror = () => {
              if (failure.error === null) failure.error = bodyRequest.error;
            };
            // the confirmed table comes from the same transaction, so a
            // confirmed write is also the table the engine gets
            readLabels(labels, table, failure);
            tx.oncomplete = () => {
              table.sort((a, b) => a.slot - b.slot);
              finish({ ok: true, slots: table });
            };
            tx.onerror = () =>
              finish({ ok: false, error: failureReason(failure.error ?? tx.error, 'the save could not be written') });
            tx.onabort = () =>
              finish({ ok: false, error: failureReason(failure.error ?? tx.error, 'the save write was aborted') });
          } catch (error) {
            finish({ ok: false, error: messageOf(error) });
          }
        });
      } catch (error) {
        return { ok: false, error: messageOf(error) };
      }
    },
    async readPrefs() {
      try {
        const opened = await database();
        if (!opened.ok) return unavailable(opened.reason);
        return await new Promise((resolve) => {
          let done = false;
          const finish = (result) => {
            if (done) return;
            done = true;
            resolve(result);
          };
          const failure = { error: null };
          let tx;
          try {
            tx = opened.db.transaction(SAVE_STORE_PREFS, 'readonly');
          } catch (error) {
            opening = null;
            finish({ ok: false, error: messageOf(error) });
            return;
          }
          try {
            const request = tx.objectStore(SAVE_STORE_PREFS).get(space);
            request.onsuccess = () => {
              finish(storedPrefsResult(request.result));
            };
            request.onerror = () => {
              if (failure.error === null) failure.error = request.error;
            };
            tx.onerror = () =>
              finish({
                ok: false,
                error: failureReason(failure.error ?? tx.error, 'the prefs record could not be read'),
              });
            tx.onabort = () =>
              finish({ ok: false, error: failureReason(failure.error ?? tx.error, 'the prefs read was aborted') });
          } catch (error) {
            finish({ ok: false, error: messageOf(error) });
          }
        });
      } catch (error) {
        return { ok: false, error: messageOf(error) };
      }
    },
    async writePrefs(entries) {
      try {
        const normalized = normalizePrefsTable(entries);
        if (!normalized.ok) return normalized;
        const opened = await database();
        if (!opened.ok) return unavailable(opened.reason);
        return await new Promise((resolve) => {
          let done = false;
          const finish = (result) => {
            if (done) return;
            done = true;
            resolve(result);
          };
          const failure = { error: null };
          let tx;
          try {
            tx = opened.db.transaction(SAVE_STORE_PREFS, 'readwrite');
          } catch (error) {
            opening = null;
            finish({ ok: false, error: messageOf(error) });
            return;
          }
          try {
            const request = tx.objectStore(SAVE_STORE_PREFS).put(new Uint8Array(normalized.bytes), space);
            request.onerror = () => {
              if (failure.error === null) failure.error = request.error;
            };
            tx.oncomplete = () => finish({ ok: true, prefs: normalized.entries });
            tx.onerror = () =>
              finish({ ok: false, error: failureReason(failure.error ?? tx.error, 'the prefs record could not be written') });
            tx.onabort = () =>
              finish({ ok: false, error: failureReason(failure.error ?? tx.error, 'the prefs write was aborted') });
          } catch (error) {
            finish({ ok: false, error: messageOf(error) });
          }
        });
      } catch (error) {
        return { ok: false, error: messageOf(error) };
      }
    },
  };
}

/** The boot-time factory step: a manifest without a project has no save space,
 *  so the factory is never called. A factory that throws is one
 *  `save storage failed:` line and no backend, never a stopped page. */
export function resolveSaveStorage(project, factory, onError) {
  if (project === null || project === undefined) return null;
  if (typeof factory !== 'function') return null;
  try {
    const storage = factory(project);
    return storage === undefined ? null : storage;
  } catch (error) {
    try {
      onError?.(`save storage failed: ${messageOf(error)}`);
    } catch {
      // an error sink that throws must not stop the boot
    }
    return null;
  }
}

/** The save pump: one request in flight at a time, in drain order. A store
 *  reports the confirmed table, a load hands its bytes to the engine, and a
 *  failed backend call is one red line; the frame loop never waits on it. */
export function createSavePump(storage, hooks) {
  const queue = [];
  let active = false;
  const report = (line) => {
    try {
      hooks?.report?.(line);
    } catch {
      // a log sink that throws must not take the pump down
    }
  };
  const failed = (reason) => (reason instanceof Error ? reason.message : String(reason));

  async function deliverStore(request) {
    if (!storage) {
      report('save write failed: no save storage');
      return;
    }
    let result;
    try {
      result = await storage.write(request.slot, request.label, request.bytes);
    } catch (error) {
      report(`save write failed: ${failed(error)}`);
      return;
    }
    if (result && result.ok) {
      try {
        hooks?.slots?.(Array.isArray(result.slots) ? result.slots : []);
      } catch (error) {
        report(`save write failed: ${failed(error)}`);
      }
      return;
    }
    report(`save write failed: ${result && result.error ? result.error : 'storage refused the write'}`);
  }

  async function deliverLoad(request) {
    if (!storage) {
      report('save read failed: no save storage');
      return;
    }
    let result;
    try {
      result = await storage.read(request.slot);
    } catch (error) {
      report(`save read failed: ${failed(error)}`);
      return;
    }
    if (!result || !result.ok) {
      report(`save read failed: ${result && result.error ? result.error : 'storage refused the read'}`);
      return;
    }
    try {
      // false = the engine refused the container; its red line is already in
      // the script log
      hooks?.deliver?.(request.slot, result.bytes);
    } catch (error) {
      report(`save read failed: ${failed(error)}`);
    }
  }

  async function run(request) {
    if (request.type === 'store') await deliverStore(request);
    else await deliverLoad(request);
  }

  return {
    /** Queue the host's drained requests, in drain order. */
    push(requests) {
      if (!Array.isArray(requests)) return;
      for (const request of requests) {
        if (!isRecord(request) || !Number.isInteger(request.slot)) continue;
        if (request.type === 'store') {
          if (typeof request.label !== 'string' || !(request.bytes instanceof Uint8Array)) continue;
        } else if (request.type !== 'load') {
          continue;
        }
        queue.push(request);
      }
    },
    /** Start the next request when the one in flight finished. */
    tick() {
      if (active) return false;
      const request = queue.shift();
      if (request === undefined) return false;
      active = true;
      run(request)
        .finally(() => {
          active = false;
        })
        .catch((error) => {
          // a throw outside the backend calls would otherwise become an
          // unhandled rejection, which a page watcher counts as an exception
          report(`save request failed: ${failed(error)}`);
        });
      return true;
    },
    /** A page gone: launch every request the host already handed over. The
     *  one-at-a-time rule is for the frame loop; an unload cannot wait a
     *  frame, so the whole queue starts now. */
    flush() {
      let started = 0;
      while (queue.length > 0) {
        const request = queue.shift();
        if (request === undefined) break;
        started += 1;
        run(request).catch(() => {
          // run reports its own failures; a rejected promise here would only
          // surface as an unhandled rejection on unload
        });
      }
      return started > 0;
    },
    /** Requests taken from the host but not started yet. */
    pending() {
      return queue.length + (active ? 1 : 0);
    },
  };
}

/** The prefs pump: one write in flight at a time, at most one write per frame
 *  and never sooner than 200 ms after the last push. `initialPrefs` is the
 *  table the boot read, so the first write keeps the keys this session never
 *  touched. The host's drained requests merge by key, so a slider drag is one
 *  stored value. A successful write confirms the whole table and hands it back
 *  to the engine; a failed one is one red line, drops that batch and hands
 *  back the last confirmed table. The frame loop never waits on a write. */
export function createPrefsPump(storage, hooks, initialPrefs) {
  /** The table the last successful write stored, seeded by the boot read. */
  const confirmed = new Map();
  if (Array.isArray(initialPrefs)) {
    for (const entry of initialPrefs) {
      if (prefsRefusal(entry) !== null) continue;
      confirmed.set(entry.key, entry.value);
    }
  }
  /** Requests merged since the last write started. */
  let batch = new Map();
  /** The table of the write in flight, or null. */
  let inFlight = null;
  let active = false;
  let lastPushAt = 0;
  const report = (line) => {
    try {
      hooks?.report?.(line);
    } catch {
      // a log sink that throws must not take the pump down
    }
  };
  const failed = (reason) => (reason instanceof Error ? reason.message : String(reason));
  const tableOf = (map) =>
    [...map.keys()]
      .sort()
      .map((key) => ({ key, value: map.get(key) }));
  const confirmedTable = () => tableOf(confirmed);
  const sync = (prefs) => {
    try {
      hooks?.sync?.(prefs);
    } catch (error) {
      report(`prefs sync failed: ${failed(error)}`);
    }
  };

  async function writeTable(table) {
    if (!storage) {
      report('prefs write failed: no prefs storage');
      sync(confirmedTable());
      return;
    }
    let result;
    try {
      result = await storage.writePrefs(tableOf(table));
    } catch (error) {
      report(`prefs write failed: ${failed(error)}`);
      sync(confirmedTable());
      return;
    }
    if (result && result.ok) {
      confirmed.clear();
      for (const [key, value] of table) confirmed.set(key, value);
      sync(confirmedTable());
      return;
    }
    report(`prefs write failed: ${result && result.error ? result.error : 'storage refused the write'}`);
    sync(confirmedTable());
  }

  /** Start the batch now. Returns false when a write is already in flight or
   *  nothing waits. */
  function startWrite() {
    if (active || batch.size === 0) return false;
    const table = new Map(confirmed);
    for (const [key, value] of batch) table.set(key, value);
    batch = new Map();
    inFlight = table;
    active = true;
    writeTable(table)
      .finally(() => {
        active = false;
        inFlight = null;
      })
      .catch((error) => {
        // a throw outside the backend call would otherwise become an
        // unhandled rejection, which a page watcher counts as an exception
        report(`prefs write failed: ${failed(error)}`);
        sync(confirmedTable());
      });
    return true;
  }

  return {
    /** Merge the host's drained requests; one key keeps its last value. */
    push(requests) {
      if (!Array.isArray(requests)) return;
      let accepted = false;
      for (const request of requests) {
        if (prefsRefusal(request) !== null) continue;
        batch.set(request.key, request.value);
        accepted = true;
      }
      if (accepted) lastPushAt = nowMs();
    },
    /** Start the batch when the debounce window passed and nothing is in
     *  flight; true when a write started. */
    tick() {
      if (active || batch.size === 0) return false;
      if (nowMs() - lastPushAt < PREFS_WRITE_DELAY_MS) return false;
      return startWrite();
    },
    /** A page gone: start the batch now, without the debounce wait. */
    flush() {
      return startWrite();
    },
    /** Prefs taken from the host but not confirmed on disk yet. */
    pending() {
      const keys = new Set(batch.keys());
      if (inFlight !== null) {
        for (const key of inFlight.keys()) keys.add(key);
      }
      return keys.size;
    },
  };
}

// ---- embedding ----

function messageOf(error) {
  return error instanceof Error ? error.message : String(error);
}

function pageBase() {
  if (typeof document !== 'undefined' && typeof document.baseURI === 'string') return document.baseURI;
  if (typeof location !== 'undefined') return location.href;
  return import.meta.url;
}

function directoryOf(url) {
  return new URL('.', url);
}

function relativeBase(value, manifestUrl) {
  let url = new URL(String(value), manifestUrl);
  if (!url.href.endsWith('/')) url = new URL(`${url.href}/`);
  return url;
}

function createErrorSink(log, onError) {
  let state = { lines: [], dropped: 0 };
  let element = null;
  const sink = typeof document !== 'undefined' ? document : null;

  const paint = () => {
    if (!sink) return;
    if (element === null) {
      element = sink.getElementById('colina-error');
      if (!element) {
        element = sink.createElement('pre');
        element.id = 'colina-error';
        if (sink.body) sink.body.appendChild(element);
      }
      if (element) element.style.display = 'block';
    }
    if (!element) return;
    const dropped = state.dropped > 0 ? `\n${state.dropped} more line(s) dropped` : '';
    element.textContent = state.lines.join('\n') + dropped;
  };

  const emit = (line) => {
    const text = typeof line === 'string' ? line : String(line);
    try {
      log?.(text);
    } catch {
      // a log sink that throws must not take the page down
    }
    return text;
  };

  return {
    error(line) {
      state = appendError(state, line);
      paint();
      const text = emit(line);
      try {
        onError?.(text);
      } catch {
        // a status sink that throws must not take the page down
      }
      // console.error is the red line the page visitor sees in DevTools too
      if (typeof console !== 'undefined') console.error(text);
    },
    info(line) {
      if (typeof console !== 'undefined') console.log(emit(line));
    },
  };
}

async function fetchBytes(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`HTTP ${response.status} for ${url}`);
  return new Uint8Array(await response.arrayBuffer());
}

async function fetchText(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`HTTP ${response.status} for ${url}`);
  return response.text();
}

/** Build the host, install the manifest, enter play and start the frame loop.
 *  Resolves once the session runs; a fatal step rejects after writing its red
 *  line into the page. */
export async function boot(options) {
  if (!isRecord(options)) throw new Error('boot: an options object is required');
  const { canvas, manifest, base, storage, log } = options;
  if (!canvas || typeof canvas.getBoundingClientRect !== 'function') {
    throw new Error('boot: a canvas element is required');
  }
  if (manifest === undefined || manifest === null || manifest === '') {
    throw new Error('boot: a manifest address is required');
  }

  const status = { state: 'booting', playing: false, frames: 0, fps: 0, error: null };
  const reporter = createErrorSink(log, (text) => {
    status.error = text;
  });
  const fail = (detail) => {
    const text = `boot failed: ${detail}`;
    status.state = 'failed';
    reporter.error(text);
    throw new Error(text);
  };

  // 1. The manifest: root fields and the three files the page needs.
  const manifestUrl = new URL(String(manifest), pageBase());
  let manifestText;
  try {
    manifestText = await fetchText(manifestUrl);
  } catch (error) {
    return fail(`manifest read failed: ${messageOf(error)}`);
  }
  let rawManifest;
  try {
    rawManifest = JSON.parse(manifestText);
  } catch (error) {
    return fail(`manifest is not valid JSON: ${messageOf(error)}`);
  }
  const checked = validateManifest(rawManifest);
  if (checked.ok === false) return fail(checked.error);
  for (const line of checked.errors) reporter.error(line);
  const build = checked.manifest;
  const baseUrl = base === undefined || base === null ? directoryOf(manifestUrl) : relativeBase(base, manifestUrl);

  // 2. The glue and the host. The glue finds its wasm beside itself.
  let host = null;
  let glueUrl;
  try {
    glueUrl = new URL('../colina_engine_wasm.js', import.meta.url);
    const glue = await import(glueUrl.href);
    await glue.default({ module_or_path: new URL('./colina_engine_wasm_bg.wasm', glueUrl) });
    const ratio = Math.min((typeof window !== 'undefined' && window.devicePixelRatio) || 1, MAX_DPR);
    const width = Math.round(canvas.clientWidth * ratio);
    const height = Math.round(canvas.clientHeight * ratio);
    if (width > 0 && height > 0) {
      canvas.width = width;
      canvas.height = height;
    }
    host = await glue.create_host(canvas, canvas.width, canvas.height);
  } catch (error) {
    return fail(`host creation failed (WebGPU, then WebGL2): ${messageOf(error)}`);
  }

  // 3. The font: labels wait for it, the page does not.
  try {
    host.load_font(await fetchBytes(new URL(build.font.file, baseUrl)));
  } catch (error) {
    reporter.error(`font load failed: ${messageOf(error)}`);
  }

  // 4. The asset index: the same Rust parser the host uses everywhere.
  try {
    const text = host.rebuild_asset_index(
      JSON.stringify(build.index.map((row) => ({ path: row.key, meta: row.meta }))),
    );
    const report = JSON.parse(text);
    if (Array.isArray(report?.errors)) {
      for (const line of report.errors) reporter.error(`asset index: ${line}`);
    }
  } catch (error) {
    reporter.error(`asset index failed: ${messageOf(error)}`);
  }

  // 5. Textures, one file at a time. A failed row lands in the host's failed
  //    list (the white default stays bound) and the boot continues.
  for (const row of build.textures) {
    try {
      host.begin_texture_load(row.guid);
    } catch (error) {
      reporter.error(`texture ${row.key}: ${messageOf(error)}`);
      continue;
    }
    let bytes;
    try {
      bytes = await fetchBytes(new URL(row.file, baseUrl));
    } catch (error) {
      const reason = `read failed: ${messageOf(error)}`;
      try {
        host.fail_texture_load(row.guid, reason);
      } catch {
        // the host may already have refused the guid
      }
      reporter.error(`texture ${row.key}: ${reason}`);
      continue;
    }
    try {
      host.finish_texture_load(row.guid, bytes);
    } catch (error) {
      reporter.error(`texture ${row.key}: ${messageOf(error)}`);
    }
  }
  for (const pack of build.packs) {
    try {
      host.begin_texture_pack_load(pack.guids);
    } catch (error) {
      reporter.error(`texture pack ${pack.file}: ${messageOf(error)}`);
      continue;
    }
    let bytes;
    try {
      bytes = await fetchBytes(new URL(pack.file, baseUrl));
    } catch (error) {
      const reason = `read failed: ${messageOf(error)}`;
      try {
        host.fail_texture_pack_load(pack.guids, reason);
      } catch {
        // the host may already have refused the group
      }
      reporter.error(`texture pack ${pack.file}: ${reason}`);
      continue;
    }
    try {
      host.finish_texture_pack_load(pack.guids, bytes);
    } catch (error) {
      reporter.error(`texture pack ${pack.file}: ${messageOf(error)}`);
    }
  }

  // 6. Clips, tables and animation sets: inline text, keyed by logical path.
  try {
    const text = host.load_clips(
      JSON.stringify(build.clips.map((row) => ({ path: row.key, guid: row.guid, text: row.text }))),
    );
    const report = JSON.parse(text);
    if (Array.isArray(report?.errors)) {
      for (const line of report.errors) reporter.error(`clips: ${line}`);
    }
  } catch (error) {
    reporter.error(`clips failed: ${messageOf(error)}`);
  }
  try {
    const text = host.load_tables(
      JSON.stringify(build.tables.map((row) => ({ path: row.key, text: row.text }))),
    );
    const report = JSON.parse(text);
    if (Array.isArray(report?.errors)) {
      for (const line of report.errors) reporter.error(`tables: ${line}`);
    }
  } catch (error) {
    reporter.error(`tables failed: ${messageOf(error)}`);
  }
  try {
    const text = host.load_prefabs(
      JSON.stringify(build.prefabs.map((row) => ({ path: row.key, guid: row.guid, text: row.text }))),
      false,
    );
    const report = JSON.parse(text);
    if (Array.isArray(report?.errors)) {
      for (const line of report.errors) reporter.error(`prefabs: ${line}`);
    }
  } catch (error) {
    reporter.error(`prefabs failed: ${messageOf(error)}`);
  }
  try {
    const text = host.load_tilesets(
      JSON.stringify(build.tilesets.map((row) => ({ path: row.key, guid: row.guid, text: row.text }))),
    );
    const report = JSON.parse(text);
    if (Array.isArray(report?.errors)) {
      for (const line of report.errors) reporter.error(`tilesets: ${line}`);
    }
  } catch (error) {
    reporter.error(`tilesets failed: ${messageOf(error)}`);
  }
  try {
    const text = host.load_sets(
      JSON.stringify(build.sets.map((row) => ({ path: row.key, guid: row.guid, text: row.text }))),
    );
    const report = JSON.parse(text);
    if (Array.isArray(report?.errors)) {
      for (const line of report.errors) reporter.error(`sets: ${line}`);
    }
  } catch (error) {
    reporter.error(`sets failed: ${messageOf(error)}`);
  }

  // 7. The audio index, then one decode per file. A gitignored or missing
  //    clip is that row's red line, not a stopped page.
  try {
    const text = host.set_audio_index(
      JSON.stringify(build.audio.map((row) => ({ guid: row.guid, path: row.key }))),
    );
    const report = JSON.parse(text);
    if (Array.isArray(report?.errors)) {
      for (const line of report.errors) reporter.error(`audio index: ${line}`);
    }
  } catch (error) {
    reporter.error(`audio index failed: ${messageOf(error)}`);
  }
  for (const row of build.audio) {
    let bytes;
    try {
      bytes = await fetchBytes(new URL(row.file, baseUrl));
    } catch (error) {
      reporter.error(`audio ${row.key}: read failed: ${messageOf(error)}`);
      continue;
    }
    try {
      host.load_audio(row.guid, bytes);
    } catch (error) {
      reporter.error(`audio ${row.key}: ${messageOf(error)}`);
    }
  }

  // 8. The entry scene. Without it there is nothing to play.
  let sceneText;
  try {
    sceneText = await fetchText(new URL(build.entryScene.file, baseUrl));
  } catch (error) {
    return fail(`entry scene read failed: ${messageOf(error)}`);
  }
  try {
    const report = JSON.parse(host.load_scene(sceneText));
    if (!report || report.ok !== true) {
      return fail(`entry scene rejected: ${report && report.error ? report.error : 'unknown error'}`);
    }
    if (Array.isArray(report.warnings)) {
      for (const line of report.warnings) reporter.error(`entry scene: ${line}`);
    }
  } catch (error) {
    return fail(`entry scene failed: ${messageOf(error)}`);
  }

  // 8b. The scene library: every project scene, fetched in parallel. A missing
  //     file is one red line and that row is skipped; the host's report names
  //     the scenes it refused.
  const sceneRows = await Promise.all(
    build.scenes.map(async (row) => {
      try {
        return { path: row.key, text: await fetchText(new URL(row.file, baseUrl)) };
      } catch (error) {
        reporter.error(`scene ${row.key}: read failed: ${messageOf(error)}`);
        return null;
      }
    }),
  );
  try {
    const text = host.load_scenes(JSON.stringify(sceneRows.filter((row) => row !== null)));
    const report = JSON.parse(text);
    if (Array.isArray(report?.errors)) {
      for (const line of report.errors) reporter.error(`scenes: ${line}`);
    }
  } catch (error) {
    reporter.error(`scenes failed: ${messageOf(error)}`);
  }

  // 9. The project script. The host validates it in a sandbox.
  let scriptText;
  try {
    scriptText = await fetchText(new URL(build.script.file, baseUrl));
  } catch (error) {
    return fail(`script read failed: ${messageOf(error)}`);
  }
  try {
    host.set_script(scriptText);
  } catch (error) {
    return fail(`script rejected: ${messageOf(error)}`);
  }

  // 10. The save slot table. No backend is an empty table, not a stopped
  //     page; the default backend is IndexedDB. A manifest without a project
  //     name has no save space, so its factory is never called.
  const factory =
    typeof storage === 'function' ? storage : (project) => createIndexedDbStorage(project, reporter.error);
  const saveStorage = resolveSaveStorage(build.project, factory, reporter.error);
  if (saveStorage !== null && saveStorage !== undefined) {
    try {
      const result = await saveStorage.list();
      if (result && result.ok) host.sync_save_slots(Array.isArray(result.slots) ? result.slots : []);
      else reporter.error(`save list failed: ${result && result.error ? result.error : 'storage refused the read'}`);
    } catch (error) {
      reporter.error(`save list failed: ${messageOf(error)}`);
    }
  }

  // 11. The prefs table, read once before play. The host keeps the last table
  //     it confirmed, so a failed or damaged read starts from an empty table
  //     instead of a stale one. The read table also seeds the pump, so the
  //     first write keeps the keys this session never touched.
  let initialPrefs = [];
  if (saveStorage !== null && saveStorage !== undefined) {
    let warning = null;
    try {
      const result = await saveStorage.readPrefs();
      if (result && result.ok) {
        if (result.warning === null || result.warning === undefined) {
          initialPrefs = Array.isArray(result.prefs) ? result.prefs : [];
        } else {
          warning = result.warning;
        }
      } else {
        warning = result && result.error ? result.error : 'storage refused the read';
      }
    } catch (error) {
      warning = messageOf(error);
    }
    if (warning !== null) reporter.error(`prefs read failed: ${warning}`);
    try {
      host.sync_prefs(initialPrefs);
    } catch (error) {
      reporter.error(`prefs sync failed: ${messageOf(error)}`);
    }
  }

  // 12. Enter play and start the loop. The page has no authoring state, so
  //     there is no way back out and no stop control.
  try {
    const report = JSON.parse(host.enter_play(false));
    if (!report || report.ok !== true) {
      return fail(`play entry rejected: ${report && report.error ? report.error : 'unknown error'}`);
    }
    if (Array.isArray(report.warnings)) {
      for (const line of report.warnings) reporter.error(`play entry: ${line}`);
    }
  } catch (error) {
    return fail(`play entry failed: ${messageOf(error)}`);
  }

  const pump = createSavePump(saveStorage, {
    slots: (slots) => host.sync_save_slots(slots),
    deliver: (slot, bytes) => host.deliver_save_bytes(slot, bytes),
    report: (line) => reporter.error(line),
  });
  const prefsPump =
    saveStorage !== null && saveStorage !== undefined
      ? createPrefsPump(
          saveStorage,
          {
            sync: (prefs) => host.sync_prefs(prefs),
            report: (line) => reporter.error(line),
          },
          initialPrefs,
        )
      : null;
  let prefsWriteWarned = false;
  const scriptWatch = createScriptWatch();
  const missingGlyphWatch = createMissingGlyphWatch();

  // ---- layout ----

  let dpr = Math.min((typeof window !== 'undefined' && window.devicePixelRatio) || 1, MAX_DPR);
  let uiScale = 0;

  const layout = () => {
    const ratio = Math.min((typeof window !== 'undefined' && window.devicePixelRatio) || 1, MAX_DPR);
    dpr = ratio;
    if (ratio !== uiScale) {
      uiScale = ratio;
      try {
        host.set_ui_scale(ratio);
      } catch (error) {
        reporter.error(`ui scale failed: ${messageOf(error)}`);
      }
    }
    const width = Math.round(canvas.clientWidth * ratio);
    const height = Math.round(canvas.clientHeight * ratio);
    if (width > 0 && height > 0 && (canvas.width !== width || canvas.height !== height)) {
      canvas.width = width;
      canvas.height = height;
      try {
        host.resize(width, height);
      } catch (error) {
        reporter.error(`resize failed: ${messageOf(error)}`);
      }
    }
  };

  // ---- input ----

  const uiPoint = (event) => {
    const rect = canvas.getBoundingClientRect();
    return { x: event.clientX - rect.left, y: event.clientY - rect.top };
  };

  /** Mirror the pointer's world and screen positions into the script's input
   *  state. The surface point is a backing-store pixel; a point in a letterbox
   *  bar clears both. */
  const forwardPointer = (clientX, clientY) => {
    let point = null;
    let world = null;
    try {
      const rect = canvas.getBoundingClientRect();
      point = {
        x: (clientX - rect.left) * dpr,
        y: (clientY - rect.top) * dpr,
        width: canvas.width,
        height: canvas.height,
      };
      world = host.screen_to_world(point.x, point.y, point.width, point.height);
    } catch {
      world = null;
    }
    if (
      point !== null &&
      Array.isArray(world) &&
      world.length >= 2 &&
      Number.isFinite(world[0]) &&
      Number.isFinite(world[1])
    ) {
      host.set_pointer(point.x, point.y, point.width, point.height);
    } else {
      host.clear_pointer();
    }
  };

  let uiPressed = false;
  let worldPressed = false;

  /** Release the script's `Mouse0` if a world press is held; a panel press
   *  never sets it, so its release belongs to the panel layer. */
  const releaseWorldMouse = () => {
    if (!worldPressed) return;
    worldPressed = false;
    try {
      host.set_key('Mouse0', false);
    } catch (error) {
      reporter.error(`mouse up failed: ${messageOf(error)}`);
    }
  };

  const onPointerDown = (event) => {
    if (event.button !== 0) return;
    forwardPointer(event.clientX, event.clientY);
    const point = uiPoint(event);
    let taken = false;
    try {
      taken = host.ui_pointer_down(point.x, point.y);
    } catch (error) {
      reporter.error(`pointer down failed: ${messageOf(error)}`);
    }
    if (!taken) {
      worldPressed = true;
      try {
        host.set_key('Mouse0', true);
      } catch (error) {
        reporter.error(`mouse down failed: ${messageOf(error)}`);
      }
      return;
    }
    uiPressed = true;
    try {
      canvas.setPointerCapture(event.pointerId);
    } catch {
      // a pointer that already left the canvas cannot be captured
    }
    event.preventDefault();
  };

  const onPointerMove = (event) => {
    const point = uiPoint(event);
    try {
      host.ui_pointer_move(point.x, point.y);
    } catch (error) {
      reporter.error(`pointer move failed: ${messageOf(error)}`);
    }
    forwardPointer(event.clientX, event.clientY);
  };

  const onPointerUp = (event) => {
    if (event.button === 0) releaseWorldMouse();
    if (!uiPressed) return;
    uiPressed = false;
    const point = uiPoint(event);
    try {
      host.ui_pointer_up(point.x, point.y);
    } catch (error) {
      reporter.error(`pointer up failed: ${messageOf(error)}`);
    }
    try {
      if (canvas.hasPointerCapture(event.pointerId)) canvas.releasePointerCapture(event.pointerId);
    } catch {
      // released already (page hide, lost pointer)
    }
  };

  const onPointerCancel = (event) => {
    releaseWorldMouse();
    if (uiPressed) {
      uiPressed = false;
      try {
        host.ui_pointer_cancel();
      } catch (error) {
        reporter.error(`pointer cancel failed: ${messageOf(error)}`);
      }
      try {
        if (canvas.hasPointerCapture(event.pointerId)) canvas.releasePointerCapture(event.pointerId);
      } catch {
        // released already
      }
    }
    try {
      host.clear_pointer();
    } catch {
      // the host is down; nothing to clear
    }
  };

  const onPointerLeave = () => {
    releaseWorldMouse();
    if (!uiPressed) {
      try {
        host.ui_pointer_leave();
      } catch (error) {
        reporter.error(`pointer leave failed: ${messageOf(error)}`);
      }
    }
    try {
      host.clear_pointer();
    } catch {
      // the host is down; nothing to clear
    }
  };

  const onLostPointerCapture = () => releaseWorldMouse();

  const onWheel = (event) => {
    const point = uiPoint(event);
    const dy = wheelDelta(event.deltaY, event.deltaMode);
    let taken = false;
    try {
      taken = host.ui_wheel(point.x, point.y, dy);
    } catch (error) {
      reporter.error(`wheel failed: ${messageOf(error)}`);
    }
    if (taken) event.preventDefault();
  };

  const onKeyDown = (event) => {
    const action = keyAction(
      true,
      event.metaKey,
      event.ctrlKey,
      event.repeat,
      typingIn(event.target),
      event.code,
    );
    if (action.preventDefault) event.preventDefault();
    if (!action.forward) return;
    try {
      host.set_key(event.code, true);
    } catch (error) {
      reporter.error(`key down failed: ${messageOf(error)}`);
    }
  };

  const onKeyUp = (event) => {
    const action = keyAction(
      false,
      event.metaKey,
      event.ctrlKey,
      event.repeat,
      typingIn(event.target),
      event.code,
    );
    if (!action.forward) return;
    try {
      host.set_key(event.code, false);
    } catch (error) {
      reporter.error(`key up failed: ${messageOf(error)}`);
    }
  };

  const clearKeys = () => {
    worldPressed = false;
    try {
      host.clear_keys();
    } catch {
      // the host is down; no keys to release
    }
  };

  /** Take the host's drained prefs writes. With a backend they go to the pump;
   *  without one the writes are dropped and the page says so once a session. */
  const takePrefs = (flush) => {
    let requests;
    try {
      requests = host.drain_prefs_requests();
    } catch (error) {
      reporter.error(`prefs drain failed: ${messageOf(error)}`);
      return;
    }
    if (prefsPump !== null) {
      prefsPump.push(requests);
      if (flush) prefsPump.flush();
      else prefsPump.tick();
      return;
    }
    if (Array.isArray(requests) && requests.length > 0 && !prefsWriteWarned) {
      prefsWriteWarned = true;
      reporter.error('prefs write failed: storage unavailable: no project name');
    }
  };

  const flushStorage = () => {
    try {
      pump.push(host.drain_save_requests());
    } catch (error) {
      reporter.error(`save drain failed: ${messageOf(error)}`);
    }
    pump.flush();
    takePrefs(true);
  };

  const onBlur = () => clearKeys();
  const onVisibility = () => {
    if (document.visibilityState !== 'hidden') return;
    clearKeys();
    flushStorage();
  };
  const onPageHide = () => {
    clearKeys();
    flushStorage();
  };

  canvas.addEventListener('pointerdown', onPointerDown);
  canvas.addEventListener('pointermove', onPointerMove);
  canvas.addEventListener('pointerup', onPointerUp);
  canvas.addEventListener('pointercancel', onPointerCancel);
  canvas.addEventListener('pointerleave', onPointerLeave);
  canvas.addEventListener('lostpointercapture', onLostPointerCapture);
  canvas.addEventListener('wheel', onWheel, { passive: false });
  window.addEventListener('keydown', onKeyDown);
  window.addEventListener('keyup', onKeyUp);
  window.addEventListener('blur', onBlur);
  window.addEventListener('pagehide', onPageHide);
  document.addEventListener('visibilitychange', onVisibility);

  // ---- frame loop ----

  let raf = 0;
  let last = performance.now();
  let fpsAt = last;
  let frameCount = 0;
  let fpsFrames = 0;
  let fps = 0;
  let disposed = false;

  const frame = (now) => {
    if (disposed) return;
    const timing = frameTiming(now, last, false, 1);
    last = now;
    layout();
    try {
      if (timing.settle > 0) host.settle_suspended(timing.settle);
      host.frame(timing.dt);
      for (const line of host.drain_logs()) {
        if (engineErrorLine(line)) reporter.error(line);
        else reporter.info(line);
      }
      pump.push(host.drain_save_requests());
      pump.tick();
      takePrefs(false);
    } catch (error) {
      // the host reports a render failure once and keeps going; the loop
      // must survive a lost surface around a resize
      reporter.error(`frame failed: ${messageOf(error)}`);
    }
    frameCount += 1;
    fpsFrames += 1;
    status.frames = frameCount;
    if (now - fpsAt >= STATUS_MS) {
      fps = (fpsFrames * 1000) / (now - fpsAt);
      fpsFrames = 0;
      fpsAt = now;
      status.fps = fps;
      try {
        const stats = host.stats();
        if (stats && typeof stats.playing === 'boolean') status.playing = stats.playing;
        for (const ev of scriptWatch.poll(stats)) reporter.error(scriptEventText(ev));
        const missing = missingGlyphWatch.poll(host.text_report());
        if (missing !== null) reporter.error(missing);
      } catch {
        // a stats readout is display data, never a stopped loop
      }
    }
    raf = requestAnimationFrame(frame);
  };

  const runtime = {
    host: null,
    status,
    dispose() {
      if (disposed) return;
      disposed = true;
      status.state = 'disposed';
      if (raf !== 0) cancelAnimationFrame(raf);
      raf = 0;
      canvas.removeEventListener('pointerdown', onPointerDown);
      canvas.removeEventListener('pointermove', onPointerMove);
      canvas.removeEventListener('pointerup', onPointerUp);
      canvas.removeEventListener('pointercancel', onPointerCancel);
      canvas.removeEventListener('pointerleave', onPointerLeave);
      canvas.removeEventListener('lostpointercapture', onLostPointerCapture);
      canvas.removeEventListener('wheel', onWheel);
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
      window.removeEventListener('blur', onBlur);
      window.removeEventListener('pagehide', onPageHide);
      document.removeEventListener('visibilitychange', onVisibility);
      clearKeys();
      flushStorage();
      // The host object is left to the wasm-bindgen finalizer: a save write
      // already in flight may still call back into it, and a freed pointer
      // would turn that callback into an error. The page is going away.
    },
  };

  // The raw host and the runtime object are tooling surface: off unless the
  // page address asked for them.
  if (probeEnabled(window.location.search)) {
    runtime.host = host;
    window.__colina = host;
    window.__colinaRuntime = runtime;
  }

  layout();
  status.state = 'running';
  status.playing = true;
  raf = requestAnimationFrame(frame);
  return runtime;
}
