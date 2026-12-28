// Type surface of the web embedding runtime. Hand-written; the runtime is a
// plain ES module and the names below are the ones `runtime.js` exports.
//
// `boot` is called once per page: it reads the build manifest, builds the wasm
// host, installs the project and returns while the play session already runs.
// The manifest and the save backend are the two contracts a build tool and a
// host implementation share with this module.

/** One file the manifest names; `file` is relative to the manifest base. */
export interface ManifestFile {
  file: string;
}

/** The project's save space: `name` keys every slot. */
export interface ManifestProject {
  name: string;
}

/** One project-relative logical key paired with its `.meta` sidecar text. */
export interface ManifestIndexRow {
  key: string;
  meta: string;
}

export interface ManifestTextureRow {
  guid: string;
  key: string;
  file: string;
}

/** Audio rows carry the same three fields: index key, GUID and encoded file. */
export type ManifestAudioRow = ManifestTextureRow;

export interface ManifestPackRow {
  guids: string[];
  file: string;
}

/** A clip, animation set, data table or prefab: the inline text of the small
 *  file, keyed by the project-relative path the script uses. */
export interface ManifestTextRow {
  key: string;
  guid: string;
  text: string;
}

/** A project scene: the project-relative key a script loads and the file the
 *  manifest names. */
export interface ManifestSceneRow {
  key: string;
  file: string;
}

/** `build.cln`, the one contract between the build tool and the runtime. */
export interface BuildManifest {
  format: 'colina';
  kind: 'web';
  version: 1;
  /** Hand-off package commit, for diagnostics. */
  engine: string | null;
  /** `name` is the save space key and the page title. Null when the manifest
   *  names no usable project: the page runs with saves disabled. */
  project: ManifestProject | null;
  entryScene: ManifestFile;
  script: ManifestFile;
  font: ManifestFile;
  index: ManifestIndexRow[];
  textures: ManifestTextureRow[];
  packs: ManifestPackRow[];
  clips: ManifestTextRow[];
  tables: ManifestTextRow[];
  prefabs: ManifestTextRow[];
  tilesets: ManifestTextRow[];
  sets: ManifestTextRow[];
  scenes: ManifestSceneRow[];
  audio: ManifestAudioRow[];
}

export interface ManifestValid {
  ok: true;
  /** Normalized rows: only the fields the runtime uses, bad rows dropped. */
  manifest: BuildManifest;
  /** One English line per skipped row. */
  errors: string[];
}

export interface ManifestInvalid {
  ok: false;
  /** The fatal root or file field that stopped the boot. */
  error: string;
  errors: string[];
}

export type ManifestValidation = ManifestValid | ManifestInvalid;

/** One confirmed save slot. */
export interface SaveSlot {
  slot: number;
  label: string;
}

export type SaveFailure = { ok: false; error: string };
export type SaveListResult = { ok: true; slots: SaveSlot[] } | SaveFailure;
export type SaveReadResult = { ok: true; bytes: Uint8Array } | SaveFailure;
export type SaveWriteResult = { ok: true; slots: SaveSlot[] } | SaveFailure;

/** One prefs entry: a key valid under `^[A-Za-z0-9_.-]{1,64}$` and a boolean,
 *  finite number or string of at most 256 UTF-8 bytes. */
export interface PrefWrite {
  key: string;
  value: boolean | number | string;
}

/** No record is an empty table with no warning; a damaged record is an empty
 *  table plus one English line saying why it was dropped. Only a storage that
 *  cannot be opened answers `ok: false`. */
export type PrefsReadResult =
  | { ok: true; prefs: PrefWrite[]; warning: string | null }
  | SaveFailure;

export type PrefsWriteResult = { ok: true; prefs: PrefWrite[] } | SaveFailure;

/** The page-side save backend. Every call resolves to a result object and
 *  never rejects; a failed call is one red line, never a stopped loop. */
export interface SaveStorage {
  list(): Promise<SaveListResult>;
  read(slot: number): Promise<SaveReadResult>;
  write(slot: number, label: string, bytes: Uint8Array): Promise<SaveWriteResult>;
  /** The stored prefs container for this project. */
  readPrefs(): Promise<PrefsReadResult>;
  /** Validate and store one whole prefs table, replacing the old record. */
  writePrefs(prefs: PrefWrite[]): Promise<PrefsWriteResult>;
}

/** Builds the backend for one project. Never called when the manifest names
 *  no project (saves are disabled for that page instead of sharing a space).
 *  `null` disables saves for the page. */
export type SaveStorageFactory = (project: ManifestProject) => SaveStorage | null;

/** One save request as the host drained it. */
export type SaveRequest =
  | { type: 'store'; slot: number; label: string; bytes: Uint8Array }
  | { type: 'load'; slot: number };

export interface SavePumpHooks {
  /** A store was confirmed: the whole slot table after the write. */
  slots?(slots: SaveSlot[]): void;
  /** A load's bytes; `false` means the engine refused the container. */
  deliver?(slot: number, bytes: Uint8Array): boolean;
  /** One English red line. */
  report?(line: string): void;
}

export interface SavePump {
  push(requests: SaveRequest[]): void;
  /** Start the next request when the one in flight finished; true when one
   *  started. */
  tick(): boolean;
  /** A page gone: start the next queued request at once. */
  flush(): boolean;
  /** Requests taken from the host but not finished yet. */
  pending(): number;
}

export interface PrefsPumpHooks {
  /** The table the last write confirmed, or the last confirmed table after a
   *  failed write. */
  sync(prefs: PrefWrite[]): void;
  /** One English red line. */
  report(line: string): void;
}

export interface PrefsPump {
  /** Merge the host's drained requests; one key keeps its last value. */
  push(requests: PrefWrite[]): void;
  /** Start the batch when 200 ms passed since the last push and no write is in
   *  flight; true when a write started. */
  tick(): boolean;
  /** A page gone: start the batch now, without the debounce wait. */
  flush(): boolean;
  /** Prefs taken from the host but not confirmed on disk yet. */
  pending(): number;
}

export interface BootOptions {
  canvas: HTMLCanvasElement;
  /** Address of `build.cln`. */
  manifest: string | URL;
  /** Prefix for every `file` in the manifest; defaults to the manifest's
   *  directory. A trailing slash is added when missing. */
  base?: string | URL;
  /** Save backend factory; defaults to the IndexedDB backend, which keeps the
   *  slots across page loads. */
  storage?: SaveStorageFactory;
  /** Every script log line and red line, as written to the page. */
  log?: (line: string) => void;
}

export interface RuntimeStatus {
  state: 'booting' | 'running' | 'failed' | 'disposed';
  playing: boolean;
  /** Host frames since the loop started. */
  frames: number;
  /** Frames per second over the last half second. */
  fps: number;
  /** The newest red line, or null. */
  error: string | null;
}

export interface Runtime {
  /** The raw wasm host; only a `?probe=1` page gets it, every other page gets
   *  null. */
  host: unknown;
  status: RuntimeStatus;
  dispose(): void;
}

/** Largest device pixel ratio the canvas backing store is sized to. */
export declare const MAX_DPR: 2;
/** A frame gap longer than this is a host suspend, not a slow frame. */
export declare const SUSPEND_GAP_SECONDS: 1;
/** Longest error bar kept in memory; the dropped count is shown separately. */
export declare const ERROR_LINE_LIMIT: 256;
export declare const SAVE_SLOT_MIN: 1;
export declare const SAVE_SLOT_MAX: 8;
/** Longest save label in UTF-8 bytes. */
export declare const SAVE_MAX_LABEL_BYTES: 64;
/** One save body cap in bytes. */
export declare const SAVE_MAX_BODY_BYTES: number;

/** Prefs table limits: key bytes, value bytes, entries and one container. */
export declare const PREFS_MAX_KEY_BYTES: 64;
export declare const PREFS_MAX_VALUE_BYTES: 256;
export declare const PREFS_MAX_ENTRIES: 64;
export declare const PREFS_MAX_FILE_BYTES: number;

/** IndexedDB layout of the page's save space: slots in two stores keyed by
 *  `[project.name, slot]`, the prefs container keyed by `project.name`. */
export declare const SAVE_DB_NAME: 'colina-saves';
export declare const SAVE_DB_VERSION: 2;
export declare const SAVE_STORE_LABELS: 'labels';
export declare const SAVE_STORE_SAVES: 'saves';
export declare const SAVE_STORE_PREFS: 'prefs';

export interface FrameTiming {
  /** Seconds handed to `frame`; 0 on a suspend frame. */
  dt: number;
  /** Raw suspend gap to settle first; 0 on a normal frame. */
  settle: number;
}

/** Split `now - last` into a fixed-step step and an optional suspend gap. */
export declare function frameTiming(
  now: number,
  last: number,
  paused: boolean,
  rate: number,
): FrameTiming;

/** A manifest `file` value: relative, no protocol or host, no backslash, no
 *  `..` segment after one decode, no leading `/`. */
export declare function isSafeFileRef(value: unknown): value is string;

/** Validate one parsed `build.cln`; fatal root and page files fail the result,
 *  every asset row is checked alone. */
export declare function validateManifest(raw: unknown): ManifestValidation;

export interface KeyAction {
  forward: boolean;
  preventDefault: boolean;
}

/** What one key event does: a text field owns its keys (no forward, no
 *  default suppression); Meta/Ctrl presses belong to the browser; repeats
 *  are not presses; releases always forward. Only keys whose default scrolls
 *  or moves focus take the browser default. */
export declare function keyAction(
  down: boolean,
  metaKey: boolean,
  ctrlKey: boolean,
  repeat: boolean,
  typing: boolean,
  code: string,
): KeyAction;

/** A wheel event's vertical delta in logical pixels. */
export declare function wheelDelta(deltaY: number, deltaMode: number): number;

export interface ErrorState {
  lines: string[];
  dropped: number;
}

/** Append one line to the capped error state; past the limit only the dropped
 *  count grows. The input state is not mutated. */
export declare function appendError(state: ErrorState, line: string): ErrorState;

/** True only for a page address carrying `?probe=1`. */
export declare function probeEnabled(search: string): boolean;

/** True for a script log line that is a red line: an `engine.*` API refusal, a
 *  failed save load/write/read, or a `call_script:` note. */
export declare function engineErrorLine(line: string): boolean;

export type ScriptEvent =
  | { kind: 'error'; count: number; text: string }
  | { kind: 'fuse'; count: number };

/** The page error-bar text of one script event. */
export declare function scriptEventText(ev: ScriptEvent): string;

/** The raw host statistics fields the script watcher reads, as the wasm
 *  `stats()` object serializes them. */
export interface ScriptStatus {
  script_errors: number;
  fuse_tripped: boolean;
  script_error: string | null;
}

/** Turns successive 2 Hz stats readouts into script events: an error when the
 *  (count, message) pair changed and a message is present, the fuse once per
 *  trip. */
export declare function createScriptWatch(): { poll(stats: ScriptStatus): ScriptEvent[] };

/** One frame's `text_report()` readout: the codepoints laid out without a
 *  glyph this frame, at most 16 and reset every frame. */
export interface MissingGlyphReport {
  missing?: number[];
}

/** Turns successive `text_report()` readouts into one red line per session:
 *  `missing glyphs: U+56E7 U+9FA5`, ascending and uppercase; a codepoint is
 *  reported once, and an absent or empty list answers null. */
export declare function createMissingGlyphWatch(): {
  poll(report: MissingGlyphReport | null | undefined): string | null;
};

/** Parse one prefs container `{"format":"colina","version":1,"prefs":{…}}`.
 *  Every violation is one English line: oversized, not UTF-8, not JSON, wrong
 *  root, format, version or prefs field, an invalid key or value, or more than
 *  64 keys. */
export declare function parsePrefsFile(
  bytes: Uint8Array,
): { ok: true; prefs: PrefWrite[] } | SaveFailure;

/** Serialize one prefs table: keys ascending, two-space indent, one trailing
 *  newline. The table is validated first; repeated keys keep the last value. */
export declare function serializePrefsFile(
  prefs: PrefWrite[],
): { ok: true; bytes: Uint8Array } | SaveFailure;

/** The default save backend: slots and the prefs table live only while the
 *  page does. */
export declare function createMemoryStorage(): SaveStorage;

/** The persistent save backend: IndexedDB object stores keyed by
 *  `[project.name, slot]` for slots and `project.name` for the prefs
 *  container. Every call resolves to a result object and never rejects; a
 *  database that cannot be opened becomes one `storage unavailable:` result
 *  per call and is retried on the next one. */
export declare function createIndexedDbStorage(
  project: ManifestProject,
  onError?: (line: string) => void,
): SaveStorage;

/** The boot-time factory step: a manifest without a project never calls
 *  `factory`; a throwing factory is one `save storage failed:` line and null. */
export declare function resolveSaveStorage(
  project: ManifestProject | null,
  factory: SaveStorageFactory | null | undefined,
  onError?: (line: string) => void,
): SaveStorage | null;

/** One request in flight at a time, in drain order; backend failures become
 *  red lines and never block the frame loop. */
export declare function createSavePump(
  storage: SaveStorage | null,
  hooks: SavePumpHooks,
): SavePump;

/** One prefs write in flight, at most one per frame and not sooner than
 *  200 ms after the last push; a write stores the confirmed table merged with
 *  the pending batch. `initialPrefs` is the table the boot read and seeds the
 *  confirmed table, so the first write keeps keys this session never touched.
 *  A failed write drops that batch and syncs the confirmed table. */
export declare function createPrefsPump(
  storage: SaveStorage | null,
  hooks: PrefsPumpHooks,
  initialPrefs?: PrefWrite[],
): PrefsPump;

/** Build the host, install the manifest, enter play and start the loop. */
export declare function boot(options: BootOptions): Promise<Runtime>;
