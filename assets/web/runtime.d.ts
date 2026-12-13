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

/** A clip or animation set: the inline text of the small file, keyed by the
 *  project-relative path the script uses. */
export interface ManifestTextRow {
  key: string;
  guid: string;
  text: string;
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
  sets: ManifestTextRow[];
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

/** The page-side save backend. Every call resolves to a result object and
 *  never rejects; a failed call is one red line, never a stopped loop. */
export interface SaveStorage {
  list(): Promise<SaveListResult>;
  read(slot: number): Promise<SaveReadResult>;
  write(slot: number, label: string, bytes: Uint8Array): Promise<SaveWriteResult>;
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

export interface BootOptions {
  canvas: HTMLCanvasElement;
  /** Address of `build.cln`. */
  manifest: string | URL;
  /** Prefix for every `file` in the manifest; defaults to the manifest's
   *  directory. A trailing slash is added when missing. */
  base?: string | URL;
  /** Save backend factory; defaults to an in-memory backend that forgets on
   *  page unload. */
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

/** The default save backend: slots live only while the page does. */
export declare function createMemoryStorage(): SaveStorage;

/** One request in flight at a time, in drain order; backend failures become
 *  red lines and never block the frame loop. */
export declare function createSavePump(
  storage: SaveStorage | null,
  hooks: SavePumpHooks,
): SavePump;

/** Build the host, install the manifest, enter play and start the loop. */
export declare function boot(options: BootOptions): Promise<Runtime>;
