//! colina-bake: a native command with the bake recipes a host calls.
//!
//! Both modes read JSON on standard input and write JSON on standard output.
//! `index` answers the asset index report for `[{path, meta}]` rows; `bake`
//! turns a bake plan into `.baked` files. Paths in a plan are absolute; the
//! command resolves none of them.
//!
//! Exit codes: 0 all succeeded, 1 at least one bake failed, 2 the invocation,
//! the input JSON or the plan shape is wrong (nothing is written then).

use std::fs;
use std::io::{Read, Write};
use std::path::Path;
use std::process::ExitCode;

use colina_asset::{bake_pack_from, bake_texture, rebuild_index_report, PackMemberInput};
use serde::{Deserialize, Serialize};

/// Largest stdin payload read, in bytes; the index and bake inputs share it.
const MAX_STDIN_BYTES: usize = 32 * 1024 * 1024;
/// Largest source file read, in bytes; a texture source is far below it.
const MAX_SOURCE_BYTES: u64 = 64 * 1024 * 1024;
const PLAN_FORMAT: &str = "colina";
const PLAN_KIND: &str = "bake-plan";
const PLAN_VERSION: u32 = 1;
const USAGE: &str = "usage: colina-bake <index|bake> (JSON on stdin)";

/// A bake plan: `textures` and `packs` run in file order.
#[derive(Deserialize)]
struct BakePlan {
    format: String,
    kind: String,
    version: u32,
    #[serde(default)]
    textures: Vec<TextureJob>,
    #[serde(default)]
    packs: Vec<PackJob>,
}

/// One whole-image (or grid-sliced) bake.
#[derive(Deserialize)]
struct TextureJob {
    source: String,
    out: String,
    filter: String,
    columns: Option<u32>,
    rows: Option<u32>,
}

/// One packed-atlas bake.
#[derive(Deserialize)]
struct PackJob {
    out: String,
    members: Vec<PackMemberJob>,
}

/// One source image of a packed-atlas bake.
#[derive(Deserialize)]
struct PackMemberJob {
    source: String,
    #[serde(flatten)]
    setting: PackMemberInput,
}

#[derive(Serialize)]
struct BakeReport {
    ok: Vec<String>,
    failed: Vec<BakeFailure>,
}

#[derive(Serialize)]
struct BakeFailure {
    source: String,
    error: String,
}

fn main() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(message) => {
            eprintln!("{message}");
            ExitCode::from(2)
        }
    }
}

fn run() -> Result<ExitCode, String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mode = match args.as_slice() {
        [mode] => mode.as_str(),
        _ => return Err(USAGE.to_owned()),
    };
    if mode != "index" && mode != "bake" {
        return Err(format!("unknown mode {mode:?}; {USAGE}"));
    }
    let input = read_stdin()?;
    match mode {
        "index" => run_index(&input),
        _ => run_bake(&input),
    }
}

/// Read at most [`MAX_STDIN_BYTES`] and refuse anything larger.
fn read_stdin() -> Result<String, String> {
    let mut bytes = Vec::new();
    std::io::stdin()
        .lock()
        .take(MAX_STDIN_BYTES as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| format!("cannot read stdin: {error}"))?;
    if bytes.len() > MAX_STDIN_BYTES {
        return Err(format!("input is over the {MAX_STDIN_BYTES}-byte limit"));
    }
    String::from_utf8(bytes).map_err(|_| "input is not UTF-8 JSON".to_owned())
}

/// Answer the index report; the one refusal line an unreadable payload
/// produces goes to stderr with exit code 2.
fn run_index(input: &str) -> Result<ExitCode, String> {
    let report = rebuild_index_report(input).map_err(|text| refusal_line(&text))?;
    write_stdout(&report.text)?;
    Ok(if report.errors.is_empty() {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    })
}

/// Write one report line; a closed pipe is an error the caller reports as a
/// usage failure instead of a panic.
fn write_stdout(text: &str) -> Result<(), String> {
    writeln!(std::io::stdout().lock(), "{text}")
        .map_err(|error| format!("cannot write stdout: {error}"))
}

/// The message inside a refusal report, which is always `{assets, errors}`.
fn refusal_line(text: &str) -> String {
    serde_json::from_str::<serde_json::Value>(text)
        .ok()
        .and_then(|report| report.get("errors")?.get(0)?.as_str().map(str::to_owned))
        .unwrap_or_else(|| "asset index input was refused".to_owned())
}

fn run_bake(input: &str) -> Result<ExitCode, String> {
    let plan: BakePlan = serde_json::from_str(input)
        .map_err(|error| format!("bake plan is not valid JSON: {error}"))?;
    if plan.format != PLAN_FORMAT || plan.kind != PLAN_KIND || plan.version != PLAN_VERSION {
        return Err(format!(
            "bake plan root must have format {PLAN_FORMAT:?}, kind {PLAN_KIND:?} and version {PLAN_VERSION}"
        ));
    }
    // Resolve every path before the first write: a plan with a relative path
    // leaves no file behind.
    for texture in &plan.textures {
        check_absolute(&texture.source, "texture source")?;
        check_absolute(&texture.out, "texture out")?;
    }
    for pack in &plan.packs {
        check_absolute(&pack.out, "pack out")?;
        for member in &pack.members {
            check_absolute(&member.source, "pack member source")?;
        }
    }

    let mut report = BakeReport {
        ok: Vec::new(),
        failed: Vec::new(),
    };
    for texture in &plan.textures {
        match bake_texture_job(texture) {
            Ok(()) => report.ok.push(texture.out.clone()),
            Err(error) => report.failed.push(BakeFailure {
                source: texture.source.clone(),
                error,
            }),
        }
    }
    for pack in &plan.packs {
        match bake_pack_job(pack) {
            Ok(()) => report.ok.push(pack.out.clone()),
            Err(error) => report.failed.push(BakeFailure {
                source: pack.out.clone(),
                error,
            }),
        }
    }

    let text = serde_json::to_string(&report).unwrap_or_else(|_| {
        r#"{"ok":[],"failed":[{"source":"","error":"bake report failed to serialize"}]}"#.to_owned()
    });
    write_stdout(&text)?;
    Ok(if report.failed.is_empty() {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    })
}

fn check_absolute(value: &str, what: &str) -> Result<(), String> {
    if Path::new(value).is_absolute() {
        Ok(())
    } else {
        Err(format!("{what} must be an absolute path: {value:?}"))
    }
}

fn bake_texture_job(job: &TextureJob) -> Result<(), String> {
    let png = read_source(&job.source)?;
    let baked = bake_texture(&png, &job.filter, job.columns, job.rows)?;
    write_atomic(&job.out, &baked)
}

fn bake_pack_job(job: &PackJob) -> Result<(), String> {
    let mut settings = Vec::with_capacity(job.members.len());
    let mut pngs = Vec::with_capacity(job.members.len());
    for member in &job.members {
        let png = read_source(&member.source)?;
        settings.push(member.setting.clone());
        pngs.push(png);
    }
    let baked = bake_pack_from(&settings, &pngs)?;
    write_atomic(&job.out, &baked)
}

/// Read one source file, refusing anything over [`MAX_SOURCE_BYTES`]; a
/// device or endless stream stops at the limit instead of filling memory.
fn read_source(path: &str) -> Result<Vec<u8>, String> {
    let mut reader = fs::File::open(path)
        .map_err(|error| format!("cannot read {path}: {error}"))?
        .take(MAX_SOURCE_BYTES + 1);
    let mut bytes = Vec::new();
    reader
        .read_to_end(&mut bytes)
        .map_err(|error| format!("cannot read {path}: {error}"))?;
    if bytes.len() as u64 > MAX_SOURCE_BYTES {
        return Err(format!(
            "source {path} is over the {MAX_SOURCE_BYTES}-byte limit"
        ));
    }
    Ok(bytes)
}

/// Write `<out>.tmp` and rename it over `out`; a failed write leaves neither
/// the temporary file nor a half-written output.
fn write_atomic(out: &str, bytes: &[u8]) -> Result<(), String> {
    let temporary = format!("{out}.tmp");
    let outcome = fs::write(&temporary, bytes).and_then(|()| fs::rename(&temporary, out));
    if outcome.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    outcome.map_err(|error| format!("cannot write {out}: {error}"))
}
