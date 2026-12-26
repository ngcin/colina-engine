//! Native package runner: argument parsing, usage text and exit codes.

mod audio_gate;
mod check;
mod input;
mod package_run;
mod probe;
mod storage;
mod surface;
mod window;

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use crate::probe::ProbeOptions;

const USAGE: &str = "\
usage: colina run <package directory or build.cln> [--repl <file or script>]... [--user-dir <dir>] [--probe [--frames N] [--min-live N] [--ticks N] [--out <file>]]
       colina check <package directory or build.cln>

Run a built package in a 1280x720 window, or check it without one.
  <package directory or build.cln>  package directory; a file path names its directory,
                                    and the manifest is always build.cln in that directory
  --repl <file or script>           evaluate a script file, or one script line, after the
                                    session starts; may be repeated in order
  --user-dir <dir>                  store saves and preferences under <dir> instead of
                                    the platform user data folder
  --probe                           measure per-frame timing and print a NATIVE TIMING line
  --frames N                        frames to sample (default 300)
  --min-live N                      wait for at least N live swarm members before sampling
                                    (default 0)
  --ticks N                         stop at tick N instead of --frames and report state_hash
  --out <file>                      write the per-frame samples and timing as JSON
  Escape                            closes the window
  COLINA_AUDIO=off                  use the silent sink instead of the audio device

A bare launch inside a desktop bundle runs the package bundled with it; a bare
launch elsewhere prints this usage.
colina check verifies the manifest, font, asset index, textures, packs, clips,
tables, scenes, sets, audio, entry scene and script without opening a window: it prints each problem
on its own line and exits 1, or `check ok: <n> files` and exits 0.

Exit codes: 0 normal exit, 1 boot failed or check failed, 2 usage, 3 probe measured no frames.";

#[derive(Debug, PartialEq, Eq)]
struct RunArgs {
    package_dir: PathBuf,
    repl: Vec<String>,
    probe: Option<ProbeOptions>,
    user_dir: Option<PathBuf>,
}

#[derive(Debug, PartialEq, Eq)]
enum ArgError {
    Usage,
    Read(String),
}

/// Parse the command line without touching the filesystem directly: the
/// caller supplies the path probes and the text reader.
fn parse_args(
    args: &[String],
    is_dir: &dyn Fn(&Path) -> bool,
    is_file: &dyn Fn(&Path) -> bool,
    read_text: &dyn Fn(&Path) -> Result<String, String>,
) -> Result<RunArgs, ArgError> {
    let mut iter = args.iter();
    if iter.next().map(String::as_str) != Some("run") {
        return Err(ArgError::Usage);
    }
    let Some(package_arg) = iter.next() else {
        return Err(ArgError::Usage);
    };
    if package_arg.starts_with("--") {
        return Err(ArgError::Usage);
    }
    let package_dir = package_dir_of(Path::new(package_arg), is_dir, is_file);
    let mut repl = Vec::new();
    let mut user_dir = None;
    let mut probe_seen = false;
    let mut probe_field_seen = false;
    let mut probe = ProbeOptions::default();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--repl" => {
                let Some(value) = iter.next() else {
                    return Err(ArgError::Usage);
                };
                let path = Path::new(value);
                let script = if is_file(path) {
                    read_text(path)
                        .map_err(|error| ArgError::Read(format!("repl read failed: {error}")))?
                } else {
                    value.clone()
                };
                repl.push(script);
            }
            "--user-dir" => {
                let Some(value) = iter.next() else {
                    return Err(ArgError::Usage);
                };
                if value.is_empty() {
                    return Err(ArgError::Usage);
                }
                user_dir = Some(PathBuf::from(value));
            }
            "--probe" => {
                if probe_seen {
                    return Err(ArgError::Usage);
                }
                probe_seen = true;
            }
            "--frames" => {
                probe_field_seen = true;
                let Some(value) = iter.next() else {
                    return Err(ArgError::Usage);
                };
                probe.frames = parse_unsigned(value)
                    .and_then(|number| u32::try_from(number).map_err(|_| ArgError::Usage))?;
            }
            "--min-live" => {
                probe_field_seen = true;
                let Some(value) = iter.next() else {
                    return Err(ArgError::Usage);
                };
                probe.min_live = parse_unsigned(value)
                    .and_then(|number| u32::try_from(number).map_err(|_| ArgError::Usage))?;
            }
            "--ticks" => {
                probe_field_seen = true;
                let Some(value) = iter.next() else {
                    return Err(ArgError::Usage);
                };
                probe.ticks = Some(parse_unsigned(value)?);
            }
            "--out" => {
                probe_field_seen = true;
                let Some(value) = iter.next() else {
                    return Err(ArgError::Usage);
                };
                probe.out = Some(PathBuf::from(value));
            }
            _ => return Err(ArgError::Usage),
        }
    }
    if probe_field_seen && !probe_seen {
        return Err(ArgError::Usage);
    }
    Ok(RunArgs {
        package_dir,
        repl,
        probe: probe_seen.then_some(probe),
        user_dir,
    })
}

fn parse_unsigned(value: &str) -> Result<u64, ArgError> {
    if value.is_empty() || !value.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(ArgError::Usage);
    }
    value.parse::<u64>().map_err(|_| ArgError::Usage)
}

/// Resolve a package argument to its directory: a directory is itself, a file
/// names its parent, and anything else is taken as a directory path.
fn package_dir_of(
    package_path: &Path,
    is_dir: &dyn Fn(&Path) -> bool,
    is_file: &dyn Fn(&Path) -> bool,
) -> PathBuf {
    if is_dir(package_path) {
        package_path.to_path_buf()
    } else if is_file(package_path) {
        match package_path.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent.to_path_buf(),
            _ => PathBuf::from("."),
        }
    } else {
        package_path.to_path_buf()
    }
}

/// Parse a `check` command line: exactly one package path.
fn parse_check_args(
    args: &[String],
    is_dir: &dyn Fn(&Path) -> bool,
    is_file: &dyn Fn(&Path) -> bool,
) -> Result<PathBuf, ArgError> {
    let mut iter = args.iter();
    if iter.next().map(String::as_str) != Some("check") {
        return Err(ArgError::Usage);
    }
    let Some(package_arg) = iter.next() else {
        return Err(ArgError::Usage);
    };
    if package_arg.starts_with("--") || iter.next().is_some() {
        return Err(ArgError::Usage);
    }
    Ok(package_dir_of(Path::new(package_arg), is_dir, is_file))
}

/// What a launch does before argument parsing.
#[derive(Debug, PartialEq, Eq)]
enum Launch {
    /// A bare launch from a bundle's `Contents/MacOS` or a portable layout's
    /// `app` folder: run the embedded package.
    Bundle(PathBuf),
    /// A command line with arguments: run or check as usual.
    CommandLine,
    /// A bare launch outside a bundle or portable layout: print usage.
    Usage,
}

/// Decide a launch from the executable path and arguments. No arguments —
/// Finder's `-psn…` arguments count as none — runs the embedded package when
/// the executable sits in a bundle's `Contents/MacOS` with
/// `<exe>/../Resources/app/build.cln` present, or in `<dir>` with
/// `<dir>/app/build.cln` present; every other bare launch prints usage.
fn launch(exe: Option<&Path>, args: &[String], build_cln_exists: &dyn Fn(&Path) -> bool) -> Launch {
    if args.iter().any(|arg| !arg.starts_with("-psn")) {
        return Launch::CommandLine;
    }
    let Some(exe) = exe else {
        return Launch::Usage;
    };
    let Some(exe_dir) = exe.parent() else {
        return Launch::Usage;
    };
    if exe_dir.ends_with(Path::new("Contents/MacOS")) {
        let Some(contents) = exe_dir.parent() else {
            return Launch::Usage;
        };
        let app_dir = contents.join("Resources").join("app");
        return if build_cln_exists(&app_dir.join("build.cln")) {
            Launch::Bundle(app_dir)
        } else {
            Launch::Usage
        };
    }
    let app_dir = exe_dir.join("app");
    if build_cln_exists(&app_dir.join("build.cln")) {
        Launch::Bundle(app_dir)
    } else {
        Launch::Usage
    }
}

fn usage_exit() -> ExitCode {
    println!("{USAGE}");
    ExitCode::from(2)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let exe = std::env::current_exe().ok();
    let is_dir = |path: &Path| path.is_dir();
    let is_file = |path: &Path| path.is_file();
    match launch(exe.as_deref(), &args, &|path: &Path| path.is_file()) {
        Launch::Bundle(package_dir) => {
            ExitCode::from(package_run::run(package_dir, Vec::new(), None, None, false))
        }
        Launch::Usage => usage_exit(),
        Launch::CommandLine => {
            if args.first().map(String::as_str) == Some("check") {
                return match parse_check_args(&args, &is_dir, &is_file) {
                    Ok(package_dir) => ExitCode::from(check::check(&package_dir)),
                    Err(_) => usage_exit(),
                };
            }
            let parsed = parse_args(&args, &is_dir, &is_file, &|path: &Path| {
                std::fs::read_to_string(path).map_err(|error| error.to_string())
            });
            match parsed {
                Ok(run) => ExitCode::from(package_run::run(
                    run.package_dir,
                    run.repl,
                    run.probe,
                    run.user_dir,
                    true,
                )),
                Err(ArgError::Usage) => usage_exit(),
                Err(ArgError::Read(detail)) => {
                    eprintln!("boot failed: {detail}");
                    ExitCode::from(1)
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn strings(items: &[&str]) -> Vec<String> {
        items.iter().map(|item| (*item).to_owned()).collect()
    }

    fn no_dir(_: &Path) -> bool {
        false
    }

    fn no_file(_: &Path) -> bool {
        false
    }

    fn no_read(_: &Path) -> Result<String, String> {
        Err("unexpected read".to_owned())
    }

    #[test]
    fn argument_usage_branches() {
        assert_eq!(
            parse_args(&strings(&[]), &no_dir, &no_file, &no_read),
            Err(ArgError::Usage),
            "no arguments prints usage"
        );
        assert_eq!(
            parse_args(&strings(&["build"]), &no_dir, &no_file, &no_read),
            Err(ArgError::Usage),
            "a first argument other than run prints usage"
        );
        assert_eq!(
            parse_args(&strings(&["run"]), &no_dir, &no_file, &no_read),
            Err(ArgError::Usage),
            "a missing package path prints usage"
        );
        assert_eq!(
            parse_args(
                &strings(&["run", "packages/demo", "--repl"]),
                &no_dir,
                &no_file,
                &no_read
            ),
            Err(ArgError::Usage),
            "a --repl without a value prints usage"
        );
        assert_eq!(
            parse_args(
                &strings(&["run", "packages/demo", "--bogus"]),
                &no_dir,
                &no_file,
                &no_read
            ),
            Err(ArgError::Usage),
            "an unknown argument prints usage"
        );
    }

    #[test]
    fn probe_arguments_parse_defaults_and_values() {
        let parsed = parse_args(
            &strings(&["run", "packages/demo", "--probe"]),
            &no_dir,
            &no_file,
            &no_read,
        )
        .expect("probe with defaults is valid");
        assert_eq!(
            parsed.probe,
            Some(ProbeOptions {
                frames: 300,
                min_live: 0,
                ticks: None,
                out: None,
            })
        );

        let parsed = parse_args(
            &strings(&[
                "run",
                "packages/demo",
                "--probe",
                "--frames",
                "120",
                "--min-live",
                "5",
                "--ticks",
                "60",
                "--out",
                "timing.json",
            ]),
            &no_dir,
            &no_file,
            &no_read,
        )
        .expect("probe with all options is valid");
        assert_eq!(
            parsed.probe,
            Some(ProbeOptions {
                frames: 120,
                min_live: 5,
                ticks: Some(60),
                out: Some(PathBuf::from("timing.json")),
            })
        );

        let parsed = parse_args(
            &strings(&["run", "packages/demo"]),
            &no_dir,
            &no_file,
            &no_read,
        )
        .expect("run without probe is valid");
        assert_eq!(parsed.probe, None);
    }

    #[test]
    fn probe_options_without_probe_print_usage() {
        for flag in ["--frames", "--min-live", "--ticks", "--out"] {
            let value = if flag == "--out" { "timing.json" } else { "10" };
            assert_eq!(
                parse_args(
                    &strings(&["run", "packages/demo", flag, value]),
                    &no_dir,
                    &no_file,
                    &no_read
                ),
                Err(ArgError::Usage),
                "{flag} without --probe prints usage"
            );
        }
    }

    #[test]
    fn probe_numeric_values_must_be_non_negative_integers() {
        for flag in ["--frames", "--min-live", "--ticks"] {
            for bad in ["", "-1", "1.5", "+1", "abc", "99999999999999999999999999"] {
                assert_eq!(
                    parse_args(
                        &strings(&["run", "packages/demo", "--probe", flag, bad]),
                        &no_dir,
                        &no_file,
                        &no_read
                    ),
                    Err(ArgError::Usage),
                    "{flag} rejects {bad:?}"
                );
            }
            assert_eq!(
                parse_args(
                    &strings(&["run", "packages/demo", "--probe", flag]),
                    &no_dir,
                    &no_file,
                    &no_read
                ),
                Err(ArgError::Usage),
                "{flag} without a value prints usage"
            );
        }
        assert_eq!(
            parse_args(
                &strings(&["run", "packages/demo", "--probe", "--frames", "4294967296"]),
                &no_dir,
                &no_file,
                &no_read
            ),
            Err(ArgError::Usage),
            "a frame count that does not fit u32 prints usage"
        );
        assert_eq!(
            parse_args(
                &strings(&["run", "packages/demo", "--probe", "--out"]),
                &no_dir,
                &no_file,
                &no_read
            ),
            Err(ArgError::Usage),
            "--out without a value prints usage"
        );
    }

    #[test]
    fn repl_values_take_file_contents_or_one_line_in_order() {
        let is_file = |path: &Path| path == Path::new("bot.js");
        let read_text = |path: &Path| -> Result<String, String> {
            assert_eq!(path, Path::new("bot.js"));
            Ok("line one\nline two".to_owned())
        };
        let parsed = parse_args(
            &strings(&[
                "run",
                "packages/demo",
                "--repl",
                "bot.js",
                "--repl",
                "globalThis.probe = 1",
            ]),
            &no_dir,
            &is_file,
            &read_text,
        )
        .expect("valid arguments");
        assert_eq!(
            parsed.repl,
            vec![
                "line one\nline two".to_owned(),
                "globalThis.probe = 1".to_owned()
            ]
        );
    }

    #[test]
    fn user_dir_argument_replaces_the_user_data_root() {
        let parsed = parse_args(
            &strings(&["run", "packages/demo", "--user-dir", "/tmp/colina-store"]),
            &no_dir,
            &no_file,
            &no_read,
        )
        .expect("a user dir argument is valid");
        assert_eq!(parsed.user_dir, Some(PathBuf::from("/tmp/colina-store")));

        let parsed = parse_args(
            &strings(&["run", "packages/demo"]),
            &no_dir,
            &no_file,
            &no_read,
        )
        .expect("run without a user dir is valid");
        assert_eq!(parsed.user_dir, None);

        assert_eq!(
            parse_args(
                &strings(&["run", "packages/demo", "--user-dir"]),
                &no_dir,
                &no_file,
                &no_read
            ),
            Err(ArgError::Usage),
            "--user-dir without a value prints usage"
        );
        assert_eq!(
            parse_args(
                &strings(&["run", "packages/demo", "--user-dir", ""]),
                &no_dir,
                &no_file,
                &no_read
            ),
            Err(ArgError::Usage),
            "an empty user dir prints usage"
        );
    }

    #[test]
    fn a_file_package_argument_names_its_directory() {
        let is_file = |path: &Path| path == Path::new("packages/demo/custom.cln");
        let parsed = parse_args(
            &strings(&["run", "packages/demo/custom.cln"]),
            &no_dir,
            &is_file,
            &no_read,
        )
        .expect("a file argument is valid");
        assert_eq!(parsed.package_dir, PathBuf::from("packages/demo"));
        assert!(parsed.repl.is_empty());

        let is_dir = |path: &Path| path == Path::new("packages/demo");
        let parsed = parse_args(
            &strings(&["run", "packages/demo"]),
            &is_dir,
            &no_file,
            &no_read,
        )
        .expect("a directory argument is valid");
        assert_eq!(parsed.package_dir, PathBuf::from("packages/demo"));
    }

    #[test]
    fn check_takes_exactly_one_package_path() {
        let is_dir = |path: &Path| path == Path::new("packages/demo");
        let is_file = |path: &Path| path == Path::new("packages/demo/build.cln");
        assert_eq!(
            parse_check_args(&strings(&["check", "packages/demo"]), &is_dir, &is_file),
            Ok(PathBuf::from("packages/demo"))
        );
        assert_eq!(
            parse_check_args(
                &strings(&["check", "packages/demo/build.cln"]),
                &is_dir,
                &is_file
            ),
            Ok(PathBuf::from("packages/demo"))
        );
        assert_eq!(
            parse_check_args(&strings(&["check"]), &is_dir, &is_file),
            Err(ArgError::Usage)
        );
        assert_eq!(
            parse_check_args(
                &strings(&["check", "packages/demo", "extra"]),
                &is_dir,
                &is_file
            ),
            Err(ArgError::Usage)
        );
        assert_eq!(
            parse_check_args(&strings(&["check", "--flag"]), &is_dir, &is_file),
            Err(ArgError::Usage)
        );
    }

    #[test]
    fn a_bare_bundle_launch_runs_the_embedded_package() {
        let exe = Path::new("/Applications/colina.app/Contents/MacOS/colina");
        let manifest = Path::new("/Applications/colina.app/Contents/Resources/app/build.cln");
        let exists = |path: &Path| path == manifest;
        let bundle = Launch::Bundle(PathBuf::from(
            "/Applications/colina.app/Contents/Resources/app",
        ));
        assert_eq!(launch(Some(exe), &strings(&[]), &exists), bundle);
        assert_eq!(
            launch(Some(exe), &strings(&["-psn_0_12345"]), &exists),
            bundle,
            "Finder's -psn argument counts as no arguments"
        );
        assert_eq!(
            launch(Some(exe), &strings(&["run"]), &exists),
            Launch::CommandLine,
            "arguments always take the command-line path"
        );
        assert_eq!(
            launch(
                Some(Path::new("/usr/local/bin/colina")),
                &strings(&[]),
                &exists
            ),
            Launch::Usage,
            "a bare launch outside a bundle prints usage"
        );
        assert_eq!(
            launch(Some(exe), &strings(&[]), &|_| false),
            Launch::Usage,
            "a bundle without build.cln prints usage"
        );
        assert_eq!(
            launch(None, &strings(&[]), &exists),
            Launch::Usage,
            "an unknown executable path prints usage"
        );
    }

    #[test]
    fn a_bare_portable_launch_runs_the_bundled_app() {
        let exe = Path::new("C:/Games/colina/colina.exe");
        let manifest = Path::new("C:/Games/colina/app/build.cln");
        let exists = |path: &Path| path == manifest;
        assert_eq!(
            launch(Some(exe), &strings(&[]), &exists),
            Launch::Bundle(PathBuf::from("C:/Games/colina/app"))
        );
        assert_eq!(
            launch(Some(exe), &strings(&[]), &|_| false),
            Launch::Usage,
            "a portable folder without app/build.cln prints usage"
        );
        assert_eq!(
            launch(Some(exe), &strings(&["run"]), &exists),
            Launch::CommandLine,
            "arguments always take the command-line path"
        );
    }
}
