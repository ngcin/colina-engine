//! `colina-sim`: command-line front end for the headless simulation runner.
//!
//! The binary reads input files, writes the report, and maps structured
//! errors to process exit codes. Parsing, stepping and serialization live in
//! `colina_binding::sim`; this file never reads a clock.

use std::io::Write;

use colina_binding::{parse_args, SimError, SimFormat, SimSession};

fn read_input(path: &str, label: &str) -> Result<String, SimError> {
    std::fs::read_to_string(path)
        .map_err(|err| SimError::Input(format!("cannot read {label} file '{path}': {err}")))
}

/// Classify one libc descriptor call result: negative is an internal error
/// (exit code 1), zero or positive is success.
fn check_fd_result(step: &str, result: i32) -> Result<(), SimError> {
    if result < 0 {
        Err(SimError::Internal(format!(
            "stdout redirection failed: {step}"
        )))
    } else {
        Ok(())
    }
}

#[cfg(unix)]
mod stdout_guard {
    use colina_binding::SimError;

    use super::check_fd_result;

    const STDOUT_FD: i32 = 1;
    const STDERR_FD: i32 = 2;

    extern "C" {
        fn dup(fd: i32) -> i32;
        fn dup2(old_fd: i32, new_fd: i32) -> i32;
        fn close(fd: i32) -> i32;
    }

    fn duplicate_fd(fd: i32) -> i32 {
        // unsafe-reason: libc dup on an open descriptor; it allocates a new owned fd or returns -1.
        unsafe { dup(fd) }
    }

    fn redirect_fd(old_fd: i32, new_fd: i32) -> i32 {
        // unsafe-reason: libc dup2 rebinds new_fd to old_fd; both are plain descriptor numbers.
        unsafe { dup2(old_fd, new_fd) }
    }

    fn close_fd(fd: i32) -> i32 {
        // unsafe-reason: libc close on an owned descriptor returned by dup; it touches no memory.
        unsafe { close(fd) }
    }

    /// Routes process-level stdout to stderr for the duration of the run so
    /// engine script log lines cannot mix with the report stream.
    pub struct StdoutToStderr {
        saved: i32,
        redirected: bool,
    }

    impl StdoutToStderr {
        pub fn begin() -> Result<Self, SimError> {
            let saved = duplicate_fd(STDOUT_FD);
            check_fd_result("dup(stdout)", saved)?;
            let result = redirect_fd(STDERR_FD, STDOUT_FD);
            if let Err(error) = check_fd_result("dup2(stderr, stdout)", result) {
                let _ = close_fd(saved);
                return Err(error);
            }
            Ok(Self {
                saved,
                redirected: true,
            })
        }

        pub fn restore(mut self) -> Result<(), SimError> {
            self.restore_inner()
        }

        fn restore_inner(&mut self) -> Result<(), SimError> {
            if !self.redirected {
                return Ok(());
            }
            let restored = redirect_fd(self.saved, STDOUT_FD);
            check_fd_result("dup2(saved stdout, stdout)", restored)?;
            self.redirected = false;
            let closed = close_fd(self.saved);
            check_fd_result("close(saved stdout)", closed)
        }
    }

    impl Drop for StdoutToStderr {
        fn drop(&mut self) {
            if self.redirected && redirect_fd(self.saved, STDOUT_FD) >= 0 {
                self.redirected = false;
                let _ = close_fd(self.saved);
            }
        }
    }
}

#[cfg(not(unix))]
mod stdout_guard {
    use colina_binding::SimError;

    /// Placeholder on platforms without the Unix descriptor calls.
    pub struct StdoutToStderr;

    impl StdoutToStderr {
        pub fn begin() -> Result<Self, SimError> {
            Err(SimError::Internal(
                "stdout redirection is not supported on this platform".to_owned(),
            ))
        }

        pub fn restore(self) -> Result<(), SimError> {
            Ok(())
        }
    }
}

fn run(args: &[String]) -> Result<(), SimError> {
    let parsed = parse_args(args)?;
    let scene = read_input(&parsed.scene, "scene")?;
    let script = read_input(&parsed.script, "script")?;
    let bot = match &parsed.bot {
        Some(path) => Some(read_input(path, "bot")?),
        None => None,
    };
    let redirect = stdout_guard::StdoutToStderr::begin()?;
    let session_result = (|| -> Result<(SimSession, colina_binding::SimReport), SimError> {
        let mut session = SimSession::start(&scene, &script, bot.as_deref(), &parsed.config)?;
        let report = session.run()?;
        Ok((session, report))
    })();
    let _ = std::io::stdout().flush();
    let restore_result = redirect.restore();
    restore_result?;
    let (session, report) = session_result?;
    let text = match parsed.format {
        SimFormat::Json => report.to_json_string(),
        SimFormat::Csv => report.to_csv_string(),
    };
    if let Some(path) = &parsed.out {
        std::fs::write(path, text.as_bytes()).map_err(|err| {
            SimError::Internal(format!("cannot write output file '{path}': {err}"))
        })?;
    } else {
        let mut stdout = std::io::stdout().lock();
        stdout
            .write_all(text.as_bytes())
            .and_then(|_| stdout.flush())
            .map_err(|err| SimError::Internal(format!("cannot write report to stdout: {err}")))?;
    }
    if let Some(line) = report.warning_line(session.sim().last_script_error()) {
        let _ = writeln!(std::io::stderr(), "{line}");
    }
    let _ = writeln!(
        std::io::stderr(),
        "{}",
        report.summary_line(&parsed.config.watch)
    );
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let status = match run(&args) {
        Ok(()) => 0,
        Err(error) => {
            let _ = writeln!(std::io::stderr(), "colina-sim: {error}");
            error.exit_code()
        }
    };
    std::process::exit(status);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fd_failures_map_to_internal_errors() {
        assert!(check_fd_result("dup(stdout)", 3).is_ok());
        assert!(check_fd_result("dup(stdout)", 0).is_ok());
        let error = check_fd_result("dup2(saved stdout, stdout)", -1)
            .expect_err("a negative descriptor result is a failure");
        assert_eq!(error.exit_code(), 1);
        assert!(
            error.message().contains("stdout redirection failed"),
            "{error}"
        );
        assert!(
            error.message().contains("dup2(saved stdout, stdout)"),
            "{error}"
        );
    }
}
