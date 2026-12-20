//! colina binding layer.
//!
//! Responsibilities:
//! 1. Provide the `engine.*` script table on every supported VM
//!    (QuickJS by default).
//! 2. Host [`AppSim`], the shared engine + script + fixed-step loop used by
//!    both the runtime and downstream hosts.

pub mod app;
pub mod quickjs;
pub mod sim;
pub mod soa;

pub use app::{
    script_boot, AppSim, ScriptFuse, ScriptMetrics, BOOT_JS, MAX_SETTLE_SECONDS,
    SCRIPT_FUSE_THRESHOLD, STEP,
};
pub use quickjs::{DEFAULT_STEP_BUDGET, STRUCTURAL_CALL_STEPS};
pub use sim::{
    parse_args, parse_stop_on, run_sim, CountStat, FieldStat, SimArgs, SimConfig, SimError,
    SimFormat, SimOutcome, SimReport, SimRow, SimSession, SimSummary, SimSwarmStats, TeamDelta,
    DEFAULT_MAX_TICKS, SIM_SCHEMA_VERSION,
};
