//! `velos-weightd <model_dir> [--tp N] [--ep N] --out <dir>`: loads every
//! rank's weights onto its device, publishes one manifest per rank in
//! `<dir>`, and holds the weights until killed.

use velos_infer::weight_daemon::{run, DaemonConfig};

fn main() {
    // Install the log subscriber once, at the composition root. Level defaults
    // to `info`; override per-module with `RUST_LOG` (e.g. `RUST_LOG=debug`).
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let cfg = match DaemonConfig::from_args(std::env::args().skip(1)) {
        Ok(cfg) => cfg,
        Err(e) => {
            tracing::error!(error = %e, "invalid arguments");
            std::process::exit(2);
        }
    };
    if let Err(e) = run(&cfg) {
        tracing::error!(error = %e, "weight daemon failed");
        std::process::exit(1);
    }
}
