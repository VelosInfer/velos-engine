//! `vllm-server <model_dir> [--host H] [--port P] [--served-model-name N]
//! [--api-key K] [--chat] [--mode eager|graph] [--pd]` serves the OpenAI-compatible API (`/v1/chat/completions`,
//! `/v1/models`, `/health`), serving until killed — or, with `--chat`, a
//! console chat over the same pipeline, for debugging.

use velos_infer::server::{run, ServerConfig};

fn main() {
    // Install the log subscriber once, at the composition root. Level defaults
    // to `info`; override per-module with `RUST_LOG` (e.g. `RUST_LOG=debug`).
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let cfg = match ServerConfig::from_args(std::env::args().skip(1)) {
        Ok(cfg) => cfg,
        Err(e) => {
            tracing::error!(error = %e, "invalid arguments");
            std::process::exit(2);
        }
    };
    if let Err(e) = run(&cfg) {
        tracing::error!(error = %e, "server failed");
        std::process::exit(1);
    }
}
