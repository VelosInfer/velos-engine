//! The weight daemon end to end, through the public API only.
//!
//! Spawns the actual `vllm-weightd` binary on the real four-layer checkpoint
//! (skipped when it is absent) and attaches to its published slab across
//! processes. CUDA cannot import an IPC handle in the exporting process, so
//! there is no in-process variant.

mod common;

use std::sync::Arc;
use std::time::{Duration, Instant};

use hal_api::Registry;

use common::real_checkpoint_dir;
use velos_infer::models::family_from_file;
use velos_infer::nn::ParallelSpec;
use velos_infer::weight_daemon::{attach, Manifest};
use velos_infer::weights::components::Placement;

/// A context on the first device, or `None` (with a note) when there is none.
fn open_ctx() -> Option<Arc<dyn hal_api::backend::DeviceContext>> {
    velos_infer::register();
    let backend = Registry::global().select_best().ok()?;
    let &device = backend.devices().unwrap_or_default().first()?;
    Some(backend.open(device).unwrap())
}

/// The real daemon process: spawn `vllm-weightd`, wait for the manifest, then
/// attach across processes and build the model. Needs the downloaded weights.
#[test]
fn spawns_the_daemon_and_attaches_across_processes() {
    let Some(model_dir) = real_checkpoint_dir() else {
        eprintln!(".weight/qwen3.6-4layers not generated; skipping");
        return;
    };
    let Some(ctx) = open_ctx() else {
        eprintln!("no device; skipping");
        return;
    };
    if ctx.ipc_memory().is_none() {
        eprintln!("backend has no IPC memory; skipping");
        return;
    }

    let family = family_from_file(&model_dir.join("config.json")).unwrap();
    let at = Placement { spec: ParallelSpec::tp(1), tp_rank: 0, ep_rank: 0 };
    let dir = std::env::temp_dir().join(format!("vllm-weightd-proc-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();

    let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_vllm-weightd"))
        .arg(&model_dir)
        .args(["--tp", "1", "--out"])
        .arg(&dir)
        .spawn()
        .expect("spawn vllm-weightd");

    // Wait (bounded) for the rank's manifest to appear.
    let path = Manifest::path(&dir, &at);
    let deadline = Instant::now() + Duration::from_secs(120);
    while !path.exists() && Instant::now() < deadline {
        if let Ok(Some(status)) = child.try_wait() {
            panic!("daemon exited early: {status}");
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    assert!(path.exists(), "daemon published the manifest within the deadline");

    // Attach across processes and build the model over the daemon's memory.
    let imported = attach(ctx, &*family, at, &dir).unwrap();
    let model = family.build_model(&imported).unwrap();
    assert_eq!(model.n_layers(), family.config().n_layers());

    drop(model);
    drop(imported); // close our mapping before the daemon goes away
    child.kill().ok();
    child.wait().ok();
    std::fs::remove_dir_all(&dir).ok();
}
