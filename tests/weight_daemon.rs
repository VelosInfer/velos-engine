//! The weight daemon end to end, through the public API only.
//!
//! In-process: load a rank into a [`WeightSlab`], export + publish its
//! manifest, then `attach` it back (import the slab, check it, build the
//! model). Uses random weights on the shrunk fixture config, so it needs no
//! download and runs on CI. When the real four-layer checkpoint is present, a
//! second test spawns the actual `velos-weightd` binary and attaches across
//! processes.

mod common;

use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use hal_api::Registry;

use common::real_checkpoint_dir;
use velos_infer::models::family_from_file;
use velos_infer::nn::ParallelSpec;
use velos_infer::weight_daemon::{attach, LoadedRank, Manifest, WeightSlab};
use velos_infer::weights::store_random;
use velos_infer::weights::components::Placement;

fn fixture_config() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen3.5-tiny/config.json")
}

/// A context on the first device, or `None` (with a note) when there is none.
fn open_ctx() -> Option<Arc<dyn hal_api::backend::DeviceContext>> {
    velos_infer::register();
    let backend = Registry::global().select_best().ok()?;
    let &device = backend.devices().unwrap_or_default().first()?;
    Some(backend.open(device).unwrap())
}

#[test]
fn load_publish_and_attach_in_process() {
    let Some(ctx) = open_ctx() else {
        eprintln!("no device; skipping");
        return;
    };
    // IPC must at least reach within this process for the attach to work.
    if ctx.ipc_memory().is_none() {
        eprintln!("backend has no IPC memory; skipping");
        return;
    }

    let family = family_from_file(&fixture_config()).unwrap();
    let at = Placement { spec: ParallelSpec::tp(1), tp_rank: 0, ep_rank: 0 };
    let dir = std::env::temp_dir().join(format!("velos-weightd-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();

    // ---- daemon: fill a slab with random weights, export, publish.
    let meta = family.get_weights_meta(&at).unwrap();
    let mut slab = WeightSlab::allocate_for_weights(ctx.clone(), &meta).unwrap();
    store_random(&meta, &mut slab, 0x51ab).unwrap();
    let loaded = LoadedRank::export(slab, family.model_type(), at).unwrap();
    assert_eq!(loaded.manifest().tensors.len(), meta.len(), "every tensor is in the manifest");
    loaded.publish(&dir).unwrap();
    assert!(Manifest::path(&dir, &at).exists(), "the manifest file is published");

    // ---- engine: attach maps, checks, and yields a lookup the model builds over.
    let imported = attach(ctx.clone(), &*family, at, &dir).unwrap();
    let model = family.build_model(&imported).unwrap();
    assert_eq!(model.n_layers(), family.config().n_layers());

    // A manifest round-trips through the file.
    let reread = Manifest::read(&dir, &at).unwrap();
    assert_eq!(&reread, loaded.manifest());

    // A different placement is refused before anything is mapped.
    let other = Placement { spec: ParallelSpec::tp(2), tp_rank: 0, ep_rank: 0 };
    assert!(attach(ctx, &*family, other, &dir).is_err(), "a slab for tp=1 is not tp=2 rank 0's");

    drop(model);
    drop(imported);
    drop(loaded); // frees the slab only after the import is closed
    std::fs::remove_dir_all(&dir).ok();
}

/// The real daemon process: spawn `velos-weightd`, wait for the manifest, then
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
    let dir = std::env::temp_dir().join(format!("velos-weightd-proc-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();

    let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_velos-weightd"))
        .arg(&model_dir)
        .args(["--tp", "1", "--out"])
        .arg(&dir)
        .spawn()
        .expect("spawn velos-weightd");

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
