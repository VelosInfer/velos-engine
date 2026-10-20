//! The weight daemon: a long-lived process that loads each rank's weights
//! into device memory once and keeps them there, so engine processes can map
//! them instead of loading — and an engine restart costs no reload.
//!
//! **Daemon side** (`velos-weightd`, [`run`]):
//! 1. select the family from the model's `config.json`, open the checkpoint;
//! 2. for every rank, **in parallel** (one thread each): open its device,
//!    size a [`WeightSlab`] from the rank's weight metadata, load into it,
//!    export it
//!    over IPC ([`load_rank`]);
//! 3. publish each rank's [`Manifest`] as a file in the output directory as
//!    soon as that rank is loaded ([`LoadedRank::publish`]);
//! 4. hold the slabs until the process is killed.
//!
//! **Engine side** ([`attach`]): read its rank's manifest file, check it is
//! for this model and placement, map the slab ([`ImportedSlab`]), and run the
//! family's `check_weight_meta`; the result is a
//! [`WeightLookup`](crate::weights::WeightLookup) the family builds its model
//! over.
//!
//! Only metadata goes through the files; the weights stay where the daemon
//! put them, and every process addresses the same device memory.

mod import;
mod manifest;
mod slab;

pub use import::ImportedSlab;
pub use manifest::{Manifest, ManifestEntry};
pub use slab::WeightSlab;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use hal_api::backend::{DeviceContext, KernelBackend};
use hal_api::device::DeviceId;
use hal_api::Registry;

use crate::models::{family_from_file, ModelFamily};
use crate::nn::ParallelSpec;
use crate::weights::components::Placement;
use crate::weights::{Checkpoint, WeightError, WeightResult};

/// What `velos-weightd` is asked to do.
#[derive(Debug, Clone)]
pub struct DaemonConfig {
    /// The model directory: `config.json` and the safetensors.
    pub model_dir: PathBuf,
    /// How the model is split; one slab per rank.
    pub spec: ParallelSpec,
    /// Where the manifest files go — on Linux, a directory under `/dev/shm`.
    pub out_dir: PathBuf,
}

impl DaemonConfig {
    /// From the command line:
    /// `velos-weightd <model_dir> [--tp N] [--ep N] --out <dir>`.
    pub fn from_args(args: impl Iterator<Item = String>) -> WeightResult<Self> {
        let (mut model_dir, mut out_dir, mut tp, mut ep) = (None, None, 1u32, 1u32);
        let mut args = args.peekable();
        while let Some(arg) = args.next() {
            let mut value = |flag: &str| args.next().ok_or_else(|| WeightError(format!("{flag} needs a value")));
            match arg.as_str() {
                "--tp" => tp = parse_u32(&value("--tp")?, "--tp")?,
                "--ep" => ep = parse_u32(&value("--ep")?, "--ep")?,
                "--out" => out_dir = Some(PathBuf::from(value("--out")?)),
                other if other.starts_with("--") => return Err(WeightError(format!("unknown flag `{other}`"))),
                _ if model_dir.is_none() => model_dir = Some(PathBuf::from(arg)),
                _ => return Err(WeightError(format!("unexpected argument `{arg}`"))),
            }
        }
        let model_dir = model_dir.ok_or_else(|| WeightError("missing <model_dir>".into()))?;
        let out_dir = out_dir.ok_or_else(|| WeightError("missing --out <dir>".into()))?;
        if tp == 0 || ep == 0 {
            return Err(WeightError("--tp and --ep must be >= 1".into()));
        }
        Ok(Self { model_dir, spec: ParallelSpec { tp, ep }, out_dir })
    }
}

fn parse_u32(s: &str, flag: &str) -> WeightResult<u32> {
    s.parse().map_err(|_| WeightError(format!("{flag} expects a number, got `{s}`")))
}

/// The daemon's whole life: load every rank in parallel, publish each
/// manifest as its rank finishes, then hold the slabs until killed. Removes
/// stale manifests in `out_dir` before loading. Returns only on error.
pub fn run(cfg: &DaemonConfig) -> WeightResult<()> {
    crate::register();
    let backend = Registry::global().select_best().map_err(|e| WeightError(format!("no backend: {e:?}")))?;
    let family = family_from_file(&cfg.model_dir.join("config.json")).map_err(|e| WeightError(e.0))?;
    let ckpt = Checkpoint::open(&cfg.model_dir)?;
    std::fs::create_dir_all(&cfg.out_dir).map_err(|e| WeightError(format!("{}: {e}", cfg.out_dir.display())))?;

    let ranks = placements(cfg.spec);
    tracing::info!(
        backend = backend.name(),
        model_type = family.model_type(),
        tp = cfg.spec.tp,
        ep = cfg.spec.ep,
        ranks = ranks.len(),
        model_dir = %cfg.model_dir.display(),
        out_dir = %cfg.out_dir.display(),
        "loading weights",
    );
    // A stale manifest from a previous run must not look current.
    for at in &ranks {
        let _ = std::fs::remove_file(Manifest::path(&cfg.out_dir, at));
    }

    // One thread per rank: open its device, load, publish. Hold the loaded
    // slabs alive for the rest of the process.
    let _loaded: Vec<LoadedRank> = std::thread::scope(|scope| -> WeightResult<Vec<LoadedRank>> {
        let mut handles = Vec::new();
        for at in ranks {
            let backend = backend.clone();
            let family = &*family;
            let ckpt = &ckpt;
            let out_dir = cfg.out_dir.as_path();
            handles.push(scope.spawn(move || -> WeightResult<LoadedRank> {
                let device = device_for(&*backend, &at)?;
                let ctx = backend.open(device).map_err(|e| WeightError(format!("open device: {e:?}")))?;
                let rank = load_rank(ctx, family, ckpt, at)?;
                rank.publish(out_dir)?;
                tracing::info!(?at, slab_bytes = rank.manifest().slab_bytes, "rank loaded and published");
                Ok(rank)
            }));
        }
        let mut loaded = Vec::with_capacity(handles.len());
        for h in handles {
            loaded.push(h.join().map_err(|_| WeightError("a rank thread panicked".into()))??);
        }
        Ok(loaded)
    })?;

    tracing::info!(ranks = _loaded.len(), "all ranks resident; holding until killed");
    loop {
        std::thread::park();
    }
}

/// Every rank of `spec`, in rank order (`ep_rank` major, `tp_rank` minor).
/// Rank `i` lives on device `i % devices`, in the daemon and the engine
/// alike.
pub fn placements(spec: ParallelSpec) -> Vec<Placement> {
    let mut v = Vec::with_capacity((spec.tp * spec.ep) as usize);
    for ep_rank in 0..spec.ep as usize {
        for tp_rank in 0..spec.tp as usize {
            v.push(Placement { spec, tp_rank, ep_rank });
        }
    }
    v
}

/// A rank's linear index: `ep_rank` major, `tp_rank` minor.
fn rank_index(at: &Placement) -> usize {
    at.ep_rank * at.spec.tp as usize + at.tp_rank
}

/// One rank's weights, loaded and exported. Owns the slab: dropping it
/// frees the device memory, so it must outlive every engine mapping.
pub struct LoadedRank {
    /// Held only to keep the device memory alive (and freed on drop); the
    /// engine addresses it through the exported handle, not this field.
    #[allow(dead_code)]
    slab: WeightSlab,
    manifest: Manifest,
}

/// Loads `at`'s share of `family`'s weights from `ckpt` onto `ctx`'s device
/// and exports the slab. What each of [`run`]'s rank threads does.
pub fn load_rank(ctx: Arc<dyn DeviceContext>, family: &dyn ModelFamily, ckpt: &Checkpoint, at: Placement) -> WeightResult<LoadedRank> {
    let meta = family.get_weights_meta(&at)?;
    tracing::debug!(?at, tensors = meta.len(), "loading rank weights");
    let mut slab = WeightSlab::allocate_for_weights(ctx, &meta)?;
    family.load_weights(ckpt, &at, &mut slab)?;
    LoadedRank::export(slab, family.model_type(), at)
}

impl LoadedRank {
    /// Exports an already-filled `slab` and describes it. [`load_rank`] ends
    /// with this; tests call it on a slab they filled themselves. Finishes
    /// loading, freeing the load-phase buffers.
    pub fn export(mut slab: WeightSlab, model_type: &str, at: Placement) -> WeightResult<Self> {
        let manifest = Manifest {
            model_type: model_type.to_string(),
            at,
            device: slab.resident_device(),
            daemon_pid: Manifest::current_pid(),
            slab_bytes: slab.slab_bytes(),
            ipc_handle: slab.export_ipc_handle()?,
            tensors: slab.resident_entries().to_vec(),
        };
        slab.finish_loading();
        Ok(Self { slab, manifest })
    }

    pub fn manifest(&self) -> &Manifest {
        &self.manifest
    }

    /// Writes the manifest into `dir` (a temporary file, then a rename, so a
    /// reader sees it whole or not at all).
    pub fn publish(&self, dir: &Path) -> WeightResult<()> {
        self.manifest.write(dir)
    }
}

/// The engine's side: maps `at`'s weights published in `dir` onto `ctx`'s
/// device, after checking the manifest is for `family` at `at` and that the
/// resident tensors are exactly the family's weights-meta (`check_weight_meta`).
pub fn attach(ctx: Arc<dyn DeviceContext>, family: &dyn ModelFamily, at: Placement, dir: &Path) -> WeightResult<ImportedSlab> {
    let manifest = Manifest::read(dir, &at)?;
    manifest.check(family.model_type(), &at, ctx.device())?;
    let slab = ImportedSlab::open(ctx, &manifest)?;
    family.check_weight_meta(&at, &slab)?;
    tracing::info!(?at, slab_bytes = manifest.slab_bytes, "attached rank weights");
    Ok(slab)
}

/// The device a rank lives on: [`placements`]' index modulo the backend's
/// devices.
pub fn device_for(backend: &dyn KernelBackend, at: &Placement) -> WeightResult<DeviceId> {
    let devices = backend.devices().map_err(|e| WeightError(format!("enumerate devices: {e:?}")))?;
    if devices.is_empty() {
        return Err(WeightError("backend exposes no device".into()));
    }
    Ok(devices[rank_index(at) % devices.len()])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn placements_are_in_ep_major_tp_minor_order() {
        let p = placements(ParallelSpec { tp: 2, ep: 2 });
        let idx: Vec<_> = p.iter().map(|a| (a.ep_rank, a.tp_rank)).collect();
        assert_eq!(idx, [(0, 0), (0, 1), (1, 0), (1, 1)]);
        for (i, at) in p.iter().enumerate() {
            assert_eq!(rank_index(at), i);
        }
    }

    #[test]
    fn from_args_parses_a_full_command_line() {
        let cfg = DaemonConfig::from_args(["model", "--tp", "2", "--out", "/tmp/w"].into_iter().map(String::from)).unwrap();
        assert_eq!(cfg.model_dir, PathBuf::from("model"));
        assert_eq!((cfg.spec.tp, cfg.spec.ep), (2, 1));
        assert_eq!(cfg.out_dir, PathBuf::from("/tmp/w"));
    }

    #[test]
    fn from_args_rejects_missing_pieces() {
        assert!(DaemonConfig::from_args(["--out", "/tmp/w"].into_iter().map(String::from)).is_err());
        assert!(DaemonConfig::from_args(["model"].into_iter().map(String::from)).is_err());
        assert!(DaemonConfig::from_args(["model", "--tp", "x", "--out", "d"].into_iter().map(String::from)).is_err());
    }
}

