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

// Interface stage: the bodies are `todo!()`, so fields and parameters are not
// read yet. Remove with the implementation.
#![allow(dead_code, unused_variables)]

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

use crate::models::ModelFamily;
use crate::nn::ParallelSpec;
use crate::weights::components::Placement;
use crate::weights::{Checkpoint, WeightResult};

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
        todo!()
    }
}

/// The daemon's whole life: load every rank in parallel, publish each
/// manifest as its rank finishes, then hold the slabs until killed. Removes
/// stale manifests in `out_dir` before loading. Returns only on error.
pub fn run(cfg: &DaemonConfig) -> WeightResult<()> {
    todo!()
}

/// Every rank of `spec`, in rank order (`ep_rank` major, `tp_rank` minor).
/// Rank `i` lives on device `i % devices`, in the daemon and the engine
/// alike.
pub fn placements(spec: ParallelSpec) -> Vec<Placement> {
    todo!()
}

/// One rank's weights, loaded and exported. Owns the slab: dropping it
/// frees the device memory, so it must outlive every engine mapping.
pub struct LoadedRank {
    slab: WeightSlab,
    manifest: Manifest,
}

/// Loads `at`'s share of `family`'s weights from `ckpt` onto `ctx`'s device
/// and exports the slab. What each of [`run`]'s rank threads does.
pub fn load_rank(ctx: Arc<dyn DeviceContext>, family: &dyn ModelFamily, ckpt: &Checkpoint, at: Placement) -> WeightResult<LoadedRank> {
    todo!()
}

impl LoadedRank {
    /// Exports an already-filled `slab` and describes it. [`load_rank`] ends
    /// with this; tests call it on a slab they filled themselves.
    pub fn export(slab: WeightSlab, model_type: &str, at: Placement) -> WeightResult<Self> {
        todo!()
    }

    pub fn manifest(&self) -> &Manifest {
        &self.manifest
    }

    /// Writes the manifest into `dir` (a temporary file, then a rename, so a
    /// reader sees it whole or not at all).
    pub fn publish(&self, dir: &Path) -> WeightResult<()> {
        todo!()
    }
}

/// The engine's side: maps `at`'s weights published in `dir` onto `ctx`'s
/// device, after checking the manifest is for `family` at `at` and that the
/// resident tensors are exactly the family's layout (`check_weight_meta`).
pub fn attach(ctx: Arc<dyn DeviceContext>, family: &dyn ModelFamily, at: Placement, dir: &Path) -> WeightResult<ImportedSlab> {
    todo!()
}

/// The device a rank lives on: [`placements`]' index modulo the backend's
/// devices.
pub fn device_for(backend: &dyn KernelBackend, at: &Placement) -> WeightResult<DeviceId> {
    todo!()
}
