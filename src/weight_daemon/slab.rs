//! [`WeightSlab`]: the daemon's per-rank device memory — one allocation sized
//! from the rank's weight metadata, filled tensor by tensor through pinned
//! staging.

use std::sync::Arc;

use hal_api::backend::DeviceContext;
use hal_api::memory::{Allocation, IpcMemHandle};
use hal_api::stream::Stream;
use hal_api::tensor::TensorRef;

use super::manifest::ManifestEntry;
use crate::weights::{TensorMeta, WeightLookup, WeightResult, WeightStore};

/// One rank's weights on its device: the slab, and where each tensor went.
pub struct WeightSlab {
    ctx: Arc<dyn DeviceContext>,
    stream: Arc<dyn Stream>,
    mem: Allocation,
    /// Pinned host buffer every tensor is staged through (the largest one's
    /// size).
    staging: Allocation,
    /// Bytes handed out so far.
    used: usize,
    /// What [`put`](WeightStore::put) stored, in order.
    entries: Vec<ManifestEntry>,
}

impl WeightSlab {
    /// Every tensor starts on this boundary.
    pub const ALIGN: usize = 256;

    /// Allocates a slab that holds exactly `weight_meta` — this rank's
    /// resident tensors, each on [`ALIGN`](Self::ALIGN) — on `ctx`'s device.
    pub fn allocate(ctx: Arc<dyn DeviceContext>, weight_meta: &[TensorMeta]) -> WeightResult<Self> {
        todo!()
    }

    /// The slab's size in bytes.
    pub fn size(&self) -> usize {
        todo!()
    }

    /// What has been stored, in order.
    pub fn entries(&self) -> &[ManifestEntry] {
        &self.entries
    }

    /// The handle another process maps the slab with.
    pub fn export(&self) -> WeightResult<IpcMemHandle> {
        todo!()
    }

    /// Reads `n` bytes at `offset` back to the host (for checks).
    pub fn read_back(&self, offset: usize, n: usize) -> WeightResult<Vec<u8>> {
        todo!()
    }
}

/// Stage into pinned memory, copy to the next aligned offset, record it.
impl WeightStore for WeightSlab {
    fn put(&mut self, meta: TensorMeta, fill: &mut dyn FnMut(&mut [u8])) -> WeightResult<()> {
        todo!()
    }
}

/// The daemon's own view, by name — so a test can run the model in-process
/// over the slab it loaded.
impl WeightLookup for WeightSlab {
    fn tensor(&self, name: &str) -> WeightResult<TensorRef<'_>> {
        todo!()
    }
}

/// Frees the slab and the staging buffer.
impl Drop for WeightSlab {
    fn drop(&mut self) {
        todo!()
    }
}
