//! [`ImportedSlab`]: an engine's mapping of a slab the daemon owns, looked up
//! by the names in its manifest.

use std::collections::HashMap;
use std::sync::Arc;

use hal_api::backend::DeviceContext;
use hal_api::memory::ImportedMemory;
use hal_api::tensor::TensorRef;

use super::manifest::Manifest;
use crate::weights::{TensorMeta, WeightLookup, WeightResult};

/// Another process's slab, mapped into this one.
pub struct ImportedSlab {
    ctx: Arc<dyn DeviceContext>,
    mapping: ImportedMemory,
    size: usize,
    /// Resident name → (meta, byte offset).
    tensors: HashMap<String, (TensorMeta, usize)>,
}

impl ImportedSlab {
    /// Maps the slab `manifest` describes on `ctx`'s device. Refuses a
    /// backend without IPC memory, a device other than the manifest's, and
    /// entries that run past `slab_bytes`. Does not check the layout against
    /// a model — [`attach`](super::attach) does.
    pub fn open(ctx: Arc<dyn DeviceContext>, manifest: &Manifest) -> WeightResult<Self> {
        todo!()
    }
}

/// Device views into the mapping, by resident name.
impl WeightLookup for ImportedSlab {
    fn tensor(&self, name: &str) -> WeightResult<TensorRef<'_>> {
        todo!()
    }
}

/// Unmaps (after the stream is idle); the daemon's memory stays.
impl Drop for ImportedSlab {
    fn drop(&mut self) {
        todo!()
    }
}
