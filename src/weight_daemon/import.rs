//! [`ImportedSlab`]: an engine's mapping of a slab the daemon owns, looked up
//! by the names in its manifest.

use std::collections::HashMap;
use std::sync::Arc;

use hal_api::backend::DeviceContext;
use hal_api::memory::ImportedMemory;
use hal_api::tensor::{DevicePtr, TensorRef};

use super::manifest::{Manifest, ManifestEntry};
use super::slab::device_tensor_ref;
use crate::weights::{WeightError, WeightLookup, WeightResult};

/// Another process's slab, mapped into this one.
pub struct ImportedSlab {
    ctx: Arc<dyn DeviceContext>,
    mapping: ImportedMemory,
    size: usize,
    /// Resident name → entry (meta + byte offset).
    tensors: HashMap<String, ManifestEntry>,
}

impl ImportedSlab {
    /// Maps the slab `manifest` describes on `ctx`'s device. Refuses a
    /// backend without IPC memory, a device other than the manifest's, and
    /// entries that run past `slab_bytes`. Does not check the weights against
    /// a model — [`attach`](super::attach) does.
    pub fn open(ctx: Arc<dyn DeviceContext>, manifest: &Manifest) -> WeightResult<Self> {
        if ctx.device() != manifest.device {
            return Err(WeightError(format!("manifest is for device {:?}, this engine is on {:?}", manifest.device, ctx.device())));
        }
        let ipc = ctx.ipc_memory().ok_or_else(|| WeightError("backend has no IPC memory".into()))?;

        let mut tensors = HashMap::with_capacity(manifest.tensors.len());
        for e in &manifest.tensors {
            let end = e.offset + e.meta.nbytes();
            if end > manifest.slab_bytes {
                return Err(WeightError(format!("`{}` ends at {end}, past the {}-byte slab", e.meta.name, manifest.slab_bytes)));
            }
            if tensors.insert(e.meta.name.clone(), e.clone()).is_some() {
                return Err(WeightError(format!("`{}` listed twice in the manifest", e.meta.name)));
            }
        }

        // SAFETY: `handle` comes from the daemon's `export` on this same device
        // (checked above), and the daemon keeps the allocation alive — the
        // manifest's `check` confirmed its process is still running.
        let mapping = unsafe { ipc.import(&manifest.ipc_handle) }.map_err(|e| WeightError(format!("import slab: {e:?}")))?;
        Ok(Self { ctx, mapping, size: manifest.slab_bytes, tensors })
    }
}

/// Device views into the mapping, by resident name.
impl WeightLookup for ImportedSlab {
    fn lookup_tensor(&self, name: &str) -> WeightResult<TensorRef<'_>> {
        let e = self.tensors.get(name).ok_or_else(|| WeightError(format!("no resident tensor `{name}`")))?;
        // Cross-process addresses differ, so address by this process's mapping
        // base plus the manifest's offset — never the exporter's pointer.
        let ptr = DevicePtr { base: self.mapping.ptr.base, byte_offset: self.mapping.ptr.byte_offset + e.offset };
        Ok(device_tensor_ref(e, ptr, self.mapping.device))
    }
}

/// Unmaps (after the stream is idle); the daemon's memory stays.
impl Drop for ImportedSlab {
    fn drop(&mut self) {
        let _ = self.size; // recorded for bounds checks at open time
        // Let any in-flight work finish before the mapping goes away.
        let _ = self.ctx.default_stream().synchronize();
        if let Some(ipc) = self.ctx.ipc_memory() {
            // SAFETY: `mapping` came from this instance's `import`, is closed
            // once, and the stream was synchronized just above.
            let _ = unsafe { ipc.close(self.mapping) };
        }
    }
}
