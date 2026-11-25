//! [`WeightSlab`]: the daemon's per-rank device memory — one allocation sized
//! from the rank's weight metadata, filled tensor by tensor.
//!
//! A component writes a whole (transformed) tensor into a pageable scratch
//! buffer, which is then copied to the device a fixed-size chunk at a time
//! through a small pinned bounce buffer — so the pinned footprint is one chunk,
//! not the largest tensor. Both buffers are transient: [`finish_loading`](WeightSlab::finish_loading)
//! frees them once loading is done, leaving only the resident slab.

use std::collections::HashMap;
use std::marker::PhantomData;
use std::sync::Arc;

use hal_api::backend::DeviceContext;
use hal_api::device::DeviceId;
use hal_api::memory::{Allocation, IpcMemHandle, MemoryKind};
use hal_api::shape::{Layout, Shape, MAX_RANK};
use hal_api::stream::Stream;
use hal_api::tensor::{DevicePtr, TensorDesc, TensorRef};

use super::manifest::ManifestEntry;
use crate::weights::{TensorMeta, WeightError, WeightLookup, WeightResult, WeightStore};

/// One rank's weights on its device: the slab, and where each tensor went.
pub struct WeightSlab {
    ctx: Arc<dyn DeviceContext>,
    stream: Arc<dyn Stream>,
    mem: Allocation,
    /// The transfer buffers, present only while loading; [`finish_loading`](Self::finish_loading)
    /// drops them.
    staging: Option<Staging>,
    /// Bytes handed out so far.
    used: usize,
    /// What [`store_tensor`](WeightStore::store_tensor) stored, in order.
    entries: Vec<ManifestEntry>,
    /// Resident name → index into `entries`, for lookup.
    index: HashMap<String, usize>,
}

/// Scratch for the load phase, freed by [`WeightSlab::finish_loading`].
struct Staging {
    /// Pageable buffer a component writes a whole tensor into (reused, grown
    /// to the largest tensor seen).
    scratch: Vec<u8>,
    /// Pinned bounce buffer the H2D copy reads from, one chunk at a time.
    bounce: Allocation,
}

impl WeightSlab {
    /// Every tensor starts on this boundary.
    pub const ALIGN: usize = 256;
    /// H2D transfer granularity, and the pinned bounce buffer's size.
    const CHUNK: usize = 16 << 20;
    /// The slab's size is rounded up to this, the device page. A process that maps
    /// the slab through CUDA IPC gets small GPU pages when the exported size is not
    /// a whole number of 2 MiB pages, and the TLB then misses on most weight reads
    /// of a decode step (about 20% slower decode on an H20).
    pub const PAGE: usize = 2 << 20;

    /// Allocates a slab that holds `weight_meta` — this rank's resident tensors,
    /// each on [`ALIGN`](Self::ALIGN) — on `ctx`'s device, rounded up to a whole
    /// number of [`PAGE`](Self::PAGE)s, plus the transient load-phase buffers.
    pub fn allocate_for_weights(ctx: Arc<dyn DeviceContext>, weight_meta: &[TensorMeta]) -> WeightResult<Self> {
        let size: usize = weight_meta.iter().map(|m| align_up(m.nbytes())).sum();
        let alloc = ctx.allocator();
        let mem = alloc
            .allocate(size.max(1).next_multiple_of(Self::PAGE), Self::ALIGN, MemoryKind::Device)
            .map_err(|e| WeightError(format!("slab: {e:?}")))?;
        let bounce = alloc.allocate(Self::CHUNK, 64, MemoryKind::HostPinned).map_err(|e| WeightError(format!("bounce: {e:?}")))?;
        let stream = ctx.default_stream().clone();
        let staging = Some(Staging { scratch: Vec::new(), bounce });
        Ok(Self { ctx, stream, mem, staging, used: 0, entries: Vec::with_capacity(weight_meta.len()), index: HashMap::new() })
    }

    /// The device the slab lives on.
    pub fn resident_device(&self) -> DeviceId {
        self.mem.device
    }

    /// The slab's size in bytes.
    pub fn slab_bytes(&self) -> usize {
        self.mem.size
    }

    /// What has been stored, in order.
    pub fn resident_entries(&self) -> &[ManifestEntry] {
        &self.entries
    }

    /// The handle another process maps the slab with.
    pub fn export_ipc_handle(&self) -> WeightResult<IpcMemHandle> {
        let ipc = self.ctx.ipc_memory().ok_or_else(|| WeightError("backend has no IPC memory".into()))?;
        ipc.export(&self.mem).map_err(|e| WeightError(format!("export slab: {e:?}")))
    }

    /// Frees the load-phase buffers (scratch + pinned bounce). After this the
    /// slab is read-only — [`store_tensor`](WeightStore::store_tensor) fails — and only the
    /// resident device memory remains, until the slab is dropped.
    pub fn finish_loading(&mut self) {
        if let Some(s) = self.staging.take() {
            // SAFETY: `bounce` was allocated by this allocator and nothing
            // borrows it now; `scratch` (a `Vec`) drops here.
            unsafe {
                let _ = self.ctx.allocator().deallocate(s.bounce);
            }
        }
    }

    /// Reads `n` bytes at `offset` back to the host (for checks). Uses a
    /// throwaway pinned buffer, so it works before or after [`finish_loading`](Self::finish_loading).
    pub fn read_back_to_host(&self, offset: usize, n: usize) -> WeightResult<Vec<u8>> {
        let alloc = self.ctx.allocator();
        let tmp = alloc.allocate(n.max(1), 64, MemoryKind::HostPinned).map_err(|e| WeightError(format!("read back: {e:?}")))?;
        self.stream.copy_d2h(tmp.ptr, self.device_ptr_at(offset), n).map_err(|e| WeightError(format!("read back: {e:?}")))?;
        self.stream.synchronize().map_err(|e| WeightError(format!("read back: {e:?}")))?;
        // SAFETY: pinned memory is host-addressable and holds `n` bytes.
        let out = unsafe { std::slice::from_raw_parts(tmp.ptr.base as *const u8, n).to_vec() };
        // SAFETY: allocated just above by this allocator; the copy has finished.
        unsafe {
            let _ = alloc.deallocate(tmp);
        }
        Ok(out)
    }

    fn device_ptr_at(&self, offset: usize) -> DevicePtr {
        DevicePtr { base: self.mem.ptr.base, byte_offset: self.mem.ptr.byte_offset + offset }
    }
}

/// Rounds `n` up to [`WeightSlab::ALIGN`].
fn align_up(n: usize) -> usize {
    n.next_multiple_of(WeightSlab::ALIGN)
}

/// Fill the scratch with the whole tensor, then copy it to the device in
/// chunks through the pinned bounce buffer.
impl WeightStore for WeightSlab {
    fn store_tensor(&mut self, meta: TensorMeta, fill: &mut dyn FnMut(&mut [u8])) -> WeightResult<()> {
        let n = meta.nbytes();
        if self.used + n > self.mem.size {
            return Err(WeightError(format!("`{}` does not fit the slab", meta.name)));
        }
        if self.index.contains_key(&meta.name) {
            return Err(WeightError(format!("`{}` stored twice", meta.name)));
        }

        // The component writes the whole (transformed) tensor into scratch.
        {
            let staging = self.staging.as_mut().ok_or_else(|| WeightError("slab is sealed".into()))?;
            if staging.scratch.len() < n {
                staging.scratch.resize(n, 0);
            }
            fill(&mut staging.scratch[..n]);
        }

        // Copy scratch -> device, one pinned chunk at a time. Each chunk is
        // synced before the next reuses the bounce buffer.
        {
            let staging = self.staging.as_ref().unwrap();
            let mut off = 0;
            while off < n {
                let len = (n - off).min(Self::CHUNK);
                // SAFETY: `bounce` is host-addressable pinned memory of CHUNK bytes.
                let host = unsafe { std::slice::from_raw_parts_mut(staging.bounce.ptr.base as *mut u8, len) };
                host.copy_from_slice(&staging.scratch[off..off + len]);
                let dst = DevicePtr { base: self.mem.ptr.base, byte_offset: self.mem.ptr.byte_offset + self.used + off };
                self.stream.copy_h2d(dst, staging.bounce.ptr, len).map_err(|e| WeightError(format!("{}: {e:?}", meta.name)))?;
                self.stream.synchronize().map_err(|e| WeightError(format!("{}: {e:?}", meta.name)))?;
                off += len;
            }
        }

        self.index.insert(meta.name.clone(), self.entries.len());
        self.entries.push(ManifestEntry { meta, offset: self.used });
        self.used += align_up(n);
        Ok(())
    }
}

/// The daemon's own view, by name — so a test can run the model in-process
/// over the slab it loaded.
impl WeightLookup for WeightSlab {
    fn lookup_tensor(&self, name: &str) -> WeightResult<TensorRef<'_>> {
        let i = *self.index.get(name).ok_or_else(|| WeightError(format!("no resident tensor `{name}`")))?;
        let e = &self.entries[i];
        Ok(device_tensor_ref(e, self.device_ptr_at(e.offset), self.mem.device))
    }
}

/// Frees the slab, and the load buffers if [`finish_loading`](WeightSlab::finish_loading) has not
/// run.
impl Drop for WeightSlab {
    fn drop(&mut self) {
        let alloc = self.ctx.allocator();
        // SAFETY: all allocated by this allocator; nothing borrows them past
        // `self` (every engine import must be closed first).
        unsafe {
            if let Some(s) = self.staging.take() {
                let _ = alloc.deallocate(s.bounce);
            }
            let _ = alloc.deallocate(self.mem);
        }
    }
}

/// A `TensorRef` for `entry` at `ptr` on `device` — shared by the daemon's and
/// the engine's lookups.
pub(super) fn device_tensor_ref<'a>(entry: &ManifestEntry, ptr: DevicePtr, device: DeviceId) -> TensorRef<'a> {
    let mut shape = Shape { rank: entry.meta.shape.len() as u8, dims: [0; MAX_RANK] };
    shape.dims[..entry.meta.shape.len()].copy_from_slice(&entry.meta.shape);
    TensorRef {
        ptr,
        desc: TensorDesc { dtype: entry.meta.dtype, shape, layout: Layout::Contiguous },
        device,
        lifetime: PhantomData,
    }
}

#[cfg(test)]
mod tests {
    use hal_api::Registry;
    use hal_api::dtype::DType;

    use super::*;

    fn meta(name: &str, dtype: DType, shape: &[usize]) -> TensorMeta {
        TensorMeta { name: name.into(), dtype, shape: shape.to_vec() }
    }

    /// A process that opens the slab through IPC maps it with small GPU pages unless
    /// its size is a whole number of device pages, so the allocation is rounded up
    /// whatever the layout adds up to, and not past the next page.
    #[test]
    fn slab_is_a_whole_number_of_device_pages() {
        crate::register();
        let Ok(backend) = Registry::global().select_best() else { return };
        let Some(&device) = backend.devices().unwrap_or_default().first() else { return };
        let ctx = backend.open(device).unwrap();
        let page = WeightSlab::PAGE;
        // Each layout with the bytes it packs to (every tensor on `ALIGN`).
        let cases = [
            (vec![meta("a", DType::Bf16, &[3])], 256),
            (vec![meta("a", DType::Bf16, &[3]), meta("b", DType::F32, &[1001])], 256 + 4096),
            (vec![meta("a", DType::Bf16, &[page / 2])], page),
            (vec![meta("a", DType::Bf16, &[page / 2 + 1])], page + 256),
        ];
        for (layout, packed) in cases {
            let mut slab = WeightSlab::allocate_for_weights(ctx.clone(), &layout).unwrap();
            slab.finish_loading();
            assert_eq!(slab.slab_bytes(), packed.next_multiple_of(page), "a layout packing to {packed} bytes");
            assert_eq!(slab.slab_bytes() % page, 0);
        }
    }
}
