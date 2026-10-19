//! Shared by the integration tests: a device slab standing in for the weight
//! daemon's, random resident weights for when no checkpoint is downloaded,
//! and host <-> device helpers. Public crate API only.

#![allow(dead_code)]

use std::collections::HashMap;
use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use hal_api::backend::DeviceContext;
use hal_api::dtype::DType;
use hal_api::memory::{Allocation, MemoryKind};
use hal_api::shape::{Layout, Shape, MAX_RANK};
use hal_api::stream::Stream;
use hal_api::tensor::{DevicePtr, TensorDesc, TensorRef};

use velos_infer::weights::{TensorMeta, WeightError, WeightLookup, WeightResult, WeightStore};

/// The downloaded first four layers of Qwen3.6-35B-A3B-FP8 (git-ignored).
pub fn real_checkpoint_dir() -> Option<PathBuf> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join(".weight/qwen3.6-4layers");
    dir.exists().then_some(dir)
}

/// Every resident tensor starts on this boundary in the slab.
const ALIGN: usize = 256;

pub fn aligned(n: usize) -> usize {
    n.next_multiple_of(ALIGN)
}

/// One rank's weights on the device: a single slab, and where in it each
/// resident tensor lives — what the daemon would export and describe in its
/// manifest.
pub struct Slab {
    ctx: Arc<dyn DeviceContext>,
    stream: Arc<dyn Stream>,
    mem: Allocation,
    /// Pinned host buffer every tensor is staged through.
    staging: Allocation,
    pub used: usize,
    /// Resident name -> (meta, byte offset in `mem`).
    pub manifest: HashMap<String, (TensorMeta, usize)>,
}

impl Slab {
    /// A slab sized for `layout`.
    pub fn for_layout(ctx: Arc<dyn DeviceContext>, layout: &[TensorMeta]) -> Self {
        let size = layout.iter().map(|m| aligned(m.nbytes())).sum::<usize>();
        let largest = layout.iter().map(TensorMeta::nbytes).max().unwrap_or(1);
        let alloc = ctx.allocator();
        let mem = alloc.allocate(size.max(1), ALIGN, MemoryKind::Device).unwrap();
        let staging = alloc.allocate(largest.max(1), 64, MemoryKind::HostPinned).unwrap();
        let stream = ctx.default_stream().clone();
        Self { ctx, stream, mem, staging, used: 0, manifest: HashMap::new() }
    }

    fn at(&self, offset: usize) -> DevicePtr {
        DevicePtr { base: self.mem.ptr.base, byte_offset: self.mem.ptr.byte_offset + offset }
    }

    /// Reads `n` bytes at `offset` back to the host.
    pub fn read_back(&self, offset: usize, n: usize) -> Vec<u8> {
        self.stream.copy_d2h(self.staging.ptr, self.at(offset), n).unwrap();
        self.stream.synchronize().unwrap();
        // SAFETY: pinned memory is host-addressable; `staging` holds >= `n` bytes.
        unsafe { std::slice::from_raw_parts(self.staging.ptr.base as *const u8, n).to_vec() }
    }
}

impl Drop for Slab {
    fn drop(&mut self) {
        let alloc = self.ctx.allocator();
        // SAFETY: both were allocated by this allocator, and nothing borrows them past `self`.
        unsafe {
            alloc.deallocate(self.mem).unwrap();
            alloc.deallocate(self.staging).unwrap();
        }
    }
}

/// The daemon side: each tensor is written straight into pinned staging, then
/// copied to its place in the slab.
impl WeightStore for Slab {
    fn store_tensor(&mut self, meta: TensorMeta, fill: &mut dyn FnMut(&mut [u8])) -> WeightResult<()> {
        let n = meta.nbytes();
        if self.used + n > self.mem.size {
            return Err(WeightError(format!("`{}` does not fit the slab", meta.name)));
        }
        // SAFETY: pinned memory is host-addressable; `staging` holds the largest tensor.
        let host = unsafe { std::slice::from_raw_parts_mut(self.staging.ptr.base as *mut u8, n) };
        fill(host);
        self.stream.copy_h2d(self.at(self.used), self.staging.ptr, n).map_err(|e| WeightError(e.to_string()))?;
        self.stream.synchronize().map_err(|e| WeightError(e.to_string()))?;
        self.manifest.insert(meta.name.clone(), (meta, self.used));
        self.used += aligned(n);
        Ok(())
    }
}

/// The engine side: device views into the slab, by resident name.
impl WeightLookup for Slab {
    fn lookup_tensor(&self, name: &str) -> WeightResult<TensorRef<'_>> {
        let (meta, offset) = self.manifest.get(name).ok_or_else(|| WeightError(format!("no resident tensor `{name}`")))?;
        let mut shape = Shape { rank: meta.shape.len() as u8, dims: [0; MAX_RANK] };
        shape.dims[..meta.shape.len()].copy_from_slice(&meta.shape);
        Ok(TensorRef {
            ptr: self.at(*offset),
            desc: TensorDesc { dtype: meta.dtype, shape, layout: Layout::Contiguous },
            device: self.mem.device,
            lifetime: PhantomData,
        })
    }
}

// ---- random weights ---------------------------------------------------------

/// A small deterministic generator (xorshift64*), so a failing run repeats.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    /// Uniform in `[lo, hi)`.
    pub fn uniform(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * ((self.next_u64() >> 40) as f32 / (1u64 << 24) as f32)
    }
}

/// Stands in for the checkpoint: every tensor of `layout` stored with random,
/// finite values of its dtype — BF16 in `[-0.5, 0.5)`, F32 (block scales and
/// the like) in `[0.001, 0.01)`, FP8 E4M3 with magnitudes below 2.
pub fn store_random(layout: &[TensorMeta], out: &mut dyn WeightStore, seed: u64) -> WeightResult<()> {
    let mut rng = Rng::new(seed);
    for meta in layout {
        let dtype = meta.dtype;
        out.store_tensor(meta.clone(), &mut |dst| match dtype {
            DType::Bf16 => {
                for b in dst.chunks_exact_mut(2) {
                    b.copy_from_slice(&bf16(rng.uniform(-0.5, 0.5)));
                }
            }
            DType::F32 => {
                for b in dst.chunks_exact_mut(4) {
                    b.copy_from_slice(&rng.uniform(0.001, 0.01).to_le_bytes());
                }
            }
            // Sign, 4 exponent bits, 3 mantissa bits: capping the exponent's
            // top bit keeps clear of NaN (S.1111.111) and of large values.
            DType::F8E4M3 => dst.iter_mut().for_each(|b| *b = (rng.next_u64() as u8) & 0b1011_1111),
            other => panic!("no random fill for {other:?} (`{}`)", meta.name),
        })?;
    }
    Ok(())
}

// ---- host <-> device --------------------------------------------------------

/// `x` as BF16 (truncated), little-endian.
pub fn bf16(x: f32) -> [u8; 2] {
    let b = x.to_bits().to_le_bytes();
    [b[2], b[3]]
}

/// Copies `bytes` to `dst` through pinned staging.
pub fn upload(ctx: &Arc<dyn DeviceContext>, stream: &dyn Stream, dst: DevicePtr, bytes: &[u8]) {
    let alloc = ctx.allocator();
    let staging = alloc.allocate(bytes.len().max(1), 64, MemoryKind::HostPinned).unwrap();
    // SAFETY: pinned memory is host-addressable and holds `bytes.len()` bytes.
    unsafe { std::slice::from_raw_parts_mut(staging.ptr.base as *mut u8, bytes.len()) }.copy_from_slice(bytes);
    stream.copy_h2d(dst, staging.ptr, bytes.len()).unwrap();
    stream.synchronize().unwrap();
    // SAFETY: allocated above by this allocator; the copy has completed.
    unsafe { alloc.deallocate(staging).unwrap() };
}

/// Reads `n` bytes at `src` back through pinned staging.
pub fn download(ctx: &Arc<dyn DeviceContext>, stream: &dyn Stream, src: DevicePtr, n: usize) -> Vec<u8> {
    let alloc = ctx.allocator();
    let staging = alloc.allocate(n.max(1), 64, MemoryKind::HostPinned).unwrap();
    stream.copy_d2h(staging.ptr, src, n).unwrap();
    stream.synchronize().unwrap();
    // SAFETY: pinned memory is host-addressable and holds `n` bytes.
    let out = unsafe { std::slice::from_raw_parts(staging.ptr.base as *const u8, n) }.to_vec();
    // SAFETY: allocated above by this allocator; the copy has completed.
    unsafe { alloc.deallocate(staging).unwrap() };
    out
}
