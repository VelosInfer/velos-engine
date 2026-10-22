//! Shared by the integration tests: random resident weights for when no
//! checkpoint is downloaded, and host <-> device helpers. Public crate API
//! only.

#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::sync::Arc;

use hal_api::backend::DeviceContext;
use hal_api::memory::MemoryKind;
use hal_api::stream::Stream;
use hal_api::tensor::DevicePtr;

/// The downloaded first four layers of Qwen3.6-35B-A3B-FP8 (git-ignored).
pub fn real_checkpoint_dir() -> Option<PathBuf> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join(".weight/qwen3.6-4layers");
    dir.exists().then_some(dir)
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
