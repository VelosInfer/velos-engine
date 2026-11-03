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

/// An explicit checkpoint override, or the downloaded first four layers (git-ignored).
pub fn real_checkpoint_dir() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("VELOS_TEST_WEIGHTS") {
        let dir = PathBuf::from(path);
        assert!(dir.join("config.json").is_file(), "VELOS_TEST_WEIGHTS must contain config.json: {}", dir.display());
        return Some(dir);
    }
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

/// The Qwen-only state shape used by the forward tests, read beside the
/// family-agnostic model config. Production ModelConfig stays family-agnostic.
pub fn linear_config(
    path: &Path,
    d: &velos_infer::config::DecoderConfig,
) -> velos_infer::nn::blocks::GatedDeltaNetConfig {
    let doc: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let t = &doc["text_config"];
    let n = |key: &str| t[key].as_u64().unwrap() as usize;
    velos_infer::nn::blocks::GatedDeltaNetConfig {
        hidden: d.hidden,
        eps: d.eps,
        key_heads: n("linear_num_key_heads"),
        key_head_dim: n("linear_key_head_dim"),
        value_heads: n("linear_num_value_heads"),
        value_head_dim: n("linear_value_head_dim"),
        conv_kernel: n("linear_conv_kernel_dim"),
    }
}

/// An append pool plus a state pool for this rank's decoder layers.
pub fn cache_manager(
    ctx: &Arc<dyn DeviceContext>,
    c: &velos_infer::config::ModelConfig,
    lin: velos_infer::nn::blocks::GatedDeltaNetConfig,
    spec: velos_infer::nn::ParallelSpec,
    pages: usize,
) -> velos_infer::kv_cache::KvCacheManager {
    use hal_api::dtype::DType;
    use velos_infer::config::LayerKind;
    use velos_infer::kv_cache::{
        AppendCacheSpec, CacheSpec, KvCacheManager, KvCachePool, PartSpec, RollingCacheSpec, VmmManager, build_layout,
    };
    let count = |kind| c.layers.iter().filter(|&&k| k == kind).count();
    let d = c.decoder;
    let kv = PartSpec { shape: vec![spec.shard(d.kv_heads as usize), d.head_dim as usize], dtype: DType::Bf16 };
    let w = lin.widths(spec);
    let specs: Vec<Arc<dyn CacheSpec>> = vec![
        Arc::new(AppendCacheSpec::new(1, d.page_size as usize, count(LayerKind::FullAttention), vec![kv.clone(), kv])),
        Arc::new(RollingCacheSpec::new(
            1,
            1,
            count(LayerKind::LinearAttention),
            vec![
                PartSpec { shape: vec![w.conv_dim, lin.conv_kernel - 1], dtype: DType::Bf16 },
                PartSpec { shape: vec![w.value_heads, lin.value_head_dim, lin.key_head_dim], dtype: DType::F32 },
            ],
            0,
        )),
    ];
    KvCacheManager::new(
        specs
            .into_iter()
            .map(|s| {
                let bytes = build_layout(s.layout(), s.layers(), s.parts(), s.units_per_page(), 1).page_bytes();
                let vmm = VmmManager::new(ctx.clone(), pages * bytes, 1).unwrap();
                KvCachePool::new(s, vmm, ctx.default_stream().clone()).unwrap()
            })
            .collect(),
    )
}
