//! Loading weights the way the weight daemon and the engine use them, through
//! the crate's public API only — family-agnostic code that sees nothing but
//! `dyn ModelFamily`. The data is the downloaded first four layers of
//! Qwen3.6-35B-A3B-FP8 (`.weight/qwen3.6-4layers`, git-ignored; the test skips
//! when it is absent, or when no backend device is available).
//!
//! For each tensor-parallel rank of 2:
//!
//! 1. **daemon** — select the family from `config.json`, ask it for the
//!    rank's `weight_layout`, allocate one device slab that fits it, and
//!    `load_weights` into a store that stages each tensor through pinned host
//!    memory into the slab, recording where it went (the manifest);
//! 2. **engine** — over that slab and manifest, a `WeightLookup` hands out
//!    device `TensorRef`s by name, and `check_weight_meta` confirms they are
//!    the model's: every tensor present at its dtype and shape, and the
//!    family's own lookup of the whole model resolving.
//!
//! Also checked: the slab holds exactly the layout, a slab missing a tensor or
//! loaded for another rank count is refused, and sampled tensors read back
//! from the device equal the checkpoint's slices.

use std::collections::HashMap;
use std::marker::PhantomData;
use std::path::Path;
use std::sync::Arc;

use hal_api::backend::DeviceContext;
use hal_api::dtype::DType;
use hal_api::memory::{Allocation, MemoryKind};
use hal_api::shape::{Layout, Shape, MAX_RANK};
use hal_api::stream::Stream;
use hal_api::tensor::{DevicePtr, TensorDesc, TensorRef};
use hal_api::Registry;

use velos_infer::models::family_from_file;
use velos_infer::nn::ParallelSpec;
use velos_infer::weights::components::Placement;
use velos_infer::weights::{Checkpoint, TensorMeta, WeightError, WeightLookup, WeightResult, WeightStore};

/// Every resident tensor starts on this boundary in the slab.
const ALIGN: usize = 256;

fn aligned(n: usize) -> usize {
    n.next_multiple_of(ALIGN)
}

/// One rank's weights on the device: a single slab, and where in it each
/// resident tensor lives — what the daemon would export and describe in its
/// manifest.
struct Slab {
    ctx: Arc<dyn DeviceContext>,
    stream: Arc<dyn Stream>,
    mem: Allocation,
    /// Pinned host buffer every tensor is staged through.
    staging: Allocation,
    used: usize,
    /// Resident name -> (meta, byte offset in `mem`).
    manifest: HashMap<String, (TensorMeta, usize)>,
}

impl Slab {
    /// A slab sized for `layout`.
    fn for_layout(ctx: Arc<dyn DeviceContext>, layout: &[TensorMeta]) -> Self {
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
    fn read_back(&self, offset: usize, n: usize) -> Vec<u8> {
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
    fn put(&mut self, meta: TensorMeta, fill: &mut dyn FnMut(&mut [u8])) -> WeightResult<()> {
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
    fn tensor(&self, name: &str) -> WeightResult<TensorRef<'_>> {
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

#[test]
fn loads_and_checks_the_real_four_layer_model_per_rank() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join(".weight/qwen3.6-4layers");
    if !dir.exists() {
        eprintln!("{} not generated; skipping", dir.display());
        return;
    }
    velos_infer::register();
    let Ok(backend) = Registry::global().select_best() else { return };
    let Some(&device) = backend.devices().unwrap_or_default().first() else { return };
    let ctx = backend.open(device).unwrap();

    // Daemon and engine alike start from the checkpoint's own config.
    let family = family_from_file(&dir.join("config.json")).unwrap();
    let ckpt = Checkpoint::open(&dir).unwrap();

    const TP: usize = 2;
    let at = |tp: usize, rank| Placement { spec: ParallelSpec::tp(tp as u32), tp_rank: rank, ep_rank: 0 };
    for rank in 0..TP {
        let at = at(TP, rank);

        // ---- daemon: size the slab from the layout, then load into it.
        let layout = family.weight_layout(&at).unwrap();
        let mut slab = Slab::for_layout(ctx.clone(), &layout);
        family.load_weights(&ckpt, &at, &mut slab).unwrap();
        assert_eq!(slab.manifest.len(), layout.len(), "every layout entry stored once");
        assert_eq!(slab.used, layout.iter().map(|m| aligned(m.nbytes())).sum::<usize>(), "the slab holds exactly the layout");

        // ---- engine: the slab it was handed is this model's, at this rank.
        family.check_weight_meta(&at, &slab).unwrap();
        let err = family.check_weight_meta(&at_for_tp1(), &slab).unwrap_err().0;
        assert!(err.contains("the model expects"), "a slab loaded for 2 ranks is not one rank's: {err}");

        // ---- the bytes on the device are the checkpoint's slices.
        let back = |name: &str| {
            let (m, offset) = &slab.manifest[name];
            slab.read_back(*offset, m.nbytes())
        };
        let rows = |name: &str, r0: usize, n: usize| {
            let v = ckpt.view(name).unwrap();
            let row = v.data.len() / v.meta.shape[0];
            v.data[r0 * row..(r0 + n) * row].to_vec()
        };
        let vocab = 248320 / TP;
        assert!(back("embed_tokens.weight") == rows("model.language_model.embed_tokens.weight", rank * vocab, vocab), "embedding rows");
        assert!(back("layers.3.self_attn.q_norm.weight") == rows("model.language_model.layers.3.self_attn.q_norm.weight", 0, 256));
        // q heads lead the fused projection: this rank's first q row is checkpoint row rank*4096.
        let qkv = back("layers.3.self_attn.qkv_proj.weight");
        assert!(qkv[..4096 * 2048] == rows("model.language_model.layers.3.self_attn.q_proj.weight", rank * 4096, 4096)[..]);
        // A_log, BF16 in the checkpoint, is resident as this rank's 16 heads in F32.
        let a_log: Vec<u8> = rows("model.language_model.layers.0.linear_attn.A_log", rank * 16, 16).chunks_exact(2).flat_map(|b| [0, 0, b[0], b[1]]).collect();
        assert_eq!(back("layers.0.linear_attn.A_log"), a_log);
        assert_eq!(slab.manifest["layers.0.linear_attn.A_log"].0.dtype, DType::F32);

        // ---- a slab missing a tensor is refused, by name.
        slab.manifest.remove("layers.2.mlp.experts.down_proj.weight");
        let err = family.check_weight_meta(&at, &slab).unwrap_err().0;
        assert!(err.contains("layers.2.mlp.experts.down_proj.weight"), "{err}");
    }
}

/// One rank, no tensor parallelism.
fn at_for_tp1() -> Placement {
    Placement { spec: ParallelSpec::tp(1), tp_rank: 0, ep_rank: 0 }
}
