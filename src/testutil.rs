//! Backend-agnostic test helpers: move `f32` data between the host and a device
//! region via **host-pinned staging + stream copies**. Only the pinned buffer
//! (host-addressable on every backend by contract) is dereferenced on the host;
//! device pointers never are — so tests written with these pass on CPU and GPU
//! alike. See the backend-agnostic rule recorded in project memory.

use std::sync::Arc;

use core::marker::PhantomData;

use hal_api::backend::DeviceContext;
use hal_api::dtype::DType;
use hal_api::element::bf16;
use hal_api::memory::MemoryKind;
use hal_api::quant::{PackFormat, QuantGranularity, QuantScheme, QuantizedTensorRef, ScaleLayout};
use hal_api::shape::{Shape, MAX_RANK};
use hal_api::stream::Stream;
use hal_api::tensor::{DevicePtr, TensorRef};

use crate::nn::blocks::Weight;
use crate::tensor_mem::{Frame, Tensor};
use crate::weights::components::{ExpertsWeights, MoeWeights};

fn bytes(n: usize) -> usize {
    n * std::mem::size_of::<f32>()
}

fn bf16_bytes(n: usize) -> usize {
    n * std::mem::size_of::<bf16>()
}

/// Seed device region `dst` with `data`: stage through pinned host memory, then
/// `copy_h2d`. Synchronizes so the data is in place on return.
pub(crate) fn upload(ctx: &Arc<dyn DeviceContext>, stream: &dyn Stream, dst: DevicePtr, data: &[f32]) {
    let alloc = ctx.allocator();
    let staging = alloc.allocate(bytes(data.len()).max(1), 64, MemoryKind::HostPinned).unwrap();
    // SAFETY: HostPinned memory is host-addressable (its contract); `staging`
    // holds `data.len()` f32.
    unsafe {
        std::ptr::copy_nonoverlapping(data.as_ptr(), staging.ptr.base as *mut f32, data.len());
    }
    stream.copy_h2d(dst, staging.ptr, bytes(data.len())).unwrap();
    stream.synchronize().unwrap();
    unsafe { alloc.deallocate(staging).unwrap() };
}

/// Read `len` f32 back from device region `src`: `copy_d2h` into pinned host
/// memory, synchronize, then read.
pub(crate) fn download(ctx: &Arc<dyn DeviceContext>, stream: &dyn Stream, src: DevicePtr, len: usize) -> Vec<f32> {
    let alloc = ctx.allocator();
    let staging = alloc.allocate(bytes(len).max(1), 64, MemoryKind::HostPinned).unwrap();
    stream.copy_d2h(staging.ptr, src, bytes(len)).unwrap();
    stream.synchronize().unwrap();
    // SAFETY: as above; `staging` now holds `len` f32 copied from the device.
    let out = unsafe { std::slice::from_raw_parts(staging.ptr.base as *const f32, len).to_vec() };
    unsafe { alloc.deallocate(staging).unwrap() };
    out
}

/// Seed device region `dst` with `i32` `data` (e.g. RoPE position ids), via the
/// same pinned-staging + `copy_h2d` path as [`upload`].
pub(crate) fn upload_i32(ctx: &Arc<dyn DeviceContext>, stream: &dyn Stream, dst: DevicePtr, data: &[i32]) {
    let alloc = ctx.allocator();
    let n_bytes = (data.len() * std::mem::size_of::<i32>()).max(1);
    let staging = alloc.allocate(n_bytes, 64, MemoryKind::HostPinned).unwrap();
    // SAFETY: HostPinned memory is host-addressable (its contract); `staging`
    // holds `data.len()` i32.
    unsafe {
        std::ptr::copy_nonoverlapping(data.as_ptr(), staging.ptr.base as *mut i32, data.len());
    }
    stream.copy_h2d(dst, staging.ptr, n_bytes).unwrap();
    stream.synchronize().unwrap();
    unsafe { alloc.deallocate(staging).unwrap() };
}

/// Seed device region `dst` with raw `bytes` (any dtype, already encoded), via
/// the same pinned-staging + `copy_h2d` path as [`upload`].
pub(crate) fn upload_bytes(ctx: &Arc<dyn DeviceContext>, stream: &dyn Stream, dst: DevicePtr, bytes: &[u8]) {
    let alloc = ctx.allocator();
    let staging = alloc.allocate(bytes.len().max(1), 64, MemoryKind::HostPinned).unwrap();
    // SAFETY: HostPinned memory is host-addressable (its contract); `staging`
    // holds `bytes.len()` bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), staging.ptr.base as *mut u8, bytes.len());
    }
    stream.copy_h2d(dst, staging.ptr, bytes.len()).unwrap();
    stream.synchronize().unwrap();
    unsafe { alloc.deallocate(staging).unwrap() };
}

/// Seed device region `dst` with `bf16` values, rounding `data` from f32 — the
/// narrow-storage counterpart of [`upload`], for the bf16 activation path.
pub(crate) fn upload_bf16(ctx: &Arc<dyn DeviceContext>, stream: &dyn Stream, dst: DevicePtr, data: &[f32]) {
    let alloc = ctx.allocator();
    let staging = alloc.allocate(bf16_bytes(data.len()).max(1), 64, MemoryKind::HostPinned).unwrap();
    // SAFETY: HostPinned memory is host-addressable (its contract); `staging`
    // holds `data.len()` bf16.
    unsafe {
        let out = staging.ptr.base as *mut bf16;
        for (i, &v) in data.iter().enumerate() {
            *out.add(i) = bf16::from_f32(v);
        }
    }
    stream.copy_h2d(dst, staging.ptr, bf16_bytes(data.len())).unwrap();
    stream.synchronize().unwrap();
    unsafe { alloc.deallocate(staging).unwrap() };
}

/// Read `len` `bf16` values back from device region `src`, widened to f32.
pub(crate) fn download_bf16(ctx: &Arc<dyn DeviceContext>, stream: &dyn Stream, src: DevicePtr, len: usize) -> Vec<f32> {
    let alloc = ctx.allocator();
    let staging = alloc.allocate(bf16_bytes(len).max(1), 64, MemoryKind::HostPinned).unwrap();
    stream.copy_d2h(staging.ptr, src, bf16_bytes(len)).unwrap();
    stream.synchronize().unwrap();
    // SAFETY: as above; `staging` now holds `len` bf16 copied from the device.
    let out = unsafe {
        let p = staging.ptr.base as *const bf16;
        (0..len).map(|i| (*p.add(i)).to_f32()).collect()
    };
    unsafe { alloc.deallocate(staging).unwrap() };
    out
}

/// The `128×128` weight block-scale tile.
const BLK: usize = 128;

/// A placeholder FP8 e4m3 weight `[n, k]` with its `128×128` row-major block
/// scales — the stand-in a test passes where a real loaded weight will go. The
/// bytes are uninitialised; the descriptor (scheme + layout) is the real one.
/// Sizing it needs the TP-sharded width, e.g. `QkvPrepare::widths(..).fused` for
/// a qkv projection or `..q_size` for an out-projection.
pub(crate) fn placeholder_fp8_weight<'f>(frame: &'f Frame<'_>, n: usize, k: usize) -> Weight<'f> {
    let packed = frame.tensor(DType::F8E4M3, &[n, k]);
    let scales = frame.tensor(DType::F32, &[ScaleLayout::RowMajor.num_scales(n.div_ceil(BLK), k.div_ceil(BLK))]);
    Weight::Fp8(QuantizedTensorRef {
        packed: view(&packed),
        scales: view(&scales),
        zero_points: None,
        group_bias: None,
        scheme: QuantScheme::Fp8E4M3 { granularity: QuantGranularity::Block { rows: BLK, cols: BLK } },
        pack: PackFormat::Linear,
        scale_layout: ScaleLayout::RowMajor,
        logical_shape: shape(&[n, k]),
    })
}

/// A placeholder bf16 weight `[n, k]` with uninitialised bytes, for tests that
/// exercise a block's plumbing rather than the FP8 GEMM. Unlike
/// [`placeholder_fp8_weight`] it works at any shape: the DeepGEMM build only
/// carries variants for the checkpoint's own `(n, k)` set.
pub(crate) fn placeholder_bf16_weight<'f>(frame: &'f Frame<'_>, n: usize, k: usize) -> Weight<'f> {
    Weight::Float(view(&frame.tensor(DType::Bf16, &[n, k])))
}

/// A two-expert, `I = 8` bf16 sparse-MoE bundle over `hidden` — the smallest
/// real MoE a block test can hand an `MlpModule`. `alloc` makes each tensor
/// (uninitialised, or staged with whatever values the caller wants); no shared
/// expert, so only the router + routed experts run.
pub(crate) fn tiny_moe<'f>(alloc: &dyn Fn(&[usize]) -> Tensor<'f>, hidden: usize) -> MoeWeights<'f> {
    const E: usize = 2;
    const I: usize = 8;
    MoeWeights {
        router: Weight::Float(view(&alloc(&[E, hidden]))),
        experts: ExpertsWeights {
            gate_up_proj: Weight::Float(view(&alloc(&[E, 2 * I, hidden]))),
            down_proj: Weight::Float(view(&alloc(&[E, hidden, I]))),
        },
        shared_expert: None,
        shared_expert_gate: None,
    }
}

/// A `TensorRef` over a frame tensor's bytes, tied to the frame's lifetime — the
/// arena outlives the handle, so the wider borrow is sound (and lets a caller
/// keep the owning handle while holding the view).
pub(crate) fn view<'f>(t: &Tensor<'f>) -> TensorRef<'f> {
    TensorRef { ptr: t.ptr(), desc: *t.desc(), device: t.device(), lifetime: PhantomData }
}

/// Fixed-capacity `Shape` from extents.
fn shape(dims: &[usize]) -> Shape {
    let mut s = Shape { rank: dims.len() as u8, dims: [0; MAX_RANK] };
    s.dims[..dims.len()].copy_from_slice(dims);
    s
}
