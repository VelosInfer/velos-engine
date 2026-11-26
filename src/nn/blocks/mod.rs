//! The **block pool**: reusable sub-blocks the model families assemble from.
//! Each is a [`Module`](crate::nn::Module) whose body issues real kernels via
//! `hal_api::Executor`.
//!
//! The blocks — gated full attention ([`GatedAttention`]), the pre-norm
//! decoder layer ([`TransformerLayer`]), the MLP, the SGLang `QkvPrepare` —
//! the `linear` / `gemma_rms_norm` / `residual_add` helpers, and the shared
//! vocabulary: the `Weight` type, the
//! [`DecoderConfig`](crate::config::DecoderConfig) knobs and the sub-layer
//! weight bundles [`AttentionWeights`] / [`MlpWeights`]. Blocks are named for
//! what they compute, not for a model, so any family that needs one reuses
//! it; a family assembles them in `models/<family>/`.

mod atten_module;
mod layer_module;
mod linear_attention;
mod mlp_module;
mod qkv_prepare;

pub use atten_module::GatedAttention;
pub use layer_module::{TokenMixer, TransformerLayer};
pub use linear_attention::{GatedDeltaNetConfig, GdnWidths, LinearAttentionWeights, Qwen3GatedDeltaNet};

pub use mlp_module::MlpModule;
pub use qkv_prepare::{QkvGate, QkvPrepare, QkvWidths};

use hal_api::dtype::DType;
use hal_api::error::{KernelError, Result};
use hal_api::memory::Workspace;
use hal_api::ops::collective::{Communicator, ReduceOp};
use hal_api::quant::{PackFormat, QuantGranularity, QuantScheme, QuantizedTensorMut, QuantizedTensorRef, ScaleLayout};
use hal_api::shape::{Layout, Shape, MAX_RANK};
use hal_api::tensor::{TensorDesc, TensorRef};
use hal_api::{Capabilities, Executor};

use crate::tensor_mem::{Frame, Tensor};

use super::Ctx;

/// Scratch for the layer's float GEMMs, carved from `frame`. A layer opens it
/// once and hands it to every `linear`/`gemm` it issues: launches on one stream
/// run in order, so one region serves them all.
pub(crate) fn gemm_workspace<'f>(exec: &Executor, frame: &'f Frame<'_>) -> Workspace<'f> {
    let bytes = exec.gemm_workspace_size();
    let region = frame.workspace(bytes);
    Workspace { ptr: region.ptr(), size: bytes, lifetime: core::marker::PhantomData }
}

/// The name under which a layer files its GEMM scratch in its frame.
const LAYER_GEMM_WS: &str = "gemm_ws";

/// The layer's float-GEMM scratch, shared by every segment of the layer: carved
/// from `frame` the first time any segment asks and the same region afterwards
/// (launches on one stream run in order, so one region serves them all). It is
/// filed in the frame, so a replay that skipped the segment that carved it finds
/// it.
pub(crate) fn layer_gemm_workspace<'f>(exec: &Executor, frame: &'f Frame<'_>) -> Workspace<'f> {
    let size = exec.gemm_workspace_size();
    let ptr = match frame.get(LAYER_GEMM_WS) {
        Some(t) => t.ptr,
        None => {
            let region = frame.workspace(size);
            let ptr = region.ptr();
            frame.put(LAYER_GEMM_WS, region);
            ptr
        }
    };
    Workspace { ptr, size, lifetime: core::marker::PhantomData }
}

/// Materialises a (possibly strided) `view` into a fresh, **contiguous** arena
/// tensor — the engine-side preparation the kernel `Transform` group leaves to
/// its caller.
///
/// The kernel contract keeps view building pure metadata (`slice` / `permute` /
/// `as_strided` only rewrite the descriptor) and has `materialize` write into a
/// contiguous `out` the caller must already have described and allocated. That
/// is deliberate — strided support lives in exactly one op — but spelling it out
/// at every call site is noise. This folds both steps into one call: it derives
/// the pack target from `view` (`TensorDesc::contiguous()`), allocates it from
/// `frame`, and issues the repack. The result is gap-free row-major, so it feeds
/// the contiguous-only ops (norm / matmul / attention) directly.
///
/// `view` must name memory the backend can read — a tensor already in `frame`,
/// or a sub-view carved from one. The repack always runs, even when `view`
/// happens to be contiguous, because a fresh [`Tensor`] is the point; when you
/// already hold a contiguous `Tensor`, use it directly instead of paying for the
/// copy. The repack needs the backend's `Transform` group; an engine rules that
/// out at start-up via `Capabilities::op_groups` (see `OpGroup::Transform`).
pub(crate) fn contiguous<'f, 'a>(
    exec: &Executor,
    frame: &'f Frame<'a>,
    view: TensorRef<'_>,
) -> Result<Tensor<'f>> {
    let out = view.desc.contiguous();
    let rank = out.shape.rank as usize;
    let mut t = frame.tensor(out.dtype, &out.shape.dims[..rank]);
    exec.materialize(t.as_mut(), view)?;
    Ok(t)
}

/// Whether `desc` addresses one gap-free, row-major run of memory. Unlike
/// [`TensorDesc::is_contiguous`] it ignores the stride of a size-1 dimension, which
/// no element is ever stepped over: a single-row window of a wider matrix is
/// packed, however wide the matrix.
fn is_packed(desc: &TensorDesc) -> bool {
    let Layout::Strided(s) = desc.layout else { return true };
    let mut expected = 1isize;
    for d in (0..desc.shape.rank as usize).rev() {
        let size = desc.shape.dims[d];
        if size != 1 && s.strides[d] != expected {
            return false;
        }
        expected *= size as isize;
    }
    true
}

/// Bytes a kernel's vector loads may rely on for an operand's start address.
const OPERAND_ALIGN: usize = 16;

/// A tensor over `view`'s own memory, layout and all: a window of a wider matrix
/// (a row-strided slice of a projection's output) held as it lies, for a later op
/// that takes strided operands. Nothing is copied or launched. The caller does not
/// write through it, and `view` names memory of the frame the tensor is used in.
pub(crate) fn window<'f>(view: TensorRef<'_>) -> Tensor<'f> {
    Tensor::from_parts(view.ptr, view.desc, view.device)
}

/// [`contiguous`], except that a `view` which already is packed and aligned for
/// the kernels is handed back as it is: the result **shares `view`'s memory**
/// instead of being a fresh copy, and costs no launch.
///
/// That is the usual case for the single-row windows of a decode step (one token
/// per sequence, so the slices of a fused projection's output are contiguous), and
/// it spares a copy kernel per slice. Because the memory is shared, use this only
/// where the source is not read again through another name, or is read only where
/// the result's in-place writes do not reach, as when splitting a projection's
/// output into disjoint parts.
pub(crate) fn packed<'f, 'a>(exec: &Executor, frame: &'f Frame<'a>, view: TensorRef<'_>) -> Result<Tensor<'f>> {
    if is_packed(&view.desc) && view.ptr.byte_offset % OPERAND_ALIGN == 0 {
        // SAFETY of the lifetime: `view` names memory of `frame` (the documented
        // precondition of `contiguous`), which lives as long as `'f`.
        return Ok(Tensor::from_parts(view.ptr, view.desc.contiguous(), view.device));
    }
    contiguous(exec, frame, view)
}

/// RMSNorm into a fresh output with Qwen3.5's zero-centered `(1 + weight)`
/// gain. The checkpoint stores raw offsets for input/post-attention norms;
/// the gated GDN output norm has its own, direct-gain kernel.
pub(crate) fn gemma_rms_norm<'f, 'a>(
    exec: &Executor,
    frame: &'f Frame<'a>,
    h: &Tensor<'_>,
    weight: TensorRef<'_>,
    eps: f32,
) -> Result<Tensor<'f>> {
    let s = &h.desc().shape;
    let mut out = frame.tensor(h.desc().dtype, &s.dims[..s.rank as usize]);
    exec.gemma_rms_norm(out.as_mut(), h.as_ref(), weight, eps)?;
    Ok(out)
}

/// Row-parallel epilogue: sum partials across the tensor-parallel group via the
/// backend's `Collective` all-reduce.
///
/// In-place — `out` aliases `input` exactly (the reduction's documented
/// aliasing contract), so no extra buffer is allocated. Call sites insert this
/// only when `spec.tp > 1`, where a `comm` is guaranteed present.
pub(crate) fn all_reduce<'f>(
    exec: &Executor,
    comm: &dyn Communicator,
    mut h: Tensor<'f>,
) -> Result<Tensor<'f>> {
    let (out, input) = h.as_inout();
    exec.all_reduce(comm, out, input, ReduceOp::Sum)?;
    Ok(h)
}

/// `a + b` into a fresh tensor — the residual add a decoder layer's sub-layers
/// share.
pub(crate) fn residual_add<'f, 'a>(
    frame: &'f Frame<'a>,
    ctx: &Ctx<'_>,
    a: &Tensor<'_>,
    b: &Tensor<'_>,
) -> Result<Tensor<'f>> {
    let mut out = frame.tensor_like(b);
    ctx.exec.add(out.as_mut(), a.as_ref(), b.as_ref())?;
    Ok(out)
}

/// FP8 block-scale tile width: the `1×128` activation / `128×128` weight recipe
/// the FP8 kernels use, and the unit the scale buffers are sized in.
const BLK: usize = 128;

/// The weight of a dense projection — its variant selects the GEMM.
///
/// A real weight is either plain float (the un-quantized
/// [`gemm`](hal_api::Executor::gemm)) or FP8 block-scale (the quantized
/// [`quant_gemm`](hal_api::Executor::quant_gemm)). The **caller** prepares it —
/// `linear` only runs the GEMM over whatever weight it is handed. `Float`
/// covers every plain float dtype (f32/f16/bf16), so an un-quantized bf16
/// checkpoint layer is a `Float` weight.
#[derive(Clone, Copy)]
pub enum Weight<'w> {
    /// A plain float weight `[n, k]` — the un-quantized `gemm`.
    Float(TensorRef<'w>),
    /// An FP8 block-scale weight `[n, k]` — the quantized `quant_gemm`.
    Fp8(QuantizedTensorRef<'w>),
}

/// The weights a **full-attention** decoder sub-layer loads — the shared bundle
/// its block consumes, so the block holds one field instead of re-declaring the
/// same five, and a factory hands the loader's bundle straight through.
///
/// This is the common subset (input norm + fused QKV + out projection + the two
/// QK-norms). A family whose attention carries more — projection biases, a
/// separate gate projection, an MLA latent, … — adds those beside its own
/// bundle; what is genuinely per-model does not belong here.
#[derive(Clone, Copy)]
pub struct AttentionWeights<'w> {
    /// Input layernorm weight `[hidden]`.
    pub input_norm: TensorRef<'w>,
    /// Fused QKV projection weight `[fused, hidden]` — the TP shard this rank
    /// owns ([`QkvPrepare::widths`] gives the shape).
    pub qkv_proj: Weight<'w>,
    /// Attention output projection weight `[hidden, q_size]` (row-parallel;
    /// `q_size` is [`QkvPrepare::widths`]'s `q_size`).
    pub o_proj: Weight<'w>,
    /// Query QK-norm weight `[head_dim]`.
    pub q_norm: TensorRef<'w>,
    /// Key QK-norm weight `[head_dim]`.
    pub k_norm: TensorRef<'w>,
}

/// The weights a decoder sparse-**MoE** sub-layer loads: its pre-norm plus the
/// router, stacked experts and optional shared expert.
#[derive(Clone, Copy)]
pub struct MlpWeights<'w> {
    /// Pre-norm weight `[hidden]`.
    pub norm: TensorRef<'w>,
    pub moe: crate::weights::components::MoeWeights<'w>,
}

/// A dense projection `out = x · Wᵀ` into a fresh `[tokens, n]` activation — the
/// shared dense Linear. `x` supplies the token count, the reduction width `k` and
/// the activation dtype; `weight` supplies the output width `n` and the GEMM kind
/// (float `gemm` vs FP8 `quant_gemm`). `gemm_ws` is the float path's scratch
/// (see [`gemm_workspace`]); the FP8 path ignores it.
///
/// The FP8 path quantizes the activation dynamically here (`quantize` →
/// `quant_gemm`), so `x` stays float. The weight is the caller's: a block passes
/// a real [`Weight`] (a loaded weight, or [`placeholder_fp8_weight`] until the
/// loader exists). `caps` is the bound device's capability report — the
/// activation's block-scale layout is read from it rather than hardcoded, since
/// the backend's quantized GEMM is what consumes it.
pub(crate) fn linear<'f, 'a>(
    exec: &Executor,
    frame: &'f Frame<'a>,
    gemm_ws: Workspace<'_>,
    x: TensorRef<'_>,
    weight: Weight<'_>,
    caps: &Capabilities,
) -> Result<Tensor<'f>> {
    let tokens = x.desc.shape.dims[0];
    match weight {
        Weight::Float(w) => {
            let n = w.desc.shape.dims[0];
            let mut out = frame.tensor(x.desc.dtype, &[tokens, n]);
            exec.gemm(out.as_mut(), x, w, gemm_ws)?;
            Ok(out)
        }
        Weight::Fp8(w) => {
            let n = w.logical_shape.dims[0];
            let mut out = frame.tensor(x.desc.dtype, &[tokens, n]);
            let a = quantize_activation(exec, frame, x, caps, "linear")?;
            exec.quant_gemm(out.as_mut(), a.as_ref(), w)?;
            Ok(out)
        }
    }
}

/// A dynamically quantized activation: FP8 e4m3 `[m, k]` with per-token `1×BLK`
/// block scales, in the layout the backend's quantized GEMMs read.
pub(crate) struct QuantAct<'f> {
    packed: Tensor<'f>,
    scales: Tensor<'f>,
    scheme: QuantScheme,
    layout: ScaleLayout,
    shape: Shape,
}

impl QuantAct<'_> {
    /// The payload as a quantized GEMM operand.
    pub(crate) fn as_ref(&self) -> QuantizedTensorRef<'_> {
        QuantizedTensorRef {
            packed: self.packed.as_ref(),
            scales: self.scales.as_ref(),
            zero_points: None,
            group_bias: None,
            scheme: self.scheme,
            pack: PackFormat::Linear,
            scale_layout: self.layout,
            logical_shape: self.shape,
        }
    }
}

/// Dynamic activation quantization (`activation_scheme = "dynamic"`): packs the
/// float `x` (`[m, k]`) into FP8 e4m3 with per-token `1×BLK` block scales, the
/// payload `quant_gemm` and the grouped FP8 GEMM read. The scale layout is the
/// one the backend advertises (`caps`): `RowMajor` on the CPU reference,
/// `MnMajorTmaAligned` on the DeepGEMM SM90 path (`sfa`). `op` names the caller
/// in the error when the backend takes no such scheme.
pub(crate) fn quantize_activation<'f>(
    exec: &Executor,
    frame: &'f Frame<'_>,
    x: TensorRef<'_>,
    caps: &Capabilities,
    op: &'static str,
) -> Result<QuantAct<'f>> {
    let (m, k) = (x.desc.shape.dims[0], x.desc.shape.dims[1]);
    let scheme = QuantScheme::Fp8E4M3 { granularity: QuantGranularity::Block { rows: 1, cols: BLK } };
    let layout = scale_layout_for(caps, scheme).ok_or_else(|| KernelError::UnsupportedConfig {
        op,
        detail: format!("backend does not advertise a block-scale layout for {scheme:?}"),
    })?;
    let mut packed = frame.tensor(DType::F8E4M3, &[m, k]);
    let mut scales = frame.tensor(DType::F32, &[layout.num_scales(m, k.div_ceil(BLK))]);
    exec.quantize(
        QuantizedTensorMut {
            packed: packed.as_mut(),
            scales: scales.as_mut(),
            zero_points: None,
            scheme,
            pack: PackFormat::Linear,
            scale_layout: layout,
            logical_shape: shape(&[m, k]),
        },
        x,
    )?;
    Ok(QuantAct { packed, scales, scheme, layout, shape: shape(&[m, k]) })
}

/// A device scratch region of `bytes` bytes carved from `frame`, for an op that
/// takes its temporaries as a [`Workspace`].
pub(crate) fn scratch<'f>(frame: &'f Frame<'_>, bytes: usize) -> Workspace<'f> {
    let region = frame.workspace(bytes);
    Workspace { ptr: region.ptr(), size: bytes, lifetime: core::marker::PhantomData }
}

/// The block-scale layout the backend advertises for `scheme` — what a producer
/// must write for the backend's quantized GEMM to read the scales correctly.
/// `None` when the backend does not accept the scheme at all.
fn scale_layout_for(caps: &Capabilities, scheme: QuantScheme) -> Option<ScaleLayout> {
    caps.quant_schemes.iter().find(|s| s.scheme == scheme).map(|s| s.scale_layout)
}

/// Fixed-capacity `Shape` from extents.
fn shape(dims: &[usize]) -> Shape {
    let mut s = Shape { rank: dims.len() as u8, dims: [0; MAX_RANK] };
    s.dims[..dims.len()].copy_from_slice(dims);
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::sync::Arc;

    use hal_api::backend::DeviceContext;
    use hal_api::device::OpGroup;
    use hal_api::dtype::DType;
    use hal_api::element::bf16;
    use hal_api::shape::{DimRange, Layout};
    use hal_api::stream::Stream;
    use hal_api::{Executor, Registry};

    use crate::tensor_mem::DeviceArena;

    /// Opens the selected backend on a real arena-sized device, or `None` (with
    /// a note) when this host has no device or the backend lacks `Transform`.
    /// Backend-agnostic: the same test passes on CPU and GPU.
    fn open_ctx() -> Option<(Arc<dyn DeviceContext>, Arc<dyn Stream>)> {
        crate::register();
        let backend = Registry::global().select_best().ok()?;
        let device = *backend.devices().unwrap_or_default().first()?;
        let ctx = backend.open(device).ok()?;
        if !ctx.capabilities().op_groups.contains(&OpGroup::Transform) {
            eprintln!("backend has no Transform group; skipping");
            return None;
        }
        let stream = ctx.default_stream().clone();
        Some((ctx, stream))
    }

    /// `contiguous` on a `[ROWS, HIDDEN]` window offset `START` columns into a
    /// padded `[ROWS, WIDE]` buffer packs exactly the windowed values.
    #[test]
    fn contiguous_packs_a_strided_window() {
        const ROWS: usize = 4;
        const WIDE: usize = 8;
        const START: usize = 2;
        const HIDDEN: usize = 5;

        let Some((ctx, stream)) = open_ctx() else { return };
        let exec = Executor::new(ctx.clone(), stream.clone());
        let arena = DeviceArena::with_capacity(ctx.clone(), 1 << 16).unwrap();
        let frame = arena.frame();

        let base = frame.tensor(DType::F32, &[ROWS, WIDE]);
        let vals: Vec<f32> = (0..ROWS * WIDE).map(|i| i as f32).collect();
        crate::testutil::upload(&ctx, &*stream, base.ptr(), &vals);

        // A strided sub-view: `[ROWS, HIDDEN]`, stride `WIDE` between rows.
        let view = base.as_ref().slice(1, DimRange { start: START, end: START + HIDDEN });
        let packed = contiguous(&exec, &frame, view).expect("materialize runs");

        assert_eq!(packed.desc().layout, Layout::Contiguous, "helper returns contiguous memory");
        assert_eq!(&packed.desc().shape.dims[..2], &[ROWS, HIDDEN]);

        let got = crate::testutil::download(&ctx, &*stream, packed.ptr(), ROWS * HIDDEN);
        for r in 0..ROWS {
            for c in 0..HIDDEN {
                assert_eq!(got[r * HIDDEN + c], vals[r * WIDE + START + c], "row {r} col {c}");
            }
        }
    }

    /// `packed` hands back a window's own memory when it is one row of a wider
    /// matrix (a decode step's slice of a fused projection) and a copy otherwise:
    /// more rows make it strided, and an offset off the kernels' 16 bytes makes it
    /// unusable in place. The values are the window's either way.
    #[test]
    fn packed_uses_a_one_row_window_in_place_and_copies_the_rest() {
        const WIDE: usize = 12;
        const HIDDEN: usize = 4;

        let Some((ctx, stream)) = open_ctx() else { return };
        let exec = Executor::new(ctx.clone(), stream.clone());
        let arena = DeviceArena::with_capacity(ctx.clone(), 1 << 16).unwrap();
        let frame = arena.frame();

        let vals: Vec<f32> = (0..3 * WIDE).map(|i| i as f32).collect();
        let rows3 = frame.tensor(DType::F32, &[3, WIDE]);
        crate::testutil::upload(&ctx, &*stream, rows3.ptr(), &vals);
        let row1 = frame.tensor(DType::F32, &[1, WIDE]);
        crate::testutil::upload(&ctx, &*stream, row1.ptr(), &vals[..WIDE]);

        // (view, expected to alias, first column, row count)
        let cases = [
            // One row, 16-byte aligned (4 f32): the memory is used where it is.
            (row1.as_ref().slice(1, DimRange { start: 4, end: 4 + HIDDEN }), true, 4, 1),
            // One row, starting 4 bytes past a 16-byte boundary: copied.
            (row1.as_ref().slice(1, DimRange { start: 1, end: 1 + HIDDEN }), false, 1, 1),
            // Three rows of a wider matrix: strided, copied.
            (rows3.as_ref().slice(1, DimRange { start: 4, end: 4 + HIDDEN }), false, 4, 3),
        ];
        for (view, in_place, col, rows) in cases {
            let src = view.ptr;
            let got = packed(&exec, &frame, view).expect("packs");
            assert_eq!(got.desc().layout, Layout::Contiguous, "column {col}, {rows} rows");
            assert_eq!(got.ptr() == src, in_place, "column {col}, {rows} rows: in place or copied");
            let values = crate::testutil::download(&ctx, &*stream, got.ptr(), rows * HIDDEN);
            for r in 0..rows {
                for c in 0..HIDDEN {
                    assert_eq!(values[r * HIDDEN + c], vals[r * WIDE + col + c], "column {col}, row {r}, col {c}");
                }
            }
        }
    }

    /// The fused-QKV split `QkvPrepare` writes: carve `q` / `gate` / `k` / `v`
    /// out of a `[tokens, fused]` projection as strided views, then pack each.
    /// Exercises the non-interleaved gate split (query head = `2*head_dim`,
    /// first half `q`, second `gate`) that the block's view math encodes.
    #[test]
    fn contiguous_splits_a_fused_qkv_projection() {
        const TOKENS: usize = 3;
        const QO: usize = 2;
        const KV: usize = 1;
        const HD: usize = 2;
        let (q_size, kv_size) = (QO * HD, KV * HD);
        let q_part = 2 * q_size; // gate on: the query block is doubled
        let fused = q_part + 2 * kv_size;

        let Some((ctx, stream)) = open_ctx() else { return };
        let exec = Executor::new(ctx.clone(), stream.clone());
        let arena = DeviceArena::with_capacity(ctx.clone(), 1 << 16).unwrap();
        let frame = arena.frame();

        let qkv = frame.tensor(DType::F32, &[TOKENS, fused]);
        let vals: Vec<f32> = (0..TOKENS * fused).map(|i| i as f32).collect();
        crate::testutil::upload(&ctx, &*stream, qkv.ptr(), &vals);

        // Query heads are 2*HD wide: `[first HD | second HD]` per head.
        let base = qkv.as_ref();
        let q_view = base.as_strided(&[TOKENS, QO, HD], &[fused as isize, (2 * HD) as isize, 1]);
        let gate_view = base
            .slice(1, DimRange { start: HD, end: HD + 1 })
            .as_strided(&[TOKENS, QO, HD], &[fused as isize, (2 * HD) as isize, 1]);
        let k_view = base
            .slice(1, DimRange { start: q_part, end: q_part + kv_size })
            .as_strided(&[TOKENS, KV, HD], &[fused as isize, HD as isize, 1]);
        let v_view = base
            .slice(1, DimRange { start: q_part + kv_size, end: fused })
            .as_strided(&[TOKENS, KV, HD], &[fused as isize, HD as isize, 1]);

        let q = contiguous(&exec, &frame, q_view).expect("q packs");
        let gate = contiguous(&exec, &frame, gate_view).expect("gate packs");
        let k = contiguous(&exec, &frame, k_view).expect("k packs");
        let v = contiguous(&exec, &frame, v_view).expect("v packs");

        let q_got = crate::testutil::download(&ctx, &*stream, q.ptr(), TOKENS * QO * HD);
        let g_got = crate::testutil::download(&ctx, &*stream, gate.ptr(), TOKENS * QO * HD);
        let k_got = crate::testutil::download(&ctx, &*stream, k.ptr(), TOKENS * KV * HD);
        let v_got = crate::testutil::download(&ctx, &*stream, v.ptr(), TOKENS * KV * HD);
        for t in 0..TOKENS {
            for h in 0..QO {
                for d in 0..HD {
                    let at = t * fused + h * 2 * HD + d;
                    assert_eq!(q_got[(t * QO + h) * HD + d], vals[at], "q[{t},{h},{d}]");
                    assert_eq!(g_got[(t * QO + h) * HD + d], vals[at + HD], "gate[{t},{h},{d}]");
                }
            }
            for d in 0..HD {
                assert_eq!(k_got[t * HD + d], vals[t * fused + q_part + d], "k[{t},0,{d}]");
                assert_eq!(v_got[t * HD + d], vals[t * fused + q_part + kv_size + d], "v[{t},0,{d}]");
            }
        }
    }

    /// The plain-float `linear` path (`Weight::Float` → `gemm`) computes
    /// `x · Wᵀ` for a bf16 weight — checked against a host oracle.
    #[test]
    fn linear_float_matches_a_host_oracle() {
        const T: usize = 3;
        const K: usize = 4;
        const N: usize = 2;

        let Some((ctx, stream)) = open_ctx() else { return };
        if !ctx.capabilities().op_groups.contains(&OpGroup::Matmul) {
            eprintln!("backend has no Matmul group; skipping");
            return;
        }
        let exec = Executor::new(ctx.clone(), stream.clone());
        let arena = DeviceArena::with_capacity(ctx.clone(), (1 << 16) + (64 << 20)).unwrap();
        let frame = arena.frame();

        let x = frame.tensor(DType::Bf16, &[T, K]);
        let w = frame.tensor(DType::Bf16, &[N, K]);
        // Pre-round to bf16 so the host oracle is bit-exact with the kernel.
        let xv: Vec<f32> = (0..T * K).map(|i| bf16::from_f32((i as f32 * 0.3).sin()).to_f32()).collect();
        let wv: Vec<f32> = (0..N * K).map(|i| bf16::from_f32((i as f32 * 0.7).cos()).to_f32()).collect();
        crate::testutil::upload_bf16(&ctx, &*stream, x.ptr(), &xv);
        crate::testutil::upload_bf16(&ctx, &*stream, w.ptr(), &wv);

        let ws = gemm_workspace(&exec, &frame);
        let out = linear(&exec, &frame, ws, x.as_ref(), Weight::Float(w.as_ref()), ctx.capabilities())
            .expect("float linear runs");
        assert_eq!(&out.desc().shape.dims[..2], &[T, N], "out is [tokens, n]");
        assert_eq!(out.desc().dtype, DType::Bf16, "out takes the activation dtype");

        let got = crate::testutil::download_bf16(&ctx, &*stream, out.ptr(), T * N);
        for t in 0..T {
            for ni in 0..N {
                let acc: f32 = (0..K).map(|c| xv[t * K + c] * wv[ni * K + c]).sum();
                assert_eq!(got[t * N + ni], bf16::from_f32(acc).to_f32(), "out[{t},{ni}]");
            }
        }
    }

    /// The quantized `linear` path (`Weight::Fp8` → dynamic `quantize` +
    /// `quant_gemm`) runs over a real weight descriptor — placeholder contents,
    /// real shapes and scales. `K` spans sixteen `128`-wide blocks, so the
    /// `[tokens, ⌈k/128⌉]` scale grid is exercised, not just a single block.
    #[test]
    fn linear_fp8_path_runs_with_a_quantized_weight() {
        const T: usize = 3;
        const K: usize = 2048;
        const N: usize = 256;

        let Some((ctx, stream)) = open_ctx() else { return };
        for g in [OpGroup::Matmul, OpGroup::Quant] {
            if !ctx.capabilities().op_groups.contains(&g) {
                eprintln!("backend missing {g:?}; skipping");
                return;
            }
        }
        let exec = Executor::new(ctx.clone(), stream.clone());
        let arena = DeviceArena::with_capacity(ctx.clone(), (1 << 16) + (64 << 20)).unwrap();
        let frame = arena.frame();

        let x = frame.tensor(DType::Bf16, &[T, K]);
        let w = crate::testutil::placeholder_fp8_weight(&frame, N, K);

        let ws = gemm_workspace(&exec, &frame);
        let out = linear(&exec, &frame, ws, x.as_ref(), w, ctx.capabilities()).expect("fp8 linear runs");
        assert_eq!(&out.desc().shape.dims[..2], &[T, N], "out is [tokens, n]");
        assert_eq!(out.desc().dtype, DType::Bf16, "out takes the activation dtype");
    }
}
