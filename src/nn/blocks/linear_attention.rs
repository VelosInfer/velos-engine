//! Qwen3.5 linear attention: the Gated DeltaNet sub-layer that fills the
//! non-full-attention slots of the stack, assembled the way SGLang's
//! `Qwen3GatedDeltaNet.forward` is — input layernorm, the fused input projections,
//! a short causal conv over the packed `q|k|v`, per-head L2 norm of `q`/`k`, the
//! gated delta-rule scan, a SiLU-gated RMSNorm and the out-projection.
//!
//! Every step is its own launch for now (independent ops first, fusion later);
//! the recurrent and conv state each layer carries across forwards lives in the
//! pools [`Inputs::linear`] lends it.

use core::marker::PhantomData;

use hal_api::dtype::DType;
use hal_api::error::{KernelError, Result};
use hal_api::ops::gated_delta::{
    CausalConv1dData, CausalConv1dOpts, CausalConv1dOut, CausalConv1dState, GatedDeltaDecodeData, GatedDeltaPrefillData,
    GatedDeltaPrefillOpts,
    GatedDeltaRagged, GatedDeltaShape, GatedDeltaState, GdnGatingData,
};
use hal_api::shape::DimRange;
use hal_api::tensor::{TensorMut, TensorRef};

use crate::kv_cache::CachePartAddress;
use crate::nn::blocks::mlp_module::SHARED_STREAM_TOKENS;
use crate::nn::blocks::{all_reduce, gemm_workspace, gemma_rms_norm, layer_gemm_workspace, linear, scratch, window, Weight};
use crate::nn::{Ctx, Inputs, LinearAttnInputs, LinearLayerState, Module, OUT, ParallelSpec, Segment, SegmentCaptureProfile};
use crate::tensor_mem::{Frame, Tensor};

impl LinearLayerState<'static> {
    pub(crate) fn from_parts(conv: CachePartAddress, ssm: CachePartAddress, act: DType) -> Result<Self> {
        // The HAL's conv and scan kernels calculate slot * slab_bytes.
        fn dense_slots(part: CachePartAddress, rank: usize, dtype: DType) -> Result<TensorRef<'static>> {
            if part.shape.len() != rank || part.shape.contains(&0) || part.dtype != dtype
                || part.units_per_page != 1 || part.page_stride != part.slot_stride
                || part.capacity > i32::MAX as usize
            {
                return Err(KernelError::InvalidArgument {
                    op: "GDN state",
                    detail: format!("expected dense {dtype:?} slots of rank {rank}, got {:?} with slot bytes {} and page stride {}",
                        part.shape, part.slot_stride, part.page_stride),
                });
            }
            let mut dims = [part.capacity; 4];
            dims[1..=rank].copy_from_slice(part.shape);
            let stride = isize::try_from(part.page_stride / dtype.size_bytes()).map_err(|_| {
                KernelError::InvalidArgument { op: "GDN state", detail: "state stride exceeds addressable memory".into() }
            })?;
            Ok(part.tensor(&dims[..=rank], stride))
        }
        Ok(Self { conv: dense_slots(conv, 2, act)?, ssm: dense_slots(ssm, 3, DType::F32)? })
    }
}

/// Epsilon of the per-head `q`/`k` L2 norm — FLA's `l2norm` default, not a
/// checkpoint knob.
const L2_EPS: f32 = 1e-6;

/// The checkpoint knobs a Gated DeltaNet layer reads (`text_config`'s
/// `linear_*` fields plus the shared hidden width and norm epsilon).
#[derive(Clone, Copy, Debug)]
pub struct GatedDeltaNetConfig {
    /// Hidden width (the residual stream).
    pub hidden: usize,
    /// `linear_num_key_heads` — query and key heads (global; sharded by
    /// `ctx.spec`).
    pub key_heads: usize,
    /// `linear_key_head_dim`.
    pub key_head_dim: usize,
    /// `linear_num_value_heads` — value heads, which are also the recurrent
    /// state heads (global; sharded by `ctx.spec`).
    pub value_heads: usize,
    /// `linear_value_head_dim`.
    pub value_head_dim: usize,
    /// `linear_conv_kernel_dim` — taps of the depthwise causal conv.
    pub conv_kernel: usize,
    /// RMSNorm epsilon, shared by the input layernorm and the gated output norm.
    pub eps: f32,
}

/// One rank's Gated DeltaNet widths — what the weights and state pools are
/// sized from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GdnWidths {
    /// Query/key heads this rank owns.
    pub key_heads: usize,
    /// Value (state) heads this rank owns.
    pub value_heads: usize,
    /// `key_heads * key_head_dim` — the width of each of `q` and `k`.
    pub key_size: usize,
    /// `value_heads * value_head_dim` — the width of `v`, `z` and the core output.
    pub value_size: usize,
    /// `2 * key_size + value_size` — the packed `q|k|v` the conv runs over.
    pub conv_dim: usize,
}

impl GatedDeltaNetConfig {
    /// This rank's widths under `spec`. Heads are sharded per projection, so
    /// `tp` must divide both head counts.
    pub fn widths(&self, spec: ParallelSpec) -> GdnWidths {
        let key_heads = spec.shard(self.key_heads);
        let value_heads = spec.shard(self.value_heads);
        let key_size = key_heads * self.key_head_dim;
        let value_size = value_heads * self.value_head_dim;
        GdnWidths { key_heads, value_heads, key_size, value_size, conv_dim: 2 * key_size + value_size }
    }
}

/// A Gated DeltaNet layer's weights, at this rank's shard.
///
/// Column-parallel weights are cut per projection segment, so a rank's
/// `in_proj_qkvz` holds its own `q | k | v | z` heads and `conv1d` its
/// `q | k | v` channels — the loader slices each segment separately rather than taking a
/// contiguous row range of the fused tensor.
#[derive(Clone, Copy)]
pub struct LinearAttentionWeights<'w> {
    /// `input_layernorm` `[hidden]`, zero-centred (applied as `1 + w`).
    pub input_norm: TensorRef<'w>,
    /// Fused `[q | k | v | z]`, `[conv_dim + value_size, hidden]`.
    pub in_proj_qkvz: Weight<'w>,
    /// Fused raw `[b | a]` gates, `[2 * value_heads, hidden]`, plain float.
    pub in_proj_ba: Weight<'w>,
    /// `conv1d.weight` `[conv_dim, conv_kernel]` (the checkpoint's unit axis
    /// dropped), in the activation dtype.
    pub conv1d: TensorRef<'w>,
    /// `A_log` `[value_heads]` `f32`.
    pub a_log: TensorRef<'w>,
    /// `dt_bias` `[value_heads]` `f32`.
    pub dt_bias: TensorRef<'w>,
    /// The gated output norm's weight `[value_head_dim]`, applied as is.
    pub norm: TensorRef<'w>,
    /// `out_proj` `[hidden, value_size]`, row-parallel.
    pub out_proj: Weight<'w>,
}

/// Qwen3.5's linear-attention sub-layer: `input_layernorm` → `in_proj_*` →
/// causal conv (+SiLU) over `q|k|v` → L2-normed `q`/`k` → gated delta-rule scan
/// → `RMSNormGated(·, z)` → `out_proj`.
///
/// Produces `[tokens, hidden]`. Under tensor parallelism the heads are sharded
/// and `out_proj` is row-parallel, so the ranks' partials are summed by the
/// all-reduce epilogue — the same epilogue as
/// [`GatedAttention`](super::GatedAttention).
pub struct Qwen3GatedDeltaNet<'w> {
    pub(super) segments: Vec<Box<dyn Segment + 'w>>,
}

impl<'w> Qwen3GatedDeltaNet<'w> {
    /// `state_index` selects this layer's pools in [`LinearAttnInputs::layers`].
    pub fn new(weights: LinearAttentionWeights<'w>, cfg: GatedDeltaNetConfig, state_index: usize) -> Self {
        let LinearAttentionWeights { input_norm, in_proj_qkvz, in_proj_ba, conv1d, a_log, dt_bias, norm, out_proj } = weights;
        let segments: Vec<Box<dyn Segment>> = vec![
            Box::new(Project { cfg, input_norm, in_proj_qkvz, in_proj_ba }),
            Box::new(Conv { cfg, state_index, conv1d }),
            Box::new(Prepare { cfg, state_index, a_log, dt_bias }),
            Box::new(Scan { cfg, state_index, a_log, dt_bias }),
            Box::new(ProjectOut { cfg, norm, out_proj }),
        ];
        Self { segments }
    }
}

/// A writable view of a state pool lent through the shared [`Inputs`].
///
/// The pools are updated in place by design, but `Inputs` is borrowed by every
/// layer, so it carries them as [`TensorRef`]. Each layer touches only its own
/// pools (indexed by `state_index`), and within them only the batch's slots, so
/// no two launches write the same bytes.
fn pool_mut(t: TensorRef<'_>) -> TensorMut<'_> {
    TensorMut { ptr: t.ptr, desc: t.desc, device: t.device, lifetime: PhantomData }
}

/// `t`'s bytes re-described as the contiguous `dims` — the packed memory already
/// is that tensor, so only the descriptor changes (`reshape` is not implemented
/// in the kernel contract).
fn redescribe<'t>(t: &'t Tensor<'_>, dims: &[usize]) -> TensorRef<'t> {
    let mut strides = [1isize; 3];
    for i in (0..dims.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * dims[i + 1] as isize;
    }
    TensorRef {
        ptr: t.ptr(),
        desc: t.desc().as_strided(dims, &strides[..dims.len()]).contiguous(),
        device: t.device(),
        lifetime: PhantomData,
    }
}

/// `t` with its bytes read as the contiguous `dims`: only the descriptor changes.
fn reshaped<'f>(t: Tensor<'f>, dims: &[usize]) -> Tensor<'f> {
    let r = redescribe(&t, dims);
    Tensor::from_parts(r.ptr, r.desc, r.device)
}

/// A `[tokens, heads, head_dim]` view of the row-strided window `t` (`[tokens, heads ·
/// head_dim]`, rows a fixed stride apart, each packed), for an op that takes a
/// strided operand.
fn head_rows<'t>(t: &'t Tensor<'_>, heads: usize, head_dim: usize) -> TensorRef<'t> {
    let tokens = t.desc().shape.dims[0];
    let row = t.desc().row_stride().expect("a port holds a row-strided window") as isize;
    TensorRef {
        ptr: t.ptr(),
        desc: t.desc().as_strided(&[tokens, heads, head_dim], &[row, head_dim as isize, 1]),
        device: t.device(),
        lifetime: PhantomData,
    }
}

// Ports between the segments.
const QKV: &str = "gdn.qkv";
const Z: &str = "gdn.z";
const B: &str = "gdn.b";
const A: &str = "gdn.a";
const CORE: &str = "gdn.core";
const Q: &str = "gdn.q";
const K: &str = "gdn.k";
const V: &str = "gdn.v";
const G: &str = "gdn.g";
const BETA: &str = "gdn.beta";

impl Module for Qwen3GatedDeltaNet<'_> {
    fn segments(&self) -> &[Box<dyn Segment + '_>] {
        &self.segments
    }

    fn name(&self) -> &str {
        "qwen3_gated_deltanet"
    }
}

/// The batch's state binding and sequence boundaries for this layer: the slot
/// table, this layer's pools, and the attention batch's query `indptr` as the
/// `cu_seqlens` the kernels take.
fn binding<'i>(
    state_index: usize,
    inputs: &'i Inputs<'i>,
    tokens: usize,
) -> Result<(&'i LinearAttnInputs<'i>, &'i LinearLayerState<'i>, GatedDeltaRagged<'i>)> {
    const OP: &str = "qwen3_gated_deltanet";
    let linear_in = inputs.linear.as_ref().ok_or_else(|| KernelError::InvalidArgument {
        op: OP,
        detail: "a linear-attention layer needs `Inputs::linear`".into(),
    })?;
    let pools = linear_in.layers.get(state_index).ok_or_else(|| KernelError::InvalidArgument {
        op: OP,
        detail: format!(
            "state_index {} out of range for {} linear-attention layers",
            state_index,
            linear_in.layers.len()
        ),
    })?;
    let cu = inputs.queries;
    let ragged = GatedDeltaRagged {
        cu_seqlens_host: cu,
        cu_seqlens: inputs.qo_indptr,
        num_sequences: cu.len().saturating_sub(1) as u32,
        total_tokens: tokens as u32,
    };
    Ok((linear_in, pools, ragged))
}

struct Project<'w> {
    cfg: GatedDeltaNetConfig,
    input_norm: TensorRef<'w>,
    in_proj_qkvz: Weight<'w>,
    in_proj_ba: Weight<'w>,
}

impl Segment for Project<'_> {
    fn run<'f>(&self, h: &Tensor<'f>, frame: &'f Frame<'f>, ctx: &Ctx<'_>, inputs: &Inputs<'_>) -> Result<()> {
        let cfg = self.cfg;
        let GdnWidths { value_heads, value_size, conv_dim, .. } = cfg.widths(ctx.spec);
        let gemm_ws = layer_gemm_workspace(ctx.exec, frame);

        // The fused projections' outputs, with FP8 block scales kept attached to the
        // resident weights the loader produced.
        let n = gemma_rms_norm(ctx.exec, frame, h, self.input_norm, cfg.eps)?;
        // The b/a projection is a few SMs' worth of work that needs nothing from the
        // q/k/v/z one, so a decode step runs it on the second stream beside it and
        // does not wait for it. It is enqueued after the big GEMM, which therefore
        // starts first. A prefill step keeps both on one stream: it is launch-bound,
        // and the fork and join cost the host more than the overlap saves.
        let decode = inputs.graph.is_some_and(|mode| mode.uniform_q_len == 1);
        let side = ctx.aux.filter(|_| decode && h.desc().shape.dims[0] <= SHARED_STREAM_TOKENS);
        if let Some(aux) = side {
            aux.wait_for(ctx.exec)?;
        }
        let qkvz = linear(ctx.exec, frame, gemm_ws, n.as_ref(), self.in_proj_qkvz, ctx.capabilities)?;
        let ba = match side {
            Some(aux) => {
                let ws = gemm_workspace(aux, frame);
                linear(aux, frame, ws, n.as_ref(), self.in_proj_ba, ctx.capabilities)?
            }
            None => linear(ctx.exec, frame, gemm_ws, n.as_ref(), self.in_proj_ba, ctx.capabilities)?,
        };
        if let Some(aux) = side {
            ctx.exec.wait_for(aux)?;
        }
        // The four parts stay where the projections put them: each is a window of its
        // output (rows a fixed stride apart), and the ops that read them take that.
        let qkv = window(qkvz.as_ref().slice(1, DimRange { start: 0, end: conv_dim }));
        let z = window(qkvz.as_ref().slice(1, DimRange { start: conv_dim, end: conv_dim + value_size }));
        let b = window(ba.as_ref().slice(1, DimRange { start: 0, end: value_heads }));
        let a = window(ba.as_ref().slice(1, DimRange { start: value_heads, end: 2 * value_heads }));

        frame.put(QKV, qkv);
        frame.put(Z, z);
        frame.put(B, b);
        frame.put(A, a);
        Ok(())
    }
}

struct Conv<'w> {
    cfg: GatedDeltaNetConfig,
    state_index: usize,
    conv1d: TensorRef<'w>,
}

impl Segment for Conv<'_> {
    fn capture_profile(&self) -> SegmentCaptureProfile {
        SegmentCaptureProfile { requires_query_len_bound: true, ..Default::default() }
    }

    /// Depthwise causal conv (+SiLU) over the packed `q|k|v`, seeded from and
    /// writing back to each sequence's rolling window. The slots are zeroed on
    /// allocation, so seeding is always right — a fresh request's window is all
    /// zeros.
    fn run<'f>(&self, h: &Tensor<'f>, frame: &'f Frame<'f>, ctx: &Ctx<'_>, inputs: &Inputs<'_>) -> Result<()> {
        let tokens = h.desc().shape.dims[0];
        let dtype = h.desc().dtype;
        let GdnWidths { key_size, value_size, .. } = self.cfg.widths(ctx.spec);
        let (linear_in, pools, ragged) = binding(self.state_index, inputs, tokens)?;
        let qkv = frame.take(QKV)?;
        // The convolved `q | k | v` goes straight into three tensors, so nothing has to cut
        // them out of one afterwards.
        let (mut q, mut k, mut v) =
            (frame.tensor(dtype, &[tokens, key_size]), frame.tensor(dtype, &[tokens, key_size]), frame.tensor(dtype, &[tokens, value_size]));
        let out = CausalConv1dOut::Split { q: q.as_mut(), k: k.as_mut(), v: v.as_mut() };
        let data = CausalConv1dData { x: qkv.as_ref(), weight: self.conv1d, out };
        let state = CausalConv1dState {
            pool: pool_mut(pools.conv),
            state_indices: linear_in.slots,
            state_indices_host: linear_in.slots_host,
            pool_size: linear_in.pool_size,
        };
        let mut opts = CausalConv1dOpts::default();
        opts.use_initial_state = true;
        opts.silu = true;
        opts.max_seq_len_bound = inputs.query_len_bound();
        ctx.exec.causal_conv1d(&ragged, &data, state, &opts)?;
        frame.put(Q, q);
        frame.put(K, k);
        frame.put(V, v);
        Ok(())
    }
}

struct Prepare<'w> {
    cfg: GatedDeltaNetConfig,
    state_index: usize,
    a_log: TensorRef<'w>,
    dt_bias: TensorRef<'w>,
}

impl Segment for Prepare<'_> {
    /// Views the conv's `q`, `k`, `v` per head, normalises `q` and `k`, and — when the
    /// scan will be the chunked prefill kernel — forms its gates. Every launch is
    /// elementwise over tokens: nothing here reads the batch's lengths.
    fn run<'f>(&self, h: &Tensor<'f>, frame: &'f Frame<'f>, ctx: &Ctx<'_>, inputs: &Inputs<'_>) -> Result<()> {
        let cfg = self.cfg;
        let tokens = h.desc().shape.dims[0];
        let (kd, vd) = (cfg.key_head_dim, cfg.value_head_dim);
        let GdnWidths { key_heads, value_heads, .. } = cfg.widths(ctx.spec);
        let mut q = reshaped(frame.take(Q)?, &[tokens, key_heads, kd]);
        let mut k = reshaped(frame.take(K)?, &[tokens, key_heads, kd]);
        let v = reshaped(frame.take(V)?, &[tokens, value_heads, vd]);

        // Per-head L2 norm of `q`/`k`, in place; the query's `1/√K` attention
        // scale is folded into its norm, so the scan applies none.
        {
            let (o, x) = q.as_inout();
            ctx.exec.l2_norm(o, x, L2_EPS, 1.0 / (kd as f32).sqrt())?;
        }
        {
            let (o, x) = k.as_inout();
            ctx.exec.l2_norm(o, x, L2_EPS, 1.0)?;
        }

        let (a, b) = (frame.take(A)?, frame.take(B)?);
        let (_, _, ragged) = binding(self.state_index, inputs, tokens)?;
        if tokens == ragged.num_sequences as usize {
            // One token per sequence (decode, or a one-token chunk — the same
            // step): the recurrent update takes the raw `a`/`b` and forms the
            // gates in-kernel, so no separate gating launch.
            frame.put(A, a);
            frame.put(B, b);
        } else {
            // Gating: α = exp(-exp(A_log) · softplus(a + dt_bias)), β = σ(b), in f32.
            let mut g = frame.tensor(DType::F32, &[tokens, value_heads]);
            let mut beta = frame.tensor(DType::F32, &[tokens, value_heads]);
            let gating = GdnGatingData {
                a: a.as_ref(),
                b: b.as_ref(),
                a_log: self.a_log,
                dt_bias: self.dt_bias,
                g: g.as_mut(),
                beta: beta.as_mut(),
            };
            ctx.exec.gdn_gating(&gating)?;
            frame.put(G, g);
            frame.put(BETA, beta);
        }
        frame.put(Q, q);
        frame.put(K, k);
        frame.put(V, v);
        Ok(())
    }
}

struct Scan<'w> {
    cfg: GatedDeltaNetConfig,
    state_index: usize,
    a_log: TensorRef<'w>,
    dt_bias: TensorRef<'w>,
}

impl Segment for Scan<'_> {
    fn capture_profile(&self) -> SegmentCaptureProfile {
        SegmentCaptureProfile { requires_query_len_bound: true, ..Default::default() }
    }

    /// The gated delta rule, seeded from and writing back to each sequence's
    /// recurrent state.
    fn run<'f>(&self, h: &Tensor<'f>, frame: &'f Frame<'f>, ctx: &Ctx<'_>, inputs: &Inputs<'_>) -> Result<()> {
        let cfg = self.cfg;
        let tokens = h.desc().shape.dims[0];
        let dtype = h.desc().dtype;
        let (kd, vd) = (cfg.key_head_dim, cfg.value_head_dim);
        let GdnWidths { key_heads, value_heads, .. } = cfg.widths(ctx.spec);
        let (linear_in, pools, ragged) = binding(self.state_index, inputs, tokens)?;
        let (q, k, v) = (frame.take(Q)?, frame.take(K)?, frame.take(V)?);

        let shape = GatedDeltaShape {
            num_q_heads: key_heads as u32,
            num_k_heads: key_heads as u32,
            num_v_heads: value_heads as u32,
            head_k_dim: kd as u32,
            head_v_dim: vd as u32,
        };
        let state = GatedDeltaState {
            pool: pool_mut(pools.ssm),
            state_indices: linear_in.slots,
            state_indices_host: linear_in.slots_host,
            pool_size: linear_in.pool_size,
        };
        let mut core = frame.tensor(dtype, &[tokens, value_heads, vd]);
        if tokens == ragged.num_sequences as usize {
            let (a, b) = (frame.take(A)?, frame.take(B)?);
            let data = GatedDeltaDecodeData {
                q: q.as_ref(),
                k: k.as_ref(),
                v: v.as_ref(),
                out: core.as_mut(),
                a: a.as_ref(),
                b: b.as_ref(),
                a_log: self.a_log,
                dt_bias: self.dt_bias,
            };
            ctx.exec.gated_delta_decode(&shape, &data, state)?;
        } else {
            let (g, beta) = (frame.take(G)?, frame.take(BETA)?);
            let data = GatedDeltaPrefillData {
                q: q.as_ref(),
                k: k.as_ref(),
                v: v.as_ref(),
                g: g.as_ref(),
                beta: beta.as_ref(),
                out: core.as_mut(),
            };
            let mut opts = GatedDeltaPrefillOpts::default();
            opts.use_initial_state = true;
            opts.max_seq_len_bound = inputs.query_len_bound();
            let ws = scratch(frame, ctx.exec.gated_delta_prefill_workspace_size(&shape, q.desc().dtype, tokens));
            ctx.exec.gated_delta_prefill(&shape, &ragged, &data, state, &opts, ws)?;
        }
        frame.put(CORE, core);
        Ok(())
    }
}

struct ProjectOut<'w> {
    cfg: GatedDeltaNetConfig,
    norm: TensorRef<'w>,
    out_proj: Weight<'w>,
}

impl Segment for ProjectOut<'_> {
    fn run<'f>(&self, h: &Tensor<'f>, frame: &'f Frame<'f>, ctx: &Ctx<'_>, _inputs: &Inputs<'_>) -> Result<()> {
        let cfg = self.cfg;
        let dims = h.desc().shape;
        let (tokens, hidden) = (dims.dims[0], dims.dims[1]);
        let vd = cfg.value_head_dim;
        let GdnWidths { value_heads, value_size, .. } = cfg.widths(ctx.spec);
        let gemm_ws = layer_gemm_workspace(ctx.exec, frame);
        let mut core = frame.take(CORE)?;
        let z = frame.take(Z)?;

        // RMSNormGated per head, in place: `norm(core) · w · silu(z)`, with `z` viewed as the
        // core's `[tokens, HV, V]` where the in-projection left it.
        {
            let gate = head_rows(&z, value_heads, vd);
            let (o, x) = core.as_inout();
            ctx.exec.rms_norm_gated(o, x, gate, self.norm, cfg.eps)?;
        }

        // out_proj: `[tokens, value_size]` back to the residual width.
        // Row-parallel, so the ranks' partials are summed by the all-reduce.
        let flat = redescribe(&core, &[tokens, value_size]);
        let out = linear(ctx.exec, frame, gemm_ws, flat, self.out_proj, ctx.capabilities)?;
        debug_assert_eq!(
            out.desc().shape.dims[1],
            hidden,
            "out_proj must map the value heads back to the residual width `hidden`",
        );

        let out = if ctx.spec.tp > 1 {
            all_reduce(ctx.exec, ctx.groups.tp.expect("tp>1 requires a TP communicator in Ctx"), out)?
        } else {
            out
        };
        frame.put(OUT, out);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::sync::Arc;

    use hal_api::backend::KernelBackend;
    use hal_api::device::{DeviceId, OpGroup};
    use hal_api::element::bf16;
    use hal_api::ops::collective::{CommId, Communicator};
    use hal_api::ops::position::RopeParams;
    use hal_api::{Executor, Registry};

    use crate::nn::blocks::{contiguous, TransformerLayer, TokenMixer};
    use crate::config::DecoderConfig;
    use crate::nn::blocks::MlpWeights;
    use crate::nn::{ForwardBatch, LinearAttnInputs, LinearLayerState};
    use crate::tensor_mem::DeviceArena;
    use crate::testutil::{download, download_bf16, placeholder_fp8_weight, tiny_moe, upload, upload_bf16, upload_i32, view};

    /// Tokens the test runs (one request).
    const T: usize = 4;

    /// Records the op name of everything the executor issues.
    #[derive(Default)]
    struct OpCounter(std::sync::Mutex<Vec<&'static str>>);

    impl hal_api::trace::OpTrace for OpCounter {
        fn on_launch(&self, call: &hal_api::trace::OpCall<'_>) {
            self.0.lock().unwrap().push(call.op);
        }
    }

    /// A Qwen3.5 linear-attention layer's knobs, from the checkpoint's
    /// `text_config`: 16 key heads and 32 value heads of 128 lanes, a 4-tap conv.
    fn cfg() -> GatedDeltaNetConfig {
        GatedDeltaNetConfig {
            hidden: 2048,
            key_heads: 16,
            key_head_dim: 128,
            value_heads: 32,
            value_head_dim: 128,
            conv_kernel: 4,
            eps: 1e-6,
        }
    }

    /// The batch stub plans a paged prefill too, so it needs a decoder config;
    /// any valid attention shape will do (the GDN layer never reads it).
    fn decoder() -> DecoderConfig {
        DecoderConfig {
            hidden: 2048,
            qo_heads: 16,
            kv_heads: 2,
            head_dim: 256,
            page_size: 16,
            eps: 1e-6,
            rope: RopeParams { rotary_dim: 64, rope_theta: 1e7, rope_scale: 1.0, interleave: false },
            attn_output_gate: true,
        }
    }

    #[test]
    fn gated_deltanet_single_card() {
        exercise(ParallelSpec::single(), false);
    }

    #[test]
    fn gdn_decoder_layer_single_card() {
        exercise(ParallelSpec::single(), true);
    }

    #[test]
    fn gated_deltanet_under_tp2() {
        exercise(ParallelSpec::tp(2), false);
    }

    fn exercise(spec: ParallelSpec, with_mlp: bool) {
        crate::register();
        let Ok(backend) = Registry::global().select_best() else {
            eprintln!("no backend; skipping");
            return;
        };
        let devices = backend.devices().unwrap_or_default();
        let Some(&probe_dev) = devices.first() else {
            eprintln!("no device on this host; skipping");
            return;
        };
        let probe = backend.open(probe_dev).expect("open probe context");
        // `Attention` only for the batch stub's prefill plan.
        for g in [
            OpGroup::Norm,
            OpGroup::Matmul,
            OpGroup::Quant,
            OpGroup::Transform,
            OpGroup::LinearAttention,
            OpGroup::Attention,
        ] {
            if !probe.capabilities().op_groups.contains(&g) {
                eprintln!("backend missing {g:?}; skipping");
                return;
            }
        }
        let comm_id: Option<CommId> = if spec.tp > 1 {
            if !probe.capabilities().op_groups.contains(&OpGroup::Collective) {
                eprintln!("backend has no Collective group; skipping tp>1");
                return;
            }
            let provider = probe.comm_provider().expect("Collective implies a comm_provider");
            Some(provider.new_comm_id().unwrap())
        } else {
            None
        };
        drop(probe);

        let tp = spec.tp.max(1) as usize;
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..tp)
                .map(|rank| {
                    let backend = backend.clone();
                    let device = devices[rank % devices.len()];
                    scope.spawn(move || run_rank(backend, device, spec, rank as i32, comm_id, with_mlp))
                })
                .collect();
            for h in handles {
                h.join().expect("rank thread panicked");
            }
        });
    }

    /// One tensor-parallel rank: stage this rank's weight shard and zeroed state
    /// pools, size the arena by a dry run of the layer, then run it for real in
    /// exactly that much memory.
    fn run_rank(
        backend: Arc<dyn KernelBackend>,
        device: DeviceId,
        spec: ParallelSpec,
        rank: i32,
        comm_id: Option<CommId>,
        with_mlp: bool,
    ) {
        let ctx = backend.open(device).expect("open device context");
        let comm: Option<Arc<dyn Communicator>> = comm_id.map(|id| {
            let provider = ctx.comm_provider().expect("collective-capable backend");
            provider
                .create_communicator(spec.tp as i32, rank, &id)
                .expect("join communicator")
        });
        let stream = ctx.default_stream().clone();

        let c = cfg();
        let wd = c.widths(spec);
        assert_eq!(wd.conv_dim, 2 * wd.key_size + wd.value_size);
        let (h, hv, vd, taps) = (c.hidden, wd.value_heads, c.value_head_dim, c.conv_kernel);

        // Weights, the state pools and the slot table are persistent — they
        // outlive the per-forward frame, and the dry run cannot stage them.
        let persistent = DeviceArena::with_capacity(ctx.clone(), persistent_bytes(&c, spec)).unwrap();
        let pf = persistent.frame();
        let staged_bf16 = |dims: &[usize], f: &dyn Fn(usize) -> f32| {
            let t = pf.tensor(DType::Bf16, dims);
            let v: Vec<f32> = (0..dims.iter().product()).map(f).collect();
            upload_bf16(&ctx, &*stream, t.ptr(), &v);
            t
        };
        let staged_f32 = |dims: &[usize], f: &dyn Fn(usize) -> f32| {
            let t = pf.tensor(DType::F32, dims);
            let v: Vec<f32> = (0..dims.iter().product()).map(f).collect();
            upload(&ctx, &*stream, t.ptr(), &v);
            t
        };
        let input_norm = staged_bf16(&[h], &|_| 0.0);
        let ba_w = staged_bf16(&[2 * hv, h], &|i| ((i as f32) * 0.01).sin() * 0.02);
        let conv1d = staged_bf16(&[wd.conv_dim, taps], &|i| 0.25 - 0.05 * (i % taps) as f32);
        let a_log = staged_f32(&[hv], &|_| 0.0);
        let dt_bias = staged_f32(&[hv], &|_| 1.0);
        let norm = staged_bf16(&[vd], &|_| 1.0);
        // Zeroed on allocation: a fresh request's window and state are all zeros.
        let conv_pool = staged_bf16(&[1, wd.conv_dim, taps - 1], &|_| 0.0);
        let ssm_pool = staged_f32(&[1, hv, vd, c.key_head_dim], &|_| 0.0);
        let slots = pf.tensor(DType::I32, &[1]);
        upload_i32(&ctx, &*stream, slots.ptr(), &[0]);
        let positions = pf.tensor(DType::I32, &[T]);
        upload_i32(&ctx, &*stream, positions.ptr(), &(0..T as i32).collect::<Vec<_>>());

        let mlp_norm = staged_bf16(&[h], &|_| 0.0);
        let moe = tiny_moe(&|d| staged_bf16(d, &|i| ((i as f32) * 0.013).sin() * 0.02), h);
        let layer = Qwen3GatedDeltaNet::new(
            LinearAttentionWeights {
                input_norm: view(&input_norm),
                in_proj_qkvz: placeholder_fp8_weight(&pf, wd.conv_dim + wd.value_size, h),
                in_proj_ba: Weight::Float(view(&ba_w)),
                conv1d: view(&conv1d),
                a_log: view(&a_log),
                dt_bias: view(&dt_bias),
                norm: view(&norm),
                out_proj: placeholder_fp8_weight(&pf, h, wd.value_size),
            },
            c,
            0,
        );
        // Either the bare mixer, or the whole decoder layer (mixer + residual +
        // MLP + residual) around it.
        let decoder_layer;
        let module: &dyn Module = if with_mlp {
            decoder_layer = TransformerLayer::new(
                Some(TokenMixer::Linear(layer)), MlpWeights { norm: view(&mlp_norm), moe }, decoder(), 1,
            );
            &decoder_layer
        } else {
            &layer
        };
        let states = [LinearLayerState { conv: view(&conv_pool), ssm: view(&ssm_pool) }];
        let slots_host = [0i32];
        let linear_in = LinearAttnInputs { slots_host: &slots_host, slots: slots.ptr(), pool_size: 1, layers: &states };

        let forward = |frame: &Frame<'_>, cx: &Ctx<'_>| -> Result<()> {
            let hidden = frame.tensor(DType::Bf16, &[T, h]);
            let batch = ForwardBatch::stub_single_request(frame, cx, &decoder(), positions.as_ref(), T)?
                .with_linear(linear_in);
            let inputs = batch.inputs(cx)?;
            let out = module.forward(&hidden, frame, cx, &inputs)?;
            assert_eq!(&out.desc().shape.dims[..2], &[T, h], "hidden shape preserved");
            assert_eq!(out.desc().dtype, DType::Bf16, "activation dtype preserved");
            Ok(())
        };

        let mut exec = Executor::new(ctx.clone(), stream.clone());
        let counter = Arc::new(OpCounter::default());
        exec.add_post_hook(counter.clone());

        // Pass 1 — size the per-forward arena with a dry run.
        exec.set_sizing(true);
        let (bytes, pinned) = {
            let counting = DeviceArena::counting(ctx.device(), ctx.allocator().preferred_alignment());
            {
                let frame = counting.frame();
                let cx = Ctx { exec: &exec, aux: None, spec, groups: crate::nn::GroupRefs { tp: comm.as_deref() }, capabilities: ctx.capabilities() };
                forward(&frame, &cx).expect("dry-run sizing of the GDN layer");
            }
            (counting.high_water(), counting.pinned_high_water())
        };
        assert!(bytes > 0, "[rank {rank}] a non-trivial forward must need some memory");

        // Pass 2 — the real run, in exactly the measured capacity.
        exec.set_sizing(false);
        let arena = DeviceArena::with_pinned(ctx.clone(), bytes, pinned).unwrap();
        {
            let frame = arena.frame();
            let cx = Ctx { exec: &exec, aux: None, spec, groups: crate::nn::GroupRefs { tp: comm.as_deref() }, capabilities: ctx.capabilities() };
            forward(&frame, &cx).expect("GDN layer runs end-to-end");
        }
        assert_eq!(arena.high_water(), bytes, "[rank {rank}] the real run's peak matches the dry run");

        let ops = counter.0.lock().unwrap();
        let mut expected = vec![
            "gemma_rms_norm",
            "quantize",
            "quant_gemm",
            "gemm",
            "causal_conv1d",
            "l2_norm",
            "gdn_gating",
            "gated_delta_prefill",
            "rms_norm_gated",
        ];
        if with_mlp {
            expected.extend(["moe_topk_softmax", "moe_permute", "grouped_gemm", "silu_and_mul", "moe_unpermute"]);
        }
        if spec.tp > 1 {
            expected.push("all_reduce");
        }
        for op in expected {
            assert!(ops.contains(&op), "[rank {rank}] layer issued `{op}`: {ops:?}");
        }
        // Every operand is read where the projection or the conv wrote it: no repack.
        assert!(!ops.contains(&"materialize"), "[rank {rank}] the layer repacks nothing: {ops:?}");
        // Fused qkvz and out_proj; the MoE's bf16 router uses float `gemm`, its
        // experts `grouped_gemm`.
        let fp8_gemms = ops.iter().filter(|&&o| o == "quant_gemm").count();
        assert_eq!(fp8_gemms, 2, "[rank {rank}] FP8 GEMMs: {ops:?}");
        // The pipeline order: conv before the scan, the scan before its norm.
        let at = |op: &str| ops.iter().position(|&o| o == op).unwrap();
        assert!(at("causal_conv1d") < at("gated_delta_prefill"));
        assert!(at("gdn_gating") < at("gated_delta_prefill"));
        assert!(at("gated_delta_prefill") < at("rms_norm_gated"));
    }

    /// Bytes the persistent arena holds: this rank's weight shard, its state
    /// pools (one slot) and the batch's slot table / positions. The slack covers
    /// the arena's per-tensor alignment.
    fn persistent_bytes(c: &GatedDeltaNetConfig, spec: ParallelSpec) -> usize {
        let wd = c.widths(spec);
        let h = c.hidden;
        let fp8 = |n: usize, k: usize| n * k + 4 * (n.div_ceil(128) * k.div_ceil(128));
        let weights = 2 * h
            + 2 * 2 * wd.value_heads * h
            + 2 * wd.conv_dim * c.conv_kernel
            + 2 * 4 * wd.value_heads
            + 2 * c.value_head_dim
            + fp8(wd.conv_dim + wd.value_size, h)
            + fp8(h, wd.value_size);
        let pools = 2 * wd.conv_dim * (c.conv_kernel - 1) + 4 * wd.value_heads * c.value_head_dim * c.key_head_dim;
        // The MLP's pre-norm plus `tiny_moe`'s bf16 router and experts.
        let moe = 2 * h + 100 * h;
        weights + moe + pools + 4 * (1 + T) + 64 * 40
    }

    // ── numerics: the layer against a host oracle ────────────────────────────

    /// A small layer for the oracle check — the checkpoint's head grouping (two
    /// value heads per key head) and its 128-wide keys and values (the only head
    /// width the CUDA prefill kernel runs), with few heads and a small hidden
    /// size so a scalar host mirror still runs instantly.
    fn small_cfg() -> GatedDeltaNetConfig {
        GatedDeltaNetConfig {
            hidden: 64,
            key_heads: 2,
            key_head_dim: 128,
            value_heads: 4,
            value_head_dim: 128,
            conv_kernel: 4,
            eps: 1e-6,
        }
    }

    /// What a bf16 store does to an f32 value.
    fn r(x: f32) -> f32 {
        bf16::from_f32(x).to_f32()
    }

    /// A deterministic, bf16-representable fill.
    fn wave(n: usize, freq: f32, amp: f32) -> Vec<f32> {
        (0..n).map(|i| r((i as f32 * freq).sin() * amp)).collect()
    }

    /// `x · wᵀ` for `x: [m, k]`, `w: [n, k]`: f32-accumulated, stored as bf16.
    fn host_linear(x: &[f32], w: &[f32], k: usize) -> Vec<f32> {
        let (m, n) = (x.len() / k, w.len() / k);
        let mut out = vec![0.0; m * n];
        for row in 0..m {
            for ni in 0..n {
                let mut acc = 0.0f32;
                for c in 0..k {
                    acc += x[row * k + c] * w[ni * k + c];
                }
                out[row * n + ni] = r(acc);
            }
        }
        out
    }

    /// Sum of squares, accumulated in order (as the reference norms do).
    fn sum_sq(x: &[f32]) -> f32 {
        x.iter().fold(0.0, |s, v| s + v * v)
    }

    /// The reference gating: `α = exp(−exp(A_log)·softplus(a + dt_bias))`, `β = σ(b)`.
    fn gates(a: f32, b: f32, a_log: f32, dt_bias: f32) -> (f32, f32) {
        let x = a + dt_bias;
        let softplus = x.max(0.0) + (-x.abs()).exp().ln_1p();
        ((-a_log.exp() * softplus).exp(), 1.0 / (1.0 + (-b).exp()))
    }

    /// `got ≈ want` to `tol` of `want`'s peak magnitude, which must be
    /// non-trivial so the check cannot pass vacuously.
    fn assert_close(what: &str, got: &[f32], want: &[f32], tol: f32) {
        assert_eq!(got.len(), want.len(), "{what}: length");
        let peak = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        assert!(peak > 1e-3, "{what}: reference is trivially small ({peak})");
        let (i, err) = got
            .iter()
            .zip(want)
            .map(|(g, w)| (g - w).abs())
            .enumerate()
            .fold((0, 0.0f32), |best, (i, e)| if e > best.1 || e.is_nan() { (i, e) } else { best });
        assert!(
            err <= tol * peak,
            "{what}: max |Δ| {err} at {i} (got {}, want {}), peak {peak}",
            got[i],
            want[i]
        );
    }
    /// The layer's weights as host values (each already bf16-representable
    /// where the device stores bf16).
    struct HostWeights {
        input_norm: Vec<f32>,
        qkv: Vec<f32>,
        z: Vec<f32>,
        a: Vec<f32>,
        b: Vec<f32>,
        conv1d: Vec<f32>,
        a_log: Vec<f32>,
        dt_bias: Vec<f32>,
        norm: Vec<f32>,
        out: Vec<f32>,
    }

    impl HostWeights {
        /// Deterministic weights scaled so every stage stays O(1) — the gates
        /// land mid-range, so neither the decay nor the write strength saturates.
        fn new(c: &GatedDeltaNetConfig, wd: &GdnWidths) -> Self {
            let h = c.hidden;
            Self {
                input_norm: wave(h, 0.37, 0.2),
                qkv: wave(wd.conv_dim * h, 0.013, 0.25),
                z: wave(wd.value_size * h, 0.029, 0.25),
                a: wave(wd.value_heads * h, 0.071, 0.1),
                b: wave(wd.value_heads * h, 0.053, 0.1),
                conv1d: wave(wd.conv_dim * c.conv_kernel, 0.61, 0.5),
                a_log: (0..wd.value_heads).map(|i| -0.5 + 0.3 * i as f32).collect(),
                dt_bias: (0..wd.value_heads).map(|i| 0.4 - 0.2 * i as f32).collect(),
                norm: (0..c.value_head_dim).map(|i| r(1.0 + 0.05 * (i as f32).cos())).collect(),
                out: wave(h * wd.value_size, 0.017, 0.25),
            }
        }
    }

    /// What the oracle leaves behind: the layer output and the slot's final
    /// conv window / recurrent state, in the pools' layouts.
    struct OracleOut {
        out: Vec<f32>,
        conv: Vec<f32>,
        ssm: Vec<f32>,
    }

    /// The whole layer on the host, one sequence from a zeroed state — a
    /// straight mirror of the reference ops, rounding to bf16 wherever the device
    /// stores an activation.
    fn oracle(c: &GatedDeltaNetConfig, wd: &GdnWidths, w: &HostWeights, x: &[f32]) -> OracleOut {
        let (h, kd, vd, taps) = (c.hidden, c.key_head_dim, c.value_head_dim, c.conv_kernel);
        let (nk, hv, cd) = (wd.key_heads, wd.value_heads, wd.conv_dim);
        let n_tok = x.len() / h;

        // input_layernorm, zero-centred gain.
        let mut n = vec![0.0; x.len()];
        for t in 0..n_tok {
            let row = &x[t * h..(t + 1) * h];
            let inv = 1.0 / (sum_sq(row) / h as f32 + c.eps).sqrt();
            for i in 0..h {
                n[t * h + i] = r(row[i] * inv * (1.0 + w.input_norm[i]));
            }
        }
        let qkv = host_linear(&n, &w.qkv, h);
        let z = host_linear(&n, &w.z, h);
        let a = host_linear(&n, &w.a, h);
        let b = host_linear(&n, &w.b, h);

        // Causal conv + SiLU, rolling a zero-seeded window per channel.
        let wm1 = taps - 1;
        let mut conv = vec![0.0; n_tok * cd];
        let mut window = vec![0.0f32; cd * wm1];
        for ch in 0..cd {
            let win = &mut window[ch * wm1..(ch + 1) * wm1];
            let tap = &w.conv1d[ch * taps..(ch + 1) * taps];
            for t in 0..n_tok {
                let xv = qkv[t * cd + ch];
                let mut acc = tap[wm1] * xv;
                for j in 0..wm1 {
                    acc += tap[j] * win[j];
                }
                acc /= 1.0 + (-acc).exp();
                conv[t * cd + ch] = r(acc);
                win.rotate_left(1);
                win[wm1 - 1] = xv;
            }
        }

        // Split q|k|v per head, L2-normalising q (scaled by 1/√K) and k.
        let l2 = |off: usize, scale: f32| -> Vec<f32> {
            let mut o = vec![0.0; n_tok * nk * kd];
            for t in 0..n_tok {
                for hd in 0..nk {
                    let row = &conv[t * cd + off + hd * kd..][..kd];
                    let inv = scale / (sum_sq(row) + L2_EPS).sqrt();
                    for i in 0..kd {
                        o[(t * nk + hd) * kd + i] = r(row[i] * inv);
                    }
                }
            }
            o
        };
        let q = l2(0, 1.0 / (kd as f32).sqrt());
        let k = l2(wd.key_size, 1.0);
        let v_at = |t: usize, hd: usize, i: usize| conv[t * cd + 2 * wd.key_size + hd * vd + i];
        // The gated delta-rule scan per value head, state `[V][K]` in f32.
        let group = hv / nk;
        let mut ssm = vec![0.0f32; hv * vd * kd];
        let mut core = vec![0.0; n_tok * hv * vd];
        let mut u = vec![0.0f32; vd];
        for hd in 0..hv {
            let s = &mut ssm[hd * vd * kd..(hd + 1) * vd * kd];
            let kh = hd / group;
            for t in 0..n_tok {
                let (alpha, beta) = gates(a[t * hv + hd], b[t * hv + hd], w.a_log[hd], w.dt_bias[hd]);
                let qr = &q[(t * nk + kh) * kd..][..kd];
                let kr = &k[(t * nk + kh) * kd..][..kd];
                for vi in 0..vd {
                    let mut sk = 0.0f32;
                    for ki in 0..kd {
                        s[vi * kd + ki] *= alpha;
                        sk += s[vi * kd + ki] * kr[ki];
                    }
                    u[vi] = v_at(t, hd, vi) - sk;
                }
                for vi in 0..vd {
                    let mut oq = 0.0f32;
                    for ki in 0..kd {
                        s[vi * kd + ki] += beta * u[vi] * kr[ki];
                        oq += s[vi * kd + ki] * qr[ki];
                    }
                    core[(t * hv + hd) * vd + vi] = r(oq);
                }
            }
        }

        // RMSNormGated per head with gate z, then out_proj.
        let mut gated = vec![0.0; core.len()];
        for row in 0..n_tok * hv {
            let xr = &core[row * vd..(row + 1) * vd];
            let inv = 1.0 / (sum_sq(xr) / vd as f32 + c.eps).sqrt();
            for i in 0..vd {
                let g = z[row * vd + i];
                gated[row * vd + i] = r(xr[i] * inv * w.norm[i] * (g / (1.0 + (-g).exp())));
            }
        }
        let out = host_linear(&gated, &w.out, wd.value_size);
        OracleOut { out, conv: window.into_iter().map(r).collect(), ssm }
    }

    /// The layer on the backend matches [`oracle`] — output, conv window and
    /// recurrent state — for one request from a zeroed state, all projections
    /// in bf16 so the device runs exactly the ops the oracle mirrors.
    #[test]
    fn gated_deltanet_matches_host_oracle() {
        crate::register();
        let Ok(backend) = Registry::global().select_best() else {
            eprintln!("no backend; skipping");
            return;
        };
        let Some(&device) = backend.devices().unwrap_or_default().first() else {
            eprintln!("no device on this host; skipping");
            return;
        };
        let ctx = backend.open(device).expect("open device context");
        for g in [OpGroup::Norm, OpGroup::Matmul, OpGroup::Transform, OpGroup::LinearAttention, OpGroup::Attention] {
            if !ctx.capabilities().op_groups.contains(&g) {
                eprintln!("backend missing {g:?}; skipping");
                return;
            }
        }
        let stream = ctx.default_stream().clone();
        let spec = ParallelSpec::single();
        let c = small_cfg();
        let wd = c.widths(spec);
        let (h, hv, vd, kd, taps) = (c.hidden, wd.value_heads, c.value_head_dim, c.key_head_dim, c.conv_kernel);
        let hw = HostWeights::new(&c, &wd);
        let x = wave(T * h, 0.11, 1.0);
        let want = oracle(&c, &wd, &hw, &x);
        // Weights, pools, slot table and the input live past every forward.
        let persistent = DeviceArena::with_capacity(ctx.clone(), 1 << 20).unwrap();
        let pf = persistent.frame();
        let bf = |dims: &[usize], v: &[f32]| {
            let t = pf.tensor(DType::Bf16, dims);
            upload_bf16(&ctx, &*stream, t.ptr(), v);
            t
        };
        let f32s = |dims: &[usize], v: &[f32]| {
            let t = pf.tensor(DType::F32, dims);
            upload(&ctx, &*stream, t.ptr(), v);
            t
        };
        let input_norm = bf(&[h], &hw.input_norm);
        let qkvz_w = bf(&[wd.conv_dim + wd.value_size, h], &[hw.qkv.as_slice(), hw.z.as_slice()].concat());
        let ba_w = bf(&[2 * hv, h], &[hw.b.as_slice(), hw.a.as_slice()].concat());
        let conv1d = bf(&[wd.conv_dim, taps], &hw.conv1d);
        let a_log = f32s(&[hv], &hw.a_log);
        let dt_bias = f32s(&[hv], &hw.dt_bias);
        let norm = bf(&[vd], &hw.norm);
        let out_w = bf(&[h, wd.value_size], &hw.out);
        let conv_pool = bf(&[1, wd.conv_dim, taps - 1], &vec![0.0; wd.conv_dim * (taps - 1)]);
        let ssm_pool = f32s(&[1, hv, vd, kd], &vec![0.0; hv * vd * kd]);
        let slots = pf.tensor(DType::I32, &[1]);
        upload_i32(&ctx, &*stream, slots.ptr(), &[0]);
        let positions = pf.tensor(DType::I32, &[T]);
        upload_i32(&ctx, &*stream, positions.ptr(), &(0..T as i32).collect::<Vec<_>>());
        let input = bf(&[T, h], &x);

        let layer = Qwen3GatedDeltaNet::new(
            LinearAttentionWeights {
                input_norm: view(&input_norm),
                in_proj_qkvz: Weight::Float(view(&qkvz_w)),
                in_proj_ba: Weight::Float(view(&ba_w)),
                conv1d: view(&conv1d),
                a_log: view(&a_log),
                dt_bias: view(&dt_bias),
                norm: view(&norm),
                out_proj: Weight::Float(view(&out_w)),
            },
            c,
            0,
        );
        let states = [LinearLayerState { conv: view(&conv_pool), ssm: view(&ssm_pool) }];
        let slots_host = [0i32];
        let linear_in = LinearAttnInputs { slots_host: &slots_host, slots: slots.ptr(), pool_size: 1, layers: &states };

        // Three forwards over the same request — a one-token step from the zeroed
        // state (the decode kernel), a two-token continuation (the prefill scan
        // seeded from the pools), then one more step (decode again) — so the
        // pieces only match the oracle's unbroken scan if both kernels read and
        // write the pools the same way.
        let mut exec = Executor::new(ctx.clone(), stream.clone());
        let counter = Arc::new(OpCounter::default());
        exec.add_post_hook(counter.clone());
        let mut got = Vec::with_capacity(T * h);
        for (start, len) in [(0, 1), (1, T - 2), (T - 1, 1)] {
            let rows = input.as_ref().slice(0, DimRange { start, end: start + len });
            let pos = positions.as_ref().slice(0, DimRange { start, end: start + len });
            let forward = |frame: &Frame<'_>, cx: &Ctx<'_>| -> Result<Option<Vec<f32>>> {
                let hidden = contiguous(cx.exec, frame, rows)?;
                let batch =
                    ForwardBatch::stub_single_request(frame, cx, &decoder(), pos, len)?.with_linear(linear_in);
                let inputs = batch.inputs(cx)?;
                // A ragged strategy keeps only the two launches
                // that walk the batch's lengths out of any graph.
                let replay: Vec<_> = layer.segments().iter().map(|segment| inputs.segment_replayable(&segment.capture_profile())).collect();
                assert_eq!(replay, [true, false, true, false, true]);
                let out = layer.forward(&hidden, frame, cx, &inputs)?;
                let bytes = len * h * 2;
                let pin = frame.pinned_scratch(bytes);
                cx.exec.copy_d2h(pin.workspace(), out.ptr(), bytes)?;
                cx.exec.synchronize()?;
                cx.exec.read_pinned(pin.workspace(), |host| {
                    Ok(host.chunks_exact(2).map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32()).collect())
                })
            };
            exec.set_sizing(true);
            let (bytes, pinned) = {
                let counting = DeviceArena::counting(ctx.device(), ctx.allocator().preferred_alignment());
                let frame = counting.frame();
                let cx = Ctx { exec: &exec, aux: None, spec, groups: crate::nn::GroupRefs::default(), capabilities: ctx.capabilities() };
                forward(&frame, &cx).expect("dry-run sizing");
                drop(frame);
                (counting.high_water(), counting.pinned_high_water())
            };
            exec.set_sizing(false);
            let arena = DeviceArena::with_pinned(ctx.clone(), bytes, pinned).unwrap();
            let frame = arena.frame();
            let cx = Ctx { exec: &exec, aux: None, spec, groups: crate::nn::GroupRefs::default(), capabilities: ctx.capabilities() };
            got.extend(forward(&frame, &cx).expect("GDN layer runs").expect("real pass downloads"));
        }
        {
            let ops = counter.0.lock().unwrap();
            for op in ["gated_delta_decode", "gated_delta_prefill", "gdn_gating"] {
                assert!(ops.contains(&op), "the chunks exercised `{op}`: {ops:?}");
            }
        }

        assert_close("layer output", &got, &want.out, 2e-2);
        let conv_state = download_bf16(&ctx, &*stream, conv_pool.ptr(), wd.conv_dim * (taps - 1));
        assert_close("conv window", &conv_state, &want.conv, 2e-2);
        let ssm_state = download(&ctx, &*stream, ssm_pool.ptr(), hv * vd * kd);
        assert_close("recurrent state", &ssm_state, &want.ssm, 2e-2);
    }
}
