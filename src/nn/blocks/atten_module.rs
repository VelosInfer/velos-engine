//! Gated full attention: the decoder attention sub-layer (Qwen3.5's, and any
//! model with the same gated / QK-norm attention), assembled the way SGLang's `AttentionLayer.forward` is — input layernorm, then the
//! `forward_prepare_native` QKV pipeline ([`QkvPrepare`]: fused projection →
//! split → QK-norm → RoPE), then a paged-prefill attention over the prepared
//! `q`/`k`/`v`, an optional output gate, and the out-projection.

use core::marker::PhantomData;

use hal_api::Executor;
use hal_api::error::Result;
use hal_api::ops::attention::PagedPrefillData;
use hal_api::ops::transform::PagedKvAppend;
use hal_api::tensor::TensorRef;

use crate::config::DecoderConfig;
use crate::nn::blocks::{all_reduce, gemma_rms_norm, layer_gemm_workspace, linear, AttentionWeights, QkvPrepare};
use crate::nn::{Ctx, Inputs, KvCacheInputs, LayerKv, Module, OUT, Replay};
use crate::tensor_mem::{Frame, Tensor};

/// The gated full-attention sub-layer: `input_layernorm` → [`QkvPrepare`]
/// (fused QKV projection, split, QK-norm, RoPE) → paged-prefill attention →
/// optional output gate → out-projection.
///
/// Produces `[tokens, hidden]`: the attention launch writes this rank's head
/// shard `[tokens, qo_heads * head_dim]`, the output gate (when enabled) scales
/// it, and the dense `o_proj` maps it back to `hidden` — so the projection's
/// width is free to differ from `hidden`, as in Qwen3.5 (4096 → 2048). Under
/// tensor parallelism `o_proj` is row-parallel, so the ranks' partials are
/// summed by the all-reduce epilogue.
///
/// What is common to a full-attention decoder layer is not spelled out here: the
/// weights come as the shared [`AttentionWeights`] bundle and the knobs as
/// [`DecoderConfig`], so this struct lists only what is genuinely this block's.
pub struct GatedAttention<'w> {
    /// The sub-layer's weights (input norm, fused QKV, out projection, QK-norms).
    pub weights: AttentionWeights<'w>,
    /// Shared decoder knobs (head counts, `head_dim`, `page_size`, `eps`, rope,
    /// gate flag).
    pub cfg: DecoderConfig,
    /// This layer's ordinal among the model's full-attention layers — the index
    /// of its cache in [`KvCacheInputs::layers`] (not its depth: linear-attention
    /// layers in between have no KV cache).
    pub attn_index: usize,
}

// Ports between the segments.
const Q: &str = "attn.q";
const GATE: &str = "attn.gate";
const K: &str = "attn.k";
const V: &str = "attn.v";
const ATTN: &str = "attn.out";

impl Module for GatedAttention<'_> {
    /// `prepare` (norm, QKV projection, QK-norm, RoPE, KV append), `attend` (the
    /// paged-prefill launch) and `project` (output gate, out-projection, TP
    /// reduce). Attention is its own segment because it is the launch whose plan
    /// depends on the step's batch.
    fn segments(&self) -> usize {
        3
    }

    fn replay(&self, segment: usize, inputs: &Inputs<'_>) -> Replay {
        match segment {
            // Replayable only when the plan is graph-stable (decode), and not held
            // out on purpose.
            1 if !inputs.graph_stable() || inputs.eager_attention => Replay::No,
            _ => Replay::Yes,
        }
    }

    fn run_segment<'f>(&self, segment: usize, h: &Tensor<'f>, frame: &'f Frame<'f>, ctx: &Ctx<'_>, inputs: &Inputs<'_>) -> Result<()> {
        match segment {
            0 => self.prepare(h, frame, ctx, inputs),
            1 => self.attend(h, frame, ctx, inputs),
            _ => self.project(h, frame, ctx),
        }
    }

    fn name(&self) -> &str {
        "gated_attention"
    }
}

impl GatedAttention<'_> {
    /// input_layernorm, then SGLang's forward_prepare_native: one fused QKV
    /// projection → split → per-head QK-norm → RoPE, yielding q/k/v (+ gate); then
    /// the new k/v rows go to the paged cache.
    fn prepare<'f>(&self, h: &Tensor<'f>, frame: &'f Frame<'f>, ctx: &Ctx<'_>, inputs: &Inputs<'_>) -> Result<()> {
        let (cfg, w) = (self.cfg, self.weights);
        let gemm_ws = layer_gemm_workspace(ctx.exec, frame);
        let n = gemma_rms_norm(ctx.exec, frame, h, w.input_norm, cfg.eps)?;
        let prep = QkvPrepare { qkv_proj: w.qkv_proj, q_norm_w: w.q_norm, k_norm_w: w.k_norm, cfg };
        let g = prep.forward(inputs.positions, &n, frame, gemm_ws, ctx)?;
        match inputs.kv {
            Some(kv) => {
                let layer = kv.layers[self.attn_index];
                append_kv(ctx.exec, &kv, &layer, &g.k, &g.v)?;
            }
            // Without a KV cache bound, attention runs over the forward's own k/v.
            None => {
                frame.put(K, g.k);
                frame.put(V, g.v);
            }
        }
        frame.put(Q, g.q);
        if let Some(gate) = g.gate {
            frame.put(GATE, gate);
        }
        Ok(())
    }

    /// The paged-prefill launch over the prepared `q` and the cache.
    ///
    /// The plan — the scheduler handle plus the batch shape it was planned for — is
    /// built once per forward by the engine and threaded in through `inputs` (see
    /// `PrefillPlan`): both the ragged batch state and the per-rank attention shape
    /// are identical for every attention layer in a homogeneous model, so there is
    /// nothing per-layer to prepare here. The backend's `ShapeFingerprint` guards
    /// row/page counts but not head counts, so the assert catches a plan prepared
    /// for a different attention shape than this layer's.
    fn attend<'f>(&self, h: &Tensor<'f>, frame: &'f Frame<'f>, ctx: &Ctx<'_>, inputs: &Inputs<'_>) -> Result<()> {
        let cfg = self.cfg;
        let hd = cfg.head_dim as usize;
        let tokens = h.desc().shape.dims[0];
        let local_qo = ctx.spec.shard(cfg.qo_heads as usize);
        let local_kv = ctx.spec.shard(cfg.kv_heads as usize);
        let ragged = &inputs.ragged;
        let shape = &inputs.prefill_shape;
        debug_assert_eq!(
            (shape.num_qo_heads, shape.num_kv_heads, shape.head_dim, shape.page_size),
            (local_qo as u32, local_kv as u32, cfg.head_dim, cfg.page_size),
            "prefill plan prepared for a different attention shape than this layer's",
        );

        let q = frame.take(Q)?;
        // Attention writes this rank's head shard `[tokens, local_qo * head_dim]`;
        // the fused projection's output width is independent of `hidden`.
        let local_q_size = local_qo * hd;
        let mut attn = frame.tensor(h.desc().dtype, &[tokens, local_q_size]);
        // With a KV cache bound, attention reads the cache — history included —
        // through its paged strides. Without one, it runs over the forward's own
        // k/v as a single page (page stride 0), valid only for the stub ragged.
        let row_strides = [0, (local_kv * hd) as i64, hd as i64];
        let own = match inputs.kv {
            Some(_) => None,
            None => Some((frame.take(K)?, frame.take(V)?)),
        };
        let (k, v, k_strides, v_strides) = match (&own, inputs.kv) {
            (None, Some(kv)) => {
                let layer = kv.layers[self.attn_index];
                (layer.k, layer.v, layer.k_strides, layer.v_strides)
            }
            (Some((k, v)), _) => (k.as_ref(), v.as_ref(), row_strides, row_strides),
            (None, None) => unreachable!("no cache and no own k/v"),
        };
        let data = PagedPrefillData {
            q: q.as_ref(),
            q_stride_row: local_q_size as i64,
            q_stride_head: hd as i64,
            k,
            v,
            k_strides,
            v_strides,
            out: attn.as_mut(),
            lse: None,
            sm_scale: 0.0,
        };
        ctx.exec.paged_prefill(shape, ragged, &data, &inputs.prefill)?;
        drop(data); // release the &mut borrow of `attn`
        frame.put(ATTN, attn);
        Ok(())
    }

    /// Gated attention (Qwen3-Next): `attn_out ⊙ σ(gate)`, then `o_proj` back to
    /// `[tokens, hidden]`. Row-parallel under TP, so the ranks' partials are summed
    /// by the all-reduce epilogue.
    fn project<'f>(&self, h: &Tensor<'f>, frame: &'f Frame<'f>, ctx: &Ctx<'_>) -> Result<()> {
        let (cfg, w) = (self.cfg, self.weights);
        let gemm_ws = layer_gemm_workspace(ctx.exec, frame);
        let dims = h.desc().shape;
        let (tokens, hidden) = (dims.dims[0], dims.dims[1]);
        let local_q_size = ctx.spec.shard(cfg.qo_heads as usize) * cfg.head_dim as usize;
        let mut attn = frame.take(ATTN)?;

        // SGLang reshapes the gate to `[tokens, q_size]`; the packed
        // `[tokens, local_qo, head_dim]` memory is exactly that, so the descriptor
        // is re-spelled rather than the bytes repacked.
        if let Some(gate) = frame.take_opt(GATE) {
            let gate_desc = gate
                .desc()
                .as_strided(&[tokens, local_q_size], &[local_q_size as isize, 1])
                .contiguous();
            let gate = TensorRef { ptr: gate.ptr(), desc: gate_desc, device: gate.device(), lifetime: PhantomData };
            let (o, x) = attn.as_inout();
            ctx.exec.sigmoid_and_mul(o, gate, x)?;
        }

        let out = linear(ctx.exec, frame, gemm_ws, attn.as_ref(), w.o_proj, ctx.capabilities)?;
        debug_assert_eq!(
            out.desc().shape.dims[1],
            hidden,
            "o_proj must map the head shard back to the residual width `hidden`",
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

/// Appends this forward's `[tokens, local_kv, head_dim]` key and value rows to
/// the layer's paged cache, at the `(page, slot)` pairs the runner staged for the
/// step ([`KvCacheInputs::slots`]).
///
/// One launch writes every token's K and V row, ordered ahead of the attention
/// launch that reads them back. The slots are read from the device, so the
/// launch is the same for every step and can be recorded in a CUDA graph.
///
/// A cache row is `row` elements wide and must be dense within a slot — the
/// slot stride equals the row — which is the NHD layout
/// [`KvBinding`](crate::runner) builds. The op moves bytes and never casts, so
/// the cache dtype must equal the activation dtype.
fn append_kv(exec: &Executor, kv: &KvCacheInputs<'_>, layer: &LayerKv<'_>, k: &Tensor<'_>, v: &Tensor<'_>) -> Result<()> {
    exec.paged_kv_append(PagedKvAppend {
        k: k.as_ref(),
        v: v.as_ref(),
        slots: kv.slots,
        k_cache: layer.k,
        v_cache: layer.v,
        k_strides: layer.k_strides,
        v_strides: layer.v_strides,
    })?;
    Ok(())
}
