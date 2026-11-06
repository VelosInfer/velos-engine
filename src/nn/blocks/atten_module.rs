//! Gated full attention: the decoder attention sub-layer (Qwen3.5's, and any
//! model with the same gated / QK-norm attention), assembled the way SGLang's `AttentionLayer.forward` is — input layernorm, then the
//! `forward_prepare_native` QKV pipeline ([`QkvPrepare`]: fused projection →
//! split → QK-norm → RoPE), then a paged-prefill attention over the prepared
//! `q`/`k`/`v`, an optional output gate, and the out-projection.

use core::marker::PhantomData;

use hal_api::Executor;
use hal_api::error::Result;
use hal_api::ops::attention::PagedPrefillData;
use hal_api::tensor::TensorRef;

use crate::config::DecoderConfig;
use crate::nn::blocks::{all_reduce, gemm_workspace, gemma_rms_norm, linear, AttentionWeights, QkvPrepare};
use crate::nn::{CacheSlot, Ctx, Inputs, KvCacheInputs, LayerKv, Module};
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

impl Module for GatedAttention<'_> {
    fn forward<'f, 'a>(
        &self,
        h: &Tensor<'f>,
        frame: &'f Frame<'a>,
        ctx: &Ctx<'_>,
        inputs: &Inputs<'_>,
    ) -> Result<Tensor<'f>> {
        let (cfg, w) = (self.cfg, self.weights);
        let gemm_ws = gemm_workspace(ctx.exec, frame);
        let dims = h.desc().shape;
        let (tokens, hidden) = (dims.dims[0], dims.dims[1]);
        let hd = cfg.head_dim as usize;

        // input_layernorm, then SGLang's forward_prepare_native: one fused QKV
        // projection → split → per-head QK-norm → RoPE, yielding q/k/v (+ gate).
        let n = gemma_rms_norm(ctx.exec, frame, h, w.input_norm, cfg.eps)?;
        let prep = QkvPrepare { qkv_proj: w.qkv_proj, q_norm_w: w.q_norm, k_norm_w: w.k_norm, cfg };
        let g = prep.forward(inputs.positions, &n, frame, gemm_ws, ctx)?;

        // Tensor-parallel: this rank owns a slice of the heads.
        let local_qo = ctx.spec.shard(cfg.qo_heads as usize);
        let local_kv = ctx.spec.shard(cfg.kv_heads as usize);

        // The paged-prefill plan — the scheduler handle plus the batch shape it
        // was planned for — is built once per forward by the engine and threaded
        // in through `inputs` (see `PrefillPlan`): both the ragged batch state and
        // the per-rank attention shape are identical for every attention layer in
        // a homogeneous model, so there is nothing per-layer to prepare here. This
        // sub-layer only reads the plan and launches against it.
        //
        // The backend's `ShapeFingerprint` guards row/page counts but not head
        // counts, so this assert catches a plan prepared for a different attention
        // shape than this layer's — i.e. a model that should have one plan per
        // distinct shape handing a layer the wrong one.
        let ragged = &inputs.ragged;
        let shape = &inputs.prefill_shape;
        debug_assert_eq!(
            (shape.num_qo_heads, shape.num_kv_heads, shape.head_dim, shape.page_size),
            (local_qo as u32, local_kv as u32, cfg.head_dim, cfg.page_size),
            "prefill plan prepared for a different attention shape than this layer's",
        );

        // Attention writes this rank's head shard `[tokens, local_qo * head_dim]`;
        // the fused projection's output width is independent of `hidden`.
        let local_q_size = local_qo * hd;
        let mut attn = frame.tensor(h.desc().dtype, &[tokens, local_q_size]);
        // With a KV cache bound, this forward's k/v rows are appended to it and
        // attention reads the cache — history included — through its paged
        // strides. Without one, attention runs over the forward's own k/v as a
        // single page (page stride 0), which is only valid for the stub ragged.
        let row_strides = [0, (local_kv * hd) as i64, hd as i64];
        let (k, v, k_strides, v_strides) = match inputs.kv {
            Some(kv) => {
                let layer = kv.layers[self.attn_index];
                append_kv(ctx.exec, &kv, &layer, &g.k, &g.v, local_kv * hd)?;
                (layer.k, layer.v, layer.k_strides, layer.v_strides)
            }
            None => (g.k.as_ref(), g.v.as_ref(), row_strides, row_strides),
        };
        let data = PagedPrefillData {
            q: g.q.as_ref(),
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
        ctx.exec.paged_prefill(shape, ragged, &data, inputs.prefill)?;
        drop(data); // release the &mut borrow of `attn`

        // Gated attention (Qwen3-Next): `attn_out ⊙ σ(gate)`, at the head-shard
        // width. SGLang reshapes the gate to `[tokens, q_size]`; the packed
        // `[tokens, local_qo, head_dim]` memory is exactly that, so the
        // descriptor is re-spelled rather than the bytes repacked.
        if let Some(gate) = g.gate {
            let gate_desc = gate
                .desc()
                .as_strided(&[tokens, local_q_size], &[local_q_size as isize, 1])
                .contiguous();
            let gate = TensorRef {
                ptr: gate.ptr(),
                desc: gate_desc,
                device: gate.device(),
                lifetime: PhantomData,
            };
            let (o, x) = attn.as_inout();
            ctx.exec.sigmoid_and_mul(o, gate, x)?;
        }

        // o_proj: the head shard back to `[tokens, hidden]`. Row-parallel, so the
        // ranks' partials are summed by the all-reduce below — this is what lets
        // `hidden` differ from `qo_heads * head_dim`.
        let out = linear(ctx.exec, frame, gemm_ws, attn.as_ref(), w.o_proj, ctx.capabilities)?;
        debug_assert_eq!(
            out.desc().shape.dims[1],
            hidden,
            "o_proj must map the head shard back to the residual width `hidden`",
        );

        // Row-parallel epilogue: all-reduce across the tp group.
        let out = if ctx.spec.tp > 1 {
            all_reduce(ctx.exec, ctx.comm.expect("tp>1 requires a communicator in Ctx"), out)?
        } else {
            out
        };
        Ok(out)
    }

    fn name(&self) -> &str {
        "gated_attention"
    }
}

/// Appends this forward's `[tokens, local_kv, head_dim]` key and value rows to
/// the layer's paged cache, at the slots the runner assigned
/// ([`KvCacheInputs::slots`]).
///
/// There is no paged-append op in the kernel interface yet, so this is a run
/// of stream-ordered device-to-device copies on the executor's stream — ordered
/// ahead of the attention launch that reads the rows back. Consecutive tokens
/// landing in consecutive slots of one page are contiguous on both sides, so
/// they are coalesced into one copy: a prefill chunk costs one copy per page
/// touched, a decode step one per sequence.
///
/// A cache row is `row` elements wide and must be dense within a slot — the
/// slot stride equals the row and the head stride `head_dim` — which is the
/// NHD layout [`KvBinding`](crate::runner) builds. The copy moves bytes and
/// never casts, so the cache dtype must equal the activation dtype.
fn append_kv(exec: &Executor, kv: &KvCacheInputs<'_>, layer: &LayerKv<'_>, k: &Tensor<'_>, v: &Tensor<'_>, row: usize) -> Result<()> {
    let tokens = k.desc().shape.dims[0];
    assert_eq!(kv.slots.len(), tokens, "one cache slot per new token");
    for (src, dst, strides) in [(k, layer.k, layer.k_strides), (v, layer.v, layer.v_strides)] {
        assert_eq!(src.desc().dtype, dst.desc.dtype, "KV cache dtype must match the activations (no cast on append)");
        assert_eq!(strides[1] as usize, row, "cache slot stride must equal the k/v row");
        let elem = dst.desc.dtype.size_bytes();
        let row_bytes = row * elem;
        let mut t = 0;
        while t < tokens {
            // Extend the run while the next token lands in the next slot of the
            // same page.
            let CacheSlot { page, slot } = kv.slots[t];
            let mut n = 1;
            while t + n < tokens && kv.slots[t + n] == (CacheSlot { page, slot: slot + n as u32 }) {
                n += 1;
            }
            let mut s = src.ptr();
            s.byte_offset += t * row_bytes;
            let mut d = dst.ptr;
            d.byte_offset += (page as usize * strides[0] as usize + slot as usize * strides[1] as usize) * elem;
            exec.copy_d2d(d, s, n * row_bytes)?;
            t += n;
        }
    }
    Ok(())
}
