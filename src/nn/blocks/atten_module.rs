//! Gated full attention: the decoder attention sub-layer (Qwen3.5's, and any
//! model with the same gated / QK-norm attention), assembled the way SGLang's `AttentionLayer.forward` is — input layernorm, then the
//! `forward_prepare_native` QKV pipeline ([`QkvPrepare`]: fused projection →
//! split → QK-norm → RoPE), then a paged-prefill attention over the prepared
//! `q`/`k`/`v`, an optional output gate, and the out-projection.

use core::marker::PhantomData;

use hal_api::error::Result;
use hal_api::ops::attention::PagedPrefillData;
use hal_api::tensor::TensorRef;

use crate::config::DecoderConfig;
use crate::nn::blocks::{all_reduce, linear, rms_norm, AttentionWeights, QkvPrepare};
use crate::nn::{Ctx, Inputs, Module};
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
        let dims = h.desc().shape;
        let (tokens, hidden) = (dims.dims[0], dims.dims[1]);
        let hd = cfg.head_dim as usize;

        // input_layernorm, then SGLang's forward_prepare_native: one fused QKV
        // projection → split → per-head QK-norm → RoPE, yielding q/k/v (+ gate).
        let n = rms_norm(ctx.exec, frame, h, w.input_norm, cfg.eps)?;
        let prep = QkvPrepare { qkv_proj: w.qkv_proj, q_norm_w: w.q_norm, k_norm_w: w.k_norm, cfg };
        let g = prep.forward(inputs.positions, &n, frame, ctx)?;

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
        let data = PagedPrefillData {
            q: g.q.as_ref(),
            q_stride_row: local_q_size as i64,
            q_stride_head: hd as i64,
            k: g.k.as_ref(),
            v: g.v.as_ref(),
            k_strides: [0, (local_kv * hd) as i64, hd as i64],
            v_strides: [0, (local_kv * hd) as i64, hd as i64],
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
        let out = linear(ctx.exec, frame, attn.as_ref(), w.o_proj, ctx.capabilities)?;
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
