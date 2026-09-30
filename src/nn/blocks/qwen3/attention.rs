//! Qwen3 full attention: the decoder attention sub-layer, assembled the way
//! SGLang's `AttentionLayer.forward` is — input layernorm, then the
//! `forward_prepare_native` QKV pipeline ([`QkvPrepare`]: fused projection →
//! split → QK-norm → RoPE), then a paged-prefill attention over the prepared
//! `q`/`k`/`v`, an optional output gate, and the out-projection.

use core::marker::PhantomData;

use hal_api::dtype::DType;
use hal_api::error::Result;
use hal_api::memory::Workspace;
use hal_api::ops::attention::{
    KvLayout, PagedAttnWorkspace, PagedPrefillData, PagedPrefillShape, PagedRagged,
};
use hal_api::tensor::TensorRef;

use crate::nn::blocks::{all_reduce, linear, rms_norm, AttentionWeights, DecoderConfig, QkvPrepare};
use crate::nn::{Ctx, Inputs, Module};
use crate::tensor_mem::{Frame, Tensor};

/// Qwen3's gated full-attention sub-layer: `input_layernorm` → [`QkvPrepare`]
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
/// [`DecoderConfig`], so this struct lists only what is genuinely Qwen3's.
pub struct Qwen3Attention<'w> {
    /// The sub-layer's weights (input norm, fused QKV, out projection, QK-norms).
    pub weights: AttentionWeights<'w>,
    /// Shared decoder knobs (head counts, `head_dim`, `page_size`, `eps`, rope,
    /// gate flag).
    pub cfg: DecoderConfig,
}

impl Module for Qwen3Attention<'_> {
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

        // A single-request, single-page prefill: the current tokens are their
        // own KV (no cross-request cache), so `k`/`v` are addressed as a
        // one-page `Nhd` cache — page stride 0, then the packed slot / kv-head
        // strides of `[tokens, kv_heads, head_dim]`.
        let num_pages = 1usize;
        let shape = PagedPrefillShape {
            total_qo_rows: tokens as u32,
            batch_size: 1,
            num_qo_heads: local_qo as u32,
            num_kv_heads: local_kv as u32,
            head_dim: cfg.head_dim,
            page_size: cfg.page_size,
            causal: true,
        };
        let qo_host = [0i32, tokens as i32];
        let kvp_host = [0i32, num_pages as i32];
        let qo_indptr = frame.tensor(DType::I32, &[2]);
        let page_indptr = frame.tensor(DType::I32, &[2]);
        let page_indices = frame.tensor(DType::I32, &[num_pages]);
        let last_page_len = frame.tensor(DType::I32, &[1]);
        let ragged = PagedRagged {
            qo_indptr_host: &qo_host,
            kv_page_indptr_host: &kvp_host,
            qo_indptr: qo_indptr.ptr(),
            page_indptr: page_indptr.ptr(),
            page_indices: page_indices.ptr(),
            last_page_len: last_page_len.ptr(),
            page_size: cfg.page_size,
            layout: KvLayout::Nhd,
        };
        // Query the backend for the persistent scratch this shape needs, then
        // allocate it from the arena — so the sizing pass counts it too.
        let sizes = ctx.exec.prepare_paged_prefill_workspace_size(&shape, &ragged)?;
        let di = frame.tensor(DType::U8, &[sizes.device_int_bytes]);
        let df = frame.tensor(DType::U8, &[sizes.device_float_bytes]);
        let hi = frame.tensor(DType::U8, &[sizes.host_int_bytes]);
        let ws = PagedAttnWorkspace {
            device_int: Workspace { ptr: di.ptr(), size: sizes.device_int_bytes, lifetime: PhantomData },
            device_float: Workspace { ptr: df.ptr(), size: sizes.device_float_bytes, lifetime: PhantomData },
            host_int: Workspace { ptr: hi.ptr(), size: sizes.host_int_bytes, lifetime: PhantomData },
        };
        // Handle only; the plan's LaunchInfo (variant/timing) is unused here.
        let (prepared, _) = ctx.exec.prepare_paged_prefill(&shape, &ragged, ws)?;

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
        ctx.exec.paged_prefill(&shape, &ragged, &data, &prepared)?;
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
        "qwen3_attention"
    }
}
