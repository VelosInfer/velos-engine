//! Gated full attention: the decoder attention sub-layer (Qwen3.5's, and any
//! model with the same gated / QK-norm attention), assembled the way SGLang's `AttentionLayer.forward` is — input layernorm, then the
//! `forward_prepare_native` QKV pipeline ([`QkvPrepare`]: fused projection →
//! split → QK-norm → RoPE), then a paged-prefill attention over the prepared
//! `q`/`k`/`v`, an optional output gate, and the out-projection.

use core::marker::PhantomData;

use hal_api::Executor;
use hal_api::error::{KernelError, Result};
use hal_api::ops::attention::PagedPrefillData;
use hal_api::ops::transform::PagedKvAppend;
use hal_api::tensor::TensorRef;

use crate::config::DecoderConfig;
use crate::kv_cache::CachePartAddress;
use crate::nn::InstanceConfig;
use crate::nn::blocks::{all_reduce, gemma_rms_norm, layer_gemm_workspace, linear, AttentionWeights, QkvPrepare, Weight};
use crate::nn::{Ctx, Inputs, LayerKv, Module, OUT, Segment, SegmentCaptureProfile};
use crate::tensor_mem::{Frame, Tensor};

impl LayerKv<'static> {
    /// Resolve the static K/V views once. Both launches use these element
    /// strides with the page and slot supplied in each step.
    pub(crate) fn from_parts(pool: crate::kv_cache::PoolId, k: CachePartAddress, v: CachePartAddress, config: &InstanceConfig) -> Result<Self> {
        let d = &config.decoder;
        let tp = config.placement.spec.tp.max(1) as usize;
        let view = |part: CachePartAddress| -> Result<_> {
            let invalid = || KernelError::InvalidArgument {
                op: "paged attention",
                detail: "K/V shape, dtype, page size or strides are incompatible with the decoder".into(),
            };
            let &[heads, dim] = part.shape else { return Err(invalid()) };
            let elem = part.dtype.size_bytes();
            if heads == 0 || dim == 0 || heads.checked_mul(tp) != Some(d.kv_heads as usize)
                || dim != d.head_dim as usize || part.dtype != config.act
                || part.units_per_page == 0 || part.page_stride % elem != 0
                || part.slot_stride != heads * dim * elem
            {
                return Err(invalid());
            }
            let page = isize::try_from(part.page_stride / elem).map_err(|_| invalid())?;
            let slot = (part.slot_stride / elem) as isize;
            let dims = [part.capacity, part.units_per_page, heads, dim];
            let tensor = part.tensor(&dims, page);
            Ok((tensor, [page as i64, slot as i64, dim as i64]))
        };
        let (k, k_strides) = view(k)?;
        let (v, v_strides) = view(v)?;
        Ok(Self { pool, k, v, k_strides, v_strides })
    }
}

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
pub struct GatedAttention<'w> {
    pub(super) segments: Vec<Box<dyn Segment + 'w>>,
}

impl<'w> GatedAttention<'w> {
    /// `attn_index` selects this full-attention layer's cache in [`KvCacheInputs::layers`].
    pub fn new(weights: AttentionWeights<'w>, cfg: DecoderConfig, attn_index: usize) -> Self {
        let qkv = QkvPrepare {
            qkv_proj: weights.qkv_proj,
            q_norm_w: weights.q_norm,
            k_norm_w: weights.k_norm,
            cfg,
        };
        let segments: Vec<Box<dyn Segment>> = vec![
            Box::new(Prepare { input_norm: weights.input_norm, qkv, attn_index }),
            Box::new(Attend { cfg, attn_index }),
            Box::new(Project { cfg, o_proj: weights.o_proj }),
        ];
        Self { segments }
    }
}

// Ports between the segments.
const Q: &str = "attn.q";
const GATE: &str = "attn.gate";
const K: &str = "attn.k";
const V: &str = "attn.v";
const ATTN: &str = "attn.out";

impl Module for GatedAttention<'_> {
    fn segments(&self) -> &[Box<dyn Segment + '_>] {
        &self.segments
    }

    fn name(&self) -> &str {
        "gated_attention"
    }
}

struct Prepare<'w> {
    input_norm: TensorRef<'w>,
    qkv: QkvPrepare<'w>,
    attn_index: usize,
}

impl Segment for Prepare<'_> {
    /// input_layernorm, then SGLang's forward_prepare_native: one fused QKV
    /// projection → split → per-head QK-norm → RoPE, yielding q/k/v (+ gate); then
    /// the new k/v rows go to the paged cache.
    fn run<'f>(&self, h: &Tensor<'f>, frame: &'f Frame<'f>, ctx: &Ctx<'_>, inputs: &Inputs<'_>) -> Result<()> {
        let gemm_ws = layer_gemm_workspace(ctx.exec, frame);
        let n = gemma_rms_norm(ctx.exec, frame, h, self.input_norm, self.qkv.cfg.eps)?;
        let g = self.qkv.forward(inputs.positions, &n, frame, gemm_ws, ctx)?;
        let (table, layer) = inputs.attention_layer(self.attn_index)?;
        match layer {
            Some(layer) => {
                let slots = table.slots.ok_or_else(|| KernelError::Internal("missing K/V write slots".into()))?;
                append_kv(ctx.exec, slots, layer, &g.k, &g.v)?;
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
}

struct Attend {
    cfg: DecoderConfig,
    attn_index: usize,
}

impl Segment for Attend {
    fn capture_profile(&self) -> SegmentCaptureProfile {
        SegmentCaptureProfile { requires_stable_plan: true, ..Default::default() }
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
    fn run<'f>(&self, h: &Tensor<'f>, frame: &'f Frame<'f>, ctx: &Ctx<'_>, inputs: &Inputs<'_>) -> Result<()> {
        let cfg = self.cfg;
        let hd = cfg.head_dim as usize;
        let tokens = h.desc().shape.dims[0];
        let local_qo = ctx.spec.shard(cfg.qo_heads as usize);
        let local_kv = ctx.spec.shard(cfg.kv_heads as usize);
        let (table, layer) = inputs.attention_layer(self.attn_index)?;
        let ragged = &table.ragged;
        let (shape, plan) = table.prefill.as_ref()
            .ok_or_else(|| hal_api::error::KernelError::Internal("missing paged attention plan".into()))?;
        debug_assert_eq!(
            (shape.num_qo_heads, shape.num_kv_heads, shape.head_dim, shape.page_size),
            (local_qo as u32, local_kv as u32, cfg.head_dim, ragged.page_size),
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
        let own = match layer {
            Some(_) => None,
            None => Some((frame.take(K)?, frame.take(V)?)),
        };
        let (k, v, k_strides, v_strides) = match (&own, layer) {
            (None, Some(layer)) => {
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
        ctx.exec.paged_prefill(shape, ragged, &data, plan)?;
        drop(data); // release the &mut borrow of `attn`
        frame.put(ATTN, attn);
        Ok(())
    }
}

struct Project<'w> {
    cfg: DecoderConfig,
    o_proj: Weight<'w>,
}

impl Segment for Project<'_> {
    /// Gated attention (Qwen3-Next): `attn_out ⊙ σ(gate)`, then `o_proj` back to
    /// `[tokens, hidden]`. Row-parallel under TP, so the ranks' partials are summed
    /// by the all-reduce epilogue.
    fn run<'f>(&self, h: &Tensor<'f>, frame: &'f Frame<'f>, ctx: &Ctx<'_>, _inputs: &Inputs<'_>) -> Result<()> {
        let cfg = self.cfg;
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

        let out = linear(ctx.exec, frame, gemm_ws, attn.as_ref(), self.o_proj, ctx.capabilities)?;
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
/// step in the pool's step table.
///
/// One launch writes every token's K and V row, ordered ahead of the attention
/// launch that reads them back. The slots are read from the device, so the
/// launch is the same for every step and can be recorded in a CUDA graph.
///
/// A cache row is `row` elements wide and must be dense within a slot — the
/// slot stride equals the row — which is the NHD layout
/// [`ModelInstance::bind`](crate::nn::ModelInstance::bind) validates. The op moves bytes and never casts, so
/// the cache dtype must equal the activation dtype.
fn append_kv(exec: &Executor, slots: TensorRef<'_>, layer: &LayerKv<'_>, k: &Tensor<'_>, v: &Tensor<'_>) -> Result<()> {
    exec.paged_kv_append(PagedKvAppend {
        k: k.as_ref(),
        v: v.as_ref(),
        slots,
        k_cache: layer.k,
        v_cache: layer.v,
        k_strides: layer.k_strides,
        v_strides: layer.v_strides,
    })?;
    Ok(())
}
