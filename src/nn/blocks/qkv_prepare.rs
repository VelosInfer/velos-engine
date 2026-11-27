//! QKV-prepare block: the pre-attention projection pipeline, mirroring SGLang's
//! `forward_prepare_native` — fused QKV projection, split (with an optional
//! attention-output gate), per-head QK-norm, then RoPE — producing the
//! `(q, k, v, gate)` an attention launch consumes.

use hal_api::error::Result;
use hal_api::memory::Workspace;
use hal_api::shape::DimRange;
use hal_api::tensor::TensorRef;

use crate::nn::{Ctx, ParallelSpec};
use crate::tensor_mem::{Frame, Tensor};

use super::{linear, packed, Weight};
use crate::config::DecoderConfig;

/// The split projection outputs: `q`/`k`/`v` as `[tokens, heads, head_dim]`
/// (heads already TP-sharded), plus `gate` when `attn_output_gate` is set.
pub struct QkvGate<'f> {
    /// Query projection, RoPE-applied — `[tokens, local_qo_heads, head_dim]`.
    pub q: Tensor<'f>,
    /// Key projection, RoPE-applied — `[tokens, local_kv_heads, head_dim]`.
    pub k: Tensor<'f>,
    /// Value projection — `[tokens, local_kv_heads, head_dim]`.
    pub v: Tensor<'f>,
    /// Output gate (`attn_output_gate`), the query block's second head_dim
    /// half — `[tokens, local_qo_heads, head_dim]`, or `None`.
    pub gate: Option<Tensor<'f>>,
}

// <!-- APPEND -->

/// Pre-attention QKV projection + RoPE, following SGLang's
/// `forward_prepare_native`.
///
/// `cfg.attn_output_gate` selects the Qwen3-Next-style path where the query half
/// of the projection is twice as wide and splits — **non-interleaved**, the two
/// `head_dim` halves are contiguous (`torch.chunk`, not element interleave) —
/// into `q` and a `gate` kept for the attention output's `fused_sigmoid_mul`.
/// `qkv_proj` is the fused projection's weight (a dense `quant_gemm` or plain
/// float); QK-norm and RoPE are the real `Norm` / `Position` ops.
pub struct QkvPrepare<'w> {
    /// Fused QKV projection weight `[fused, hidden]` — the TP-sharded shard this
    /// rank owns. [`QkvPrepare::widths`] gives the exact `fused`.
    pub qkv_proj: Weight<'w>,
    /// Per-head QK-norm weight for the query, `[head_dim]`.
    pub q_norm_w: TensorRef<'w>,
    /// Per-head QK-norm weight for the key, `[head_dim]`.
    pub k_norm_w: TensorRef<'w>,
    /// The decoder knobs this pipeline reads — head counts, `head_dim`, the
    /// QK-norm `eps`, the rotary schedule and the gate flag.
    pub cfg: DecoderConfig,
}

/// The local (TP-sharded) widths a [`QkvPrepare`] config's fused projection
/// produces — the shape a `qkv_proj` weight must match, and the widths the split
/// carves. A weight loader (or a test standing in for one) uses this to size the
/// projection weight without re-deriving the arithmetic.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QkvWidths {
    /// Query width per rank (`local_qo_heads * head_dim`) — also the attention
    /// output width, so the `o_proj` weight's `k`.
    pub q_size: usize,
    /// Key/value width per rank (`local_kv_heads * head_dim`).
    pub kv_size: usize,
    /// Query block of the fused projection: `q_size`, doubled when the output
    /// gate is on (SGLang's `split([q_size * 2, kv_size, kv_size])`).
    pub q_part: usize,
    /// Total fused width `q_part + 2 * kv_size` — the `qkv_proj` weight's `n`.
    pub fused: usize,
}

impl QkvPrepare<'_> {
    /// The local widths this config's fused projection produces; see
    /// [`QkvWidths`].
    pub fn widths(cfg: &DecoderConfig, spec: ParallelSpec) -> QkvWidths {
        let hd = cfg.head_dim as usize;
        let q_size = spec.shard(cfg.qo_heads as usize) * hd;
        let kv_size = spec.shard(cfg.kv_heads as usize) * hd;
        let q_part = if cfg.attn_output_gate { 2 * q_size } else { q_size };
        QkvWidths { q_size, kv_size, q_part, fused: q_part + kv_size + kv_size }
    }

    /// Runs projection → split → QK-norm → RoPE. `positions` is the `[tokens]`
    /// i32 absolute position of each token (the `positions` arg upstream).
    pub fn forward<'f, 'a>(
        &self,
        positions: TensorRef<'_>,
        h: &Tensor<'f>,
        frame: &'f Frame<'a>,
        gemm_ws: Workspace<'_>,
        ctx: &Ctx<'_>,
    ) -> Result<QkvGate<'f>> {
        let dims = h.desc().shape;
        let tokens = dims.dims[0];
        let cfg = self.cfg;
        let hd = cfg.head_dim as usize;

        // Tensor-parallel: each rank owns a slice of the heads.
        let QkvWidths { q_size, kv_size, q_part, fused, .. } = Self::widths(&cfg, ctx.spec);
        let (local_qo, local_kv) = (q_size / hd, kv_size / hd);

        // qkv_proj: one dense projection `[tokens, hidden] → [tokens, fused]` —
        // the shared dense Linear (`out = x · W_qkvᵀ`).
        let qkv = linear(ctx.exec, frame, gemm_ws, h.as_ref(), self.qkv_proj, ctx.capabilities)?;

        // split([q_part, kv_size, kv_size], dim=-1): carve each shard out of the
        // fused projection as a strided view and pack it to contiguous memory —
        // `packed` copies it, or, when the view already is one run of memory (the
        // decode step's single row), uses it where it lies. With a gate, a
        // query head is `2 * head_dim` wide and `q` is its first `head_dim` half,
        // `gate` the second — the non-interleaved `torch.chunk` split.
        let base = qkv.as_ref();
        let (mut q, gate) = if cfg.attn_output_gate {
            let q = packed(
                ctx.exec,
                frame,
                base.as_strided(&[tokens, local_qo, hd], &[fused as isize, (2 * hd) as isize, 1]),
            )?;
            let gate = packed(
                ctx.exec,
                frame,
                base.slice(1, DimRange { start: hd, end: hd + 1 })
                    .as_strided(&[tokens, local_qo, hd], &[fused as isize, (2 * hd) as isize, 1]),
            )?;
            (q, Some(gate))
        } else {
            let q = packed(
                ctx.exec,
                frame,
                base.as_strided(&[tokens, local_qo, hd], &[fused as isize, hd as isize, 1]),
            )?;
            (q, None)
        };
        let mut k = packed(
            ctx.exec,
            frame,
            base.slice(1, DimRange { start: q_part, end: q_part + kv_size })
                .as_strided(&[tokens, local_kv, hd], &[fused as isize, hd as isize, 1]),
        )?;
        let v = packed(
            ctx.exec,
            frame,
            base.slice(1, DimRange { start: q_part + kv_size, end: fused })
                .as_strided(&[tokens, local_kv, hd], &[fused as isize, hd as isize, 1]),
        )?;

        // Qwen3.5 _apply_qk_norm: zero-centered RMSNorm over head_dim, per (token, head), in place.
        {
            let (out, inp) = q.as_inout();
            ctx.exec.gemma_rms_norm(out, inp, self.q_norm_w, cfg.eps)?;
        }
        {
            let (out, inp) = k.as_inout();
            ctx.exec.gemma_rms_norm(out, inp, self.k_norm_w, cfg.eps)?;
        }

        // rotary_emb: RoPE on q and k in one launch (they share the schedule).
        {
            let (q_out, q_in) = q.as_inout();
            let (k_out, k_in) = k.as_inout();
            ctx.exec.rope(q_out, k_out, q_in, k_in, positions, cfg.rope)?;
        }

        Ok(QkvGate { q, k, v, gate })
    }
}

#[cfg(test)]
mod tests {
    use hal_api::device::OpGroup;
    use hal_api::dtype::DType;
    use hal_api::ops::position::RopeParams;
    use hal_api::{Executor, Registry};

    use super::*;
    use crate::config::DecoderConfig;
    use crate::tensor_mem::DeviceArena;

    /// SGLang `forward_prepare_native` as a block: fused QKV projection → split
    /// → QK-norm → RoPE. Runs on both backends (Norm + Matmul + Position),
    /// with and without the attention-output gate.
    #[test]
    fn qkv_prepare_forward_prepare_native() {
        const T: usize = 4;
        const HID: usize = 16;
        const QO: u32 = 2;
        const KV: u32 = 2;
        const HD: u32 = 64;

        crate::register();
        let Ok(backend) = Registry::global().select_best() else {
            eprintln!("no backend; skipping");
            return;
        };
        let Some(&dev) = backend.devices().unwrap_or_default().first() else {
            eprintln!("no device; skipping");
            return;
        };
        let ctx = backend.open(dev).expect("open device context");
        for g in [OpGroup::Norm, OpGroup::Matmul, OpGroup::Position, OpGroup::Transform, OpGroup::Quant] {
            if !ctx.capabilities().op_groups.contains(&g) {
                eprintln!("backend missing {g:?}; skipping");
                return;
            }
        }

        let stream = ctx.default_stream().clone();
        let exec = Executor::new(ctx.clone(), stream.clone());
        let arena = DeviceArena::with_capacity(ctx.clone(), (1 << 20) + (64 << 20)).unwrap();
        let frame = arena.frame();

        // Shared weights + positions (per-head QK-norm weight is [head_dim]).
        // bf16, matching the activation chain the block derives from `hidden`.
        let qn = frame.tensor(DType::Bf16, &[HD as usize]);
        let kn = frame.tensor(DType::Bf16, &[HD as usize]);
        let pos = frame.tensor(DType::I32, &[T]);
        let ones = vec![1.0f32; HD as usize];
        crate::testutil::upload_bf16(&ctx, &*stream, qn.ptr(), &ones);
        crate::testutil::upload_bf16(&ctx, &*stream, kn.ptr(), &ones);
        crate::testutil::upload_i32(&ctx, &*stream, pos.ptr(), &(0..T as i32).collect::<Vec<_>>());

        let cx = Ctx { exec: &exec, aux: None, spec: ParallelSpec::single(), groups: crate::nn::GroupRefs::default(), capabilities: ctx.capabilities() };
        // Partial rotary: only the first half of each head is rotated.
        let rope = RopeParams { rotary_dim: (HD as usize) / 2, rope_theta: 1e4, rope_scale: 1.0, interleave: false };

        for gated in [false, true] {
            let hidden = frame.tensor(DType::Bf16, &[T, HID]);
            let hv: Vec<f32> = (0..T * HID).map(|i| (i as f32 * 0.1).sin()).collect();
            crate::testutil::upload_bf16(&ctx, &*stream, hidden.ptr(), &hv);

            let cfg = DecoderConfig {
                hidden: HID,
                qo_heads: QO,
                kv_heads: KV,
                head_dim: HD,
                page_size: 16,
                eps: 1e-6,
                rope,
                attn_output_gate: gated,
            };
            // The fused projection weight this config produces — sized by the
            // block's own width arithmetic, so it matches the split.
            let wq = QkvPrepare::widths(&cfg, ParallelSpec::single());
            let qkv_proj = crate::testutil::placeholder_bf16_weight(&frame, wq.fused, HID);

            let prep = QkvPrepare { qkv_proj, q_norm_w: qn.as_ref(), k_norm_w: kn.as_ref(), cfg };
            let ws = crate::nn::blocks::gemm_workspace(&exec, &frame);
            let out = prep.forward(pos.as_ref(), &hidden, &frame, ws, &cx).expect("qkv prepare runs");

            assert_eq!(&out.q.desc().shape.dims[..3], &[T, QO as usize, HD as usize], "q shape");
            assert_eq!(&out.k.desc().shape.dims[..3], &[T, KV as usize, HD as usize], "k shape");
            assert_eq!(&out.v.desc().shape.dims[..3], &[T, KV as usize, HD as usize], "v shape");
            assert_eq!(out.gate.is_some(), gated, "gate present iff attn_output_gate");
            if let Some(g) = &out.gate {
                assert_eq!(&g.desc().shape.dims[..3], &[T, QO as usize, HD as usize], "gate shape");
            }
        }
    }
}
