//! Full (softmax) attention: `self_attn.{q,k,v,o}_proj` and the QK-norms.
//!
//! | resident (under `dst`)      | from (under `src`)               | split                         |
//! |-----------------------------|----------------------------------|-------------------------------|
//! | `self_attn.qkv_proj`        | `self_attn.q_proj`, `k_proj`, `v_proj` | rows of each, `[q \| k \| v]` |
//! | `self_attn.o_proj`          | `self_attn.o_proj`               | columns                       |
//! | `self_attn.q_norm`, `k_norm`| same                             | whole                         |
//!
//! Rows are split by whole heads; with the output gate a query head is
//! `[q | gate]` (`2·D` rows), so it travels with its head. The per-rank widths
//! must equal what the block splits at run time (`QkvPrepare::widths`).

use hal_api::tensor::TensorRef;

use super::{Component, Linear, LinearPart, MergedLinear, Norm, Split};
use crate::nn::Placement;
use crate::config::{DecoderConfig, QuantConfig};
use crate::nn::blocks::Weight;
use crate::weights::{Checkpoint, TensorMeta, WeightError, WeightLookup, WeightResult, WeightStore};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FullAttention {
    pub qo_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub qkv_proj: MergedLinear,
    pub o_proj: Linear,
    pub q_norm: Norm,
    pub k_norm: Norm,
}

/// This rank's attention projections and QK-norms (the layer's input norm
/// belongs to the layer, which the family assembles).
#[derive(Clone, Copy)]
pub struct FullAttentionWeights<'w> {
    pub qkv_proj: Weight<'w>,
    pub o_proj: Weight<'w>,
    pub q_norm: TensorRef<'w>,
    pub k_norm: TensorRef<'w>,
}

impl FullAttention {
    /// Names follow Hugging Face's `*Attention` under the layer: `self_attn.*`.
    pub fn new(d: &DecoderConfig, quant: Option<QuantConfig>) -> Self {
        let (qo, kv, hd) = (d.qo_heads as usize, d.kv_heads as usize, d.head_dim as usize);
        let q_rows = qo * hd * if d.attn_output_gate { 2 } else { 1 };
        let part = |name: &str, rows| LinearPart { name: name.into(), offset: 0, rows };
        Self {
            qo_heads: qo,
            kv_heads: kv,
            head_dim: hd,
            qkv_proj: MergedLinear {
                name: "self_attn.qkv_proj".into(),
                in_features: d.hidden,
                parts: vec![
                    part("self_attn.q_proj", q_rows),
                    part("self_attn.k_proj", kv * hd),
                    part("self_attn.v_proj", kv * hd),
                ],
                quant,
            },
            o_proj: Linear { name: "self_attn.o_proj".into(), out_features: d.hidden, in_features: qo * hd, split: Split::Row, quant },
            q_norm: Norm { name: "self_attn.q_norm".into(), dim: hd },
            k_norm: Norm { name: "self_attn.k_norm".into(), dim: hd },
        }
    }
}

impl Component for FullAttention {
    type Weights<'w> = FullAttentionWeights<'w>;

    /// Whole heads per rank (as `ParallelSpec::shard` assumes), then each
    /// projection's own split.
    fn check_weights(&self, at: &Placement) -> WeightResult<()> {
        let tp = at.spec.tp.max(1) as usize;
        for (what, n) in [("query heads", self.qo_heads), ("key/value heads", self.kv_heads)] {
            if n % tp != 0 {
                return Err(WeightError(format!("{n} {what} cannot be split over {tp} ranks")));
            }
        }
        self.qkv_proj.check_weights(at)?;
        self.o_proj.check_weights(at)
    }

    fn list_weights_meta(&self, at: &Placement, dst: &str) -> Vec<TensorMeta> {
        let mut v = self.q_norm.list_weights_meta(at, dst);
        v.extend(self.k_norm.list_weights_meta(at, dst));
        v.extend(self.qkv_proj.list_weights_meta(at, dst));
        v.extend(self.o_proj.list_weights_meta(at, dst));
        v
    }

    fn load_weights(&self, ckpt: &Checkpoint, at: &Placement, src: &str, dst: &str, out: &mut dyn WeightStore) -> WeightResult<()> {
        self.check_weights(at)?;
        self.q_norm.load_weights(ckpt, at, src, dst, out)?;
        self.k_norm.load_weights(ckpt, at, src, dst, out)?;
        self.qkv_proj.load_weights(ckpt, at, src, dst, out)?;
        self.o_proj.load_weights(ckpt, at, src, dst, out)
    }

    fn lookup_weights<'w>(&self, w: &'w dyn WeightLookup, dst: &str) -> WeightResult<FullAttentionWeights<'w>> {
        Ok(FullAttentionWeights {
            qkv_proj: self.qkv_proj.lookup_weights(w, dst)?,
            o_proj: self.o_proj.lookup_weights(w, dst)?,
            q_norm: self.q_norm.lookup_weights(w, dst)?,
            k_norm: self.k_norm.lookup_weights(w, dst)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use hal_api::dtype::DType;
    use hal_api::ops::position::RopeParams;

    use super::*;
    use crate::nn::blocks::QkvPrepare;
    use crate::nn::ParallelSpec;
    use crate::weights::components::testkit::{at, check_load, checkpoint, name, real, ref_cols, ref_rows, tensor, widen, Source, Sources};
    use crate::weights::HostTensor;

    impl Sources for FullAttention {
        fn ckpt_sources(&self, src: &str) -> Vec<Source> {
            let mut v = self.q_norm.ckpt_sources(src);
            v.extend(self.k_norm.ckpt_sources(src));
            v.extend(self.qkv_proj.ckpt_sources(src));
            v.extend(self.o_proj.ckpt_sources(src));
            v
        }
    }

    const FP8: Option<QuantConfig> = Some(QuantConfig::Fp8Block { block: 128 });
    const SRC: &str = "model.layers.0";
    const DST: &str = "layers.0";

    fn decoder(hidden: usize, qo: u32, kv: u32, head_dim: u32, gated: bool) -> DecoderConfig {
        DecoderConfig {
            hidden,
            qo_heads: qo,
            kv_heads: kv,
            head_dim,
            page_size: 16,
            eps: 1e-6,
            rope: RopeParams { rotary_dim: head_dim as usize / 4, rope_theta: 1e7, rope_scale: 1.0, interleave: false },
            attn_output_gate: gated,
        }
    }

    /// 4 query / 2 KV heads of 128, hidden 256.
    fn tiny(gated: bool) -> DecoderConfig {
        decoder(256, 4, 2, 128, gated)
    }

    /// Qwen3.6-35B-A3B: hidden 2048, 16 query / 2 KV heads of 256, gated.
    fn real_attention() -> FullAttention {
        FullAttention::new(&decoder(2048, 16, 2, 256, true), FP8)
    }

    /// What `at`'s rank must get for layer `src`, straight from the
    /// checkpoint, in push order.
    fn expected(a: &FullAttention, ckpt: &Checkpoint, src: &str, quant: bool, at: &Placement) -> Vec<HostTensor> {
        let (tp, r) = (at.spec.tp as usize, at.tp_rank);
        let read = |p: &str| ckpt.read(&name(src, &format!("self_attn.{p}"))).unwrap();
        let t = |n: &str, dtype, shape, data| tensor(name(DST, &format!("self_attn.{n}")), dtype, shape, data);
        let wdt = if quant { DType::F8E4M3 } else { DType::Bf16 };
        let (h, hd) = (a.o_proj.out_features, a.head_dim);
        let mut v = vec![
            t("q_norm.weight", DType::Bf16, vec![hd], read("q_norm.weight").data),
            t("k_norm.weight", DType::Bf16, vec![hd], read("k_norm.weight").data),
        ];
        let (mut w, mut s, mut rows) = (Vec::new(), Vec::new(), 0);
        for p in ["q_proj", "k_proj", "v_proj"] {
            let wt = read(&format!("{p}.weight"));
            let n = wt.meta.shape[0] / tp;
            w.extend(ref_rows(&wt, r * n, (r + 1) * n));
            rows += n;
            if quant {
                s.extend(widen(ref_rows(&read(&format!("{p}.weight_scale_inv")), r * n / 128, (r + 1) * n / 128)));
            }
        }
        v.push(t("qkv_proj.weight", wdt, vec![rows, h], w));
        if quant {
            v.push(t("qkv_proj.weight_scale", DType::F32, vec![s.len() / 4], s));
        }
        let c = a.o_proj.in_features / tp;
        v.push(t("o_proj.weight", wdt, vec![h, c], ref_cols(&read("o_proj.weight"), r * c, (r + 1) * c)));
        if quant {
            let s = widen(ref_cols(&read("o_proj.weight_scale_inv"), r * c / 128, (r + 1) * c / 128));
            v.push(t("o_proj.weight_scale", DType::F32, vec![s.len() / 4], s));
        }
        v
    }

    #[test]
    fn each_rank_gets_its_fused_and_sharded_attention() {
        for (gated, quant) in [(true, FP8), (false, FP8), (true, None)] {
            let a = FullAttention::new(&tiny(gated), quant);
            let (dir, ckpt) = checkpoint(&format!("attn-{gated}-{}", quant.is_some()), a.ckpt_sources(SRC));
            for tp in [1, 2] {
                for rank in 0..tp {
                    let at = at(tp, rank);
                    check_load(&a, &ckpt, &at, SRC, DST, &expected(&a, &ckpt, SRC, quant.is_some(), &at));
                }
            }
            std::fs::remove_dir_all(&dir).unwrap();
        }
    }

    /// The per-rank widths are the ones the block splits the fused projection
    /// by at run time.
    #[test]
    fn widths_agree_with_the_block() {
        for gated in [false, true] {
            let d = tiny(gated);
            let a = FullAttention::new(&d, FP8);
            for tp in [1u32, 2] {
                let w = QkvPrepare::widths(&d, ParallelSpec::tp(tp));
                let l = a.list_weights_meta(&at(tp as usize, 0), DST);
                let shape = |n: &str| l.iter().find(|m| m.name == name(DST, &format!("self_attn.{n}"))).unwrap().shape.clone();
                assert_eq!(shape("qkv_proj.weight"), vec![w.fused, d.hidden]);
                assert_eq!(shape("o_proj.weight"), vec![d.hidden, w.q_size]);
            }
        }
    }

    #[test]
    fn refuses_splits_and_checkpoints_it_cannot_take() {
        let a = FullAttention::new(&tiny(true), FP8);
        assert!(a.check_weights(&at(4, 0)).unwrap_err().0.contains("2 key/value heads cannot be split over 4 ranks"));
        assert!(a.check_weights(&at(3, 0)).unwrap_err().0.contains("4 query heads cannot be split over 3 ranks"));
        // 64-wide heads: one KV head per rank is half a scale block.
        let narrow = FullAttention::new(&decoder(256, 4, 2, 64, true), FP8);
        let err = narrow.check_weights(&at(2, 0)).unwrap_err().0;
        assert!(err.contains("k_proj") && err.contains("a rank's 64 is not a multiple of the 128-wide scale block"), "{err}");

        // A gated checkpoint read as ungated: q_proj is twice what the config implies.
        let (dir, ckpt) = checkpoint("attn-mismatch", a.ckpt_sources(SRC));
        let ungated = FullAttention::new(&tiny(false), FP8);
        let err = ungated.load_weights(&ckpt, &at(1, 0), SRC, DST, &mut Vec::new()).unwrap_err().0;
        assert!(err.contains("q_proj.weight` is F8E4M3 [1024, 256], the config implies F8E4M3 [512, 256]"), "{err}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Layer 3, the first full-attention layer, byte for byte.
    #[test]
    fn loads_the_real_full_attention_layer() {
        let Some(ckpt) = real() else { return };
        let (a, src) = (real_attention(), "model.language_model.layers.3");
        for (tp, rank) in [(1, 0), (2, 1)] {
            let at = at(tp, rank);
            check_load(&a, &ckpt, &at, src, DST, &expected(&a, &ckpt, src, true, &at));
        }
    }

    /// OCP FP8 E4M3 (`e4m3fn`: bias 7, no infinities) -> f32.
    fn e4m3(b: u8) -> f32 {
        let sign = if b & 0x80 != 0 { -1.0 } else { 1.0 };
        let (e, m) = ((b >> 3) & 0xF, b & 0x7);
        if e == 0xF && m == 0x7 {
            return f32::NAN;
        }
        sign * if e == 0 { (m as f32 / 8.0) * 2f32.powi(-6) } else { (1.0 + m as f32 / 8.0) * 2f32.powi(e as i32 - 7) }
    }

    /// `w[r][c] = fp8[r][c] · scale_inv[r/128][c/128]`, decoded independently.
    fn dequantize(w: &HostTensor, s: &HostTensor) -> Vec<f32> {
        let (rows, cols) = (w.meta.shape[0], w.meta.shape[1]);
        let s: Vec<f32> = s.data.chunks_exact(2).map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16)).collect();
        (0..rows * cols).map(|i| e4m3(w.data[i]) * s[(i / cols / 128) * cols.div_ceil(128) + (i % cols) / 128]).collect()
    }

    /// `y[t][n] = Σ_k x[t][k] · w[n][k]`, in f64.
    fn matmul_t(x: &[f32], w: &[f32], tokens: usize, n: usize, k: usize) -> Vec<f32> {
        (0..tokens * n).map(|i| (0..k).map(|c| x[i / n * k + c] as f64 * w[i % n * k + c] as f64).sum::<f64>() as f32).collect()
    }

    /// Activations dynamic FP8 quantization reproduces exactly: ±1 or ±0.5,
    /// a 1 in every 128-wide block.
    fn exact_activations(tokens: usize, k: usize) -> Vec<f32> {
        (0..tokens * k)
            .map(|i| {
                let h = (i as u32).wrapping_mul(2_654_435_761) >> 16;
                let mag = if i % 128 == 0 || h & 1 == 0 { 1.0 } else { 0.5 };
                if h & 2 == 0 { mag } else { -mag }
            })
            .collect()
    }

    fn rel_l2(got: &[f32], want: &[f32]) -> f64 {
        let (n, d) = got.iter().zip(want).fold((0.0, 0.0), |(n, d), (g, w)| (n + (*g as f64 - *w as f64).powi(2), d + (*w as f64).powi(2)));
        (n / d).sqrt()
    }

    /// End to end on the real layer: load each rank of 2, put it on the
    /// device, `lookup_weights` the bundle, and run the engine's own FP8 `linear`
    /// through the fused qkv and the row-parallel o projections. Each must
    /// match an f64 reference straight from the checkpoint — pinning the scale
    /// semantics, the row/column split and the q|k|v order — and the o_proj
    /// partials must add up to the unsplit projection.
    #[test]
    fn engine_gemms_on_the_looked_up_weights_match_a_reference() {
        use std::collections::HashMap;

        use hal_api::device::OpGroup;
        use hal_api::{Executor, Registry};

        use crate::nn::blocks::linear;
        use crate::tensor_mem::DeviceArena;
        use crate::testutil::{download_bf16, upload_bf16, upload_bytes, view};

        let Some(ckpt) = real() else { return };
        let a = real_attention();
        crate::register();
        let Ok(backend) = Registry::global().select_best() else { return };
        let Some(&device) = backend.devices().unwrap_or_default().first() else { return };
        let ctx = backend.open(device).unwrap();
        if [OpGroup::Matmul, OpGroup::Quant].iter().any(|g| !ctx.capabilities().op_groups.contains(g)) {
            eprintln!("backend lacks Matmul/Quant; skipping");
            return;
        }
        let stream = ctx.default_stream().clone();
        let exec = Executor::new(ctx.clone(), stream.clone());

        const T: usize = 2;
        const TP: usize = 2;
        let (h, q_rows, kv_rows, o_in) = (2048, 8192, 512, 4096);
        let src = "model.language_model.layers.3";
        let dense = |p: &str| {
            let r = |s: &str| ckpt.read(&format!("{src}.self_attn.{p}.{s}")).unwrap();
            dequantize(&r("weight"), &r("weight_scale_inv"))
        };
        let x = exact_activations(T, h);
        let full = |p: &str, n: usize| matmul_t(&x, &dense(p), T, n, h);
        let (rq, rk, rv) = (full("q_proj", q_rows), full("k_proj", kv_rows), full("v_proj", kv_rows));
        let wo = dense("o_proj");
        let xo = exact_activations(T, o_in);
        let mut summed = vec![0.0f64; T * h];

        for rank in 0..TP {
            let mut loaded: Vec<HostTensor> = Vec::new();
            a.load_weights(&ckpt, &at(TP, rank), src, DST, &mut loaded).unwrap();
            let arena = DeviceArena::with_capacity(ctx.clone(), 64 << 20).unwrap();
            let frame = arena.frame();
            let mut map = HashMap::new();
            for t in &loaded {
                let dev = frame.tensor(t.meta.dtype, &t.meta.shape);
                upload_bytes(&ctx, &*stream, dev.ptr(), &t.data);
                map.insert(t.meta.name.clone(), view(&dev));
            }
            let w = a.lookup_weights(&map, DST).unwrap();
            let run = |weight, x: &[f32], k: usize, n: usize| {
                let xd = frame.tensor(DType::Bf16, &[T, k]);
                upload_bf16(&ctx, &*stream, xd.ptr(), x);
                let ws = crate::nn::blocks::gemm_workspace(&exec, &frame);
                let y = linear(&exec, &frame, ws, view(&xd), weight, ctx.capabilities()).unwrap();
                download_bf16(&ctx, &*stream, y.ptr(), T * n)
            };

            // qkv: this rank's slices of q, k and v, stacked.
            let (lq, lkv) = (q_rows / TP, kv_rows / TP);
            let mut want = Vec::new();
            for t in 0..T {
                want.extend_from_slice(&rq[t * q_rows + rank * lq..][..lq]);
                want.extend_from_slice(&rk[t * kv_rows + rank * lkv..][..lkv]);
                want.extend_from_slice(&rv[t * kv_rows + rank * lkv..][..lkv]);
            }
            let err = rel_l2(&run(w.qkv_proj, &x, h, lq + 2 * lkv), &want);
            assert!(err < 0.01, "rank {rank}: qkv relative error {err}");

            // o_proj: this rank's input columns -> a partial of the output.
            let c = o_in / TP;
            let xr: Vec<f32> = (0..T).flat_map(|t| xo[t * o_in + rank * c..][..c].to_vec()).collect();
            let wr: Vec<f32> = (0..h).flat_map(|r| wo[r * o_in + rank * c..][..c].to_vec()).collect();
            let got = run(w.o_proj, &xr, c, h);
            let err = rel_l2(&got, &matmul_t(&xr, &wr, T, h, c));
            assert!(err < 0.01, "rank {rank}: o_proj partial relative error {err}");
            summed.iter_mut().zip(&got).for_each(|(s, g)| *s += *g as f64);
        }
        let summed: Vec<f32> = summed.iter().map(|v| *v as f32).collect();
        let err = rel_l2(&summed, &matmul_t(&xo, &wo, T, h, o_in));
        assert!(err < 0.01, "summed o_proj relative error {err}");
    }
}
