//! Gated DeltaNet linear attention (`linear_attn.*`, Qwen3.5 / Qwen3-Next).
//!
//! | resident (under the layer)     | from (under the layer)                     | split                          |
//! |--------------------------------|--------------------------------------------|--------------------------------|
//! | `linear_attn.in_proj_qkvz`     | `in_proj_qkv` (q, k, v sections), `in_proj_z` | rows of each, `[q \| k \| v \| z]` |
//! | `linear_attn.in_proj_ba`       | `in_proj_b`, `in_proj_a` (BF16)            | rows of each, `[b \| a]`        |
//! | `linear_attn.conv1d.weight`    | `conv1d.weight` `[C, 1, K]` → `[C, K]`     | channels of each q, k, v section |
//! | `linear_attn.A_log`, `dt_bias` | same, → F32                                | per value head                 |
//! | `linear_attn.norm.weight`      | same, BF16/F32 → BF16                       | whole                          |
//! | `linear_attn.out_proj`         | same                                       | columns                        |
//!
//! Hugging Face splits `in_proj_qkv`'s output as `[key_dim, key_dim,
//! value_dim]`, and a key head serves a contiguous group of value heads
//! (`repeat_interleave`), so splitting q, k and v by whole heads each keeps
//! every group on one rank.

use hal_api::dtype::DType;
use hal_api::element::bf16;
use hal_api::tensor::TensorRef;

use super::{Component, Conv1d, Linear, LinearPart, MergedLinear, Norm, PerHead, Split, join};
use crate::nn::Placement;
use crate::config::QuantConfig;
use crate::nn::blocks::Weight;
use crate::weights::{Checkpoint, TensorMeta, WeightError, WeightLookup, WeightResult, WeightStore};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GatedDeltaNet {
    pub key_heads: usize,
    pub value_heads: usize,
    pub in_proj_qkvz: MergedLinear,
    pub in_proj_ba: MergedLinear,
    pub conv1d: Conv1d,
    pub a_log: PerHead,
    pub dt_bias: PerHead,
    pub norm: Norm,
    pub out_proj: Linear,
}

/// This rank's value heads (and the key heads they read).
#[derive(Clone, Copy)]
pub struct GatedDeltaNetWeights<'w> {
    pub in_proj_qkvz: Weight<'w>,
    pub in_proj_ba: Weight<'w>,
    /// Depthwise causal conv taps over the q|k|v channels, `[channels, K]`.
    pub conv1d: TensorRef<'w>,
    /// Per value head, F32.
    pub a_log: TensorRef<'w>,
    pub dt_bias: TensorRef<'w>,
    /// Gated RMSNorm over one head's values, `[value_head_dim]`.
    pub norm: TensorRef<'w>,
    pub out_proj: Weight<'w>,
}

impl GatedDeltaNet {
    /// Names follow Hugging Face's `*GatedDeltaNet` under the layer:
    /// `linear_attn.*`. `in_proj_a/b`, the conv and the per-head parameters
    /// are plain float whatever `quant` is.
    pub fn new(
        hidden: usize,
        key_heads: usize,
        key_head_dim: usize,
        value_heads: usize,
        value_head_dim: usize,
        conv_kernel: usize,
        quant: Option<QuantConfig>,
    ) -> Self {
        let (kd, vd, hv) = (key_heads * key_head_dim, value_heads * value_head_dim, value_heads);
        let part = |name: &str, offset, rows| LinearPart { name: format!("linear_attn.{name}"), offset, rows };
        Self {
            key_heads,
            value_heads,
            in_proj_qkvz: MergedLinear {
                name: "linear_attn.in_proj_qkvz".into(),
                in_features: hidden,
                parts: vec![
                    part("in_proj_qkv", 0, kd),
                    part("in_proj_qkv", kd, kd),
                    part("in_proj_qkv", 2 * kd, vd),
                    part("in_proj_z", 0, vd),
                ],
                quant,
            },
            in_proj_ba: MergedLinear {
                name: "linear_attn.in_proj_ba".into(),
                in_features: hidden,
                parts: vec![part("in_proj_b", 0, hv), part("in_proj_a", 0, hv)],
                quant: None,
            },
            conv1d: Conv1d { name: "linear_attn.conv1d".into(), sections: vec![kd, kd, vd], kernel: conv_kernel },
            a_log: PerHead { name: "linear_attn.A_log".into(), heads: hv },
            dt_bias: PerHead { name: "linear_attn.dt_bias".into(), heads: hv },
            norm: Norm { name: "linear_attn.norm".into(), dim: value_head_dim },
            out_proj: Linear { name: "linear_attn.out_proj".into(), out_features: hidden, in_features: vd, split: Split::Row, quant },
        }
    }

    /// Qwen checkpoints can keep this gated norm in F32. The runtime kernel
    /// uses BF16 weights with BF16 activations, so round only this component's
    /// F32 source to BF16; ordinary decoder norms keep their strict loader.
    fn load_norm_weights(&self, ckpt: &Checkpoint, at: &Placement, src: &str, dst: &str, out: &mut dyn WeightStore) -> WeightResult<()> {
        let name = join(src, &format!("{}.weight", self.norm.name));
        let v = ckpt.view(&name)?;
        if v.meta.dtype != DType::F32 {
            return self.norm.load_weights(ckpt, at, src, dst, out);
        }
        if v.meta.shape != [self.norm.dim] {
            return Err(WeightError(format!("`{name}` is {:?} {:?}, expected F32 [{}]", v.meta.dtype, v.meta.shape, self.norm.dim)));
        }
        let meta = self.norm.list_weights_meta(at, dst).remove(0);
        out.store_tensor(meta, &mut |d| {
            for (source, target) in v.data.chunks_exact(4).zip(d.chunks_exact_mut(2)) {
                let value = f32::from_le_bytes(source.try_into().unwrap());
                target.copy_from_slice(&bf16::from_f32(value).to_bits().to_le_bytes());
            }
        })
    }
}

impl Component for GatedDeltaNet {
    type Weights<'w> = GatedDeltaNetWeights<'w>;

    /// Whole key and value heads per rank, then each part's own split.
    fn check_weights(&self, at: &Placement) -> WeightResult<()> {
        let tp = at.spec.tp.max(1) as usize;
        for (what, n) in [("linear-attention key heads", self.key_heads), ("linear-attention value heads", self.value_heads)] {
            if n % tp != 0 {
                return Err(WeightError(format!("{n} {what} cannot be split over {tp} ranks")));
            }
        }
        self.in_proj_qkvz.check_weights(at)?;
        self.in_proj_ba.check_weights(at)?;
        self.conv1d.check_weights(at)?;
        self.a_log.check_weights(at)?;
        self.dt_bias.check_weights(at)?;
        self.out_proj.check_weights(at)
    }

    fn list_weights_meta(&self, at: &Placement, dst: &str) -> Vec<TensorMeta> {
        let mut v = self.in_proj_qkvz.list_weights_meta(at, dst);
        v.extend(self.in_proj_ba.list_weights_meta(at, dst));
        v.extend(self.conv1d.list_weights_meta(at, dst));
        v.extend(self.a_log.list_weights_meta(at, dst));
        v.extend(self.dt_bias.list_weights_meta(at, dst));
        v.extend(self.norm.list_weights_meta(at, dst));
        v.extend(self.out_proj.list_weights_meta(at, dst));
        v
    }

    fn load_weights(&self, ckpt: &Checkpoint, at: &Placement, src: &str, dst: &str, out: &mut dyn WeightStore) -> WeightResult<()> {
        self.check_weights(at)?;
        self.in_proj_qkvz.load_weights(ckpt, at, src, dst, out)?;
        self.in_proj_ba.load_weights(ckpt, at, src, dst, out)?;
        self.conv1d.load_weights(ckpt, at, src, dst, out)?;
        self.a_log.load_weights(ckpt, at, src, dst, out)?;
        self.dt_bias.load_weights(ckpt, at, src, dst, out)?;
        self.load_norm_weights(ckpt, at, src, dst, out)?;
        self.out_proj.load_weights(ckpt, at, src, dst, out)
    }

    fn lookup_weights<'w>(&self, w: &'w dyn WeightLookup, dst: &str) -> WeightResult<GatedDeltaNetWeights<'w>> {
        Ok(GatedDeltaNetWeights {
            in_proj_qkvz: self.in_proj_qkvz.lookup_weights(w, dst)?,
            in_proj_ba: self.in_proj_ba.lookup_weights(w, dst)?,
            conv1d: self.conv1d.lookup_weights(w, dst)?,
            a_log: self.a_log.lookup_weights(w, dst)?,
            dt_bias: self.dt_bias.lookup_weights(w, dst)?,
            norm: self.norm.lookup_weights(w, dst)?,
            out_proj: self.out_proj.lookup_weights(w, dst)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weights::components::testkit::{at, check_load, checkpoint, name, real, ref_cols, ref_rows, tensor, widen, Source, Sources};
    use crate::weights::HostTensor;

    const FP8: Option<QuantConfig> = Some(QuantConfig::Fp8Block { block: 128 });

    impl Sources for GatedDeltaNet {
        fn ckpt_sources(&self, src: &str) -> Vec<Source> {
            let mut v = self.in_proj_qkvz.ckpt_sources(src);
            v.extend(self.in_proj_ba.ckpt_sources(src));
            v.extend(self.conv1d.ckpt_sources(src));
            v.extend(self.a_log.ckpt_sources(src));
            v.extend(self.dt_bias.ckpt_sources(src));
            v.extend(self.norm.ckpt_sources(src));
            v.extend(self.out_proj.ckpt_sources(src));
            v
        }
    }

    /// 2 key heads, 4 value heads of 128, hidden 256, 4 conv taps.
    fn tiny() -> GatedDeltaNet {
        GatedDeltaNet::new(256, 2, 128, 4, 128, 4, FP8)
    }

    /// What `at`'s rank must get, straight from the checkpoint, in push order.
    fn expected(g: &GatedDeltaNet, ckpt: &Checkpoint, src: &str, dst: &str, tp: usize, r: usize) -> Vec<HostTensor> {
        let read = |n: &str| ckpt.read(&name(src, &format!("linear_attn.{n}"))).unwrap();
        let out = |n: &str| name(dst, &format!("linear_attn.{n}"));
        let (kd, vd, hv) = (g.conv1d.sections[0], g.conv1d.sections[2], g.value_heads);
        let h = g.out_proj.out_features;
        let share = |t: &HostTensor, off: usize, n: usize| ref_rows(t, off + r * n / tp, off + (r + 1) * n / tp);
        let (qkv, z, qkvs, zs) = (read("in_proj_qkv.weight"), read("in_proj_z.weight"), read("in_proj_qkv.weight_scale_inv"), read("in_proj_z.weight_scale_inv"));
        let sections = [(&qkv, &qkvs, 0, kd), (&qkv, &qkvs, kd, kd), (&qkv, &qkvs, 2 * kd, vd), (&z, &zs, 0, vd)];
        let w: Vec<u8> = sections.iter().flat_map(|(t, _, off, n)| share(t, *off, *n)).collect();
        let s: Vec<u8> = widen(sections.iter().flat_map(|(_, s, off, n)| share(s, off / 128, n / 128)).collect());
        let ba: Vec<u8> = [read("in_proj_b.weight"), read("in_proj_a.weight")].iter().flat_map(|t| share(t, 0, hv)).collect();
        let conv = read("conv1d.weight");
        let conv: Vec<u8> = [(0, kd), (kd, kd), (2 * kd, vd)].iter().flat_map(|(off, n)| share(&conv, *off, *n)).collect();
        let c = vd / tp;
        let o = read("out_proj.weight");
        let os = widen(ref_cols(&read("out_proj.weight_scale_inv"), r * c / 128, (r + 1) * c / 128));
        let norm = read("norm.weight");
        let norm = match norm.meta.dtype {
            DType::Bf16 => norm.data,
            DType::F32 => norm.data.chunks_exact(4).flat_map(|b| bf16::from_f32(f32::from_le_bytes(b.try_into().unwrap())).to_bits().to_le_bytes()).collect(),
            dtype => panic!("unexpected GDN norm dtype: {dtype:?}"),
        };
        vec![
            tensor(out("in_proj_qkvz.weight"), DType::F8E4M3, vec![(2 * kd + 2 * vd) / tp, h], w),
            tensor(out("in_proj_qkvz.weight_scale"), DType::F32, vec![s.len() / 4], s),
            tensor(out("in_proj_ba.weight"), DType::Bf16, vec![2 * hv / tp, h], ba),
            tensor(out("conv1d.weight"), DType::Bf16, vec![(2 * kd + vd) / tp, g.conv1d.kernel], conv),
            tensor(out("A_log"), DType::F32, vec![hv / tp], widen(share(&read("A_log"), 0, hv))),
            tensor(out("dt_bias"), DType::F32, vec![hv / tp], widen(share(&read("dt_bias"), 0, hv))),
            tensor(out("norm.weight"), DType::Bf16, vec![g.norm.dim], norm),
            tensor(out("out_proj.weight"), DType::F8E4M3, vec![h, c], ref_cols(&o, r * c, (r + 1) * c)),
            tensor(out("out_proj.weight_scale"), DType::F32, vec![os.len() / 4], os),
        ]
    }

    #[test]
    fn each_rank_gets_its_sections_heads_and_columns() {
        let g = tiny();
        let (dir, ckpt) = checkpoint("gdn", g.ckpt_sources("model.layers.0"));
        for tp in [1, 2] {
            for r in 0..tp {
                check_load(&g, &ckpt, &at(tp, r), "model.layers.0", "layers.0", &expected(&g, &ckpt, "model.layers.0", "layers.0", tp, r));
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn loads_bf16_and_fp32_gdn_norm_into_bf16_runtime_weights() {
        let g = GatedDeltaNet::new(8, 2, 2, 4, 8, 4, None);
        let src = "model.language_model.layers.0";
        let norm_name = format!("{src}.linear_attn.norm.weight");
        // Exact values, positive/negative halfway cases with even/odd BF16
        // mantissas, and just above a halfway point. Expected bits are literal
        // so this checks round-to-nearest-even rather than repeating the cast.
        let fp32 = [0x3f800000u32, 0x3f808000, 0x3f818000, 0x3f808001, 0xbf808000, 0xbf818000, 0, 0x80000000];
        let rounded = [0x3f80u16, 0x3f80, 0x3f82, 0x3f81, 0xbf80, 0xbf82, 0, 0x8000];
        // BF16 stays byte-for-byte intact, including a NaN payload.
        let bf16 = [0x3f80u16, 0xbf81, 0x7fc1, 0x0080, 0x0001, 0x8000, 0x7f80, 0xff80];
        for (dtype, data, expected) in [
            (DType::F32, fp32.into_iter().flat_map(u32::to_le_bytes).collect::<Vec<_>>(), rounded),
            (DType::Bf16, bf16.into_iter().flat_map(u16::to_le_bytes).collect::<Vec<_>>(), bf16),
        ] {
            let sources = g.ckpt_sources(src);
            let (dir, ckpt) = checkpoint(&format!("gdn-norm-{dtype:?}"), sources.clone());
            let mut tensors: Vec<_> = sources.iter().map(|(name, _, _)| ckpt.read(name).unwrap()).collect();
            drop(ckpt);
            let norm = tensors.iter_mut().find(|t| t.meta.name == norm_name).unwrap();
            norm.meta.dtype = dtype;
            norm.data = data;
            crate::weights::write_safetensors(&dir.join("model.safetensors"), &tensors);
            let ckpt = Checkpoint::open(&dir).unwrap();
            let expected: Vec<_> = expected.into_iter().flat_map(u16::to_le_bytes).collect();
            for (tp, rank) in [(1, 0), (2, 0), (2, 1)] {
                let at = at(tp, rank);
                let mut loaded = Vec::<HostTensor>::new();
                g.load_weights(&ckpt, &at, src, "layers.0", &mut loaded).unwrap();
                assert_eq!(g.list_weights_meta(&at, "layers.0"), loaded.iter().map(|t| t.meta.clone()).collect::<Vec<_>>());
                let norm = loaded.iter().find(|t| t.meta.name == "layers.0.linear_attn.norm.weight").unwrap();
                assert_eq!(norm.meta.dtype, DType::Bf16);
                assert_eq!(norm.data, expected);
            }
            if dtype == DType::F32 {
                assert!(g.norm.load_weights(&ckpt, &at(1, 0), src, "layers.0", &mut Vec::<HostTensor>::new()).is_err());
            }
            drop(ckpt);
            std::fs::remove_dir_all(dir).unwrap();
        }
    }

    #[test]
    fn rejects_fp32_gdn_norm_with_wrong_shape() {
        let g = GatedDeltaNet::new(8, 2, 2, 4, 8, 4, None);
        let (dir, ckpt) = checkpoint("gdn-norm-shape", vec![("linear_attn.norm.weight".into(), DType::F32, vec![4, 2])]);
        let err = g.load_norm_weights(&ckpt, &at(1, 0), "", "", &mut Vec::<HostTensor>::new()).unwrap_err();
        assert!(err.0.contains("expected F32 [8]"), "{err}");
        drop(ckpt);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn refuses_splits_it_cannot_make() {
        let g = tiny();
        assert!(g.check_weights(&at(4, 0)).unwrap_err().0.contains("2 linear-attention key heads cannot be split over 4 ranks"));
        // 64-wide key heads: a rank's q section is half a scale block.
        let narrow = GatedDeltaNet::new(256, 2, 64, 4, 128, 4, FP8);
        assert!(narrow.check_weights(&at(2, 0)).unwrap_err().0.contains("in_proj_qkv` rows 0..128: a rank's 64"));
    }

    /// Layer 0 of the real checkpoint: 16 key / 32 value heads of 128.
    #[test]
    fn loads_the_real_linear_attention_layer() {
        let Some(ckpt) = real() else { return };
        let g = GatedDeltaNet::new(2048, 16, 128, 32, 128, 4, FP8);
        let src = "model.language_model.layers.0";
        for (tp, r) in [(1, 0), (2, 1)] {
            check_load(&g, &ckpt, &at(tp, r), src, "layers.0", &expected(&g, &ckpt, src, "layers.0", tp, r));
        }
    }
}
