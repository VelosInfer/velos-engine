//! Feed-forward components: a dense gated MLP, and a sparse MoE made of a
//! router, stacked routed experts and an optional gated shared expert.
//!
//! [`GatedMlp`] at `{name}` (`gate_proj`, `up_proj`, `down_proj`): resident
//! `{name}.gate_up_proj` = rows of each, `[gate | up]`; `{name}.down_proj` =
//! columns.
//!
//! [`SparseMoe`] under the layer (`mlp.*`): `mlp.gate` (router, whole), the
//! routed experts `mlp.experts.{e}` ([`Experts`]: each split by `tp` like a
//! [`GatedMlp`], then **stacked** — resident `mlp.experts.gate_up_proj`
//! `[E/ep, 2I/tp, H]` and `mlp.experts.down_proj` `[E/ep, H, I/tp]`, the
//! `grouped_gemm` `b` operand), then `mlp.shared_expert` and
//! `mlp.shared_expert_gate` `[1, H]` (whole). With expert parallelism a rank
//! holds only its `ep_rank`'s `E/ep` consecutive experts; with `ep = 1`, all.

use std::ops::Range;

use hal_api::dtype::DType;

use super::linear::{block, meta, projection, tp, weight_dtype};
use super::{join, Component, Linear, LinearPart, MergedLinear, Split};
use crate::nn::Placement;
use crate::config::QuantConfig;
use crate::nn::blocks::Weight;
use crate::weights::{Checkpoint, TensorMeta, WeightError, WeightLookup, WeightResult, WeightStore};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GatedMlp {
    pub gate_up_proj: MergedLinear,
    pub down_proj: Linear,
}

#[derive(Clone, Copy)]
pub struct GatedMlpWeights<'w> {
    /// `[gate | up]`, this rank's intermediate rows.
    pub gate_up_proj: Weight<'w>,
    /// Row-parallel.
    pub down_proj: Weight<'w>,
}

impl GatedMlp {
    /// The MLP at sub-name `name` (`mlp`, `mlp.shared_expert`,
    /// `mlp.experts.3`, …).
    pub fn new(name: &str, hidden: usize, intermediate: usize, quant: Option<QuantConfig>) -> Self {
        let part = |p: &str| LinearPart { name: format!("{name}.{p}"), offset: 0, rows: intermediate };
        Self {
            gate_up_proj: MergedLinear {
                name: format!("{name}.gate_up_proj"),
                in_features: hidden,
                parts: vec![part("gate_proj"), part("up_proj")],
                quant,
            },
            down_proj: Linear {
                name: format!("{name}.down_proj"),
                out_features: hidden,
                in_features: intermediate,
                split: Split::Row,
                quant,
            },
        }
    }
}

impl Component for GatedMlp {
    type Weights<'w> = GatedMlpWeights<'w>;

    fn check_weights(&self, at: &Placement) -> WeightResult<()> {
        self.gate_up_proj.check_weights(at)?;
        self.down_proj.check_weights(at)
    }

    fn list_weights_meta(&self, at: &Placement, dst: &str) -> Vec<TensorMeta> {
        let mut v = self.gate_up_proj.list_weights_meta(at, dst);
        v.extend(self.down_proj.list_weights_meta(at, dst));
        v
    }

    fn load_weights(&self, ckpt: &Checkpoint, at: &Placement, src: &str, dst: &str, out: &mut dyn WeightStore) -> WeightResult<()> {
        self.check_weights(at)?;
        self.gate_up_proj.load_weights(ckpt, at, src, dst, out)?;
        self.down_proj.load_weights(ckpt, at, src, dst, out)
    }

    fn lookup_weights<'w>(&self, w: &'w dyn WeightLookup, dst: &str) -> WeightResult<GatedMlpWeights<'w>> {
        Ok(GatedMlpWeights { gate_up_proj: self.gate_up_proj.lookup_weights(w, dst)?, down_proj: self.down_proj.lookup_weights(w, dst)? })
    }
}

/// The routed experts at `{name}.{e}` (`e` in `0..count`), each a [`GatedMlp`]
/// of the same shape, stacked into `{name}.gate_up_proj` and
/// `{name}.down_proj`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Experts {
    pub name: String,
    pub count: usize,
    pub hidden: usize,
    pub intermediate: usize,
    pub quant: Option<QuantConfig>,
}

/// This rank's experts, stacked.
#[derive(Clone, Copy)]
pub struct ExpertsWeights<'w> {
    /// `[E/ep, 2I/tp, H]`, each expert `[gate | up]`.
    pub gate_up_proj: Weight<'w>,
    /// `[E/ep, H, I/tp]`.
    pub down_proj: Weight<'w>,
}

impl Experts {
    /// Expert `e`'s own layout.
    fn expert(&self, e: usize) -> GatedMlp {
        GatedMlp::new(&format!("{}.{e}", self.name), self.hidden, self.intermediate, self.quant)
    }

    /// The experts this rank holds.
    fn local(&self, at: &Placement) -> Range<usize> {
        let per = self.count / (at.spec.ep.max(1) as usize);
        at.ep_rank * per..(at.ep_rank + 1) * per
    }

    /// Loads the packed layout newer Hugging Face exports write: one
    /// `{name}.gate_up_proj` `[E, 2I, H]` (each expert `[gate | up]`) and one
    /// `{name}.down_proj` `[E, H, I]`, no `.weight` suffix. Plain float only;
    /// the per-expert path handles the block-scale checkpoints.
    fn load_packed(&self, ckpt: &Checkpoint, at: &Placement, src: &str, dst: &str, out: &mut dyn WeightStore) -> WeightResult<()> {
        if block(self.quant).is_some() {
            return Err(WeightError(format!("`{src}.{}`: packed experts are only supported unquantized", self.name)));
        }
        let (e, h, i) = (self.count, self.hidden, self.intermediate);
        let view = |p: &str, shape: [usize; 3]| {
            let v = ckpt.view(&join(src, &format!("{}.{p}", self.name)))?;
            if v.meta.dtype != weight_dtype(self.quant) || v.meta.shape != shape {
                return Err(WeightError(format!(
                    "`{}`: {:?} {:?}, expected {:?} {shape:?}",
                    v.meta.name,
                    v.meta.dtype,
                    v.meta.shape,
                    weight_dtype(self.quant)
                )));
            }
            Ok(v)
        };
        let gate_up = view("gate_up_proj", [e, 2 * i, h])?;
        let down = view("down_proj", [e, h, i])?;
        let es = crate::tensor_mem::dtype_bytes(weight_dtype(self.quant));
        let (r, n) = (at.tp_rank, i / tp(at));
        let mut metas = self.list_weights_meta(at, dst).into_iter();
        let local = self.local(at);
        // Per expert: this rank's gate rows, then its up rows.
        out.store_tensor(metas.next().expect("gate_up_proj"), &mut |d| {
            let (row, expert) = (h * es, 2 * i * h * es);
            let mut at = 0;
            for x in local.clone() {
                for half in [0, i] {
                    let from = x * expert + (half + r * n) * row;
                    d[at..at + n * row].copy_from_slice(&gate_up.data[from..from + n * row]);
                    at += n * row;
                }
            }
        })?;
        // Per expert: every hidden row, this rank's intermediate columns.
        out.store_tensor(metas.next().expect("down_proj"), &mut |d| {
            let (row, expert) = (i * es, h * i * es);
            let mut at = 0;
            for x in local.clone() {
                for y in 0..h {
                    let from = x * expert + y * row + r * n * es;
                    d[at..at + n * es].copy_from_slice(&down.data[from..from + n * es]);
                    at += n * es;
                }
            }
        })
    }
}

impl Component for Experts {
    type Weights<'w> = ExpertsWeights<'w>;

    fn check_weights(&self, at: &Placement) -> WeightResult<()> {
        let ep = at.spec.ep.max(1) as usize;
        if self.count % ep != 0 || at.ep_rank >= ep {
            return Err(WeightError(format!("{} experts cannot be split over {ep} expert-parallel ranks (rank {})", self.count, at.ep_rank)));
        }
        self.expert(0).check_weights(at)
    }

    fn list_weights_meta(&self, at: &Placement, dst: &str) -> Vec<TensorMeta> {
        let (n, h, i) = (self.local(at).len(), self.hidden, self.intermediate / tp(at));
        let one = self.expert(0);
        let name = |p: &str| join(dst, &format!("{}.{p}", self.name));
        let mut v = vec![meta(name("gate_up_proj.weight"), weight_dtype(self.quant), vec![n, 2 * i, h])];
        if let Some(s) = one.gate_up_proj.scale_len(at) {
            v.push(meta(name("gate_up_proj.weight_scale"), DType::F32, vec![n * s]));
        }
        v.push(meta(name("down_proj.weight"), weight_dtype(self.quant), vec![n, h, i]));
        if let Some(s) = one.down_proj.scale_len(at) {
            v.push(meta(name("down_proj.weight_scale"), DType::F32, vec![n * s]));
        }
        v
    }

    fn load_weights(&self, ckpt: &Checkpoint, at: &Placement, src: &str, dst: &str, out: &mut dyn WeightStore) -> WeightResult<()> {
        self.check_weights(at)?;
        if ckpt.contains(&join(src, &format!("{}.gate_up_proj", self.name))) {
            return self.load_packed(ckpt, at, src, dst, out);
        }
        // Every local expert's tensors checked and mapped before anything is stored.
        let experts: Vec<GatedMlp> = self.local(at).map(|e| self.expert(e)).collect();
        let mut sources = Vec::with_capacity(experts.len());
        for x in &experts {
            sources.push((x.gate_up_proj.sources(ckpt, src)?, x.down_proj.sources(ckpt, src)?));
        }
        let layout = self.list_weights_meta(at, dst);
        let quantized = block(self.quant).is_some();
        // Expert after expert, into each stacked tensor in layout order.
        let mut metas = layout.into_iter();
        let mut put = |out: &mut dyn WeightStore, write: &dyn Fn(usize, &mut [u8]) -> usize| {
            let m = metas.next().expect("layout lists every stacked tensor");
            out.store_tensor(m, &mut |d| {
                let mut n = 0;
                for k in 0..experts.len() {
                    n += write(k, &mut d[n..]);
                }
            })
        };
        put(out, &|k, d| experts[k].gate_up_proj.write_weight(&sources[k].0, at, d))?;
        if quantized {
            put(out, &|k, d| experts[k].gate_up_proj.write_scale(&sources[k].0, at, d))?;
        }
        put(out, &|k, d| experts[k].down_proj.write_weight(&sources[k].1, at, d))?;
        if quantized {
            put(out, &|k, d| experts[k].down_proj.write_scale(&sources[k].1, at, d))?;
        }
        Ok(())
    }

    fn lookup_weights<'w>(&self, w: &'w dyn WeightLookup, dst: &str) -> WeightResult<ExpertsWeights<'w>> {
        let name = |p: &str| join(dst, &format!("{}.{p}", self.name));
        Ok(ExpertsWeights {
            gate_up_proj: projection(w, &name("gate_up_proj"), self.quant)?,
            down_proj: projection(w, &name("down_proj"), self.quant)?,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SparseMoe {
    pub experts_per_token: usize,
    /// The router `[E, H]`, replicated, plain float.
    pub router: Linear,
    pub experts: Experts,
    pub shared_expert: Option<GatedMlp>,
    /// The shared expert's sigmoid gate `[1, H]`, replicated, plain float.
    pub shared_expert_gate: Option<Linear>,
}

#[derive(Clone, Copy)]
pub struct MoeWeights<'w> {
    pub router: Weight<'w>,
    pub experts: ExpertsWeights<'w>,
    pub shared_expert: Option<GatedMlpWeights<'w>>,
    pub shared_expert_gate: Option<Weight<'w>>,
}

impl SparseMoe {
    /// Names follow Hugging Face's `*SparseMoeBlock` under the layer:
    /// `mlp.gate`, `mlp.experts.{e}`, `mlp.shared_expert(_gate)`. A shared
    /// expert (and its gate) exists iff `shared_intermediate` is given.
    pub fn new(
        hidden: usize,
        experts: usize,
        experts_per_token: usize,
        intermediate: usize,
        shared_intermediate: Option<usize>,
        quant: Option<QuantConfig>,
    ) -> Self {
        let plain = |name: &str, out_features| Linear { name: name.into(), out_features, in_features: hidden, split: Split::Replicated, quant: None };
        Self {
            experts_per_token,
            router: plain("mlp.gate", experts),
            experts: Experts { name: "mlp.experts".into(), count: experts, hidden, intermediate, quant },
            shared_expert: shared_intermediate.map(|i| GatedMlp::new("mlp.shared_expert", hidden, i, quant)),
            shared_expert_gate: shared_intermediate.map(|_| plain("mlp.shared_expert_gate", 1)),
        }
    }
}

impl Component for SparseMoe {
    type Weights<'w> = MoeWeights<'w>;

    fn check_weights(&self, at: &Placement) -> WeightResult<()> {
        self.router.check_weights(at)?;
        self.experts.check_weights(at)?;
        if let Some(s) = &self.shared_expert {
            s.check_weights(at)?;
        }
        Ok(())
    }

    fn list_weights_meta(&self, at: &Placement, dst: &str) -> Vec<TensorMeta> {
        let mut v = self.router.list_weights_meta(at, dst);
        v.extend(self.experts.list_weights_meta(at, dst));
        if let Some(s) = &self.shared_expert {
            v.extend(s.list_weights_meta(at, dst));
        }
        if let Some(g) = &self.shared_expert_gate {
            v.extend(g.list_weights_meta(at, dst));
        }
        v
    }

    fn load_weights(&self, ckpt: &Checkpoint, at: &Placement, src: &str, dst: &str, out: &mut dyn WeightStore) -> WeightResult<()> {
        self.check_weights(at)?;
        self.router.load_weights(ckpt, at, src, dst, out)?;
        self.experts.load_weights(ckpt, at, src, dst, out)?;
        if let Some(s) = &self.shared_expert {
            s.load_weights(ckpt, at, src, dst, out)?;
        }
        if let Some(g) = &self.shared_expert_gate {
            g.load_weights(ckpt, at, src, dst, out)?;
        }
        Ok(())
    }

    fn lookup_weights<'w>(&self, w: &'w dyn WeightLookup, dst: &str) -> WeightResult<MoeWeights<'w>> {
        Ok(MoeWeights {
            router: self.router.lookup_weights(w, dst)?,
            experts: self.experts.lookup_weights(w, dst)?,
            shared_expert: self.shared_expert.as_ref().map(|s| s.lookup_weights(w, dst)).transpose()?,
            shared_expert_gate: self.shared_expert_gate.as_ref().map(|g| g.lookup_weights(w, dst)).transpose()?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weights::components::testkit::{at, at_ep, check_load, checkpoint, name, real, ref_cols, ref_rows, tensor, widen, Source, Sources};
    use crate::weights::HostTensor;

    const FP8: Option<QuantConfig> = Some(QuantConfig::Fp8Block { block: 128 });
    const SRC: &str = "model.layers.0";
    const DST: &str = "layers.0";

    impl Sources for GatedMlp {
        fn ckpt_sources(&self, src: &str) -> Vec<Source> {
            let mut v = self.gate_up_proj.ckpt_sources(src);
            v.extend(self.down_proj.ckpt_sources(src));
            v
        }
    }

    impl Sources for SparseMoe {
        fn ckpt_sources(&self, src: &str) -> Vec<Source> {
            let mut v = self.router.ckpt_sources(src);
            v.extend((0..self.experts.count).flat_map(|e| self.experts.expert(e).ckpt_sources(src)));
            v.extend(self.shared_expert.iter().flat_map(|s| s.ckpt_sources(src)));
            v.extend(self.shared_expert_gate.iter().flat_map(|g| g.ckpt_sources(src)));
            v
        }
    }

    /// 4 experts and a shared expert, intermediate 256, hidden 256.
    fn tiny() -> SparseMoe {
        SparseMoe::new(256, 4, 2, 256, Some(256), FP8)
    }

    /// One gated MLP at `mlp` (`mlp.gate_proj`, …), straight from the
    /// checkpoint: weight bytes of `[gate | up]` rows, their scale rows, down
    /// columns and theirs.
    fn mlp_parts(ckpt: &Checkpoint, src: &str, mlp: &str, tp: usize, r: usize) -> [Vec<u8>; 4] {
        let read = |p: &str| ckpt.read(&name(src, &format!("{mlp}.{p}"))).unwrap();
        let rows = |t: &HostTensor| {
            let n = t.meta.shape[0] / tp;
            ref_rows(t, r * n, (r + 1) * n)
        };
        let cols = |t: &HostTensor| {
            let c = t.meta.shape[1] / tp;
            ref_cols(t, r * c, (r + 1) * c)
        };
        let gu: Vec<u8> = ["gate_proj", "up_proj"].iter().flat_map(|p| rows(&read(&format!("{p}.weight")))).collect();
        let gus: Vec<u8> = widen(["gate_proj", "up_proj"].iter().flat_map(|p| rows(&read(&format!("{p}.weight_scale_inv")))).collect());
        [gu, gus, cols(&read("down_proj.weight")), widen(cols(&read("down_proj.weight_scale_inv")))]
    }

    /// What `at`'s rank must get for `moe`, in push order.
    fn expected(moe: &SparseMoe, ckpt: &Checkpoint, src: &str, at: &Placement) -> Vec<HostTensor> {
        let (tp, r) = (at.spec.tp as usize, at.tp_rank);
        let (h, e, i) = (moe.experts.hidden, moe.experts.count, moe.experts.intermediate);
        let out = |n: &str| name(DST, &format!("mlp.{n}"));
        let per = e / at.spec.ep as usize;
        let local = at.ep_rank * per..(at.ep_rank + 1) * per;
        let mut stacked: [Vec<u8>; 4] = Default::default();
        for x in local.clone() {
            for (s, part) in stacked.iter_mut().zip(mlp_parts(ckpt, src, &format!("mlp.experts.{x}"), tp, r)) {
                s.extend(part);
            }
        }
        let [gu, gus, d, ds] = stacked;
        let [sgu, sgus, sd, sds] = mlp_parts(ckpt, src, "mlp.shared_expert", tp, r);
        let n = local.len();
        let f32s = |name: &str, data: Vec<u8>| tensor(out(name), DType::F32, vec![data.len() / 4], data);
        vec![
            tensor(out("gate.weight"), DType::Bf16, vec![e, h], ckpt.read(&name(src, "mlp.gate.weight")).unwrap().data),
            tensor(out("experts.gate_up_proj.weight"), DType::F8E4M3, vec![n, 2 * i / tp, h], gu),
            f32s("experts.gate_up_proj.weight_scale", gus),
            tensor(out("experts.down_proj.weight"), DType::F8E4M3, vec![n, h, i / tp], d),
            f32s("experts.down_proj.weight_scale", ds),
            tensor(out("shared_expert.gate_up_proj.weight"), DType::F8E4M3, vec![2 * i / tp, h], sgu),
            f32s("shared_expert.gate_up_proj.weight_scale", sgus),
            tensor(out("shared_expert.down_proj.weight"), DType::F8E4M3, vec![h, i / tp], sd),
            f32s("shared_expert.down_proj.weight_scale", sds),
            tensor(out("shared_expert_gate.weight"), DType::Bf16, vec![1, h], ckpt.read(&name(src, "mlp.shared_expert_gate.weight")).unwrap().data),
        ]
    }

    #[test]
    fn each_rank_gets_its_experts_stacked_and_split() {
        let moe = tiny();
        let (dir, ckpt) = checkpoint("moe", moe.ckpt_sources(SRC));
        for (tp, ep) in [(1, 1), (2, 1), (1, 2), (2, 2)] {
            for tr in 0..tp {
                for er in 0..ep {
                    let at = at_ep(tp, tr, ep, er);
                    check_load(&moe, &ckpt, &at, SRC, DST, &expected(&moe, &ckpt, SRC, &at));
                }
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A packed `[E, 2I, H]` / `[E, H, I]` checkpoint loads to the same bytes
    /// as the per-expert checkpoint it was packed from, on every split.
    #[test]
    fn packed_experts_load_like_per_expert_ones() {
        let moe = SparseMoe::new(64, 4, 2, 32, Some(32), None);
        let (dir, ckpt) = checkpoint("moe-bf16", moe.ckpt_sources(SRC));
        let read = |e: usize, p: &str| ckpt.read(&name(SRC, &format!("mlp.experts.{e}.{p}.weight"))).unwrap().data;
        let (e, h, i) = (4, 64, 32);
        let mut ts: Vec<HostTensor> = moe
            .ckpt_sources(SRC)
            .into_iter()
            .filter(|(n, _, _)| !n.contains("mlp.experts."))
            .map(|(n, _, _)| ckpt.read(&n).unwrap())
            .collect();
        let gate_up = (0..e).flat_map(|x| [read(x, "gate_proj"), read(x, "up_proj")].concat()).collect();
        let down = (0..e).flat_map(|x| read(x, "down_proj")).collect();
        ts.push(tensor(name(SRC, "mlp.experts.gate_up_proj"), DType::Bf16, vec![e, 2 * i, h], gate_up));
        ts.push(tensor(name(SRC, "mlp.experts.down_proj"), DType::Bf16, vec![e, h, i], down));
        let packed_dir = dir.with_extension("packed");
        std::fs::create_dir_all(&packed_dir).unwrap();
        crate::weights::write_safetensors(&packed_dir.join("model.safetensors"), &ts);
        let packed = Checkpoint::open(&packed_dir).unwrap();
        for (tp, ep) in [(1, 1), (2, 1), (1, 2), (2, 2)] {
            for tr in 0..tp {
                for er in 0..ep {
                    let at = at_ep(tp, tr, ep, er);
                    let mut want: Vec<HostTensor> = Vec::new();
                    moe.load_weights(&ckpt, &at, SRC, DST, &mut want).unwrap();
                    check_load(&moe, &packed, &at, SRC, DST, &want);
                }
            }
        }
        // A packed tensor of the wrong shape is refused, not misread.
        let small = SparseMoe::new(64, 4, 2, 16, Some(32), None);
        let err = small.load_weights(&packed, &at(1, 0), SRC, DST, &mut Vec::new()).unwrap_err().0;
        assert!(err.contains("expected Bf16 [4, 32, 64]"), "{err}");
        std::fs::remove_dir_all(&dir).unwrap();
        std::fs::remove_dir_all(&packed_dir).unwrap();
    }

    #[test]
    fn refuses_splits_it_cannot_make() {
        let moe = tiny();
        assert!(moe.check_weights(&at_ep(1, 0, 3, 0)).unwrap_err().0.contains("4 experts cannot be split over 3 expert-parallel ranks"));
        // Intermediate 256 over 4 ranks: 64 rows each, half a scale block.
        let err = moe.check_weights(&at(4, 0)).unwrap_err().0;
        assert!(err.contains("gate_proj` rows 0..256: a rank's 64"), "{err}");
    }

    /// The MoE of layer 0 of the real checkpoint: 256 experts and a shared
    /// expert of 512, hidden 2048.
    #[test]
    fn loads_the_real_moe() {
        let Some(ckpt) = real() else { return };
        let moe = SparseMoe::new(2048, 256, 8, 512, Some(512), FP8);
        let src = "model.language_model.layers.0";
        let at = at(2, 1);
        check_load(&moe, &ckpt, &at, src, DST, &expected(&moe, &ckpt, src, &at));
    }
}
