//! Qwen3.5 weights: the shared decoder skeleton ([`DecoderModel`]) filled in
//! for this family.
//!
//! The checkpoint is Hugging Face's `Qwen3_5MoeForConditionalGeneration`: the
//! language model sits under `model.language_model` and the head at
//! `lm_head`. Every layer's token mixer is gated full attention or Gated
//! DeltaNet, by `layer_types` — the [`Mixer`] enum — and its feed-forward a
//! sparse MoE with a gated shared expert.
//!
//! [`weights`] builds the tree once from the config. The weight daemon drives
//! its `load_weights` (through [`ModelFamily`](crate::models::ModelFamily));
//! the engine its `lookup_weights`, whose [`Qwen35WeightRefs`] the family turns
//! into blocks. Both walk this one tree, so they agree on every name.

use crate::config::qwen3_5::Qwen35Config;
use crate::config::{LayerKind, ModelConfig};
use crate::weights::components::{
    Component, DecoderLayer, DecoderModel, DecoderModelRefs, DecoderNames, Embedding, FullAttention,
    FullAttentionWeights, GatedDeltaNet, GatedDeltaNetWeights, Linear, Norm, SparseMoe, Split,
};
use crate::nn::Placement;
use crate::weights::{Checkpoint, TensorMeta, WeightLookup, WeightResult, WeightStore};

/// Qwen3.5's model: the decoder skeleton with a per-layer [`Mixer`] and a MoE
/// feed-forward.
pub type Qwen35Weights = DecoderModel<Mixer, SparseMoe>;

/// [`Qwen35Weights`], looked up.
pub type Qwen35WeightRefs<'w> = DecoderModelRefs<'w, Mixer, SparseMoe>;

/// A layer's token mixer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Mixer {
    /// Gated full attention (`self_attn`).
    Full(FullAttention),
    /// Gated DeltaNet (`linear_attn`).
    Linear(GatedDeltaNet),
}

/// A layer's mixer, looked up.
#[derive(Clone, Copy)]
pub enum MixerRefs<'w> {
    Full(FullAttentionWeights<'w>),
    Linear(GatedDeltaNetWeights<'w>),
}

/// Dispatches to the layer's mixer.
impl Component for Mixer {
    type Weights<'w> = MixerRefs<'w>;

    fn check_weights(&self, at: &Placement) -> WeightResult<()> {
        match self {
            Mixer::Full(a) => a.check_weights(at),
            Mixer::Linear(g) => g.check_weights(at),
        }
    }

    fn list_weights_meta(&self, at: &Placement, dst: &str) -> Vec<TensorMeta> {
        match self {
            Mixer::Full(a) => a.list_weights_meta(at, dst),
            Mixer::Linear(g) => g.list_weights_meta(at, dst),
        }
    }

    fn load_weights(&self, ckpt: &Checkpoint, at: &Placement, src: &str, dst: &str, out: &mut dyn WeightStore) -> WeightResult<()> {
        match self {
            Mixer::Full(a) => a.load_weights(ckpt, at, src, dst, out),
            Mixer::Linear(g) => g.load_weights(ckpt, at, src, dst, out),
        }
    }

    fn lookup_weights<'w>(&self, w: &'w dyn WeightLookup, dst: &str) -> WeightResult<MixerRefs<'w>> {
        Ok(match self {
            Mixer::Full(a) => MixerRefs::Full(a.lookup_weights(w, dst)?),
            Mixer::Linear(g) => MixerRefs::Linear(g.lookup_weights(w, dst)?),
        })
    }
}

/// Assembles the tree from the parsed config: one layer per `layer_types`
/// entry, shapes and quantization from `cfg` / `extra`.
pub fn weights(cfg: &ModelConfig, extra: &Qwen35Config) -> Qwen35Weights {
    let (d, la, moe, quant) = (&cfg.decoder, &extra.linear_attention, &extra.moe, cfg.quant);
    let h = d.hidden;
    let norm = |name: &str| Norm { name: name.into(), dim: h };
    let layers = cfg
        .layers
        .iter()
        .map(|kind| DecoderLayer {
            input_norm: norm("input_layernorm"),
            mixer: match kind {
                LayerKind::FullAttention => Mixer::Full(FullAttention::new(d, quant)),
                LayerKind::LinearAttention => {
                    let la = la.as_ref().expect("linear layers have a parsed GDN config");
                    Mixer::Linear(GatedDeltaNet::new(
                        h, la.key_heads, la.key_head_dim, la.value_heads, la.value_head_dim, la.conv_kernel, quant,
                    ))
                }
            },
            post_norm: norm("post_attention_layernorm"),
            ffn: SparseMoe::new(
                h,
                moe.num_experts,
                moe.experts_per_token,
                moe.expert_intermediate,
                Some(moe.shared_expert_intermediate),
                quant,
            ),
        })
        .collect();
    DecoderModel {
        names: DecoderNames { src_root: "model.language_model".into() },
        embed: Embedding { name: "embed_tokens".into(), vocab: cfg.vocab_size, hidden: h },
        layers,
        norm: norm("norm"),
        lm_head: Linear { name: "lm_head".into(), out_features: cfg.vocab_size, in_features: h, split: Split::Column, quant: None },
        tie_word_embeddings: extra.tie_word_embeddings,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::path::Path;

    use hal_api::dtype::DType;

    use super::*;
    use crate::config::Json;
    use crate::models::qwen3_5::Qwen35;
    use crate::models::{family_from_file, ModelFamily};
    use crate::weights::components::testkit::{at, checkpoint, ref_rows, Source, Sources};
    use crate::weights::HostTensor;

    impl Sources for Mixer {
        fn ckpt_sources(&self, src: &str) -> Vec<Source> {
            match self {
                Mixer::Full(a) => a.ckpt_sources(src),
                Mixer::Linear(g) => g.ckpt_sources(src),
            }
        }
    }

    /// Every checkpoint tensor `w` reads, as the Hugging Face checkpoint names
    /// them.
    fn model_sources(w: &Qwen35Weights) -> Vec<Source> {
        let root = &w.names.src_root;
        let mut v = w.embed.ckpt_sources(root);
        for (i, l) in w.layers.iter().enumerate() {
            let src = format!("{root}.layers.{i}");
            v.extend(l.input_norm.ckpt_sources(&src));
            v.extend(l.mixer.ckpt_sources(&src));
            v.extend(l.post_norm.ckpt_sources(&src));
            v.extend(l.ffn.ckpt_sources(&src));
        }
        v.extend(w.norm.ckpt_sources(root));
        if !w.tie_word_embeddings {
            v.extend(w.lm_head.ckpt_sources(""));
        }
        v
    }

    /// The repo's config shrunk to tiny shapes, with `layer_types`.
    fn tiny(layer_types: &[&str], tied: bool) -> Qwen35 {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("config.json");
        let mut doc: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        let t = &mut doc["text_config"];
        for (key, v) in [
            ("hidden_size", 256),
            ("num_attention_heads", 4),
            ("num_key_value_heads", 2),
            ("head_dim", 128),
            ("linear_num_key_heads", 2),
            ("linear_num_value_heads", 4),
            ("num_experts", 4),
            ("moe_intermediate_size", 256),
            ("shared_expert_intermediate_size", 256),
            ("vocab_size", 64),
            ("num_hidden_layers", layer_types.len()),
        ] {
            t[key] = v.into();
        }
        t["layer_types"] = layer_types.iter().map(|s| serde_json::Value::from(*s)).collect();
        doc["tie_word_embeddings"] = tied.into();
        Qwen35::parse(&Json::root(&doc)).unwrap()
    }

    fn get<'a>(ts: &'a [HostTensor], name: &str) -> &'a HostTensor {
        ts.iter().find(|t| t.meta.name == name).unwrap_or_else(|| panic!("no resident `{name}`"))
    }

    /// The whole tiny model, through the family: one linear- and one
    /// full-attention layer, every rank's layout is what it loads, and the
    /// model-level tensors are this rank's vocabulary rows (the components'
    /// own tests check every layer tensor byte for byte).
    #[test]
    fn loads_the_whole_model_through_the_family() {
        let family = tiny(&["linear_attention", "full_attention"], false);
        let w = family.weights();
        assert!(matches!(w.layers[0].mixer, Mixer::Linear(_)) && matches!(w.layers[1].mixer, Mixer::Full(_)));
        let (dir, ckpt) = checkpoint("qwen35", model_sources(&w));
        for tp in [1, 2] {
            for r in 0..tp {
                let at = at(tp, r);
                let mut got: Vec<HostTensor> = Vec::new();
                family.load_weights(&ckpt, &at, &mut got).unwrap();
                let metas: Vec<_> = got.iter().map(|t| t.meta.clone()).collect();
                assert_eq!(family.get_weights_meta(&at).unwrap(), metas);
                // 2 model-level + per layer 2 norms + MoE (router, 2 stacked x2,
                // shared 2x2, gate) = 12; linear attention 9, full attention 6.
                assert_eq!(metas.len(), 3 + 2 * 12 + 9 + 6);
                for (resident, src) in [("embed_tokens.weight", "model.language_model.embed_tokens.weight"), ("lm_head.weight", "lm_head.weight")] {
                    let t = get(&got, resident);
                    assert_eq!(t.meta.shape, vec![64 / tp, 256]);
                    assert_eq!(t.data, ref_rows(&ckpt.read(src).unwrap(), r * 64 / tp, (r + 1) * 64 / tp));
                }
                assert_eq!(get(&got, "norm.weight").data, ckpt.read("model.language_model.norm.weight").unwrap().data);
                assert_eq!(get(&got, "layers.1.self_attn.qkv_proj.weight").meta.dtype, DType::F8E4M3);
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Tied embeddings: no head tensor is read or stored.
    #[test]
    fn tied_embeddings_store_no_head() {
        let family = tiny(&["full_attention"], true);
        let (dir, ckpt) = checkpoint("qwen35-tied", model_sources(&family.weights()));
        assert!(!ckpt.contains("lm_head.weight"));
        let mut got: Vec<HostTensor> = Vec::new();
        family.load_weights(&ckpt, &at(1, 0), &mut got).unwrap();
        assert!(got.iter().all(|t| t.meta.name != "lm_head.weight"));
        assert_eq!(family.get_weights_meta(&at(1, 0)).unwrap().len(), got.len());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn refuses_what_the_ranks_cannot_hold_before_reading() {
        let family = tiny(&["linear_attention", "full_attention"], false);
        assert!(family.get_weights_meta(&at(4, 0)).unwrap_err().0.contains("cannot be split over 4 ranks"));
        assert!(family.get_weights_meta(&at(3, 0)).unwrap_err().0.contains("cannot be split over 3 ranks"));
    }

    /// A store that checks each tensor against the next layout entry, has it
    /// written, and drops it — the real model in bounded memory.
    struct Expect(VecDeque<crate::weights::TensorMeta>, usize);

    impl WeightStore for Expect {
        fn store_tensor(&mut self, meta: crate::weights::TensorMeta, fill: &mut dyn FnMut(&mut [u8])) -> WeightResult<()> {
            assert_eq!(Some(&meta), self.0.front(), "pushed out of layout order");
            self.0.pop_front();
            let mut buf = vec![0u8; meta.nbytes()];
            fill(&mut buf);
            self.1 += buf.len();
            Ok(())
        }
    }

    /// The real first four layers (three linear, one full attention), rank 1
    /// of 2, through the family selected from the checkpoint's config.
    #[test]
    fn loads_the_real_four_layer_model() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join(".weight/qwen3.6-4layers");
        if !dir.exists() {
            eprintln!("{} not generated; skipping", dir.display());
            return;
        }
        let family = family_from_file(&dir.join("config.json")).unwrap();
        let ckpt = Checkpoint::open(&dir).unwrap();
        let at = at(2, 1);
        let layout = family.get_weights_meta(&at).unwrap();
        let total: usize = layout.iter().map(|m| m.nbytes()).sum();
        let mut store = Expect(layout.into(), 0);
        family.load_weights(&ckpt, &at, &mut store).unwrap();
        assert!(store.0.is_empty(), "never pushed: {:?}", store.0.front());
        assert_eq!(store.1, total);
    }
}
