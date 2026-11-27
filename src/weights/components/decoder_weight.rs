//! The decoder-stack skeleton most models share — `embed_tokens` →
//! `layers.{i}` (norm → mixer → norm → feed-forward) → `norm` → `lm_head` —
//! generic over what each layer mixes with and feeds forward through.
//!
//! A family picks the two types: `DecoderModel<FullAttention, GatedMlp>` is a
//! Llama-style model as is; a family whose layers differ makes its own enum and
//! implements [`Component`] for it (Qwen3.5: `Mixer { Full, Linear }`,
//! `SparseMoe`). The skeleton walks the layers, joins the prefixes and calls the
//! parts; it never names a concrete mixer or feed-forward, so adding one does
//! not touch this file. A model whose layer shape differs (more norms, a vision
//! tower, …) does not fit and assembles its own.
//!
//! Names: the model-level parts sit under [`DecoderNames::src_root`] in the
//! checkpoint and at the resident root, each at its own sub-name
//! (`embed_tokens`, `norm`); layer `i` is handed `{src_root}.layers.{i}` /
//! `layers.{i}`, under which its parts carry theirs — the norms
//! `input_layernorm` / `post_attention_layernorm`, the mixer `self_attn.*` or
//! `linear_attn.*`, the feed-forward `mlp.*`. The head sits at the checkpoint
//! root (`lm_head`); when the embeddings are tied it has no tensor of its own
//! and looks the embedding table up instead.

use hal_api::tensor::TensorRef;

use super::{Component, Embedding, Linear, Norm};
use crate::nn::Placement;
use crate::nn::blocks::Weight;
use crate::weights::{Checkpoint, TensorMeta, WeightLookup, WeightResult, WeightStore};

/// Where a family's checkpoint keeps the decoder.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecoderNames {
    /// Prefix of the stack: `model` for most, `model.language_model` for
    /// multimodal wrappers such as Qwen3.5.
    pub src_root: String,
}

/// One decoder layer: `input_norm` → `mixer` → `post_norm` → `ffn`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecoderLayer<M, F> {
    pub input_norm: Norm,
    pub mixer: M,
    pub post_norm: Norm,
    pub ffn: F,
}

/// One layer, looked up.
pub struct DecoderLayerRefs<'w, M: Component, F: Component> {
    pub input_norm: TensorRef<'w>,
    pub mixer: M::Weights<'w>,
    pub post_norm: TensorRef<'w>,
    pub ffn: F::Weights<'w>,
}

/// A whole decoder model's weights, as components.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecoderModel<M, F> {
    pub names: DecoderNames,
    pub embed: Embedding,
    pub layers: Vec<DecoderLayer<M, F>>,
    pub norm: Norm,
    /// Vocabulary-parallel, at the checkpoint root.
    pub lm_head: Linear,
    /// The head reads the embedding table instead of its own weight.
    pub tie_word_embeddings: bool,
}

/// This rank's whole model, looked up: what the family's model builder turns
/// into blocks.
pub struct DecoderModelRefs<'w, M: Component, F: Component> {
    pub embed: TensorRef<'w>,
    pub layers: Vec<DecoderLayerRefs<'w, M, F>>,
    pub norm: TensorRef<'w>,
    /// The embedding table itself when tied (both are vocabulary-parallel).
    pub lm_head: Weight<'w>,
}

impl<M: Component, F: Component> Component for DecoderLayer<M, F> {
    type Weights<'w> = DecoderLayerRefs<'w, M, F>;

    fn check_weights(&self, at: &Placement) -> WeightResult<()> {
        self.mixer.check_weights(at)?;
        self.ffn.check_weights(at)
    }

    fn list_weights_meta(&self, at: &Placement, dst: &str) -> Vec<TensorMeta> {
        let mut v = self.input_norm.list_weights_meta(at, dst);
        v.extend(self.mixer.list_weights_meta(at, dst));
        v.extend(self.post_norm.list_weights_meta(at, dst));
        v.extend(self.ffn.list_weights_meta(at, dst));
        v
    }

    fn load_weights(&self, ckpt: &Checkpoint, at: &Placement, src: &str, dst: &str, out: &mut dyn WeightStore) -> WeightResult<()> {
        self.input_norm.load_weights(ckpt, at, src, dst, out)?;
        self.mixer.load_weights(ckpt, at, src, dst, out)?;
        self.post_norm.load_weights(ckpt, at, src, dst, out)?;
        self.ffn.load_weights(ckpt, at, src, dst, out)
    }

    fn lookup_weights<'w>(&self, w: &'w dyn WeightLookup, dst: &str) -> WeightResult<DecoderLayerRefs<'w, M, F>> {
        Ok(DecoderLayerRefs {
            input_norm: self.input_norm.lookup_weights(w, dst)?,
            mixer: self.mixer.lookup_weights(w, dst)?,
            post_norm: self.post_norm.lookup_weights(w, dst)?,
            ffn: self.ffn.lookup_weights(w, dst)?,
        })
    }
}

impl<M: Component, F: Component> DecoderModel<M, F> {
    /// Checks every part against `at`, then lists every resident tensor
    /// [`load_weights`](Self::load_weights) will push, in order — the weight
    /// daemon's slab size and manifest.
    pub fn list_weights_meta(&self, at: &Placement) -> WeightResult<Vec<TensorMeta>> {
        self.check_weights(at)?;
        let mut v = self.embed.list_weights_meta(at, "");
        for (i, layer) in self.layers.iter().enumerate() {
            v.extend(layer.list_weights_meta(at, &dst_layer(i)));
        }
        v.extend(self.norm.list_weights_meta(at, ""));
        if !self.tie_word_embeddings {
            v.extend(self.lm_head.list_weights_meta(at, ""));
        }
        Ok(v)
    }

    /// Loads `at`'s share of every part from `ckpt` into `out`.
    pub fn load_weights(&self, ckpt: &Checkpoint, at: &Placement, out: &mut dyn WeightStore) -> WeightResult<()> {
        self.check_weights(at)?;
        let root = &self.names.src_root;
        self.embed.load_weights(ckpt, at, root, "", out)?;
        for (i, layer) in self.layers.iter().enumerate() {
            layer.load_weights(ckpt, at, &format!("{root}.layers.{i}"), &dst_layer(i), out)?;
        }
        self.norm.load_weights(ckpt, at, root, "", out)?;
        if !self.tie_word_embeddings {
            self.lm_head.load_weights(ckpt, at, "", "", out)?;
        }
        Ok(())
    }

    /// Every part's bundle, from what [`load_weights`](Self::load_weights) pushed.
    pub fn lookup_weights<'w>(&self, w: &'w dyn WeightLookup) -> WeightResult<DecoderModelRefs<'w, M, F>> {
        let embed = self.embed.lookup_weights(w, "")?;
        Ok(DecoderModelRefs {
            embed,
            layers: self.layers.iter().enumerate().map(|(i, l)| l.lookup_weights(w, &dst_layer(i))).collect::<WeightResult<_>>()?,
            norm: self.norm.lookup_weights(w, "")?,
            lm_head: if self.tie_word_embeddings { Weight::Float(embed) } else { self.lm_head.lookup_weights(w, "")? },
        })
    }

    fn check_weights(&self, at: &Placement) -> WeightResult<()> {
        self.embed.check_weights(at)?;
        self.layers.iter().try_for_each(|l| l.check_weights(at))?;
        self.lm_head.check_weights(at)
    }
}

/// Resident prefix of layer `i`.
fn dst_layer(i: usize) -> String {
    format!("layers.{i}")
}
