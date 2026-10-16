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
//! Names, under [`DecoderNames::src_root`] in the checkpoint and at the root
//! when resident: `embed_tokens`, `layers.{i}`, `norm`; per layer
//! `input_layernorm`, `post_attention_layernorm`, the mixer at the layer prefix
//! (it appends its own `self_attn` / `linear_attn`), the feed-forward under
//! `mlp`. The head is `lm_head` (checkpoint: [`DecoderNames::src_lm_head`], or
//! the embedding table when tied).

#![allow(unused_variables)] // interface skeleton: bodies are `todo!()`

use hal_api::tensor::TensorRef;

use super::{Component, Embedding, Linear, Norm, Placement};
use crate::nn::blocks::Weight;
use crate::weights::{Checkpoint, TensorMeta, WeightLookup, WeightResult, WeightStore};

/// Where a family's checkpoint keeps the decoder.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecoderNames {
    /// Prefix of the stack: `model` for most, `model.language_model` for
    /// multimodal wrappers such as Qwen3.5.
    pub src_root: String,
    /// The output head's prefix, usually `lm_head`.
    pub src_lm_head: String,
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
    /// Vocabulary-parallel.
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
    pub lm_head: Weight<'w>,
}

impl<M: Component, F: Component> Component for DecoderLayer<M, F> {
    type Weights<'w> = DecoderLayerRefs<'w, M, F>;

    fn check(&self, at: &Placement) -> WeightResult<()> {
        todo!()
    }

    fn layout(&self, at: &Placement, dst: &str) -> Vec<TensorMeta> {
        todo!()
    }

    fn load(&self, ckpt: &Checkpoint, at: &Placement, src: &str, dst: &str, out: &mut dyn WeightStore) -> WeightResult<()> {
        todo!()
    }

    fn lookup<'w>(&self, w: &'w dyn WeightLookup, dst: &str) -> WeightResult<DecoderLayerRefs<'w, M, F>> {
        todo!()
    }
}

impl<M: Component, F: Component> DecoderModel<M, F> {
    /// Checks every part against `at`, then lists every resident tensor
    /// [`load`](Self::load) will push, in order — the weight daemon's slab size
    /// and manifest.
    pub fn layout(&self, at: &Placement) -> WeightResult<Vec<TensorMeta>> {
        todo!()
    }

    /// Loads `at`'s share of every part from `ckpt` into `out`.
    pub fn load(&self, ckpt: &Checkpoint, at: &Placement, out: &mut dyn WeightStore) -> WeightResult<()> {
        todo!()
    }

    /// Every part's bundle, from what [`load`](Self::load) pushed.
    pub fn lookup<'w>(&self, w: &'w dyn WeightLookup) -> WeightResult<DecoderModelRefs<'w, M, F>> {
        todo!()
    }
}
