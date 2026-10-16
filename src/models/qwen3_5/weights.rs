//! Qwen3.5 weights: the shared decoder skeleton
//! ([`DecoderModel`]) filled in for
//! this family.
//!
//! The checkpoint is Hugging Face's `Qwen3_5MoeForConditionalGeneration`: the
//! language model sits under `model.language_model` and the head at
//! `lm_head`. Every layer's token mixer is gated full attention or Gated
//! DeltaNet, by `layer_types` — the [`Mixer`] enum — and its feed-forward a
//! sparse MoE with a gated shared expert.
//!
//! [`weights`] builds the tree once from the config. The weight daemon drives
//! its `load` (through [`ModelFamily`](crate::models::ModelFamily)); the engine
//! its `lookup`, whose [`Qwen35WeightRefs`] the family turns into blocks. Both
//! walk this one tree, so they agree on every name.

#![allow(unused_variables)] // interface skeleton: bodies are `todo!()`

use crate::config::qwen3_5::Qwen35Config;
use crate::config::ModelConfig;
use crate::weights::components::{
    Component, DecoderModel, DecoderModelRefs, FullAttention, FullAttentionWeights, GatedDeltaNet,
    GatedDeltaNetWeights, Placement, SparseMoe,
};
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

    fn check(&self, at: &Placement) -> WeightResult<()> {
        todo!()
    }

    fn layout(&self, at: &Placement, dst: &str) -> Vec<TensorMeta> {
        todo!()
    }

    fn load(&self, ckpt: &Checkpoint, at: &Placement, src: &str, dst: &str, out: &mut dyn WeightStore) -> WeightResult<()> {
        todo!()
    }

    fn lookup<'w>(&self, w: &'w dyn WeightLookup, dst: &str) -> WeightResult<MixerRefs<'w>> {
        todo!()
    }
}

/// Assembles the tree from the parsed config: names `model.language_model` /
/// `lm_head`, one layer per `layer_types` entry, shapes and quantization from
/// `cfg` / `extra`.
pub fn weights(cfg: &ModelConfig, extra: &Qwen35Config) -> Qwen35Weights {
    todo!()
}
