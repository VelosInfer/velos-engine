//! Weight components: each one owns the weights of one piece of a model — which
//! checkpoint tensors it reads, how it splits them over the tensor-parallel
//! ranks, how it fuses them into resident tensors, and how the engine gets them
//! back as the bundle its block consumes. Building the blocks themselves stays
//! with the model factories.
//!
//! Components nest: leaves ([`Norm`], [`Linear`], [`MergedLinear`],
//! [`Embedding`]) do the actual reading and splitting; sub-layers
//! ([`FullAttention`], [`GatedDeltaNet`], [`GatedMlp`], [`SparseMoe`]) are made
//! of leaves; [`DecoderModel`] is the usual decoder stack, generic over each
//! layer's mixer and feed-forward. A family fills it in from its config —
//! picking those two types, its shapes and its checkpoint prefixes (e.g.
//! `models::qwen3_5::weights`) — and drives its `load_weights` (for the weight daemon,
//! through [`ModelFamily`](crate::models::ModelFamily)) and `lookup_weights` (to build
//! its blocks).
//!
//! Names: every component is handed the same two prefixes as its parent —
//! `src`, where the parent sits in the checkpoint, and `dst`, where it is
//! resident — and carries its own sub-name(s), set when it is constructed
//! (`Linear { name: "self_attn.o_proj", .. }`, the Hugging Face module path).
//! A parent passes `src` / `dst` straight through; only the leaves append their
//! names. So every name a component reads or writes is visible in its
//! constructor, and the resident name of a tensor is defined once, by the
//! component that pushes it and looks it up.

mod atten_weight;
mod decoder_weight;
mod gdn_weight;
mod linear;
mod mlp_weight;
#[cfg(test)]
pub(crate) mod testkit;

pub use atten_weight::{FullAttention, FullAttentionWeights};
pub use decoder_weight::{DecoderLayer, DecoderLayerRefs, DecoderModel, DecoderModelRefs, DecoderNames};
pub use gdn_weight::{GatedDeltaNet, GatedDeltaNetWeights};
pub use linear::{Conv1d, Embedding, Linear, LinearPart, MergedLinear, Norm, PerHead, Split};
pub use mlp_weight::{Experts, ExpertsWeights, GatedMlp, GatedMlpWeights, MoeWeights, SparseMoe};

use crate::nn::ParallelSpec;
use crate::weights::{Checkpoint, TensorMeta, WeightLookup, WeightResult, WeightStore};

/// Where this rank sits in the parallel group: the degrees of every axis (the
/// same [`ParallelSpec`] the forward runs under, identical on all ranks) and
/// this rank's index along each. A component reads only the axes that split
/// its weights — projections `tp`, routed experts `ep` (and `tp` inside an
/// expert) — and ignores the rest; an axis that only splits activations (data,
/// context, sequence parallel) never reaches here. Adding an axis adds a field,
/// not a parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Placement {
    pub spec: ParallelSpec,
    /// Index in the tensor-parallel group, `0..spec.tp`.
    pub tp_rank: usize,
    /// Index in the expert-parallel group, `0..spec.ep`.
    pub ep_rank: usize,
}

/// The contract every component implements.
pub trait Component {
    /// What the engine's block consumes: views of this rank's resident
    /// tensors.
    type Weights<'w>;

    /// Refuses a split this component cannot make at `at` — e.g. heads that do
    /// not divide over the tensor-parallel ranks, experts that do not divide
    /// over the expert-parallel ones, or a share that does not start on an FP8
    /// scale-block boundary — before anything is read.
    fn check_weights(&self, at: &Placement) -> WeightResult<()>;

    /// The resident tensors [`load_weights`](Self::load_weights) will push under the parent's
    /// `dst`, in order, without reading anything: sizes the daemon's slab up
    /// front, and is what the engine's lookups are reconciled against.
    fn list_weights_meta(&self, at: &Placement, dst: &str) -> Vec<TensorMeta>;

    /// Reads this component's tensors from `ckpt` under the parent's `src`,
    /// takes `at`'s share and pushes it under the parent's `dst` — each at the
    /// component's own sub-name.
    fn load_weights(&self, ckpt: &Checkpoint, at: &Placement, src: &str, dst: &str, out: &mut dyn WeightStore) -> WeightResult<()>;

    /// The bundle of what was pushed under the parent's `dst`.
    fn lookup_weights<'w>(&self, w: &'w dyn WeightLookup, dst: &str) -> WeightResult<Self::Weights<'w>>;
}

/// `{prefix}.{rest}`.
pub fn join(prefix: &str, rest: &str) -> String {
    // The model-level parts sit at the resident root, whose prefix is empty.
    if prefix.is_empty() { rest.to_string() } else { format!("{prefix}.{rest}") }
}
