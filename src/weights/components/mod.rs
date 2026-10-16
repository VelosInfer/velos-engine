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
//! `models::qwen3_5::weights`) — and drives its `load` (for the weight daemon,
//! through [`ModelFamily`](crate::models::ModelFamily)) and `lookup` (to build
//! its blocks).
//!
//! Names: a component is handed two prefixes — `src`, where it sits in the
//! checkpoint, and `dst`, where it is resident — and appends its own
//! sub-names (the Hugging Face module paths) to both. The resident name of a
//! tensor is therefore defined once, by the component that pushes it and looks
//! it up.

mod attention;
mod decoder;
mod gdn;
mod linear;
mod mlp;

pub use attention::{FullAttention, FullAttentionWeights};
pub use decoder::{DecoderLayer, DecoderLayerRefs, DecoderModel, DecoderModelRefs, DecoderNames};
pub use gdn::{GatedDeltaNet, GatedDeltaNetWeights};
pub use linear::{Embedding, Linear, LinearPart, MergedLinear, Norm, Split};
pub use mlp::{GatedMlp, GatedMlpWeights, MoeWeights, SparseMoe};

use crate::nn::ParallelSpec;
use crate::weights::{Checkpoint, TensorMeta, WeightLookup, WeightResult, WeightStore};

/// Where this rank sits in the parallel group: the degrees of every axis (the
/// same [`ParallelSpec`] the forward runs under, identical on all ranks) and
/// this rank's index along each. A component reads only the axes that split
/// its weights — projections `tp`, routed experts `ep` (and `tp` inside an
/// expert) — and ignores the rest; an axis that only splits activations (data,
/// context, sequence parallel) never reaches here. Adding an axis adds a field,
/// not a parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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
    fn check(&self, at: &Placement) -> WeightResult<()>;

    /// The resident tensors [`load`](Self::load) will push under `dst`, in
    /// order, without reading anything: sizes the daemon's slab up front, and
    /// is what the engine's lookups are reconciled against.
    fn layout(&self, at: &Placement, dst: &str) -> Vec<TensorMeta>;

    /// Reads this component's tensors under `src` from `ckpt`, takes `at`'s
    /// share and pushes it under `dst`.
    fn load(&self, ckpt: &Checkpoint, at: &Placement, src: &str, dst: &str, out: &mut dyn WeightStore) -> WeightResult<()>;

    /// The bundle of what was pushed under `dst`.
    fn lookup<'w>(&self, w: &'w dyn WeightLookup, dst: &str) -> WeightResult<Self::Weights<'w>>;
}

/// `{prefix}.{rest}`.
pub fn join(prefix: &str, rest: &str) -> String {
    format!("{prefix}.{rest}")
}
