//! The model-family abstraction: what a parsed `config.json` gives the rest of
//! the engine. Family-agnostic code only ever sees a `Box<dyn ModelFamily>` and
//! the common [`ModelConfig`]; a family's own config stays inside it and is
//! used by its own methods. Which family a checkpoint is, is decided by
//! [`family_for`](super::family_for), the one place that knows them all.

use crate::config::ModelConfig;
use crate::nn::Model;
use crate::nn::Placement;
use crate::weights::{Checkpoint, TensorMeta, WeightLookup, WeightResult, WeightStore};

/// One model family, already parsed from its `config.json`.
pub trait ModelFamily: Send + Sync {
    /// The `model_type` it was selected by.
    fn model_type(&self) -> &str;

    /// The common config family-agnostic code reads.
    fn config(&self) -> &ModelConfig;

    /// Refuses what `at` cannot hold (heads that do not divide, misaligned
    /// FP8 shares, …), then lists every resident tensor
    /// [`load_weights`](Self::load_weights) will push, in order — what the
    /// weight daemon sizes its slab and writes its manifest from, before
    /// reading anything.
    fn get_weights_meta(&self, at: &Placement) -> WeightResult<Vec<TensorMeta>>;

    /// Reads `at`'s share of the model's weights from `ckpt` — split, fused,
    /// in the form the engine's blocks consume — and pushes each resident
    /// tensor into `out`.
    fn load_weights(&self, ckpt: &Checkpoint, at: &Placement, out: &mut dyn WeightStore) -> WeightResult<()>;

    /// The engine's start-up check of the resident weights it was handed: every
    /// tensor of `at`'s [`get_weights_meta`](Self::get_weights_meta) is in `w` with
    /// that dtype and shape, and the family's own lookup of the whole model
    /// resolves — so a slab from a different model, config or rank count is
    /// refused before anything runs.
    fn check_weight_meta(&self, at: &Placement, w: &dyn WeightLookup) -> WeightResult<()>;

    /// Looks the whole model up in the resident weights `w` and assembles it
    /// from the shared block pool ([`crate::nn::blocks`]), declaring this rank’s
    /// cache operands from the model config and resident weights. Expects `w` to have
    /// passed [`check_weight_meta`](Self::check_weight_meta) for this rank.
    fn build_model<'w>(&self, w: &'w dyn WeightLookup, at: Placement) -> WeightResult<Model<'w>>;
}
