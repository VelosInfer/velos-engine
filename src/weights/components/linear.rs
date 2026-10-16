//! Leaf components: the ones that read checkpoint tensors and split them.
//!
//! A projection `P` is `{P}.weight` `[out, in]` in the checkpoint, plus
//! `{P}.weight_scale_inv` (BF16 block grid) when FP8; resident as `{P}.weight`
//! plus `{P}.weight_scale` (the grid split the same way as the weight, F32,
//! flat). Splitting by rows splits the output features (column-parallel),
//! by columns the input features (row-parallel, partials all-reduced).

#![allow(unused_variables)] // interface skeleton: bodies are `todo!()`

use hal_api::tensor::TensorRef;

use super::{Component, Placement};
use crate::config::QuantConfig;
use crate::nn::blocks::Weight;
use crate::weights::{Checkpoint, TensorMeta, WeightLookup, WeightResult, WeightStore};

/// A norm weight `[dim]` (`{src}.weight`), whole on every rank.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Norm {
    pub dim: usize,
}

/// How a [`Linear`] is split over the ranks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Split {
    /// Whole on every rank (e.g. the MoE router).
    Replicated,
    /// Output rows `1/tp` each (q/k/v, gate/up, lm_head).
    Column,
    /// Input columns `1/tp` each (o_proj, down_proj, out_proj).
    Row,
}

/// One dense projection `[out_features, in_features]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Linear {
    pub out_features: usize,
    pub in_features: usize,
    pub split: Split,
    /// `None`: plain float (BF16) in the checkpoint, whatever the model's
    /// quantization — e.g. the router or `in_proj_a/b`.
    pub quant: Option<QuantConfig>,
}

/// A run of output rows `[offset, offset + rows)` of the checkpoint projection
/// at `{src}.{name}`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LinearPart {
    pub name: String,
    pub offset: usize,
    pub rows: usize,
}

/// Column-parallel projections fused into one resident projection: each rank
/// takes its share of every part, in order — `[q | k | v]`, `[gate | up]`,
/// or `[q | k | v | z]` where q, k, v are sections of one checkpoint tensor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MergedLinear {
    pub in_features: usize,
    pub parts: Vec<LinearPart>,
    pub quant: Option<QuantConfig>,
}

/// The token embedding table `[vocab, hidden]` (`{src}.weight`), split by
/// vocabulary rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Embedding {
    pub vocab: usize,
    pub hidden: usize,
}

impl Component for Norm {
    type Weights<'w> = TensorRef<'w>;

    fn check(&self, at: &Placement) -> WeightResult<()> {
        todo!()
    }

    fn layout(&self, at: &Placement, dst: &str) -> Vec<TensorMeta> {
        todo!()
    }

    fn load(&self, ckpt: &Checkpoint, at: &Placement, src: &str, dst: &str, out: &mut dyn WeightStore) -> WeightResult<()> {
        todo!()
    }

    fn lookup<'w>(&self, w: &'w dyn WeightLookup, dst: &str) -> WeightResult<TensorRef<'w>> {
        todo!()
    }
}

impl Component for Linear {
    type Weights<'w> = Weight<'w>;

    fn check(&self, at: &Placement) -> WeightResult<()> {
        todo!()
    }

    fn layout(&self, at: &Placement, dst: &str) -> Vec<TensorMeta> {
        todo!()
    }

    fn load(&self, ckpt: &Checkpoint, at: &Placement, src: &str, dst: &str, out: &mut dyn WeightStore) -> WeightResult<()> {
        todo!()
    }

    fn lookup<'w>(&self, w: &'w dyn WeightLookup, dst: &str) -> WeightResult<Weight<'w>> {
        todo!()
    }
}

impl Component for MergedLinear {
    type Weights<'w> = Weight<'w>;

    fn check(&self, at: &Placement) -> WeightResult<()> {
        todo!()
    }

    fn layout(&self, at: &Placement, dst: &str) -> Vec<TensorMeta> {
        todo!()
    }

    /// `src` is the prefix the parts' names are under; the fused projection
    /// is pushed as `dst`.
    fn load(&self, ckpt: &Checkpoint, at: &Placement, src: &str, dst: &str, out: &mut dyn WeightStore) -> WeightResult<()> {
        todo!()
    }

    fn lookup<'w>(&self, w: &'w dyn WeightLookup, dst: &str) -> WeightResult<Weight<'w>> {
        todo!()
    }
}

impl Component for Embedding {
    type Weights<'w> = TensorRef<'w>;

    fn check(&self, at: &Placement) -> WeightResult<()> {
        todo!()
    }

    fn layout(&self, at: &Placement, dst: &str) -> Vec<TensorMeta> {
        todo!()
    }

    fn load(&self, ckpt: &Checkpoint, at: &Placement, src: &str, dst: &str, out: &mut dyn WeightStore) -> WeightResult<()> {
        todo!()
    }

    fn lookup<'w>(&self, w: &'w dyn WeightLookup, dst: &str) -> WeightResult<TensorRef<'w>> {
        todo!()
    }
}
