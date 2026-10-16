//! Feed-forward components: a dense gated MLP, and a sparse MoE made of
//! routed experts plus an optional gated shared expert.
//!
//! [`GatedMlp`] (`gate_proj`, `up_proj`, `down_proj` under `src`): resident
//! `gate_up_proj` = rows of each, `[gate | up]`; `down_proj` = columns.
//!
//! [`SparseMoe`] (under `src`): `gate.weight` (router, whole), the routed
//! `experts.{e}` each as a [`GatedMlp`] split by `tp` the same way and
//! **stacked** — resident `experts.gate_up_proj` `[E/ep, 2I/tp, H]` and
//! `experts.down_proj` `[E/ep, H, I/tp]` (`grouped_gemm`'s `b`) — then
//! `shared_expert` and `shared_expert_gate.weight` `[1, H]` (whole). With
//! expert parallelism a rank holds only its `ep_rank`'s `E/ep` consecutive
//! experts; with `ep = 1`, all of them.

#![allow(unused_variables)] // interface skeleton: bodies are `todo!()`

use hal_api::tensor::TensorRef;

use super::{Component, Linear, MergedLinear, Placement};
use crate::config::QuantConfig;
use crate::nn::blocks::Weight;
use crate::weights::{Checkpoint, TensorMeta, WeightLookup, WeightResult, WeightStore};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GatedMlp {
    pub intermediate: usize,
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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SparseMoe {
    pub experts: usize,
    pub experts_per_token: usize,
    /// The router `[E, H]`, replicated.
    pub router: Linear,
    /// One expert's layout; every expert has the same.
    pub expert: GatedMlp,
    pub shared_expert: Option<GatedMlp>,
    /// The shared expert's sigmoid gate `[1, H]`, replicated.
    pub shared_expert_gate: Option<Linear>,
}

#[derive(Clone, Copy)]
pub struct MoeWeights<'w> {
    pub router: Weight<'w>,
    /// `[E/ep, 2I/tp, H]`, each expert `[gate | up]`.
    pub experts_gate_up: Weight<'w>,
    /// `[E/ep, H, I/tp]`.
    pub experts_down: Weight<'w>,
    pub shared_expert: Option<GatedMlpWeights<'w>>,
    pub shared_expert_gate: Option<TensorRef<'w>>,
}

impl GatedMlp {
    pub fn new(hidden: usize, intermediate: usize, quant: Option<QuantConfig>) -> Self {
        todo!()
    }
}

impl Component for GatedMlp {
    type Weights<'w> = GatedMlpWeights<'w>;

    fn check(&self, at: &Placement) -> WeightResult<()> {
        todo!()
    }

    fn layout(&self, at: &Placement, dst: &str) -> Vec<TensorMeta> {
        todo!()
    }

    fn load(&self, ckpt: &Checkpoint, at: &Placement, src: &str, dst: &str, out: &mut dyn WeightStore) -> WeightResult<()> {
        todo!()
    }

    fn lookup<'w>(&self, w: &'w dyn WeightLookup, dst: &str) -> WeightResult<GatedMlpWeights<'w>> {
        todo!()
    }
}

impl Component for SparseMoe {
    type Weights<'w> = MoeWeights<'w>;

    fn check(&self, at: &Placement) -> WeightResult<()> {
        todo!()
    }

    fn layout(&self, at: &Placement, dst: &str) -> Vec<TensorMeta> {
        todo!()
    }

    fn load(&self, ckpt: &Checkpoint, at: &Placement, src: &str, dst: &str, out: &mut dyn WeightStore) -> WeightResult<()> {
        todo!()
    }

    fn lookup<'w>(&self, w: &'w dyn WeightLookup, dst: &str) -> WeightResult<MoeWeights<'w>> {
        todo!()
    }
}
