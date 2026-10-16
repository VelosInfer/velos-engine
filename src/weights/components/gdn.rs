//! Gated DeltaNet linear attention (`linear_attn.*`, Qwen3.5 / Qwen3-Next).
//!
//! | resident (under `dst`)         | from (under `src`)                         | split                          |
//! |--------------------------------|--------------------------------------------|--------------------------------|
//! | `linear_attn.in_proj_qkvz`     | `in_proj_qkv` (q, k, v sections), `in_proj_z` | rows of each, `[q \| k \| v \| z]` |
//! | `linear_attn.in_proj_ba`       | `in_proj_b`, `in_proj_a` (BF16)            | rows of each, `[b \| a]`        |
//! | `linear_attn.conv1d.weight`    | `conv1d.weight` `[C, 1, K]` → `[C, K]`     | channels of each q, k, v section |
//! | `linear_attn.A_log`, `dt_bias` | same, → F32                                | per value head                 |
//! | `linear_attn.norm.weight`      | same                                       | whole                          |
//! | `linear_attn.out_proj`         | same                                       | columns                        |
//!
//! A key head serves a contiguous group of value heads, so splitting both by
//! whole heads keeps each group on one rank.

#![allow(unused_variables)] // interface skeleton: bodies are `todo!()`

use hal_api::tensor::TensorRef;

use super::{Component, Linear, MergedLinear, Norm, Placement};
use crate::config::QuantConfig;
use crate::nn::blocks::Weight;
use crate::weights::{Checkpoint, TensorMeta, WeightLookup, WeightResult, WeightStore};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GatedDeltaNet {
    pub key_heads: usize,
    pub key_head_dim: usize,
    pub value_heads: usize,
    pub value_head_dim: usize,
    pub conv_kernel: usize,
    pub in_proj_qkvz: MergedLinear,
    pub in_proj_ba: MergedLinear,
    pub norm: Norm,
    pub out_proj: Linear,
}

/// This rank's value heads (and the key heads they read).
#[derive(Clone, Copy)]
pub struct GatedDeltaNetWeights<'w> {
    pub in_proj_qkvz: Weight<'w>,
    pub in_proj_ba: Weight<'w>,
    /// Depthwise causal conv taps over the q|k|v channels, `[channels, K]`.
    pub conv1d: TensorRef<'w>,
    /// Per value head, F32.
    pub a_log: TensorRef<'w>,
    pub dt_bias: TensorRef<'w>,
    /// Gated RMSNorm over one head's values, `[value_head_dim]`.
    pub norm: TensorRef<'w>,
    pub out_proj: Weight<'w>,
}

impl GatedDeltaNet {
    pub fn new(
        hidden: usize,
        key_heads: usize,
        key_head_dim: usize,
        value_heads: usize,
        value_head_dim: usize,
        conv_kernel: usize,
        quant: Option<QuantConfig>,
    ) -> Self {
        todo!()
    }
}

impl Component for GatedDeltaNet {
    type Weights<'w> = GatedDeltaNetWeights<'w>;

    fn check(&self, at: &Placement) -> WeightResult<()> {
        todo!()
    }

    fn layout(&self, at: &Placement, dst: &str) -> Vec<TensorMeta> {
        todo!()
    }

    fn load(&self, ckpt: &Checkpoint, at: &Placement, src: &str, dst: &str, out: &mut dyn WeightStore) -> WeightResult<()> {
        todo!()
    }

    fn lookup<'w>(&self, w: &'w dyn WeightLookup, dst: &str) -> WeightResult<GatedDeltaNetWeights<'w>> {
        todo!()
    }
}
