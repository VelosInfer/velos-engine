//! Full (softmax) attention: `self_attn.{q,k,v,o}_proj` and the QK-norms.
//!
//! | resident (under `dst`)      | from (under `src`)               | split                         |
//! |-----------------------------|----------------------------------|-------------------------------|
//! | `self_attn.qkv_proj`        | `self_attn.q_proj`, `k_proj`, `v_proj` | rows of each, `[q \| k \| v]` |
//! | `self_attn.o_proj`          | `self_attn.o_proj`               | columns                       |
//! | `self_attn.q_norm`, `k_norm`| same                             | whole                         |
//!
//! Rows are split by whole heads; with the output gate a query head is
//! `[q | gate]` (`2·D` rows), so it travels with its head. The per-rank widths
//! must equal what the block splits at run time (`QkvPrepare::widths`).

#![allow(unused_variables)] // interface skeleton: bodies are `todo!()`

use hal_api::tensor::TensorRef;

use super::{Component, Linear, MergedLinear, Norm, Placement};
use crate::config::{DecoderConfig, QuantConfig};
use crate::nn::blocks::Weight;
use crate::weights::{Checkpoint, TensorMeta, WeightLookup, WeightResult, WeightStore};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FullAttention {
    pub qo_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub qkv_proj: MergedLinear,
    pub o_proj: Linear,
    pub q_norm: Norm,
    pub k_norm: Norm,
}

/// This rank's attention projections and QK-norms (the layer's input norm
/// belongs to the layer, which the family assembles).
#[derive(Clone, Copy)]
pub struct FullAttentionWeights<'w> {
    pub qkv_proj: Weight<'w>,
    pub o_proj: Weight<'w>,
    pub q_norm: TensorRef<'w>,
    pub k_norm: TensorRef<'w>,
}

impl FullAttention {
    pub fn new(d: &DecoderConfig, quant: Option<QuantConfig>) -> Self {
        todo!()
    }
}

impl Component for FullAttention {
    type Weights<'w> = FullAttentionWeights<'w>;

    fn check(&self, at: &Placement) -> WeightResult<()> {
        todo!()
    }

    fn layout(&self, at: &Placement, dst: &str) -> Vec<TensorMeta> {
        todo!()
    }

    fn load(&self, ckpt: &Checkpoint, at: &Placement, src: &str, dst: &str, out: &mut dyn WeightStore) -> WeightResult<()> {
        todo!()
    }

    fn lookup<'w>(&self, w: &'w dyn WeightLookup, dst: &str) -> WeightResult<FullAttentionWeights<'w>> {
        todo!()
    }
}
