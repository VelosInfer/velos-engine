//! Qwen3 decoder layer: the pre-norm block a Qwen3 factory stacks.
//!
//! A *layer is just a [`Module`](crate::nn::Module)* — this one composes the
//! Qwen3 attention sub-layer with the pool's MLP and the residual adds between
//! them, so the model factory never spells out norm/residual wiring. A model
//! whose layer differs enough (parallel attention + MLP, post-norm, MoE, …)
//! implements its own `Module` instead.

use hal_api::error::Result;

use crate::config::DecoderConfig;
use crate::nn::blocks::mlp_module::SparseMoe;
use crate::nn::blocks::{residual_add, MlpWeights};
use crate::nn::{Ctx, Inputs, Module, OUT, Segment};
use crate::tensor_mem::{Frame, Tensor};

use super::{GatedAttention, Qwen3GatedDeltaNet};

/// The token-mixing sub-layer of a decoder layer: softmax attention or Gated
/// DeltaNet linear attention. Both map `[tokens, hidden]` to `[tokens, hidden]`
/// and carry their own pre-norm, so the layer treats them uniformly.
pub enum TokenMixer<'w> {
    /// Gated full attention.
    Full(GatedAttention<'w>),
    /// Gated DeltaNet linear attention.
    Linear(Qwen3GatedDeltaNet<'w>),
}

impl Module for TokenMixer<'_> {
    fn segments(&self) -> &[Box<dyn Segment + '_>] {
        match self {
            Self::Full(m) => m.segments(),
            Self::Linear(m) => m.segments(),
        }
    }

    fn name(&self) -> &str {
        match self {
            Self::Full(m) => m.name(),
            Self::Linear(m) => m.name(),
        }
    }
}

/// One Qwen3 pre-norm decoder layer: `h = h + mixer(ln(h))`, then
/// `h = h + mlp(ln(h))`.
///
/// `mixer` is the parameter the tiny example varies — `None` gives an MLP-only
/// layer (its odd layers). The mixer and MLP blocks carry their own pre-norm
/// weights.
pub struct TransformerLayer<'w> {
    segments: Vec<Box<dyn Segment + 'w>>,
}

impl<'w> TransformerLayer<'w> {
    pub fn new(mixer: Option<TokenMixer<'w>>, weights: MlpWeights<'w>, cfg: DecoderConfig, top_k: usize) -> Self {
        let has_mixer = mixer.is_some();
        let mut segments = match mixer {
            Some(TokenMixer::Full(m)) => m.segments,
            Some(TokenMixer::Linear(m)) => m.segments,
            None => Vec::new(),
        };
        segments.push(Box::new(LayerMlp { has_mixer, mlp: SparseMoe { weights, cfg, top_k } }));
        Self { segments }
    }
}

impl Module for TransformerLayer<'_> {
    fn segments(&self) -> &[Box<dyn Segment + '_>] {
        &self.segments
    }

    fn name(&self) -> &str {
        "qwen3_transformer_layer"
    }
}

/// Completes the mixer residual, then runs the MLP with its input as the residual.
struct LayerMlp<'w> {
    has_mixer: bool,
    mlp: SparseMoe<'w>,
}

impl Segment for LayerMlp<'_> {
    fn run<'f>(&self, h: &Tensor<'f>, frame: &'f Frame<'f>, ctx: &Ctx<'_>, inputs: &Inputs<'_>) -> Result<()> {
        let after_mixer = if self.has_mixer {
            Some(residual_add(frame, ctx, h, &frame.take(OUT)?)?)
        } else {
            None
        };
        let base = after_mixer.as_ref().unwrap_or(h);
        let out = self.mlp.apply(base, frame, ctx, inputs, Some(base))?;
        frame.put(OUT, out);
        Ok(())
    }
}
