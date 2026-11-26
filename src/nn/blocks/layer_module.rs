//! Qwen3 decoder layer: the pre-norm block a Qwen3 factory stacks.
//!
//! A *layer is just a [`Module`](crate::nn::Module)* — this one composes the
//! Qwen3 attention sub-layer with the pool's MLP and the residual adds between
//! them, so the model factory never spells out norm/residual wiring. A model
//! whose layer differs enough (parallel attention + MLP, post-norm, MoE, …)
//! implements its own `Module` instead.

use hal_api::error::Result;

use crate::nn::blocks::mlp_module::padding_mask;
use crate::nn::blocks::{residual_add, MlpModule};
use crate::nn::{Ctx, Inputs, Module, OUT, Replay};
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
    fn segments(&self) -> usize {
        match self {
            Self::Full(m) => m.segments(),
            Self::Linear(m) => m.segments(),
        }
    }

    fn replay(&self, segment: usize, inputs: &Inputs<'_>) -> Replay {
        match self {
            Self::Full(m) => m.replay(segment, inputs),
            Self::Linear(m) => m.replay(segment, inputs),
        }
    }

    fn run_segment<'f>(&self, segment: usize, h: &Tensor<'f>, frame: &'f Frame<'f>, ctx: &Ctx<'_>, inputs: &Inputs<'_>) -> Result<()> {
        match self {
            Self::Full(m) => m.run_segment(segment, h, frame, ctx, inputs),
            Self::Linear(m) => m.run_segment(segment, h, frame, ctx, inputs),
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
    /// Token-mixing sub-layer, absent on an MLP-only layer.
    pub mixer: Option<TokenMixer<'w>>,
    /// MLP sub-layer.
    pub mlp: MlpModule<'w>,
}

impl TransformerLayer<'_> {
    /// Segments the mixer contributes; the layer's own tail comes after them.
    fn mixer_segments(&self) -> usize {
        self.mixer.as_ref().map_or(0, Module::segments)
    }
}

impl Module for TransformerLayer<'_> {
    /// The mixer's segments, then one for the rest of the layer: the mixer's
    /// residual add, the MLP and its residual add.
    fn segments(&self) -> usize {
        self.mixer_segments() + 1
    }

    fn replay(&self, segment: usize, inputs: &Inputs<'_>) -> Replay {
        match &self.mixer {
            Some(mixer) if segment < self.mixer_segments() => mixer.replay(segment, inputs),
            _ => Replay::Yes,
        }
    }

    fn run_segment<'f>(&self, segment: usize, h: &Tensor<'f>, frame: &'f Frame<'f>, ctx: &Ctx<'_>, inputs: &Inputs<'_>) -> Result<()> {
        if let Some(mixer) = self.mixer.as_ref().filter(|_| segment < self.mixer_segments()) {
            return mixer.run_segment(segment, h, frame, ctx, inputs);
        }
        // The token mixer (with its residual) when the layer has one; otherwise
        // the hidden passes straight to the MLP.
        let after_mixer = match &self.mixer {
            Some(_) => Some(residual_add(frame, ctx, h, &frame.take(OUT)?)?),
            None => None,
        };
        let base = after_mixer.as_ref().unwrap_or(h);

        // MLP and its residual (added inside the block).
        let padding = padding_mask(inputs, base.desc().shape.dims[0], base.as_ref().device);
        let out = self.mlp.apply(base, frame, ctx, padding, Some(base))?;
        frame.put(OUT, out);
        Ok(())
    }

    fn name(&self) -> &str {
        "qwen3_transformer_layer"
    }
}
