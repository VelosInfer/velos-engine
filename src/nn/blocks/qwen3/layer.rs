//! Qwen3 decoder layer: the pre-norm block a Qwen3 factory stacks.
//!
//! A *layer is just a [`Module`](crate::nn::Module)* — this one composes the
//! Qwen3 attention sub-layer with the pool's MLP and the residual adds between
//! them, so the model factory never spells out norm/residual wiring. A model
//! whose layer differs enough (parallel attention + MLP, post-norm, MoE, …)
//! implements its own `Module` instead.

use hal_api::error::Result;

use crate::nn::blocks::{residual_add, MlpModule};
use crate::nn::{Ctx, Inputs, Module};
use crate::tensor_mem::{Frame, Tensor};

use super::{Qwen3Attention, Qwen3GatedDeltaNet};

/// The token-mixing sub-layer of a decoder layer: softmax attention or Gated
/// DeltaNet linear attention. Both map `[tokens, hidden]` to `[tokens, hidden]`
/// and carry their own pre-norm, so the layer treats them uniformly.
pub enum TokenMixer<'w> {
    /// Gated full attention.
    Full(Qwen3Attention<'w>),
    /// Gated DeltaNet linear attention.
    Linear(Qwen3GatedDeltaNet<'w>),
}

impl Module for TokenMixer<'_> {
    fn forward<'f, 'a>(
        &self,
        h: &Tensor<'f>,
        frame: &'f Frame<'a>,
        ctx: &Ctx<'_>,
        inputs: &Inputs<'_>,
    ) -> Result<Tensor<'f>> {
        match self {
            Self::Full(m) => m.forward(h, frame, ctx, inputs),
            Self::Linear(m) => m.forward(h, frame, ctx, inputs),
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
pub struct Qwen3TransformerLayer<'w> {
    /// Token-mixing sub-layer, absent on an MLP-only layer.
    pub mixer: Option<TokenMixer<'w>>,
    /// MLP sub-layer.
    pub mlp: MlpModule<'w>,
}

impl Module for Qwen3TransformerLayer<'_> {
    fn forward<'f, 'a>(
        &self,
        h: &Tensor<'f>,
        frame: &'f Frame<'a>,
        ctx: &Ctx<'_>,
        inputs: &Inputs<'_>,
    ) -> Result<Tensor<'f>> {
        // The token mixer (with its residual) when the layer has one; otherwise
        // the hidden passes straight to the MLP.
        let after_mixer = match &self.mixer {
            Some(mixer) => Some(residual_add(frame, ctx, h, &mixer.forward(h, frame, ctx, inputs)?)?),
            None => None,
        };
        let base = after_mixer.as_ref().unwrap_or(h);

        // MLP, then its residual.
        let mlp_out = self.mlp.forward(base, frame, ctx, inputs)?;
        residual_add(frame, ctx, base, &mlp_out)
    }

    fn name(&self) -> &str {
        "qwen3_transformer_layer"
    }
}
