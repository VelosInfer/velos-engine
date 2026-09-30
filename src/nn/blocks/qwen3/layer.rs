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

use super::Qwen3Attention;

/// One Qwen3 pre-norm decoder layer: `h = h + attn(ln(h))`, then
/// `h = h + mlp(ln(h))`.
///
/// `attention` is the parameter the tiny example varies — `None` gives an
/// MLP-only layer (its odd layers). The attention and MLP blocks carry their own
/// pre-norm weights.
pub struct Qwen3TransformerLayer<'w> {
    /// Attention sub-layer, absent on an MLP-only layer.
    pub attention: Option<Qwen3Attention<'w>>,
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
        // Attention (with its residual) when the layer has one; otherwise the
        // hidden passes straight to the MLP.
        let after_attn = match &self.attention {
            Some(attn) => Some(residual_add(frame, ctx, h, &attn.forward(h, frame, ctx, inputs)?)?),
            None => None,
        };
        let base = after_attn.as_ref().unwrap_or(h);

        // MLP, then its residual.
        let mlp_out = self.mlp.forward(base, frame, ctx, inputs)?;
        residual_add(frame, ctx, base, &mlp_out)
    }

    fn name(&self) -> &str {
        "qwen3_transformer_layer"
    }
}
