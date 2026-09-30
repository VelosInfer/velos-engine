//! [`Model`]: an ordered stack of layer modules.
//!
//! A **layer is just a [`Module`]** — typically a family block like
//! [`Qwen3TransformerLayer`](crate::nn::blocks::qwen3::Qwen3TransformerLayer), or
//! a model-specific one when the architecture differs enough. The wiring
//! *inside* a layer (norm placement, residual adds, attention/MLP order) lives
//! there, so the model is only a stack.

use hal_api::error::Result;

use crate::tensor_mem::{Frame, Tensor};

use super::module::{Ctx, Inputs, Module};

/// A model = an ordered stack of (possibly heterogeneous) layer modules.
/// Produced by a [`ModelFactory`](crate::models::ModelFactory); runs the full
/// forward.
pub struct Model<'w> {
    layers: Vec<Box<dyn Module + 'w>>,
}

impl<'w> Model<'w> {
    /// A model from its layer modules, in execution order.
    pub fn new(layers: Vec<Box<dyn Module + 'w>>) -> Self {
        Self { layers }
    }

    /// Number of layers.
    pub fn n_layers(&self) -> usize {
        self.layers.len()
    }

    /// Thread the hidden state through every layer. Each layer reads the hidden
    /// and returns a fresh tensor (its own residual adds happen inside it).
    pub fn forward<'f, 'a>(
        &self,
        mut h: Tensor<'f>,
        frame: &'f Frame<'a>,
        ctx: &Ctx<'_>,
        inputs: &Inputs<'_>,
    ) -> Result<Tensor<'f>> {
        for layer in &self.layers {
            h = layer.forward(&h, frame, ctx, inputs)?;
        }
        Ok(h)
    }
}
