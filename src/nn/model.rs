//! [`Model`]: an ordered stack of layer modules, optionally framed by the
//! token embedding and the LM head.
//!
//! A **layer is just a [`Module`]** — typically a pool block like
//! [`TransformerLayer`](crate::nn::blocks::TransformerLayer). The wiring
//! *inside* a layer (norm placement, residual adds, attention/MLP order) lives
//! there, so the model is only a stack. The [`Head`] holds what sits outside
//! the stack — `embed_tokens`, the final norm and `lm_head` — which the runner
//! drives around [`Model::forward`].

use hal_api::error::Result;
use hal_api::tensor::TensorRef;

use crate::tensor_mem::{Frame, Tensor};

use super::blocks::Weight;
use super::module::{Ctx, Inputs, Module};

/// The weights outside the layer stack: token embedding, final norm and
/// vocabulary projection.
#[derive(Clone, Copy)]
pub struct Head<'w> {
    /// Token embedding table `[vocab, hidden]`.
    pub embed: TensorRef<'w>,
    /// Final norm weight `[hidden]` (zero-centered `(1 + w)` gain).
    pub norm: TensorRef<'w>,
    /// Vocabulary projection `[vocab, hidden]` (the embedding when tied).
    pub lm_head: Weight<'w>,
    /// Final norm epsilon.
    pub eps: f32,
}

/// A model = an ordered stack of (possibly heterogeneous) layer modules.
/// Produced by [`ModelFamily::build_model`](crate::models::ModelFamily::build_model);
/// runs the full forward.
pub struct Model<'w> {
    layers: Vec<Box<dyn Module + 'w>>,
    head: Option<Head<'w>>,
}

impl<'w> Model<'w> {
    /// A model from its layer modules, in execution order — a bare stack with
    /// no embedding or head (the caller supplies hidden states).
    pub fn new(layers: Vec<Box<dyn Module + 'w>>) -> Self {
        Self { layers, head: None }
    }

    /// Attach the embedding / final norm / LM head around the stack.
    pub fn with_head(mut self, head: Head<'w>) -> Self {
        self.head = Some(head);
        self
    }

    /// The embedding and LM head, when the model carries them.
    pub fn head(&self) -> Option<&Head<'w>> {
        self.head.as_ref()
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
