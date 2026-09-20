//! [`Layer`] (an ordered list of modules) and [`Model`] (an ordered list of
//! layers). Both are just composition + threading; the heterogeneity lives in
//! *how a factory fills them* (each layer may hold a different set of modules).

use hal_api::error::Result;

use crate::tensor_mem::{Frame, Tensor};

use super::module::{Ctx, Module};

/// One transformer layer = an ordered list of sub-modules.
pub struct Layer<'w> {
    modules: Vec<Box<dyn Module + 'w>>,
}

impl<'w> Layer<'w> {
    /// A layer from its modules, in execution order. Different layers may hold
    /// entirely different module sets — that is the point of the pool.
    pub fn new(modules: Vec<Box<dyn Module + 'w>>) -> Self {
        Self { modules }
    }

    /// Thread the hidden stream through this layer's modules.
    pub fn forward<'f, 'a>(&self, mut h: Tensor<'f>, frame: &'f Frame<'a>, ctx: &Ctx<'_>) -> Result<Tensor<'f>> {
        for m in &self.modules {
            h = m.forward(h, frame, ctx)?;
        }
        Ok(h)
    }
}

/// A model = an ordered stack of (possibly heterogeneous) layers. Produced by a
/// [`ModelFactory`](crate::models::ModelFactory); runs the full forward.
pub struct Model<'w> {
    layers: Vec<Layer<'w>>,
}

impl<'w> Model<'w> {
    /// A model from its layer stack.
    pub fn new(layers: Vec<Layer<'w>>) -> Self {
        Self { layers }
    }

    /// Number of layers.
    pub fn n_layers(&self) -> usize {
        self.layers.len()
    }

    /// Thread the hidden state through every layer.
    pub fn forward<'f, 'a>(&self, mut h: Tensor<'f>, frame: &'f Frame<'a>, ctx: &Ctx<'_>) -> Result<Tensor<'f>> {
        for layer in &self.layers {
            h = layer.forward(h, frame, ctx)?;
        }
        Ok(h)
    }
}
