//! [`Model`]: the token embedding, an ordered stack of layer modules, and the
//! [`PostProcess`] that turns the stack's output into logits.
//!
//! A **layer is just a [`Module`]** — typically a pool block like
//! [`TransformerLayer`](crate::nn::blocks::TransformerLayer). The wiring
//! *inside* a layer (norm placement, residual adds, attention/MLP order) lives
//! there, so the model is only a stack. The embedding table and the
//! [`PostProcess`] sit outside it: the runner drives them around
//! [`Model::forward`], and a CUDA graph records the stack alone.

use std::sync::Arc;

use hal_api::error::Result;
use hal_api::tensor::TensorRef;

use crate::kv_cache::{CacheSpec, PoolId};
use crate::tensor_mem::{DeviceArena, Frame, Tensor};

use super::blocks::Weight;
use super::module::{Ctx, Inputs, Module};
use super::segment::{OUT, Segment};

/// What follows the layer stack: the final norm and the vocabulary projection
/// (`lm_head`) that turn the last hidden states into logits.
#[derive(Clone, Copy)]
pub struct PostProcess<'w> {
    /// Final norm weight `[hidden]` (zero-centered `(1 + w)` gain).
    pub norm: TensorRef<'w>,
    /// Vocabulary projection `[vocab, hidden]` (the embedding when tied).
    pub lm_head: Weight<'w>,
    /// Final norm epsilon.
    pub eps: f32,
}

/// A model = the token embedding, an ordered stack of (possibly heterogeneous)
/// layer modules and the post-processing after them. Produced by
/// [`ModelFamily::build_model`](crate::models::ModelFamily::build_model); runs the
/// full forward.
pub struct Model<'w> {
    embed: TensorRef<'w>,
    layers: Vec<Box<dyn Module + 'w>>,
    post: PostProcess<'w>,
    pub(crate) pools: Vec<Arc<dyn CacheSpec>>,
    pub(crate) step_cache: super::StepCacheSpec,
    pub(crate) binder: Box<dyn super::ModelCacheBinder>,
    pub(crate) config: super::InstanceConfig,
}

impl<'w> Model<'w> {
    /// A model from its token embedding table `[vocab, hidden]` (a rank's slice of
    /// the rows under TP), its layer modules in execution order, and its
    /// post-processing.
    pub fn new(
        embed: TensorRef<'w>,
        layers: Vec<Box<dyn Module + 'w>>,
        post: PostProcess<'w>,
        config: super::InstanceConfig,
        pools: Vec<Arc<dyn CacheSpec>>,
        step_cache: super::StepCacheSpec,
        binder: impl super::ModelCacheBinder + 'static,
    ) -> Self {
        Self { embed, layers, post, config, pools, step_cache, binder: Box::new(binder) }
    }

    /// Private pages requested by the model for graph padding.
    pub(crate) fn padding_pools(&self) -> &[PoolId] {
        &self.step_cache.padding_pages
    }

    pub fn cache_pools(&self) -> &[Arc<dyn CacheSpec>] {
        &self.pools
    }

    /// The token embedding table `[vocab, hidden]`.
    pub fn embed(&self) -> TensorRef<'w> {
        self.embed
    }

    /// The final norm and `lm_head` that follow the stack.
    pub fn post(&self) -> &PostProcess<'w> {
        &self.post
    }

    /// Number of layers.
    pub fn n_layers(&self) -> usize {
        self.layers.len()
    }

    /// Thread the hidden state through every layer. Each layer reads the hidden
    /// and returns a fresh tensor (its own residual adds happen inside it).
    ///
    /// Each layer runs in a frame of its own opened on `arena`, shared by all of
    /// the layer's segments, so its activations and scratch are freed when it
    /// ends. Its output is copied back into `h` first; the layer has finished
    /// reading `h` by then (same stream). `h` and `inputs` come from an older frame
    /// of `arena`.
    pub fn forward<'f>(
        &self,
        h: Tensor<'f>,
        arena: &DeviceArena,
        ctx: &Ctx<'_>,
        inputs: &Inputs<'_>,
    ) -> Result<Tensor<'f>> {
        for segments in self.layer_segments() {
            let frame = arena.frame();
            for segment in segments {
                segment.run(&h, &frame, ctx, inputs)?;
            }
        }
        Ok(h)
    }

    /// Each layer's launches in order, including the copy back into the hidden
    /// buffer before its frame is released.
    pub(crate) fn layer_segments(&self) -> impl Iterator<Item = impl Iterator<Item = &dyn Segment>> {
        self.layers.iter().map(|layer| {
            let segments = layer.segments().iter().map(Box::as_ref);
            segments.chain(std::iter::once(&StoreOutput as &dyn Segment))
        })
    }
}

struct StoreOutput;

impl Segment for StoreOutput {
    fn run<'f>(&self, h: &Tensor<'f>, frame: &'f Frame<'f>, ctx: &Ctx<'_>, _: &Inputs<'_>) -> Result<()> {
        let desc = h.desc();
        let bytes = desc.shape.dims[..desc.shape.rank as usize].iter().product::<usize>() * desc.dtype.size_bytes();
        let out = frame.take(OUT)?;
        ctx.exec.copy_d2d(h.ptr(), out.ptr(), bytes)
    }
}
