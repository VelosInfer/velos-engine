//! [`Model`]: the token embedding, an ordered stack of layer modules, and the
//! [`PostProcess`] that turns the stack's output into logits.
//!
//! A **layer is just a [`Module`]** — typically a pool block like
//! [`TransformerLayer`](crate::nn::blocks::TransformerLayer). The wiring
//! *inside* a layer (norm placement, residual adds, attention/MLP order) lives
//! there, so the model is only a stack. The embedding table and the
//! [`PostProcess`] sit outside it: the runner drives them around
//! [`Model::forward`], and a CUDA graph records the stack alone.

use hal_api::error::Result;
use hal_api::tensor::TensorRef;

use crate::tensor_mem::{DeviceArena, Tensor};

use super::blocks::Weight;
use super::module::{Ctx, Inputs, Module};
use super::segment::{Eager, Enter, ExecuteType, OUT, Replay};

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
}

impl<'w> Model<'w> {
    /// A model from its token embedding table `[vocab, hidden]` (a rank's slice of
    /// the rows under TP), its layer modules in execution order, and its
    /// post-processing.
    pub fn new(embed: TensorRef<'w>, layers: Vec<Box<dyn Module + 'w>>, post: PostProcess<'w>) -> Self {
        Self { embed, layers, post }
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
        self.forward_with(h, arena, ctx, inputs, &mut Eager)
    }

    /// [`forward`](Self::forward) with an [`ExecuteType`] deciding, for every
    /// segment and every layer's closing copy, whether it runs. This is the one
    /// walk over the model: eager execution runs everything, a recording captures
    /// the replayable stretches into graphs, and a replay launches those graphs and
    /// runs only what is not replayable, with the layer frame and ports restored
    /// to what the recording had.
    ///
    /// The walk covers the layer stack only: `h` (the embedded tokens) comes in
    /// ready, and `h` goes out as the last layer's output, for the caller to run
    /// the post-processing on. The execute type's [`end`](ExecuteType::end) is called
    /// once the last layer is done.
    pub fn forward_with<'f>(
        &self,
        h: Tensor<'f>,
        arena: &DeviceArena,
        ctx: &Ctx<'_>,
        inputs: &Inputs<'_>,
        execute_type: &mut dyn ExecuteType,
    ) -> Result<Tensor<'f>> {
        let desc = h.desc();
        let bytes = desc.shape.dims[..desc.shape.rank as usize].iter().product::<usize>() * desc.dtype.size_bytes();
        for (index, layer) in self.layers.iter().enumerate() {
            let inner = execute_type.layer_frame(arena, index)?;
            for segment in 0..layer.segments() {
                inner.checkpoint(segment);
                if execute_type.enter(layer.replay(segment, inputs))? == Enter::Run {
                    inner.resume(segment)?;
                    layer.run_segment(segment, &h, &inner, ctx, inputs)?;
                }
            }
            if execute_type.enter(Replay::Yes)? == Enter::Run {
                let out = inner.take(OUT)?;
                ctx.exec.copy_d2d(h.ptr(), out.ptr(), bytes)?;
            }
            execute_type.layer_done(index, &inner);
        }
        execute_type.end()?;
        Ok(h)
    }
}
