//! The one engine-side abstraction: a composable [`Module`], plus the ambient
//! [`Ctx`] and the per-forward [`Inputs`] threaded to each. Module bodies call
//! `hal_api::Executor` directly — there is no per-op wrapper layer.

use hal_api::error::Result;
use hal_api::ops::collective::Communicator;
use hal_api::tensor::TensorRef;
use hal_api::{Capabilities, Executor};

use crate::tensor_mem::{Frame, Tensor};

use super::ParallelSpec;

/// The **ambient** context a forward runs under: the executor, the SPMD layout
/// this rank runs under (identical across ranks), and the backend's capability
/// report. Constant for the process/rank, so it is built once and shared by
/// every module — as opposed to [`Inputs`], which changes every forward.
pub struct Ctx<'c> {
    /// The per-stream op surface every module issues through.
    pub exec: &'c Executor,
    /// Tensor/expert parallel layout — drives local shard sizes and where
    /// collectives are inserted.
    pub spec: ParallelSpec,
    /// TP-group communicator, threaded into row-parallel all-reduces. Present
    /// whenever `spec.tp > 1`; `None` on a single card (no collective is issued).
    pub comm: Option<&'c dyn Communicator>,
    /// What the bound device reports it can do. Blocks read it for the facts the
    /// op contracts leave to the backend — e.g. the block-scale layout its
    /// quantized GEMM reads ([`Capabilities::quant_schemes`]), so a producer
    /// writes scales in the layout the consumer requires.
    pub capabilities: &'c Capabilities,
}

/// The **per-forward** inputs — the batch's runtime data, distinct from the
/// ambient [`Ctx`]. Grows with the model (attention mask, KV metadata, …); the
/// buffers live in the per-forward frame.
pub struct Inputs<'i> {
    /// `[tokens]` `i32` absolute position of each token — the `positions` arg
    /// SGLang threads into `forward_prepare_native`, consumed by the attention
    /// layer's RoPE launch.
    pub positions: TensorRef<'i>,
}

/// A composable sub-block (attention / MLP / MoE / …). One imperative `forward`
/// that reads `h`, allocates outputs from `frame`, and issues kernels via
/// `ctx.exec`.
///
/// `h` is **borrowed, not consumed**: a sub-layer reads its input and produces a
/// new tensor, so a residual wrapper can add the sub-layer's output back to the
/// hidden it read (and the type system rules out a sub-layer clobbering its
/// input in place). Object-safe (only lifetime-generic), so pools and layers
/// hold `Box<dyn Module>`.
pub trait Module {
    /// Threads one hidden tensor in, one out.
    fn forward<'f, 'a>(
        &self,
        h: &Tensor<'f>,
        frame: &'f Frame<'a>,
        ctx: &Ctx<'_>,
        inputs: &Inputs<'_>,
    ) -> Result<Tensor<'f>>;

    /// Name, for tracing / inspection.
    fn name(&self) -> &str;
}
