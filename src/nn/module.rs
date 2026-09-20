//! The one engine-side abstraction: a composable [`Module`], plus the side
//! [`Ctx`] threaded to each. Module bodies call `hal_api::Executor` directly —
//! there is no per-op wrapper layer.

use hal_api::error::Result;
use hal_api::Executor;

use crate::tensor_mem::{Frame, Tensor};

/// Side context threaded to every module. Just the executor for now; mask /
/// positions / KV metadata join it as ops need them.
pub struct Ctx<'c> {
    /// The per-stream op surface every module issues through.
    pub exec: &'c Executor,
}

/// A composable sub-block (attention / MLP / MoE / …). One imperative `forward`
/// that allocates outputs from `frame` and issues kernels via `ctx.exec`.
/// Object-safe (only lifetime-generic), so pools and layers hold `Box<dyn Module>`.
pub trait Module {
    /// Threads one hidden tensor in, one out.
    fn forward<'f, 'a>(
        &self,
        h: Tensor<'f>,
        frame: &'f Frame<'a>,
        ctx: &Ctx<'_>,
    ) -> Result<Tensor<'f>>;

    /// Name, for tracing / inspection.
    fn name(&self) -> &str;
}
