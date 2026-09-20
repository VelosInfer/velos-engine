//! The **block pool**: reusable sub-blocks a model factory assembles from.
//! Each is a [`Module`](crate::nn::Module) whose body issues real kernels via
//! `hal_api::Executor`. Add a block here to grow the pool.

mod attention;
mod mlp;

pub use attention::AttentionModule;
pub use mlp::MlpModule;

use hal_api::error::Result;
use hal_api::tensor::TensorRef;
use hal_api::Executor;

use crate::tensor_mem::{Frame, Tensor};

/// RMSNorm into a fresh output of the same shape/dtype as `h` — the shared
/// pre-norm used by the blocks below.
pub(crate) fn rms_norm<'f, 'a>(
    exec: &Executor,
    frame: &'f Frame<'a>,
    h: &Tensor<'_>,
    weight: TensorRef<'_>,
    eps: f32,
) -> Result<Tensor<'f>> {
    let s = &h.desc().shape;
    let mut out = frame.tensor(h.desc().dtype, &s.dims[..s.rank as usize]);
    exec.rms_norm(out.as_mut(), h.as_ref(), weight, eps)?;
    Ok(out)
}
