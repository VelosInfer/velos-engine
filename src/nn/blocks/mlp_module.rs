//! Deterministic MLP bringup block: post-attention RMSNorm only.
//!
//! The sparse MoE weights are loaded, but routing and expert execution are not
//! wired yet. Returning the normalized activation lets the attention stack run
//! without issuing a GEMM on uninitialized placeholder operands.

use super::{MlpWeights, gemma_rms_norm};
use crate::config::DecoderConfig;
use crate::nn::{Ctx, Inputs, Module};
use crate::tensor_mem::{Frame, Tensor};
use hal_api::error::Result;

/// Norm-only stand-in until the sparse MoE block is connected.
pub struct MlpModule<'w> {
    pub weights: MlpWeights<'w>,
    pub cfg: DecoderConfig,
}

impl Module for MlpModule<'_> {
    fn forward<'f, 'a>(
        &self,
        h: &Tensor<'f>,
        frame: &'f Frame<'a>,
        ctx: &Ctx<'_>,
        _inputs: &Inputs<'_>,
    ) -> Result<Tensor<'f>> {
        gemma_rms_norm(ctx.exec, frame, h, self.weights.norm, self.cfg.eps)
    }

    fn name(&self) -> &str {
        "mlp_norm_stub"
    }
}
