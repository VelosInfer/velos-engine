//! MLP block: pre-RMSNorm then a (mock) grouped GEMM.

use hal_api::dtype::DType;
use hal_api::error::Result;
use hal_api::ops::matmul::GroupedForm;
use hal_api::quant::{PackFormat, QuantGranularity, QuantScheme, QuantizedTensorRef};
use hal_api::shape::{Shape, MAX_RANK};
use hal_api::tensor::TensorRef;

use crate::nn::{Ctx, Module};
use crate::tensor_mem::{Frame, Tensor};

use super::{all_reduce, rms_norm};

/// Pre-RMSNorm then a (mock) grouped GEMM back to `[tokens, hidden]`.
pub struct MlpModule<'w> {
    /// Pre-norm weight `[hidden]`.
    pub norm_w: TensorRef<'w>,
    /// RMSNorm epsilon.
    pub eps: f32,
}

impl Module for MlpModule<'_> {
    fn forward<'f, 'a>(&self, h: Tensor<'f>, frame: &'f Frame<'a>, ctx: &Ctx<'_>) -> Result<Tensor<'f>> {
        let dims = h.desc().shape;
        let (tokens, hidden) = (dims.dims[0], dims.dims[1]);

        let n = rms_norm(ctx.exec, frame, &h, self.norm_w, self.eps)?;

        // Throwaway FP8 operands for the mock GEMM (a = activations, b = weight).
        let (pa, sa) = (frame.tensor(DType::F8E4M3, &[tokens, hidden]), frame.tensor(DType::F32, &[tokens, 1]));
        let (pb, sb) = (frame.tensor(DType::F8E4M3, &[hidden, hidden]), frame.tensor(DType::F32, &[hidden, 1]));
        let m_indices = frame.tensor(DType::I32, &[tokens]);
        let a = quant(&pa, &sa, shape(&[tokens, hidden]));
        let b = quant(&pb, &sb, shape(&[hidden, hidden]));

        let mut out = frame.tensor(DType::F32, &[tokens, hidden]);
        let _ = &n; // pre-norm result would feed `a` in a real GEMM
        ctx.exec.grouped_gemm(out.as_mut(), a, b, GroupedForm::Contiguous { m_indices: m_indices.as_ref() })?;

        // Row-parallel down-proj epilogue: all-reduce across the tp group.
        let out = if ctx.spec.tp > 1 {
            all_reduce(ctx.exec, ctx.comm.expect("tp>1 requires a communicator in Ctx"), out)?
        } else {
            out
        };
        Ok(out)
    }

    fn name(&self) -> &str {
        "mlp"
    }
}

/// Fixed-capacity `Shape` from extents.
fn shape(dims: &[usize]) -> Shape {
    let mut s = Shape { rank: dims.len() as u8, dims: [0; MAX_RANK] };
    s.dims[..dims.len()].copy_from_slice(dims);
    s
}

/// A dummy FP8 block-scale quantized view. The mock GEMM ignores `a`/`b`, so
/// contents don't matter — only that the descriptors are well-formed.
fn quant<'t>(packed: &'t Tensor<'t>, scales: &'t Tensor<'t>, logical: Shape) -> QuantizedTensorRef<'t> {
    QuantizedTensorRef {
        packed: packed.as_ref(),
        scales: scales.as_ref(),
        zero_points: None,
        group_bias: None,
        scheme: QuantScheme::Fp8E4M3 { granularity: QuantGranularity::Block { rows: 1, cols: 128 } },
        pack: PackFormat::Linear,
        logical_shape: logical,
    }
}
