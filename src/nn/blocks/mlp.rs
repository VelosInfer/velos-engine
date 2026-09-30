//! MLP block: pre-RMSNorm then a (mock) grouped GEMM.

use hal_api::dtype::DType;
use hal_api::error::Result;
use hal_api::ops::matmul::GroupedForm;
use hal_api::quant::{PackFormat, QuantGranularity, QuantScheme, QuantizedTensorRef, ScaleLayout};
use hal_api::shape::{Shape, MAX_RANK};

use crate::nn::{Ctx, Inputs, Module};
use crate::tensor_mem::{Frame, Tensor};

use super::{all_reduce, rms_norm, DecoderConfig, MlpWeights};

/// Pre-RMSNorm then a (mock) grouped GEMM back to `[tokens, hidden]`.
pub struct MlpModule<'w> {
    /// The sub-layer's weights (here, the pre-norm).
    pub weights: MlpWeights<'w>,
    /// The decoder knobs this sub-layer reads — here, the norm `eps`.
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
        let dims = h.desc().shape;
        let (tokens, hidden) = (dims.dims[0], dims.dims[1]);

        let n = rms_norm(ctx.exec, frame, h, self.weights.norm, self.cfg.eps)?;

        // Throwaway FP8 operands for the mock GEMM (a = activations, b = weight).
        // The (scheme, scale-layout) pairs mirror the activation / weight recipes
        // the backends advertise — the activation scale is MN-major (DeepGEMM's
        // `sfa`), the weight scale row-major — and each scale buffer is sized to
        // its layout.
        let blk = super::BLK;
        let kblocks = hidden.div_ceil(blk);
        let a_scheme = QuantGranularity::Block { rows: 1, cols: blk };
        let a_layout = ScaleLayout::MnMajorTmaAligned;
        let (pa, sa) = (
            frame.tensor(DType::F8E4M3, &[tokens, hidden]),
            frame.tensor(DType::F32, &[a_layout.num_scales(tokens, kblocks)]),
        );
        let b_scheme = QuantGranularity::Block { rows: blk, cols: blk };
        let b_layout = ScaleLayout::RowMajor;
        let (pb, sb) = (
            frame.tensor(DType::F8E4M3, &[hidden, hidden]),
            frame.tensor(DType::F32, &[b_layout.num_scales(hidden.div_ceil(blk), kblocks)]),
        );
        let m_indices = frame.tensor(DType::I32, &[tokens]);
        let a = quant(&pa, &sa, shape(&[tokens, hidden]), a_scheme, a_layout);
        let b = quant(&pb, &sb, shape(&[hidden, hidden]), b_scheme, b_layout);

        let mut out = frame.tensor(h.desc().dtype, &[tokens, hidden]);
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
/// contents don't matter — only that the descriptors are well-formed: the
/// `(scheme, scale_layout)` pair must be one the backend advertises.
fn quant<'t>(
    packed: &'t Tensor<'t>,
    scales: &'t Tensor<'t>,
    logical: Shape,
    granularity: QuantGranularity,
    layout: ScaleLayout,
) -> QuantizedTensorRef<'t> {
    QuantizedTensorRef {
        packed: packed.as_ref(),
        scales: scales.as_ref(),
        zero_points: None,
        group_bias: None,
        scheme: QuantScheme::Fp8E4M3 { granularity },
        pack: PackFormat::Linear,
        scale_layout: layout,
        logical_shape: logical,
    }
}
