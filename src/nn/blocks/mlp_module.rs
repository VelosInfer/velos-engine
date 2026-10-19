//! MLP block: pre-RMSNorm then a (mock) dense FP8 projection.

use hal_api::dtype::DType;
use hal_api::error::Result;
use hal_api::quant::{PackFormat, QuantGranularity, QuantScheme, QuantizedTensorRef, ScaleLayout};
use hal_api::shape::{Shape, MAX_RANK};

use crate::nn::{Ctx, Inputs, Module};
use crate::tensor_mem::{Frame, Tensor};

use super::{all_reduce, rms_norm, MlpWeights};
use crate::config::DecoderConfig;

/// Pre-RMSNorm then a (mock) dense FP8 GEMM back to `[tokens, hidden]`.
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

        // Mock FP8 operands for a dense projection back to `hidden` (a = the
        // MLP intermediate, b = the down-proj weight). A real gated MLP is
        // up-proj (hidden → intermediate) then down-proj (intermediate →
        // hidden); this stub does the down-proj alone — a plain dense
        // `quant_gemm`, the same kernel the attention `o_proj` runs.
        //
        // Dense, not a grouped (MoE) GEMM: the DeepGEMM m-grouped *contiguous*
        // kernel requires the token count M to be a multiple of 128, and the
        // test forwards run only a handful of tokens. The dense form handles a
        // partial final tile, so it is the one that runs this batch on a real
        // accelerator; the CPU reference is laxer, which is why a grouped stub
        // also passed there.
        //
        // `INTER` is the mock's intermediate width, fixed to a shape the backend
        // advertises a compiled variant for ((n = hidden, k = INTER) dense):
        // 4096 reuses the already-compiled `o_proj` variant, so this needs no
        // DeepGEMM rebuild. The GEMM ignores operand *contents* (a stub), so `a`
        // and `b` are throwaway — only their descriptors must be well-formed and
        // match an advertised (scheme, scale-layout).
        const INTER: usize = 4096;
        let blk = super::BLK;
        let kblocks = INTER.div_ceil(blk);
        let a_scheme = QuantGranularity::Block { rows: 1, cols: blk };
        let a_layout = ScaleLayout::MnMajorTmaAligned;
        let (pa, sa) = (
            frame.tensor(DType::F8E4M3, &[tokens, INTER]),
            frame.tensor(DType::F32, &[a_layout.num_scales(tokens, kblocks)]),
        );
        let b_scheme = QuantGranularity::Block { rows: blk, cols: blk };
        let b_layout = ScaleLayout::RowMajor;
        let (pb, sb) = (
            frame.tensor(DType::F8E4M3, &[hidden, INTER]),
            frame.tensor(DType::F32, &[b_layout.num_scales(hidden.div_ceil(blk), kblocks)]),
        );
        let a = quant(&pa, &sa, shape(&[tokens, INTER]), a_scheme, a_layout);
        let b = quant(&pb, &sb, shape(&[hidden, INTER]), b_scheme, b_layout);

        let mut out = frame.tensor(h.desc().dtype, &[tokens, hidden]);
        let _ = &n; // the normed activation would feed `a` in a real projection
        ctx.exec.quant_gemm(out.as_mut(), a, b)?;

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
