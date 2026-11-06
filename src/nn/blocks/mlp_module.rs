//! Sparse MoE MLP sub-layer (Hugging Face `*SparseMoeBlock` semantics).
//!
//! `out = Σₖ wₖ · expert_{eₖ}(x) + sigmoid(shared_gate(x)) · shared_expert(x)`
//! with `x = rmsnorm(h)`, `wₖ` the renormalised top-k of the f32 router
//! softmax and every expert a gated SiLU MLP (`down(silu(gate(x)) · up(x))`).
//!
//! Routing runs on the host: the `[T, E]` router logits are read back, the
//! top-k chosen, and the `(token, slot)` pairs grouped by expert. Tokens are
//! then gathered into expert-contiguous rows, each active expert runs two
//! GEMMs over its row block, and the outputs are scattered back per slot and
//! summed. Every buffer is sized by `T·K` alone, so a sizing dry run (which
//! cannot read the logits) allocates exactly what the real pass does.

use hal_api::dtype::DType;
use hal_api::element::{bf16, Element};
use hal_api::error::{KernelError, Result};
use hal_api::tensor::{TensorMut, TensorRef};

use super::{all_reduce, contiguous, gemm_workspace, gemma_rms_norm, linear, MlpWeights, Weight};
use crate::config::DecoderConfig;
use crate::nn::{Ctx, Inputs, Module};
use crate::tensor_mem::{Frame, Tensor};

const OP: &str = "sparse_moe";

/// Post-attention sparse MoE sub-layer: pre-norm, routed experts, optional
/// sigmoid-gated shared expert.
pub struct MlpModule<'w> {
    pub weights: MlpWeights<'w>,
    pub cfg: DecoderConfig,
    /// Experts each token is routed to (`num_experts_per_tok`).
    pub top_k: usize,
}

/// Host-side routing of one batch: slots grouped by expert.
struct Routing {
    /// `(token, slot)` per gathered row, in expert order.
    rows: Vec<(usize, usize)>,
    /// Routing weight per gathered row.
    weights: Vec<f32>,
    /// `(expert, first row, row count)` for every expert with tokens.
    blocks: Vec<(usize, usize, usize)>,
}

/// Softmax (f32) → top-k → renormalise, per token, then group by expert.
/// Ties pick the lower expert index, matching `torch.topk` on CPU.
fn route(logits: &[f32], tokens: usize, experts: usize, k: usize) -> Routing {
    let mut picks: Vec<Vec<(usize, usize, f32)>> = vec![Vec::new(); experts];
    for t in 0..tokens {
        let row = &logits[t * experts..(t + 1) * experts];
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let probs: Vec<f32> = row.iter().map(|&l| (l - max).exp()).collect();
        let mut order: Vec<usize> = (0..experts).collect();
        order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then(a.cmp(&b)));
        // Normalising the softmax and then the top-k cancels: only the top-k
        // exponentials matter.
        let sum: f32 = order[..k].iter().map(|&e| probs[e]).sum();
        for (slot, &e) in order[..k].iter().enumerate() {
            picks[e].push((t, slot, probs[e] / sum));
        }
    }
    let mut r = Routing { rows: Vec::with_capacity(tokens * k), weights: Vec::with_capacity(tokens * k), blocks: Vec::new() };
    for (e, list) in picks.into_iter().enumerate() {
        if list.is_empty() {
            continue;
        }
        r.blocks.push((e, r.rows.len(), list.len()));
        for (t, slot, w) in list {
            r.rows.push((t, slot));
            r.weights.push(w);
        }
    }
    r
}

/// `rows` rows of a contiguous 2-D (or higher) tensor starting at row `start`.
fn rows_ref<'a>(mut t: TensorRef<'a>, start: usize, rows: usize) -> TensorRef<'a> {
    let row_bytes = row_bytes(&t.desc);
    t.desc.shape.dims[0] = rows;
    t.ptr.byte_offset += start * row_bytes;
    t
}

fn rows_mut<'a>(mut t: TensorMut<'a>, start: usize, rows: usize) -> TensorMut<'a> {
    let row_bytes = row_bytes(&t.desc);
    t.desc.shape.dims[0] = rows;
    t.ptr.byte_offset += start * row_bytes;
    t
}

fn row_bytes(d: &hal_api::tensor::TensorDesc) -> usize {
    let rank = d.shape.rank as usize;
    d.shape.dims[1..rank].iter().product::<usize>() * d.dtype.size_bytes()
}

/// Expert `e`'s `[R, C]` matrix out of a packed `[E, R, C]` weight.
fn expert_view<'a>(mut w: TensorRef<'a>, e: usize) -> TensorRef<'a> {
    let (r, c) = (w.desc.shape.dims[1], w.desc.shape.dims[2]);
    w.desc.shape.rank = 2;
    w.desc.shape.dims[0] = r;
    w.desc.shape.dims[1] = c;
    w.desc.shape.dims[2] = 0;
    w.ptr.byte_offset += e * r * c * w.desc.dtype.size_bytes();
    w
}

fn float<'w>(w: Weight<'w>, what: &str) -> Result<TensorRef<'w>> {
    match w {
        Weight::Float(t) => Ok(t),
        Weight::Fp8(_) => Err(KernelError::UnsupportedConfig { op: OP, detail: format!("{what}: FP8 experts are not supported yet") }),
    }
}

/// `x · gateᵀ` broadcast over `width` columns and passed through
/// `sigmoid_and_mul` onto `y` in place: `y ← sigmoid(gate_logit) · y`.
fn gate_rows<'f, 'a>(ctx: &Ctx<'_>, frame: &'f Frame<'a>, y: &mut Tensor<'_>, gate: &Tensor<'_>) -> Result<()> {
    let (rows, width) = (y.desc().shape.dims[0], y.desc().shape.dims[1]);
    let g = contiguous(ctx.exec, frame, gate.as_ref().as_strided(&[rows, width], &[1, 0]))?;
    let (out, input) = y.as_inout();
    ctx.exec.sigmoid_and_mul(out, g.as_ref(), input)?;
    Ok(())
}

/// Reads a contiguous device tensor back as f32 (all zeros in a sizing dry
/// run, where the device holds nothing).
fn read_f32(ctx: &Ctx<'_>, frame: &Frame<'_>, t: &Tensor<'_>) -> Result<Vec<f32>> {
    let d = t.desc();
    let n: usize = d.shape.dims[..d.shape.rank as usize].iter().product();
    let bytes = n * d.dtype.size_bytes();
    // Taken in sizing too, so the measured pinned peak covers the real run.
    let pin = frame.pinned_scratch(bytes);
    if ctx.exec.is_sizing() {
        return Ok(vec![0.0; n]);
    }
    ctx.exec.copy_d2h(pin.workspace(), t.ptr(), bytes)?;
    ctx.exec.synchronize()?;
    let host = pin.workspace().ptr.base as *const u8;
    // SAFETY: `pin` holds `bytes` bytes the synchronized copy just filled.
    unsafe { decode(d.dtype, host, n) }
}

unsafe fn decode(dtype: DType, p: *const u8, n: usize) -> Result<Vec<f32>> {
    unsafe fn widen<E: Element>(p: *const u8, n: usize) -> Vec<f32> {
        unsafe { (0..n).map(|i| (*(p as *const E).add(i)).to_f32()).collect() }
    }
    unsafe {
        Ok(match dtype {
            DType::F32 => widen::<f32>(p, n),
            DType::Bf16 => widen::<bf16>(p, n),
            DType::F16 => widen::<hal_api::element::f16>(p, n),
            other => return Err(KernelError::UnsupportedConfig { op: OP, detail: format!("router logits in {other:?}") }),
        })
    }
}

/// Uploads `vals` as a `[n, 1]` tensor of `dtype`, synchronizing before the
/// staging buffer is reused.
fn upload_col<'f>(ctx: &Ctx<'_>, frame: &'f Frame<'_>, dtype: DType, vals: &[f32]) -> Result<Tensor<'f>> {
    let mut dev = frame.tensor(dtype, &[vals.len(), 1]);
    let pin = frame.pinned_scratch(vals.len() * dtype.size_bytes());
    fn store<E: Element>(host: &mut [u8], vals: &[f32]) {
        for (chunk, &v) in host.chunks_exact_mut(core::mem::size_of::<E>()).zip(vals) {
            let e = E::from_f32(v);
            // SAFETY: `E` is a plain float element, so its bytes are valid to copy.
            chunk.copy_from_slice(unsafe {
                core::slice::from_raw_parts(&e as *const E as *const u8, core::mem::size_of::<E>())
            });
        }
    }
    ctx.exec.stage_h2d(dev.as_mut(), pin.workspace(), |host| {
        match dtype {
            DType::F32 => store::<f32>(host, vals),
            DType::Bf16 => store::<bf16>(host, vals),
            DType::F16 => store::<hal_api::element::f16>(host, vals),
            other => return Err(KernelError::UnsupportedConfig { op: OP, detail: format!("activations in {other:?}") }),
        }
        Ok(())
    })?;
    ctx.exec.synchronize()?;
    Ok(dev)
}

impl Module for MlpModule<'_> {
    fn forward<'f, 'a>(
        &self,
        h: &Tensor<'f>,
        frame: &'f Frame<'a>,
        ctx: &Ctx<'_>,
        _inputs: &Inputs<'_>,
    ) -> Result<Tensor<'f>> {
        let (moe, k) = (self.weights.moe, self.top_k);
        let exec = ctx.exec;
        let gemm_ws = gemm_workspace(exec, frame);
        let x = gemma_rms_norm(exec, frame, h, self.weights.norm, self.cfg.eps)?;
        let (tokens, hidden) = (x.desc().shape.dims[0], x.desc().shape.dims[1]);
        let act = x.desc().dtype;
        let es = act.size_bytes();

        let gate_up = float(moe.experts.gate_up_proj, "experts.gate_up_proj")?;
        let down = float(moe.experts.down_proj, "experts.down_proj")?;
        let experts = gate_up.desc.shape.dims[0];
        let inter = gate_up.desc.shape.dims[1] / 2;

        // ── route on the host ────────────────────────────────────────────────
        let logits = linear(exec, frame, gemm_ws, x.as_ref(), moe.router, ctx.capabilities)?;
        if logits.desc().shape.dims[1] != experts {
            return Err(KernelError::UnsupportedConfig {
                op: OP,
                detail: format!("router scores {} experts but {experts} are loaded (expert parallelism is not supported)", logits.desc().shape.dims[1]),
            });
        }
        if k == 0 || k > experts {
            return Err(KernelError::UnsupportedConfig { op: OP, detail: format!("top_k {k} with {experts} experts") });
        }
        let routing = route(&read_f32(ctx, frame, &logits)?, tokens, experts, k);
        let slots = tokens * k;
        // `sigmoid_and_mul` applies the weight: upload `logit(w)` so that
        // `sigmoid(logit(w)) = w`.
        let logit_w: Vec<f32> = routing.weights.iter().map(|&w| {
            let w = w.clamp(1e-6, 1.0 - 1e-6);
            (w / (1.0 - w)).ln()
        }).collect();
        let wt = upload_col(ctx, frame, act, &logit_w)?;

        // ── gather tokens into expert-contiguous rows ────────────────────────
        let row = hidden * es;
        let xg = frame.tensor(act, &[slots, hidden]);
        for (p, &(t, _)) in routing.rows.iter().enumerate() {
            let mut dst = xg.ptr();
            dst.byte_offset += p * row;
            let mut src = x.ptr();
            src.byte_offset += t * row;
            exec.copy_d2d(dst, src, row)?;
        }

        // ── experts: gate_up GEMM, SiLU·up, routing weight, down GEMM ───────
        let mut gu = frame.tensor(act, &[slots, 2 * inter]);
        for &(e, start, cnt) in &routing.blocks {
            exec.gemm(rows_mut(gu.as_mut(), start, cnt), rows_ref(xg.as_ref(), start, cnt), expert_view(gate_up, e), gemm_ws)?;
        }
        let mut a = frame.tensor(act, &[slots, inter]);
        exec.silu_and_mul(a.as_mut(), gu.as_ref())?;
        gate_rows(ctx, frame, &mut a, &wt)?;
        let mut y = frame.tensor(act, &[slots, hidden]);
        for &(e, start, cnt) in &routing.blocks {
            exec.gemm(rows_mut(y.as_mut(), start, cnt), rows_ref(a.as_ref(), start, cnt), expert_view(down, e), gemm_ws)?;
        }

        // ── scatter per slot, then sum the k slot planes ─────────────────────
        let z = frame.tensor(act, &[k * tokens, hidden]);
        for (p, &(t, slot)) in routing.rows.iter().enumerate() {
            let mut dst = z.ptr();
            dst.byte_offset += (slot * tokens + t) * row;
            let mut src = y.ptr();
            src.byte_offset += p * row;
            exec.copy_d2d(dst, src, row)?;
        }
        let mut out = frame.tensor(act, &[tokens, hidden]);
        if k == 1 {
            exec.copy_d2d(out.ptr(), z.ptr(), tokens * row)?;
        } else {
            exec.add(out.as_mut(), rows_ref(z.as_ref(), 0, tokens), rows_ref(z.as_ref(), tokens, tokens))?;
            for s in 2..k {
                let (o, acc) = out.as_inout();
                exec.add(o, acc, rows_ref(z.as_ref(), s * tokens, tokens))?;
            }
        }

        // ── shared expert, sigmoid-gated ─────────────────────────────────────
        if let Some(shared) = moe.shared_expert {
            let gu = linear(exec, frame, gemm_ws, x.as_ref(), shared.gate_up_proj, ctx.capabilities)?;
            let si = gu.desc().shape.dims[1] / 2;
            let mut sa = frame.tensor(act, &[tokens, si]);
            exec.silu_and_mul(sa.as_mut(), gu.as_ref())?;
            let mut s = linear(exec, frame, gemm_ws, sa.as_ref(), shared.down_proj, ctx.capabilities)?;
            if let Some(gate) = moe.shared_expert_gate {
                let g = linear(exec, frame, gemm_ws, x.as_ref(), gate, ctx.capabilities)?;
                gate_rows(ctx, frame, &mut s, &g)?;
            }
            let (o, acc) = out.as_inout();
            exec.add(o, acc, s.as_ref())?;
        }

        let out = if ctx.spec.tp > 1 {
            all_reduce(exec, ctx.comm.expect("tp>1 requires a communicator in Ctx"), out)?
        } else {
            out
        };
        Ok(out)
    }

    fn name(&self) -> &str {
        "sparse_moe"
    }
}

#[cfg(test)]
mod tests {
    use super::route;

    #[test]
    fn routing_picks_renormalised_top_k_grouped_by_expert() {
        // Token 0 prefers experts 2 then 0; token 1 prefers 0 then 1.
        let logits = [1.0, -5.0, 2.0, 3.0, 2.5, -1.0];
        let r = route(&logits, 2, 3, 2);
        assert_eq!(r.blocks, vec![(0, 0, 2), (1, 2, 1), (2, 3, 1)]);
        assert_eq!(r.rows, vec![(0, 1), (1, 0), (1, 1), (0, 0)]);
        let w0 = 1.0 / (1.0 + 1f32.exp()); // expert 0 for token 0
        assert!((r.weights[0] - w0).abs() < 1e-6);
        assert!((r.weights[0] + r.weights[3] - 1.0).abs() < 1e-6);
        assert!((r.weights[1] + r.weights[2] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn equal_logits_route_to_the_lowest_experts() {
        let r = route(&[0.0; 8], 2, 4, 2);
        assert_eq!(r.blocks, vec![(0, 0, 2), (1, 2, 2)]);
        assert!(r.weights.iter().all(|&w| (w - 0.5).abs() < 1e-6));
    }
}
