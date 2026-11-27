//! Sparse MoE MLP sub-layer (Hugging Face `*SparseMoeBlock` semantics), laid
//! out after vLLM's (v0.27.1) MoE layer on Hopper.
//!
//! `out = Σₖ wₖ · expert_{eₖ}(x) + sigmoid(shared_gate(x)) · shared_expert(x)`
//! with `x = rmsnorm(h)`, `wₖ` the renormalised top-k of the f32 router
//! softmax and every expert a gated SiLU MLP (`down(silu(gate(x)) · up(x))`).
//!
//! The router, the shared expert and its gate are dense `linear`s (cuBLAS, as
//! vLLM's `F.linear`). The routed experts go through the backend's `Moe` group
//! along one of vLLM's two expert pipelines, picked by the expert weights:
//!
//! - **bf16** — vLLM's CUTLASS flow (`run_cutlass_moe_fp8` with 16-bit
//!   operands): `moe_topk_softmax` → `moe_permute` (tight, gathering `x`) →
//!   `grouped_gemm` (gate_up) → `silu_and_mul` → `grouped_gemm` (down), both
//!   over the tight `GroupedForm::Offsets`;
//! - **FP8**, `128×128` block-scaled weights — vLLM's DeepGEMM flow
//!   (`DeepGemmExperts`): `moe_permute` into DeepGEMM's 128-row aligned layout
//!   → per-token `1×128` `quantize` → contiguous `quant_grouped_gemm` (gate_up) →
//!   `silu_and_mul` → `quantize` → `quant_grouped_gemm` (down).
//!
//! Then `moe_unpermute` folds each token's routing-weighted rows together with
//! the gated shared expert, with vLLM's roundings. As vLLM does, a batch of at
//! most [`SHARED_STREAM_TOKENS`] tokens runs the shared expert on the second
//! stream ([`Ctx::aux`]) while the routed experts run on the first. Nothing is
//! read back, so the host never waits on the device and the launch sequence
//! depends on the batch shape alone; every buffer is sized by `T·K`, so a sizing
//! dry run allocates exactly what the real pass does.

use core::marker::PhantomData;

use hal_api::device::DeviceId;
use hal_api::dtype::DType;
use hal_api::error::{KernelError, Result};
use hal_api::memory::Workspace;
use hal_api::ops::matmul::GroupedForm;
use hal_api::ops::moe::{MoeLayout, MoePermuteData, MoeUnpermuteData};
use hal_api::shape::{Layout, MAX_RANK, Shape};
use hal_api::tensor::{TensorDesc, TensorRef};
use hal_api::{Capabilities, Executor};

use super::{all_reduce, gemm_workspace, gemma_rms_norm, linear, quantize_activation, residual_add, scratch, MlpWeights, Weight};
use crate::config::DecoderConfig;
use crate::nn::{Ctx, Inputs, Module, OUT, Replay};
use crate::tensor_mem::{Frame, Tensor};
use crate::weights::components::GatedMlpWeights;

const OP: &str = "sparse_moe";

/// The largest batch whose shared expert runs on the second stream, overlapped
/// with the routed experts (vLLM's `VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD`
/// default).
pub const SHARED_STREAM_TOKENS: usize = 256;

/// Post-attention sparse MoE sub-layer: pre-norm, routed experts, optional
/// sigmoid-gated shared expert.
pub struct MlpModule<'w> {
    pub weights: MlpWeights<'w>,
    pub cfg: DecoderConfig,
    /// Experts each token is routed to (`num_experts_per_tok`).
    pub top_k: usize,
}

/// `(experts, intermediate)` from the stacked gate_up weight `[E, 2I, H]`.
fn expert_dims(gate_up: Weight<'_>) -> (usize, usize) {
    let d = match gate_up {
        Weight::Float(t) => t.desc.shape.dims,
        Weight::Fp8(q) => q.logical_shape.dims,
    };
    (d[0], d[1] / 2)
}
/// One permutation's outputs: the expert row ranges, the row → expert map (when
/// asked for), each slot's row, and the gathered activation rows.
struct Permuted<'f> {
    offsets: Tensor<'f>,
    row_experts: Option<Tensor<'f>>,
    slot_rows: Tensor<'f>,
    rows: Tensor<'f>,
}

/// Groups the routed slots of `ids` by expert in `layout` and gathers `x`'s
/// rows into that order. The slots of a token `token_mask` marks (negative) are
/// dropped.
fn permute<'f>(
    exec: &Executor,
    frame: &'f Frame<'_>,
    ids: TensorRef<'_>,
    x: TensorRef<'_>,
    token_mask: Option<TensorRef<'_>>,
    layout: MoeLayout,
    experts: usize,
    with_experts: bool,
) -> Result<Permuted<'f>> {
    let (tokens, k, hidden) = (ids.desc.shape.dims[0], ids.desc.shape.dims[1], x.desc.shape.dims[1]);
    let rows = layout.capacity(tokens * k, experts);
    let mut offsets = frame.tensor(DType::I32, &[experts + 1]);
    let mut row_tokens = frame.tensor(DType::I32, &[rows]);
    let mut row_experts = with_experts.then(|| frame.tensor(DType::I32, &[rows]));
    let mut slot_rows = frame.tensor(DType::I32, &[tokens, k]);
    let mut gathered = frame.tensor(x.desc.dtype, &[rows, hidden]);
    let ws = scratch(frame, exec.moe_permute_workspace_size(tokens, k, experts));
    exec.moe_permute(MoePermuteData {
        ids,
        token_mask,
        layout,
        expert_offsets: offsets.as_mut(),
        row_tokens: row_tokens.as_mut(),
        row_experts: row_experts.as_mut().map(|t| t.as_mut()),
        slot_rows: slot_rows.as_mut(),
        gather: Some((gathered.as_mut(), x)),
    }, ws)?;
    Ok(Permuted { offsets, row_experts, slot_rows, rows: gathered })
}

/// The shared expert `down(silu(gate(x)) · up(x))` and its gate logit
/// `shared_gate(x)` (`[T, 1]`), all on `exec`.
fn shared_expert<'f>(
    exec: &Executor,
    frame: &'f Frame<'_>,
    ws: Workspace<'_>,
    x: TensorRef<'_>,
    expert: GatedMlpWeights<'_>,
    gate: Option<Weight<'_>>,
    caps: &Capabilities,
) -> Result<(Tensor<'f>, Option<Tensor<'f>>)> {
    let gu = linear(exec, frame, ws, x, expert.gate_up_proj, caps)?;
    let (tokens, si) = (gu.desc().shape.dims[0], gu.desc().shape.dims[1] / 2);
    let mut a = frame.tensor(x.desc.dtype, &[tokens, si]);
    exec.silu_and_mul(a.as_mut(), gu.as_ref())?;
    let s = linear(exec, frame, ws, a.as_ref(), expert.down_proj, caps)?;
    let g = gate.map(|g| linear(exec, frame, ws, x, g, caps)).transpose()?;
    Ok((s, g))
}
// @@MLP_HELPERS@@

impl Module for MlpModule<'_> {
    /// The whole block is one segment: its router, permutation, grouped GEMMs and
    /// the shared expert on the second stream are launched with fixed addresses and
    /// shapes, and the stream fork and join must not straddle a graph boundary.
    fn segments(&self) -> usize {
        1
    }

    fn replay(&self, _segment: usize, _inputs: &Inputs<'_>) -> Replay {
        Replay::Yes
    }

    fn run_segment<'f>(&self, _segment: usize, h: &Tensor<'f>, frame: &'f Frame<'f>, ctx: &Ctx<'_>, inputs: &Inputs<'_>) -> Result<()> {
        let mask = padding_mask(inputs, h.desc().shape.dims[0], h.as_ref().device);
        let out = self.apply(h, frame, ctx, mask, None)?;
        frame.put(OUT, out);
        Ok(())
    }

    fn name(&self) -> &str {
        "sparse_moe"
    }
}

/// `[tokens]` `i32`, negative for the rows of a graph step that are padding, for
/// [`MlpModule::apply`]; `None` when the step has none to name.
///
/// A graph bucket pads the batch with one-token sequences that own no recurrent
/// state ([`hal_api::ops::gated_delta::PAD_STATE_SLOT`]), so a decode step's state slots (one per token) say
/// which rows are padding. Left to route, those rows would activate experts of
/// their own, and the grouped GEMMs read those experts' weights for nothing
/// (0.5 ms of a 6 ms step at a batch of 3 in a bucket of 4).
pub(crate) fn padding_mask<'i>(inputs: &Inputs<'i>, tokens: usize, device: DeviceId) -> Option<TensorRef<'i>> {
    let linear = inputs.linear.filter(|l| inputs.graph_stable() && l.slots_host.len() == tokens)?;
    let mut shape = Shape { rank: 1, dims: [0; MAX_RANK] };
    shape.dims[0] = tokens;
    let desc = TensorDesc { dtype: DType::I32, shape, layout: Layout::Contiguous };
    Some(TensorRef { ptr: linear.slots, desc, device, lifetime: PhantomData })
}

impl MlpModule<'_> {
    /// The block over `h`, for callers (a decoder layer) whose input is not the
    /// layer's own. `padding` (see [`padding_mask`]) names the rows that are
    /// padding: they route to no expert. With a `residual` the result is
    /// `residual + block(h)`: folded into the combine kernel, or, when the block's
    /// output is all-reduced first, added after the reduction.
    pub(crate) fn apply<'f>(
        &self,
        h: &Tensor<'f>,
        frame: &'f Frame<'f>,
        ctx: &Ctx<'_>,
        padding: Option<TensorRef<'_>>,
        residual: Option<&Tensor<'_>>,
    ) -> Result<Tensor<'f>> {
        let (moe, k) = (self.weights.moe, self.top_k);
        let exec = ctx.exec;
        let gemm_ws = gemm_workspace(exec, frame);
        let x = gemma_rms_norm(exec, frame, h, self.weights.norm, self.cfg.eps)?;
        let (tokens, hidden) = (x.desc().shape.dims[0], x.desc().shape.dims[1]);
        let act = x.desc().dtype;
        let (gate_up, down) = (moe.experts.gate_up_proj, moe.experts.down_proj);
        if matches!((gate_up, down), (Weight::Float(_), Weight::Fp8(_)) | (Weight::Fp8(_), Weight::Float(_))) {
            return Err(KernelError::UnsupportedConfig { op: OP, detail: "gate_up and down experts must be both float or both FP8".into() });
        }
        let (experts, inter) = expert_dims(gate_up);
        if k == 0 || k > experts {
            return Err(KernelError::UnsupportedConfig { op: OP, detail: format!("top_k {k} with {experts} experts") });
        }

        // ── shared expert: a small batch's on the second stream, as vLLM ────
        // The second stream gets its own GEMM scratch whenever there is one, so
        // what is allocated does not depend on the batch size. It forks off the
        // norm here, but its kernels are enqueued after the router's: kernels that
        // become ready together start in enqueue order, and the shared expert's wide
        // GEMM would take the SMs the router GEMM is waiting for. The router heads the
        // critical path (6.8 us on an H20 when it goes first, 11.9 us when it does not).
        let side = ctx.aux.filter(|_| tokens <= SHARED_STREAM_TOKENS && moe.shared_expert.is_some());
        let shared_ws = moe.shared_expert.map(|_| ctx.aux.map_or(gemm_ws, |aux| gemm_workspace(aux, frame)));
        if let Some(aux) = side {
            aux.wait_for(exec)?;
        }

        // ── route: the router's top-k per token ─────────────────────────────
        let logits = linear(exec, frame, gemm_ws, x.as_ref(), moe.router, ctx.capabilities)?;
        if logits.desc().shape.dims[1] != experts {
            return Err(KernelError::UnsupportedConfig {
                op: OP,
                detail: format!("router scores {} experts but {experts} are loaded (expert parallelism is not supported)", logits.desc().shape.dims[1]),
            });
        }
        let mut weights = frame.tensor(DType::F32, &[tokens, k]);
        let mut ids = frame.tensor(DType::I32, &[tokens, k]);
        let topk_ws = scratch(frame, exec.moe_topk_softmax_workspace_size(tokens, experts));
        exec.moe_topk_softmax(weights.as_mut(), ids.as_mut(), logits.as_ref(), true, topk_ws)?;
        let shared = match (moe.shared_expert, shared_ws) {
            (Some(expert), Some(ws)) => {
                let on = side.unwrap_or(exec);
                Some(shared_expert(on, frame, ws, x.as_ref(), expert, moe.shared_expert_gate, ctx.capabilities)?)
            }
            _ => None,
        };
        // ── routed experts in permuted order: gate_up, SiLU·up, down ────────
        let (y, slot_rows) = match (gate_up, down) {
            (Weight::Float(gate_up), Weight::Float(down)) => {
                let p = permute(exec, frame, ids.as_ref(), x.as_ref(), padding, MoeLayout::TIGHT, experts, false)?;
                let rows = p.rows.desc().shape.dims[0];
                let ws = scratch(frame, exec.grouped_gemm_workspace_size(experts));
                let mut gu = frame.tensor(act, &[rows, 2 * inter]);
                let form = GroupedForm::Offsets { expert_offsets: p.offsets.as_ref() };
                exec.grouped_gemm(gu.as_mut(), p.rows.as_ref(), gate_up, form, ws)?;
                let mut a = frame.tensor(act, &[rows, inter]);
                exec.silu_and_mul(a.as_mut(), gu.as_ref())?;
                let mut y = frame.tensor(act, &[rows, hidden]);
                let form = GroupedForm::Offsets { expert_offsets: p.offsets.as_ref() };
                exec.grouped_gemm(y.as_mut(), a.as_ref(), down, form, ws)?;
                (y, p.slot_rows)
            }
            (Weight::Fp8(gate_up), Weight::Fp8(down)) => {
                if act != DType::Bf16 {
                    return Err(KernelError::UnsupportedConfig { op: OP, detail: format!("FP8 experts need bf16 activations, got {act:?}") });
                }
                let p = permute(exec, frame, ids.as_ref(), x.as_ref(), padding, MoeLayout::DEEPGEMM, experts, true)?;
                let rows = p.rows.desc().shape.dims[0];
                let m_indices = p.row_experts.as_ref().map(|t| t.as_ref()).expect("permute wrote the row experts");
                let qx = quantize_activation(exec, frame, p.rows.as_ref(), ctx.capabilities, OP)?;
                let mut gu = frame.tensor(act, &[rows, 2 * inter]);
                exec.quant_grouped_gemm(gu.as_mut(), qx.as_ref(), gate_up, GroupedForm::Contiguous { m_indices })?;
                let mut a = frame.tensor(act, &[rows, inter]);
                exec.silu_and_mul(a.as_mut(), gu.as_ref())?;
                let qa = quantize_activation(exec, frame, a.as_ref(), ctx.capabilities, OP)?;
                let mut y = frame.tensor(act, &[rows, hidden]);
                exec.quant_grouped_gemm(y.as_mut(), qa.as_ref(), down, GroupedForm::Contiguous { m_indices })?;
                (y, p.slot_rows)
            }
            _ => unreachable!("mixed expert weight kinds are rejected above"),
        };

        // ── each token's routing-weighted rows plus the gated shared expert ─
        if let Some(aux) = side {
            exec.wait_for(aux)?;
        }
        let mut out = frame.tensor(act, &[tokens, hidden]);
        exec.moe_unpermute(MoeUnpermuteData {
            out: out.as_mut(),
            expert_out: y.as_ref(),
            weights: weights.as_ref(),
            slot_rows: slot_rows.as_ref(),
            shared: shared.as_ref().map(|(s, _)| s.as_ref()),
            shared_gate: shared.as_ref().and_then(|(_, g)| g.as_ref()).map(|g| g.as_ref()),
            residual: residual.filter(|_| ctx.spec.tp == 1).map(|r| r.as_ref()),
        })?;

        let out = if ctx.spec.tp > 1 {
            let reduced = all_reduce(exec, ctx.groups.tp.expect("tp>1 requires a TP communicator in Ctx"), out)?;
            match residual {
                Some(r) => residual_add(frame, ctx, r, &reduced)?,
                None => reduced,
            }
        } else {
            out
        };
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use hal_api::backend::DeviceContext;
    use hal_api::device::OpGroup;
    use hal_api::element::bf16;
    use hal_api::ops::position::RopeParams;
    use hal_api::quant::{PackFormat, QuantGranularity, QuantScheme, QuantizedTensorRef, ScaleLayout};
    use hal_api::shape::{Shape, MAX_RANK};
    use hal_api::stream::Stream;
    use hal_api::trace::{OpCall, OpTrace};
    use hal_api::{Executor, Registry};

    use super::*;
    use crate::nn::{ForwardBatch, ParallelSpec};
    use crate::tensor_mem::DeviceArena;
    use crate::testutil::{download_bf16, upload, upload_bf16, upload_bytes, upload_i32, view};
    use crate::weights::components::{ExpertsWeights, GatedMlpWeights, MoeWeights};

    /// Tokens, hidden, experts, top-k, expert and shared-expert intermediate.
    const T: usize = 5;
    const H: usize = 64;
    const E: usize = 8;
    const K: usize = 2;
    const I: usize = 32;
    const S: usize = 32;

    /// Records the op name of everything the executor issues.
    #[derive(Default)]
    struct Ops(Mutex<Vec<&'static str>>);

    impl OpTrace for Ops {
        fn on_launch(&self, call: &OpCall<'_>) {
            self.0.lock().unwrap().push(call.op);
        }
    }

    /// The batch stub plans a paged prefill, so it needs an attention shape;
    /// the MoE never reads it.
    fn decoder() -> DecoderConfig {
        DecoderConfig {
            hidden: H,
            qo_heads: 16,
            kv_heads: 2,
            head_dim: 256,
            page_size: 16,
            eps: 1e-6,
            rope: RopeParams { rotary_dim: 64, rope_theta: 1e7, rope_scale: 1.0, interleave: false },
            attn_output_gate: true,
        }
    }
    /// What a bf16 store does to an f32 value.
    fn r(x: f32) -> f32 {
        bf16::from_f32(x).to_f32()
    }

    /// A deterministic, bf16-representable fill.
    fn wave(n: usize, freq: f32, amp: f32, phase: f32) -> Vec<f32> {
        (0..n).map(|i| r((i as f32 * freq + phase).sin() * amp)).collect()
    }

    /// `x · wᵀ` for `x: [m, k]`, `w: [n, k]`: f32 sums, stored as bf16.
    fn matmul(x: &[f32], w: &[f32], k: usize) -> Vec<f32> {
        let (m, n) = (x.len() / k, w.len() / k);
        let mut out = vec![0.0; m * n];
        for row in 0..m {
            for c in 0..n {
                out[row * n + c] = r((0..k).map(|i| x[row * k + i] * w[c * k + i]).sum());
            }
        }
        out
    }

    /// `silu(gate) · up` over each `[gate | up]` row, stored as bf16.
    fn silu_mul(gu: &[f32], d: usize) -> Vec<f32> {
        gu.chunks(2 * d).flat_map(|row| (0..d).map(move |j| r(row[j] / (1.0 + (-row[j]).exp()) * row[d + j]))).collect()
    }

    /// The block's weights, host side: norm `[H]`, router `[E, H]`, experts
    /// `[E, 2I, H]` / `[E, H, I]`, shared expert `[2S, H]` / `[H, S]`, its gate `[1, H]`.
    struct Host {
        norm: Vec<f32>,
        router: Vec<f32>,
        gate_up: Vec<f32>,
        down: Vec<f32>,
        shared_gate_up: Vec<f32>,
        shared_down: Vec<f32>,
        shared_gate: Vec<f32>,
    }

    impl Host {
        fn new() -> Self {
            Self {
                norm: wave(H, 0.11, 0.1, 1.0),
                router: wave(E * H, 0.731, 0.8, 0.3),
                gate_up: wave(E * 2 * I * H, 0.013, 0.2, 0.5),
                down: wave(E * H * I, 0.017, 0.2, 1.5),
                shared_gate_up: wave(2 * S * H, 0.019, 0.2, 2.5),
                shared_down: wave(H * S, 0.023, 0.2, 3.5),
                shared_gate: wave(H, 0.29, 0.3, 0.7),
            }
        }
        /// The block's output from its definition: Gemma RMSNorm, the bf16
        /// router, the renormalised top-k of its f32 softmax, each picked
        /// expert's gated SiLU MLP, the sigmoid-gated shared expert; the
        /// weighted sum in f32 rounded to bf16, then vLLM's roundings of the
        /// shared term (`round(round(sigmoid(g)) · s)`) and of the final sum.
        /// Asserts the top-k is separated from the next expert by more than
        /// bf16 rounding, so the pick is the same whatever the backend's
        /// summation order.
        fn forward(&self, h: &[f32]) -> Vec<f32> {
            let mut out = vec![0.0; T * H];
            for t in 0..T {
                let row = &h[t * H..(t + 1) * H];
                let inv = 1.0 / (row.iter().map(|v| v * v).sum::<f32>() / H as f32 + 1e-6).sqrt();
                let x: Vec<f32> = row.iter().zip(&self.norm).map(|(v, w)| r(v * inv * (1.0 + w))).collect();
                let logits = matmul(&x, &self.router, H);
                let mut order: Vec<usize> = (0..E).collect();
                order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
                assert!(logits[order[K - 1]] - logits[order[K]] > 0.05, "token {t}: top-{K} too close to call: {logits:?}");
                let exps: Vec<f32> = order[..K].iter().map(|&e| (logits[e] - logits[order[0]]).exp()).collect();
                let sum: f32 = exps.iter().sum();
                let mut acc = vec![0.0f32; H];
                for (&e, ex) in order[..K].iter().zip(&exps) {
                    let a = silu_mul(&matmul(&x, &self.gate_up[e * 2 * I * H..(e + 1) * 2 * I * H], H), I);
                    let y = matmul(&a, &self.down[e * H * I..(e + 1) * H * I], I);
                    for (acc, y) in acc.iter_mut().zip(&y) {
                        *acc = (ex / sum).mul_add(*y, *acc);
                    }
                }
                let s = matmul(&silu_mul(&matmul(&x, &self.shared_gate_up, H), S), &self.shared_down, S);
                let g = r(1.0 / (1.0 + (-matmul(&x, &self.shared_gate, H)[0]).exp()));
                for (j, acc) in acc.iter().enumerate() {
                    out[t * H + j] = r(r(*acc) + r(g * s[j]));
                }
            }
            out
        }
    }
    /// The selected backend, or `None` (with a note) when it cannot run the block.
    fn open_ctx() -> Option<(Arc<dyn DeviceContext>, Arc<dyn Stream>)> {
        crate::register();
        let backend = Registry::global().select_best().ok()?;
        let device = *backend.devices().unwrap_or_default().first()?;
        let ctx = backend.open(device).ok()?;
        for g in [OpGroup::Norm, OpGroup::Matmul, OpGroup::Elementwise, OpGroup::Moe, OpGroup::Attention] {
            if !ctx.capabilities().op_groups.contains(&g) {
                eprintln!("backend missing {g:?}; skipping");
                return None;
            }
        }
        let stream = ctx.default_stream().clone();
        Some((ctx, stream))
    }

    /// The block against its definition, on whichever backend runs the tests:
    /// sized by a dry run and then run in exactly that memory (the buffers
    /// cannot depend on the routing), with no host round trip inside it — with
    /// every op on one stream, and with the shared expert forked onto a second.
    #[test]
    fn sparse_moe_matches_its_definition_without_host_round_trips() {
        let Some((ctx, stream)) = open_ctx() else { return };
        let host = Host::new();
        let h = wave(T * H, 0.37, 1.0, 0.0);
        let want = host.forward(&h);

        let persistent = DeviceArena::with_capacity(ctx.clone(), 1 << 20).unwrap();
        let pf = persistent.frame();
        let staged = |dims: &[usize], vals: &[f32]| {
            let t = pf.tensor(DType::Bf16, dims);
            upload_bf16(&ctx, &*stream, t.ptr(), vals);
            t
        };
        let norm = staged(&[H], &host.norm);
        let router = staged(&[E, H], &host.router);
        let gate_up = staged(&[E, 2 * I, H], &host.gate_up);
        let down = staged(&[E, H, I], &host.down);
        let shared_gate_up = staged(&[2 * S, H], &host.shared_gate_up);
        let shared_down = staged(&[H, S], &host.shared_down);
        let shared_gate = staged(&[1, H], &host.shared_gate);
        let hidden = staged(&[T, H], &h);
        let positions = pf.tensor(DType::I32, &[T]);
        upload_i32(&ctx, &*stream, positions.ptr(), &(0..T as i32).collect::<Vec<_>>());
        let module = MlpModule {
            weights: MlpWeights {
                norm: view(&norm),
                moe: MoeWeights {
                    router: Weight::Float(view(&router)),
                    experts: ExpertsWeights { gate_up_proj: Weight::Float(view(&gate_up)), down_proj: Weight::Float(view(&down)) },
                    shared_expert: Some(GatedMlpWeights {
                        gate_up_proj: Weight::Float(view(&shared_gate_up)),
                        down_proj: Weight::Float(view(&shared_down)),
                    }),
                    shared_expert_gate: Some(Weight::Float(view(&shared_gate))),
                },
            },
            cfg: decoder(),
            top_k: K,
        };
        let mut exec = Executor::new(ctx.clone(), stream.clone());
        let ops = Arc::new(Ops::default());
        exec.add_post_hook(ops.clone());
        // One forward: the block's ops recorded, its output read back on a real run.
        let forward = |frame: &Frame<'_>, cx: &Ctx<'_>| -> Result<(Vec<&'static str>, Option<Vec<f32>>)> {
            let batch = ForwardBatch::stub_single_request(frame, cx, &decoder(), positions.as_ref(), T)?;
            let inputs = batch.inputs(cx)?;
            let before = ops.0.lock().unwrap().len();
            let out = module.forward(&hidden, frame, cx, &inputs)?;
            let issued = ops.0.lock().unwrap()[before..].to_vec();
            assert_eq!(&out.desc().shape.dims[..2], &[T, H], "hidden shape preserved");
            let got = (!cx.exec.is_sizing()).then(|| download_bf16(&ctx, &*stream, out.ptr(), T * H));
            Ok((issued, got))
        };
        let side = exec.fork(ctx.create_stream(stream.priority()).unwrap());
        for aux in [None, Some(&side)] {
            let cx = Ctx { exec: &exec, aux, spec: ParallelSpec::single(), groups: crate::nn::GroupRefs::default(), capabilities: ctx.capabilities() };
            let label = if aux.is_some() { "two streams" } else { "one stream" };

            exec.set_sizing(true);
            let counting = DeviceArena::counting(ctx.device(), ctx.allocator().preferred_alignment());
            forward(&counting.frame(), &cx).expect("dry-run sizing of the MoE");
            let (bytes, pinned) = (counting.high_water(), counting.pinned_high_water());
            exec.set_sizing(false);
            let arena = DeviceArena::with_pinned(ctx.clone(), bytes, pinned).unwrap();
            let (issued, got) = forward(&arena.frame(), &cx).expect("MoE runs");
            assert_eq!(arena.high_water(), bytes, "[{label}] the real run's peak matches the dry run");

            for op in ["moe_topk_softmax", "moe_permute", "grouped_gemm", "silu_and_mul", "moe_unpermute"] {
                assert!(issued.contains(&op), "[{label}] block issued `{op}`: {issued:?}");
            }
            for op in ["copy_d2h", "stage_h2d", "copy_h2d", "copy_d2d"] {
                assert!(!issued.contains(&op), "[{label}] no host round trip or per-row copy (`{op}`): {issued:?}");
            }
            let got = got.expect("real run reads the output");
            for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
                assert!((g - w).abs() <= 2e-2 + 2e-2 * w.abs(), "[{label}] out[{}, {}]: got {g}, want {w}", i / H, i % H);
            }
        }
    }

    /// The FP8 case's widths: whole `128`-blocks (hidden 256, intermediate
    /// 128), shapes the DeepGEMM build compiles for this test.
    const FH: usize = 256;
    const FI: usize = 128;

    /// e4m3 (bias 7, exponent 0 subnormal, `0x7f` / `0xff` NaN) to f32.
    fn e4m3(b: u8) -> f32 {
        let (e, m) = (i32::from((b >> 3) & 0xf), f32::from(b & 7));
        if e == 0xf && m == 7.0 {
            return f32::NAN;
        }
        let v = if e == 0 { m / 8.0 * 2f32.powi(-6) } else { (1.0 + m / 8.0) * 2f32.powi(e - 7) };
        if b & 0x80 != 0 { -v } else { v }
    }

    /// `x` through the per-token `1×128` FP8 quantizer and back, as `quantize`
    /// defines it: each block scaled by `amax / 448` (1 when all zero), rounded
    /// to the nearest e4m3 (ties to an even mantissa), scaled back.
    fn fp8_roundtrip(x: &[f32]) -> Vec<f32> {
        let grid: Vec<(f32, u8)> = (0..=255u8).map(|b| (e4m3(b), b)).filter(|(v, _)| !v.is_nan()).collect();
        let nearest = |v: f32| {
            let v = v.clamp(-448.0, 448.0);
            let mut best = (f32::INFINITY, 0u8);
            for &(g, b) in &grid {
                let d = (g - v).abs();
                if d < best.0 || (d == best.0 && b & 1 == 0) {
                    best = (d, b);
                }
            }
            e4m3(best.1)
        };
        let mut out = Vec::with_capacity(x.len());
        for blk in x.chunks(128) {
            let amax = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
            let scale = if amax == 0.0 { 1.0 } else { amax / 448.0 };
            out.extend(blk.iter().map(|v| nearest(v / scale) * scale));
        }
        out
    }

    /// An FP8 expert stack `[E, n, k]`: e4m3 bytes with the exponent's top bit
    /// clear (magnitudes up to 1.875), one f32 scale per `128×128` block, and the
    /// dequantized values the definition multiplies by.
    struct Fp8Stack {
        bytes: Vec<u8>,
        scales: Vec<f32>,
        values: Vec<f32>,
    }

    fn fp8_stack(n: usize, k: usize, mut seed: u64) -> Fp8Stack {
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let bytes: Vec<u8> = (0..E * n * k).map(|_| (next() >> 24) as u8 & 0xbf).collect();
        let (nb, kb) = (n / 128, k / 128);
        let scales: Vec<f32> = (0..E * nb * kb).map(|i| 0.02 + 0.002 * (i % 7) as f32).collect();
        let values = (0..E * n * k)
            .map(|i| {
                let (e, row, col) = (i / (n * k), i / k % n, i % k);
                e4m3(bytes[i]) * scales[(e * nb + row / 128) * kb + col / 128]
            })
            .collect();
        Fp8Stack { bytes, scales, values }
    }

    /// A staged FP8 stack (payload, `128×128` row-major block scales) as an
    /// expert weight.
    fn fp8<'f>((p, sc): &(Tensor<'f>, Tensor<'f>)) -> Weight<'f> {
        let mut logical = Shape { rank: 3, dims: [0; MAX_RANK] };
        logical.dims[..3].copy_from_slice(&p.desc().shape.dims[..3]);
        Weight::Fp8(QuantizedTensorRef {
            packed: view(p),
            scales: view(sc),
            zero_points: None,
            group_bias: None,
            scheme: QuantScheme::Fp8E4M3 { granularity: QuantGranularity::Block { rows: 128, cols: 128 } },
            pack: PackFormat::Linear,
            scale_layout: ScaleLayout::RowMajor,
            logical_shape: logical,
        })
    }
    /// The FP8 expert path (vLLM's DeepGEMM flow) against its definition: the
    /// normed activation and the SiLU product each through the per-token FP8
    /// quantizer, the block-scaled expert GEMMs summed in f32 and stored as
    /// bf16, the routed rows weighted and summed as in the bf16 case.
    #[test]
    fn fp8_sparse_moe_matches_its_definition() {
        let Some((ctx, stream)) = open_ctx() else { return };
        let norm = wave(FH, 0.11, 0.1, 1.0);
        let router = wave(E * FH, 0.731, 0.8, 0.55);
        let (gate_up, down) = (fp8_stack(2 * FI, FH, 0x9E37_79B9), fp8_stack(FH, FI, 0x7F4A_7C15));
        let h = wave(T * FH, 0.37, 1.0, 0.0);
        let mut want = Vec::with_capacity(T * FH);
        for t in 0..T {
            let row = &h[t * FH..(t + 1) * FH];
            let inv = 1.0 / (row.iter().map(|v| v * v).sum::<f32>() / FH as f32 + 1e-6).sqrt();
            let x: Vec<f32> = row.iter().zip(&norm).map(|(v, w)| r(v * inv * (1.0 + w))).collect();
            let logits = matmul(&x, &router, FH);
            let mut order: Vec<usize> = (0..E).collect();
            order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
            assert!(logits[order[K - 1]] - logits[order[K]] > 0.05, "token {t}: top-{K} too close to call: {logits:?}");
            let exps: Vec<f32> = order[..K].iter().map(|&e| (logits[e] - logits[order[0]]).exp()).collect();
            let sum: f32 = exps.iter().sum();
            let xq = fp8_roundtrip(&x);
            let mut acc = vec![0.0f32; FH];
            for (&e, ex) in order[..K].iter().zip(&exps) {
                let gu = matmul(&xq, &gate_up.values[e * 2 * FI * FH..(e + 1) * 2 * FI * FH], FH);
                let a = fp8_roundtrip(&silu_mul(&gu, FI));
                let y = matmul(&a, &down.values[e * FH * FI..(e + 1) * FH * FI], FI);
                for (acc, y) in acc.iter_mut().zip(&y) {
                    *acc = (ex / sum).mul_add(*y, *acc);
                }
            }
            want.extend(acc.into_iter().map(r));
        }

        let persistent = DeviceArena::with_capacity(ctx.clone(), 4 << 20).unwrap();
        let pf = persistent.frame();
        let staged = |dims: &[usize], vals: &[f32]| {
            let t = pf.tensor(DType::Bf16, dims);
            upload_bf16(&ctx, &*stream, t.ptr(), vals);
            t
        };
        let packed = |dims: &[usize], s: &Fp8Stack| {
            let (p, sc) = (pf.tensor(DType::F8E4M3, dims), pf.tensor(DType::F32, &[s.scales.len()]));
            upload_bytes(&ctx, &*stream, p.ptr(), &s.bytes);
            upload(&ctx, &*stream, sc.ptr(), &s.scales);
            (p, sc)
        };
        let norm_t = staged(&[FH], &norm);
        let router_t = staged(&[E, FH], &router);
        let (gate_up_t, down_t) = (packed(&[E, 2 * FI, FH], &gate_up), packed(&[E, FH, FI], &down));
        let hidden = staged(&[T, FH], &h);
        let positions = pf.tensor(DType::I32, &[T]);
        upload_i32(&ctx, &*stream, positions.ptr(), &(0..T as i32).collect::<Vec<_>>());
        let module = MlpModule {
            weights: MlpWeights {
                norm: view(&norm_t),
                moe: MoeWeights {
                    router: Weight::Float(view(&router_t)),
                    experts: ExpertsWeights { gate_up_proj: fp8(&gate_up_t), down_proj: fp8(&down_t) },
                    shared_expert: None,
                    shared_expert_gate: None,
                },
            },
            cfg: DecoderConfig { hidden: FH, ..decoder() },
            top_k: K,
        };
        let mut exec = Executor::new(ctx.clone(), stream.clone());
        let ops = Arc::new(Ops::default());
        exec.add_post_hook(ops.clone());
        let fcfg = DecoderConfig { hidden: FH, ..decoder() };
        let forward = |frame: &Frame<'_>, cx: &Ctx<'_>| -> Result<(Vec<&'static str>, Option<Vec<f32>>)> {
            let batch = ForwardBatch::stub_single_request(frame, cx, &fcfg, positions.as_ref(), T)?;
            let inputs = batch.inputs(cx)?;
            let before = ops.0.lock().unwrap().len();
            let out = module.forward(&hidden, frame, cx, &inputs)?;
            let issued = ops.0.lock().unwrap()[before..].to_vec();
            let got = (!cx.exec.is_sizing()).then(|| download_bf16(&ctx, &*stream, out.ptr(), T * FH));
            Ok((issued, got))
        };
        let cx = Ctx { exec: &exec, aux: None, spec: ParallelSpec::single(), groups: crate::nn::GroupRefs::default(), capabilities: ctx.capabilities() };
        exec.set_sizing(true);
        let counting = DeviceArena::counting(ctx.device(), ctx.allocator().preferred_alignment());
        forward(&counting.frame(), &cx).expect("dry-run sizing of the FP8 MoE");
        let (bytes, pinned) = (counting.high_water(), counting.pinned_high_water());
        exec.set_sizing(false);
        let arena = DeviceArena::with_pinned(ctx.clone(), bytes, pinned).unwrap();
        let (issued, got) = forward(&arena.frame(), &cx).expect("FP8 MoE runs");
        assert_eq!(arena.high_water(), bytes, "the real run's peak matches the dry run");
        for op in ["moe_topk_softmax", "moe_permute", "quantize", "quant_grouped_gemm_contiguous", "silu_and_mul", "moe_unpermute"] {
            assert!(issued.contains(&op), "block issued `{op}`: {issued:?}");
        }
        assert!(!issued.contains(&"grouped_gemm"), "FP8 experts skip the 16-bit grouped GEMM: {issued:?}");
        let got = got.expect("real run reads the output");
        for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
            assert!((g - w).abs() <= 2e-2 + 2e-2 * w.abs(), "out[{}, {}]: got {g}, want {w}", i / FH, i % FH);
        }
    }
}
