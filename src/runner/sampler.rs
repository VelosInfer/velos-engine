//! Post-processing and sampling: from the layer stack's output to the step's tokens.
//!
//! A [`Sampler`] owns this rank's end of a step. The model's
//! [`PostProcess`](crate::nn::PostProcess) (final norm and `lm_head`) projects the
//! **last** row of every sequence that asked for a sample to logits
//! ([`Sampler::logits`]). [`Sampler::pick_tokens`] chooses one token per row: a
//! sequence at temperature `0` takes the argmax of its logits (the lowest index
//! among equal maxima) in a [`GreedySampler`], which reads them in the
//! projection's dtype; the others are widened to F32 (`cast`), tempered by a
//! device softmax and drawn by the backend's sampling kernel (FlashInfer on CUDA)
//! under their top-k/top-p cut, in a [`TemperedSampler`]. A step with no tempered
//! row never makes the F32 copy. Only the drawn ids come back.
//!
//! A request can supply [`SequenceRng`] so batching, reordering and history replay
//! do not change its random stream. A row without an explicit request RNG draws
//! from the standalone stream (a fixed seed) at an offset the sampler keeps.
//! Requested logprobs come from the raw model logits before these transforms.
//!
//! An eager step and a graph step end in the same [`Sampler::sample`]. The sampler
//! knows nothing of the runner: it takes the executor, the step's frame and the
//! stack's output, and returns the tokens.

use core::marker::PhantomData;

use hal_api::device::OpGroup;
use hal_api::dtype::DType;
use hal_api::element::{Element, bf16, f16};
use hal_api::error::{KernelError, Result};
use hal_api::memory::Workspace;
use hal_api::ops::sampling::{
    ArgmaxArgs, FilterApplyOrder, SamplingArgs, SamplingFilter, SamplingInput, SamplingOp, SamplingParam, SamplingRng,
    SamplingTemps, SamplingTransform, SamplingTransformArgs,
};
use hal_api::shape::Shape;
use hal_api::tensor::TensorRef;
use hal_api::ops::collective::Communicator;
use hal_api::Executor;

use super::invalid;
use crate::nn::blocks::{all_reduce, contiguous, gemm_workspace, gemma_rms_norm, linear};
use crate::nn::{Ctx, ParallelSpec, PostProcess, stage};
use crate::tensor_mem::{Frame, Staging, Tensor};

/// How one sequence's next token is drawn.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplingParams {
    /// Softmax temperature; `0.0` is greedy.
    pub temperature: f32,
    /// Keep only the `top_k` most likely tokens; `0` disables the cut.
    pub top_k: u32,
    /// Nucleus mass; `1.0` disables the cut.
    pub top_p: f32,
    /// Request-owned random position. `None` uses the runner's standalone RNG.
    pub rng: Option<SequenceRng>,
    /// Raw model logprobs: selected token plus the best `k` candidates.
    pub logprobs: Option<usize>,
}

/// A request's random stream, independent of batching and prefix replay.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SequenceRng {
    pub seed: u64,
    /// Number of outputs already confirmed by the scheduler. Recomputing
    /// cached history does not advance this counter.
    pub output_index: usize,
}

/// Log-softmax of the unmodified model logits (before temperature/filtering).
#[derive(Debug, Clone, PartialEq)]
pub struct TokenLogprobs {
    pub logprob: f32,
    /// Descending probability, with token id breaking ties.
    pub top: Vec<(u32, f32)>,
}

#[derive(Clone)]
pub(super) struct SampleOutput {
    pub(super) token: u32,
    pub(super) logprobs: Option<TokenLogprobs>,
}

impl SamplingParams {
    /// Argmax decoding.
    pub const fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            rng: None,
            logprobs: None,
        }
    }

    /// Whether this draw is an argmax (temperature `0`, whatever the cuts).
    pub fn is_greedy(&self) -> bool {
        self.temperature == 0.0
    }

    /// Rejects values the kernels have no meaning for: temperature must be
    /// finite and `>= 0`, top-p in `(0, 1]`. Any top-k is accepted (clamped to
    /// the vocabulary).
    pub(super) fn check(&self) -> core::result::Result<(), String> {
        if !(self.temperature.is_finite() && self.temperature >= 0.0) {
            return Err(format!("temperature {} must be finite and >= 0", self.temperature));
        }
        if !(self.top_p > 0.0 && self.top_p <= 1.0) {
            return Err(format!("top_p {} must be in (0, 1]", self.top_p));
        }
        Ok(())
    }
}

/// The seed of the standalone random stream, the one that draws without a request
/// RNG ([`SamplingParams::rng`] `None`) use, advanced by the sampler's offset.
const STANDALONE_SEED: u64 = 0;

/// Turns the layer stack's output into the step's tokens on one rank: the final
/// norm, the vocabulary projection and the choice of a token per sampling row.
pub(super) struct Sampler<'w> {
    /// The final norm and `lm_head`.
    post: PostProcess<'w>,
    /// Tensor-parallel degree: each rank projects its slice of the vocabulary.
    tp: usize,
    /// The vocabulary across all ranks.
    vocab: usize,
    /// Position in the standalone random stream, advanced past its draws.
    rng_offset: u64,
}

impl<'w> Sampler<'w> {
    /// A sampler over `post`, for a model whose vocabulary has `vocab` ids across
    /// the ranks of `spec`.
    pub(super) fn new(post: PostProcess<'w>, spec: ParallelSpec, vocab: usize) -> Self {
        Self { post, tp: spec.tp.max(1) as usize, vocab, rng_offset: 0 }
    }

    /// Moves the standalone stream past the draws of a step whose sampling rows are
    /// `params`. The stride is FlashInfer's conservative `rows * 32` convention: it
    /// covers the draws' rejection rounds, so consecutive steps never share numbers.
    pub(super) fn advance(&mut self, params: &[SamplingParams]) {
        let standalone = params.iter().filter(|p| !p.is_greedy() && p.rng.is_none()).count() as u64;
        self.rng_offset = self.rng_offset.wrapping_add(standalone * 32);
    }

    /// Final norm and `lm_head` over the `rows` of `h` that sample. Only those
    /// rows are projected: the logits are `[rows, vocab]`, never
    /// `[tokens, vocab]`.
    ///
    /// Under TP each rank projects its vocab slice to `[rows, V/tp]`; the slices
    /// are gathered rank-major into `[tp, rows, V/tp]` (each rank writes its own
    /// slot of a zeroed buffer, then a sum), so every rank draws the same token.
    fn logits<'f>(
        &self,
        frame: &'f Frame<'_>,
        cx: &Ctx<'_>,
        h: &Tensor<'_>,
        rows: &[usize],
    ) -> Result<Logits<'f>> {
        let exec = cx.exec;
        let post = &self.post;
        let x = gemma_rms_norm(exec, frame, h, post.norm, post.eps)?;
        let g = select_hidden_rows(exec, frame, x, rows,
            cx.capabilities.op_groups.contains(&OpGroup::Transform))?;
        let ws = gemm_workspace(exec, frame);
        let mut logits = linear(exec, frame, ws, g.as_ref(), post.lm_head, cx.capabilities)?;
        let (dtype, local) = (logits.desc().dtype, logits.desc().shape.dims[1]);
        let shard = rows.len() * local * dtype.size_bytes();
        let mut zeros = None;
        if self.tp > 1 {
            let tp = self.tp;
            let mut all = frame.tensor(dtype, &[tp, rows.len(), local]);
            zeros = Some(zero_fill(frame, exec, &mut all, tp * shard)?);
            let mut dst = all.ptr();
            dst.byte_offset += tp_comm(cx)?.rank() as usize * shard;
            exec.copy_d2d(dst, logits.ptr(), shard)?;
            logits = all_reduce(exec, tp_comm(cx)?, all)?;
        }
        Ok(Logits { tensor: logits, local, _zeros: zeros })
    }

    /// The logits as row-major `[rows, vocab]`, in the projection's dtype. The TP
    /// gather is `[tp, rows, local]`, so each rank's slice is interleaved back into
    /// its row first; without TP the projection already has that layout.
    fn flat_logits<'f>(&self, exec: &Executor, frame: &'f Frame<'_>, logits: &Logits<'f>, rows: usize) -> Result<FlatLogits<'f>> {
        let tp = self.tp;
        let (local, vocab) = (logits.local, tp * logits.local);
        let repacked = if tp > 1 {
            let view = logits.tensor.as_ref().as_strided(&[rows, tp, local], &[local as isize, (rows * local) as isize, 1]);
            Some(contiguous(exec, frame, view)?)
        } else {
            None
        };
        Ok(FlatLogits { repacked, rows, vocab })
    }

    /// One token per row of `rows` as `params` (parallel to `rows`) says.
    ///
    /// The final norm and `lm_head` over `rows` of `h`, widened to F32 on the
    /// device only when a row is tempered, then [`pick_tokens`](Self::pick_tokens)
    /// chooses the tokens. A graph step runs this after its replay, like an eager one.
    pub(super) fn sample<'f>(
        &self,
        frame: &'f Frame<'_>,
        cx: &Ctx<'_>,
        h: &Tensor<'_>,
        rows: &[usize],
        params: &[SamplingParams],
    ) -> Result<Vec<SampleOutput>> {
        let has = |g| cx.capabilities.op_groups.contains(&g);
        if !has(OpGroup::Sampling) || !has(OpGroup::Transform) {
            return Err(KernelError::UnsupportedConfig {
                op: "Sampler::sample",
                detail: "sampling needs a backend with the Sampling and Transform op groups".into(),
            });
        }
        let vocab = self.vocab;
        let logits = self.logits(frame, cx, h, rows)?;
        let projected = self.tp * logits.local;
        if projected != vocab {
            return Err(invalid("Sampler::sample", format!("the lm_head projects over {projected} ids, the embedding table has {vocab}")));
        }
        let flat = self.flat_logits(cx.exec, frame, &logits, rows.len())?;
        let flat = flat.as_ref(&logits);
        // Only tempered rows draw from F32; a step of greedy rows takes the argmax of
        // the logits as the projection left them, with no `[rows, vocab]` copy.
        let wide = if params.iter().any(|p| !p.is_greedy()) {
            let mut wide = frame.tensor(DType::F32, &[rows.len(), vocab]);
            cx.exec.cast(wide.as_mut(), flat)?;
            Some(wide)
        } else {
            None
        };
        self.pick_tokens(cx.exec, frame, flat, wide.as_ref().map(|w| w.as_ref()), params, Some(&logits))
    }

    /// Picks one token per row of `flat` (`[params.len(), vocab]` logits in the
    /// projection's dtype) as `params` says; `wide` is the same logits in F32, and
    /// is needed only when a row is tempered.
    ///
    /// Rows drawn at a temperature get a tempered softmax and the backend's
    /// sampling kernel ([`TemperedSampler`]); greedy rows take the argmax of the
    /// logits ([`GreedySampler`]), the lowest index among tied maxima. The raw
    /// logits are copied to the host only for rows that ask for
    /// logprobs, which needs `logits`.
    fn pick_tokens(
        &self,
        exec: &Executor,
        frame: &Frame<'_>,
        flat: TensorRef<'_>,
        wide: Option<TensorRef<'_>>,
        params: &[SamplingParams],
        logits: Option<&Logits<'_>>,
    ) -> Result<Vec<SampleOutput>> {
        let vocab = self.vocab;
        let tp = self.tp;
        let n = params.len();
        let wants_logprobs = params.iter().any(|p| p.logprobs.is_some());
        if wants_logprobs && logits.is_none() {
            return Err(invalid("Sampler::sample", "logprobs need the raw logits".into()));
        }
        let tempered_rows: Vec<usize> = (0..n).filter(|&r| !params[r].is_greedy()).collect();
        let greedy_rows: Vec<usize> = (0..n).filter(|&r| params[r].is_greedy()).collect();
        // The device operands of both samplers, allocated before the sizing
        // return so the dry run counts them.
        let mut greedy = (!greedy_rows.is_empty())
            .then(|| GreedySampler::new(frame, exec, &greedy_rows, n, vocab))
            .transpose()?;
        let tempered = (!tempered_rows.is_empty())
            .then(|| TemperedSampler::new(frame, exec, &tempered_rows, params, vocab))
            .transpose()?;
        // Only rows asking for logprobs need the logits on the host.
        let raw = logits.filter(|_| wants_logprobs);
        let pin = raw.map(|l| {
            let bytes = tp * n * l.local * l.tensor.desc().dtype.size_bytes();
            (frame.pinned_scratch(bytes), bytes)
        });
        if let (Some((pin, bytes)), Some(l)) = (&pin, raw) {
            exec.copy_d2h(pin.workspace(), l.tensor.ptr(), *bytes)?;
        }
        if let Some(greedy) = &mut greedy {
            greedy.launch(exec, flat)?;
        }
        // Every copy and draw is enqueued on one stream, so the synchronize
        // inside `run` completes them all. Under sizing nothing was enqueued
        // and every host read below comes back `None`.
        let mut tokens = vec![0u32; n];
        match tempered {
            Some(sampler) => {
                let wide = wide.ok_or_else(|| invalid("Sampler::sample", "tempered rows need the F32 logits".into()))?;
                if let Some(ids) = sampler.run(exec, wide, STANDALONE_SEED, self.rng_offset)? {
                    for (&r, id) in tempered_rows.iter().zip(ids) {
                        tokens[r] = id;
                    }
                }
            }
            None => exec.synchronize()?,
        }
        if let Some(ids) = greedy.as_ref().map(|g| g.ids(exec)).transpose()?.flatten() {
            for (&r, id) in greedy_rows.iter().zip(ids) {
                tokens[r] = id;
            }
        }
        let logprobs = match (&pin, raw) {
            (Some((pin, _)), Some(l)) => exec.read_pinned(pin.workspace(), |host| {
                host_logprobs(host, l.tensor.desc().dtype, tp, l.local, params, &tokens)
            })?,
            _ => None,
        }
        .unwrap_or_else(|| vec![None; n]);
        Ok(tokens.into_iter().zip(logprobs).map(|(token, logprobs)| SampleOutput { token, logprobs }).collect())
    }
}

/// Selects normalized hidden rows in sampling order. Contiguous windows share
/// the input's frame allocation. Other rows reuse embedding's bytewise gather.
fn select_hidden_rows<'f>(
    exec: &Executor,
    frame: &'f Frame<'_>,
    hidden: Tensor<'f>,
    rows: &[usize],
    can_gather: bool,
) -> Result<Tensor<'f>> {
    let mut desc = *hidden.desc();
    let (total, width) = (desc.shape.dims[0], desc.shape.dims[1]);
    if let Some(&row) = rows.iter().find(|&&row| row >= total) {
        return Err(invalid("Sampler::select_hidden_rows",
            format!("sample row {row} is outside {total} hidden rows")));
    }
    let consecutive = rows.windows(2).all(|pair| pair[1] == pair[0] + 1);
    // Sizing reserves gather output and indices for contiguous fake batches too.
    // Real ragged batches can select scattered rows from the same graph bucket.
    if consecutive && !exec.is_sizing() {
        let mut ptr = hidden.ptr();
        ptr.byte_offset += rows.first().copied().unwrap_or(0) * width * desc.dtype.size_bytes();
        desc.shape.dims[0] = rows.len();
        return Ok(Tensor::from_parts(ptr, desc, hidden.device()));
    }
    let mut output = frame.tensor(desc.dtype, &[rows.len(), width]);
    if can_gather {
        if let Ok(indices) = rows.iter().map(|&row| i32::try_from(row))
            .collect::<std::result::Result<Vec<_>, _>>() {
            let (indices, _pin) = stage(frame, exec, DType::I32, &indices)?;
            exec.embedding(output.as_mut(), hidden.as_ref(), indices.as_ref(), 0)?;
            // Index and staging bytes belong to the frame until step synchronization.
            return Ok(output);
        }
    }
    // Preserve backends without row gather and row indices beyond its I32 ABI.
    let row_bytes = width * desc.dtype.size_bytes();
    for (index, &row) in rows.iter().enumerate() {
        let (mut dst, mut src) = (output.ptr(), hidden.ptr());
        dst.byte_offset += index * row_bytes;
        src.byte_offset += row * row_bytes;
        exec.copy_d2d(dst, src, row_bytes)?;
    }
    Ok(output)
}

/// The TP group's communicator, which a rank projecting a slice of the vocabulary
/// gathers over.
fn tp_comm<'c>(cx: &Ctx<'c>) -> Result<&'c dyn Communicator> {
    cx.groups.tp.ok_or_else(|| invalid("Sampler::sample", "tp > 1 without a communicator".into()))
}

/// The sampled rows' logits as the projection produced them.
struct Logits<'f> {
    /// `[rows, local]`, or `[tp, rows, local]` after the TP gather.
    tensor: Tensor<'f>,
    /// This rank's vocabulary width.
    local: usize,
    /// The zero-filled gather buffer's staging, kept until the stream drains.
    _zeros: Option<Staging<'f>>,
}

/// The sampled rows' logits as row-major `[rows, vocab]`, in the projection's dtype.
struct FlatLogits<'f> {
    /// Under TP the gather's `[tp, rows, local]` slices interleaved back into rows;
    /// without TP `None`, as the projection already has this layout.
    repacked: Option<Tensor<'f>>,
    rows: usize,
    vocab: usize,
}

impl<'f> FlatLogits<'f> {
    /// The `[rows, vocab]` view; `logits` is the projection it was made from.
    fn as_ref<'a>(&'a self, logits: &'a Logits<'f>) -> TensorRef<'a> {
        match &self.repacked {
            Some(t) => {
                // The `[rows, tp, local]` bytes are `[rows, vocab]` row-major.
                let mut flat = t.as_ref();
                flat.desc.shape = Shape { rank: 2, dims: [self.rows, self.vocab, 0, 0, 0, 0, 0, 0] };
                flat
            }
            None => logits.tensor.as_ref(),
        }
    }
}

/// Zeroes `t`'s leading `bytes` through a pinned buffer, returned so the caller
/// keeps it in scope. The frame reuses its bytes once it drops, so the stream must
/// be synchronized before then.
fn zero_fill<'f>(frame: &'f Frame<'_>, exec: &Executor, t: &mut Tensor<'_>, bytes: usize) -> Result<Staging<'f>> {
    let pin = frame.pinned_scratch(bytes);
    exec.stage_h2d(t.as_mut(), pin.workspace(), |host| {
        host[..bytes].fill(0);
        Ok(())
    })?;
    Ok(pin)
}

/// A sampling threshold: one value for the whole draw, or a device vector when
/// the rows disagree.
enum Knob<'f, T> {
    Uniform(T),
    PerRow(Tensor<'f>),
}

impl<'f, T: Copy + PartialEq> Knob<'f, T> {
    /// Uniform when every value agrees; otherwise staged as `[values]` of
    /// `dtype`, its pin pushed onto `pins` to outlive the launch.
    fn new(
        frame: &'f Frame<'_>,
        exec: &Executor,
        dtype: DType,
        values: &[T],
        pins: &mut Vec<Staging<'f>>,
    ) -> Result<Self> {
        if values.iter().all(|v| *v == values[0]) {
            return Ok(Self::Uniform(values[0]));
        }
        let (dev, pin) = stage(frame, exec, dtype, values)?;
        pins.push(pin);
        Ok(Self::PerRow(dev))
    }

    fn param(&self) -> SamplingParam<'_, T> {
        match self {
            Self::Uniform(v) => SamplingParam::Scalar(*v),
            Self::PerRow(t) => SamplingParam::Tensor(t.as_ref()),
        }
    }
}

/// Per-row kernel thresholds: temperature, top-k clamped into `1..=vocab`
/// (`0` and anything larger mean the whole vocabulary), top-p.
fn knobs(params: &[SamplingParams], vocab: usize) -> (Vec<f32>, Vec<i32>, Vec<f32>) {
    let k = |p: &SamplingParams| match p.top_k as usize {
        0 => vocab,
        k => k.min(vocab),
    } as i32;
    (
        params.iter().map(|p| p.temperature).collect(),
        params.iter().map(k).collect(),
        params.iter().map(|p| p.top_p).collect(),
    )
}

/// Which cuts any row asks for: `(top-k, top-p)`.
fn cuts(ks: &[i32], ps: &[f32], vocab: usize) -> (bool, bool) {
    (ks.iter().any(|&k| (k as usize) < vocab), ps.iter().any(|&p| p < 1.0))
}

/// The probability-sampling kernel for a pair of [`cuts`].
fn tempered_op(cuts: (bool, bool)) -> SamplingOp {
    match cuts {
        (false, false) => SamplingOp::SamplingFromProbs,
        (true, false) => SamplingOp::TopKSamplingFromProbs,
        (false, true) => SamplingOp::TopPSamplingFromProbs,
        (true, true) => SamplingOp::TopKTopPSamplingFromProbs,
    }
}

/// The filter for the cuts present. Both: FlashInfer's default top-k first.
fn filter(params: SamplingParams, vocab: usize) -> SamplingFilter<'static> {
    let top_k = match params.top_k as usize {
        0 => None,
        k if k >= vocab => None,
        k => Some(SamplingParam::Scalar(k as i32)),
    };
    let top_p = (params.top_p < 1.0).then_some(SamplingParam::Scalar(params.top_p));
    match (top_k, top_p) {
        (None, None) => SamplingFilter::None,
        (Some(k), None) => SamplingFilter::TopK(k),
        (None, Some(p)) => SamplingFilter::TopP(p),
        (Some(k), Some(p)) => SamplingFilter::TopKTopP {
            top_k: k,
            top_p: p,
            order: FilterApplyOrder::TopKFirst,
        },
    }
}

/// Device operands for one step's tempered rows: a softmax at each row's
/// temperature over the step's `[rows, vocab]` F32 logits, then one filtered
/// categorical draw for each of them.
struct TemperedSampler<'f> {
    /// Logits rows that draw, in output order.
    rows: Vec<usize>,
    /// `[rows, vocab]` tempered probabilities (greedy rows are softmaxed at
    /// temperature 1 and ignored).
    probs: Tensor<'f>,
    /// `[rows]` I32 drawn ids.
    tokens: Tensor<'f>,
    /// `[rows]` Bool sampling status.
    valid: Tensor<'f>,
    /// Kernel scratch, sized for both launches (they run in stream order).
    ws: Tensor<'f>,
    ws_bytes: usize,
    /// The `[1, vocab]` matrices a one-row draw passes between its stages, for
    /// the filters whose kernel takes them (top-k and top-p together). Each draw
    /// is one launch on the stream, so one set serves every row.
    temps: Vec<Tensor<'f>>,
    temperature: Knob<'f, f32>,
    /// Filters and RNG of each of `rows`, selected per request independently of
    /// the other rows.
    params: Vec<SamplingParams>,
    /// Staging for per-row knobs, alive until `run` synchronizes.
    _pins: Vec<Staging<'f>>,
    /// The drawn ids and status read back. Reserved here so the sizing pass
    /// counts them.
    id_pin: Staging<'f>,
    ok_pin: Staging<'f>,
}

impl<'f> TemperedSampler<'f> {
    /// Allocate and stage everything for drawing `rows` (none greedy) out of the
    /// step's `[params.len(), vocab]` F32 logits; `params` covers every logits
    /// row, greedy ones included.
    fn new(
        frame: &'f Frame<'_>,
        exec: &Executor,
        rows: &[usize],
        params: &[SamplingParams],
        vocab: usize,
    ) -> Result<Self> {
        let (total, m) = (params.len(), rows.len());
        let chosen: Vec<SamplingParams> = rows.iter().map(|&r| params[r]).collect();
        let (_, ks, ps) = knobs(&chosen, vocab);
        let ts: Vec<f32> = params.iter().map(|p| if p.is_greedy() { 1.0 } else { p.temperature }).collect();
        let mut ws_bytes = exec.sampling_workspace_size(SamplingOp::Softmax, total, vocab)?;
        for (&k, &p) in ks.iter().zip(&ps) {
            let op = tempered_op(cuts(&[k], &[p], vocab));
            ws_bytes = ws_bytes.max(exec.sampling_workspace_size(op, 1, vocab)?);
        }
        let mut temps = 0;
        for &p in &chosen {
            temps = temps.max(SamplingTemps::needed(SamplingInput::Probs, &filter(p, vocab))?);
        }
        let mut pins = Vec::new();
        let temperature = Knob::new(frame, exec, DType::F32, &ts, &mut pins)?;
        Ok(Self {
            rows: rows.to_vec(),
            probs: frame.tensor(DType::F32, &[total, vocab]),
            tokens: frame.tensor(DType::I32, &[m]),
            valid: frame.tensor(DType::Bool, &[m]),
            ws: frame.workspace(ws_bytes),
            ws_bytes,
            temps: (0..temps).map(|_| frame.tensor(DType::F32, &[1, vocab])).collect(),
            temperature,
            params: chosen,
            _pins: pins,
            id_pin: frame.pinned_scratch(m * 4),
            ok_pin: frame.pinned_scratch(m),
        })
    }

    /// Draw over `logits` (`[rows, vocab]` F32), and wait for the ids (`None`
    /// under a sizing dry run).
    fn run(self, exec: &Executor, logits: TensorRef<'_>, seed: u64, offset: u64) -> Result<Option<Vec<u32>>> {
        let Self {
            rows,
            mut probs,
            mut tokens,
            mut valid,
            ws,
            ws_bytes,
            mut temps,
            temperature,
            params,
            _pins,
            id_pin,
            ok_pin,
        } = self;
        let m = rows.len();
        let vocab = logits.desc.shape.dims[1];
        let scratch = || Workspace { ptr: ws.ptr(), size: ws_bytes, lifetime: PhantomData };
        exec.sampling_transform(
            SamplingTransformArgs {
                out: probs.as_mut(),
                input: logits,
                transform: SamplingTransform::Softmax { temperature: temperature.param() },
                deterministic: true,
            },
            scratch(),
        )?;
        let mut fallback_offset = offset;
        for (i, (&row, &params)) in rows.iter().zip(&params).enumerate() {
            // HAL uses the row index as part of its RNG stream. Each call has
            // one row, so the same request always samples row zero, regardless
            // of batch compaction, ordering or the other requests' filters.
            let (seed, offset) = match params.rng {
                Some(rng) => (rng.seed, (rng.output_index as u64).wrapping_mul(32)),
                None => {
                    let position = fallback_offset;
                    fallback_offset = fallback_offset.wrapping_add(32);
                    (seed, position)
                }
            };
            let mut input = probs.as_ref();
            input.ptr.byte_offset += row * vocab * core::mem::size_of::<f32>();
            input.desc.shape.dims[0] = 1;
            let mut out = tokens.as_mut();
            out.ptr.byte_offset += i * core::mem::size_of::<i32>();
            out.desc.shape.dims[0] = 1;
            let mut status = valid.as_mut();
            status.ptr.byte_offset += i;
            status.desc.shape.dims[0] = 1;
            let mut args = SamplingArgs {
                out,
                valid: status,
                input,
                source: SamplingInput::Probs,
                filter: filter(params, vocab),
                indices: None,
                temps: SamplingTemps::default(),
                rng: SamplingRng { seed: SamplingParam::Scalar(seed), offset: SamplingParam::Scalar(offset) },
                deterministic: true,
            };
            let needed = args.temp_matrices()?;
            args.temps = sampling_temps(&mut temps[..needed]);
            exec.sample(args, scratch())?;
        }
        exec.copy_d2h(id_pin.workspace(), tokens.ptr(), m * 4)?;
        exec.copy_d2h(ok_pin.workspace(), valid.ptr(), m)?;
        exec.synchronize()?;
        checked_ids(exec, &id_pin, &ok_pin, vocab)
    }
}

/// Device operands for one step's greedy rows: the argmax of their logits, read
/// in the projection's dtype, the rows picked by index. Ties resolve to the lowest
/// token id, so a greedy row never depends on a random stream.
struct GreedySampler<'f> {
    /// `[rows]` I32 logits-row index of each greedy row; `None` when the greedy
    /// rows are all of them, in order.
    rows: Option<Tensor<'f>>,
    /// `[rows]` I32 chosen ids.
    tokens: Tensor<'f>,
    /// `[rows]` Bool: the row's maximum is finite.
    valid: Tensor<'f>,
    vocab: usize,
    /// Staging for `rows`, alive until the step synchronizes.
    _rows_pin: Option<Staging<'f>>,
    id_pin: Staging<'f>,
    ok_pin: Staging<'f>,
}
/// The first two of `temps` as a launch's intermediate matrices.
fn sampling_temps<'a>(temps: &'a mut [Tensor<'_>]) -> SamplingTemps<'a> {
    let mut matrices = temps.iter_mut().map(|t| t.as_mut());
    SamplingTemps { first: matrices.next(), second: matrices.next() }
}

impl<'f> GreedySampler<'f> {
    /// Operands for choosing among `rows` (indices into `total` logits rows). When
    /// they are all of the rows, in order, sample `i` reads row `i` and no index
    /// is staged.
    fn new(frame: &'f Frame<'_>, exec: &Executor, rows: &[usize], total: usize, vocab: usize) -> Result<Self> {
        let m = rows.len();
        let in_order = m == total && rows.iter().enumerate().all(|(i, &r)| i == r);
        let (index, rows_pin) = if in_order {
            (None, None)
        } else {
            let index: Vec<i32> = rows.iter().map(|&r| r as i32).collect();
            let (index, pin) = stage(frame, exec, DType::I32, &index)?;
            (Some(index), Some(pin))
        };
        Ok(Self {
            rows: index,
            tokens: frame.tensor(DType::I32, &[m]),
            valid: frame.tensor(DType::Bool, &[m]),
            vocab,
            _rows_pin: rows_pin,
            id_pin: frame.pinned_scratch(m * 4),
            ok_pin: frame.pinned_scratch(m),
        })
    }

    /// Enqueue the argmax over `logits` (`[total, vocab]`, any float dtype) and the
    /// readback of its ids; [`GreedySampler::ids`] reads them after the stream synchronizes.
    fn launch(&mut self, exec: &Executor, logits: TensorRef<'_>) -> Result<()> {
        let m = self.tokens.desc().shape.dims[0];
        exec.argmax(ArgmaxArgs {
            out: self.tokens.as_mut(),
            valid: self.valid.as_mut(),
            input: logits,
            indices: self.rows.as_ref().map(|t| t.as_ref()),
        })?;
        exec.copy_d2h(self.id_pin.workspace(), self.tokens.ptr(), m * 4)?;
        exec.copy_d2h(self.ok_pin.workspace(), self.valid.ptr(), m)
    }

    /// The drawn ids (`None` under a sizing dry run); the stream must have
    /// synchronized since [`GreedySampler::launch`].
    fn ids(&self, exec: &Executor) -> Result<Option<Vec<u32>>> {
        checked_ids(exec, &self.id_pin, &self.ok_pin, self.vocab)
    }
}

/// Reads `m` drawn ids and their status flags back from synchronized pins,
/// rejecting any the backend marked invalid or put outside the vocabulary.
/// `None` under a sizing dry run.
fn checked_ids(
    exec: &Executor,
    id_pin: &Staging<'_>,
    ok_pin: &Staging<'_>,
    vocab: usize,
) -> Result<Option<Vec<u32>>> {
    const OP: &str = "Sampler::sample";
    let ids = exec.read_pinned(id_pin.workspace(), |ids| {
        exec.read_pinned(ok_pin.workspace(), |ok| {
            ids.chunks_exact(4)
                .zip(ok)
                .enumerate()
                .map(|(i, (id, &ok))| {
                    let id = i32::from_ne_bytes([id[0], id[1], id[2], id[3]]);
                    if ok != 0 && (0..vocab as i64).contains(&(id as i64)) {
                        Ok(id as u32)
                    } else {
                        Err(invalid(OP, format!("sample {i}: backend returned id {id} (valid={ok})")))
                    }
                })
                .collect()
        })
    })?;
    Ok(ids.flatten())
}

/// Stable log-softmax on the raw logits. Temperature and truncation only
/// affect the draw; they must not change the probability reported to callers.
fn token_logprobs(logits: &[f32], token: u32, k: usize) -> Result<TokenLogprobs> {
    const OP: &str = "Sampler::logprobs";
    if token as usize >= logits.len() || logits.iter().any(|x| x.is_nan() || *x == f32::INFINITY) {
        return Err(invalid(OP, "invalid token or logits".into()));
    }
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !max.is_finite() {
        return Err(invalid(OP, "logits need at least one finite value".into()));
    }
    let shifted_sum: f64 = logits
        .iter()
        .map(|&x| (f64::from(x) - f64::from(max)).exp())
        .sum();
    let log_sum = shifted_sum.ln();
    let probability = |i: usize| ((f64::from(logits[i]) - f64::from(max)) - log_sum) as f32;
    let mut top = Vec::new();
    let k = k.min(logits.len());
    if k > 0 {
        let mut indices: Vec<usize> = (0..logits.len()).collect();
        let order =
            |&a: &usize, &b: &usize| logits[b].partial_cmp(&logits[a]).unwrap().then(a.cmp(&b));
        if k < indices.len() {
            indices.select_nth_unstable_by(k, order);
            indices.truncate(k);
        }
        indices.sort_unstable_by(order);
        top = indices
            .into_iter()
            .map(|i| (i as u32, probability(i)))
            .collect();
    }
    Ok(TokenLogprobs {
        logprob: probability(token as usize),
        top,
    })
}

/// Logprobs of the rows that ask for them, from the logits in `host`.
/// Row `r`'s full vocabulary is slice `r` of every rank's block, in rank order,
/// so a global id is `rank·V/tp + j`. `host` holds the `[tp, params.len(), local]`
/// logits in `dtype`, copied from the device and synchronized.
fn host_logprobs(
    host: &[u8],
    dtype: DType,
    tp: usize,
    local: usize,
    params: &[SamplingParams],
    tokens: &[u32],
) -> Result<Vec<Option<TokenLogprobs>>> {
    let rows = params.len();
    debug_assert_eq!(host.len(), tp * rows * local * dtype.size_bytes());
    // SAFETY: `host` holds `tp * rows * local` elements of `dtype`.
    let wide = unsafe { widen(dtype, host.as_ptr(), tp * rows * local)? };
    let block = rows * local;
    params
        .iter()
        .zip(tokens)
        .enumerate()
        .map(|(r, (p, &token))| {
            p.logprobs
                .map(|k| {
                    let full: Vec<f32> = (0..tp).flat_map(|t| wide[t * block + r * local..][..local].iter().copied()).collect();
                    token_logprobs(&full, token, k)
                })
                .transpose()
        })
        .collect()
}

/// Widens `n` host elements of `dtype` at `p` to f32.
///
/// # Safety
/// `p` must point at `n` initialized elements of `dtype`.
unsafe fn widen(dtype: DType, p: *const u8, n: usize) -> Result<Vec<f32>> {
    unsafe fn read<E: Element>(p: *const u8, n: usize) -> Vec<f32> {
        unsafe { (0..n).map(|i| (*(p as *const E).add(i)).to_f32()).collect() }
    }
    unsafe {
        Ok(match dtype {
            DType::F32 => read::<f32>(p, n),
            DType::Bf16 => read::<bf16>(p, n),
            DType::F16 => read::<f16>(p, n),
            other => return Err(invalid("Sampler::sample", format!("logits in {other:?}"))),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{
        DType, GreedySampler, SamplingOp, SamplingParams, SequenceRng, TemperedSampler, cuts, tempered_op, knobs, token_logprobs,
    };

    #[test]
    fn hidden_rows_preserve_bytes_and_sampling_order() {
        use super::select_hidden_rows;
        use crate::tensor_mem::DeviceArena;
        use hal_api::trace::{OpCall, OpTrace};
        use hal_api::{Executor, Registry};
        use std::sync::{Arc, Mutex};

        #[derive(Default)]
        struct Calls(Mutex<Vec<&'static str>>);
        impl OpTrace for Calls {
            fn on_launch(&self, call: &OpCall<'_>) {
                self.0.lock().unwrap().push(call.op);
            }
        }
        crate::register();
        let backend = Registry::global().select_best().unwrap();
        let ctx = backend.open(backend.devices().unwrap()[0]).unwrap();
        let stream = ctx.default_stream().clone();
        let mut exec = Executor::new(ctx.clone(), stream);
        let calls = Arc::new(Calls::default());
        let _hook = exec.add_post_hook(calls.clone());
        let arena = DeviceArena::with_pinned(ctx, 8192, 8192).unwrap();
        let cases: &[(&[usize], bool)] = &[
            (&[], true), (&[0, 1, 2, 3, 4], true), (&[4], true),
            (&[2, 3, 4], true), (&[1, 3], false), (&[4, 1, 4, 0], false),
        ];
        for dtype in [DType::Bf16, DType::F16, DType::F32] {
            for can_gather in [false, true] {
                for &(rows, view) in cases {
                    let frame = arena.frame();
                    let mut input = frame.tensor(dtype, &[5, 7]);
                    let row_bytes = 7 * dtype.size_bytes();
                    let bytes = (0..5 * row_bytes).map(|i| (i * 37 + 11) as u8).collect::<Vec<_>>();
                    let pin = frame.pinned_scratch(bytes.len());
                    exec.stage_h2d(input.as_mut(), pin.workspace(), |host| {
                        host.copy_from_slice(&bytes);
                        Ok(())
                    }).unwrap();
                    exec.synchronize().unwrap();
                    let source = input.ptr();
                    calls.0.lock().unwrap().clear();
                    let selected = select_hidden_rows(&exec, &frame, input, rows, can_gather).unwrap();
                    exec.synchronize().unwrap();
                    assert_eq!(&selected.desc().shape.dims[..2], &[rows.len(), 7]);
                    let ops = calls.0.lock().unwrap().clone();
                    if view {
                        assert!(ops.is_empty(), "view submitted {ops:?}");
                        let mut expected = source;
                        expected.byte_offset += rows.first().copied().unwrap_or(0) * row_bytes;
                        assert_eq!(selected.ptr(), expected);
                    } else if can_gather {
                        assert_eq!(ops.iter().filter(|&&op| op == "embedding").count(), 1);
                        assert!(!ops.contains(&"copy_d2d"));
                    } else {
                        assert_eq!(ops.iter().filter(|&&op| op == "copy_d2d").count(), rows.len());
                    }
                    let expected = rows.iter().flat_map(|&row| bytes[row * row_bytes..(row + 1) * row_bytes].iter().copied()).collect::<Vec<_>>();
                    if !expected.is_empty() {
                        let pin = frame.pinned_scratch(expected.len());
                        exec.copy_d2h(pin.workspace(), selected.ptr(), expected.len()).unwrap();
                        exec.synchronize().unwrap();
                        let actual = exec.read_pinned(pin.workspace(), |host| Ok(host.to_vec())).unwrap().unwrap();
                        assert_eq!(actual, expected);
                    }
                }
            }
        }
    }

    #[test]
    fn hidden_rows_sizing_reserves_gather_storage() {
        use super::select_hidden_rows;
        use crate::tensor_mem::DeviceArena;
        use hal_api::{Executor, Registry};
        crate::register();
        let backend = Registry::global().select_best().unwrap();
        let ctx = backend.open(backend.devices().unwrap()[0]).unwrap();
        let exec = Executor::new(ctx.clone(), ctx.default_stream().clone());
        exec.set_sizing(true);
        let arena = DeviceArena::counting(ctx.device(), ctx.allocator().preferred_alignment());
        let frame = arena.frame();
        let input = frame.tensor(DType::F32, &[5, 7]);
        let ptr = input.ptr();
        let selected = select_hidden_rows(&exec, &frame, input, &[0, 1, 2], true).unwrap();
        assert_ne!(ptr, selected.ptr());
        assert!(arena.high_water() >= (5 * 7 + 3 * 7 + 3) * 4);
        assert!(arena.pinned_high_water() >= 3 * 4);
    }

    #[test]
    fn hidden_rows_reject_out_of_bounds_indices() {
        use super::select_hidden_rows;
        use crate::tensor_mem::DeviceArena;
        use hal_api::{Executor, Registry};
        crate::register();
        let backend = Registry::global().select_best().unwrap();
        let ctx = backend.open(backend.devices().unwrap()[0]).unwrap();
        let exec = Executor::new(ctx.clone(), ctx.default_stream().clone());
        let arena = DeviceArena::with_pinned(ctx, 4096, 4096).unwrap();
        let frame = arena.frame();
        let input = frame.tensor(DType::F32, &[5, 7]);
        assert!(select_hidden_rows(&exec, &frame, input, &[5], true).is_err());
    }

    #[test]
    fn knobs_clamp_top_k_into_the_vocabulary() {
        let p = |top_k, top_p| SamplingParams {
            temperature: 0.7,
            top_k,
            top_p,
            ..SamplingParams::greedy()
        };
        let (ts, ks, ps) = knobs(&[p(0, 1.0), p(5, 0.9), p(1000, 1.0)], 100);
        assert_eq!(ts, [0.7; 3]);
        assert_eq!(ks, [100, 5, 100]);
        assert_eq!(ps, [1.0, 0.9, 1.0]);
    }

    #[test]
    fn cuts_pick_the_narrowest_kernel() {
        let op = |ks: &[i32], ps: &[f32]| tempered_op(cuts(ks, ps, 100));
        assert_eq!(op(&[100], &[1.0]), SamplingOp::SamplingFromProbs);
        assert_eq!(op(&[100, 7], &[1.0, 1.0]), SamplingOp::TopKSamplingFromProbs);
        assert_eq!(op(&[100], &[0.5]), SamplingOp::TopPSamplingFromProbs);
        assert_eq!(op(&[7, 100], &[1.0, 0.5]), SamplingOp::TopKTopPSamplingFromProbs);
    }

    #[test]
    fn params_reject_meaningless_values() {
        let ok = SamplingParams {
            temperature: 0.8,
            top_k: 50,
            top_p: 0.9,
            ..SamplingParams::greedy()
        };
        assert!(ok.check().is_ok() && SamplingParams::greedy().check().is_ok());
        for bad in [
            SamplingParams { temperature: -1.0, ..ok },
            SamplingParams { temperature: f32::NAN, ..ok },
            SamplingParams { temperature: f32::INFINITY, ..ok },
            SamplingParams { top_p: 0.0, ..ok },
            SamplingParams { top_p: 1.5, ..ok },
            SamplingParams { top_p: f32::NAN, ..ok },
        ] {
            assert!(bad.check().is_err(), "{bad:?}");
        }
    }

    #[test]
    fn logprobs_are_normalized_raw_logits_and_sort_ties_by_token() {
        let logits = [1000.0, 1001.0, 1001.0, f32::NEG_INFINITY];
        let report = token_logprobs(&logits, 0, 10).unwrap();
        let normalizer = (1.0f64 + 2.0 * std::f64::consts::E).ln();
        assert!((f64::from(report.logprob) + normalizer).abs() < 1e-6);
        assert_eq!(
            report.top.iter().map(|x| x.0).collect::<Vec<_>>(),
            [1, 2, 0, 3]
        );
        assert!((report.top.iter().map(|x| x.1.exp()).sum::<f32>() - 1.0).abs() < 1e-6);
        assert_eq!(report.top[3].1, f32::NEG_INFINITY);
        let selected = token_logprobs(&logits, 0, 0).unwrap();
        assert_eq!(selected.logprob, report.logprob);
        assert!(selected.top.is_empty());
        // Subtract the maximum before the log normalizer even at huge values.
        let huge = token_logprobs(&[1e30, 1e30], 1, 1).unwrap();
        assert!((huge.logprob + 2.0f32.ln()).abs() < 1e-6);
        assert_eq!(huge.top[0].0, 0);
        for invalid in [&[f32::NAN][..], &[f32::INFINITY], &[f32::NEG_INFINITY]] {
            assert!(token_logprobs(invalid, 0, 1).is_err());
        }
    }

    #[test]
    fn request_rng_is_independent_of_batch_order_and_other_filters() {
        use crate::tensor_mem::DeviceArena;
        use hal_api::device::OpGroup;
        use hal_api::dtype::DType;
        use hal_api::{Executor, Registry};
        crate::register();
        let backend = Registry::global().select_best().unwrap();
        let ctx = backend.open(backend.devices().unwrap()[0]).unwrap();
        if !ctx.capabilities().op_groups.contains(&OpGroup::Sampling) {
            return;
        }
        let exec = Executor::new(ctx.clone(), ctx.default_stream().clone());
        let arena = DeviceArena::with_pinned(ctx.clone(), 64 * 1024, 64 * 1024).unwrap();
        let logits = [0.1, 0.5, -0.2, 0.7, 0.0, 0.3];
        let stream = ctx.default_stream().clone();
        let sample = |params: &[SamplingParams]| {
            let frame = arena.frame();
            let input = frame.tensor(DType::F32, &[params.len(), logits.len()]);
            crate::testutil::upload(&ctx, &*stream, input.ptr(), &logits.repeat(params.len()));
            let rows: Vec<usize> = (0..params.len()).collect();
            let sampler = TemperedSampler::new(&frame, &exec, &rows, params, logits.len()).unwrap();
            sampler.run(&exec, input.as_ref(), 999, 123).unwrap().unwrap()
        };
        let mut observed = std::collections::HashSet::new();
        for output_index in 0..32 {
            let target = SamplingParams {
                temperature: 0.8,
                top_p: 0.95,
                rng: Some(SequenceRng {
                    seed: 42,
                    output_index,
                }),
                ..SamplingParams::greedy()
            };
            let other = SamplingParams {
                temperature: 1.2,
                top_k: 2,
                rng: Some(SequenceRng {
                    seed: 7,
                    output_index: output_index + 3,
                }),
                ..SamplingParams::greedy()
            };
            let standalone = sample(&[target])[0];
            assert_eq!(standalone, sample(&[other, target])[1]);
            assert_eq!(standalone, sample(&[target, other])[0]);
            // Replay at the same output index does not consume RNG state.
            assert_eq!(standalone, sample(&[target])[0]);
            let changed_seed = SamplingParams {
                rng: Some(SequenceRng {
                    seed: output_index as u64,
                    output_index: 0,
                }),
                ..target
            };
            observed.insert(sample(&[changed_seed])[0]);
        }
        assert!(
            observed.len() > 1,
            "different seeds should select different tokens on these logits"
        );
    }

    /// A row asking for top-k and top-p together runs the combined kernel, which
    /// takes the matrix between its stages as an operand: the draw stays inside
    /// the top k, whatever the seed.
    #[test]
    fn a_tempered_row_with_both_cuts_stays_inside_the_top_k() {
        use crate::tensor_mem::DeviceArena;
        use hal_api::device::OpGroup;
        use hal_api::dtype::DType;
        use hal_api::{Executor, Registry};
        crate::register();
        let backend = Registry::global().select_best().unwrap();
        let ctx = backend.open(backend.devices().unwrap()[0]).unwrap();
        if !ctx.capabilities().op_groups.contains(&OpGroup::Sampling) {
            return;
        }
        let exec = Executor::new(ctx.clone(), ctx.default_stream().clone());
        let arena = DeviceArena::with_pinned(ctx.clone(), 64 * 1024, 64 * 1024).unwrap();
        let stream = ctx.default_stream().clone();
        // The two largest are tokens 3 and 1.
        let logits = [0.1, 0.5, -0.2, 0.7, 0.0, 0.3];
        let mut seen = std::collections::BTreeSet::new();
        for seed in 0..48 {
            let params = SamplingParams {
                temperature: 1.0,
                top_k: 2,
                top_p: 0.95,
                rng: Some(SequenceRng { seed, output_index: 0 }),
                ..SamplingParams::greedy()
            };
            let frame = arena.frame();
            let input = frame.tensor(DType::F32, &[1, logits.len()]);
            crate::testutil::upload(&ctx, &*stream, input.ptr(), &logits);
            let sampler = TemperedSampler::new(&frame, &exec, &[0], &[params], logits.len()).unwrap();
            let token = sampler.run(&exec, input.as_ref(), 0, 0).unwrap().unwrap()[0];
            assert!(token == 1 || token == 3, "seed {seed} drew {token}");
            seen.insert(token);
        }
        assert_eq!(seen.len(), 2, "both candidates are drawn over 48 seeds");
    }

    /// Equal maxima resolve to the lowest token id, with the rows named by an index
    /// and with all of them in order (no index staged).
    #[test]
    fn greedy_resolves_ties_to_the_lowest_id() {
        use crate::tensor_mem::DeviceArena;
        use hal_api::device::OpGroup;
        use hal_api::{Executor, Registry};
        crate::register();
        let backend = Registry::global().select_best().unwrap();
        let ctx = backend.open(backend.devices().unwrap()[0]).unwrap();
        if !ctx.capabilities().op_groups.contains(&OpGroup::Sampling) {
            return;
        }
        let exec = Executor::new(ctx.clone(), ctx.default_stream().clone());
        let arena = DeviceArena::with_pinned(ctx.clone(), 64 * 1024, 64 * 1024).unwrap();
        let stream = ctx.default_stream().clone();
        // Row 0 peaks at 3 and 6, row 1 at 1 alone, row 2 at 0 and 7.
        let logits = [
            0.0, 0.5, 0.2, 2.0, 0.1, 0.0, 2.0, 1.0, //
            0.0, 3.0, 0.2, 1.0, 0.1, 0.0, 2.0, 1.0, //
            9.0, 0.5, 0.2, 2.0, 0.1, 0.0, 2.0, 9.0,
        ];
        let frame = arena.frame();
        let input = frame.tensor(DType::F32, &[3, 8]);
        crate::testutil::upload(&ctx, &*stream, input.ptr(), &logits);
        let mut picked = GreedySampler::new(&frame, &exec, &[2, 0], 3, 8).unwrap();
        picked.launch(&exec, input.as_ref()).unwrap();
        exec.synchronize().unwrap();
        assert_eq!(picked.ids(&exec).unwrap().unwrap(), [0, 3]);
        let mut all = GreedySampler::new(&frame, &exec, &[0, 1, 2], 3, 8).unwrap();
        all.launch(&exec, input.as_ref()).unwrap();
        exec.synchronize().unwrap();
        assert_eq!(all.ids(&exec).unwrap().unwrap(), [3, 1, 0]);
    }

    /// A greedy draw reads the logits as the projection left them: it holds no
    /// `[rows, vocab]` matrix and no kernel workspace, only its row index, token and
    /// status tensors, however large the vocabulary.
    #[test]
    fn greedy_draws_hold_no_matrices() {
        use crate::runner::sizing::WORKSPACE_FACTOR;
        use crate::tensor_mem::DeviceArena;
        use hal_api::device::OpGroup;
        use hal_api::{Executor, Registry};
        crate::register();
        let backend = Registry::global().select_best().unwrap();
        let ctx = backend.open(backend.devices().unwrap()[0]).unwrap();
        if !ctx.capabilities().op_groups.contains(&OpGroup::Sampling) {
            return;
        }
        let exec = Executor::new(ctx.clone(), ctx.default_stream().clone());
        exec.set_sizing(true);
        let counting = DeviceArena::counting_with_workspace_factor(
            ctx.device(),
            ctx.allocator().preferred_alignment(),
            WORKSPACE_FACTOR,
        );
        let frame = counting.frame();
        let (total, vocab) = (8, 1000);
        let _greedy = GreedySampler::new(&frame, &exec, &[0, 1, 2, 3], total, vocab).unwrap();
        // The row index, token and status tensors, each rounded up to the arena's alignment.
        let used = counting.high_water();
        assert!(used <= 8192, "{used} bytes counted for a greedy draw over {total} x {vocab} logits");
    }
}
