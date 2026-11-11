//! The model runner: executes one scheduler step — a batch of sequences, each
//! with the tokens newly scheduled for it — through the model, against the
//! paged KV cache the [`KvCacheManager`] owns.
//!
//! # Step protocol
//!
//! The scheduler owns the cache *accounting*; the runner only reads it:
//!
//! 1. the scheduler `allocate_tokens_page`s each sequence's table for its new tokens, so
//!    `table.tokens()` already counts them and the owned pages cover them;
//! 2. [`ModelRunner::execute`] turns the tables into this step's cache slots
//!    and positions, zeroes the recurrent state of sequences starting fresh,
//!    runs the forward and samples;
//! 3. the scheduler `release_tokens_page`s finished sequences, and may `reclaim` their
//!    physical memory once [`ModelRunner::sync`] has returned.
//!
//! # Memory
//!
//! Weights live outside the runner — a loader owns them, `'w` borrows them.
//! Activations come from one runner-owned [`DeviceArena`], sized by a dry run of
//! the very same forward (the executor's sizing mode) and regrown only when a
//! step needs more than any before it. The KV cache is the manager's; the
//! runner holds only the operands composed from it ([`KvBinding`]).
//!
//! # Embedding and sampling
//!
//! A model carrying a [`Head`] embeds the step's token ids (a row gather from
//! the embedding table), and for every sequence that asked for a sample runs
//! the final norm and `lm_head` over its **last** row only, then draws the
//! token. The logits are widened to F32 on the device (`cast`). A sequence at
//! temperature `0` takes a top-k = 1 draw (a tie at the maximum is drawn at
//! random); the others are tempered by a device softmax and drawn by the
//! backend's sampling kernel (FlashInfer on CUDA) under their top-k/top-p cut.
//! Only the drawn ids come back. A request can supply [`SequenceRng`] so
//! batching, reordering and history replay do not change its random stream.
//! Draws without an explicit request RNG use [`ModelRunner::set_seed`] and a
//! runner-owned offset. Requested logprobs come from the raw model logits
//! before these transforms. `execute_with_hidden` replaces the embedding with
//! caller-prepared activations; a bare layer stack (no head) without them runs
//! on a zero input and cannot sample.

mod kv_binding;

pub use kv_binding::KvBinding;

use core::marker::PhantomData;
use std::sync::Arc;

use hal_api::backend::DeviceContext;
use hal_api::device::OpGroup;
use hal_api::dtype::DType;
use hal_api::element::{Element, bf16, f16};
use hal_api::error::{KernelError, Result};
use hal_api::memory::Workspace;
use hal_api::ops::collective::Communicator;
use hal_api::ops::sampling::{
    FilterApplyOrder, SamplingArgs, SamplingFilter, SamplingInput, SamplingOp, SamplingParam, SamplingRng,
    SamplingTransform, SamplingTransformArgs,
};
use hal_api::shape::Shape;
use hal_api::stream::Stream;
use hal_api::tensor::TensorRef;
use hal_api::trace::OpTrace;
use hal_api::{Executor, HookGate, PinnedScratch};

use crate::config::{DecoderConfig, ModelConfig};
use crate::kv_cache::{KvCacheManager, KvPageTable};
use crate::nn::blocks::{all_reduce, contiguous, gemm_workspace, gemma_rms_norm, linear};
use crate::nn::{
    CacheSlot, Ctx, ForwardBatch, Head, KvCacheInputs, KvMeta, LinearAttnInputs, Model, ParallelSpec, PrefillPlan, stage,
};
use crate::tensor_mem::{DeviceArena, Frame, Staging, Tensor};

/// How a runner is placed: this rank's slice of the parallel layout and the
/// dtype its activations (and therefore its KV cache) are kept in.
#[derive(Clone)]
pub struct RunnerConfig {
    /// Tensor/expert parallel layout this rank runs under.
    pub spec: ParallelSpec,
    /// Activation dtype — also the KV cache's, since the cache append copies
    /// bytes and never casts.
    pub act: DType,
    /// TP-group communicator; required when `spec.tp > 1`.
    pub comm: Option<Arc<dyn Communicator>>,
}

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
struct SampleOutput {
    token: u32,
    logprobs: Option<TokenLogprobs>,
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
    fn check(&self) -> core::result::Result<(), String> {
        if !(self.temperature.is_finite() && self.temperature >= 0.0) {
            return Err(format!("temperature {} must be finite and >= 0", self.temperature));
        }
        if !(self.top_p > 0.0 && self.top_p <= 1.0) {
            return Err(format!("top_p {} must be in (0, 1]", self.top_p));
        }
        Ok(())
    }
}

/// One sequence's share of a step.
#[derive(Clone, Copy)]
pub struct SeqStep<'a> {
    /// The sequence's page table, already reserved for this step: its
    /// `tokens()` counts the new tokens, which are its **trailing** ones.
    pub table: &'a KvPageTable,
    /// Token ids scheduled this step — a prefill chunk, or one decode token.
    /// Their count is the sequence's query rows.
    pub tokens: &'a [u32],
    /// Draw a next token after this step; `None` for a prefill chunk that does
    /// not end the prompt.
    pub sample: Option<SamplingParams>,
}

/// One scheduler step: the sequences it advances, in batch row order.
#[derive(Clone, Copy)]
pub struct StepBatch<'a> {
    /// The sequences, each contributing its new tokens as consecutive rows.
    pub seqs: &'a [SeqStep<'a>],
}

/// What a step produced, one entry per [`StepBatch::seqs`] entry.
#[derive(Debug, Clone, PartialEq)]
pub struct StepOutput {
    /// The sampled token, for sequences that asked for one.
    pub sampled: Vec<Option<u32>>,
    /// Parallel to `sampled`, present only when that sequence requested it.
    pub logprobs: Vec<Option<TokenLogprobs>>,
}

/// Drives the model over scheduler steps on one rank.
///
/// Built once per (model, cache) pair and reused for every step: the executor,
/// the cache binding, the activation arena and the zero source for fresh state
/// all persist. It borrows nothing from the [`KvCacheManager`] — see
/// [`KvBinding`] for why, and for the contract that implies (rebuild the runner
/// together with the manager).
pub struct ModelRunner<'w> {
    ctx: Arc<dyn DeviceContext>,
    /// The stream every launch and cache write of a step is ordered on.
    stream: Arc<dyn Stream>,
    exec: Executor,
    /// A second stream for work a module overlaps with `stream` (the MoE shared
    /// expert); each step forks `exec` onto it, events order the two.
    aux_stream: Arc<dyn Stream>,
    spec: ParallelSpec,
    comm: Option<Arc<dyn Communicator>>,
    act: DType,
    decoder: DecoderConfig,
    model: Model<'w>,
    binding: KvBinding,
    /// The activation arena, sized by the largest step so far. `None` until the
    /// first step — its size is only known from a dry run.
    arena: Option<DeviceArena>,
    /// A zero-filled host-pinned buffer as large as the largest state slab: the
    /// source a fresh sequence's state is cleared from (there is no memset op).
    /// Never written after construction, so it is safe to keep reusing while
    /// earlier copies from it are still in flight. `None` without linear
    /// attention.
    zeros: Option<PinnedScratch>,
    /// Seed of the device draws; see [`Self::set_seed`].
    seed: u64,
    /// Position in the standalone random stream, advanced past its draws.
    rng_offset: u64,
}

impl<'w> ModelRunner<'w> {
    /// A runner for `model` (built from `model_cfg`) over `kv`'s pools, on
    /// `ctx`'s default stream.
    ///
    /// Composes the cache binding (see [`KvBinding::new`] for the wiring checks,
    /// which panic) and the zero source for fresh state. The activation arena
    /// is left to the first step, whose dry run sizes it.
    pub fn new(
        ctx: Arc<dyn DeviceContext>,
        model: Model<'w>,
        model_cfg: &ModelConfig,
        kv: &KvCacheManager,
        cfg: RunnerConfig,
    ) -> Result<Self> {
        if cfg.spec.tp > 1 && cfg.comm.is_none() {
            return Err(invalid("ModelRunner::new", format!("tp={} needs a communicator", cfg.spec.tp)));
        }
        if let Some(comm) = cfg.comm.as_deref().filter(|c| c.world_size() != cfg.spec.tp as i32) {
            let detail = format!("tp={} with a {}-rank communicator", cfg.spec.tp, comm.world_size());
            return Err(invalid("ModelRunner::new", detail));
        }
        let stream = ctx.default_stream().clone();
        let exec = Executor::new(ctx.clone(), stream.clone());
        let aux_stream = ctx.create_stream(stream.priority())?;
        let binding = KvBinding::new(model_cfg, kv, cfg.spec, cfg.act, ctx.device());

        // Every slot's slabs have the same sizes, so slot 0 tells the largest.
        let zeros = match binding.state_slabs(0).map(|(_, bytes)| bytes).max() {
            Some(bytes) => {
                let pin = exec.pinned_scratch(bytes)?;
                let ws = pin.workspace();
                // SAFETY: HostPinned memory is host-addressable (its contract),
                // `ws.size` bytes long, and nothing has been enqueued against it
                // yet.
                unsafe { core::ptr::write_bytes(ws.ptr.base as *mut u8, 0, ws.size) };
                Some(pin)
            }
            None => None,
        };

        Ok(Self {
            ctx,
            stream,
            exec,
            aux_stream,
            spec: cfg.spec,
            comm: cfg.comm,
            act: cfg.act,
            decoder: model_cfg.decoder,
            model,
            binding,
            arena: None,
            zeros,
            seed: 0,
            rng_offset: 0,
        })
    }

    /// Restarts the standalone random stream (seed `0` until set). It is used
    /// only by draws whose [`SamplingParams::rng`] is `None`; the order of
    /// these draws determines their offset. Explicit request RNG is independent
    /// of this state. Repeatability is per backend/algorithm, not CPU/CUDA
    /// equivalence, and still depends on the model producing the same logits.
    pub fn set_seed(&mut self, seed: u64) {
        self.seed = seed;
        self.rng_offset = 0;
    }

    /// Registers a post hook on the runner's executor (see
    /// [`Executor::add_post_hook`]). The sizing dry run vetoes every op before
    /// the post chain, so the hook observes only the real pass of each step.
    pub fn add_post_hook(&mut self, hook: Arc<dyn OpTrace>) -> HookGate {
        self.exec.add_post_hook(hook)
    }

    /// Bytes of the activation arena — the largest step's need so far; `0`
    /// before the first step.
    pub fn arena_bytes(&self) -> usize {
        self.arena.as_ref().map_or(0, DeviceArena::capacity)
    }

    /// Blocks until every launch and cache write enqueued so far has finished.
    /// Pages released after a step may only be `reclaim`ed once this returns.
    pub fn sync(&self) -> Result<()> {
        self.stream.synchronize()
    }

    /// Runs one scheduler step: every sequence of `batch` advances by its new
    /// tokens, and those that asked for one get a sampled token.
    ///
    /// The tables must already be reserved for the step (see the module docs).
    /// A batch the tables cannot describe — empty, a sequence with no new
    /// tokens or more new tokens than it holds, a table short of pages — is
    /// rejected with `InvalidArgument` before anything is enqueued.
    ///
    /// The step is measured first: the forward is walked once with the executor
    /// in sizing mode against a counting arena, and the activation arena is
    /// regrown if that peak exceeds it. Only then is fresh state cleared and the
    /// forward run for real — through the same code, so the two cannot drift.
    ///
    /// Returns once the step has drained from the stream: the host staging the
    /// forward uploads through is released at its end, and sampling will read
    /// the logits back anyway. [`Self::sync`] is still the documented gate for
    /// `reclaim`, so a later asynchronous step keeps the same protocol.
    pub fn execute(&mut self, batch: &StepBatch<'_>) -> Result<StepOutput> {
        self.execute_inner(batch, None)
    }

    /// Runs the decoder on caller-prepared hidden activations while embedding
    /// is under construction. `hidden` is contiguous `[new_tokens, hidden]`
    /// in the configured activation dtype, encoded as native tensor bytes.
    pub fn execute_with_hidden(&mut self, batch: &StepBatch<'_>, hidden: &[u8]) -> Result<StepOutput> {
        self.execute_inner(batch, Some(hidden))
    }

    fn execute_inner(
        &mut self,
        batch: &StepBatch<'_>,
        hidden: Option<&[u8]>,
    ) -> Result<StepOutput> {
        let rows = StepRows::build(batch, &self.binding)?;
        let expected = rows.slots.len() * self.decoder.hidden * self.act.size_bytes();
        if hidden.is_some_and(|h| h.len() != expected) {
            return Err(invalid("ModelRunner::execute_with_hidden", format!("expected {expected} hidden bytes")));
        }

        // 1) Sizing pass: same forward, no launches, placeholder pointers.
        self.exec.set_sizing(true);
        let measured = {
            let align = self.ctx.allocator().preferred_alignment();
            let counting = DeviceArena::counting(self.ctx.device(), align);
            let frame = counting.frame();
            let walked = self.forward(&counting, &frame, &rows, hidden);
            drop(frame);
            walked.map(|_| (counting.high_water(), counting.pinned_high_water()))
        };
        self.exec.set_sizing(false);
        let (bytes, pinned) = measured?;

        // Regrow only when this step needs more than any before it, in either
        // region. Every earlier step has synchronized (see below), so the old
        // arena is idle and is dropped before the new one is taken, keeping the
        // peak at one arena.
        if self.arena.as_ref().is_none_or(|a| a.capacity() < bytes || a.pinned_capacity() < pinned) {
            let (bytes, pinned) = match &self.arena {
                Some(a) => (bytes.max(a.capacity()), pinned.max(a.pinned_capacity())),
                None => (bytes, pinned),
            };
            self.arena = None;
            self.arena = Some(DeviceArena::with_pinned(self.ctx.clone(), bytes, pinned)?);
        }

        // The frame's pinned staging is rewound when it drops, so the stream
        // is synchronized before that, on the error path as well.
        let arena = self.arena.take().expect("sized above");
        let ran = {
            let frame = arena.frame();
            let result = self
                .clear_fresh_state(batch)
                .and_then(|()| self.forward(&arena, &frame, &rows, hidden));
            let synced = self.stream.synchronize().map_err(|e| KernelError::DeviceLost {
                device: self.ctx.device(),
                detail: format!("step synchronization failed: {e}"),
            });
            synced.and(result)
        };
        self.arena = Some(arena);

        // One drawn token per sampling sequence, in batch order.
        let mut drawn = ran?.into_iter();
        let (sampled, logprobs) = batch
            .seqs
            .iter()
            .map(|s| match s.sample.and_then(|_| drawn.next()) {
                Some(out) => (Some(out.token), out.logprobs),
                None => (None, None),
            })
            .unzip();
        // Move the next step's draws past this one's random numbers. The
        // stride is FlashInfer's conservative `rows * 32` convention: it covers
        // the draws' rejection rounds, so consecutive steps never share numbers.
        let draws = rows
            .params
            .iter()
            .filter(|p| !p.is_greedy() && p.rng.is_none())
            .count() as u64;
        self.rng_offset = self.rng_offset.wrapping_add(draws * 32);
        Ok(StepOutput { sampled, logprobs })
    }

    /// Zeroes every state slab of each sequence that starts fresh this step —
    /// one whose new tokens are all it holds. No-op without linear attention.
    ///
    /// There is no memset op, so each slab is a host-to-device copy from the
    /// pinned zero buffer; `zeros` is never written again, so the copies may
    /// all be in flight at once.
    fn clear_fresh_state(&self, batch: &StepBatch<'_>) -> Result<()> {
        let (Some(pool), Some(zeros)) = (self.binding.state_pool(), self.zeros.as_ref()) else {
            return Ok(());
        };
        let src = zeros.workspace().ptr;
        for s in batch.seqs.iter().filter(|s| s.table.tokens() == s.tokens.len()) {
            let slot = s.table.pages(pool)[0];
            for (dst, bytes) in self.binding.state_slabs(slot) {
                self.stream.copy_h2d(dst, src, bytes)?;
            }
        }
        Ok(())
    }

    /// One forward over `rows`, against `frame`. The single description of a
    /// step's device work: run once in sizing mode and once for real.
    ///
    /// Everything the forward allocates — the staged metadata, the plan's
    /// workspace, the activations, the logits — comes from `frame`, so the
    /// sizing pass counts it. The real pass returns only once the stream has
    /// drained, with one drawn token per row of `rows.sample_rows` (zeros in
    /// sizing, which reads nothing back).
    fn forward(
        &self,
        arena: &DeviceArena,
        frame: &Frame<'_>,
        rows: &StepRows<'_>,
        input: Option<&[u8]>,
    ) -> Result<Vec<SampleOutput>> {
        let exec = &self.exec;
        // A fork per step, so it carries every hook registered so far.
        let aux = exec.fork(self.aux_stream.clone());
        let cx = Ctx {
            exec,
            aux: Some(&aux),
            spec: self.spec,
            comm: self.comm.as_deref(),
            capabilities: self.ctx.capabilities(),
        };
        let b = &self.binding;
        let head = self.model.head();
        if head.is_none() && !rows.sample_rows.is_empty() {
            return Err(invalid("ModelRunner::execute", "sampling needs a model with an lm_head".into()));
        }

        let (positions, _pos_pin) = stage(frame, exec, DType::I32, &rows.positions)?;
        let kvm = KvMeta::from_tables(frame, exec, &rows.tables, b.append_pool(), b.page_size())?;
        let plan = PrefillPlan::new(
            frame,
            exec,
            &self.decoder,
            self.spec,
            &kvm.ragged(),
            kvm.total_rows(),
        )?;
        let kv = KvCacheInputs { slots: &rows.slots, layers: b.attn_layers() };
        let mut fb = ForwardBatch::new(positions.as_ref(), kvm, plan).with_kv(kv);

        // The state slots' device copy and its staging, kept alive to the end
        // of the forward like `_pos_pin`.
        let state = rows
            .state_slots
            .as_deref()
            .map(|host| stage(frame, exec, DType::I32, host))
            .transpose()?;
        if let (Some(host), Some((dev, _))) = (rows.state_slots.as_deref(), &state) {
            fb = fb.with_linear(LinearAttnInputs {
                slots_host: host,
                slots: dev.ptr(),
                pool_size: b.pool_size(),
                layers: b.linear_layers(),
            });
        }

        // The stack's input: the embedded tokens, or prepared activations, or
        // (a bare stack) a defined zero input. Never uninitialized memory.
        let (tokens, width) = (rows.slots.len(), self.decoder.hidden);
        let mut hidden = frame.tensor(self.act, &[tokens, width]);
        let bytes = tokens * width * self.act.size_bytes();
        let mut _hidden_pin = None;
        let hidden = match (input, head) {
            // Under TP each rank holds a vocab slice: rows it lacks stay zero,
            // and the sum across ranks fills them in exactly.
            (None, Some(head)) if self.spec.tp > 1 => {
                _hidden_pin = Some(upload(frame, exec, &mut hidden, bytes, None)?);
                self.embed(&hidden, head, &rows.token_ids)?;
                all_reduce(exec, self.tp_comm()?, hidden)?
            }
            (None, Some(head)) => {
                self.embed(&hidden, head, &rows.token_ids)?;
                hidden
            }
            _ => {
                _hidden_pin = Some(upload(frame, exec, &mut hidden, bytes, input)?);
                hidden
            }
        };
        let ran = fb
            .with_inputs(&cx, |inputs| self.model.forward(hidden, arena, &cx, inputs))
            .and_then(|out| match head {
                Some(head) if !rows.sample_rows.is_empty() => {
                    self.sample(frame, &cx, &out, head, &rows.sample_rows, &rows.params)
                }
                _ => Ok(Vec::new()),
            });

        // The enclosing frame retains staging even if any helper above fails.
        // execute_inner finishes it before exposing a result or reusing KV.
        ran
    }

    /// Gathers each token's embedding row into `hidden` (`[tokens, hidden]`),
    /// one device-to-device row copy per token.
    ///
    /// Under TP the table is this rank's vocab slice `[rank·V/tp, (rank+1)·V/tp)`:
    /// only ids inside it are copied, and the caller zeroes `hidden` beforehand
    /// and sums it across the group afterwards.
    fn embed(&self, hidden: &Tensor<'_>, head: &Head<'_>, ids: &[u32]) -> Result<()> {
        const OP: &str = "ModelRunner::embed";
        let d = &head.embed.desc;
        let (local, width) = (d.shape.dims[0], d.shape.dims[1]);
        if d.dtype != self.act || width != self.decoder.hidden {
            return Err(invalid(OP, format!("embedding {:?} [{local}, {width}] does not match {:?} hidden {}", d.dtype, self.act, self.decoder.hidden)));
        }
        let (vocab, first) = match self.spec.tp {
            0 | 1 => (local, 0),
            tp => (local * tp as usize, self.tp_comm()?.rank() as usize * local),
        };
        let row = width * self.act.size_bytes();
        for (t, &id) in ids.iter().enumerate() {
            let id = id as usize;
            if id >= vocab {
                return Err(invalid(OP, format!("token id {id} is outside the {vocab}-entry vocabulary")));
            }
            if !(first..first + local).contains(&id) {
                continue;
            }
            let (mut dst, mut src) = (hidden.ptr(), head.embed.ptr);
            dst.byte_offset += t * row;
            src.byte_offset += (id - first) * row;
            self.exec.copy_d2d(dst, src, row)?;
        }
        Ok(())
    }

    /// Final norm and `lm_head` over the `rows` of `h` that sample. Only those
    /// rows are projected: the logits are `[rows, vocab]`, never
    /// `[tokens, vocab]`.
    ///
    /// Under TP each rank projects its vocab slice to `[rows, V/tp]`; the slices
    /// are gathered rank-major into `[tp, rows, V/tp]` (each rank writes its own
    /// slot of a zeroed buffer, then a sum), so every rank draws the same token.
    fn head_logits<'f>(
        &self,
        frame: &'f Frame<'_>,
        cx: &Ctx<'_>,
        h: &Tensor<'_>,
        head: &Head<'_>,
        rows: &[usize],
    ) -> Result<HeadLogits<'f>> {
        let exec = &self.exec;
        let x = gemma_rms_norm(exec, frame, h, head.norm, head.eps)?;
        let row = x.desc().shape.dims[1] * x.desc().dtype.size_bytes();
        let g = frame.tensor(x.desc().dtype, &[rows.len(), x.desc().shape.dims[1]]);
        for (i, &r) in rows.iter().enumerate() {
            let (mut dst, mut src) = (g.ptr(), x.ptr());
            dst.byte_offset += i * row;
            src.byte_offset += r * row;
            exec.copy_d2d(dst, src, row)?;
        }
        let head_ws = gemm_workspace(exec, frame);
        let mut logits = linear(exec, frame, head_ws, g.as_ref(), head.lm_head, cx.capabilities)?;
        let (dtype, local) = (logits.desc().dtype, logits.desc().shape.dims[1]);
        let shard = rows.len() * local * dtype.size_bytes();
        let mut zeros = None;
        if self.spec.tp > 1 {
            let tp = self.spec.tp as usize;
            let mut all = frame.tensor(dtype, &[tp, rows.len(), local]);
            zeros = Some(upload(frame, exec, &mut all, tp * shard, None)?);
            let mut dst = all.ptr();
            dst.byte_offset += self.tp_comm()?.rank() as usize * shard;
            exec.copy_d2d(dst, logits.ptr(), shard)?;
            logits = all_reduce(exec, self.tp_comm()?, all)?;
        }
        Ok(HeadLogits { tensor: logits, local, _zeros: zeros })
    }

    /// The head logits as row-major `[rows, vocab]` F32 on the device, the
    /// layout the sampling kernels read. The TP gather is `[tp, rows, local]`,
    /// so each rank's slice is interleaved back into its row first.
    fn f32_logits<'f>(&self, frame: &'f Frame<'_>, logits: &HeadLogits<'_>, rows: usize) -> Result<Tensor<'f>> {
        let exec = &self.exec;
        let tp = self.spec.tp.max(1) as usize;
        let (local, vocab) = (logits.local, tp * logits.local);
        let repacked;
        let src = if tp > 1 {
            let view = logits.tensor.as_ref().as_strided(&[rows, tp, local], &[local as isize, (rows * local) as isize, 1]);
            repacked = contiguous(exec, frame, view)?;
            // The `[rows, tp, local]` bytes are `[rows, vocab]` row-major.
            let mut flat = repacked.as_ref();
            flat.desc.shape = Shape { rank: 2, dims: [rows, vocab, 0, 0, 0, 0, 0, 0] };
            flat
        } else {
            logits.tensor.as_ref()
        };
        let mut wide = frame.tensor(DType::F32, &[rows, vocab]);
        exec.cast(wide.as_mut(), src)?;
        Ok(wide)
    }

    /// One token per row of `rows` as `params` (parallel to `rows`) says.
    ///
    /// The logits are widened to F32 on the device. Rows drawn at a temperature
    /// get a tempered softmax and the backend's sampling kernel ([`Draw`]);
    /// greedy rows take one top-k = 1 draw over the logits ([`Greedy`]), which
    /// picks among tied maxima at random. The logits are copied to the host
    /// only for rows that ask for logprobs.
    fn sample(
        &self,
        frame: &Frame<'_>,
        cx: &Ctx<'_>,
        h: &Tensor<'_>,
        head: &Head<'_>,
        rows: &[usize],
        params: &[SamplingParams],
    ) -> Result<Vec<SampleOutput>> {
        let exec = &self.exec;
        let has = |g| cx.capabilities.op_groups.contains(&g);
        if !has(OpGroup::Sampling) || !has(OpGroup::Transform) {
            return Err(KernelError::UnsupportedConfig {
                op: "ModelRunner::sample",
                detail: "sampling needs a backend with the Sampling and Transform op groups".into(),
            });
        }
        let logits = self.head_logits(frame, cx, h, head, rows)?;
        let tp = self.spec.tp.max(1) as usize;
        let vocab = tp * logits.local;
        let wide = self.f32_logits(frame, &logits, rows.len())?;
        let picks: Vec<usize> = (0..rows.len()).filter(|&r| !params[r].is_greedy()).collect();
        let greedy_rows: Vec<usize> = (0..rows.len()).filter(|&r| params[r].is_greedy()).collect();
        // The device operands of both draws, allocated before the sizing
        // return so the dry run counts them.
        let mut greedy = (!greedy_rows.is_empty())
            .then(|| Greedy::new(frame, exec, &greedy_rows, rows.len(), vocab))
            .transpose()?;
        let draw = (!picks.is_empty()).then(|| Draw::new(frame, exec, &picks, params, vocab)).transpose()?;
        // Only rows asking for logprobs need the logits on the host.
        let dtype = logits.tensor.desc().dtype;
        let bytes = tp * rows.len() * logits.local * dtype.size_bytes();
        let pin = params.iter().any(|p| p.logprobs.is_some()).then(|| frame.pinned_scratch(bytes));
        if let Some(pin) = &pin {
            exec.copy_d2h(pin.workspace(), logits.tensor.ptr(), bytes)?;
        }
        if let Some(greedy) = &mut greedy {
            greedy.launch(exec, wide.as_ref(), self.seed, self.rng_offset)?;
        }
        // Every copy and draw is enqueued on one stream, so the synchronize
        // inside `run` completes them all. Under sizing nothing was enqueued
        // and every host read below comes back `None`.
        let mut tokens = vec![0u32; rows.len()];
        match draw {
            Some(draw) => {
                if let Some(ids) = draw.run(exec, wide.as_ref(), self.seed, self.rng_offset)? {
                    for (&r, id) in picks.iter().zip(ids) {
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
        let logprobs = match &pin {
            Some(pin) => exec.read_pinned(pin.workspace(), |host| {
                host_logprobs(host, dtype, tp, logits.local, params, &tokens)
            })?,
            None => None,
        }
        .unwrap_or_else(|| vec![None; rows.len()]);
        Ok(tokens.into_iter().zip(logprobs).map(|(token, logprobs)| SampleOutput { token, logprobs }).collect())
    }

    /// The TP group's communicator; `new` guarantees one when `tp > 1`.
    fn tp_comm(&self) -> Result<&dyn Communicator> {
        self.comm.as_deref().ok_or_else(|| invalid("ModelRunner", format!("tp={} without a communicator", self.spec.tp)))
    }
}

/// The sampled rows' head logits as the projection produced them.
struct HeadLogits<'f> {
    /// `[rows, local]`, or `[tp, rows, local]` after the TP gather.
    tensor: Tensor<'f>,
    /// This rank's vocabulary width.
    local: usize,
    /// The zero-filled gather buffer's staging, kept until the stream drains.
    _zeros: Option<Staging<'f>>,
}

/// Seeds `t`'s leading `bytes` from `data` (zeros when `None`) through a pinned
/// buffer, returned so the caller keeps it in scope. The frame reuses its bytes
/// once it drops, so the stream must be synchronized before then.
fn upload<'f>(
    frame: &'f Frame<'_>,
    exec: &Executor,
    t: &mut Tensor<'_>,
    bytes: usize,
    data: Option<&[u8]>,
) -> Result<Staging<'f>> {
    let pin = frame.pinned_scratch(bytes);
    upload_to(exec, &pin, t, bytes, data)?;
    Ok(pin)
}

/// [`upload`] through an already-reserved `pin` of exactly `bytes`.
fn upload_to(
    exec: &Executor,
    pin: &Staging<'_>,
    t: &mut Tensor<'_>,
    bytes: usize,
    data: Option<&[u8]>,
) -> Result<()> {
    exec.stage_h2d(t.as_mut(), pin.workspace(), |host| {
        match data {
            Some(data) => host[..bytes].copy_from_slice(&data[..bytes]),
            None => host[..bytes].fill(0),
        }
        Ok(())
    })
}

/// A step's per-row host metadata, derived from the page tables once and read
/// by both passes.
struct StepRows<'a> {
    /// Each sequence's table and its new-token count, for [`KvMeta::from_tables`].
    tables: Vec<(&'a KvPageTable, usize)>,
    /// `[tokens]` cache slot of each new token, in batch row order.
    slots: Vec<CacheSlot>,
    /// `[tokens]` absolute position of each new token, in batch row order.
    positions: Vec<i32>,
    /// `[sequences]` state slot of each sequence; `None` without linear attention.
    state_slots: Option<Vec<i32>>,
    /// `[tokens]` token id of each new token, in batch row order.
    token_ids: Vec<u32>,
    /// Batch row of the last new token of each sequence that samples, in batch
    /// order — the rows the LM head projects.
    sample_rows: Vec<usize>,
    /// How each of `sample_rows` draws, parallel to it.
    params: Vec<SamplingParams>,
}

impl<'a> StepRows<'a> {
    /// Validate `batch` against the binding's pools and lay out its rows.
    ///
    /// A sequence's new tokens are its trailing ones, so token `pos` of
    /// `tokens - new .. tokens` lands in append page `pos / page_size` of its
    /// table at row `pos % page_size`, and RoPE sees `pos` itself.
    fn build(batch: &StepBatch<'a>, binding: &KvBinding) -> Result<Self> {
        const OP: &str = "ModelRunner::execute";
        if batch.seqs.is_empty() {
            return Err(invalid(OP, "empty batch".into()));
        }
        let (pool, ps) = (binding.append_pool(), binding.page_size() as usize);
        let total = batch.seqs.iter().map(|s| s.tokens.len()).sum();
        let mut rows = Self {
            tables: Vec::with_capacity(batch.seqs.len()),
            slots: Vec::with_capacity(total),
            positions: Vec::with_capacity(total),
            state_slots: binding.state_pool().map(|_| Vec::with_capacity(batch.seqs.len())),
            token_ids: Vec::with_capacity(total),
            sample_rows: Vec::new(),
            params: Vec::new(),
        };
        for (i, s) in batch.seqs.iter().enumerate() {
            let (held, new) = (s.table.tokens(), s.tokens.len());
            if new == 0 || new > held {
                return Err(invalid(OP, format!("sequence {i}: {new} new tokens of {held} held (need 1..=held)")));
            }
            let pages = s.table.pages(pool);
            if pages.len() < held.div_ceil(ps) {
                return Err(invalid(OP, format!("sequence {i}: {} pages cannot hold {held} tokens", pages.len())));
            }
            for pos in held - new..held {
                rows.slots.push(CacheSlot { page: pages[pos / ps], slot: (pos % ps) as u32 });
                rows.positions.push(pos as i32);
            }
            rows.token_ids.extend_from_slice(s.tokens);
            if let Some(p) = s.sample {
                p.check().map_err(|e| invalid(OP, format!("sequence {i}: {e}")))?;
                rows.sample_rows.push(rows.slots.len() - 1);
                rows.params.push(p);
            }
            if let (Some(state_pool), Some(state)) = (binding.state_pool(), rows.state_slots.as_mut()) {
                let &[slot, ..] = s.table.pages(state_pool) else {
                    return Err(invalid(OP, format!("sequence {i}: no state slot reserved")));
                };
                state.push(slot as i32);
            }
            rows.tables.push((s.table, new));
        }
        Ok(rows)
    }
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
fn draw_op(cuts: (bool, bool)) -> SamplingOp {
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

/// Device operands for one step's tempered draws: a softmax at each row's
/// temperature over the step's `[rows, vocab]` F32 logits, then one filtered
/// categorical draw for each row that asks for one.
struct Draw<'f> {
    /// Logits rows that draw, in output order.
    rows: Vec<usize>,
    /// `[rows, vocab]` tempered probabilities (greedy rows are softmaxed at
    /// temperature 1 and ignored).
    probs: Tensor<'f>,
    /// `[draws]` I32 drawn ids.
    tokens: Tensor<'f>,
    /// `[draws]` Bool sampling status.
    valid: Tensor<'f>,
    /// Kernel scratch, sized for both launches (they run in stream order).
    ws: Tensor<'f>,
    ws_bytes: usize,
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

impl<'f> Draw<'f> {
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
            let op = draw_op(cuts(&[k], &[p], vocab));
            ws_bytes = ws_bytes.max(exec.sampling_workspace_size(op, 1, vocab)?);
        }
        let mut pins = Vec::new();
        let temperature = Knob::new(frame, exec, DType::F32, &ts, &mut pins)?;
        Ok(Self {
            rows: rows.to_vec(),
            probs: frame.tensor(DType::F32, &[total, vocab]),
            tokens: frame.tensor(DType::I32, &[m]),
            valid: frame.tensor(DType::Bool, &[m]),
            ws: frame.tensor(DType::U8, &[ws_bytes.max(1)]),
            ws_bytes,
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
            exec.sample(
                SamplingArgs {
                    out,
                    valid: status,
                    input,
                    source: SamplingInput::Probs,
                    filter: filter(params, vocab),
                    indices: None,
                    rng: SamplingRng {
                        seed: SamplingParam::Scalar(seed),
                        offset: SamplingParam::Scalar(offset),
                    },
                    deterministic: true,
                },
                scratch(),
            )?;
        }
        exec.copy_d2h(id_pin.workspace(), tokens.ptr(), m * 4)?;
        exec.copy_d2h(ok_pin.workspace(), valid.ptr(), m)?;
        exec.synchronize()?;
        checked_ids(exec, &id_pin, &ok_pin, vocab)
    }
}

/// Device operands for one step's greedy rows: a single top-k = 1 draw over
/// the F32 logits, the rows picked by index. Top-k keeps every tie at the
/// maximum, so rows with tied maxima draw among them.
struct Greedy<'f> {
    /// `[draws]` I32 logits-row index of each greedy row.
    rows: Tensor<'f>,
    /// `[draws]` I32 drawn ids.
    tokens: Tensor<'f>,
    /// `[draws]` Bool sampling status.
    valid: Tensor<'f>,
    ws: Tensor<'f>,
    ws_bytes: usize,
    vocab: usize,
    /// Staging for `rows`, alive until the step synchronizes.
    _rows_pin: Staging<'f>,
    id_pin: Staging<'f>,
    ok_pin: Staging<'f>,
}

impl<'f> Greedy<'f> {
    /// Operands for drawing `rows` (indices into `total` logits rows).
    fn new(frame: &'f Frame<'_>, exec: &Executor, rows: &[usize], total: usize, vocab: usize) -> Result<Self> {
        let m = rows.len();
        let ws_bytes = exec.sampling_workspace_size(SamplingOp::TopKTopPSamplingFromLogits, total, vocab)?;
        let index: Vec<i32> = rows.iter().map(|&r| r as i32).collect();
        let (rows, rows_pin) = stage(frame, exec, DType::I32, &index)?;
        Ok(Self {
            rows,
            tokens: frame.tensor(DType::I32, &[m]),
            valid: frame.tensor(DType::Bool, &[m]),
            ws: frame.tensor(DType::U8, &[ws_bytes.max(1)]),
            ws_bytes,
            vocab,
            _rows_pin: rows_pin,
            id_pin: frame.pinned_scratch(m * 4),
            ok_pin: frame.pinned_scratch(m),
        })
    }

    /// Enqueue the draw over `logits` (`[total, vocab]` F32) and the readback
    /// of its ids; [`Greedy::ids`] reads them after the stream synchronizes.
    fn launch(&mut self, exec: &Executor, logits: TensorRef<'_>, seed: u64, offset: u64) -> Result<()> {
        let m = self.tokens.desc().shape.dims[0];
        exec.sample(
            SamplingArgs {
                out: self.tokens.as_mut(),
                valid: self.valid.as_mut(),
                input: logits,
                source: SamplingInput::Logits,
                filter: SamplingFilter::TopKTopP {
                    top_k: SamplingParam::Scalar(1),
                    top_p: SamplingParam::Scalar(1.0),
                    order: FilterApplyOrder::TopKFirst,
                },
                indices: Some(self.rows.as_ref()),
                rng: SamplingRng { seed: SamplingParam::Scalar(seed), offset: SamplingParam::Scalar(offset) },
                deterministic: true,
            },
            Workspace { ptr: self.ws.ptr(), size: self.ws_bytes, lifetime: PhantomData },
        )?;
        exec.copy_d2h(self.id_pin.workspace(), self.tokens.ptr(), m * 4)?;
        exec.copy_d2h(self.ok_pin.workspace(), self.valid.ptr(), m)
    }

    /// The drawn ids (`None` under a sizing dry run); the stream must have
    /// synchronized since [`Greedy::launch`].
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
    const OP: &str = "ModelRunner::sample";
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
                        Err(invalid(OP, format!("draw {i}: backend returned id {id} (valid={ok})")))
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
    const OP: &str = "ModelRunner::logprobs";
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

/// Logprobs of the rows that ask for them, from the head logits in `host`.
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
            other => return Err(invalid("ModelRunner::sample", format!("logits in {other:?}"))),
        })
    }
}

fn invalid(op: &'static str, detail: String) -> KernelError {
    KernelError::InvalidArgument { op, detail }
}

#[cfg(test)]
mod tests {
    use super::{
        Draw, SamplingOp, SamplingParams, SequenceRng, cuts, draw_op, knobs, token_logprobs,
    };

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
        let op = |ks: &[i32], ps: &[f32]| draw_op(cuts(ks, ps, 100));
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
            let draw = Draw::new(&frame, &exec, &rows, params, logits.len()).unwrap();
            draw.run(&exec, input.as_ref(), 999, 123).unwrap().unwrap()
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
}
