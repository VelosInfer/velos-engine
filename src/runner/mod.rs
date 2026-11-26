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
//! Activations come from one runner-owned [`DeviceArena`], sized once when the
//! runner is built: the very same forward (the executor's sizing mode) is walked
//! over the largest steps [`StepLimits`] allow, eager and (with graphs) in graph
//! mode, and the arena takes the largest need ([`sizing`]). It is never regrown; a
//! step beyond the limits is refused. The KV cache is the manager's; the runner
//! holds only the operands composed from it ([`KvBinding`]).
//!
//! # Embedding and sampling
//!
//! The runner embeds the step's token ids (a row gather from the model's
//! embedding table, [`ModelRunner::embed_input`]), runs the layer stack, then
//! hands its output to the post-processing: final norm, `lm_head` and the choice of
//! one token per sequence that asked for a sample ([`post_process`]).

mod graph;
mod kv_binding;
mod post_process;
mod sizing;
mod step_meta;

pub use graph::GraphConfig;
pub use kv_binding::KvBinding;
pub use post_process::{SamplingParams, SequenceRng, TokenLogprobs};
use post_process::SampleOutput;
use step_meta::{StepLayout, StepMeta, StepViews};

use std::sync::Arc;

use hal_api::backend::DeviceContext;
use hal_api::dtype::DType;
use hal_api::error::{KernelError, Result};
use hal_api::ops::collective::Communicator;
use hal_api::stream::Stream;
use hal_api::trace::OpTrace;
use hal_api::{Executor, HookGate, PinnedScratch};

use crate::config::{DecoderConfig, ModelConfig};
use crate::kv_cache::{KvCacheManager, KvPageTable};
use crate::nn::blocks::all_reduce;
use crate::nn::{
    CacheSlot, Ctx, ForwardBatch, KvCacheInputs, KvMeta, LinearAttnInputs, Model, ParallelSpec, PrefillPlan, stage,
};
use crate::tensor_mem::{DeviceArena, Frame, Tensor};

/// The largest step a runner will be asked to run: the activation arena is sized
/// for it once, when the runner is built, and a step beyond it is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepLimits {
    /// New tokens in one step, over all its sequences.
    pub max_tokens: usize,
    /// Sequences in one step.
    pub max_seqs: usize,
    /// The longest sequence, in tokens held once the step has run.
    pub max_context: usize,
}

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
    /// The largest step; the activation arena is sized for it up front.
    pub limits: StepLimits,
    /// Replay recorded CUDA graphs for decode steps, or `None` to run every step
    /// eagerly. This is the only switch between the two modes; see
    /// [`GraphConfig`] and the `graph` module docs for what a graph step is.
    pub graph: Option<GraphConfig>,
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

/// Why a step failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StepError {
    message: String,
    device_lost: bool,
}

impl StepError {
    pub fn new(message: impl Into<String>) -> Self {
        Self { message: message.into(), device_lost: false }
    }

    /// The device could not be shown to have finished the step: whatever the step
    /// may still have been reading or writing must be treated as in use for good.
    pub fn device_lost(&self) -> bool {
        self.device_lost
    }
}

impl core::fmt::Display for StepError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for StepError {}

impl From<KernelError> for StepError {
    fn from(e: KernelError) -> Self {
        Self { device_lost: matches!(e, KernelError::DeviceLost { .. }), message: e.to_string() }
    }
}

/// What drives a model one step at a time: the interface a scheduler runs against.
/// [`ModelRunner`] implements it; wrappers (the tensor-parallel agreement, test
/// doubles) implement it by delegating or by pretending.
///
/// A step returns once it has drained: its output is final and the cache it read
/// and wrote is idle.
pub trait StepRunner {
    fn execute(&mut self, batch: &StepBatch<'_>) -> core::result::Result<StepOutput, StepError>;
}

impl StepRunner for ModelRunner<'_> {
    fn execute(&mut self, batch: &StepBatch<'_>) -> core::result::Result<StepOutput, StepError> {
        ModelRunner::execute(self, batch).map_err(StepError::from)
    }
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
    /// The activation arena, sized once for `limits` when the runner is built (see
    /// [`sizing`]) and never regrown: a step beyond the limits is refused. `None`
    /// only while the runner is being built.
    arena: Option<DeviceArena>,
    /// The largest step this runner accepts.
    limits: StepLimits,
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
    /// Recorded decode graphs; `None` when [`RunnerConfig::graph`] is.
    graphs: Option<graph::Graphs>,
}

impl<'w> ModelRunner<'w> {
    /// A runner for `model` (built from `model_cfg`) over `kv`'s pools, on
    /// `ctx`'s default stream.
    ///
    /// Composes the cache binding (see [`KvBinding::new`] for the wiring checks,
    /// which panic) and the zero source for fresh state, then sizes and allocates
    /// the activation arena for `cfg.limits` (see [`sizing`]).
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

        // Graphs record a single rank's step; under tensor parallelism the ranks'
        // recordings would have to be coordinated, so those steps stay eager.
        let graphs = cfg.graph.filter(|_| cfg.spec.tp <= 1).map(|g| graph::Graphs::new(g, binding.page_size() as usize));
        let mut runner = Self {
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
            limits: cfg.limits,
            zeros,
            seed: 0,
            rng_offset: 0,
            graphs,
        };
        runner.size_arena(kv)?;
        Ok(runner)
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

    /// Device bytes of the activation arena, sized for [`StepLimits`] when the
    /// runner was built.
    pub fn arena_bytes(&self) -> usize {
        self.arena.as_ref().map_or(0, DeviceArena::capacity)
    }

    /// Device and pinned bytes of the decode graphs' fixed buffers (nothing before
    /// they are recorded, nothing without graphs).
    pub fn graph_buffer_bytes(&self) -> (usize, usize) {
        self.graphs.as_ref().map_or((0, 0), graph::Graphs::buffer_bytes)
    }

    /// Pinned host bytes of the activation arena.
    pub fn arena_pinned_bytes(&self) -> usize {
        self.arena.as_ref().map_or(0, DeviceArena::pinned_capacity)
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
    /// A step beyond [`StepLimits`] is rejected with `InvalidArgument`: the
    /// activation arena was sized for the limits when the runner was built, and
    /// nothing is measured per step. Fresh state is cleared, then the forward runs.
    ///
    /// Returns once the step has drained from the stream: the host staging the
    /// forward uploads through is released at its end, and sampling will read
    /// the logits back anyway. [`Self::sync`] is still the documented gate for
    /// `reclaim`, so a later asynchronous step keeps the same protocol.
    pub fn execute(&mut self, batch: &StepBatch<'_>) -> Result<StepOutput> {
        // Short sequences (decode rows, short chunks) go ahead of long ones, so an
        // attention backend can run the two groups as two contiguous launches. The
        // sort is stable and internal: the output is in the caller's order.
        let mut order: Vec<usize> = (0..batch.seqs.len()).collect();
        order.sort_by_key(|&i| batch.seqs[i].tokens.len());
        if order.iter().enumerate().all(|(at, &i)| at == i) {
            return self.execute_inner(batch);
        }
        let sorted: Vec<SeqStep<'_>> = order.iter().map(|&i| batch.seqs[i]).collect();
        let out = self.execute_inner(&StepBatch { seqs: &sorted })?;
        let mut sampled = vec![None; order.len()];
        let mut logprobs = vec![None; order.len()];
        for ((&at, token), lp) in order.iter().zip(out.sampled).zip(out.logprobs) {
            sampled[at] = token;
            logprobs[at] = lp;
        }
        Ok(StepOutput { sampled, logprobs })
    }

    fn execute_inner(&mut self, batch: &StepBatch<'_>) -> Result<StepOutput> {
        let rows = StepRows::build(batch, &self.binding)?;
        self.check_limits(batch)?;
        self.check_tokens(&rows)?;

        // A pure decode step replays a recorded graph when graphs are on; any
        // other step, or a graph that cannot be recorded, runs eagerly. Both
        // produce the same `SampleOutput`s from the same forward code.
        let graphed = match self.graph_bucket(&rows) {
            Some(bucket) if self.ensure_graph(bucket).is_ok() => Some(self.run_graph(bucket, &rows)),
            _ => None,
        };
        let ran = match graphed {
            Some(ran) => ran,
            None => self.run_eager(batch, &rows),
        };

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
        let standalone = rows
            .params
            .iter()
            .filter(|p| !p.is_greedy() && p.rng.is_none())
            .count() as u64;
        self.rng_offset = self.rng_offset.wrapping_add(standalone * 32);
        Ok(StepOutput { sampled, logprobs })
    }

    /// The eager step: run the forward in the arena, which was sized for the
    /// largest step allowed, and wait for the stream to drain.
    fn run_eager(&mut self, batch: &StepBatch<'_>, rows: &StepRows<'_>) -> Result<Vec<SampleOutput>> {
        // The frame's pinned staging is rewound when it drops, so the stream
        // is synchronized before that, on the error path as well.
        let arena = self.arena.take().expect("sized when the runner was built");
        let ran = {
            let frame = arena.frame();
            let result = self
                .clear_fresh_state(batch)
                .and_then(|()| self.eager_step(&arena, &frame, rows));
            let synced = self.stream.synchronize().map_err(|e| KernelError::DeviceLost {
                device: self.ctx.device(),
                detail: format!("step synchronization failed: {e}"),
            });
            synced.and(result)
        };
        self.arena = Some(arena);
        ran
    }

    /// Refuses a step beyond [`StepLimits`]: the arena would not hold it.
    fn check_limits(&self, batch: &StepBatch<'_>) -> Result<()> {
        let l = self.limits;
        let tokens: usize = batch.seqs.iter().map(|s| s.tokens.len()).sum();
        let longest = batch.seqs.iter().map(|s| s.table.tokens()).max().unwrap_or(0);
        if batch.seqs.len() > l.max_seqs || tokens > l.max_tokens || longest > l.max_context {
            return Err(invalid(
                "ModelRunner::execute",
                format!(
                    "step of {} sequences, {tokens} tokens, longest context {longest} exceeds the limits ({} sequences, {} tokens, context {})",
                    batch.seqs.len(),
                    l.max_seqs,
                    l.max_tokens,
                    l.max_context
                ),
            ));
        }
        Ok(())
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

    /// One eager step over `rows`, against `frame`: the step's metadata, the layer
    /// stack, and the tokens picked from its output. The single description of an
    /// eager step's device work: walked in sizing mode, over synthetic steps, to
    /// size the arena ([`sizing`]), and run for real at every eager step. A graph
    /// step's counterpart is `replay_step`.
    ///
    /// Everything the step allocates — the staged metadata, the plan's
    /// workspace, the activations, the logits — comes from `frame`, so the
    /// sizing walk counts it. The real pass returns only once the stream has
    /// drained, with one drawn token per row of `rows.sample_rows` (zeros in
    /// sizing, which reads nothing back).
    ///
    /// The step's metadata is staged as one packed buffer ([`StepMeta`]), and the
    /// device work reads it through [`StepViews`]; a graph step runs the same
    /// [`embed_input`](Self::embed_input) and layer stack over a buffer that keeps
    /// its address.
    fn eager_step(
        &self,
        arena: &DeviceArena,
        frame: &Frame<'_>,
        rows: &StepRows<'_>,
    ) -> Result<Vec<SampleOutput>> {
        let exec = &self.exec;
        let aux = self.step_aux();
        let cx = self.step_ctx(&aux);
        let b = &self.binding;

        let ps = b.page_size() as usize;
        let pages = rows.tables.iter().map(|(t, _)| t.tokens().div_ceil(ps)).sum();
        let layout = StepLayout { rows: rows.token_ids.len(), seqs: rows.tables.len(), pages, state: rows.state_slots.is_some() };
        let meta = StepMeta::build(layout, rows, ps, None)?;
        let (staged, _meta_pin) = stage(frame, exec, DType::I32, meta.ints())?;
        let views = meta.views(staged.ptr(), self.ctx.device());
        let kvm = self.kv_meta(&meta, &views);
        let plan = PrefillPlan::new(frame, exec, &self.decoder, self.spec, &kvm.ragged(), kvm.total_rows())?;
        let fb = self.forward_batch(&meta, &views, kvm, plan);

        // The enclosing frame retains staging even if any helper below fails.
        // `run_eager` finishes it before exposing a result or reusing KV.
        let inputs = fb.inputs(&cx)?;
        let hidden = self.embed_input(frame, &cx, &views, rows.token_ids.len())?;
        let h = self.model.forward(hidden, arena, &cx, &inputs)?;
        if rows.sample_rows.is_empty() {
            return Ok(Vec::new());
        }
        self.sample(frame, &cx, &h, &rows.sample_rows, &rows.params)
    }

    /// A fork of the executor for the second stream, one per step so it carries
    /// every hook registered so far.
    fn step_aux(&self) -> Executor {
        self.exec.fork(self.aux_stream.clone())
    }

    /// The ambient context of one step, over `aux` from [`step_aux`](Self::step_aux).
    fn step_ctx<'a>(&'a self, aux: &'a Executor) -> Ctx<'a> {
        Ctx { exec: &self.exec, aux: Some(aux), spec: self.spec, comm: self.comm.as_deref(), capabilities: self.ctx.capabilities() }
    }

    /// The attention batch's metadata over the device arrays of `views`, with the
    /// host copies the scheduler partitions from.
    fn kv_meta(&self, meta: &StepMeta, views: &StepViews<'_>) -> KvMeta<'static> {
        KvMeta::from_parts(
            meta.ragged_host(),
            [views.qo_indptr, views.page_indptr, views.page_indices, views.last_page_len],
            self.binding.page_size(),
        )
    }

    /// The step's forward batch: positions, the attention batch `kvm` and its
    /// `plan`, the KV cache's write slots and, for a model with linear attention,
    /// the state slots. Eager and graph steps differ only in where `views` point
    /// and in how `plan` was made.
    fn forward_batch<'f>(&'f self, meta: &'f StepMeta, views: &StepViews<'f>, kvm: KvMeta<'f>, plan: PrefillPlan<'f>) -> ForwardBatch<'f> {
        let b = &self.binding;
        let fb = ForwardBatch::new(views.positions, kvm, plan)
            .with_kv(KvCacheInputs { slots: views.cache_slots, layers: b.attn_layers() });
        match (meta.state_slots_host(), views.state_slots) {
            (Some(host), Some(dev)) => {
                fb.with_linear(LinearAttnInputs { slots_host: host, slots: dev, pool_size: b.pool_size(), layers: b.linear_layers() })
            }
            _ => fb,
        }
    }

    /// The layer stack's input, `[tokens, hidden]`: the part of a step's setup
    /// both execution modes share.
    ///
    /// The tokens are embedded by a device-side gather over `views.token_ids`, so
    /// the launch does not depend on their values, and it runs every step, outside
    /// any graph. Under TP each rank holds a vocab slice: ids it lacks come out as
    /// zero rows, and the sum across ranks fills them in exactly.
    fn embed_input<'f>(
        &self,
        frame: &'f Frame<'_>,
        cx: &Ctx<'_>,
        views: &StepViews<'_>,
        tokens: usize,
    ) -> Result<Tensor<'f>> {
        let exec = cx.exec;
        let embed = self.model.embed();
        let mut hidden = frame.tensor(self.act, &[tokens, self.decoder.hidden]);
        let first = match self.spec.tp {
            0 | 1 => 0,
            _ => self.tp_comm()?.rank() as usize * embed.desc.shape.dims[0],
        };
        exec.embedding(hidden.as_mut(), embed, views.token_ids, first as u32)?;
        if self.spec.tp > 1 { all_reduce(exec, self.tp_comm()?, hidden) } else { Ok(hidden) }
    }

    /// Rejects a token id the embedding table has no row for, and a table that
    /// does not fit the activations. The ids are read on the device, which cannot
    /// report them, so this is the one place they are checked.
    fn check_tokens(&self, rows: &StepRows<'_>) -> Result<()> {
        const OP: &str = "ModelRunner::embed";
        let d = &self.model.embed().desc;
        let (local, width) = (d.shape.dims[0], d.shape.dims[1]);
        if d.dtype != self.act || width != self.decoder.hidden {
            return Err(invalid(OP, format!("embedding {:?} [{local}, {width}] does not match {:?} hidden {}", d.dtype, self.act, self.decoder.hidden)));
        }
        let vocab = local * self.spec.tp.max(1) as usize;
        match rows.token_ids.iter().find(|&&id| id as usize >= vocab) {
            Some(id) => Err(invalid(OP, format!("token id {id} is outside the {vocab}-entry vocabulary"))),
            None => Ok(()),
        }
    }

    /// The TP group's communicator; `new` guarantees one when `tp > 1`.
    fn tp_comm(&self) -> Result<&dyn Communicator> {
        self.comm.as_deref().ok_or_else(|| invalid("ModelRunner", format!("tp={} without a communicator", self.spec.tp)))
    }
}

/// A step's per-row host metadata, derived from the page tables once and read
/// by both passes.
struct StepRows<'a> {
    /// The append pool the tables' block-table pages are read from.
    pool: usize,
    /// Each sequence's table and its new-token count.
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
    /// A step with no sequences, for laying out a graph bucket that is all padding.
    fn empty(pool: usize, state: bool) -> Self {
        Self {
            pool,
            tables: Vec::new(),
            slots: Vec::new(),
            positions: Vec::new(),
            state_slots: state.then(Vec::new),
            token_ids: Vec::new(),
            sample_rows: Vec::new(),
            params: Vec::new(),
        }
    }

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
            pool,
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

fn invalid(op: &'static str, detail: String) -> KernelError {
    KernelError::InvalidArgument { op, detail }
}
