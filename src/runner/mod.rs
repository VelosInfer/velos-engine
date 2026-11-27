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
//!    physical memory: `execute` returns only once the step has drained from the
//!    stream, so nothing still reads or writes the cache.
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
//! embedding table, done inside [`ModelInstance::forward`](crate::nn::ModelInstance::forward)
//! before the layer stack runs), then hands its output to the [`Sampler`]:
//! final norm, `lm_head` and the choice of one token per sequence that asked
//! for a sample ([`sampler`]).

mod graph;
mod sampler;
mod sizing;

pub use graph::GraphConfig;
pub use sampler::{SamplingParams, SequenceRng, TokenLogprobs};
use sampler::{SampleOutput, Sampler};

use std::sync::Arc;

use hal_api::backend::DeviceContext;
use hal_api::dtype::DType;
use hal_api::error::{KernelError, Result};
use hal_api::stream::Stream;
#[cfg(any(test, feature = "test-stubs"))]
use hal_api::trace::OpTrace;
#[cfg(any(test, feature = "test-stubs"))]
use hal_api::HookGate;
use hal_api::Executor;

use crate::config::ModelConfig;
use crate::kv_cache::{KvCacheManager, KvPageTable};
use crate::nn::{CacheRows, Ctx, Eager, ExecuteType, Groups, InstanceConfig, Model, ModelInstance, Placement, PlanSource, StepLayout, StepMeta, stage};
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

/// How a runner is placed: where this rank sits in the parallel layout and the
/// dtype its activations (and therefore its KV cache) are kept in.
#[derive(Clone)]
pub struct RunnerConfig {
    /// The parallel layout this rank runs under and its place in it: the same
    /// value its weights were loaded and its model built from.
    pub placement: Placement,
    /// Activation dtype — also the KV cache's, since the cache append copies
    /// bytes and never casts.
    pub act: DType,
    /// The rank's data-plane communicators. The TP group is required when the
    /// placement's `tp > 1`, and this rank must be its member at the placement's
    /// `tp_rank`.
    pub groups: Groups,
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

/// What a runner holds on its device (see [`ModelRunner::footprint`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Footprint {
    /// Device and pinned bytes of the activation arena, sized for [`StepLimits`]
    /// when the runner was built.
    pub arena: (usize, usize),
    /// Device and pinned bytes of the decode graphs' fixed buffers (nothing without
    /// graphs).
    pub graphs: (usize, usize),
    /// Pages the graphs' padding rows hold in every pool: one with graphs, none
    /// without. The KV budget has to leave them.
    pub padding_pages: usize,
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
        self.run(batch).map_err(StepError::from)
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
    placement: Placement,
    groups: Groups,
    /// The model bound to this rank: its cache binding, step inputs, embedding and
    /// layer stack (see [`ModelInstance`]).
    instance: ModelInstance<'w>,
    /// The activation arena, sized once for `limits` right after construction (see
    /// [`sizing`]) and never regrown: a step beyond the limits is refused. Kept as
    /// an `Option` only because [`size_arena`](Self::size_arena) needs `&mut self`
    /// to run its measurement forward passes (which read `instance`/`graphs`,
    /// already on `self`) before it has a value to give back; every method reachable
    /// after [`new`](Self::new) returns finds it `Some` and may `.expect()` so.
    arena: Option<DeviceArena>,
    /// The largest step this runner accepts.
    limits: StepLimits,
    /// Final norm, `lm_head` and token choice, over the stack's output.
    sampler: Sampler<'w>,
    /// Recorded decode graphs; `None` when [`RunnerConfig::graph`] is, or when the
    /// padding page could not be reserved.
    graphs: Option<graph::GraphExecutor>,
    /// The one-token table whose page the graphs' padding rows write to, kept for
    /// the runner's life: releasing it would hand the page to a real sequence.
    padding: Option<KvPageTable>,
}

impl<'w> ModelRunner<'w> {
    /// A runner for `model` (built from `model_cfg`) over `kv`'s pools, on
    /// `ctx`'s default stream.
    ///
    /// Composes the cache binding (see [`KvBinding::new`] for the wiring checks,
    /// which panic) and the zero source for fresh state, takes the graphs' padding
    /// page from `kv` when graphs are on, then sizes and allocates the activation
    /// arena for `cfg.limits` (see [`sizing`]).
    pub fn new(
        ctx: Arc<dyn DeviceContext>,
        model: Model<'w>,
        model_cfg: &ModelConfig,
        kv: &mut KvCacheManager,
        cfg: RunnerConfig,
    ) -> Result<Self> {
        let spec = cfg.placement.spec;
        let warm = cfg.graph.as_ref().is_some_and(|g| g.warm);
        if spec.tp > 1 && cfg.groups.tp.is_none() {
            return Err(invalid("ModelRunner::new", format!("tp={} needs a communicator", spec.tp)));
        }
        if let Some(comm) = cfg.groups.tp.as_deref().filter(|c| c.world_size() != spec.tp as i32) {
            let detail = format!("tp={} with a {}-rank communicator", spec.tp, comm.world_size());
            return Err(invalid("ModelRunner::new", detail));
        }
        if let Some(comm) = cfg.groups.tp.as_deref().filter(|c| c.rank() as usize != cfg.placement.tp_rank) {
            let detail = format!("tp rank {} is rank {} of its communicator", cfg.placement.tp_rank, comm.rank());
            return Err(invalid("ModelRunner::new", detail));
        }
        let stream = ctx.default_stream().clone();
        let exec = Executor::new(ctx.clone(), stream.clone());
        let aux_stream = ctx.create_stream(stream.priority())?;
        let l = cfg.limits;
        let ic = InstanceConfig {
            cfg: model_cfg,
            placement: cfg.placement,
            act: cfg.act,
            max_tokens: l.max_tokens,
            max_seqs: l.max_seqs,
            max_context: l.max_context,
        };
        let instance = ModelInstance::bind(&ctx, &exec, model, kv, &ic)?;
        let binding = instance.cache();

        // Graphs record a single rank's step; under tensor parallelism the ranks'
        // recordings would have to be coordinated, so those steps stay eager.
        // The padding rows take a page (and a state slot) from every pool, which the
        // caller sized the pools to hold besides what the requests need.
        let (graphs, padding) = match cfg.graph.filter(|_| spec.tp <= 1) {
            Some(g) => match binding.reserve_padding(kv) {
                Ok((table, page)) => (Some(graph::GraphExecutor::new(g, binding.page_size() as usize, l.max_context, page)), Some(table)),
                Err(e) => {
                    tracing::warn!(error = %e, "could not reserve the graph padding page; decode runs eagerly");
                    (None, None)
                }
            },
            None => (None, None),
        };
        let vocab = instance.vocab(spec);
        let sampler = Sampler::new(*instance.post(), spec, vocab);
        let mut runner = Self {
            ctx,
            stream,
            exec,
            aux_stream,
            placement: cfg.placement,
            groups: cfg.groups,
            instance,
            arena: None,
            limits: cfg.limits,
            sampler,
            graphs,
            padding,
        };
        runner.size_arena(kv)?;
        if warm {
            runner.warm_graphs();
        }
        Ok(runner)
    }

    /// Registers a post hook on the runner's executor (see
    /// [`Executor::add_post_hook`]). The sizing dry run vetoes every op before
    /// the post chain, so the hook observes only the real pass of each step. For
    /// the integration tests, which count the ops a step launches.
    #[cfg(any(test, feature = "test-stubs"))]
    pub fn add_post_hook(&mut self, hook: Arc<dyn OpTrace>) -> HookGate {
        self.exec.add_post_hook(hook)
    }

    /// What this runner holds on its device, for the caller's memory budget: the
    /// activation arena, the decode graphs' fixed buffers, and the pages the graphs'
    /// padding rows take from every KV pool.
    pub fn footprint(&self) -> Footprint {
        Footprint {
            arena: self.arena.as_ref().map_or((0, 0), |a| (a.capacity(), a.pinned_capacity())),
            graphs: self.graphs.as_ref().map_or((0, 0), graph::GraphExecutor::resident_bytes),
            padding_pages: usize::from(self.padding.is_some()),
        }
    }

    /// Runs one scheduler step ([`StepRunner::execute`]): every sequence of `batch`
    /// advances by its new tokens, and those that asked for one get a sampled token.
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
    /// the logits back anyway.
    fn run(&mut self, batch: &StepBatch<'_>) -> Result<StepOutput> {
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
        let rows = StepRows::build(batch, self.instance.cache())?;
        self.check_limits(batch)?;
        self.instance.check_tokens(rows.cache.token_ids(), self.placement.spec)?;

        // A pure decode step replays a recorded graph when graphs are on; any
        // other step, or a graph that cannot be recorded, runs eagerly. Both
        // produce the same `SampleOutput`s from the same forward code.
        let ran = match self.graph_bucket(&rows) {
            Some(bucket) if self.ensure_graph(bucket).is_ok() => self.run_graph(bucket, &rows),
            _ => self.run_eager(batch, &rows),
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
        // Move the next step's draws past this one's random numbers.
        self.sampler.advance(&rows.sample.params);
        Ok(StepOutput { sampled, logprobs })
    }

    /// The eager step: run the forward in the arena, which was sized for the
    /// largest step allowed, and wait for the stream to drain.
    fn run_eager(&mut self, batch: &StepBatch<'_>, rows: &StepRows<'_>) -> Result<Vec<SampleOutput>> {
        let arena = self.arena.as_ref().expect("sized when the runner was built");
        // A sequence starts fresh when its new tokens are all it holds.
        let fresh: Vec<&KvPageTable> = batch.seqs.iter().filter(|s| s.table.tokens() == s.tokens.len()).map(|s| s.table).collect();
        match self.instance.clear_fresh_state(&*self.stream, &fresh) {
            Ok(()) => self.drive_step(arena, rows, ForwardMode::Eager),
            // Some of the zeroing may be in flight: finish it before KV is reused.
            Err(e) => {
                let _ = self.stream.synchronize();
                Err(e)
            }
        }
    }

    /// One step, start to finish, over a fresh frame of `arena`: `stack`, then the
    /// tokens picked from its output ([`forward_and_sample`](Self::forward_and_sample)),
    /// and the stream drained. The frame's pinned staging is rewound when it drops, so
    /// the stream is synchronized before that, on the error path as well. Eager and
    /// graph steps both run through here.
    fn drive_step(&self, arena: &DeviceArena, rows: &StepRows<'_>, mode: ForwardMode<'_>) -> Result<Vec<SampleOutput>> {
        let frame = arena.frame();
        let ran = self.forward_and_sample(arena, &frame, rows, mode);
        let synced = self.stream.synchronize().map_err(|e| KernelError::DeviceLost {
            device: self.ctx.device(),
            detail: format!("step synchronization failed: {e}"),
        });
        drop(frame);
        synced.and(ran)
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

    /// One step over `rows`, against `frame`: the layer stack `stack` runs, and the
    /// tokens are picked from its output. The one description of what follows the
    /// stack, so an eager step, a replayed one and the sizing walks over either all
    /// end the same way.
    ///
    /// Everything the step allocates (the staged metadata, the plan's workspace, the
    /// activations, the logits) comes from `frame`, so the sizing walk counts it.
    /// Walked in sizing mode over synthetic steps, it sizes the arena
    /// ([`sizing`]); run for real, it returns one picked token per row of
    /// `rows.sample_rows` (zeros in sizing, which reads nothing back). The stream
    /// is the caller's to drain before `frame` drops.
    fn forward_and_sample(&self, arena: &DeviceArena, frame: &Frame<'_>, rows: &StepRows<'_>, mode: ForwardMode<'_>) -> Result<Vec<SampleOutput>> {
        let aux = self.fork_aux_exec();
        let cx = self.build_runner_ctx(&aux);
        let h = match mode {
            ForwardMode::Eager => self.forward_in_eager(arena, frame, &cx, rows)?,
            ForwardMode::Graph { slot, meta, execute } => self.forward_in_graph(arena, frame, &cx, slot, meta, execute)?,
        };
        if rows.sample.sample_rows.is_empty() {
            return Ok(Vec::new());
        }
        self.sampler.sample(frame, &cx, &h, &rows.sample.sample_rows, &rows.sample.params)
    }

    /// An eager step's layer stack over `rows`: the step's metadata staged in
    /// `frame`, the embedding, and the stack. Its output is `[tokens, hidden]`.
    ///
    /// The step's metadata is staged as one packed buffer ([`StepMeta`]), and the
    /// device work reads it through [`StepInput`]; a graph step runs the same
    /// [`ModelInstance::forward`] over a buffer that keeps its address
    /// ([`forward_in_graph`](Self::forward_in_graph)).
    fn forward_in_eager<'f>(&self, arena: &DeviceArena, frame: &'f Frame<'_>, cx: &Ctx<'_>, rows: &StepRows<'_>) -> Result<Tensor<'f>> {
        let ps = self.instance.cache().page_size() as usize;
        let meta = StepMeta::build(rows.layout(ps), &rows.cache, ps, None)?;
        // The enclosing frame retains the staging even if a helper below fails;
        // `drive_step` finishes the stream before exposing a result or reusing KV.
        let (staged, _meta_pin) = stage(frame, &self.exec, DType::I32, meta.ints())?;
        let input = meta.input(staged.ptr(), self.ctx.device());
        self.instance.forward(arena, frame, cx, &input, PlanSource::Frame, &mut Eager)
    }

    /// A fork of the executor for the second stream, one per step so it carries
    /// every hook registered so far.
    fn fork_aux_exec(&self) -> Executor {
        self.exec.fork(self.aux_stream.clone())
    }

    /// The ambient context of one step, over `aux` from [`fork_aux_exec`](Self::fork_aux_exec).
    fn build_runner_ctx<'a>(&'a self, aux: &'a Executor) -> Ctx<'a> {
        Ctx { exec: &self.exec, aux: Some(aux), spec: self.placement.spec, groups: self.groups.refs(), capabilities: self.ctx.capabilities() }
    }
}

/// How a step's layer stack runs. What precedes the stack (the embedding) and what
/// follows it (the post-processing and the sampling) is the same for both.
enum ForwardMode<'a> {
    /// The stack runs eagerly, over metadata staged in the step's frame.
    Eager,
    /// The stack of a graph bucket's step, over the bucket's fixed buffers, and
    /// `execute` says which of its units run (see [`ExecuteType`]).
    Graph { slot: &'a graph::GraphBucketEntry, meta: &'a StepMeta, execute: &'a mut dyn ExecuteType },
}

/// Which rows of a step draw a token and how, kept apart from [`CacheRows`] (the
/// model-side cache layout) so a model instance never needs to know about
/// sampling.
struct SampleRows {
    /// Batch row of the last new token of each sequence that samples, in batch
    /// order — the rows the LM head projects.
    sample_rows: Vec<usize>,
    /// How each of `sample_rows` draws, parallel to it.
    params: Vec<SamplingParams>,
}

impl SampleRows {
    fn empty() -> Self {
        Self { sample_rows: Vec::new(), params: Vec::new() }
    }
}

/// A step's per-row host metadata: the model-side cache layout
/// ([`CacheRows`]) plus which of its rows sample ([`SampleRows`]), derived
/// from the page tables once and read by both passes.
struct StepRows<'a> {
    cache: CacheRows<'a>,
    sample: SampleRows,
}

impl<'a> StepRows<'a> {
    /// The layout of the metadata of this step alone: no padding, so exactly its
    /// rows, sequences and block-table pages.
    fn layout(&self, page_size: usize) -> StepLayout {
        self.cache.layout(page_size)
    }

    /// A step with no sequences, for laying out a graph bucket that is all padding.
    fn empty(pool: usize, state: bool) -> Self {
        Self { cache: CacheRows::empty(pool, state), sample: SampleRows::empty() }
    }

    /// Validate `batch` against the binding's pools and lay out its rows: the
    /// cache layout comes from [`CacheRows::build`]; sampling rows are derived
    /// from which sequences asked for a draw, at the row each one's build
    /// assigned its last new token.
    ///
    /// A sequence's new tokens are its trailing ones, so token `pos` of
    /// `tokens - new .. tokens` lands in append page `pos / page_size` of its
    /// table at row `pos % page_size`, and RoPE sees `pos` itself.
    fn build(batch: &StepBatch<'a>, binding: &crate::nn::KvBinding) -> Result<Self> {
        const OP: &str = "ModelRunner::execute";
        let seqs: Vec<(&KvPageTable, &[u32])> = batch.seqs.iter().map(|s| (s.table, s.tokens)).collect();
        let (cache, last_row) = CacheRows::build(OP, &seqs, binding)?;
        let mut sample = SampleRows::empty();
        for (s, &row) in batch.seqs.iter().zip(&last_row) {
            if let Some(p) = s.sample {
                p.check().map_err(|e| invalid(OP, e))?;
                sample.sample_rows.push(row);
                sample.params.push(p);
            }
        }
        Ok(Self { cache, sample })
    }
}

fn invalid(op: &'static str, detail: String) -> KernelError {
    KernelError::InvalidArgument { op, detail }
}

