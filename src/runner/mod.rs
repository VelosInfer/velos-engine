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
//! over the largest steps [`StepLimits`] allow and the arena takes the largest
//! need ([`sizing`]). It is never regrown; a
//! step beyond the limits is refused. The KV cache is the manager's; the runner
//! uses the operands bound by [`ModelInstance`].
//!
//! # Embedding and sampling
//!
//! The runner embeds the step's token ids (a row gather from the model's
//! embedding table, done inside [`ModelInstance::prepare_forward`]
//! before the layer stack runs), then hands its output to the [`Sampler`]:
//! final norm, `lm_head` and the choice of one token per sequence that asked
//! for a sample ([`sampler`]).

mod graph;
mod graph_strategy_shape;
mod graph_strategy_table;
mod sampler;
mod sizing;

pub use graph_strategy_shape::{
    fit_bounded, fit_query_key, fit_single_request, ActualShape, Fit, ShapeMatcher, StepShape,
};
pub use graph_strategy_table::{
    CaptureShape, ExecutionMode, Strategy, StrategyConfig, StrategySpec, StrategyTable,
};
use sampler::{SampleOutput, Sampler};
pub use sampler::{SamplingParams, SequenceRng, TokenLogprobs};

use std::sync::Arc;

use hal_api::backend::DeviceContext;
use hal_api::dtype::DType;
use hal_api::error::{KernelError, Result};
use hal_api::stream::Stream;
use hal_api::tensor::DevicePtr;
#[cfg(any(test, feature = "test-stubs"))]
use hal_api::trace::OpTrace;
use hal_api::Executor;
#[cfg(any(test, feature = "test-stubs"))]
use hal_api::HookGate;

use crate::kv_cache::{KvCacheManager, KvPageTable};
use crate::nn::{
    stage, CacheRows, Ctx, Groups, Model, ModelInstance, Padding,
    Placement, ResidentPlan, SegmentPolicy, StepLayout, StepMeta,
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

/// How a runner is placed: where this rank sits in the parallel layout and the
/// dtype its activations (and therefore its KV cache) are kept in.
#[derive(Clone)]
pub struct RunnerConfig {
    /// The rank's data-plane communicators. The TP group is required when the
    /// placement's `tp > 1`, and this rank must be its member at the placement's
    /// `tp_rank`.
    pub groups: Groups,
    /// The largest step; the activation arena is sized for it up front.
    pub limits: StepLimits,
    /// Strategy catalog prepared at startup.
    pub strategies: StrategyConfig,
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
    /// The cache manager backing this runner and the sequence tables.
    pub kv: &'a KvCacheManager,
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
        Self {
            message: message.into(),
            device_lost: false,
        }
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
        Self {
            device_lost: matches!(e, KernelError::DeviceLost { .. }),
            message: e.to_string(),
        }
    }
}

/// What a runner holds on its device (see [`ModelRunner::footprint`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Footprint {
    /// Device and pinned bytes of the activation arena, sized for [`StepLimits`]
    /// when the runner was built.
    pub arena: (usize, usize),
    /// Device and pinned bytes of resident attention scratch and graph metadata.
    pub graphs: (usize, usize),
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
/// cache binding and activation arena all persist. Rebuild the runner together
/// with its [`KvCacheManager`], whose
/// pool reservations back the instance’s tensor views and the recordings.
pub struct ModelRunner<'w> {
    ctx: Arc<dyn DeviceContext>,
    /// The stream every launch and cache write of a step is ordered on.
    stream: Arc<dyn Stream>,
    exec: Executor,
    /// A second stream for work a module overlaps with `stream` (the MoE shared
    /// expert); each step forks `exec` onto it, events order the two.
    aux_stream: Option<Arc<dyn Stream>>,
    placement: Placement,
    groups: Groups,
    /// The model bound to this rank: its cache binding, step inputs, embedding and
    /// layer stack (see [`ModelInstance`]).
    instance: ModelInstance<'w>,
    /// Shared attention workspace. Every execution path reuses this
    /// resident allocation, while the plan shape is refreshed for the current
    /// batch before the forward starts.
    resident_plans: Vec<ResidentPlan>,
    /// Shape policy used to choose the execution strategy for each step.
    /// Each entry owns its fixed metadata and recording when capture is available.
    strategies: StrategyTable,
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
    /// The reservation keeps the padding page out of the request allocator.
    padding: Option<(KvPageTable, Padding)>,
}

impl<'w> ModelRunner<'w> {
    /// A runner for this rank's model over `kv`'s pools, on
    /// `ctx`'s default stream.
    ///
    /// Validates the cache layout, takes the graphs' padding
    /// page from `kv` when graphs are on, then sizes and allocates the activation
    /// arena for `cfg.limits` (see [`sizing`]).
    pub fn new(
        ctx: Arc<dyn DeviceContext>,
        model: Model<'w>,
        kv: &mut KvCacheManager,
        cfg: RunnerConfig,
    ) -> Result<Self> {
        let stream = ctx.default_stream().clone();
        let aux_stream = ctx.create_stream(stream.priority())?;
        Self::on_stream(ctx, model, kv, cfg, stream, Some(aux_stream))
    }

    /// Construct an eager runner whose launches are confined to one partition.
    pub(crate) fn partitioned(
        ctx: Arc<dyn DeviceContext>,
        model: Model<'w>,
        kv: &mut KvCacheManager,
        limits: StepLimits,
        stream: Arc<dyn Stream>,
    ) -> Result<Self> {
        let cfg = RunnerConfig {
            groups: Groups::default(), limits,
            strategies: StrategyConfig::for_mode(ExecutionMode::Eager, limits),
        };
        Self::on_stream(ctx, model, kv, cfg, stream, None)
    }

    pub(crate) fn request_pools(&self) -> impl Iterator<Item = crate::kv_cache::PoolId> + '_ {
        self.instance.request_pools()
    }

    fn on_stream(
        ctx: Arc<dyn DeviceContext>,
        model: Model<'w>,
        kv: &mut KvCacheManager,
        cfg: RunnerConfig,
        stream: Arc<dyn Stream>,
        aux_stream: Option<Arc<dyn Stream>>,
    ) -> Result<Self> {
        let placement = model.config.placement;
        let spec = placement.spec;
        if spec.tp > 1 && cfg.groups.tp.is_none() {
            return Err(invalid(
                "ModelRunner::new",
                format!("tp={} needs a communicator", spec.tp),
            ));
        }
        if let Some(comm) = cfg
            .groups
            .tp
            .as_deref()
            .filter(|c| c.world_size() != spec.tp as i32)
        {
            let detail = format!(
                "tp={} with a {}-rank communicator",
                spec.tp,
                comm.world_size()
            );
            return Err(invalid("ModelRunner::new", detail));
        }
        if let Some(comm) = cfg
            .groups
            .tp
            .as_deref()
            .filter(|c| c.rank() as usize != placement.tp_rank)
        {
            let detail = format!(
                "tp rank {} is rank {} of its communicator",
                placement.tp_rank,
                comm.rank()
            );
            return Err(invalid("ModelRunner::new", detail));
        }
        let exec = Executor::new(ctx.clone(), stream.clone());
        let l = cfg.limits;
        let can_record = spec.tp == 1 && ctx.capabilities().features.graph_capture && model.step_cache.supports_graph_padding();
        let instance = ModelInstance::bind(&ctx, model, kv)?;
        let strategies = StrategyTable::from_config(cfg.strategies);
        let captures: Vec<_> = strategies.entries.iter()
            .filter(|_| can_record)
            .filter_map(|s| s.spec.capture_shape(l))
            .collect();
        let mut rows = l.max_tokens;
        let mut seqs = l.max_seqs;
        let mut context = l.max_context;
        for c in &captures {
            rows = rows.max(c.rows);
            seqs = seqs.max(c.requests);
            context = context.max(c.rows);
        }
        let fixed: Vec<_> = captures.iter().filter_map(|c| Some((c.rows, c.requests, c.attention?))).collect();
        let resident_plans = instance.reserve_attention_plans(&ctx, &exec, rows, seqs, context, &fixed)?;

        // Recordings share the private pages declared by the model.
        let padding = if !captures.is_empty() {
            match instance.reserve_padding(kv) {
                Ok(padding) => Some(padding),
                Err(e) => {
                    tracing::warn!(error = %e, "could not reserve the strategy padding page");
                    None
                }
            }
        } else {
            None
        };
        let vocab = instance.vocab(spec);
        let sampler = Sampler::new(*instance.post(), spec, vocab);
        let mut runner = Self {
            ctx,
            stream,
            exec,
            aux_stream,
            placement,
            groups: cfg.groups,
            instance,
            resident_plans,
            strategies,
            arena: None,
            limits: cfg.limits,
            sampler,
            padding,
        };
        if let Err(error) = runner.size_arena(kv) {
            if let Some((mut table, _)) = runner.padding.take() {
                kv.release_tokens_page(&mut table);
            }
            return Err(error);
        }
        runner.warm_graphs()?;
        Ok(runner)
    }

    pub(crate) fn use_partition_stream(&mut self, stream: &Arc<dyn Stream>) {
        if !Arc::ptr_eq(&self.stream, stream) {
            self.stream = stream.clone();
            self.exec = self.exec.fork(stream.clone());
        }
    }

    pub(crate) fn execute_partitioned(
        &mut self,
        seqs: &[SeqStep<'_>],
        clears: &[(DevicePtr, usize)],
    ) -> core::result::Result<StepOutput, StepError> {
        let stream = self.stream.clone();
        let _binding = stream.enter_context()?;
        self.run_seqs(seqs, |runner| {
            for &(dst, bytes) in clears {
                runner.stream.memset_d8(dst, 0, bytes)?;
            }
            Ok(())
        }).map_err(StepError::from)
    }

    /// Registers a post hook on the runner's executor (see
    /// [`Executor::add_post_hook`]). The sizing dry run vetoes every op before
    /// the post chain, so the hook observes only the real pass of each step. For
    /// the integration tests, which count the ops a step launches.
    #[cfg(any(test, feature = "test-stubs"))]
    pub fn add_post_hook(&mut self, hook: Arc<dyn OpTrace>) -> HookGate {
        self.exec.add_post_hook(hook)
    }

    /// Recurrent state operands for comparing two execution paths in integration tests.
    #[cfg(any(test, feature = "test-stubs"))]
    pub fn state_slabs(&self, kv: &KvCacheManager, table: &KvPageTable) -> std::vec::IntoIter<(hal_api::tensor::DevicePtr, usize)> {
        let mut slabs = Vec::new();
        for pool in self.instance.request_pools() {
            let page = table.token_slot(pool, 0).expect("allocated request slot").page;
            slabs.extend(kv.page_slices(pool, page));
        }
        slabs.into_iter()
    }

    /// What this runner holds on its device, for the caller's memory budget: the
    /// activation arena and resident plan and graph buffers.
    pub fn footprint(&self) -> Footprint {
        Footprint {
            arena: self
                .arena
                .as_ref()
                .map_or((0, 0), |a| (a.capacity(), a.pinned_capacity())),
            graphs: {
                self.strategies.entries.iter().filter_map(|entry| entry.slot.as_ref())
                    .map(graph::GraphSlot::bytes)
                    .chain(self.resident_plans.iter().map(ResidentPlan::bytes))
                    .fold((0, 0), |(device, pinned), (d, p)| (device + d, pinned + p))
            },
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
        self.run_seqs(batch.seqs, |runner| {
            for seq in batch.seqs {
                if seq.table.tokens() == seq.tokens.len() {
                    for pool in runner.instance.request_pools() {
                        let page = seq.table.token_slot(pool, 0)?.page;
                        batch.kv.clear_page(&*runner.stream, pool, page)?;
                    }
                }
            }
            Ok(())
        })
    }

    fn run_seqs(
        &mut self,
        seqs: &[SeqStep<'_>],
        clear_state: impl FnOnce(&Self) -> Result<()>,
    ) -> Result<StepOutput> {
        // Short sequences (decode rows, short chunks) go ahead of long ones, so an
        // attention backend can run the two groups as two contiguous launches. The
        // sort is stable and internal: the output is in the caller's order.
        let mut order: Vec<usize> = (0..seqs.len()).collect();
        order.sort_by_key(|&i| seqs[i].tokens.len());
        if order.iter().enumerate().all(|(at, &i)| at == i) {
            return self.execute_inner(seqs, clear_state);
        }
        let sorted: Vec<SeqStep<'_>> = order.iter().map(|&i| seqs[i]).collect();
        let out = self.execute_inner(&sorted, clear_state)?;
        let mut sampled = vec![None; order.len()];
        let mut logprobs = vec![None; order.len()];
        for ((&at, token), lp) in order.iter().zip(out.sampled).zip(out.logprobs) {
            sampled[at] = token;
            logprobs[at] = lp;
        }
        Ok(StepOutput { sampled, logprobs })
    }

    fn execute_inner(&mut self, seqs: &[SeqStep<'_>], clear_state: impl FnOnce(&Self) -> Result<()>) -> Result<StepOutput> {
        let rows = StepRows::build(seqs, &self.instance)?;
        let shape = ActualShape::from_seqs(seqs);
        self.check_limits(&shape)?;
        self.instance
            .check_tokens(rows.cache.token_ids(), self.placement.spec)?;

        let index = self.strategies.select(&shape).ok_or_else(|| {
            invalid("ModelRunner::execute", format!("no strategy matches step {shape:?}"))
        })?;
        let layout = self.instance.layout(&rows.cache);
        let strategy = &self.strategies.entries[index];
        let slot = strategy.slot.as_ref().filter(|slot| slot.fits(&layout, &shape.query_lens));
        let ran = self.run_strategy(&rows, layout, slot, &strategy.spec, clear_state);

        // One drawn token per sampling sequence, in batch order.
        let mut drawn = ran?.into_iter();
        let (sampled, logprobs) = seqs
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

    fn run_strategy(
        &self,
        rows: &StepRows<'_>,
        actual: StepLayout,
        slot: Option<&graph::GraphSlot>,
        spec: &StrategySpec,
        clear_state: impl FnOnce(&Self) -> Result<()>,
    ) -> Result<Vec<SampleOutput>> {
        let arena = self.arena.as_ref().expect("sized when the runner was built");
        let layout = slot.map_or(&actual, |s| &s.layout);
        let padding = slot.and_then(|_| self.padding.as_ref().map(|(_, pad)| pad));
        let meta = self.instance.prepare_cache_step(&rows.cache, layout, padding)?;
        let step = StepForward {
            slot, meta: &meta, segment_policy: spec.segment_policy,
        };
        let prepared = (|| {
            clear_state(self)?;
            if let Some(slot) = slot {
                slot.upload(&*self.stream, &meta)?;
            }
            Ok(())
        })();
        if let Err(error) = prepared {
            self.stream.synchronize().map_err(|e| KernelError::DeviceLost {
                device: self.ctx.device(), detail: format!("step preparation did not drain: {e}"),
            })?;
            return Err(error);
        }
        self.drive_step(arena, rows, &step)
    }

    /// One step, start to finish, over a fresh frame of `arena`: `stack`, then the
    /// tokens picked from its output ([`forward_and_sample`](Self::forward_and_sample)),
    /// and the stream drained. The frame's pinned staging is rewound when it drops, so
    /// the stream is synchronized before that, on the error path as well. Eager and
    /// graph steps both run through here.
    fn drive_step(&self, arena: &DeviceArena, rows: &StepRows<'_>, step: &StepForward<'_>) -> Result<Vec<SampleOutput>> {
        let frame = arena.frame();
        let ran = self.forward_and_sample(arena, &frame, rows, step);
        let synced = self.stream.synchronize().map_err(|e| KernelError::DeviceLost {
            device: self.ctx.device(),
            detail: format!("step synchronization failed: {e}"),
        });
        drop(frame);
        synced.and(ran)
    }

    /// Refuses a step beyond [`StepLimits`]: the arena would not hold it.
    fn check_limits(&self, shape: &ActualShape) -> Result<()> {
        let l = self.limits;
        let ActualShape { requests, tokens, max_context: longest, .. } = *shape;
        if requests > l.max_seqs || tokens > l.max_tokens || longest > l.max_context {
            return Err(invalid(
                "ModelRunner::execute",
                format!(
                    "step of {requests} sequences, {tokens} tokens, longest context {longest} exceeds the limits ({} sequences, {} tokens, context {})",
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
    /// Per-step metadata, activations and logits come from `frame`. The attention
    /// plan uses the runner's resident strategy workspace allocated at build time.
    /// Walked in sizing mode over synthetic steps, it sizes the arena
    /// ([`sizing`]); run for real, it returns one picked token per row of
    /// `rows.sample_rows` (zeros in sizing, which reads nothing back). The stream
    /// is the caller's to drain before `frame` drops.
    fn forward_and_sample(
        &self,
        arena: &DeviceArena,
        frame: &Frame<'_>,
        rows: &StepRows<'_>,
        step: &StepForward<'_>,
    ) -> Result<Vec<SampleOutput>> {
        let aux = self.fork_aux_exec();
        let cx = self.build_runner_ctx(aux.as_ref());
        let h = self.forward_stack(arena, frame, &cx, step, None)?;
        if rows.sample.sample_rows.is_empty() {
            return Ok(Vec::new());
        }
        self.sampler.sample(
            frame,
            &cx,
            &h,
            &rows.sample.sample_rows,
            &rows.sample.params,
        )
    }

    /// Bind the strategy's metadata and resident plan before entering the layer stack.
    fn forward_stack<'f>(
        &self,
        arena: &DeviceArena,
        frame: &'f Frame<'_>,
        cx: &Ctx<'_>,
        step: &StepForward<'_>,
        recorder: Option<&mut graph::Recorder<'_>>,
    ) -> Result<Tensor<'f>> {
        let (ptr, attention, recording) = match step.slot {
            Some(slot) => (slot.meta.ptr(), slot.attention, slot.recording.as_ref()),
            None => {
                let (meta, _) = stage(frame, &self.exec, DType::I32, step.meta.ints())?;
                (meta.ptr(), None, None)
            }
        };
        let input = step.meta.input(ptr, self.ctx.device());
        let (hidden, inputs) = self.instance.prepare_forward(
            frame,
            cx,
            input,
            &self.resident_plans,
            step.segment_policy,
            attention,
        )?;
        let model = self.instance.model();
        if let Some(recorder) = recorder {
            return recorder.record_stack(model, hidden, arena, cx, &inputs);
        }
        if let Some(recording) = recording {
            return recording.replay(model, hidden, arena, cx, &inputs, &*self.stream);
        }
        model.forward(hidden, arena, cx, &inputs)
    }

    /// A fork of the executor for the second stream, one per step so it carries
    /// every hook registered so far.
    fn fork_aux_exec(&self) -> Option<Executor> {
        self.aux_stream.as_ref().map(|stream| self.exec.fork(stream.clone()))
    }

    /// The ambient context of one step, over `aux` from [`fork_aux_exec`](Self::fork_aux_exec).
    fn build_runner_ctx<'a>(&'a self, aux: Option<&'a Executor>) -> Ctx<'a> {
        Ctx {
            exec: &self.exec,
            aux,
            spec: self.placement.spec,
            groups: self.groups.refs(),
            capabilities: self.ctx.capabilities(),
        }
    }
}

/// Metadata and capture parameters of the selected strategy for this step.
struct StepForward<'a> {
    slot: Option<&'a graph::GraphSlot>,
    meta: &'a StepMeta,
    segment_policy: SegmentPolicy,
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
        Self {
            sample_rows: Vec::new(),
            params: Vec::new(),
        }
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
    /// A step with no sequences, for laying out a graph bucket that is all padding.
    fn empty(cache: CacheRows<'a>) -> Self {
        Self {
            cache,
            sample: SampleRows::empty(),
        }
    }

    /// Validate `batch` against the binding's pools and lay out its rows: the
    /// model's binding supplies the cache layout. Sampling rows are derived
    /// from which sequences asked for a draw, at the row each one's build
    /// assigned its last new token.
    ///
    /// A sequence's new tokens are its trailing ones. RoPE uses their absolute positions.
    fn build(batch: &[SeqStep<'a>], instance: &ModelInstance<'_>) -> Result<Self> {
        const OP: &str = "ModelRunner::execute";
        let seqs: Vec<(&KvPageTable, &[u32])> =
            batch.iter().map(|s| (s.table, s.tokens)).collect();
        let cache = instance.cache_rows(&seqs)?;
        let mut end = 0;
        let mut sample = SampleRows::empty();
        for s in batch {
            end += s.tokens.len();
            if let Some(p) = s.sample {
                p.check().map_err(|e| invalid(OP, e))?;
                sample.sample_rows.push(end - 1);
                sample.params.push(p);
            }
        }
        Ok(Self { cache, sample })
    }
}

fn invalid(op: &'static str, detail: String) -> KernelError {
    KernelError::InvalidArgument { op, detail }
}
