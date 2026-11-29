//! Decode steps as replayed CUDA graphs.
//!
//! A decode step issues the same few hundred launches every time, and on a fast
//! device the cost of submitting them rivals the work. With graphs on, the runner
//! records the layer stack ([`Model::forward_with`](crate::nn::Model::forward_with))
//! once per **bucket** (a batch size: 1, 2, 4, 8, ...) and replays it. The embedding
//! before the stack and the post-processing and sampling after it are launched every
//! step, as in an eager step: both end in the same [`step`](super::ModelRunner),
//! tokens, logprobs and all. Everything else about a step is unchanged: it is the same
//! forward code, run over a different backing for its inputs.
//!
//! # What makes a step replayable
//!
//! A graph bakes in the kernel arguments it was recorded with, so it can only be
//! replayed when nothing a launch *names* changes between steps. The runner makes
//! that true by moving everything that varies into device memory the kernels read
//! when they run:
//!
//! - the step's metadata (token ids, positions, cache slots, the attention block
//!   table, state slots) is one packed buffer ([`StepMeta`]) at a fixed address,
//!   re-uploaded before each replay;
//! - the attention plan is re-prepared into the same workspace before each
//!   replay; a graph-stable plan ([`StablePlan`]) keeps its shape;
//! - the embedding gather and the paged KV append take their ids and slots from
//!   that buffer instead of looping on the host;
//! - the embedding writes the stack's input to an address the arena fixes, and
//!   the post-processing reads the stack's output from there, so both sit outside
//!   the graph;
//! - the post-processing runs after the replay over the step's real sampled rows
//!   (not the bucket's padding), and sampling follows it.
//!
//! A bucket larger than the batch is padded with one-token sequences that write
//! to a reserved page and hold no recurrent state ([`Padding`]).
//!
//! # When a step takes the graph path
//!
//! Only a pure decode step does: every sequence adds one token to an existing
//! context, at least one of them draws a token, and the batch fits a bucket.
//! Everything else (prefill, mixed batches, tensor parallelism) runs eagerly,
//! unchanged.
//!
//! What follows the replay allocates from the arena like an eager step's tail, and
//! no sizing pass runs before a replay. So the runner sizes the arena once, when it
//! is built, for eager steps and for the largest bucket's graph step alike, tail
//! included (every row drawing, at a temperature and with logprobs): a graph-stable
//! stack allocates differently from an eager one. A graph is captured the first
//! time its bucket is needed, or ahead of time by
//! [`GraphConfig::warm`]. If capture
//! fails the runner logs it and carries on eagerly.
//!
//! Graphs address the activation arena, which is never regrown, so a recording
//! stays valid for the runner's life.

use std::collections::BTreeMap;
use std::sync::Arc;

use hal_api::error::{KernelError, Result};
use hal_api::stream::{ExecutableGraph, GraphCapture, Stream};
use hal_api::PinnedScratch;

use super::{Ctx, ForwardMode, ModelRunner, SampleOutput, StepRows};
use crate::nn::{Eager, Enter, ExecuteType, Padding, PlanSource, Replay, StablePlan, StepLayout, StepMeta};
use crate::tensor_mem::{DeviceArena, DeviceBuf, Frame, LayerTrace, Tensor};

/// Turns decode graphs on for a runner. Leave [`RunnerConfig::graph`](super::RunnerConfig)
/// `None` for eager execution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GraphConfig {
    /// The batch sizes a graph is recorded for, ascending. A step runs on the
    /// smallest bucket that holds it; a batch larger than the last runs eagerly.
    pub buckets: Vec<usize>,
    /// Record every bucket's graph when the runner is built, largest first,
    /// instead of at the first step that needs it. A bucket that cannot be recorded
    /// turns graphs off with a warning, and the runner carries on eagerly.
    pub warm: bool,
    /// Keep attention out of the recorded graphs even though a decode step could
    /// record it, so that each layer's attention runs eagerly between replayed
    /// segments. A diagnostic that exercises, on decode, the piecewise replay a
    /// prefill step needs; leave `false` otherwise.
    pub eager_attention: bool,
}

impl GraphConfig {
    /// Buckets from 1 up to `max_batch`, then `max_batch` itself: powers of two up to
    /// 8, then steps of 8 up to 64, of 16 up to 128 and of 32 beyond, so a batch pads
    /// by at most that step. Padding rows still run the attention, GDN and dense
    /// layers; what a bucket costs is its recorded graph.
    pub fn buckets_up_to(max_batch: usize) -> Vec<usize> {
        let step = |n: usize| match n {
            0..8 => n,
            8..64 => 8,
            64..128 => 16,
            _ => 32,
        };
        let mut b: Vec<usize> = std::iter::successors(Some(1usize), |&n| Some(n + step(n))).take_while(|&n| n < max_batch).collect();
        b.push(max_batch.max(1));
        b.dedup();
        b
    }
}

/// One bucket's allocated resources: its fixed buffers, and once captured, its
/// graph. Allocated before any recording happens (by [`ModelRunner::alloc_slot`]
/// or the sizing pass); `graphs`/`roles`/`traces` stay empty until
/// [`ModelRunner::record`] fills them in.
pub(super) struct GraphBucketEntry {
    layout: StepLayout,
    meta: DeviceBuf,
    meta_host: PinnedScratch,
    /// The attention scratch, which keeps its address for the entry's life.
    plan: StablePlan,
    /// What the walk over the model recorded: one graph for each stretch of
    /// replayable units, and for every unit of the walk, in order, what a replay
    /// does there. Empty until recorded.
    graphs: Vec<Box<dyn ExecutableGraph>>,
    roles: Vec<Role>,
    /// What the recording noted of each layer, for the units that run each step to
    /// find what the replayed graphs before them made. Empty when every unit is
    /// replayable.
    traces: Vec<Arc<LayerTrace>>,
}

impl GraphBucketEntry {
    /// Copies `meta` into the pinned mirror and enqueues its upload on `stream`.
    /// The mirror may be rewritten once the step has synchronized.
    fn upload(&self, stream: &dyn Stream, meta: &StepMeta) -> Result<()> {
        let bytes = std::mem::size_of_val(meta.ints());
        let host = self.meta_host.workspace();
        debug_assert!(host.size >= bytes);
        // SAFETY: `host` is a pinned allocation of at least `bytes` that no copy
        // is still reading (the previous step synchronized).
        unsafe { core::ptr::copy_nonoverlapping(meta.ints().as_ptr() as *const u8, host.ptr.base as *mut u8, bytes) };
        stream.copy_h2d(self.meta.ptr(), host.ptr, bytes)
    }
}

/// Decode-step CUDA graphs' storage: every bucket's [`GraphBucketEntry`] and
/// whether graphs are still on. [`ModelRunner`] decides *whether* a step uses a
/// graph and does the actual recording and replaying (both need its executor
/// and model instance); this only tracks bucket state, so the runner's graph
/// methods stop reaching into a bare `BTreeMap` and an `off` flag of their own.
pub(super) struct GraphExecutor {
    cfg: GraphConfig,
    pad: Padding,
    pages_per_seq: usize,
    entries: BTreeMap<usize, GraphBucketEntry>,
    /// Set when capture or sizing failed, so the runner stops trying for good.
    off: bool,
}

impl GraphExecutor {
    /// Graphs for steps over contexts of up to `max_context` tokens, which bounds
    /// the block table a bucket reserves room for (a longer sequence runs eagerly),
    /// with padding rows writing their K/V to `padding_page`.
    pub(super) fn new(cfg: GraphConfig, page_size: usize, max_context: usize, padding_page: u32) -> Self {
        let pad = Padding { page: padding_page };
        let pages_per_seq = max_context.div_ceil(page_size.max(1)).max(1);
        Self { cfg, pad, pages_per_seq, entries: BTreeMap::new(), off: false }
    }

    /// The bucket a step over `rows` would run on — a pure decode batch (every
    /// sequence one token, at least one drawing) whose longest context fits a
    /// bucket's reserved block table — or `None` if it must run eagerly,
    /// including once a previous recording or sizing pass has turned graphs off
    /// for good.
    pub(super) fn graph_bucket(&self, rows: &StepRows<'_>, page_size: u32) -> Option<usize> {
        if self.off {
            return None;
        }
        let n = rows.cache.token_ids().len();
        let decode = n > 0
            && n == rows.cache.tables().len()
            && rows.cache.tables().iter().all(|(t, _)| t.tokens() > 1 && t.tokens().div_ceil(page_size.max(1) as usize) <= self.pages_per_seq)
            && !rows.sample.sample_rows.is_empty();
        if !decode {
            return None;
        }
        self.cfg.buckets.iter().copied().find(|&b| b >= n)
    }

    /// Whether graphs are still on (not turned off by a prior failure).
    pub(super) fn is_on(&self) -> bool {
        !self.off
    }

    /// Stops using graphs for good, after a recording or sizing failure.
    pub(super) fn turn_off(&mut self) {
        self.off = true;
    }

    /// The buckets to warm, largest first ([`GraphConfig::warm`]).
    pub(super) fn buckets_to_warm(&self) -> impl Iterator<Item = usize> + '_ {
        self.cfg.buckets.iter().rev().copied()
    }

    /// The largest configured bucket, for the sizing pass ([`ModelRunner::size_graph`]),
    /// which needs one bucket's worst-case shape before any real forward has run.
    pub(super) fn largest_bucket(&self) -> Option<usize> {
        self.cfg.buckets.last().copied()
    }

    /// Every pool's page a graph's padding rows write to.
    pub(super) fn padding(&self) -> Padding {
        self.pad
    }

    /// Block-table entries a bucket's longest context needs, for laying out its
    /// packed metadata.
    pub(super) fn pages_per_seq(&self) -> usize {
        self.pages_per_seq
    }

    /// Whether a recorded graph should keep attention out of it (see
    /// [`GraphConfig::eager_attention`]).
    pub(super) fn eager_attention(&self) -> bool {
        self.cfg.eager_attention
    }

    /// `bucket`'s stored entry, recorded or not, if one has been allocated.
    pub(super) fn find_entry(&self, bucket: usize) -> Option<&GraphBucketEntry> {
        self.entries.get(&bucket)
    }

    /// Takes `bucket`'s entry out (to record into, or replay from), if one has
    /// been allocated.
    pub(super) fn take_entry(&mut self, bucket: usize) -> Option<GraphBucketEntry> {
        self.entries.remove(&bucket)
    }

    /// Stores `entry` as `bucket`'s, recorded or not.
    pub(super) fn put_entry(&mut self, bucket: usize, entry: GraphBucketEntry) {
        self.entries.insert(bucket, entry);
    }

    /// Whether `bucket` has an entry with a finished recording (at least one role).
    pub(super) fn is_recorded(&self, bucket: usize) -> bool {
        self.entries.get(&bucket).is_some_and(|e| !e.roles.is_empty())
    }

    /// Device and pinned bytes of every bucket's fixed buffers (the packed
    /// metadata and the attention plan's workspace).
    pub(super) fn resident_bytes(&self) -> (usize, usize) {
        self.entries.values().fold((0, 0), |(device, pinned), e| {
            let (plan_device, plan_pinned) = e.plan.bytes();
            (device + e.meta.size() + plan_device, pinned + e.meta_host.workspace().size + plan_pinned)
        })
    }
}

/// What a replay does at one unit of the walk. A recording fixes it for every unit,
/// in order, so a replay follows the list and infers nothing: which units form a
/// stretch, and where a graph starts, were settled when the stretch was captured.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Role {
    /// The first unit of a stretch of replayable units: launch this graph, which
    /// covers the unit and the ones after it up to the next [`Role::Run`].
    Launch(usize),
    /// Another unit of a stretch whose graph was launched at its first unit.
    Skip,
    /// A unit that runs every step. What it finds of the replayed units before it
    /// comes from the layer's recorded frame (see [`GraphBucketEntry`]'s `traces`).
    Run,
}

/// What a recording pass leaves for the replays of its bucket.
struct Recorded {
    graphs: Vec<Box<dyn ExecutableGraph>>,
    roles: Vec<Role>,
    /// One per layer, in order.
    traces: Vec<LayerTrace>,
}

/// The execute type of a recording pass: consecutive replayable units are captured into
/// one graph, the rest run, and each unit's [`Role`] is noted in order. Constructed by
/// [`ModelRunner::record_passes`] (it owns the `capture`/`stream` this needs), but this
/// is the graph *mechanism* — it never names a model op or reaches into `ModelRunner`.
struct Recorder<'c> {
    capture: &'c dyn GraphCapture,
    stream: &'c dyn Stream,
    active: bool,
    graphs: Vec<Box<dyn ExecutableGraph>>,
    roles: Vec<Role>,
    traces: Vec<LayerTrace>,
}

impl Recorder<'_> {
    /// Ends the capture in progress, keeping its graph.
    fn close(&mut self) -> Result<()> {
        if self.active {
            self.active = false;
            self.graphs.push(self.capture.end_capture(self.stream)?);
        }
        Ok(())
    }

    fn finish(mut self) -> Result<Recorded> {
        self.close()?;
        Ok(Recorded { graphs: self.graphs, roles: self.roles, traces: self.traces })
    }

    /// Gives up a capture in progress, after an error.
    fn abort(&mut self) {
        if self.active {
            self.active = false;
            let _ = self.capture.abort_capture(self.stream);
        }
    }
}

impl ExecuteType for Recorder<'_> {
    fn enter(&mut self, replay: Replay) -> Result<Enter> {
        match replay {
            Replay::Yes if !self.active => {
                self.capture.begin_capture(self.stream)?;
                self.active = true;
                // The graph is kept when the stretch closes, so it will be the next one.
                self.roles.push(Role::Launch(self.graphs.len()));
            }
            Replay::Yes => self.roles.push(Role::Skip),
            Replay::No => {
                self.close()?;
                self.roles.push(Role::Run);
            }
        }
        Ok(Enter::Run)
    }

    fn layer_frame<'a>(&mut self, arena: &'a DeviceArena, _layer: usize) -> Result<Frame<'a>> {
        Ok(arena.frame_recording())
    }

    fn layer_done(&mut self, layer: usize, frame: &Frame<'_>) {
        debug_assert_eq!(layer, self.traces.len(), "layers are recorded in order");
        self.traces.extend(frame.take_trace());
    }

    /// The stack is done: close the open stretch, so the post-processing that
    /// follows is launched, not captured.
    fn end(&mut self) -> Result<()> {
        self.close()
    }
}

/// The execute type of a replay: it follows the recorded [`Role`]s, one per unit. A unit
/// that runs every step runs with this step's inputs, in a layer frame that has
/// what the skipped units before it made. Constructed by [`ModelRunner::run_graph`]
/// (it owns the `stream` this needs); like [`Recorder`], this is graph mechanism, not
/// forward-driving logic.
struct Replayer<'c> {
    stream: &'c dyn Stream,
    graphs: &'c [Box<dyn ExecutableGraph>],
    roles: &'c [Role],
    traces: &'c [Arc<LayerTrace>],
    /// The next unit of the walk.
    at: usize,
}

impl Replayer<'_> {
    fn mismatch() -> KernelError {
        KernelError::Internal("the units of this step do not match the recorded graph".into())
    }

    /// The walk visited every recorded unit.
    fn finish(&self) -> Result<()> {
        if self.at == self.roles.len() { Ok(()) } else { Err(Self::mismatch()) }
    }
}

impl ExecuteType for Replayer<'_> {
    fn enter(&mut self, replay: Replay) -> Result<Enter> {
        let role = *self.roles.get(self.at).ok_or_else(Self::mismatch)?;
        self.at += 1;
        // A unit's replayability is part of what was recorded: it must still agree.
        match (role, replay) {
            (Role::Launch(graph), Replay::Yes) => {
                self.graphs.get(graph).ok_or_else(Self::mismatch)?.launch(self.stream)?;
                Ok(Enter::Skip)
            }
            (Role::Skip, Replay::Yes) => Ok(Enter::Skip),
            (Role::Run, Replay::No) => Ok(Enter::Run),
            _ => Err(Self::mismatch()),
        }
    }

    fn layer_frame<'a>(&mut self, arena: &'a DeviceArena, layer: usize) -> Result<Frame<'a>> {
        // Nothing outside the graphs: no layer has anything to bring back.
        if self.traces.is_empty() {
            return Ok(arena.frame());
        }
        let trace = self.traces.get(layer).ok_or_else(Self::mismatch)?;
        Ok(arena.frame_replaying(trace.clone()))
    }
}

impl<'w> ModelRunner<'w> {
    /// The bucket a step would run on, or `None` if it must run eagerly: the
    /// batch must fit the executor's own rules (pure decode, within a bucket's
    /// reserved shape), and this rank must be able to replay at all (no tensor
    /// parallelism, a backend with graph support).
    pub(super) fn graph_bucket(&self, rows: &StepRows<'_>) -> Option<usize> {
        let executor = self.graphs.as_ref()?;
        let fits = self.placement.spec.tp <= 1 && self.ctx.capabilities().features.graph_capture;
        if !fits {
            return None;
        }
        executor.graph_bucket(rows, self.instance.cache().page_size())
    }

    /// Records every bucket's graph now, largest first, instead of at first use
    /// ([`GraphConfig::warm`]).
    pub(super) fn warm_graphs(&mut self) {
        let buckets: Vec<usize> = match self.graphs.as_ref() {
            Some(g) if g.is_on() => g.buckets_to_warm().collect(),
            _ => Vec::new(),
        };
        for b in buckets {
            if self.graphs.as_ref().is_none_or(|g| !g.is_on()) || self.ensure_graph(b).is_err() {
                break;
            }
        }
    }

    /// Makes sure `bucket` has a recorded graph, recording it if not. On failure
    /// graphs are turned off for good and the error is returned.
    pub(super) fn ensure_graph(&mut self, bucket: usize) -> Result<()> {
        if self.graphs.as_ref().is_some_and(|g| g.is_recorded(bucket)) {
            return Ok(());
        }
        match self.record(bucket) {
            Ok(()) => Ok(()),
            Err(e) => {
                tracing::warn!(bucket, error = %e, "recording the decode graph failed; decode steps run eagerly from now on");
                if let Some(g) = self.graphs.as_mut() {
                    g.turn_off();
                }
                Err(e)
            }
        }
    }

    /// Runs a decode step by replaying `bucket`'s graph (which [`ensure_graph`](Self::ensure_graph)
    /// has recorded), then picks the tokens, as any step does ([`ModelRunner::drive_step`](super::ModelRunner::drive_step)).
    pub(super) fn run_graph(&mut self, bucket: usize, rows: &StepRows<'_>) -> Result<Vec<SampleOutput>> {
        let executor = self.graphs.as_ref().expect("a bucket was chosen");
        let entry = executor.find_entry(bucket).expect("ensure_graph recorded it");
        let ps = self.instance.cache().page_size();
        let meta = StepMeta::build(entry.layout, &rows.cache, ps as usize, Some(executor.padding()))?;
        entry.upload(&*self.stream, &meta)?;

        // Replay: the same walk over the model an eager step makes, with the
        // recorded roles deciding each unit. The plan is re-prepared in place on
        // entry (inside `forward_in_graph`), so what the graphs read is this step's.
        let arena = self.arena.as_ref().expect("recording sizes the arena");
        let mut replayer = Replayer { stream: &*self.stream, graphs: &entry.graphs, roles: &entry.roles, traces: &entry.traces, at: 0 };
        let picked = self.drive_step(arena, rows, ForwardMode::Graph { slot: entry, meta: &meta, execute: &mut replayer })?;
        replayer.finish()?;
        Ok(picked)
    }

    /// The layout of `bucket`'s packed metadata and an image of it holding nothing
    /// but padding rows.
    fn bucket_meta(&self, bucket: usize) -> Result<(StepLayout, StepMeta)> {
        let executor = self.graphs.as_ref().expect("graphs enabled");
        let state = self.instance.cache().state_pool().is_some();
        let layout = StepLayout { rows: bucket, seqs: bucket, pages: bucket * executor.pages_per_seq(), state };
        let empty = crate::nn::CacheRows::empty(self.instance.cache().append_pool(), state);
        let meta = StepMeta::build(layout, &empty, self.instance.cache().page_size() as usize, Some(executor.padding()))?;
        Ok((layout, meta))
    }

    /// `bucket`'s fixed buffers: the packed metadata and the attention scratch for
    /// its shape, which a graph-stable plan makes independent of the lengths it
    /// will later carry. Nothing is recorded in it yet.
    fn alloc_slot(&self, bucket: usize, layout: StepLayout, meta: &StepMeta) -> Result<GraphBucketEntry> {
        Ok(GraphBucketEntry {
            layout,
            meta: DeviceBuf::new(&self.ctx, std::mem::size_of_val(meta.ints()))?,
            meta_host: self.exec.pinned_scratch(std::mem::size_of_val(meta.ints()))?,
            plan: self.instance.stable_plan(&self.ctx, &self.exec, self.placement.spec, meta.ragged_host(), bucket)?,
            graphs: Vec::new(),
            roles: Vec::new(),
            traces: Vec::new(),
        })
    }

    /// What the largest bucket's graph step needs of the arena, tail included: the
    /// graph-stable stack allocates differently from an eager one (the second
    /// stream's GEMM scratch in decode, say), so the eager shapes do not bound it.
    /// The bucket's buffers are kept for [`record`](Self::record). The executor must
    /// be in sizing mode. Without graphs, nothing.
    pub(super) fn size_graph(&mut self) -> Result<(usize, usize)> {
        let Some(bucket) = self.graphs.as_ref().filter(|g| g.is_on()).and_then(|g| g.largest_bucket()) else {
            return Ok((0, 0));
        };
        let (layout, meta) = self.bucket_meta(bucket)?;
        let entry = self.alloc_slot(bucket, layout, &meta)?;
        // Every row of the bucket picks a token, the worst case for what follows the stack.
        let mut rows = StepRows::empty(self.instance.cache().append_pool(), self.instance.cache().state_pool().is_some());
        rows.sample.sample_rows = (0..bucket).collect();
        let (mut bytes, mut pinned) = (0, 0);
        for mix in super::sizing::SamplerMix::of(bucket) {
            rows.sample.params = mix.params(bucket);
            let counting = self.sizing_arena();
            let frame = counting.frame();
            self.forward_and_sample(&counting, &frame, &rows, ForwardMode::Graph { slot: &entry, meta: &meta, execute: &mut Eager })?;
            drop(frame);
            bytes = bytes.max(counting.high_water());
            pinned = pinned.max(counting.pinned_high_water());
        }
        self.graphs.as_mut().expect("graphs enabled").put_entry(bucket, entry);
        Ok((bytes, pinned))
    }

    /// Records `bucket`: takes its buffers (allocating them if sizing did not), runs
    /// it once to warm lazy state, then records it.
    fn record(&mut self, bucket: usize) -> Result<()> {
        let (layout, meta) = self.bucket_meta(bucket)?;
        let entry = match self.graphs.as_mut().and_then(|g| g.take_entry(bucket)) {
            Some(entry) => entry,
            None => self.alloc_slot(bucket, layout, &meta)?,
        };
        entry.upload(&*self.stream, &meta)?;

        // Run once for real (lazy initialisation must not happen under capture),
        // then record: the walk captures each replayable stretch into a graph and
        // runs the rest, noting where it stood. The stream is drained before each
        // pass's frame drops.
        let arena = self.arena.take().expect("sized when the runner was built");
        let outcome = self.record_passes(&arena, &entry, &meta);
        self.arena = Some(arena);
        let Recorded { graphs, roles, traces } = outcome?;
        let eager = roles.iter().filter(|r| **r == Role::Run).count();
        // With nothing outside the graphs, a replay has nothing to bring back.
        let traces: Vec<Arc<LayerTrace>> = if eager > 0 { traces.into_iter().map(Arc::new).collect() } else { Vec::new() };
        let nodes: usize = graphs.iter().map(|g| g.node_count()).sum();
        tracing::info!(bucket, graphs = graphs.len(), eager_units = eager, nodes, "recorded decode graph");

        self.graphs.as_mut().expect("graphs enabled").put_entry(bucket, GraphBucketEntry { graphs, roles, traces, ..entry });
        Ok(())
    }

    /// The two passes of a recording: one real run, then the walk that captures.
    fn record_passes(&self, arena: &DeviceArena, entry: &GraphBucketEntry, meta: &StepMeta) -> Result<Recorded> {
        {
            let frame = arena.frame();
            let aux = self.fork_aux_exec();
            let cx = self.build_runner_ctx(&aux);
            let ran = self.forward_in_graph(arena, &frame, &cx, entry, meta, &mut Eager);
            self.stream.synchronize()?;
            ran?;
        }
        let capture = self.ctx.graph_capture().ok_or(KernelError::Unsupported { op: "ModelRunner::record", backend: self.ctx.backend_name() })?;
        let mut recorder = Recorder { capture, stream: &*self.stream, active: false, graphs: Vec::new(), roles: Vec::new(), traces: Vec::new() };
        let frame = arena.frame();
        let aux = self.fork_aux_exec();
        let cx = self.build_runner_ctx(&aux);
        match self.forward_in_graph(arena, &frame, &cx, entry, meta, &mut recorder) {
            Ok(_) => {
                // `end` closed the capture, so the stream can be waited on.
                self.stream.synchronize()?;
                recorder.finish()
            }
            Err(e) => {
                recorder.abort();
                let _ = self.stream.synchronize();
                Err(e)
            }
        }
    }

    /// One bucket step's layer stack over the entry's buffers: the same walk over the
    /// model an eager step makes, in `frame` (the caller's, so it outlives the
    /// drain), and its output. `execute_type` decides which units of the stack run
    /// (see [`ExecuteType`]); the embedding before the stack always runs, and the
    /// caller ([`ModelRunner::forward_and_sample`](super::ModelRunner::forward_and_sample))
    /// runs what follows it, in the same `cx`. The scheduler runs when the inputs are
    /// built, before the walk and so before capture begins.
    pub(super) fn forward_in_graph<'f>(
        &self,
        arena: &DeviceArena,
        frame: &'f Frame<'_>,
        cx: &Ctx<'_>,
        entry: &GraphBucketEntry,
        meta: &StepMeta,
        execute_type: &mut dyn ExecuteType,
    ) -> Result<Tensor<'f>> {
        let input = meta.input(entry.meta.ptr(), self.ctx.device());
        let eager_attention = self.graphs.as_ref().is_some_and(|g| g.eager_attention());
        self.instance.forward(arena, frame, cx, &input, PlanSource::Stable { plan: &entry.plan, eager_attention }, execute_type)
    }
}

#[cfg(test)]
mod tests {
    use super::GraphConfig;

    #[test]
    fn buckets_pad_by_at_most_their_step() {
        assert_eq!(GraphConfig::buckets_up_to(4), [1, 2, 4]);
        assert_eq!(GraphConfig::buckets_up_to(1), [1]);
        assert_eq!(GraphConfig::buckets_up_to(20), [1, 2, 4, 8, 16, 20]);
        let b = GraphConfig::buckets_up_to(256);
        assert_eq!(b[..9], [1, 2, 4, 8, 16, 24, 32, 40, 48]);
        assert_eq!(b[b.len() - 4..], [160, 192, 224, 256]);
        for n in 1..=256usize {
            let bucket = *b.iter().find(|&&x| x >= n).unwrap();
            let step = if n < 8 { n } else if n <= 64 { 8 } else if n <= 128 { 16 } else { 32 };
            assert!(bucket - n <= step.max(1), "{n} pads to {bucket}");
        }
    }
}
