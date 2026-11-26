//! Decode steps as replayed CUDA graphs.
//!
//! A decode step issues the same few hundred launches every time, and on a fast
//! device the cost of submitting them rivals the work. With graphs on, the runner
//! records the layer stack ([`Model::forward_with`](crate::nn::Model::forward_with))
//! once per **bucket** (a batch size: 1, 2, 4, 8, ...) and replays it. The embedding
//! before the stack and the post-processing and sampling after it are launched every
//! step, as in an eager step: the step ends in the same [`sample`](super::ModelRunner),
//! logprobs and all. Everything else about a step is unchanged: it is the same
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
//!   replay; a graph-stable plan ([`PagedGraphMode`]) keeps its shape;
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
//! [`ModelRunner::warm_graphs`](super::ModelRunner::warm_graphs). If capture
//! fails the runner logs it and carries on eagerly.
//!
//! Graphs address the activation arena, which is never regrown, so a recording
//! stays valid for the runner's life.

use core::marker::PhantomData;
use std::collections::BTreeMap;
use std::sync::Arc;

use hal_api::backend::DeviceContext;
use hal_api::error::{KernelError, Result};
use hal_api::memory::{Allocation, MemoryKind};
use hal_api::ops::attention::{PagedAttnWorkspace, PagedAttnWorkspaceSizes, PagedGraphMode, PagedPrefillShape};
use hal_api::stream::{ExecutableGraph, GraphCapture, Stream};
use hal_api::tensor::DevicePtr;
use hal_api::PinnedScratch;

use super::step_meta::{Padding, StepLayout, StepMeta};
use super::{Ctx, ModelRunner, SampleOutput, StepRows};
use crate::nn::{Eager, Enter, ExecuteType, KvMeta, PrefillPlan, Replay};
use crate::tensor_mem::{DeviceArena, Frame, LayerTrace, Tensor};

/// Turns decode graphs on for a runner. Leave [`RunnerConfig::graph`](super::RunnerConfig)
/// `None` for eager execution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GraphConfig {
    /// The batch sizes a graph is recorded for, ascending. A step runs on the
    /// smallest bucket that holds it; a batch larger than the last runs eagerly.
    pub buckets: Vec<usize>,
    /// The longest context (tokens) a graph step may carry, which bounds the block
    /// table a bucket reserves room for. A longer sequence runs eagerly.
    pub max_context: usize,
    /// An append-pool page that padding rows write their K/V to. The caller
    /// allocated it (a one-token page table) and keeps that table alive for the
    /// runner's life; no real sequence may use it.
    pub padding_page: u32,
    /// Keep attention out of the recorded graphs even though a decode step could
    /// record it, so that each layer's attention runs eagerly between replayed
    /// segments. A diagnostic that exercises, on decode, the piecewise replay a
    /// prefill step needs; leave `false` otherwise.
    pub eager_attention: bool,
}

impl GraphConfig {
    /// Power-of-two buckets from 1 up to `max_batch`, then `max_batch` itself.
    pub fn buckets_up_to(max_batch: usize) -> Vec<usize> {
        let mut b: Vec<usize> = std::iter::successors(Some(1usize), |&n| n.checked_mul(2)).take_while(|&n| n < max_batch).collect();
        b.push(max_batch.max(1));
        b.dedup();
        b
    }
}

/// An owned device allocation, freed on drop. The stream must be idle by then.
pub(super) struct DeviceBuf {
    ctx: Arc<dyn DeviceContext>,
    alloc: Allocation,
}

impl DeviceBuf {
    fn new(ctx: &Arc<dyn DeviceContext>, bytes: usize) -> Result<Self> {
        let alloc = ctx.allocator().allocate(bytes.max(1), ctx.allocator().preferred_alignment().max(256), MemoryKind::Device)?;
        Ok(Self { ctx: ctx.clone(), alloc })
    }

    fn ptr(&self) -> DevicePtr {
        self.alloc.ptr
    }

    fn workspace(&self, bytes: usize) -> hal_api::memory::Workspace<'_> {
        hal_api::memory::Workspace { ptr: self.alloc.ptr, size: bytes, lifetime: PhantomData }
    }
}

impl Drop for DeviceBuf {
    fn drop(&mut self) {
        // SAFETY: allocated from this context's allocator and released once; the
        // runner synchronizes every step, so no launch still refers to it.
        let _ = unsafe { self.ctx.allocator().deallocate(self.alloc) };
    }
}

/// One bucket: its fixed buffers and, once captured, its graph.
pub(super) struct Slot {
    layout: StepLayout,
    shape: PagedPrefillShape,
    sizes: PagedAttnWorkspaceSizes,
    meta: DeviceBuf,
    meta_host: PinnedScratch,
    plan_int: DeviceBuf,
    plan_float: DeviceBuf,
    plan_host: PinnedScratch,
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

impl Slot {
    /// The attention scratch, which keeps its address for the slot's life.
    fn ws(&self) -> PagedAttnWorkspace<'_> {
        PagedAttnWorkspace {
            device_int: self.plan_int.workspace(self.sizes.device_int_bytes),
            device_float: self.plan_float.workspace(self.sizes.device_float_bytes),
            host_int: self.plan_host.workspace(),
        }
    }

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

/// The runner's graph state.
pub(super) struct Graphs {
    cfg: GraphConfig,
    pad: Padding,
    pages_per_seq: usize,
    slots: BTreeMap<usize, Slot>,
    /// Set when capture failed, so the runner stops trying.
    off: bool,
}

impl Graphs {
    pub(super) fn new(cfg: GraphConfig, page_size: usize) -> Self {
        let pad = Padding { page: cfg.padding_page };
        let pages_per_seq = cfg.max_context.div_ceil(page_size.max(1)).max(1);
        Self { cfg, pad, pages_per_seq, slots: BTreeMap::new(), off: false }
    }

    /// Stops using graphs for good (see [`ModelRunner::ensure_graph`]).
    pub(super) fn turn_off(&mut self) {
        self.off = true;
    }

    /// Device and pinned bytes of every bucket's fixed buffers (the packed
    /// metadata and the attention plan's workspace).
    pub(super) fn buffer_bytes(&self) -> (usize, usize) {
        self.slots.values().fold((0, 0), |(device, pinned), s| {
            (
                device + s.meta.alloc.size + s.plan_int.alloc.size + s.plan_float.alloc.size,
                pinned + s.meta_host.workspace().size + s.plan_host.workspace().size,
            )
        })
    }
}

impl<'w> ModelRunner<'w> {
    /// The bucket a step would run on, or `None` if it must run eagerly.
    pub(super) fn graph_bucket(&self, rows: &StepRows<'_>) -> Option<usize> {
        let g = self.graphs.as_ref().filter(|g| !g.off)?;
        let n = rows.token_ids.len();
        let decode = n > 0
            && n == rows.tables.len()
            && rows.tables.iter().all(|(t, _)| t.tokens() > 1 && t.tokens().div_ceil(self.binding.page_size() as usize) <= g.pages_per_seq)
            && !rows.sample_rows.is_empty();
        let fits = self.spec.tp <= 1 && self.ctx.capabilities().features.graph_capture;
        if !(decode && fits) {
            return None;
        }
        g.cfg.buckets.iter().copied().find(|&b| b >= n)
    }

    /// Records every bucket's graph now, largest first, instead of at first use.
    /// A bucket that cannot be recorded turns graphs off with a warning, and the
    /// runner carries on eagerly.
    pub fn warm_graphs(&mut self) {
        let buckets: Vec<usize> = self.graphs.as_ref().map(|g| g.cfg.buckets.iter().rev().copied().collect()).unwrap_or_default();
        for b in buckets {
            if self.graphs.as_ref().is_none_or(|g| g.off) || self.ensure_graph(b).is_err() {
                break;
            }
        }
    }

    /// Makes sure `bucket` has a recorded graph, recording it if not. On failure
    /// graphs are turned off for good and the error is returned.
    pub(super) fn ensure_graph(&mut self, bucket: usize) -> Result<()> {
        if self.graphs.as_ref().is_some_and(|g| g.slots.get(&bucket).is_some_and(|s| !s.roles.is_empty())) {
            return Ok(());
        }
        match self.record(bucket) {
            Ok(()) => Ok(()),
            Err(e) => {
                tracing::warn!(bucket, error = %e, "recording the decode graph failed; decode steps run eagerly from now on");
                if let Some(g) = self.graphs.as_mut() {
                    g.off = true;
                }
                Err(e)
            }
        }
    }

    /// Runs a decode step by replaying `bucket`'s graph (which [`ensure_graph`](Self::ensure_graph)
    /// has recorded), then draws the tokens.
    pub(super) fn run_graph(&mut self, bucket: usize, rows: &StepRows<'_>) -> Result<Vec<SampleOutput>> {
        let g = self.graphs.as_ref().expect("a bucket was chosen");
        let slot = &g.slots[&bucket];
        let ps = self.binding.page_size();
        let meta = StepMeta::build(slot.layout, rows, ps as usize, Some(g.pad))?;
        slot.upload(&*self.stream, &meta)?;

        // Replay: the same walk over the model an eager step makes, with the
        // recorded roles deciding each unit. The plan is re-prepared in place on
        // entry (inside `step_pass`), so what the graphs read is this step's.
        let arena = self.arena.as_ref().expect("recording sizes the arena");
        let mut replayer = Replayer { stream: &*self.stream, graphs: &slot.graphs, roles: &slot.roles, traces: &slot.traces, at: 0 };
        // The frame's pinned staging is rewound when it drops, so the stream is
        // synchronized before that, on the error path as well.
        let frame = arena.frame();
        let ran = self.replay_step(arena, &frame, slot, &meta, &mut replayer, rows);
        let synced = self.stream.synchronize().map_err(|e| KernelError::DeviceLost {
            device: self.ctx.device(),
            detail: format!("step synchronization failed: {e}"),
        });
        drop(frame);
        let drawn = synced.and(ran)?;
        replayer.finish()?;
        Ok(drawn)
    }

    /// One replayed step's work on the host: the stack, then the post-processing and
    /// the draw over its output.
    fn replay_step(
        &self,
        arena: &DeviceArena,
        frame: &Frame<'_>,
        slot: &Slot,
        meta: &StepMeta,
        replayer: &mut Replayer<'_>,
        rows: &StepRows<'_>,
    ) -> Result<Vec<SampleOutput>> {
        let aux = self.step_aux();
        let cx = self.step_ctx(&aux);
        let h = self.step_pass(arena, frame, &cx, slot, meta, replayer)?;
        self.sample(frame, &cx, &h, &rows.sample_rows, &rows.params)
    }

    /// The layout of `bucket`'s packed metadata and an image of it holding nothing
    /// but padding rows.
    fn bucket_meta(&self, bucket: usize) -> Result<(StepLayout, StepMeta)> {
        let cfg = self.graphs.as_ref().expect("graphs enabled");
        let state = self.binding.state_pool().is_some();
        let layout = StepLayout { rows: bucket, seqs: bucket, pages: bucket * cfg.pages_per_seq, state };
        let empty = StepRows::empty(self.binding.append_pool(), state);
        let meta = StepMeta::build(layout, &empty, self.binding.page_size() as usize, Some(cfg.pad))?;
        Ok((layout, meta))
    }

    /// `bucket`'s fixed buffers: the packed metadata and the attention scratch for
    /// its shape, which a graph-stable plan makes independent of the lengths it
    /// will later carry. Nothing is recorded in it yet.
    fn alloc_slot(&self, bucket: usize, layout: StepLayout, meta: &StepMeta) -> Result<Slot> {
        let ps = self.binding.page_size();
        let probe = KvMeta::from_parts(meta.ragged_host(), [DevicePtr { base: 0, byte_offset: 0 }; 4], ps);
        let mode = Some(PagedGraphMode { uniform_q_len: 1 });
        let shape = PrefillPlan::shape_for(&self.decoder, self.spec, &probe.ragged(), bucket, mode);
        let sizes = self.exec.prepare_paged_prefill_workspace_size(&shape, &probe.ragged())?;
        Ok(Slot {
            layout,
            shape,
            sizes,
            meta: DeviceBuf::new(&self.ctx, std::mem::size_of_val(meta.ints()))?,
            meta_host: self.exec.pinned_scratch(std::mem::size_of_val(meta.ints()))?,
            plan_int: DeviceBuf::new(&self.ctx, sizes.device_int_bytes)?,
            plan_float: DeviceBuf::new(&self.ctx, sizes.device_float_bytes)?,
            plan_host: self.exec.pinned_scratch(sizes.host_int_bytes)?,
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
        let Some(bucket) = self.graphs.as_ref().filter(|g| !g.off).and_then(|g| g.cfg.buckets.last().copied()) else {
            return Ok((0, 0));
        };
        let (layout, meta) = self.bucket_meta(bucket)?;
        let slot = self.alloc_slot(bucket, layout, &meta)?;
        let rows: Vec<usize> = (0..bucket).collect();
        let (mut bytes, mut pinned) = (0, 0);
        for mix in super::sizing::SamplerMix::of(bucket) {
            let params = mix.params(bucket);
            let counting = self.sizing_arena();
            let frame = counting.frame();
            let aux = self.step_aux();
            let cx = self.step_ctx(&aux);
            let h = self.step_pass(&counting, &frame, &cx, &slot, &meta, &mut Eager)?;
            self.sample(&frame, &cx, &h, &rows, &params)?;
            drop(frame);
            bytes = bytes.max(counting.high_water());
            pinned = pinned.max(counting.pinned_high_water());
        }
        self.graphs.as_mut().expect("graphs enabled").slots.insert(bucket, slot);
        Ok((bytes, pinned))
    }

    /// Records `bucket`: takes its buffers (allocating them if sizing did not), runs
    /// it once to warm lazy state, then records it.
    fn record(&mut self, bucket: usize) -> Result<()> {
        let (layout, meta) = self.bucket_meta(bucket)?;
        let slot = match self.graphs.as_mut().and_then(|g| g.slots.remove(&bucket)) {
            Some(slot) => slot,
            None => self.alloc_slot(bucket, layout, &meta)?,
        };
        slot.upload(&*self.stream, &meta)?;

        // Run once for real (lazy initialisation must not happen under capture),
        // then record: the walk captures each replayable stretch into a graph and
        // runs the rest, noting where it stood. The stream is drained before each
        // pass's frame drops.
        let arena = self.arena.take().expect("sized when the runner was built");
        let outcome = self.record_passes(&arena, &slot, &meta);
        self.arena = Some(arena);
        let Recorded { graphs, roles, traces } = outcome?;
        let eager = roles.iter().filter(|r| **r == Role::Run).count();
        // With nothing outside the graphs, a replay has nothing to bring back.
        let traces: Vec<Arc<LayerTrace>> = if eager > 0 { traces.into_iter().map(Arc::new).collect() } else { Vec::new() };
        let nodes: usize = graphs.iter().map(|g| g.node_count()).sum();
        tracing::info!(bucket, graphs = graphs.len(), eager_units = eager, nodes, "recorded decode graph");

        let g = self.graphs.as_mut().expect("graphs enabled");
        g.slots.insert(bucket, Slot { graphs, roles, traces, ..slot });
        Ok(())
    }

    /// The two passes of a recording: one real run, then the walk that captures.
    fn record_passes(&self, arena: &DeviceArena, slot: &Slot, meta: &StepMeta) -> Result<Recorded> {
        {
            let frame = arena.frame();
            let aux = self.step_aux();
            let cx = self.step_ctx(&aux);
            let ran = self.step_pass(arena, &frame, &cx, slot, meta, &mut Eager);
            self.stream.synchronize()?;
            ran?;
        }
        let capture = self.ctx.graph_capture().ok_or(KernelError::Unsupported { op: "ModelRunner::record", backend: self.ctx.backend_name() })?;
        let mut recorder = Recorder { capture, stream: &*self.stream, active: false, graphs: Vec::new(), roles: Vec::new(), traces: Vec::new() };
        let frame = arena.frame();
        let aux = self.step_aux();
        let cx = self.step_ctx(&aux);
        match self.step_pass(arena, &frame, &cx, slot, meta, &mut recorder) {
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

    /// One bucket step's layer stack over the slot's buffers: the same walk over the
    /// model an eager step makes, in `frame` (the caller's, so it outlives the
    /// drain), and its output. `execute_type` decides which units of the stack run
    /// (see [`ExecuteType`]); the embedding before the stack always runs, and the
    /// caller runs what follows it, the post-processing and the draw, in the same
    /// `cx`. The scheduler runs when the inputs are built, before the walk and so before
    /// capture begins.
    fn step_pass<'f>(
        &self,
        arena: &DeviceArena,
        frame: &'f Frame<'_>,
        cx: &Ctx<'_>,
        slot: &Slot,
        meta: &StepMeta,
        execute_type: &mut dyn ExecuteType,
    ) -> Result<Tensor<'f>> {
        let views = meta.views(slot.meta.ptr(), self.ctx.device());
        let kvm = self.kv_meta(meta, &views);
        let plan = PrefillPlan::over(slot.shape, slot.ws());
        let eager_attention = self.graphs.as_ref().is_some_and(|g| g.cfg.eager_attention);
        let fb = self.forward_batch(meta, &views, kvm, plan).with_eager_attention(eager_attention);
        let rows = meta.layout().rows;
        let inputs = fb.inputs(cx)?;
        let hidden = self.embed_input(frame, cx, &views, rows)?;
        self.model.forward_with(hidden, arena, cx, &inputs, execute_type)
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
    /// comes from the layer's recorded frame (see [`Slot`]'s `traces`).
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
/// one graph, the rest run, and each unit's [`Role`] is noted in order.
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
/// what the skipped units before it made.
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
