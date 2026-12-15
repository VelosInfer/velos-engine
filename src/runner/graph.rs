//! Recording and replay of the layer stack for a step strategy.
//!
//! Each bucket has fixed metadata addresses and token rows. Full graphs capture
//! the stack for all-decode batches and single-request prefills. Other prefills
//! and mixed batches replay token-wise segments between direct launches.
//! Embedding precedes the stack. Post-processing and sampling follow it.
//!
//! Before replay the runner uploads token IDs, positions, cache slots, ragged
//! attention tables and state slots to the bucket's metadata buffer. It prepares
//! the attention plan in shared resident workspace. Full graphs also keep the
//! physical request count and launch bounds fixed. Each padding request writes
//! KV to the reserved page and uses no recurrent state.
//!
//! Startup records the buckets against the sized activation arena, whose
//! addresses remain stable for the runner's lifetime.

use std::sync::Arc;

use hal_api::error::{KernelError, Result};
use hal_api::stream::{ExecutableGraph, GraphCapture, Stream};
use hal_api::PinnedScratch;

use super::{Ctx, ModelRunner, StepForward, StepRows};
use crate::nn::{Inputs, Model, Padding, SegmentPolicy, StepLayout, StepMeta};
use hal_api::ops::attention::PagedGraphMode;
use crate::tensor_mem::{DeviceArena, DeviceBuf, LayerTrace, Tensor};

/// Fixed metadata and the optional recording for one strategy.
pub(super) struct GraphSlot {
    pub(super) layout: StepLayout,
    pub(super) attention: Option<PagedGraphMode>,
    pub(super) meta: DeviceBuf,
    meta_host: PinnedScratch,
    pub(super) recording: Option<Recorded>,
}

impl GraphSlot {
    pub(super) fn fits(&self, actual: &StepLayout, lens: &[usize]) -> bool {
        let Some(dummy) = self.layout.padding_requests(actual) else { return false };
        let Some(mode) = self.attention else { return true };
        let q = mode.uniform_q_len as usize;
        actual.seqs + dummy == self.layout.seqs && (q == 0 || lens.iter().all(|&n| n == q))
    }

    pub(super) fn bytes(&self) -> (usize, usize) {
        (self.meta.size(), self.meta_host.workspace().size)
    }
    /// Copies `meta` into the pinned mirror and enqueues its upload on `stream`.
    /// The mirror may be rewritten once the step has synchronized.
    pub(super) fn upload(&self, stream: &dyn Stream, meta: &StepMeta) -> Result<()> {
        let bytes = std::mem::size_of_val(meta.ints());
        let host = self.meta_host.workspace();
        debug_assert!(host.size >= bytes);
        // SAFETY: `host` is a pinned allocation of at least `bytes` that no copy
        // is still reading (the previous step synchronized).
        unsafe {
            core::ptr::copy_nonoverlapping(
                meta.ints().as_ptr() as *const u8,
                host.ptr.base as *mut u8,
                bytes,
            )
        };
        stream.copy_h2d(self.meta.ptr(), host.ptr, bytes)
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
    /// comes from the layer's recorded frame (see [`Recorded`]'s `traces`).
    Run,
}

/// What a recording pass leaves for the replays of its bucket.
pub(super) struct Recorded {
    graphs: Vec<Box<dyn ExecutableGraph>>,
    roles: Vec<Role>,
    /// One per layer, in order.
    traces: Vec<Arc<LayerTrace>>,
}

/// Captures consecutive replayable segments and records their roles and frame checkpoints.
pub(super) struct Recorder<'c> {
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

    fn finish(self) -> Recorded {
        let traces = if self.roles.contains(&Role::Run) {
            self.traces.into_iter().map(Arc::new).collect()
        } else {
            Vec::new()
        };
        Recorded { graphs: self.graphs, roles: self.roles, traces }
    }

    /// Gives up a capture in progress, after an error.
    fn abort(&mut self) {
        if self.active {
            self.active = false;
            let _ = self.capture.abort_capture(self.stream);
        }
    }

    fn enter(&mut self, capture: bool) -> Result<()> {
        match capture {
            true if !self.active => {
                self.capture.begin_capture(self.stream)?;
                self.active = true;
                // The graph is kept when the stretch closes, so it will be the next one.
                self.roles.push(Role::Launch(self.graphs.len()));
            }
            true => self.roles.push(Role::Skip),
            false => {
                self.close()?;
                self.roles.push(Role::Run);
            }
        }
        Ok(())
    }

    pub(super) fn record_stack<'f>(
        &mut self,
        model: &Model<'_>,
        h: Tensor<'f>,
        arena: &DeviceArena,
        cx: &Ctx<'_>,
        inputs: &Inputs<'_>,
    ) -> Result<Tensor<'f>> {
        for segments in model.layer_segments() {
            let frame = arena.frame_recording();
            for (index, segment) in segments.enumerate() {
                frame.checkpoint(index);
                self.enter(inputs.segment_replayable(&segment.capture_profile()))?;
                segment.run(&h, &frame, cx, inputs)?;
            }
            self.traces.extend(frame.take_trace());
        }
        self.close()?;
        Ok(h)
    }
}

impl Recorded {
    /// Apply the recorded roles in order and restore the frame before any segment
    /// the strategy runs between graphs.
    pub(super) fn replay<'f>(
        &self,
        model: &Model<'_>,
        h: Tensor<'f>,
        arena: &DeviceArena,
        cx: &Ctx<'_>,
        inputs: &Inputs<'_>,
        stream: &dyn Stream,
    ) -> Result<Tensor<'f>> {
        let mismatch = || KernelError::Internal("the units of this step do not match the recorded graph".into());
        let mut roles = self.roles.iter();
        if !self.traces.is_empty() && self.traces.len() != model.n_layers() {
            return Err(mismatch());
        }
        for (layer, segments) in model.layer_segments().enumerate() {
            let frame = match self.traces.get(layer) {
                Some(trace) => arena.frame_replaying(trace.clone()),
                None => arena.frame(),
            };
            for (index, segment) in segments.enumerate() {
                // Captured segments also have allocation checkpoints. Restore
                // their anchors so the next eager segment can skip the bytes
                // allocated by the intervening graph without hiding drift in
                // a segment that actually ran. Full-stack graphs have no trace.
                if !self.traces.is_empty() {
                    frame.resume(index)?;
                }
                match (roles.next(), inputs.segment_replayable(&segment.capture_profile())) {
                    (Some(Role::Launch(graph)), true) => {
                        self.graphs.get(*graph).ok_or_else(mismatch)?.launch(stream)?;
                    }
                    (Some(Role::Skip), true) => {}
                    (Some(Role::Run), false) => {
                        segment.run(&h, &frame, cx, inputs)?;
                    }
                    _ => return Err(mismatch()),
                }
            }
        }
        if roles.next().is_some() {
            return Err(mismatch());
        }
        Ok(h)
    }
}

impl ModelRunner<'_> {
    pub(super) fn warm_graphs(&mut self) -> Result<()> {
        let mut indices: Vec<_> = (0..self.target().strategies.entries.len()).collect();
        indices.sort_by_key(|&i| std::cmp::Reverse(self.target().strategies.entries[i].spec.shape.max_requests));
        for index in indices {
            self.ensure_recorded(index)?;
        }
        Ok(())
    }

    /// Sizing installs a slot only for strategies the backend can record.
    pub(super) fn ensure_recorded(&mut self, index: usize) -> Result<()> {
        let strategy = &self.target().strategies.entries[index];
        let Some(slot) = &strategy.slot else { return Ok(()) };
        if slot.recording.is_some() {
            return Ok(());
        }
        match self.record(slot, &strategy.spec) {
            Ok(recording) if recording.graphs.is_empty() => self.targets[self.current].strategies.entries[index].slot = None,
            Ok(recording) => {
                self.targets[self.current].strategies.entries[index].slot.as_mut().unwrap().recording = Some(recording);
            }
            Err(e @ KernelError::DeviceLost { .. }) => return Err(e),
            Err(e) => {
                tracing::warn!(target = ?self.target().id, strategy = index, error = %e, "strategy capture failed, running its segments directly");
                self.targets[self.current].strategies.entries[index].slot = None;
            }
        }
        Ok(())
    }

    fn padding_meta(&self, layout: &StepLayout, padding: &Padding) -> Result<StepMeta> {
        let rows = crate::nn::CacheRows::default();
        self.instance.prepare_cache_step(&rows, layout, Some(padding))
    }

    /// Measure each capturable shape with its own planning parameters and fixed addresses.
    pub(super) fn size_recordings(&mut self) -> (usize, usize) {
        let Some((_, padding)) = self.padding.as_ref() else { return (0, 0) };
        let padding = padding.clone();
        let mut peak = (0, 0);
        for index in 0..self.target().strategies.entries.len() {
            let spec = &self.target().strategies.entries[index].spec;
            let Some(capture) = spec.capture_shape(self.limits) else {
                continue;
            };
            match self.size_recording(spec, capture, &padding) {
                Ok((slot, device, pinned)) => {
                    self.targets[self.current].strategies.entries[index].slot = Some(slot);
                    peak = (peak.0.max(device), peak.1.max(pinned));
                }
                Err(e) => tracing::warn!(target = ?self.target().id, strategy = index, error = %e, "strategy sizing failed, running its segments directly"),
            }
        }
        peak
    }

    fn size_recording(&self, spec: &super::StrategySpec, capture: super::CaptureShape, padding: &Padding) -> Result<(GraphSlot, usize, usize)> {
        let shape = &spec.shape;
        let empty = crate::nn::CacheRows::default();
        let layout = self.instance.capture_layout(capture.rows, capture.requests, shape.max_requests,
            shape.max_context.min(self.limits.max_context));
        let meta = self.padding_meta(&layout, padding)?;
        let bytes = std::mem::size_of_val(meta.ints());
        let slot = GraphSlot {
            layout, attention: capture.attention, meta: DeviceBuf::new(&self.ctx, bytes)?,
            meta_host: self.target().exec.pinned_scratch(bytes)?, recording: None,
        };
        let step = StepForward {
            meta: &meta, slot: Some(&slot), segment_policy: spec.segment_policy,
        };
        let mut rows = StepRows::empty(empty);
        rows.sample.sample_rows = (0..shape.max_requests).collect();
        let (mut device, mut pinned) = (0, 0);
        for mix in super::sizing::SamplerMix::of(shape.max_requests) {
            rows.sample.params = mix.params(shape.max_requests);
            let counting = self.sizing_arena();
            let frame = counting.frame();
            self.forward_and_sample(&counting, &frame, &rows, &step)?;
            drop(frame);
            device = device.max(counting.high_water());
            pinned = pinned.max(counting.pinned_high_water());
        }
        Ok((slot, device, pinned))
    }

    fn record(&self, slot: &GraphSlot, spec: &super::StrategySpec) -> Result<Recorded> {
        let padding = &self.padding.as_ref().expect("capture has reserved padding").1;
        let meta = self.padding_meta(&slot.layout, padding)?;
        if let Err(e) = slot.upload(&*self.target().stream, &meta) {
            self.target().stream.synchronize()?;
            return Err(e);
        }
        let arena = self.arena.as_ref().expect("sized before recording");
        let recording = self.record_passes(arena, slot, &meta, spec.segment_policy)?;
        tracing::info!(target = ?self.target().id, rows = slot.layout.rows, graphs = recording.graphs.len(), "recorded strategy");
        Ok(recording)
    }

    /// The two passes of a recording: one real run, then the walk that captures.
    fn record_passes(
        &self,
        arena: &DeviceArena,
        entry: &GraphSlot,
        meta: &StepMeta,
        segment_policy: SegmentPolicy,
    ) -> Result<Recorded> {
        let step = StepForward { slot: Some(entry), meta, segment_policy };
        {
            let frame = arena.frame();
            let aux = self.fork_aux_exec();
            let cx = self.build_runner_ctx(aux.as_ref());
            let warmup = self.forward_stack(arena, &frame, &cx, &step, None);
            self.target().stream.synchronize()?;
            warmup?;
        }
        let capture = self.ctx.graph_capture().ok_or(KernelError::Unsupported {
            op: "ModelRunner::record",
            backend: self.ctx.backend_name(),
        })?;
        let mut recorder = Recorder {
            capture,
            stream: &*self.target().stream,
            active: false,
            graphs: Vec::new(),
            roles: Vec::new(),
            traces: Vec::new(),
        };
        let frame = arena.frame();
        let aux = self.fork_aux_exec();
        let cx = self.build_runner_ctx(aux.as_ref());
        let capture_result = self.forward_stack(arena, &frame, &cx, &step, Some(&mut recorder));
        if let Err(error) = capture_result {
            recorder.abort();
            let _ = self.target().stream.synchronize();
            return Err(error);
        }
        self.target().stream.synchronize()?;
        Ok(recorder.finish())
    }
}
