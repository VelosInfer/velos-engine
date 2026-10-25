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
//! # Bringup stubs
//!
//! There is no embedding or `lm_head` yet: the hidden state enters the stack
//! zero-filled and sampling returns token 0. Use `execute_with_hidden` for a
//! forward with explicit, prepared activations. Both are host-side placeholders
//! placeholders; the step protocol around them is real.

mod kv_binding;

pub use kv_binding::KvBinding;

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
use crate::nn::{
    CacheSlot, Ctx, ForwardBatch, KvCacheInputs, KvMeta, LinearAttnInputs, Model, ParallelSpec, PrefillPlan,
};
use crate::tensor_mem::{DeviceArena, Frame, Tensor};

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
}

impl SamplingParams {
    /// Argmax decoding.
    pub const fn greedy() -> Self {
        Self { temperature: 0.0, top_k: 0, top_p: 1.0 }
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
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StepOutput {
    /// The sampled token, for sequences that asked for one.
    pub sampled: Vec<Option<u32>>,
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
        let stream = ctx.default_stream().clone();
        let exec = Executor::new(ctx.clone(), stream.clone());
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
            spec: cfg.spec,
            comm: cfg.comm,
            act: cfg.act,
            decoder: model_cfg.decoder,
            model,
            binding,
            arena: None,
            zeros,
        })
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

    fn execute_inner(&mut self, batch: &StepBatch<'_>, hidden: Option<&[u8]>) -> Result<StepOutput> {
        let rows = StepRows::build(batch, &self.binding)?;
        let expected = rows.slots.len() * self.decoder.hidden * self.act.size_bytes();
        if hidden.is_some_and(|h| h.len() != expected) {
            return Err(invalid("ModelRunner::execute_with_hidden", format!("expected {expected} hidden bytes")));
        }

        // 1) Sizing pass: same forward, no launches, placeholder pointers.
        self.exec.set_sizing(true);
        let measured = {
            let align = self.ctx.allocator().preferred_alignment();
            let mut counting = DeviceArena::counting(self.ctx.device(), align);
            let walked = self.forward(&counting.frame(), &rows, hidden);
            walked.map(|()| counting.high_water())
        };
        self.exec.set_sizing(false);
        let bytes = measured?;

        // Regrow only when this step needs more than any before it. Every
        // earlier step has drained (see above), so the old slab is idle and is
        // dropped before the new one is taken, keeping the peak at one arena.
        if self.arena.as_ref().is_none_or(|a| a.capacity() < bytes) {
            self.arena = None;
            self.arena = Some(DeviceArena::with_capacity(self.ctx.clone(), bytes)?);
        }

        // 2) Fresh sequences start from zero state. Enqueued ahead of the
        // forward on the same stream, so the first GDN launch sees it cleared.
        self.clear_fresh_state(batch)?;

        // 3) Real pass. The arena is taken out for the call so the frame's
        // `&mut` does not overlap the `&self` the forward reads, and put back
        // before the result is inspected so an error does not lose it.
        let mut arena = self.arena.take().expect("sized above");
        let ran = self.forward(&arena.frame(), &rows, hidden);
        self.arena = Some(arena);
        ran?;

        // Bringup stub: no lm_head yet, so every requested sample is token 0.
        let sampled = batch.seqs.iter().map(|s| s.sample.map(|_| 0)).collect();
        Ok(StepOutput { sampled })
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
    /// workspace, the activations — comes from `frame`, so the sizing pass
    /// counts it. The real pass returns only once the stream has drained.
    fn forward(&self, frame: &Frame<'_>, rows: &StepRows<'_>, input: Option<&[u8]>) -> Result<()> {
        let exec = &self.exec;
        let cx = Ctx { exec, spec: self.spec, comm: self.comm.as_deref(), capabilities: self.ctx.capabilities() };
        let b = &self.binding;

        let (positions, _pos_pin) = stage_i32(frame, exec, &rows.positions)?;
        let kvm = KvMeta::from_tables(frame, exec, &rows.tables, b.append_pool(), b.page_size())?;
        let plan = PrefillPlan::new(frame, exec, &self.decoder, self.spec, &kvm.ragged(), kvm.total_rows())?;
        let kv = KvCacheInputs { stream: &*self.stream, slots: &rows.slots, layers: b.attn_layers() };
        let mut fb = ForwardBatch::new(positions.as_ref(), kvm, plan).with_kv(kv);

        // The state slots' device copy and its staging, kept alive to the end
        // of the forward like `_pos_pin`.
        let state = rows.state_slots.as_deref().map(|host| stage_i32(frame, exec, host)).transpose()?;
        if let (Some(host), Some((dev, _))) = (rows.state_slots.as_deref(), &state) {
            fb = fb.with_linear(LinearAttnInputs {
                slots_host: host,
                slots: dev.ptr(),
                pool_size: b.pool_size(),
                layers: b.linear_layers(),
            });
        }

        // No embedding yet: accept prepared activations, or use a defined zero
        // input for the token-only bringup path. Never read uninitialized memory.
        let mut hidden = frame.tensor(self.act, &[rows.slots.len(), self.decoder.hidden]);
        let bytes = rows.slots.len() * self.decoder.hidden * self.act.size_bytes();
        let hidden_pin = exec.pinned_scratch(bytes)?;
        let dst = hidden_pin.workspace().ptr.base as *mut u8;
        // SAFETY: pinned host memory has at least `bytes` writable bytes, and
        // this upload's staging remains alive until the stream drains below.
        unsafe {
            match input {
                Some(data) => core::ptr::copy_nonoverlapping(data.as_ptr(), dst, bytes),
                None => core::ptr::write_bytes(dst, 0, bytes),
            }
        }
        exec.copy_h2d(hidden.as_mut(), hidden_pin.workspace())?;
        let ran = fb.with_inputs(&cx, |inputs| self.model.forward(hidden, frame, &cx, inputs).map(drop));

        // `PinnedScratch` frees without waiting, and the uploads above read the
        // staging buffers asynchronously — so the real pass drains the stream
        // before they drop at the end of this scope, error or not. Sizing
        // enqueued nothing.
        if !exec.is_sizing() {
            self.stream.synchronize()?;
        }
        ran
    }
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

/// Allocate a device `[data.len()]` i32 tensor and seed it from `data` through
/// a host-pinned buffer, returned so the caller keeps it alive until the stream
/// has drained (the same staging as `KvMeta`'s). Under sizing the upload is
/// vetoed and the placeholder never dereferenced.
fn stage_i32<'f>(frame: &'f Frame<'_>, exec: &Executor, data: &[i32]) -> Result<(Tensor<'f>, PinnedScratch)> {
    let mut dev = frame.tensor(DType::I32, &[data.len()]);
    let pin = exec.pinned_scratch(core::mem::size_of_val(data))?;
    // SAFETY: HostPinned memory is host-addressable (its contract) and `pin` is
    // sized for at least `data.len()` i32.
    unsafe {
        core::ptr::copy_nonoverlapping(data.as_ptr(), pin.workspace().ptr.base as *mut i32, data.len());
    }
    exec.copy_h2d(dev.as_mut(), pin.workspace())?;
    Ok((dev, pin))
}

fn invalid(op: &'static str, detail: String) -> KernelError {
    KernelError::InvalidArgument { op, detail }
}
