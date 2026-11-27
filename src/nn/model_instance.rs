//! A model as one rank runs it: the layer stack plus everything around it that
//! differs from model to model, so the runner (which only drives steps) never
//! names an operator or a cache layout.
//!
//! What a [`ModelInstance`] owns and does for a step:
//!
//! - the **cache binding** ([`KvBinding`]): which KV and state operands each layer
//!   reads, composed from the cache manager's pools for this model's layers;
//! - the **step inputs**: from the views of the packed step buffer ([`StepInput`]) it
//!   builds the attention batch, its plan scratch and the state the layers bind;
//! - the **embedding** of the token ids (a vocabulary-parallel gather under TP) and
//!   the **token check** against the embedding table;
//! - the **fresh-state clearing** of recurrent layers for sequences starting anew;
//! - running the **layer stack** ([`ModelInstance::forward`]).
//!
//! It is a concrete type today, since one family (Qwen3.5) exists; the methods are
//! the list a second family with other inputs (another cache layout, no recurrent
//! state, a different embedding) would implement behind a trait.

use hal_api::backend::DeviceContext;
use hal_api::dtype::DType;
use hal_api::error::{KernelError, Result};
use hal_api::stream::Stream;
use hal_api::tensor::{DevicePtr, TensorRef};
use hal_api::{Executor, PinnedScratch};

use super::blocks::all_reduce;
use super::{
    Ctx, ExecuteType, ForwardBatch, KvBinding, KvCacheInputs, KvMeta, LinearAttnInputs, Model, ParallelSpec, Placement, PlanSizes, PostProcess,
    StablePlan,
};
use crate::config::{DecoderConfig, ModelConfig};
use crate::kv_cache::{KvCacheManager, KvPageTable};
use crate::tensor_mem::{DeviceArena, Frame, Tensor};

/// Views into one step's packed metadata buffer once it sits on the device (see
/// the runner's `StepMeta`).
pub struct StepViews<'a> {
    /// `[rows]` token ids.
    pub token_ids: TensorRef<'a>,
    /// `[rows]` absolute positions.
    pub positions: TensorRef<'a>,
    /// `[rows, 2]` `(page, slot)` each row's K/V is written to.
    pub cache_slots: TensorRef<'a>,
    pub qo_indptr: DevicePtr,
    pub page_indptr: DevicePtr,
    pub last_page_len: DevicePtr,
    pub page_indices: DevicePtr,
    /// `[seqs]` state slot of each sequence; `None` without linear attention.
    pub state_slots: Option<DevicePtr>,
}

/// What a step hands the model: the device views of its packed metadata and the
/// host copies the attention scheduler and the state ops read.
pub struct StepInput<'a> {
    pub views: StepViews<'a>,
    /// `(qo_indptr, kv_page_indptr, kv_last_page_len)` on the host, padding included.
    pub ragged_host: (Vec<i32>, Vec<i32>, Vec<i32>),
    /// The state slot of every sequence, padding included; `None` without
    /// linear attention.
    pub state_slots_host: Option<&'a [i32]>,
    /// Token rows in the step (padding included).
    pub rows: usize,
}

/// Where a step's attention plan keeps its scratch.
#[derive(Clone, Copy)]
pub enum PlanSource<'a> {
    /// In the step's frame, sized by the model's bound for any step.
    Frame,
    /// In a graph bucket's fixed scratch, so a recorded launch finds it in place.
    /// `eager_attention` keeps attention out of the recorded graphs.
    Stable { plan: &'a StablePlan, eager_attention: bool },
}

/// What a [`ModelInstance`] is bound for.
pub struct InstanceConfig<'a> {
    /// The model's common config: its layers and attention shape.
    pub cfg: &'a ModelConfig,
    /// This rank's place in the parallel layout.
    pub placement: Placement,
    /// Activation dtype, also the KV cache's.
    pub act: DType,
    /// The largest step: the most token rows, sequences and context it may carry,
    /// which the attention plan's scratch bound is taken for.
    pub max_tokens: usize,
    pub max_seqs: usize,
    pub max_context: usize,
}

/// A model bound to one rank's cache and shape.
pub struct ModelInstance<'w> {
    model: Model<'w>,
    binding: KvBinding,
    decoder: DecoderConfig,
    act: DType,
    /// Attention plan scratch enough for any step within the limits; every eager
    /// step takes this much from its frame, so the arena is sized for it.
    plan_bound: PlanSizes,
    /// A zero-filled host-pinned buffer as large as the largest state slab: the
    /// source a fresh sequence's state is cleared from (there is no memset op).
    /// Never written after construction, so it is safe to keep reusing while
    /// earlier copies from it are still in flight. `None` without linear attention.
    zeros: Option<PinnedScratch>,
}

impl<'w> ModelInstance<'w> {
    /// Binds `model` to `kv`'s pools (see [`KvBinding::new`] for the wiring checks,
    /// which panic) and prepares what its steps share.
    pub fn bind(
        ctx: &std::sync::Arc<dyn DeviceContext>,
        exec: &Executor,
        model: Model<'w>,
        kv: &KvCacheManager,
        c: &InstanceConfig<'_>,
    ) -> Result<Self> {
        let binding = KvBinding::new(c.cfg, kv, c.placement.spec, c.act, ctx.device());
        // Every slot's slabs have the same sizes, so slot 0 tells the largest.
        let zeros = match binding.state_slabs(0).map(|(_, bytes)| bytes).max() {
            Some(bytes) => {
                let pin = exec.pinned_scratch(bytes)?;
                let ws = pin.workspace();
                // SAFETY: HostPinned memory is host-addressable (its contract),
                // `ws.size` bytes long, and nothing has been enqueued against it yet.
                unsafe { core::ptr::write_bytes(ws.ptr.base as *mut u8, 0, ws.size) };
                Some(pin)
            }
            None => None,
        };
        let plan_bound = PlanSizes::ceiling(exec, &c.cfg.decoder, c.placement.spec, c.max_tokens, c.max_seqs, c.max_context)?;
        Ok(Self { model, binding, decoder: c.cfg.decoder, act: c.act, plan_bound, zeros })
    }

    /// The cache geometry a step is laid out for: page size, the pools a table's
    /// pages are read from, and the pages a graph's padding rows take.
    pub fn cache(&self) -> &KvBinding {
        &self.binding
    }

    /// The final norm and `lm_head` that follow the stack.
    pub fn post(&self) -> &PostProcess<'w> {
        self.model.post()
    }

    /// The vocabulary the embedding table covers, across the `tp` ranks.
    pub fn vocab(&self, spec: ParallelSpec) -> usize {
        self.model.embed().desc.shape.dims[0] * spec.tp.max(1) as usize
    }

    /// The attention scratch of a graph bucket of `rows` one-token sequences laid
    /// out as `ragged_host` says.
    pub fn stable_plan(
        &self,
        ctx: &std::sync::Arc<dyn DeviceContext>,
        exec: &Executor,
        spec: ParallelSpec,
        ragged_host: (Vec<i32>, Vec<i32>, Vec<i32>),
        rows: usize,
    ) -> Result<StablePlan> {
        let probe = KvMeta::host_only(ragged_host, self.binding.page_size());
        StablePlan::decode(ctx, exec, &self.decoder, spec, &probe, rows)
    }

    /// Rejects a token id the embedding table has no row for, and a table that
    /// does not fit the activations. The ids are read on the device, which cannot
    /// report them, so this is the one place they are checked.
    pub fn check_tokens(&self, token_ids: &[u32], spec: ParallelSpec) -> Result<()> {
        const OP: &str = "ModelInstance::embed";
        let d = &self.model.embed().desc;
        let (local, width) = (d.shape.dims[0], d.shape.dims[1]);
        if d.dtype != self.act || width != self.decoder.hidden {
            return Err(invalid(OP, format!("embedding {:?} [{local}, {width}] does not match {:?} hidden {}", d.dtype, self.act, self.decoder.hidden)));
        }
        let vocab = local * spec.tp.max(1) as usize;
        match token_ids.iter().find(|&&id| id as usize >= vocab) {
            Some(id) => Err(invalid(OP, format!("token id {id} is outside the {vocab}-entry vocabulary"))),
            None => Ok(()),
        }
    }

    /// Zeroes every state slab of each of `fresh` (the tables of sequences that
    /// start anew this step). No-op without linear attention.
    ///
    /// There is no memset op, so each slab is a host-to-device copy from the
    /// pinned zero buffer; `zeros` is never written again, so the copies may all
    /// be in flight at once.
    pub fn clear_fresh_state(&self, stream: &dyn Stream, fresh: &[&KvPageTable]) -> Result<()> {
        let (Some(pool), Some(zeros)) = (self.binding.state_pool(), self.zeros.as_ref()) else {
            return Ok(());
        };
        let src = zeros.workspace().ptr;
        for table in fresh {
            let slot = table.pages(pool)[0];
            for (dst, bytes) in self.binding.state_slabs(slot) {
                stream.copy_h2d(dst, src, bytes)?;
            }
        }
        Ok(())
    }

    /// The layer stack over `input`, in `frame`: the attention batch (with its plan
    /// scratch from `plan`) and the cache and state the layers read, the embedding
    /// of the token ids, then the stack, of which `execute` says which units run
    /// (see [`ExecuteType`]). Its output is `[rows, hidden]`. The attention
    /// scheduler runs when the inputs are built, before the walk, so before any
    /// capture begins.
    pub fn forward<'f>(
        &self,
        arena: &DeviceArena,
        frame: &'f Frame<'_>,
        cx: &Ctx<'_>,
        input: &StepInput<'_>,
        plan: PlanSource<'_>,
        execute: &mut dyn ExecuteType,
    ) -> Result<Tensor<'f>> {
        let (v, b) = (&input.views, &self.binding);
        let kvm = KvMeta::from_parts(
            input.ragged_host.clone(),
            [v.qo_indptr, v.page_indptr, v.page_indices, v.last_page_len],
            b.page_size(),
        );
        let fb = match plan {
            PlanSource::Frame => ForwardBatch::in_frame(frame, &self.decoder, cx.spec, self.plan_bound, v.positions, kvm),
            PlanSource::Stable { plan, eager_attention } => ForwardBatch::on_stable(v.positions, kvm, plan).with_eager_attention(eager_attention),
        };
        let fb = fb.with_kv(KvCacheInputs { slots: v.cache_slots, layers: b.attn_layers() });
        let fb = match (input.state_slots_host, v.state_slots) {
            (Some(host), Some(dev)) => {
                fb.with_linear(LinearAttnInputs { slots_host: host, slots: dev, pool_size: b.pool_size(), layers: b.linear_layers() })
            }
            _ => fb,
        };
        let inputs = fb.inputs(cx)?;
        let hidden = self.embed(frame, cx, &input.views, input.rows)?;
        self.model.forward_with(hidden, arena, cx, &inputs, execute)
    }

    /// The layer stack's input, `[tokens, hidden]`.
    ///
    /// The tokens are embedded by a device-side gather over `views.token_ids`, so
    /// the launch does not depend on their values, and it runs every step, outside
    /// any graph. Under TP each rank holds a vocab slice: ids it lacks come out as
    /// zero rows, and the sum across ranks fills them in exactly.
    fn embed<'f>(&self, frame: &'f Frame<'_>, cx: &Ctx<'_>, views: &StepViews<'_>, tokens: usize) -> Result<Tensor<'f>> {
        let exec = cx.exec;
        let embed = self.model.embed();
        let mut hidden = frame.tensor(self.act, &[tokens, self.decoder.hidden]);
        let tp = |op| cx.groups.tp.ok_or_else(|| invalid(op, format!("tp={} without a communicator", cx.spec.tp)));
        let first = match cx.spec.tp {
            0 | 1 => 0,
            _ => tp("ModelInstance::embed")?.rank() as usize * embed.desc.shape.dims[0],
        };
        exec.embedding(hidden.as_mut(), embed, views.token_ids, first as u32)?;
        if cx.spec.tp > 1 { all_reduce(exec, tp("ModelInstance::embed")?, hidden) } else { Ok(hidden) }
    }
}

fn invalid(op: &'static str, detail: String) -> KernelError {
    KernelError::InvalidArgument { op, detail }
}
