//! The one engine-side abstraction: a composable [`Module`], plus the ambient
//! [`Ctx`] and the per-forward [`Inputs`] threaded to each. Module bodies call
//! `hal_api::Executor` directly — there is no per-op wrapper layer.

use hal_api::error::Result;
use hal_api::ops::attention::{PagedPrefillShape, PagedRagged};
use hal_api::tensor::{DevicePtr, TensorRef};
use hal_api::{Capabilities, Executor, PreparedAttn};

use crate::tensor_mem::{Frame, Tensor};

use super::segment::{Replay, run_segments};

use super::{GroupRefs, ParallelSpec};

/// The **ambient** context a forward runs under: the executor, the SPMD layout
/// this rank runs under (identical across ranks), and the backend's capability
/// report. Constant for the process/rank, so it is built once and shared by
/// every module — as opposed to [`Inputs`], which changes every forward.
pub struct Ctx<'c> {
    /// The per-stream op surface every module issues through.
    pub exec: &'c Executor,
    /// A second stream's executor sharing `exec`'s hooks
    /// ([`Executor::fork`]), for work a module overlaps with its main stream —
    /// the MoE shared expert, as vLLM runs it. `None` keeps every op on `exec`.
    pub aux: Option<&'c Executor>,
    /// Tensor/expert parallel layout — drives local shard sizes and where
    /// collectives are inserted.
    pub spec: ParallelSpec,
    /// The rank's data-plane communicators, one per parallel axis: the TP group
    /// is threaded into row-parallel all-reduces. Present whenever `spec.tp > 1`;
    /// absent on a single card (no collective is issued).
    pub groups: GroupRefs<'c>,
    /// What the bound device reports it can do. Blocks read it for the facts the
    /// op contracts leave to the backend — e.g. the block-scale layout its
    /// quantized GEMM reads ([`Capabilities::quant_schemes`]), so a producer
    /// writes scales in the layout the consumer requires.
    pub capabilities: &'c Capabilities,
}

/// The **per-forward** inputs — the batch's runtime data, distinct from the
/// ambient [`Ctx`]: the token positions and the paged-attention ragged
/// metadata. Grows with the model (attention mask, …); the buffers live in the
/// per-forward frame.
pub struct Inputs<'i> {
    /// `[tokens]` `i32` absolute position of each token — the `positions` arg
    /// SGLang threads into `forward_prepare_native`, consumed by the attention
    /// layer's RoPE launch.
    pub positions: TensorRef<'i>,
    /// This forward's paged-prefill ragged metadata — the `indptr` arrays and
    /// block table (host + device copies). Built once per forward by the engine
    /// (see [`KvMeta`](super::KvMeta)) and shared by every attention layer,
    /// which only reads it; this is the borrowed view it hands them.
    pub ragged: PagedRagged<'i>,
    /// The per-rank attention shape the [`prefill`](Self::prefill) handle was
    /// prepared for. Carried so the launch passes the exact shape the scheduler
    /// planned, and so each attention layer reads one source of truth for its
    /// head-shard counts rather than recomputing them.
    pub prefill_shape: PagedPrefillShape,
    /// This forward's paged-prefill plan handle — the scheduler's work partition,
    /// built once per forward (see [`PrefillPlan`](super::PrefillPlan)) and reused
    /// by every attention launch while the batch shape is unchanged. It borrows the
    /// plan it was prepared against, so the batch must outlive the forward that
    /// reads it.
    pub prefill: PreparedAttn<'i>,
    /// This forward's linear-attention (Gated DeltaNet) state binding — `None`
    /// for a model without linear-attention layers. The sequence boundaries
    /// themselves are not repeated here: a gated-delta layer reads them from
    /// [`ragged`](Self::ragged)'s query `indptr`, which is exactly the
    /// `cu_seqlens` its kernels take.
    pub linear: Option<LinearAttnInputs<'i>>,
    /// This forward's paged **KV-cache binding** — where each full-attention
    /// layer's cache lives and where this batch's new tokens land in it. `None`
    /// runs attention over the forward's own `k`/`v` only (no history, nothing
    /// persisted), which is what the single-request unit tests exercise.
    pub kv: Option<KvCacheInputs<'i>>,
    /// Keep attention out of any recorded graph even where it could be recorded
    /// (a graph-stable plan). A test and diagnostic switch that makes a decode step
    /// exercise the same piecewise replay a prefill step needs.
    pub eager_attention: bool,
}

impl Inputs<'_> {
    /// Whether this step's launches can all be recorded and replayed: its attention
    /// plan is graph-stable, so nothing in a layer depends on a per-step host
    /// value. Segments that otherwise could not be replayed report [`Replay::Yes`]
    /// exactly when this holds.
    pub fn graph_stable(&self) -> bool {
        self.prefill_shape.graph.is_some()
    }
}

/// The per-forward **KV-cache binding**: every full-attention layer's paged
/// cache, plus the cache slot each new token of the batch is written to.
///
/// The slot list is batch state — identical for every attention layer, because
/// every layer's cache is paged by the same page table — so it is built once per
/// step from the sequences' page tables. The caches are per layer and
/// persistent; they live in the
/// [`KvCacheManager`](crate::kv_cache::KvCacheManager)'s pools and are only
/// lent here.
#[derive(Clone, Copy)]
pub struct KvCacheInputs<'i> {
    /// `[tokens, 2]` `i32` destination `(page, slot)` of each new token, in
    /// batch row order (the order of the ragged query `indptr`). Device-resident
    /// and read when the append kernel runs, so a launch recorded in a graph
    /// writes each step's tokens where that step's page tables put them.
    pub slots: TensorRef<'i>,
    /// One entry per full-attention layer, indexed by the layer's `attn_index`
    /// (its ordinal among the full-attention layers, not its depth).
    pub layers: &'i [LayerKv<'i>],
}

/// Where one token's key/value row lands in the paged cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheSlot {
    /// Physical page id in the layer's cache.
    pub page: u32,
    /// Row within the page (`position % page_size`).
    pub slot: u32,
}

/// One full-attention layer's paged K and V caches.
///
/// Held as [`TensorRef`] for the same reason as [`LinearLayerState`]: every
/// layer of the forward shares [`Inputs`], and each writes only its own entry.
/// The descriptors are flat `[capacity * page_size, kv_heads, head_dim]` in the
/// cache dtype; the real addressing is carried by the strides, in the
/// `[page, slot, head]` element form `paged_prefill` reads, so a page's records
/// need not be contiguous with the next page's.
#[derive(Clone, Copy)]
pub struct LayerKv<'i> {
    /// Key cache base (page 0, slot 0).
    pub k: TensorRef<'i>,
    /// Value cache base.
    pub v: TensorRef<'i>,
    /// `[page, slot, head]` element strides of [`k`](Self::k).
    pub k_strides: [i64; 3],
    /// `[page, slot, head]` element strides of [`v`](Self::v).
    pub v_strides: [i64; 3],
}

/// The per-forward **linear-attention state binding**: the recurrent-state slot
/// each sequence of the batch owns, and every linear-attention layer's state
/// pools.
///
/// A Gated DeltaNet layer carries state across forwards — a rolling conv window
/// and a `V×K` recurrent matrix per head — kept in engine-owned pools addressed
/// by one slot per request (see `hal_api::ops::gated_delta`). The slot table is
/// batch state, identical for every linear layer, so it is built once per
/// forward; the pools are per layer and persistent. Until the state cache lands
/// beside [`kv_cache`](crate::kv_cache) the caller owns both and lends them here.
#[derive(Clone, Copy)]
pub struct LinearAttnInputs<'i> {
    /// `[num_sequences]` `i32` state slot of each sequence, host copy.
    pub slots_host: &'i [i32],
    /// Device copy of [`slots_host`](Self::slots_host).
    pub slots: DevicePtr,
    /// Slabs in each pool — every layer's pools are sized for the same slots.
    pub pool_size: u32,
    /// One entry per linear-attention layer, indexed by the layer's
    /// `state_index` (its ordinal among the linear layers, not its depth).
    pub layers: &'i [LinearLayerState<'i>],
}

/// One linear-attention layer's state pools.
///
/// The kernels update both **in place**. They are held as [`TensorRef`] because
/// [`Inputs`] is shared by every layer of the forward; each layer writes only its
/// own entry (and, within it, only the batch's slots), so no two launches alias.
#[derive(Clone, Copy)]
pub struct LinearLayerState<'i> {
    /// `[pool_size, conv_dim, conv_kernel - 1]` rolling conv window, in the
    /// activation dtype.
    pub conv: TensorRef<'i>,
    /// `[pool_size, HV, V, K]` `f32` recurrent state.
    pub ssm: TensorRef<'i>,
}

/// A composable sub-block (attention / MLP / MoE / …): a list of **segments** run
/// in order over one layer [`Frame`], the last of which files the block's output
/// under [`OUT`](super::segment::OUT). See the [`segment`](super::segment) docs for what a
/// segment is, what [`Replay`] promises and how segments share the layer's frame.
///
/// The block's input `h` is **borrowed, not consumed**: it reads it and produces a
/// new tensor, so a residual wrapper can add the output back to the hidden it read
/// (and the type system rules out a block clobbering its input in place).
/// Object-safe (only lifetime-generic), so pools and layers hold `Box<dyn Module>`.
pub trait Module {
    /// How many segments the block has.
    fn segments(&self) -> usize;

    /// Whether `segment` can be replayed for this step. May depend on the step
    /// (a segment that is host-dependent in prefill can be replayable in a
    /// graph-stable decode step), but must be the same on every step of one shape.
    fn replay(&self, segment: usize, inputs: &Inputs<'_>) -> Replay;

    /// Runs `segment`: reads `h` (the layer's input) and what earlier segments filed
    /// in `frame`, allocates from `frame`, issues kernels via `ctx.exec`, and files
    /// what the next segment needs.
    fn run_segment<'f>(
        &self,
        segment: usize,
        h: &Tensor<'f>,
        frame: &'f Frame<'f>,
        ctx: &Ctx<'_>,
        inputs: &Inputs<'_>,
    ) -> Result<()>;

    /// Threads one hidden tensor in, one out, running every segment in order.
    fn forward<'f, 'a>(
        &self,
        h: &Tensor<'f>,
        frame: &'f Frame<'a>,
        ctx: &Ctx<'_>,
        inputs: &Inputs<'_>,
    ) -> Result<Tensor<'f>> {
        run_segments(self, h, frame, ctx, inputs)
    }

    /// Name, for tracing / inspection.
    fn name(&self) -> &str;
}
