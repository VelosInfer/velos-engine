//! A [`Module`] owns an ordered sequence of [`Segment`]s. Each segment issues
//! its launches through the ambient [`Ctx`] using the per-forward [`Inputs`].

use hal_api::error::Result;
use hal_api::ops::attention::{PagedGraphMode, PagedPrefillShape, PagedRagged};
use hal_api::tensor::{DevicePtr, TensorRef};
use hal_api::{Capabilities, Executor, PreparedAttn};

use crate::tensor_mem::{Frame, Tensor};

use super::segment::{Segment, SegmentCaptureProfile, run_segments};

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
    /// Query boundaries shared by all attention and recurrent operations.
    pub queries: &'i [i32],
    pub qo_indptr: DevicePtr,
    pub graph: Option<PagedGraphMode>,
    /// All cache indices declared for this batch, including those consumed without a plan.
    pub cache: super::CacheIndices<'i>,
    pub attention: Vec<AttentionInputs<'i>>,
    pub kv_layers: &'i [LayerKv<'i>],
    pub linear: Option<LinearAttnInputs<'i>>,
    /// Which capture profiles the selected strategy admits.
    pub segment_policy: SegmentPolicy,
}

/// One operator's page table, write slots and scheduler result for this step.
pub struct AttentionInputs<'i> {
    pub pool: Option<crate::kv_cache::PoolId>,
    pub ragged: PagedRagged<'i>,
    pub prefill: Option<(PagedPrefillShape, PreparedAttn<'i>)>,
    pub slots: Option<TensorRef<'i>>,
}

impl<'i> Inputs<'i> {
    pub(crate) fn attention_layer(&self, index: usize) -> Result<(&AttentionInputs<'i>, Option<&LayerKv<'i>>)> {
        let layer = self.kv_layers.get(index);
        let pool = layer.map(|layer| layer.pool);
        let table = self.attention.iter().find(|t| t.pool == pool).ok_or_else(|| hal_api::error::KernelError::InvalidArgument {
            op: "paged attention", detail: format!("missing bound attention table for layer {index}"),
        })?;
        Ok((table, layer))
    }
}

/// Selects the profiles the strategy wants to capture among eligible segments.
pub type SegmentPolicy = fn(&SegmentCaptureProfile) -> bool;

/// Capture every eligible segment.
pub fn replay_all(_: &SegmentCaptureProfile) -> bool {
    true
}

/// Run launches that consume a per-step plan between captured stretches.
pub fn replay_piecewise(profile: &SegmentCaptureProfile) -> bool {
    !profile.requires_stable_plan
}

/// Run every segment eagerly.
pub fn replay_none(_: &SegmentCaptureProfile) -> bool {
    false
}

impl Inputs<'_> {
    /// Replay requires both a suitable launch shape and admission by the strategy.
    pub fn segment_replayable(&self, profile: &SegmentCaptureProfile) -> bool {
        capture_supported(profile, self.graph) && (self.segment_policy)(profile)
    }
    /// Maximum query length accepted by the captured convolution and scan grids.
    pub(crate) fn query_len_bound(&self) -> Option<u32> {
        self.graph.map(|mode| match mode.uniform_q_len {
            0 => self.positions.desc.shape.dims[0] as u32,
            length => length,
        })
    }
}

fn capture_supported(profile: &SegmentCaptureProfile, graph: Option<PagedGraphMode>) -> bool {
    graph.is_some() || (!profile.requires_stable_plan && !profile.requires_query_len_bound)
}

/// Cache inputs for constructing a single-pool [`ForwardBatch`](super::ForwardBatch).
/// The slots and layers refer to the same pool.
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

/// One full-attention layer's paged K and V caches.
///
/// Held as [`TensorRef`] for the same reason as [`LinearLayerState`]: every
/// layer of the forward shares [`Inputs`], and each writes only its own entry.
/// The bound descriptors are `[capacity, page_size, kv_heads, head_dim]` in the
/// cache dtype; the real addressing is carried by the strides, in the
/// `[page, slot, head]` element form `paged_prefill` reads, so a page's records
/// need not be contiguous with the next page's.
#[derive(Clone, Copy)]
pub struct LayerKv<'i> {
    pub pool: crate::kv_cache::PoolId,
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
/// segment is, how capture eligibility is decided and how segments share the layer's frame.
///
/// The block's input `h` is **borrowed, not consumed**: it reads it and produces a
/// new tensor, so a residual wrapper can add the output back to the hidden it read
/// (and the type system rules out a block clobbering its input in place).
/// Object-safe (only lifetime-generic), so pools and layers hold `Box<dyn Module>`.
pub trait Module: Send {
    /// The segments owned by this module, in execution order.
    fn segments(&self) -> &[Box<dyn Segment + '_>];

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

#[cfg(test)]
mod tests {
    use super::*;
    use hal_api::ops::attention::PagedGraphMode;

    #[test]
    fn capture_profiles_combine_plan_and_length_requirements() {
        let profiles = [
            SegmentCaptureProfile::default(),
            SegmentCaptureProfile { requires_stable_plan: true, ..Default::default() },
            SegmentCaptureProfile { requires_query_len_bound: true, ..Default::default() },
            SegmentCaptureProfile { requires_stable_plan: true, requires_query_len_bound: true },
        ];
        let supported = |graph| profiles.map(|profile| capture_supported(&profile, graph));
        assert_eq!(supported(None), [true, false, false, false]);
        assert_eq!(supported(Some(PagedGraphMode { uniform_q_len: 0 })), [true; 4]);
        assert_eq!(supported(Some(PagedGraphMode { uniform_q_len: 4 })), [true; 4]);

        assert_eq!(profiles.each_ref().map(replay_all), [true; 4]);
        assert_eq!(profiles.each_ref().map(replay_piecewise), [true, false, true, false]);
        assert_eq!(profiles.each_ref().map(replay_none), [false; 4]);
    }
}
