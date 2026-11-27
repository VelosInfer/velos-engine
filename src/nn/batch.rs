//! The per-forward batch state the engine builds **once** and threads into every
//! attention layer — the engine's `begin_forward`. It composes the two owners
//! that already live here, [`KvMeta`] (the ragged KV metadata) and [`PrefillPlan`]
//! (the scheduler handle + device workspace), plus the token positions, and lends
//! the [`Inputs`] view. A forward site gets its inputs with one call instead of
//! re-spelling the `KvMeta` → `ragged` → `PrefillPlan` → `prepared` → `Inputs`
//! chain inline.
//!
//! The plan is built by the batch's constructor, from the attention metadata alone:
//! [`ForwardBatch::in_frame`] for an eager forward (scratch of the sizing bound, from
//! the frame), [`ForwardBatch::on_stable`] for a graph bucket (the bucket's fixed
//! scratch). A caller never handles the plan or its workspace.
//!
//! # Why `inputs` builds the `Inputs` per forward, not the batch
//!
//! [`PreparedAttn`](hal_api::PreparedAttn) borrows the plan's pinned host staging
//! buffer (see [`PrefillPlan`]), so a struct owning both the plan and the prepared
//! handle would be self-referential — not expressible safely. So the batch owns
//! only the *reusable* backing, and [`ForwardBatch::inputs`] builds the
//! per-forward [`Inputs`], handle included, as a value that borrows the batch: it
//! lives as long as the forward that reads it and cannot outlive the batch.

use hal_api::error::Result;
use hal_api::tensor::TensorRef;

use super::{Ctx, Inputs, KvCacheInputs, KvMeta, LinearAttnInputs, ParallelSpec, PlanSizes, PrefillPlan, StablePlan};
use crate::config::DecoderConfig;
use crate::tensor_mem::Frame;

/// One forward's paged-attention batch state: the token positions and the two
/// per-forward owners ([`KvMeta`], [`PrefillPlan`]). Build it from the frame in
/// the forward, then call [`Self::inputs`] to run the scheduler and get the
/// [`Inputs`] threaded into the model.
pub struct ForwardBatch<'f> {
    positions: TensorRef<'f>,
    kv: KvMeta<'f>,
    plan: PrefillPlan<'f>,
    /// The linear-attention state binding, for a model with Gated DeltaNet
    /// layers (see [`Self::with_linear`]); `None` otherwise.
    linear: Option<LinearAttnInputs<'f>>,
    /// The paged KV-cache binding (see [`Self::with_kv`]); `None` runs
    /// attention over the forward's own `k`/`v` only.
    kv_cache: Option<KvCacheInputs<'f>>,
    /// See [`Inputs::eager_attention`].
    eager_attention: bool,
}

impl<'f> ForwardBatch<'f> {
    /// **Bringup stub** (gated to tests and the `test-stubs` feature). Stage a single-request batch of
    /// `tokens` query rows (one KV page), at the per-rank attention shape from
    /// `cfg` + `cx.spec`. `positions` is the `[tokens]` i32 tensor the caller
    /// already holds — passed in rather than built here, since its arena differs
    /// between the sizing dry run and the real run. Composes the stub constructors
    /// of [`KvMeta`] and [`PrefillPlan`]; the real scheduler-driven path replaces
    /// all three.
    #[cfg(any(test, feature = "test-stubs"))]
    pub fn stub_single_request(
        frame: &'f Frame<'_>,
        cx: &Ctx<'_>,
        cfg: &DecoderConfig,
        positions: TensorRef<'f>,
        tokens: usize,
    ) -> Result<Self> {
        let kv = KvMeta::stub_single_request(frame, cx.exec, tokens, cfg.page_size)?;
        let plan = PrefillPlan::stub_single_shape(frame, cx.exec, cfg, cx.spec, &kv.ragged(), tokens)?;
        Ok(Self::new(positions, kv, plan))
    }

    /// A batch whose attention plan scratch (`bound`, see [`PlanSizes::ceiling`]) is
    /// taken from `frame` (an eager forward): the `[tokens]` positions and the ragged
    /// metadata ([`KvMeta::from_parts`], [`KvMeta::from_tables`]), at the per-rank
    /// attention shape of `cfg` + `spec`. Neither state binding is attached; add
    /// them with [`Self::with_linear`] / [`Self::with_kv`].
    pub fn in_frame(
        frame: &'f Frame<'_>,
        cfg: &DecoderConfig,
        spec: ParallelSpec,
        bound: PlanSizes,
        positions: TensorRef<'f>,
        kv: KvMeta<'f>,
    ) -> Self {
        let plan = PrefillPlan::new(frame, cfg, spec, &kv.ragged(), kv.total_rows(), bound);
        Self::new(positions, kv, plan)
    }

    /// A batch whose attention plan is prepared into a graph bucket's fixed
    /// scratch, so that a captured launch finds it where it was recorded.
    pub fn on_stable(positions: TensorRef<'f>, kv: KvMeta<'f>, scratch: &'f StablePlan) -> Self {
        Self::new(positions, kv, scratch.plan())
    }

    fn new(positions: TensorRef<'f>, kv: KvMeta<'f>, plan: PrefillPlan<'f>) -> Self {
        Self { positions, kv, plan, linear: None, kv_cache: None, eager_attention: false }
    }

    /// Bind the paged KV cache this forward's full-attention layers append to
    /// and attend over. Like the linear state, the caches belong to the
    /// [`KvCacheManager`](crate::kv_cache::KvCacheManager) and are only lent.
    pub fn with_kv(mut self, kv: KvCacheInputs<'f>) -> Self {
        self.kv_cache = Some(kv);
        self
    }

    /// Bind the linear-attention state (slot table + per-layer pools) this
    /// forward's Gated DeltaNet layers read and update. The caller owns that
    /// state until the state cache lands, so it is lent in rather than built here.
    pub fn with_linear(mut self, linear: LinearAttnInputs<'f>) -> Self {
        self.linear = Some(linear);
        self
    }

    /// Keep attention out of recorded graphs (see [`Inputs::eager_attention`]).
    pub fn with_eager_attention(mut self, eager: bool) -> Self {
        self.eager_attention = eager;
        self
    }

    /// Runs the scheduler once for this forward and returns its [`Inputs`], the view
    /// every layer reads. The prepared plan handle inside borrows this batch's plan
    /// (see the module docs), so the inputs cannot outlive the batch.
    pub fn inputs(&self, cx: &Ctx<'_>) -> Result<Inputs<'_>> {
        let ragged = self.kv.ragged();
        let prefill = self.plan.prepared(cx.exec, &ragged)?;
        Ok(Inputs {
            positions: self.positions,
            ragged,
            prefill_shape: self.plan.shape(),
            prefill,
            linear: self.linear,
            kv: self.kv_cache,
            eager_attention: self.eager_attention,
        })
    }
}
