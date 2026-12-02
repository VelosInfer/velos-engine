//! Builds a single-pool forward batch from a supplied plan or a test fixture.
//! The model runner prepares all declared pool tables in [`ModelInstance::prepare_forward`](super::ModelInstance::prepare_forward).

use hal_api::error::Result;
use hal_api::tensor::TensorRef;

use super::{
    Ctx, Inputs, KvCacheInputs, KvMeta, LinearAttnInputs, ParallelSpec, PrefillPlan,
    ResidentPlan, SegmentPolicy,
};
use crate::config::DecoderConfig;
#[cfg(any(test, feature = "test-stubs"))]
use crate::tensor_mem::Frame;

/// One forward's paged-attention batch state: the token positions and the two
/// per-forward owners ([`KvMeta`], [`PrefillPlan`]). Build it from the frame in
/// the forward, then call [`Self::inputs`] to run the scheduler and get the
/// [`Inputs`] threaded into the model.
pub struct ForwardBatch<'f> {
    positions: TensorRef<'f>,
    kv: KvMeta<'f>,
    plan: Option<PrefillPlan<'f>>,
    graph: Option<hal_api::ops::attention::PagedGraphMode>,
    /// The linear-attention state binding, for a model with Gated DeltaNet
    /// layers (see [`Self::with_linear`]); `None` otherwise.
    linear: Option<LinearAttnInputs<'f>>,
    /// The paged KV-cache binding (see [`Self::with_kv`]); `None` runs
    /// attention over the forward's own `k`/`v` only.
    kv_cache: Option<KvCacheInputs<'f>>,
    segment_policy: SegmentPolicy,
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
        let plan =
            PrefillPlan::stub_single_shape(frame, cx.exec, cfg, cx.spec, &kv.ragged(), tokens)?;
        Ok(Self::new(positions, kv, plan.shape().graph, Some(plan)))
    }

    /// A strategy-owned plan reusing resident workspace while taking the
    /// current step's ragged shape. The caller reborrows `scratch` for the
    /// forward lifetime, so the resulting plan has the same lifetime as the
    /// metadata and positions.
    pub fn on_resident(
        positions: TensorRef<'f>,
        kv: KvMeta<'f>,
        scratch: Option<&'f ResidentPlan>,
        cfg: &DecoderConfig,
        spec: ParallelSpec,
        rows: usize,
        graph: Option<hal_api::ops::attention::PagedGraphMode>,
    ) -> Self {
        let plan = scratch.map(|resident| {
            resident.plan(PrefillPlan::shape_for(cfg, spec, &kv.ragged(), rows, graph))
        });
        Self::new(positions, kv, graph, plan)
    }

    fn new(
        positions: TensorRef<'f>,
        kv: KvMeta<'f>,
        graph: Option<hal_api::ops::attention::PagedGraphMode>,
        plan: Option<PrefillPlan<'f>>,
    ) -> Self {
        Self {
            positions,
            kv,
            graph,
            plan,
            linear: None,
            kv_cache: None,
            segment_policy: super::replay_all,
        }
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

    pub fn with_segment_policy(mut self, policy: SegmentPolicy) -> Self {
        self.segment_policy = policy;
        self
    }

    /// Runs the scheduler once for this forward and returns its [`Inputs`], the view
    /// every layer reads. The prepared plan handle inside borrows this batch's plan
    /// (see the module docs), so the inputs cannot outlive the batch.
    pub fn inputs(&self, cx: &Ctx<'_>) -> Result<Inputs<'_>> {
        let ragged = self.kv.ragged();
        let prefill = match &self.plan {
            Some(plan) => Some((plan.shape(), plan.prepared(cx.exec, &ragged)?)),
            None => None,
        };
        let pool = self.kv_cache.and_then(|kv| kv.layers.first().map(|l| l.pool));
        let mut cache = super::CacheIndices::default();
        if let (Some(id), Some(kv)) = (pool, self.kv_cache) {
            cache.token_slots.push((id, kv.slots));
            cache.block_tables.push(super::step_meta::BlockTable { pool: id, ragged: self.kv.ragged() });
        }
        Ok(Inputs {
            cache,
            positions: self.positions,
            queries: ragged.qo_indptr_host,
            qo_indptr: ragged.qo_indptr,
            attention: vec![super::AttentionInputs {
                pool,
                slots: self.kv_cache.map(|kv| kv.slots), ragged, prefill,
            }],
            graph: self.graph,
            linear: self.linear,
            kv_layers: self.kv_cache.map_or(&[], |kv| kv.layers),
            segment_policy: self.segment_policy,
        })
    }
}
