//! The per-forward batch state the engine builds **once** and threads into every
//! attention layer — the engine's `begin_forward`. It composes the two owners
//! that already live here, [`KvMeta`] (the ragged KV metadata) and [`PrefillPlan`]
//! (the scheduler handle + device workspace), plus the token positions, and lends
//! the [`Inputs`] view. A forward site states the staging once instead of
//! re-spelling the `KvMeta` → `ragged` → `PrefillPlan` → `prepared` → `Inputs`
//! chain inline.
//!
//! # Why a scoped `with_inputs`, not an owned `Inputs`
//!
//! [`PreparedAttn`](hal_api::PreparedAttn) borrows the plan's pinned host staging
//! buffer (see [`PrefillPlan`]), so a struct owning both the plan and the prepared
//! handle would be self-referential — not expressible safely. So the batch owns
//! only the *reusable* backing; the short-lived `ragged` view and `prepared`
//! handle are built inside [`ForwardBatch::with_inputs`] and lent to the body
//! while they are alive, which keeps the borrow of the host buffer from escaping.

use hal_api::error::Result;
use hal_api::tensor::TensorRef;

use super::{Ctx, Inputs, KvCacheInputs, KvMeta, LinearAttnInputs, PrefillPlan};

// Only the test-gated stub constructor needs these; `with_inputs` and the
// fields do not.
#[cfg(any(test, feature = "test-stubs"))]
use crate::config::DecoderConfig;
#[cfg(any(test, feature = "test-stubs"))]
use crate::tensor_mem::Frame;

/// One forward's paged-attention batch state: the token positions and the two
/// per-forward owners ([`KvMeta`], [`PrefillPlan`]). Build it from the frame in
/// the forward, then call [`Self::with_inputs`] to run the scheduler and get the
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

    /// Compose a batch from its already-staged parts: the `[tokens]` positions,
    /// the ragged metadata ([`KvMeta::from_tables`]) and the plan prepared for
    /// it ([`PrefillPlan::new`]). Neither state binding is attached; add them
    /// with [`Self::with_linear`] / [`Self::with_kv`].
    pub fn new(positions: TensorRef<'f>, kv: KvMeta<'f>, plan: PrefillPlan<'f>) -> Self {
        Self { positions, kv, plan, linear: None, kv_cache: None }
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

    /// Run the scheduler once and lend this forward's [`Inputs`] to `run`. The
    /// `ragged` view and the `prepared` handle live only for the call — which is
    /// what keeps the plan's borrowed host buffer from escaping (see the module
    /// docs).
    pub fn with_inputs<R>(&self, cx: &Ctx<'_>, run: impl FnOnce(&Inputs<'_>) -> Result<R>) -> Result<R> {
        let ragged = self.kv.ragged();
        let prepared = self.plan.prepared(cx.exec, &ragged)?;
        run(&Inputs {
            positions: self.positions,
            ragged,
            prefill_shape: self.plan.shape(),
            prefill: &prepared,
            linear: self.linear,
            kv: self.kv_cache,
        })
    }
}
