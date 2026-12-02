//! Per-forward paged-prefill *plan*: the scheduler handle that
//! [`Executor::prepare_paged_prefill`] produces, hoisted out of the attention
//! layer so it is built **once** per forward and reused by every attention
//! sub-layer — the engine's `begin_forward` / `plan` step.
//!
//! Unlike [`KvMeta`](super::KvMeta) — pure batch / KV-cache state that needs no
//! model config — the plan depends on the per-rank attention *shape*
//! ([`PagedPrefillShape`]: head counts from `spec.shard(cfg.*)`, `head_dim`,
//! `page_size`). So one plan serves the whole forward only when every attention
//! layer shares that shape — a homogeneous model, which Qwen3.5 is. A model whose
//! layers vary their attention shape (interleaved local/global attention, a
//! full + linear-attention hybrid, per-layer MLA) would need one plan per
//! distinct shape; the attention layer `debug_assert`s the plan's head config
//! matches its own, since the backend's [`ShapeFingerprint`] covers row/page
//! counts but *not* head counts.
//!
//! # Lifetime shape
//!
//! [`PreparedAttn`] borrows the pinned host staging buffer it was prepared
//! through, so that buffer must outlive the handle — which rules out one struct
//! owning both (it would be self-referential). Instead [`PrefillPlan`] owns the
//! *reusable* resources — the pinned host scratch and the frame-backed device
//! workspace — and [`PrefillPlan::prepared`] runs the scheduler once and returns
//! a handle borrowing `&self`. The caller holds that handle next to the plan and
//! threads it into [`Inputs`](super::Inputs).
//!
//! The plan resources live here, so nothing outside `nn` needs to know what the
//! scheduler's scratch is made of. [`PlanSizes`] describes the capacity and
//! [`ResidentPlan`] owns fixed-address workspace for every execution strategy.

use core::marker::PhantomData;
use std::sync::Arc;

use hal_api::backend::DeviceContext;
use hal_api::error::Result;
use hal_api::memory::Workspace;
use hal_api::ops::attention::{
    PagedAttnWorkspace, PagedAttnWorkspaceSizes, PagedGraphMode, PagedPrefillLimits,
    PagedPrefillShape, PagedRagged,
};
use hal_api::{Executor, PinnedScratch, PreparedAttn};

use crate::config::DecoderConfig;
use crate::tensor_mem::{DeviceBuf, Frame, Staging, Tensor};

use super::KvMeta;
use super::ParallelSpec;

/// Owns one forward's paged-prefill plan resources: the batch *shape*, the
/// frame-backed device workspace, and the pinned host staging buffer. Build it
/// in the forward (so the sizing dry run counts the device workspace), call
/// [`PrefillPlan::prepared`] once for the handle, and put the handle +
/// [`PrefillPlan::shape`] into [`Inputs`](super::Inputs).
pub struct PrefillPlan<'f> {
    /// The per-rank attention shape the plan was prepared for — carried into
    /// [`Inputs`](super::Inputs) and handed to every `paged_prefill` launch.
    shape: PagedPrefillShape,
    /// Device scratch for the scheduler's CTA work-assignment arrays.
    device_int: Workspace<'f>,
    /// Device scratch for split-KV partial outputs; may be zero-sized.
    device_float: Workspace<'f>,
    /// Page-locked host buffer the scheduler stages the int arrays through at
    /// prepare time. Host memory, so it is *not* in the device high-water.
    host: Workspace<'f>,
    /// The frame allocations behind the three workspaces, when they came from a
    /// frame (so a sizing dry run counts them); `None` for caller-owned buffers.
    _backing: Option<(Tensor<'f>, Tensor<'f>, Staging<'f>)>,
}

impl<'f> PrefillPlan<'f> {
    /// A plan for one batch: the per-rank attention shape from `cfg` + `spec`, over
    /// the `ragged` batch of `total_rows` query rows, with scratch of `bound` (see
    /// [`PlanSizes::ceiling`]) taken from `frame`. Does not yet run the scheduler
    /// (see [`Self::prepared`]).
    ///
    /// The scratch is the bound, not the size this batch alone would need: that is
    /// what the arena is sized for, so taking less would save nothing, and a step
    /// need not ask the backend for a size. Allocating it from `frame` is what keeps
    /// the sizing dry run honest.
    pub fn new(
        frame: &'f Frame<'_>,
        cfg: &DecoderConfig,
        spec: ParallelSpec,
        ragged: &PagedRagged<'_>,
        total_rows: usize,
        bound: PlanSizes,
    ) -> Self {
        Self::with_scratch(
            frame,
            Self::shape_for(cfg, spec, ragged, total_rows, None),
            bound,
        )
    }

    /// A plan of `shape` over scratch of `sizes`, allocated from `frame`.
    fn with_scratch(frame: &'f Frame<'_>, shape: PagedPrefillShape, sizes: PlanSizes) -> Self {
        let sizes = sizes.0;
        let device_int = frame.workspace(sizes.device_int_bytes);
        let device_float = frame.workspace(sizes.device_float_bytes);
        let host = frame.pinned_workspace(sizes.host_int_bytes);
        let ws = |ptr, size| Workspace {
            ptr,
            size,
            lifetime: PhantomData,
        };
        Self {
            shape,
            device_int: ws(device_int.ptr(), sizes.device_int_bytes),
            device_float: ws(device_float.ptr(), sizes.device_float_bytes),
            host: ws(host.workspace().ptr, sizes.host_int_bytes),
            _backing: Some((device_int, device_float, host)),
        }
    }

    /// The per-rank attention shape for a batch of `total_rows` query rows over
    /// `ragged`: head counts from `cfg` + `spec`, `graph` selecting a plan that
    /// stays valid when re-prepared for a captured launch (see
    /// [`PagedGraphMode`]).
    pub(crate) fn shape_for(
        cfg: &DecoderConfig,
        spec: ParallelSpec,
        ragged: &PagedRagged<'_>,
        total_rows: usize,
        graph: Option<PagedGraphMode>,
    ) -> PagedPrefillShape {
        PagedPrefillShape {
            total_qo_rows: total_rows as u32,
            batch_size: (ragged.qo_indptr_host.len() - 1) as u32,
            num_qo_heads: spec.shard(cfg.qo_heads as usize) as u32,
            num_kv_heads: spec.shard(cfg.kv_heads as usize) as u32,
            head_dim: cfg.head_dim,
            page_size: ragged.page_size,
            causal: true,
            graph,
        }
    }

    /// A plan over caller-owned scratch of at least the sizes
    /// [`Executor::prepare_paged_prefill_workspace_size`] reports for `shape`.
    /// The buffers must outlive every launch against the plan and keep their
    /// addresses, which is what lets a captured launch be re-prepared in place.
    fn over(shape: PagedPrefillShape, ws: PagedAttnWorkspace<'f>) -> Self {
        Self {
            shape,
            device_int: ws.device_int,
            device_float: ws.device_float,
            host: ws.host_int,
            _backing: None,
        }
    }

    /// **Bringup stub** (`#[cfg(test)]`-gated): a plan for the single-request batch
    /// of [`KvMeta::stub_single_request`](super::KvMeta), with the scratch that
    /// batch alone needs.
    #[cfg(any(test, feature = "test-stubs"))]
    pub fn stub_single_shape(
        frame: &'f Frame<'_>,
        exec: &Executor,
        cfg: &DecoderConfig,
        spec: ParallelSpec,
        ragged: &PagedRagged<'_>,
        tokens: usize,
    ) -> Result<Self> {
        let shape = Self::shape_for(cfg, spec, ragged, tokens, None);
        let sizes = PlanSizes(exec.prepare_paged_prefill_workspace_size(&shape, ragged)?);
        Ok(Self::with_scratch(frame, shape, sizes))
    }

    /// The shape the plan was prepared for, for [`Inputs`](super::Inputs) and the
    /// launch site.
    pub fn shape(&self) -> PagedPrefillShape {
        self.shape
    }

    /// Runs the scheduler **once** and returns the reusable handle, bound by its
    /// borrow of `&self` (the workspace it was prepared against). Under a dry-run
    /// (sizing) executor the real prepare is skipped for a null stand-in — the
    /// workspace is already counted, so sizing is unaffected.
    pub fn prepared(&self, exec: &Executor, ragged: &PagedRagged<'_>) -> Result<PreparedAttn<'_>> {
        let ws = PagedAttnWorkspace {
            device_int: self.device_int,
            device_float: self.device_float,
            host_int: self.host,
        };
        let (prepared, _) = exec.prepare_paged_prefill(&self.shape, ragged, ws)?;
        Ok(prepared)
    }
}

/// The scratch a plan asks the backend for: two device regions (the scheduler's
/// work-assignment ints, and split-KV partial outputs) and one pinned host region.
#[derive(Clone, Copy, Debug)]
pub struct PlanSizes(PagedAttnWorkspaceSizes);

impl PlanSizes {
    /// The scratch the plan asks for a batch whose request `i` adds `qo[i]` tokens
    /// to `kv[i]` held in all: host arithmetic, no launch. With `graph`, the
    /// scratch a fixed-shape strategy reserves, which depends on the batch's shape
    /// alone. The oracle the bound is tested against; a step does not ask.
    pub(crate) fn for_batch(
        exec: &Executor,
        cfg: &DecoderConfig,
        spec: ParallelSpec,
        qo: &[usize],
        kv: &[usize],
        graph: Option<PagedGraphMode>,
    ) -> Result<Self> {
        let ps = cfg.page_size as usize;
        let (mut qo_indptr, mut page_indptr, mut last) =
            (vec![0i32], vec![0i32], Vec::with_capacity(kv.len()));
        for (&q, &k) in qo.iter().zip(kv) {
            qo_indptr.push(qo_indptr[qo_indptr.len() - 1] + q as i32);
            page_indptr.push(page_indptr[page_indptr.len() - 1] + k.div_ceil(ps) as i32);
            last.push(((k.max(1) - 1) % ps + 1) as i32);
        }
        let rows = qo_indptr[qo_indptr.len() - 1] as usize;
        let meta = KvMeta::host_only((qo_indptr, page_indptr, last), ps as u32);
        let ragged = meta.ragged();
        let shape = PrefillPlan::shape_for(cfg, spec, &ragged, rows, graph);
        exec.prepare_paged_prefill_workspace_size(&shape, &ragged)
            .map(Self)
    }

    pub(crate) fn include(&mut self, other: Self) {
        self.0.device_int_bytes = self.0.device_int_bytes.max(other.0.device_int_bytes);
        self.0.device_float_bytes = self.0.device_float_bytes.max(other.0.device_float_bytes);
        self.0.host_int_bytes = self.0.host_int_bytes.max(other.0.host_int_bytes);
    }

    /// Scratch enough for any batch of up to `max_tokens` rows in at most `max_seqs`
    /// requests over contexts of up to `max_context` tokens. The backend answers
    /// ([`Executor::paged_prefill_workspace_bound`]): the largest batch is not the
    /// one that needs the most (the scheduler splits the KV of a request only when
    /// the batch has too few tiles to occupy the device), so the bound is not
    /// something to read off the largest batch.
    pub fn ceiling(
        exec: &Executor,
        cfg: &DecoderConfig,
        spec: ParallelSpec,
        max_tokens: usize,
        max_seqs: usize,
        max_context: usize,
    ) -> Result<Self> {
        let rows = max_tokens.max(1);
        let limits = PagedPrefillLimits {
            max_qo_rows: rows as u32,
            max_batch_size: max_seqs.clamp(1, rows) as u32,
            max_context: max_context.max(1) as u32,
            num_qo_heads: spec.shard(cfg.qo_heads as usize) as u32,
            num_kv_heads: spec.shard(cfg.kv_heads as usize) as u32,
            head_dim: cfg.head_dim,
            page_size: cfg.page_size,
        };
        exec.paged_prefill_workspace_bound(&limits).map(Self)
    }
}

/// Fixed-address attention scratch shared by the runner’s strategies.
///
/// Each forward supplies its actual ragged shape while reusing these fixed addresses, so an
/// eager strategy and a graph strategy use the same resource model. The
/// capacity covers the ordinary plan bound and every recorded attention shape.
pub struct ResidentPlan {
    sizes: PagedAttnWorkspaceSizes,
    device_int: DeviceBuf,
    device_float: DeviceBuf,
    host: PinnedScratch,
}

impl ResidentPlan {
    pub fn new(ctx: &Arc<dyn DeviceContext>, exec: &Executor, sizes: PlanSizes) -> Result<Self> {
        let sizes = sizes.0;
        Ok(Self {
            sizes,
            device_int: DeviceBuf::new(ctx, sizes.device_int_bytes)?,
            device_float: DeviceBuf::new(ctx, sizes.device_float_bytes)?,
            host: exec.pinned_scratch(sizes.host_int_bytes)?,
        })
    }

    fn workspace(&self) -> PagedAttnWorkspace<'_> {
        PagedAttnWorkspace {
            device_int: self.device_int.workspace(self.sizes.device_int_bytes),
            device_float: self.device_float.workspace(self.sizes.device_float_bytes),
            host_int: self.host.workspace(),
        }
    }

    /// Creates a plan for this shape over the resident workspace.
    pub fn plan(&self, shape: PagedPrefillShape) -> PrefillPlan<'_> {
        PrefillPlan::over(shape, self.workspace())
    }

    /// Prepares one step's handle against the resident buffers it borrows.
    pub(super) fn prepare(
        &self,
        exec: &Executor,
        shape: &PagedPrefillShape,
        ragged: &PagedRagged<'_>,
    ) -> Result<PreparedAttn<'_>> {
        let (prepared, _) = exec.prepare_paged_prefill(shape, ragged, self.workspace())?;
        Ok(prepared)
    }

    pub fn bytes(&self) -> (usize, usize) {
        (
            self.device_int.size() + self.device_float.size(),
            self.host.workspace().size,
        )
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use hal_api::Registry;

    use super::*;

    /// The limits a ceiling is swept for.
    #[derive(Clone, Copy, Debug)]
    struct Limits {
        max_tokens: usize,
        max_seqs: usize,
        max_context: usize,
    }

    /// A small deterministic generator: the tests need variety, not quality.
    struct Rng(u64);

    impl Rng {
        fn below(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 % n as u64) as usize
        }
    }

    fn executor() -> Option<Executor> {
        crate::register();
        let backend = Registry::global().select_best().ok()?;
        if backend.name() != "cuda" {
            return None; // only FlashInfer's scheduler has a scratch that varies
        }
        let ctx = backend.open(*backend.devices().ok()?.first()?).ok()?;
        Some(Executor::new(ctx.clone(), ctx.default_stream().clone()))
    }

    fn decoder(qo_heads: u32, kv_heads: u32) -> DecoderConfig {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/qwen3.5-tiny-bf16/config.json");
        let mut d = crate::models::family_from_file(&path)
            .unwrap()
            .config()
            .decoder;
        (d.qo_heads, d.kv_heads, d.head_dim) = (qo_heads, kv_heads, 256);
        d
    }

    /// The reason the plan scratch is swept: the largest batch needs none of the
    /// float scratch (it has tiles enough to fill the device and is not split),
    /// a few short requests over a long context need a good deal.
    #[test]
    fn the_largest_batch_is_not_the_one_with_the_most_plan_scratch() {
        let Some(exec) = executor() else { return };
        let (d, spec) = (decoder(16, 2), ParallelSpec::single());
        let limits = Limits {
            max_tokens: 8192,
            max_seqs: 256,
            max_context: 4096,
        };
        let largest =
            PlanSizes::for_batch(&exec, &d, spec, &[4096, 4096], &[4096, 4096], None).unwrap();
        let few_short = PlanSizes::for_batch(&exec, &d, spec, &[32], &[4096], None).unwrap();
        assert!(
            few_short.0.device_float_bytes > largest.0.device_float_bytes,
            "{few_short:?} vs {largest:?}"
        );
        let ceiling = PlanSizes::ceiling(
            &exec,
            &d,
            spec,
            limits.max_tokens,
            limits.max_seqs,
            limits.max_context,
        )
        .unwrap();
        assert!(ceiling.0.device_float_bytes >= few_short.0.device_float_bytes);
    }

    /// No batch within the limits, however its lengths are distributed, needs more
    /// scratch than the ceiling the sweep found.
    #[test]
    fn no_batch_within_the_limits_needs_more_plan_scratch_than_the_ceiling() {
        let Some(exec) = executor() else { return };
        let spec = ParallelSpec::single();
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        for (qo_heads, kv_heads) in [(16, 2), (32, 4), (8, 8), (24, 3)] {
            let d = decoder(qo_heads, kv_heads);
            for limits in [
                Limits {
                    max_tokens: 8192,
                    max_seqs: 1024,
                    max_context: 4096,
                },
                Limits {
                    max_tokens: 2048,
                    max_seqs: 64,
                    max_context: 8192,
                },
                Limits {
                    max_tokens: 512,
                    max_seqs: 8,
                    max_context: 1024,
                },
            ] {
                let ceiling = PlanSizes::ceiling(
                    &exec,
                    &d,
                    spec,
                    limits.max_tokens,
                    limits.max_seqs,
                    limits.max_context,
                )
                .unwrap();
                for _ in 0..300 {
                    let seqs = 1 + rng.below(limits.max_seqs.min(limits.max_tokens));
                    let mut left = limits.max_tokens;
                    let (mut qo, mut kv) = (Vec::new(), Vec::new());
                    for i in 0..seqs {
                        // Mostly decodes and short chunks, some long ones.
                        let cap = (left - (seqs - i - 1)).min(limits.max_context);
                        let q = match rng.below(4) {
                            0 => 1,
                            1 => 1 + rng.below(8),
                            2 => 1 + rng.below(96),
                            _ => 1 + rng.below(cap),
                        }
                        .min(cap);
                        left -= q;
                        qo.push(q);
                        kv.push(q + rng.below(limits.max_context - q + 1));
                    }
                    let s = PlanSizes::for_batch(&exec, &d, spec, &qo, &kv, None).unwrap();
                    assert!(
                        s.0.device_float_bytes <= ceiling.0.device_float_bytes
                            && s.0.device_int_bytes <= ceiling.0.device_int_bytes
                            && s.0.host_int_bytes <= ceiling.0.host_int_bytes,
                        "{qo_heads}/{kv_heads} heads, {limits:?}: {s:?} beyond {ceiling:?} for qo {qo:?} kv {kv:?}"
                    );
                }
            }
        }
    }
}
