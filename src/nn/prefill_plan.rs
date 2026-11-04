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

use core::marker::PhantomData;

use hal_api::error::Result;
use hal_api::memory::Workspace;
use hal_api::ops::attention::{PagedAttnWorkspace, PagedPrefillShape, PagedRagged};
use hal_api::{Executor, PreparedAttn};

use crate::tensor_mem::{Staging, Tensor};

use hal_api::dtype::DType;

use crate::config::DecoderConfig;
use crate::tensor_mem::Frame;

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
    /// Device scratch for the scheduler's CTA work-assignment arrays. Frame-backed,
    /// so a sizing dry run counts it — allocated once here, not once per layer.
    device_int: Tensor<'f>,
    /// Device scratch for split-KV partial outputs; may be zero-sized.
    device_float: Tensor<'f>,
    device_int_bytes: usize,
    device_float_bytes: usize,
    /// Page-locked host buffer the scheduler stages the int arrays through at
    /// prepare time. Owned here so the [`PreparedAttn`] that borrows it outlives
    /// the prepare call; host memory, so it is *not* in the device high-water.
    host: Staging<'f>,
}

impl<'f> PrefillPlan<'f> {
    /// A plan for one batch: the per-rank attention shape from `cfg` + `spec`,
    /// over the `ragged` batch of `total_rows` query rows. Sizes and allocates
    /// the workspace; does not yet run the scheduler (see [`Self::prepared`]).
    ///
    /// Allocating the device workspace from `frame` is what keeps the sizing dry
    /// run honest; the workspace-size query is pure host computation and runs for
    /// real even under the dry-run executor, so the counted bytes are exact.
    pub fn new(
        frame: &'f Frame<'_>,
        exec: &Executor,
        cfg: &DecoderConfig,
        spec: ParallelSpec,
        ragged: &PagedRagged<'_>,
        total_rows: usize,
    ) -> Result<Self> {
        let shape = PagedPrefillShape {
            total_qo_rows: total_rows as u32,
            batch_size: (ragged.qo_indptr_host.len() - 1) as u32,
            num_qo_heads: spec.shard(cfg.qo_heads as usize) as u32,
            num_kv_heads: spec.shard(cfg.kv_heads as usize) as u32,
            head_dim: cfg.head_dim,
            page_size: cfg.page_size,
            causal: true,
        };
        let sizes = exec.prepare_paged_prefill_workspace_size(&shape, ragged)?;
        let device_int = frame.tensor(DType::U8, &[sizes.device_int_bytes]);
        let device_float = frame.tensor(DType::U8, &[sizes.device_float_bytes]);
        let host = frame.pinned_scratch(exec, sizes.host_int_bytes)?;
        Ok(Self {
            shape,
            device_int,
            device_float,
            device_int_bytes: sizes.device_int_bytes,
            device_float_bytes: sizes.device_float_bytes,
            host,
        })
    }

    /// **Bringup stub** (`#[cfg(test)]`-gated): [`Self::new`] for the
    /// single-request batch of [`KvMeta::stub_single_request`](super::KvMeta).
    #[cfg(any(test, feature = "test-stubs"))]
    pub fn stub_single_shape(
        frame: &'f Frame<'_>,
        exec: &Executor,
        cfg: &DecoderConfig,
        spec: ParallelSpec,
        ragged: &PagedRagged<'_>,
        tokens: usize,
    ) -> Result<Self> {
        Self::new(frame, exec, cfg, spec, ragged, tokens)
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
            device_int: Workspace {
                ptr: self.device_int.ptr(),
                size: self.device_int_bytes,
                lifetime: PhantomData,
            },
            device_float: Workspace {
                ptr: self.device_float.ptr(),
                size: self.device_float_bytes,
                lifetime: PhantomData,
            },
            host_int: self.host.workspace(),
        };
        let (prepared, _) = exec.prepare_paged_prefill(&self.shape, ragged, ws)?;
        Ok(prepared)
    }
}
