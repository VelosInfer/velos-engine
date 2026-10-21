//! Per-forward paged-attention metadata, built by the engine and handed to the
//! attention layers through [`Inputs`](super::Inputs).
//!
//! The ragged structure of a paged-prefill batch — the `indptr` arrays and the
//! block table — is *batch* state: identical for every attention layer and
//! derivable only from which requests are in the batch and the KV-cache page
//! table the engine owns. So the engine builds it **once** per forward and each
//! attention sub-layer only reads it (see [`PagedRagged`]); it is not a per-layer
//! model-graph concern, which is why it lives here rather than in the block.
//!
//! [`KvMeta`] owns that backing — the host `indptr` arrays (which [`PagedRagged`]
//! borrows) and the device buffers (frame-backed) — and lends a [`PagedRagged`]
//! view via [`KvMeta::ragged`].

use hal_api::ops::attention::{KvLayout, PagedRagged};

use crate::tensor_mem::Tensor;

// Only the test-gated stub constructor needs these; the permanent API
// (`ragged`, the fields) does not.
#[cfg(any(test, feature = "test-stubs"))]
use hal_api::dtype::DType;
#[cfg(any(test, feature = "test-stubs"))]
use hal_api::error::Result;
#[cfg(any(test, feature = "test-stubs"))]
use hal_api::{Executor, PinnedScratch};
#[cfg(any(test, feature = "test-stubs"))]
use crate::tensor_mem::Frame;

/// Owns one forward's paged-prefill ragged backing. Build it from the frame in
/// the forward, then put [`KvMeta::ragged`] into [`Inputs`](super::Inputs).
///
/// The device buffers come from the per-forward `frame`, so a `KvMeta<'f>`
/// cannot outlive that frame; the host arrays are owned here, so the borrowed
/// [`PagedRagged`] cannot outlive the `KvMeta`. Together those keep the view the
/// attention kernel dereferences from dangling.
pub struct KvMeta<'f> {
    /// `[batch+1]` query-row offsets, host copy — borrowed by the ragged.
    qo_host: Vec<i32>,
    /// `[batch+1]` page offsets, host copy — borrowed by the ragged.
    kvp_host: Vec<i32>,
    /// Device copies the kernel dereferences; frame-backed, kept alive here.
    qo_indptr: Tensor<'f>,
    page_indptr: Tensor<'f>,
    page_indices: Tensor<'f>,
    last_page_len: Tensor<'f>,
    page_size: u32,
    layout: KvLayout,
    /// Host-pinned buffers the device `indptr` / block-table copies were sourced
    /// from. The copies are enqueue-only (no per-copy sync), so the source must
    /// outlive them — this keeps it alive for the whole forward; its drop frees
    /// the page-locked memory, which synchronizes the stream on a real
    /// accelerator, after every launch that read the device copies has been
    /// issued. A bringup-stub concern (the pinned staging is hardcoded here, not
    /// in the executor); the real scheduler-driven path stages its own way.
    #[cfg(any(test, feature = "test-stubs"))]
    _staging: Vec<PinnedScratch>,
}

impl<'f> KvMeta<'f> {
    /// **Bringup stub** (gated to tests and the `test-stubs` feature, so no production path can reach it).
    /// Metadata for a single request of `tokens` query rows whose KV is its own
    /// freshly-allocated page — the degenerate shape the test forwards run (one
    /// request, one page, so `tokens <= page_size`). Not a mock: the kernel really
    /// dereferences these buffers; this is just the simplest *valid* topology. The
    /// real scheduler-driven constructor will build the multi-request / multi-page
    /// form from the batch and the KV-cache page table — identical field meanings,
    /// only the arrays grow — and replaces this stub.
    ///
    /// Allocates the device `indptr` / block-table buffers from `frame` and
    /// stages the host arrays into them through retained host-pinned buffers (see
    /// [`stage_i32`]). The copies route through `exec`, so under a dry-run
    /// (sizing) executor they are vetoed — the buffers are counted but not written
    /// — the same contract the attention layer relied on when it built these
    /// inline. The pinned sources are kept in `_staging` so the enqueue-only
    /// copies can complete before they free.
    #[cfg(any(test, feature = "test-stubs"))]
    pub fn stub_single_request(
        frame: &'f Frame<'_>,
        exec: &Executor,
        tokens: usize,
        page_size: u32,
    ) -> Result<Self> {
        // One request spanning all `tokens` query rows, holding one KV page
        // (physical page 0) with `tokens` valid slots.
        let num_pages = 1usize;
        let qo_host = vec![0i32, tokens as i32];
        let kvp_host = vec![0i32, num_pages as i32];

        let (qo_indptr, qo_pin) = stage_i32(frame, exec, &qo_host)?;
        let (page_indptr, kvp_pin) = stage_i32(frame, exec, &kvp_host)?;
        let (page_indices, pi_pin) = stage_i32(frame, exec, &[0i32])?;
        let (last_page_len, lpl_pin) = stage_i32(frame, exec, &[tokens as i32])?;

        Ok(Self {
            qo_host,
            kvp_host,
            qo_indptr,
            page_indptr,
            page_indices,
            last_page_len,
            page_size,
            layout: KvLayout::Nhd,
            _staging: vec![qo_pin, kvp_pin, pi_pin, lpl_pin],
        })
    }

    /// A [`PagedRagged`] view over this metadata, for [`Inputs`](super::Inputs).
    /// Borrows `self`, so the `KvMeta` must outlive the forward that reads it.
    pub fn ragged(&self) -> PagedRagged<'_> {
        PagedRagged {
            qo_indptr_host: &self.qo_host,
            kv_page_indptr_host: &self.kvp_host,
            qo_indptr: self.qo_indptr.ptr(),
            page_indptr: self.page_indptr.ptr(),
            page_indices: self.page_indices.ptr(),
            last_page_len: self.last_page_len.ptr(),
            page_size: self.page_size,
            layout: self.layout,
        }
    }
}

/// Allocate a device `[data.len()]` i32 tensor and seed it from `data`, staging
/// through a **retained** host-pinned buffer: the i32s are written into the
/// pinned buffer, then an enqueue-only [`Executor::copy_h2d`] uploads them. The
/// pinned buffer is returned alongside the tensor so the caller keeps it alive
/// until the stream has drained — the executor no longer owns any throwaway
/// staging or forced synchronize (that bringup-stub policy lives here instead).
///
/// Under a sizing dry run the `copy_h2d` is vetoed, so the device placeholder is
/// never dereferenced; the pinned buffer is plain host memory, so writing it is
/// harmless and it is absent from the device high-water mark.
#[cfg(any(test, feature = "test-stubs"))]
fn stage_i32<'f>(frame: &'f Frame<'_>, exec: &Executor, data: &[i32]) -> Result<(Tensor<'f>, PinnedScratch)> {
    let mut dev = frame.tensor(DType::I32, &[data.len()]);
    let pin = exec.pinned_scratch(core::mem::size_of_val(data))?;
    // SAFETY: HostPinned memory is host-addressable (its contract) and `pin` is
    // sized for exactly `data.len()` i32.
    unsafe {
        core::ptr::copy_nonoverlapping(data.as_ptr(), pin.workspace().ptr.base as *mut i32, data.len());
    }
    exec.copy_h2d(dev.as_mut(), pin.workspace())?;
    Ok((dev, pin))
}
