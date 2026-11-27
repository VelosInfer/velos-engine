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

use hal_api::Executor;
use hal_api::dtype::DType;
use hal_api::error::Result;
use hal_api::tensor::DevicePtr;

use crate::kv_cache::KvPageTable;
use crate::nn::stage;
use crate::tensor_mem::{Frame, Staging, Tensor};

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
    /// `[batch]` valid slots of each request's last page, host copy — borrowed by
    /// the ragged.
    last_host: Vec<i32>,
    /// Device copies the kernel dereferences. Frame-backed (kept alive by
    /// `_backing`) when this was built from tables, or views into a packed
    /// step buffer (see [`Self::from_parts`]).
    qo_indptr: DevicePtr,
    page_indptr: DevicePtr,
    page_indices: DevicePtr,
    last_page_len: DevicePtr,
    page_size: u32,
    layout: KvLayout,
    /// Host-pinned buffers the device `indptr` / block-table copies were sourced
    /// from. The copies are enqueue-only (no per-copy sync), so the source must
    /// outlive them. These are views; the frame owns their allocations and
    /// drains its stream before releasing them, including on early errors.
    _staging: Vec<Staging<'f>>,
    /// The frame tensors behind the device pointers, when there are any.
    _backing: Vec<Tensor<'f>>,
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
    /// [`stage`]). The copies route through `exec`, so under a dry-run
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

        let (qo_indptr, qo_pin) = stage(frame, exec, DType::I32, &qo_host)?;
        let (page_indptr, kvp_pin) = stage(frame, exec, DType::I32, &kvp_host)?;
        let (page_indices, pi_pin) = stage(frame, exec, DType::I32, &[0i32])?;
        let (last_page_len, lpl_pin) = stage(frame, exec, DType::I32, &[tokens as i32])?;

        Ok(Self {
            qo_host,
            kvp_host,
            last_host: vec![tokens as i32],
            qo_indptr: qo_indptr.ptr(),
            page_indptr: page_indptr.ptr(),
            page_indices: page_indices.ptr(),
            last_page_len: last_page_len.ptr(),
            page_size,
            layout: KvLayout::Nhd,
            _staging: vec![qo_pin, kvp_pin, pi_pin, lpl_pin],
            _backing: vec![qo_indptr, page_indptr, page_indices, last_page_len],
        })
    }

    /// The real batch constructor: metadata for a batch of sequences, each
    /// given as its page table plus how many of its **trailing** tokens are new
    /// query rows this forward. `pool` names the append pool whose pages the
    /// attention layers read; `page_size` is that pool's tokens per page.
    ///
    /// The tables must already be reserved for this step (the scheduler's
    /// `reserve` runs before the forward), so `table.tokens()` counts the new
    /// tokens too and the owned pages cover all of them. Per sequence `s`:
    ///
    /// - `qo_indptr[s+1] - qo_indptr[s]` = its new tokens;
    /// - its pages are the first `ceil(tokens / page_size)` of the pool's
    ///   account (the table may hold no more — append pages are allocated
    ///   exactly by `pages_for`), concatenated into `page_indices`;
    /// - `last_page_len` = valid slots of its final page, in `1..=page_size`.
    ///
    /// The query rows are the *last* `new` positions of each sequence, which is
    /// the causal-offset convention every paged-prefill kernel follows: query
    /// `i` of a sequence with `kv_len` tokens and `qo_len` rows sits at position
    /// `kv_len - qo_len + i`.
    ///
    /// Staging and the sizing-veto contract are the stub's (see
    /// [`Self::stub_single_request`]).
    pub fn from_tables(
        frame: &'f Frame<'_>,
        exec: &Executor,
        tables: &[(&KvPageTable, usize)],
        pool: usize,
        page_size: u32,
    ) -> Result<Self> {
        let ps = page_size as usize;
        let mut qo_host = Vec::with_capacity(tables.len() + 1);
        let mut kvp_host = Vec::with_capacity(tables.len() + 1);
        let mut indices = Vec::new();
        let mut last = Vec::with_capacity(tables.len());
        qo_host.push(0i32);
        kvp_host.push(0i32);
        for &(table, new) in tables {
            let tokens = table.tokens();
            assert!(
                new >= 1 && new <= tokens,
                "a sequence contributes 1..=tokens new rows (got {new} of {tokens})",
            );
            let n_pages = tokens.div_ceil(ps);
            let pages = table.pages(pool);
            assert!(pages.len() >= n_pages, "table not reserved for {tokens} tokens");
            indices.extend(pages[..n_pages].iter().map(|&p| p as i32));
            qo_host.push(qo_host.last().unwrap() + new as i32);
            kvp_host.push(kvp_host.last().unwrap() + n_pages as i32);
            last.push(((tokens - 1) % ps + 1) as i32);
        }

        let (qo_indptr, qo_pin) = stage(frame, exec, DType::I32, &qo_host)?;
        let (page_indptr, kvp_pin) = stage(frame, exec, DType::I32, &kvp_host)?;
        let (page_indices, pi_pin) = stage(frame, exec, DType::I32, &indices)?;
        let (last_page_len, lpl_pin) = stage(frame, exec, DType::I32, &last)?;

        Ok(Self {
            qo_host,
            kvp_host,
            last_host: last,
            qo_indptr: qo_indptr.ptr(),
            page_indptr: page_indptr.ptr(),
            page_indices: page_indices.ptr(),
            last_page_len: last_page_len.ptr(),
            page_size,
            layout: KvLayout::Nhd,
            _staging: vec![qo_pin, kvp_pin, pi_pin, lpl_pin],
            _backing: vec![qo_indptr, page_indptr, page_indices, last_page_len],
        })
    }

    /// Metadata whose device arrays already exist, as views into a packed step
    /// buffer (see the runner's `StepMeta`). The host arrays are what the
    /// scheduler partitions from; the device pointers are what the kernel reads.
    /// Nothing is staged here, so this costs no copy and holds nothing.
    pub fn from_parts(
        host: (Vec<i32>, Vec<i32>, Vec<i32>),
        device: [DevicePtr; 4],
        page_size: u32,
    ) -> Self {
        let (qo_host, kvp_host, last_host) = host;
        let [qo_indptr, page_indptr, page_indices, last_page_len] = device;
        Self {
            qo_host,
            kvp_host,
            last_host,
            qo_indptr,
            page_indptr,
            page_indices,
            last_page_len,
            page_size,
            layout: KvLayout::Nhd,
            _staging: Vec::new(),
            _backing: Vec::new(),
        }
    }

    /// Metadata with the host arrays alone, its device pointers null: enough to
    /// size a plan's scratch, which reads only the lengths, and never to launch.
    pub fn host_only(host: (Vec<i32>, Vec<i32>, Vec<i32>), page_size: u32) -> Self {
        Self::from_parts(host, [DevicePtr { base: 0, byte_offset: 0 }; 4], page_size)
    }

    /// Total query rows (new tokens) across the batch.
    pub fn total_rows(&self) -> usize {
        *self.qo_host.last().unwrap_or(&0) as usize
    }

    /// A [`PagedRagged`] view over this metadata, for [`Inputs`](super::Inputs).
    /// Borrows `self`, so the `KvMeta` must outlive the forward that reads it.
    pub fn ragged(&self) -> PagedRagged<'_> {
        PagedRagged {
            qo_indptr_host: &self.qo_host,
            kv_page_indptr_host: &self.kvp_host,
            kv_last_page_len_host: &self.last_host,
            qo_indptr: self.qo_indptr,
            page_indptr: self.page_indptr,
            page_indices: self.page_indices,
            last_page_len: self.last_page_len,
            page_size: self.page_size,
            layout: self.layout,
        }
    }
}

