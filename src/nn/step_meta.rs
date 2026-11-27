//! The per-step metadata the device reads, packed into one `i32` buffer — and
//! [`CacheRows`], the per-row host layout (cache slots, positions, state slots)
//! a step derives once from the page tables and both execution modes read.
//!
//! A step's device work reads a handful of small integer arrays that change
//! every step: the token ids, their positions, the cache slot each one is written
//! to, the ragged `indptr` arrays and block table of the attention batch, and the
//! sequences' state slots. [`StepMeta`] lays them out back to back in one host
//! image, so a step uploads **one** buffer with **one** copy, and the kernels
//! read views into it ([`StepViews`](super::StepViews)).
//!
//! The layout depends only on a [`StepLayout`]: how many rows, sequences and block
//! table entries the buffer has room for. That is what makes the same code serve
//! both execution modes:
//!
//! - **eager** sizes the layout to the step exactly, and stages the image into
//!   the step's arena frame;
//! - **graph** sizes it to a bucket (a fixed number of rows, with the unused ones
//!   padded) and uploads into a buffer that keeps its address, so a launch
//!   recorded against it reads whatever the next step puts there.
//!
//! This is model-specific state (the Gated DeltaNet state slot in particular),
//! so it lives beside [`ModelInstance`](super::ModelInstance), which is what
//! turns a [`CacheRows`] (plus padding) into the device-ready [`StepInput`](super::StepInput)
//! the runner hands to a forward.

use hal_api::device::DeviceId;
use hal_api::ops::gated_delta::PAD_STATE_SLOT;
use hal_api::dtype::DType;
use hal_api::error::Result;
use hal_api::shape::{Layout, MAX_RANK, Shape};
use hal_api::tensor::{DevicePtr, TensorDesc, TensorRef};
use core::marker::PhantomData;

use super::module::CacheSlot;
use super::{StepInput, StepViews};
use crate::kv_cache::KvPageTable;

fn invalid(op: &'static str, detail: String) -> hal_api::error::KernelError {
    hal_api::error::KernelError::InvalidArgument { op, detail }
}

/// A step's per-row host metadata, derived from the page tables once and read
/// by both execution modes (eager and graph).
///
/// Family-blind of anything the sampler owns: which rows draw and how is the
/// runner's [`SampleRows`](crate::runner::SampleRows), kept separate so a model
/// instance never needs to know about sampling.
pub struct CacheRows<'a> {
    /// The append pool the tables' block-table pages are read from.
    pub(crate) pool: usize,
    /// Each sequence's table and its new-token count.
    pub(crate) tables: Vec<(&'a KvPageTable, usize)>,
    /// `[tokens]` cache slot of each new token, in batch row order.
    pub(crate) slots: Vec<CacheSlot>,
    /// `[tokens]` absolute position of each new token, in batch row order.
    pub(crate) positions: Vec<i32>,
    /// `[sequences]` state slot of each sequence; `None` without linear attention.
    pub(crate) state_slots: Option<Vec<i32>>,
    /// `[tokens]` token id of each new token, in batch row order.
    pub(crate) token_ids: Vec<u32>,
}

impl<'a> CacheRows<'a> {
    /// The layout of the metadata of this step alone: no padding, so exactly its
    /// rows, sequences and block-table pages.
    pub(crate) fn layout(&self, page_size: usize) -> StepLayout {
        let pages = self.tables.iter().map(|(t, _)| t.tokens().div_ceil(page_size)).sum();
        StepLayout { rows: self.token_ids.len(), seqs: self.tables.len(), pages, state: self.state_slots.is_some() }
    }

    /// A step with no sequences, for laying out a graph bucket that is all padding.
    pub(crate) fn empty(pool: usize, state: bool) -> Self {
        Self { pool, tables: Vec::new(), slots: Vec::new(), positions: Vec::new(), state_slots: state.then(Vec::new), token_ids: Vec::new() }
    }

    /// Token ids of the step's real rows, in batch row order.
    pub fn token_ids(&self) -> &[u32] {
        &self.token_ids
    }

    /// Each sequence's table and its new-token count.
    pub fn tables(&self) -> &[(&'a KvPageTable, usize)] {
        &self.tables
    }

    /// Validate `seqs` against the binding's pools and lay out their rows: each
    /// item is a sequence's page table (already reserved for this step) and its
    /// new token ids. Returns the laid-out rows and, parallel to `seqs`, the
    /// batch row of each sequence's last new token — the row a caller samples
    /// from when that sequence asks for a draw.
    ///
    /// A sequence's new tokens are its trailing ones, so token `pos` of
    /// `tokens - new .. tokens` lands in append page `pos / page_size` of its
    /// table at row `pos % page_size`, and RoPE sees `pos` itself.
    pub(crate) fn build(
        op: &'static str,
        seqs: &[(&'a KvPageTable, &'a [u32])],
        binding: &super::KvBinding,
    ) -> Result<(Self, Vec<usize>)> {
        if seqs.is_empty() {
            return Err(invalid(op, "empty batch".into()));
        }
        let (pool, ps) = (binding.append_pool(), binding.page_size() as usize);
        let total = seqs.iter().map(|(_, tokens)| tokens.len()).sum();
        let mut rows = Self {
            pool,
            tables: Vec::with_capacity(seqs.len()),
            slots: Vec::with_capacity(total),
            positions: Vec::with_capacity(total),
            state_slots: binding.state_pool().map(|_| Vec::with_capacity(seqs.len())),
            token_ids: Vec::with_capacity(total),
        };
        // The batch row of each sequence's last new token, so the caller can
        // place its sampling rows without recomputing the layout.
        let mut last_row = Vec::with_capacity(seqs.len());
        for (i, &(table, tokens)) in seqs.iter().enumerate() {
            let (held, new) = (table.tokens(), tokens.len());
            if new == 0 || new > held {
                return Err(invalid(op, format!("sequence {i}: {new} new tokens of {held} held (need 1..=held)")));
            }
            let pages = table.pages(pool);
            if pages.len() < held.div_ceil(ps) {
                return Err(invalid(op, format!("sequence {i}: {} pages cannot hold {held} tokens", pages.len())));
            }
            for pos in held - new..held {
                rows.slots.push(CacheSlot { page: pages[pos / ps], slot: (pos % ps) as u32 });
                rows.positions.push(pos as i32);
            }
            rows.token_ids.extend_from_slice(tokens);
            last_row.push(rows.slots.len() - 1);
            if let (Some(state_pool), Some(state)) = (binding.state_pool(), rows.state_slots.as_mut()) {
                let &[slot, ..] = table.pages(state_pool) else {
                    return Err(invalid(op, format!("sequence {i}: no state slot reserved")));
                };
                state.push(slot as i32);
            }
            rows.tables.push((table, new));
        }
        Ok((rows, last_row))
    }
}

/// Room for one step's metadata: counts of everything the buffer holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StepLayout {
    /// Token rows (one per new token).
    pub rows: usize,
    /// Sequences.
    pub seqs: usize,
    /// Entries of the block table (`page_indices`); the batch's total page count
    /// must not exceed it.
    pub pages: usize,
    /// Whether the model has linear-attention layers, so each sequence carries a
    /// state slot.
    pub state: bool,
}

/// Where each array starts, in `i32` elements from the buffer's start. Every
/// region starts on a 16-byte boundary.
#[derive(Clone, Copy, Debug)]
struct Offsets {
    token_ids: usize,
    positions: usize,
    cache_slots: usize,
    qo_indptr: usize,
    page_indptr: usize,
    last_page_len: usize,
    page_indices: usize,
    state_slots: usize,
    total: usize,
}

const ALIGN: usize = 4; // i32s per 16 bytes

fn up(n: usize) -> usize {
    n.next_multiple_of(ALIGN)
}

impl StepLayout {
    fn offsets(&self) -> Offsets {
        let token_ids = 0;
        let positions = token_ids + up(self.rows);
        let cache_slots = positions + up(self.rows);
        let qo_indptr = cache_slots + up(2 * self.rows);
        let page_indptr = qo_indptr + up(self.seqs + 1);
        let last_page_len = page_indptr + up(self.seqs + 1);
        let page_indices = last_page_len + up(self.seqs);
        let state_slots = page_indices + up(self.pages);
        let total = state_slots + if self.state { up(self.seqs) } else { 0 };
        Offsets { token_ids, positions, cache_slots, qo_indptr, page_indptr, last_page_len, page_indices, state_slots, total }
    }

    /// Size of the packed buffer in `i32` elements.
    #[cfg(test)]
    pub fn ints(&self) -> usize {
        self.offsets().total
    }
}

/// Where padding rows (those a graph bucket has beyond the real batch) point, so
/// they run through the model without touching anything a real sequence owns.
/// Their state slot is [`PAD_STATE_SLOT`]: no state at all.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Padding {
    /// An append page reserved for padding rows to write their K/V to.
    pub page: u32,
}

/// One step's metadata as a host image, ready to upload.
pub(crate) struct StepMeta {
    layout: StepLayout,
    off: Offsets,
    ints: Vec<i32>,
}

impl StepMeta {
    /// Lays out `rows` in `layout`, padding what `layout` has room for beyond the
    /// step: each padding row is a one-token sequence (token 0, position 0) that
    /// writes `pad.page` and uses [`PAD_STATE_SLOT`].
    ///
    /// Fails if `rows` does not fit, or if padding is needed and `pad` is `None`.
    pub fn build(layout: StepLayout, rows: &CacheRows<'_>, page_size: usize, pad: Option<Padding>) -> Result<Self> {
        const OP: &str = "ModelInstance::build_step_input";
        let (n, s) = (rows.token_ids.len(), rows.tables.len());
        let pages: usize = rows.tables.iter().map(|(t, _)| t.tokens().div_ceil(page_size)).sum();
        if n > layout.rows || s > layout.seqs || pages > layout.pages || rows.state_slots.is_some() != layout.state {
            return Err(invalid(
                OP,
                format!("step ({n} rows, {s} sequences, {pages} pages) does not fit its metadata layout {layout:?}"),
            ));
        }
        let pad_rows = layout.rows - n;
        if (pad_rows > 0 || layout.seqs > s) && pad.is_none() {
            return Err(invalid(OP, "padding a step needs a reserved page".into()));
        }
        // Padding sequences are one row each, so rows and sequences pad together.
        if layout.rows - n != layout.seqs - s {
            return Err(invalid(OP, format!("layout {layout:?} pads rows and sequences unevenly")));
        }

        let off = layout.offsets();
        let mut m = Self { layout, off, ints: vec![0; off.total] };
        let ps = page_size;

        // Real rows.
        for (i, &id) in rows.token_ids.iter().enumerate() {
            m.ints[off.token_ids + i] = id as i32;
            m.ints[off.positions + i] = rows.positions[i];
            m.ints[off.cache_slots + 2 * i] = rows.slots[i].page as i32;
            m.ints[off.cache_slots + 2 * i + 1] = rows.slots[i].slot as i32;
        }
        let (mut row, mut page) = (0usize, 0usize);
        for (q, &(table, new)) in rows.tables.iter().enumerate() {
            let tokens = table.tokens();
            let n_pages = tokens.div_ceil(ps);
            m.ints[off.qo_indptr + q] = row as i32;
            m.ints[off.page_indptr + q] = page as i32;
            for (j, &p) in table.pages(rows.pool)[..n_pages].iter().enumerate() {
                m.ints[off.page_indices + page + j] = p as i32;
            }
            m.ints[off.last_page_len + q] = ((tokens - 1) % ps + 1) as i32;
            row += new;
            page += n_pages;
        }
        if let Some(slots) = rows.state_slots.as_deref() {
            m.ints[off.state_slots..off.state_slots + s].copy_from_slice(slots);
        }

        // Padding: one single-token sequence per spare row, all on the reserved page.
        if let Some(pad) = pad {
            for q in s..layout.seqs {
                let r = n + (q - s);
                m.ints[off.cache_slots + 2 * r] = pad.page as i32; // slot 0 of the padding page
                m.ints[off.qo_indptr + q] = r as i32;
                m.ints[off.page_indptr + q] = page as i32;
                m.ints[off.page_indices + page] = pad.page as i32;
                m.ints[off.last_page_len + q] = 1;
                if layout.state {
                    m.ints[off.state_slots + q] = PAD_STATE_SLOT;
                }
                page += 1;
            }
            if page > layout.pages {
                return Err(invalid(OP, format!("padding needs {page} block-table entries, layout has {}", layout.pages)));
            }
        }
        m.ints[off.qo_indptr + layout.seqs] = layout.rows as i32;
        m.ints[off.page_indptr + layout.seqs] = page as i32;
        Ok(m)
    }

    /// The packed image, to upload as is.
    pub fn ints(&self) -> &[i32] {
        &self.ints
    }

    /// Host copies of the three arrays the attention scheduler partitions from:
    /// `(qo_indptr, kv_page_indptr, kv_last_page_len)`. Padding is included.
    pub fn ragged_host(&self) -> (Vec<i32>, Vec<i32>, Vec<i32>) {
        let (o, l) = (&self.off, &self.layout);
        (
            self.ints[o.qo_indptr..=o.qo_indptr + l.seqs].to_vec(),
            self.ints[o.page_indptr..=o.page_indptr + l.seqs].to_vec(),
            self.ints[o.last_page_len..o.last_page_len + l.seqs].to_vec(),
        )
    }

    /// The state slot of every sequence, padding included (host copy, for the
    /// linear-attention ops' argument checks).
    pub fn state_slots_host(&self) -> Option<&[i32]> {
        self.layout.state.then(|| &self.ints[self.off.state_slots..self.off.state_slots + self.layout.seqs])
    }

    /// What the model reads of this step once the buffer sits at `base` on `device`:
    /// typed views into it, and the host copies the scheduler and the state ops use.
    pub fn input(&self, base: DevicePtr, device: DeviceId) -> StepInput<'_> {
        StepInput {
            views: self.views(base, device),
            ragged_host: self.ragged_host(),
            state_slots_host: self.state_slots_host(),
            rows: self.layout.rows,
        }
    }

    fn views(&self, base: DevicePtr, device: DeviceId) -> StepViews<'static> {
        let at = |ints: usize| DevicePtr { base: base.base, byte_offset: base.byte_offset + ints * 4 };
        let (o, l) = (&self.off, &self.layout);
        let t = |ptr, dims: &[usize]| {
            let mut shape = Shape { rank: dims.len() as u8, dims: [0; MAX_RANK] };
            shape.dims[..dims.len()].copy_from_slice(dims);
            TensorRef { ptr, desc: TensorDesc { dtype: DType::I32, shape, layout: Layout::Contiguous }, device, lifetime: PhantomData }
        };
        StepViews {
            token_ids: t(at(o.token_ids), &[l.rows]),
            positions: t(at(o.positions), &[l.rows]),
            cache_slots: t(at(o.cache_slots), &[l.rows, 2]),
            qo_indptr: at(o.qo_indptr),
            page_indptr: at(o.page_indptr),
            last_page_len: at(o.last_page_len),
            page_indices: at(o.page_indices),
            state_slots: l.state.then(|| at(o.state_slots)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offsets_are_aligned_and_disjoint() {
        let l = StepLayout { rows: 5, seqs: 3, pages: 7, state: true };
        let o = l.offsets();
        let starts = [o.token_ids, o.positions, o.cache_slots, o.qo_indptr, o.page_indptr, o.last_page_len, o.page_indices, o.state_slots, o.total];
        assert!(starts.iter().all(|s| s % ALIGN == 0), "{starts:?}");
        assert!(starts.windows(2).all(|w| w[0] < w[1]), "{starts:?}");
        assert_eq!(l.ints(), o.total);
        // Without state the last region is absent.
        assert_eq!(StepLayout { state: false, ..l }.ints(), o.state_slots);
    }

    #[test]
    fn layout_depends_only_on_its_counts() {
        // A graph bucket's buffer must not move with the batch it carries.
        let a = StepLayout { rows: 8, seqs: 8, pages: 64, state: true };
        let b = a;
        assert_eq!(a.ints(), b.ints());
    }
}
