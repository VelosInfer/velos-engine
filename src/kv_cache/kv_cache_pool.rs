//! KvCachePool — the uniform interpreter (`docs/kv-cache-design.md` step 3).
//! Calls the [`CacheSpec`] interface and holds no type knowledge — not even
//! a `match`. Interface skeleton only — bodies are `todo!()` pending review.

#![allow(dead_code)]
#![allow(unused_variables)]  // skeleton: todo!() bodies do not read params yet

use std::ops::Range;
use std::sync::Arc;

use hal_api::error::Result;

use super::cache_spec::{CacheSpec, Family, LayoutKind, PartSpec, Page};

/// The step-1 physical contract (review stand-in; the real adapter wraps
/// `hal_api::memory::VirtualMemory` and replaces this trait without touching
/// anything above): reserve address space once, commit/unmap fixed-size
/// MappingUnits on a grid.
///
/// One backing is shared by every pool of the model — that sharing IS the
/// cross-type physical interchange: a unit an empty pool unmapped becomes
/// available to any other pool's next commit.
pub trait MemBacking {
    /// Reserves `bytes` of address space; returns the byte range granted.
    /// The base never moves for the pool's whole lifetime.
    fn reserve(&mut self, bytes: usize) -> Result<Range<usize>>;
    /// Commits a MappingUnit at a granularity-aligned grid offset.
    /// A refusal is a RECOVERABLE error (the caller evicts and retries).
    fn commit(&mut self, offset: usize, bytes: usize) -> Result<()>;
    /// Unmaps a fully-empty MappingUnit, returning its physical.
    fn unmap(&mut self, offset: usize, bytes: usize) -> Result<()>;
    /// The device granularity — unit sizes must be its multiple.
    fn granularity(&self) -> usize;
}

/// Byte spans of every (layer, part), built ONCE at construction from the
/// spec's composition and [`LayoutKind`]; runtime is table lookups only.
/// Each region's stride covers ONE PAGE of that part (`units_per_page`
/// semantic units packed together — the NHD `[pages, page_tokens, heads,
/// head_dim]` shape).
///
/// - **LayerMajor**: each (layer, part) is a contiguous region of
///   `capacity × stride` bytes, ordered layer 0's parts, layer 1's, ...;
///   the kernel's per-layer operand is `base + region_offset(l, p)` and
///   the token stride is `units_per_page × part bytes` (NHD-natural);
/// - **TokenMajor**: all of one page's (layer, part) pieces are contiguous
///   in a record; records back to back — one contiguous extent per page
///   (single-range swap/evict); the kernel's page stride becomes
///   `page_bytes` (non-standard — see the pending GPU-verification item).
pub struct Layout {
    /// Region per (layer, part), in layout order.
    regions: Vec<Region>,
    /// One page's total bytes across all layers and parts (padding included).
    /// LayerMajor: Σ region strides; TokenMajor: the record size.
    page_bytes: usize,
    /// The arrangement this layout was built for.
    kind: LayoutKind,
}

/// One (layer, part) region of the reservation.
struct Region {
    layer: usize,
    part: usize,
    /// Region base within the reservation (LayerMajor), or the part's offset
    /// within one page's record (TokenMajor).
    offset: usize,
    /// Bytes per page in this region: `align_up(units_per_page × unit
    /// bytes)` — units packed CONTIGUOUSLY (unpadded) inside the page,
    /// padding only at the page level. This makes the in-page token stride
    /// exactly `kv_heads × head_dim` (NHD-natural), so the kernel strides
    /// derived from this table (`page = stride/elem`, `token =
    /// stride/units_per_page/elem`) match the shape-derived ones from the
    /// spec; the region stays the byte-truth authority either way.
    stride: usize,
}

impl Layout {
    /// Builds the arrangement the spec asks for, from one semantic unit's
    /// parts replicated across `layers` and packed `units_per_page` per page
    /// (all layers homogeneous — see [`CacheSpecCore`]).
    pub fn build(
        kind: LayoutKind,
        layers: usize,
        parts: &[PartSpec],
        units_per_page: usize,
        capacity_pages: usize,
    ) -> Self {
        todo!("interface review pending")
    }

    /// The arrangement this layout was built for.
    pub fn kind(&self) -> LayoutKind {
        todo!("interface review pending")
    }

    /// One page's total bytes across all layers and parts (padding included)
    /// — the pool's physical-accounting unit.
    pub fn page_bytes(&self) -> usize {
        todo!("interface review pending")
    }

    /// Byte offset of one (layer, part) — the kernel operand base is
    /// `reservation_base + region_offset(layer, part)` under either
    /// arrangement (LayerMajor: a region base; TokenMajor: the in-record
    /// offset, with page addressing at `page_bytes` stride).
    pub fn region_offset(&self, layer: usize, part: usize) -> usize {
        todo!("interface review pending")
    }
}

/// State of one MappingUnit grid cell — the physical-side ledger.
///
/// The index is the unit's grid position (`offset ÷ unit_bytes`); the array
/// is fixed-length at init (reservation ÷ unit_bytes cells — capacity,
/// page_bytes and unit_bytes are all init-fixed), so lookups are O(1) and
/// the order is the grid order. `Mapped` with `live == 0` is the reclaim
/// candidate; units with live entries are never unmapped (回收钉扎).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum UnitState {
    /// No physical committed at this grid offset.
    Unmapped,
    /// Physical committed; `live` = allocated pages touching this unit.
    Mapped { live: u32 },
}

/// State of one page (the pool's internal bookkeeping).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum PageState {
    /// No MappingUnit backing.
    Unbacked,
    /// Backed and free to hand out.
    Free,
    /// Handed out.
    Allocated,
}

/// The per-type pool: owns one reservation, hands out pages, commits
/// MappingUnits on demand. All type differences enter ONLY through
/// `spec` — the pool contains no branch on cache kind. The page is the
/// pool's allocation/accounting unit (`page_bytes` of physical per page);
/// driver-facing commits still batch at granularity multiples — pages
/// live INSIDE MappingUnits (compressed pages are sub-granularity).
pub struct KvCachePool {
    /// The spec handle: the ONLY place type differences enter. Cloned out
    /// to whoever derives facts (an owned Arc — no borrow conflicts).
    pub(crate) spec: Arc<dyn CacheSpec>,
    /// Construction-time interpretation of `spec.parts()` + `page_tokens` —
    /// runtime is lookups.
    pub(crate) layout: Layout,
    /// VA capacity in pages (the hard cap; the reservation derives from it).
    pub(crate) capacity: usize,
    /// Bytes per page (layout-derived) — the pool's physical-accounting
    /// unit; NOT the driver commit granularity (that is `unit_bytes`).
    pub(crate) page_bytes: usize,
    /// MappingUnit size: granularity-multiple, init-fixed (design step 1) —
    /// the driver-facing commit granularity; pages pack inside units.
    pub(crate) unit_bytes: usize,
    /// Pages per growth step: every region gains ≥ 1 unit.
    pub(crate) growth_pages: usize,
    /// VA range granted by the backing; the base never moves.
    pub(crate) reservation: Range<usize>,
    /// Physical-side ledger: one grid cell per MappingUnit, indexed by grid
    /// position (fixed length, O(1) lookups) — see [`UnitState`].
    pub(crate) units: Vec<UnitState>,
    /// Per-page state; index == page id.
    pub(crate) state: Vec<PageState>,
    /// LIFO free stack (design step 3, pending confirmation).
    pub(crate) free: Vec<Page>,
    /// Handed-out page count.
    pub(crate) allocated: usize,
}

impl KvCachePool {
    /// Reserves the pool's whole address space and prepares it empty: no
    /// physical is committed until the first `alloc`. Builds the layout
    /// from the spec (`parts` packed `page_tokens/ratio` per page) and
    /// derives the reservation from `capacity_pages × page_bytes`.
    pub fn new(spec: Arc<dyn CacheSpec>, capacity_pages: usize, backing: &mut dyn MemBacking) -> Result<Self> {
        todo!("interface review pending")
    }

    /// The spec handle, cloned out to derive facts anywhere — an owned Arc,
    /// usable while the pool is mutably borrowed.
    pub fn spec(&self) -> Arc<dyn CacheSpec> {
        todo!("interface review pending")
    }

    /// Pure delegation — NO type branch in the pool, not even the conversion:
    /// whether it serves full, compressed or state semantics is decided
    /// entirely below the [`CacheSpec`] interface. `seq_len` is the
    /// cumulative sequence length (target state), not a delta.
    pub fn pages_for(&self, seq_len: usize) -> usize {
        todo!("interface review pending")
    }

    /// The family, for the manager's ledger dispatch — delegated to the
    /// spec's derived read (like [`Self::pages_for`]: no type branch here).
    pub fn family(&self) -> Family {
        todo!("interface review pending")
    }

    /// Reservation base — the address every kernel operand derives from.
    pub fn base(&self) -> usize {
        todo!("interface review pending")
    }

    /// The construction-time layout (page bytes, region offsets).
    pub fn layout(&self) -> &Layout {
        todo!("interface review pending")
    }

    /// VA capacity in pages (the hard cap).
    pub fn capacity(&self) -> usize {
        todo!("interface review pending")
    }

    /// Handed-out page count.
    pub fn allocated(&self) -> usize {
        todo!("interface review pending")
    }

    /// Backed, unallocated page count.
    pub fn num_free(&self) -> usize {
        todo!("interface review pending")
    }

    /// Live MappingUnit count.
    pub fn num_units(&self) -> usize {
        todo!("interface review pending")
    }

    /// Hands out `count` pages. Pure accounting on the fast path (free-list
    /// pops + live counts); MappingUnits are committed only when the list
    /// runs dry. The pool does not know or care WHY the caller wants them.
    ///
    /// `Err(OutOfMemory)` is recoverable with two meanings the caller
    /// distinguishes by retrying: the backend refused more physical (evict
    /// and retry) or the page capacity is exhausted (only a rebuild with a
    /// larger capacity helps).
    pub fn alloc(&mut self, count: usize, backing: &mut dyn MemBacking) -> Result<Vec<Page>> {
        todo!("interface review pending")
    }

    /// Returns pages to the free list — pure accounting, zero driver calls.
    /// Double free panics loudly.
    pub fn free(&mut self, pages: &[Page]) {
        todo!("interface review pending")
    }

    /// Returns the physical of every fully-empty unit (the step-1 reclaim
    /// primitive). Caller contract: no enqueued-but-unfinished kernel may
    /// still read the freed entries — call at a step boundary with the
    /// stream drained; frequency/anti-thrash policy is the scheduler's.
    pub fn reclaim(&mut self, backing: &mut dyn MemBacking) -> Result<usize> {
        todo!("interface review pending")
    }
}
