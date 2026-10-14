//! KvCachePool — the uniform interpreter (`docs/kv-cache-design.md` step 3).
//! Calls the [`CacheSpec`] interface and holds no type knowledge — not even
//! a `match`. Interface skeleton only — bodies are `todo!()` pending review.

#![allow(dead_code)]
#![allow(unused_variables)]  // skeleton: todo!() bodies do not read params yet

use std::ops::Range;
use std::sync::Arc;

use hal_api::error::Result;
use hal_api::stream::Stream;

use super::cache_spec::{CacheSpec, LayoutKind, PartSpec, Page};
use super::vmm::VmmManager;

/// The kernel-addressing facts for one (layer, part) — UNIFORM across
/// arrangements, so the ModelRunner composes operands without branching on
/// the arrangement:
///
/// `addr = base + offset + page × page_stride + in-page bytes`
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Operand {
    /// The part's base within the reservation — LayerMajor: its region
    /// base; TokenMajor: its offset inside one page's record.
    pub offset: usize,
    /// This part's page-to-page stride — LayerMajor: the region stride;
    /// TokenMajor: the record size.
    pub page_stride: usize,
}

/// How pages deploy across the reservation — ONE implementation per
/// arrangement; the concrete type IS the layout kind (the CacheSpec
/// principle applied to geometry: all differences below this trait, the
/// pool and its callers stay branch-free). Built ONCE at construction from
/// the spec's composition; runtime is table lookups and derived views.
pub trait Layout: Send + Sync {
    /// One page's total bytes across all layers and parts (padding
    /// included) — the pool's accounting unit.
    fn page_bytes(&self) -> usize;

    /// Page `q`'s deployment view: the VA ranges its data occupies — the
    /// management/transfer interface (`ensure`, `prewarm`, future swap).
    /// LayerMajor returns one slice per region (the scatter list); a
    /// single-element return IS the contiguous case (TokenMajor's page is
    /// one record) — consumers' single-copy fast path is just
    /// `len() == 1`, no variant to match on.
    fn slices(&self, page: Page) -> Vec<Range<usize>>;

    /// The addressing facts for one (layer, part) (see [`Operand`]) — what
    /// the ModelRunner composes kernel operands from.
    fn operand(&self, layer: usize, part: usize) -> Operand;
}

/// Builds the arrangement the spec declares — the ONE dispatch (construction
/// time only); from here on everything is trait calls with no branch.
pub fn build_layout(
    kind: LayoutKind,
    layers: usize,
    parts: &[PartSpec],
    units_per_page: usize,
    capacity_pages: usize,
) -> Arc<dyn Layout> {
    match kind {
        LayoutKind::LayerMajor => {
            Arc::new(LayerMajorLayout::new(layers, parts, units_per_page, capacity_pages))
        }
        LayoutKind::TokenMajor => {
            Arc::new(TokenMajorLayout::new(layers, parts, units_per_page, capacity_pages))
        }
    }
}

/// Layer-major deployment: each (layer, part) is a contiguous region of
/// `capacity × stride` bytes, layer 0's parts first, layer 1's, ... — the
/// kernel-ecosystem default (per-layer operands are NHD-natural;
/// FlashInfer-native). Pages cut VERTICALLY: page q's data is one
/// `stride`-byte slice inside EVERY region, so `slices` returns the
/// scatter list (one range per region).
pub struct LayerMajorLayout {
    /// One region per (layer, part), in layout order.
    regions: Vec<Region>,
    /// Σ region strides — one page's total bytes.
    page_bytes: usize,
}

/// One (layer, part) region of the reservation.
struct Region {
    /// Region base within the reservation.
    offset: usize,
    /// Bytes per page in this region: `align_up(units_per_page × part
    /// bytes)` — units packed CONTIGUOUSLY (unpadded) inside the page,
    /// padding only at the page level. This makes the in-page token stride
    /// exactly `kv_heads × head_dim` (NHD-natural), so the kernel strides
    /// derived from this table (`page = stride/elem`, `token =
    /// stride/units_per_page/elem`) match the shape-derived ones from the
    /// spec.
    stride: usize,
}

impl LayerMajorLayout {
    /// From one semantic unit's `parts` replicated across `layers`, packed
    /// `units_per_page` per page (all layers homogeneous — see
    /// [`CacheSpecCore`]).
    pub fn new(
        layers: usize,
        parts: &[PartSpec],
        units_per_page: usize,
        capacity_pages: usize,
    ) -> Self {
        todo!("interface review pending")
    }
}

impl Layout for LayerMajorLayout {
    fn page_bytes(&self) -> usize {
        todo!("interface review pending")
    }

    /// One `stride`-byte slice per region, at `offset + q × stride` — the
    /// scatter list (pages cut vertically through every region).
    fn slices(&self, page: Page) -> Vec<Range<usize>> {
        todo!("interface review pending")
    }

    /// `(offset, stride)` straight from the region table.
    fn operand(&self, layer: usize, part: usize) -> Operand {
        todo!("interface review pending")
    }
}

/// Token-major deployment: one page = ONE contiguous record holding all of
/// its (layer, part) slices, records back to back — `slices` returns a
/// single range (the single-copy swap/evict path). The kernel's page
/// stride becomes `page_bytes` (non-standard token/page strides — the
/// pending GPU-verification item of `kv-cache-options.md`).
pub struct TokenMajorLayout {
    /// Each (layer, part)'s offset inside one page's record, in layout
    /// order. (`capacity` is LayerMajor's concern — region SIZES — and is
    /// accepted only for constructor uniformity.)
    offsets: Vec<usize>,
    /// The record size — one page, and the page-to-page stride of every
    /// part.
    page_bytes: usize,
}

impl TokenMajorLayout {
    /// From one semantic unit's `parts` replicated across `layers`, packed
    /// `units_per_page` per record.
    pub fn new(
        layers: usize,
        parts: &[PartSpec],
        units_per_page: usize,
        _capacity_pages: usize,
    ) -> Self {
        todo!("interface review pending")
    }
}

impl Layout for TokenMajorLayout {
    fn page_bytes(&self) -> usize {
        todo!("interface review pending")
    }

    /// A single range — `[q × page_bytes, (q + 1) × page_bytes)`: the page
    /// IS one record (the single-copy path is the one-element return).
    fn slices(&self, page: Page) -> Vec<Range<usize>> {
        todo!("interface review pending")
    }

    /// `(in-record offset, page_bytes)` for every part.
    fn operand(&self, layer: usize, part: usize) -> Operand {
        todo!("interface review pending")
    }
}

/// State of one page IN CIRCULATION (the pool's internal bookkeeping) — page
/// state AND the free list in ONE structure: the free chain is threaded
/// through this array itself (an intrusive list — `Free { next }`), so "in
/// the free list" and "state is Free" are the same fact and cannot disagree.
/// Pages not yet in circulation are NOT a state — they are the suffix beyond
/// the `activated` cursor (activation is in-order and never returns, so one
/// integer says everything the old `Unbacked` variant said).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum PageState {
    /// In the free chain; `next` = the next free page, [`FREE_NIL`] ends the
    /// chain. Push/pop are O(1) head operations — LIFO, the pending
    /// confirmation of design step 3.
    Free { next: Page },
    /// Handed out; `refs` = holders. TWO kinds of holders exist — an owning
    /// sequence's page table AND/OR a prefix-cache tree node — the pool
    /// counts, it does not care who. Every holder also holds its units
    /// through the vmm's acquire protocol (see [`VmmManager::ensure`]);
    /// page-level and unit-level counting are two aggregations of the same
    /// holder events, answering different questions.
    Allocated { refs: u32 },
}

/// The free-chain terminator — `Page` is a bare `u32` (no niche for
/// `Option`), so the chain ends with a sentinel instead.
pub(crate) const FREE_NIL: Page = u32::MAX;

/// The per-type pool: owns its physical layer (one [`VmmManager`]), hands out
/// pages. All type differences enter ONLY through `spec` — the pool contains
/// no branch on cache kind. The page is the pool's allocation/accounting unit
/// (`page_bytes` per page); the pool speaks ONLY page/VA language — which
/// MappingUnits cover a growth step is the vmm's business (pages live INSIDE
/// units; compressed pages are sub-granularity).
pub struct KvCachePool {
    /// The spec handle: the ONLY place type differences enter. Cloned out
    /// to whoever derives facts (an owned Arc — no borrow conflicts).
    pub(crate) spec: Arc<dyn CacheSpec>,
    /// Construction-time interpretation of `spec.parts()` + `page_tokens` —
    /// the deployment descriptor (one impl per arrangement). Cloned out to
    /// whoever composes kernel operands, like the spec handle.
    pub(crate) layout: Arc<dyn Layout>,
    /// Page capacity = `va_bytes / page_bytes`, DERIVED at construction (the
    /// VA reservation is the input; this is the output — one knob, no
    /// consistency constraint to violate).
    pub(crate) capacity: usize,
    /// Bytes per page (layout-derived) — the pool's accounting unit; NOT the
    /// driver commit granularity (that is the vmm's MappingUnit).
    pub(crate) page_bytes: usize,
    /// Pages per growth step: one `ensure` per step — how many pages become
    /// usable at once (the vmm maps the whole units covering them).
    pub(crate) growth_pages: usize,
    /// The pool's physical layer — own reservation, own unit grid. All
    /// pools' vmms wrap the same `DeviceContext`; that sharing is the
    /// cross-type physical interchange.
    pub(crate) vmm: VmmManager,
    /// The stream the pool's own device copies (rolling snapshots) are
    /// enqueued on — injected at construction, NOT fetched from the vmm:
    /// copying is data movement, not address-space management, so it
    /// belongs to the pool, and the caller picks the stream (the default
    /// stream today; a dedicated copy stream with event gating later is a
    /// constructor argument, not a signature change).
    pub(crate) stream: Arc<dyn Stream>,
    /// Per-page state; index == page id, meaningful only below `activated`.
    /// The free chain is threaded through it (see [`PageState`]) — there is
    /// no separate free list.
    pub(crate) state: Vec<PageState>,
    /// The activation cursor — a plain bump: `[0, activated)` is in
    /// circulation (Free in the chain or Allocated), `[activated, capacity)`
    /// is virgin. Growth activates the next `growth_pages` batch in order
    /// (state written + chain head-insert); activation never returns, so
    /// this one integer replaces the old `Unbacked` variant entirely.
    pub(crate) activated: usize,
    /// Head of the free chain ([`FREE_NIL`] = empty) — the only free-list
    /// state outside `state`.
    pub(crate) free_head: Page,
    /// Free-chain length (a chain cannot be counted in O(1)).
    pub(crate) free_count: usize,
    /// Handed-out page count.
    pub(crate) allocated: usize,
}

impl KvCachePool {
    /// Assembles the pool around its already-built physical layer and the
    /// stream its device copies run on: builds the layout from the spec
    /// (`parts` packed `page_tokens/ratio` per page), derives capacity as
    /// `vmm.va_bytes() / page_bytes` (floored), starts with nothing in
    /// circulation (`activated == 0`, chain empty); eager physical warm-up
    /// is a separate, optional [`Self::prewarm`] call — nothing is handed
    /// out until the first `alloc`. `stream` must belong to the same device
    /// as the vmm's context.
    pub fn new(spec: Arc<dyn CacheSpec>, vmm: VmmManager, stream: Arc<dyn Stream>) -> Result<Self> {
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

    /// Reservation base (absolute device VA) — the address every kernel
    /// operand derives from; delegated to the vmm.
    pub fn base(&self) -> usize {
        todo!("interface review pending")
    }

    /// The deployment descriptor, cloned out to whoever composes kernel
    /// operands (an owned Arc — no borrow conflicts).
    pub fn layout(&self) -> Arc<dyn Layout> {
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

    /// Unallocated pages in circulation (the free list's length — backing
    /// underneath is the vmm's business, invisible here).
    pub fn num_free(&self) -> usize {
        todo!("interface review pending")
    }

    /// Hands out `count` pages, each with `refs = 1` and one `ensure`
    /// acquire on its unit set (reuse and activation alike — the vmm maps
    /// what is missing and +1's every intersecting unit). Pure accounting on
    /// the fast path; the pool does not know or care WHY the caller wants
    /// them.
    ///
    /// `Err(OutOfMemory)` is recoverable with two meanings the caller
    /// distinguishes by retrying: the backend refused more physical (evict
    /// and retry) or the page capacity is exhausted (only a rebuild with a
    /// larger reservation helps).
    pub fn alloc(&mut self, count: usize) -> Result<Vec<Page>> {
        todo!("interface review pending")
    }

    /// Decrements each page's refcount and returns its holder's acquire to
    /// the vmm (`release` on the page's unit set) — pure accounting, zero
    /// driver calls. A page returns to the free list only at ZERO (a
    /// prefix-shared page just loses one holder); decrementing an
    /// unallocated page panics loudly. A unit whose count reaches zero is a
    /// reclaim candidate — the sweep itself is [`Self::reclaim`],
    /// scheduler-paced.
    pub fn free(&mut self, pages: &[Page]) {
        todo!("interface review pending")
    }

    /// The SHARE branch of [`Self::preserve`] (Append: the pages are
    /// history, holders never write each other's pages): plain
    /// acquisition — refs + 1, one `ensure` acquire per page's unit set,
    /// NO allocation. Only `Allocated` pages can be re-held — acquiring a
    /// free or never-activated page panics loudly.
    fn retain(&mut self, pages: &[Page]) -> Result<()> {
        todo!("interface review pending")
    }

    /// The ONE adoption verb — how pages and a new holder come together,
    /// family-correctly (the pool's single branch, on the spec's pure
    /// [`family`](CacheSpec::family) query):
    ///
    /// - **Append ⇒ share**: `retain` — history lives in the pages and is
    ///   never written again; any number of holders can read the same
    ///   pages (checkpoint, restore, prefix-hit — all share);
    /// - **Rolling ⇒ copy**: `alloc` fresh pages + per-slice device copy —
    ///   SELF-CONTAINED: the pool computes each slice from `layout.slices`,
    ///   adds its own `vmm.base()` (the copy is intra-reservation — source
    ///   and destination pages share this pool's address space), and issues
    ///   `Stream::copy_d2d` on the pool's own `stream` (straight HAL — the
    ///   vmm is not involved: copying is data movement, not address-space
    ///   management). A holder that advances
    ///   WRITES its ring, so a copy is the only way to keep the source
    ///   pristine (the tree's snapshot) AND the holder private (its own
    ///   ring). The copy is stream-ordered behind prior work and the
    ///   caller's step-boundary/drained contract covers its completion.
    ///
    /// Returns the pages the caller now holds (the SAME ids when shared,
    /// fresh copies otherwise). Callers: `manager.capture` (snapshot a
    /// node's segment), `manager.adopt_joint` (a prefix hit — the rolling
    /// copy here is what keeps the node's snapshot pristine).
    pub fn preserve(&mut self, pages: &[Page]) -> Result<Vec<Page>> {
        todo!("interface review pending") // match spec.family() { Append => retain; same ids. Rolling => alloc + per-slice self.stream.copy_d2d(DevicePtr{base: vmm.base()+slice.start, byte_offset: 0}, …) }
    }

    /// Returns up to `target_bytes` of this pool's physical to the device —
    /// pure delegation to `vmm.reclaim`, which sweeps the zero-ref units
    /// (the step-1 reclaim primitive). Caller contract: no
    /// enqueued-but-unfinished kernel may still read a swept unit — call at
    /// a step boundary with the stream drained; frequency/anti-thrash policy
    /// is the scheduler's.
    pub fn reclaim(&mut self, target_bytes: usize) -> Result<usize> {
        todo!("interface review pending")
    }

    /// Pre-warms the physical for the first `physical_budget / page_bytes`
    /// pages WITHOUT touching pool state: `premap`s the VA those pages will
    /// touch, derived from the deployment descriptor's `operand` table
    /// (`offset + page × page_stride`) — scattered stripes under LayerMajor
    /// (pages cut vertically: the early-use VA is the HEAD of every region,
    /// NOT a contiguous prefix, which would land entirely in layer 0), one
    /// contiguous prefix under TokenMajor. No pages are activated, no refs
    /// are taken; the first `alloc`s `ensure` simply finds the units
    /// already mapped (+1 only, zero driver calls). Returns the bytes
    /// actually pre-warmed (the page count clamped by `capacity`). Eager
    /// warm-up of the first working set — an engine startup choice,
    /// distinct from lazy growth.
    pub fn prewarm(&mut self, physical_budget: usize) -> Result<usize> {
        todo!("interface review pending")
    }
}
