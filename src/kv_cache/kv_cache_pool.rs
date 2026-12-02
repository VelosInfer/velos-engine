//! KvCachePool — the uniform interpreter (`docs/kv-cache-design.md` step 3).
//! Calls the [`CacheSpec`] interface and holds no type knowledge — its one
//! branch is `preserve`'s share-vs-copy match on the spec's [`Family`].

#![allow(dead_code)]

use std::ops::Range;
use std::sync::Arc;

use hal_api::error::{KernelError, Result};
use hal_api::shape::{Layout as TensorLayout, MAX_RANK, Shape};
use hal_api::stream::Stream;
use hal_api::tensor::{DevicePtr, TensorDesc, TensorRef};

use super::cache_spec::{CacheSpec, Family, LayoutKind, Page, PartSpec};
use super::vmm::VmmManager;

/// Bytes of one semantic unit of one part: the shape's product × dtype size.
pub(crate) fn unit_bytes(part: &PartSpec) -> usize {
    let mut elems = 1;
    for &d in &part.shape {
        elems *= d;
    }
    elems * part.dtype.size_bytes()
}

/// One page's bytes of one part — units packed back to back, no padding, so
/// a slice's stride is exactly what a dense-layout kernel derives from the
/// shape (e.g. the GDN state pool's fixed `HV·V·K` slot stride).
fn slice_bytes(part: &PartSpec, units_per_page: usize) -> usize {
    units_per_page * unit_bytes(part)
}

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

/// Address of slot zero of page zero for one layer part. Both strides are bytes.
/// The pool owns the reservation throughout the lifetime of its bound model.
#[derive(Clone, Debug)]
pub struct CachePartAddress<'a> {
    pub base: DevicePtr,
    pub device: hal_api::device::DeviceId,
    pub page_stride: usize,
    pub slot_stride: usize,
    pub capacity: usize,
    pub units_per_page: usize,
    pub shape: &'a [usize],
    pub dtype: hal_api::dtype::DType,
}

impl CachePartAddress<'_> {
    /// Build a tensor descriptor at the part's base. The caller supplies dimensions and strides
    /// valid for this reservation and keeps its manager alive while in use.
    pub(crate) fn tensor(&self, dims: &[usize], page_stride_elements: isize) -> TensorRef<'static> {
        let mut shape = Shape { rank: dims.len() as u8, dims: [0; MAX_RANK] };
        shape.dims[..dims.len()].copy_from_slice(dims);
        let mut strides = hal_api::shape::Strides::row_major(&shape);
        let layout = if strides.strides[0] == page_stride_elements {
            TensorLayout::Contiguous
        } else {
            strides.strides[0] = page_stride_elements;
            TensorLayout::Strided(strides)
        };
        let desc = TensorDesc { dtype: self.dtype, shape, layout };
        TensorRef { ptr: self.base, desc, device: self.device, lifetime: core::marker::PhantomData }
    }
}

/// How pages deploy across the reservation — ONE implementation per
/// arrangement; the concrete type IS the layout kind (the CacheSpec
/// principle applied to geometry: all differences below this trait, the
/// pool and its callers stay branch-free). Built ONCE at construction from
/// the spec's composition; runtime is table lookups and derived views.
pub trait Layout: Send + Sync {
    /// One page's total bytes across all layers and parts — the pool's
    /// accounting unit.
    fn page_bytes(&self) -> usize;

    /// Page `q`'s deployment view: the VA ranges its data occupies — the
    /// management/transfer interface (`ensure`, `prewarm`, future swap).
    /// LayerMajor returns one slice per region (the scatter list); a
    /// single-element return IS the contiguous case (TokenMajor's page is
    /// one record) — consumers' single-copy fast path is just
    /// `len() == 1`, no variant to match on.
    fn slices(&self, page: Page) -> Vec<Range<usize>>;

    /// Enqueues a zero fill for every byte of one page on the caller's stream.
    fn clear_page(&self, stream: &dyn Stream, base: DevicePtr, page: Page) -> Result<()>;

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
        LayoutKind::LayerMajor => Arc::new(LayerMajorLayout::new(
            layers,
            parts,
            units_per_page,
            capacity_pages,
        )),
        LayoutKind::TokenMajor => Arc::new(TokenMajorLayout::new(
            layers,
            parts,
            units_per_page,
            capacity_pages,
        )),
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
    /// Parts per layer — the row length of `regions` for `operand` lookup.
    parts_per_layer: usize,
    /// Σ region strides — one page's total bytes.
    page_bytes: usize,
}

/// One (layer, part) region of the reservation.
struct Region {
    /// Region base within the reservation.
    offset: usize,
    /// Bytes per page in this region: `units_per_page × part bytes` — units
    /// packed CONTIGUOUSLY, no padding. This makes the in-page token stride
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
        let mut regions = Vec::with_capacity(layers * parts.len());
        let mut offset = 0;
        for _ in 0..layers {
            for part in parts {
                let stride = slice_bytes(part, units_per_page);
                regions.push(Region { offset, stride });
                offset += capacity_pages * stride;
            }
        }
        let page_bytes = regions.iter().map(|r| r.stride).sum();
        Self { regions, parts_per_layer: parts.len(), page_bytes }
    }
}

impl Layout for LayerMajorLayout {
    fn page_bytes(&self) -> usize {
        self.page_bytes
    }

    /// One `stride`-byte slice per region, at `offset + q × stride` — the
    /// scatter list (pages cut vertically through every region).
    fn slices(&self, page: Page) -> Vec<Range<usize>> {
        let q = page as usize;
        self.regions.iter().map(|r| r.offset + q * r.stride..r.offset + (q + 1) * r.stride).collect()
    }

    fn clear_page(&self, stream: &dyn Stream, base: DevicePtr, page: Page) -> Result<()> {
        let layers = self.regions.len() / self.parts_per_layer;
        // Each layer repeats the same part regions over the pool's full capacity.
        let layer_pitch = self.regions.get(self.parts_per_layer).map(|region| region.offset);
        for part in &self.regions[..self.parts_per_layer] {
            let offset = part.offset + page as usize * part.stride;
            let dst = DevicePtr { byte_offset: base.byte_offset + offset, ..base };
            if let Some(pitch) = layer_pitch {
                stream.memset_d8_2d(dst, pitch, 0, part.stride, layers)?;
            } else {
                stream.memset_d8(dst, 0, part.stride)?;
            }
        }
        Ok(())
    }

    /// `(offset, stride)` straight from the region table.
    fn operand(&self, layer: usize, part: usize) -> Operand {
        let r = &self.regions[layer * self.parts_per_layer + part];
        Operand { offset: r.offset, page_stride: r.stride }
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
    /// Parts per layer — the row length of `offsets` for `operand` lookup.
    parts_per_layer: usize,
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
        let mut offsets = Vec::with_capacity(layers * parts.len());
        let mut page_bytes = 0;
        for _ in 0..layers {
            for part in parts {
                offsets.push(page_bytes);
                page_bytes += slice_bytes(part, units_per_page);
            }
        }
        Self { offsets, parts_per_layer: parts.len(), page_bytes }
    }
}

impl Layout for TokenMajorLayout {
    fn page_bytes(&self) -> usize {
        self.page_bytes
    }

    /// A single range — `[q × page_bytes, (q + 1) × page_bytes)`: the page
    /// IS one record (the single-copy path is the one-element return).
    fn slices(&self, page: Page) -> Vec<Range<usize>> {
        let q = page as usize;
        vec![q * self.page_bytes..(q + 1) * self.page_bytes]
    }

    fn clear_page(&self, stream: &dyn Stream, base: DevicePtr, page: Page) -> Result<()> {
        let dst = DevicePtr { byte_offset: base.byte_offset + page as usize * self.page_bytes, ..base };
        stream.memset_d8(dst, 0, self.page_bytes)
    }

    /// `(in-record offset, page_bytes)` for every part.
    fn operand(&self, layer: usize, part: usize) -> Operand {
        Operand { offset: self.offsets[layer * self.parts_per_layer + part], page_stride: self.page_bytes }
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
        let (kind, layers, upp) = (spec.layout(), spec.layers(), spec.units_per_page());
        // page_bytes does not depend on capacity: probe it, derive capacity,
        // then build the real layout (LayerMajor region sizes need capacity).
        let page_bytes = build_layout(kind, layers, spec.parts(), upp, 1).page_bytes();
        let capacity = vmm.va_bytes() / page_bytes;
        if capacity == 0 {
            return Err(KernelError::InvalidArgument {
                op: "kv_cache.pool.new",
                detail: format!("{}-byte reservation holds no {page_bytes}-byte page", vmm.va_bytes()),
            });
        }
        let layout = build_layout(kind, layers, spec.parts(), upp, capacity);
        let growth_pages = (vmm.map_unit_bytes() / page_bytes).max(1);
        Ok(Self {
            spec,
            layout,
            capacity,
            page_bytes,
            growth_pages,
            vmm,
            stream,
            state: Vec::new(),
            activated: 0,
            free_head: FREE_NIL,
            free_count: 0,
            allocated: 0,
        })
    }

    /// The spec handle, cloned out to derive facts anywhere — an owned Arc,
    /// usable while the pool is mutably borrowed.
    pub fn spec(&self) -> Arc<dyn CacheSpec> {
        self.spec.clone()
    }

    /// Pure delegation — NO type branch in the pool, not even the conversion:
    /// whether it serves full, compressed or state semantics is decided
    /// entirely below the [`CacheSpec`] interface. `seq_len` is the
    /// cumulative sequence length (target state), not a delta.
    pub fn pages_for(&self, seq_len: usize) -> usize {
        self.spec.pages_for(seq_len)
    }

    /// Reservation base (absolute device VA) — the address every kernel
    /// operand derives from; delegated to the vmm.
    pub fn base(&self) -> usize {
        self.vmm.base()
    }

    /// The deployment descriptor, cloned out to whoever composes kernel
    /// operands (an owned Arc — no borrow conflicts).
    pub fn layout(&self) -> Arc<dyn Layout> {
        self.layout.clone()
    }

    /// Returns the static address facts for one layer part. The layout kind is
    /// resolved here, so callers only combine this result with a page id and
    /// an in-page unit slot.
    pub(crate) fn part_address(&self, layer: usize, part: usize) -> Result<CachePartAddress<'_>> {
        let spec = self.spec.parts().get(part).ok_or_else(|| KernelError::InvalidArgument {
            op: "kv_cache.part_address",
            detail: format!("part {part} is outside the {}-part pool", self.spec.parts().len()),
        })?;
        if layer >= self.spec.layers() {
            return Err(KernelError::InvalidArgument {
                op: "kv_cache.part_address",
                detail: format!("layer {layer} is outside the {}-layer pool", self.spec.layers()),
            });
        }
        let op = self.layout.operand(layer, part);
        Ok(CachePartAddress {
            base: self.ptr(op.offset),
            device: self.vmm.device(),
            page_stride: op.page_stride,
            slot_stride: unit_bytes(spec),
            capacity: self.capacity,
            units_per_page: self.spec.units_per_page(),
            shape: &spec.shape,
            dtype: spec.dtype,
        })
    }

    /// Bytes of one page, over all of its slices: the unit a capacity is counted in.
    pub fn page_bytes(&self) -> usize {
        self.page_bytes
    }

    /// VA capacity in pages (the hard cap).
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Handed-out page count.
    pub fn allocated(&self) -> usize {
        self.allocated
    }

    /// Unallocated pages in circulation (the free list's length — backing
    /// underneath is the vmm's business, invisible here).
    pub fn num_free(&self) -> usize {
        self.free_count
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
    /// larger reservation helps). All-or-nothing: on `Err` nothing is held.
    pub fn alloc(&mut self, count: usize) -> Result<Vec<Page>> {
        let available = self.free_count + (self.capacity - self.activated);
        if count > available {
            return Err(KernelError::OutOfMemory {
                device: self.vmm.device(),
                requested: count * self.page_bytes,
                available: available * self.page_bytes,
            });
        }
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            if self.free_count == 0 {
                self.activate();
            }
            let q = self.pop();
            if let Err(e) = self.acquire_units(q) {
                self.push(q);
                self.free(&out);
                return Err(e);
            }
            self.state[q as usize] = PageState::Allocated { refs: 1 };
            self.allocated += 1;
            out.push(q);
        }
        Ok(out)
    }

    /// Decrements each page's refcount and returns its holder's acquire to
    /// the vmm (`release` on the page's unit set) — pure accounting, zero
    /// driver calls. A page returns to the free list only at ZERO (a
    /// prefix-shared page just loses one holder); decrementing an
    /// unallocated page panics loudly. A unit whose count reaches zero is a
    /// reclaim candidate — the sweep itself is [`Self::reclaim`],
    /// scheduler-paced.
    pub fn free(&mut self, pages: &[Page]) {
        for &q in pages {
            let refs = self.refs(q);
            self.release_units(q);
            if refs == 1 {
                self.push(q);
                self.allocated -= 1;
            } else {
                self.state[q as usize] = PageState::Allocated { refs: refs - 1 };
            }
        }
    }

    /// The SHARE branch of [`Self::preserve`] (Append: the pages are
    /// history, holders never write each other's pages): plain
    /// acquisition — refs + 1, one `ensure` acquire per page's unit set,
    /// NO allocation. Only `Allocated` pages can be re-held — acquiring a
    /// free or never-activated page panics loudly. All-or-nothing.
    fn retain(&mut self, pages: &[Page]) -> Result<()> {
        for (i, &q) in pages.iter().enumerate() {
            let refs = self.refs(q);
            if let Err(e) = self.acquire_units(q) {
                self.free(&pages[..i]);
                return Err(e);
            }
            self.state[q as usize] = PageState::Allocated { refs: refs + 1 };
        }
        Ok(())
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
    ///   ring). Copies complete before this method returns, so the caller may
    ///   safely change the source or publish the snapshot immediately.
    ///
    /// Returns the pages the caller now holds (the SAME ids when shared,
    /// fresh copies otherwise). Callers: `manager.save_segment` (snapshot a
    /// node's segment), `manager.restore_from_segments` (a prefix hit — the rolling
    /// copy here is what keeps the node's snapshot pristine).
    pub fn preserve(&mut self, pages: &[Page]) -> Result<Vec<Page>> {
        if pages.is_empty() {
            return Ok(Vec::new());
        }
        match self.spec.family() {
            Family::Append => {
                self.retain(pages)?;
                Ok(pages.to_vec())
            }
            Family::Rolling => {
                let fresh = self.alloc(pages.len())?;
                for (&src, &dst) in pages.iter().zip(&fresh) {
                    for (s, d) in self
                        .layout
                        .slices(src)
                        .into_iter()
                        .zip(self.layout.slices(dst))
                    {
                        if let Err(e) =
                            self.stream
                                .copy_d2d(self.ptr(d.start), self.ptr(s.start), s.len())
                        {
                            // Earlier slices may already be queued. Do not make
                            // their destination pages reusable before they drain.
                            self.finish_copies()?;
                            self.free(&fresh);
                            return Err(match e {
                                KernelError::OutOfMemory { .. } => KernelError::Driver {
                                    op: "kv_snapshot_copy",
                                    code: -1,
                                    message: e.to_string(),
                                },
                                e => e,
                            });
                        }
                    }
                }
                self.finish_copies()?;
                Ok(fresh)
            }
        }
    }

    fn finish_copies(&self) -> Result<()> {
        self.stream
            .synchronize()
            .map_err(|e| KernelError::DeviceLost {
                device: self.vmm.device(),
                detail: format!("KV snapshot copies did not drain: {e}"),
            })
    }

    /// Returns up to `target_bytes` of this pool's physical to the device —
    /// pure delegation to `vmm.reclaim`, which sweeps the zero-ref units
    /// (the step-1 reclaim primitive). Caller contract: no
    /// enqueued-but-unfinished kernel may still read a swept unit — call at
    /// a step boundary with the stream drained; frequency/anti-thrash policy
    /// is the scheduler's.
    pub fn reclaim(&mut self, target_bytes: usize) -> Result<usize> {
        self.vmm.reclaim(target_bytes)
    }

    /// Pre-warms the physical for the first `physical_budget / page_bytes`
    /// pages WITHOUT touching pool state: `premap`s the VA those pages will
    /// touch, derived from the deployment descriptor (per slice, the span
    /// from page 0's to page `n − 1`'s) — scattered stripes under LayerMajor
    /// (pages cut vertically: the early-use VA is the HEAD of every region,
    /// NOT a contiguous prefix, which would land entirely in layer 0), one
    /// contiguous prefix under TokenMajor. No pages are activated, no refs
    /// are taken; the first `alloc`s `ensure` simply finds the units
    /// already mapped (+1 only, zero driver calls). Returns the bytes
    /// actually pre-warmed (the page count clamped by `capacity`). Eager
    /// warm-up of the first working set — an engine startup choice,
    /// distinct from lazy growth.
    pub fn prewarm(&mut self, physical_budget: usize) -> Result<usize> {
        let n = (physical_budget / self.page_bytes).min(self.capacity);
        if n == 0 {
            return Ok(0);
        }
        let last = (n - 1) as Page;
        for (first, end) in self.layout.slices(0).into_iter().zip(self.layout.slices(last)) {
            self.vmm.premap(first.start, end.end - first.start)?;
        }
        Ok(n * self.page_bytes)
    }

    /// Absolute device pointer of reservation offset `off`.
    pub(crate) fn ptr(&self, off: usize) -> DevicePtr {
        self.vmm.ptr(off)
    }

    /// Page `q`'s holder count; panics unless it is `Allocated`.
    fn refs(&self, q: Page) -> u32 {
        match self.state.get(q as usize) {
            Some(PageState::Allocated { refs }) => *refs,
            _ => panic!("page {q} is not allocated"),
        }
    }

    /// One `ensure` per slice of page `q`; all-or-nothing.
    fn acquire_units(&mut self, q: Page) -> Result<()> {
        let slices = self.layout.slices(q);
        for (i, s) in slices.iter().enumerate() {
            if let Err(e) = self.vmm.ensure(s.start, s.len()) {
                for s in &slices[..i] {
                    self.vmm.release(s.start, s.len());
                }
                return Err(e);
            }
        }
        Ok(())
    }

    /// One `release` per slice of page `q` — the pair of `acquire_units`.
    fn release_units(&mut self, q: Page) {
        for s in self.layout.slices(q) {
            self.vmm.release(s.start, s.len());
        }
    }

    /// Brings the next `growth_pages` virgin pages into circulation, chained
    /// in ascending order ahead of the current free head.
    fn activate(&mut self) {
        let end = (self.activated + self.growth_pages).min(self.capacity);
        let head = self.free_head;
        self.state.extend((self.activated..end).map(|q| PageState::Free {
            next: if q + 1 < end { (q + 1) as Page } else { head },
        }));
        self.free_head = self.activated as Page;
        self.free_count += end - self.activated;
        self.activated = end;
    }

    /// Pops the free chain's head (the chain must be non-empty).
    fn pop(&mut self) -> Page {
        let q = self.free_head;
        let PageState::Free { next } = self.state[q as usize] else {
            unreachable!("free chain head {q} is not Free")
        };
        self.free_head = next;
        self.free_count -= 1;
        q
    }

    /// Pushes `q` onto the free chain's head (LIFO).
    fn push(&mut self, q: Page) {
        self.state[q as usize] = PageState::Free { next: self.free_head };
        self.free_head = q;
        self.free_count += 1;
    }
}

#[cfg(test)]
mod tests {
    use std::any::Any;
    use std::sync::{
        Mutex,
        atomic::{AtomicUsize, Ordering},
    };
    use std::time::Duration;

    use hal_api::backend::DeviceContext;
    use hal_api::device::DeviceId;
    use hal_api::dtype::DType;
    use hal_api::stream::{Event, StreamPriority};

    use super::*;
    use crate::kv_cache::test_ctx;
    use crate::kv_cache::{AppendCacheSpec, RollingCacheSpec};
    use crate::testutil::{download, upload};

    /// K and V, 2 heads × 8 dims of bf16 — 32 bytes per token per part.
    fn kv() -> Vec<PartSpec> {
        let p = PartSpec { shape: vec![2, 8], dtype: DType::Bf16 };
        vec![p.clone(), p]
    }

    fn pool(ctx: &Arc<dyn DeviceContext>, spec: Arc<dyn CacheSpec>, va_bytes: usize) -> KvCachePool {
        let vmm = VmmManager::new(ctx.clone(), va_bytes, 1).unwrap();
        KvCachePool::new(spec, vmm, ctx.default_stream().clone()).unwrap()
    }

    /// D2D copies remain queued until a drain, even with a synchronous CPU backend.
    struct DeferredCopies {
        inner: Arc<dyn Stream>,
        queued: Mutex<Vec<(DevicePtr, DevicePtr, usize)>>,
        copies: AtomicUsize,
        drains: AtomicUsize,
        fail_copy: Option<usize>,
        fail_drain: bool,
    }

    impl DeferredCopies {
        fn new(inner: Arc<dyn Stream>, fail_copy: Option<usize>, fail_drain: bool) -> Self {
            Self {
                inner,
                queued: Mutex::new(Vec::new()),
                copies: AtomicUsize::new(0),
                drains: AtomicUsize::new(0),
                fail_copy,
                fail_drain,
            }
        }
    }

    impl Stream for DeferredCopies {
        fn device(&self) -> DeviceId {
            self.inner.device()
        }
        fn priority(&self) -> StreamPriority {
            self.inner.priority()
        }
        fn synchronize(&self) -> Result<()> {
            self.drains.fetch_add(1, Ordering::SeqCst);
            if self.fail_drain {
                return Err(KernelError::Timeout {
                    op: "test_snapshot_copy",
                    millis: 1,
                });
            }
            for (dst, src, len) in std::mem::take(&mut *self.queued.lock().unwrap()) {
                self.inner.copy_d2d(dst, src, len)?;
            }
            self.inner.synchronize()
        }
        fn synchronize_timeout(&self, _timeout: Duration) -> Result<()> {
            self.synchronize()
        }
        fn is_complete(&self) -> Result<bool> {
            Ok(self.queued.lock().unwrap().is_empty() && self.inner.is_complete()?)
        }
        fn record_event(&self) -> Result<Box<dyn Event>> {
            self.synchronize()?;
            self.inner.record_event()
        }
        fn wait_event(&self, event: &dyn Event) -> Result<()> {
            self.inner.wait_event(event)
        }
        fn enqueue_host_callback(
            &self,
            callback: Box<dyn FnOnce() + Send + 'static>,
        ) -> Result<()> {
            self.synchronize()?;
            self.inner.enqueue_host_callback(callback)
        }
        fn copy_h2d(&self, dst: DevicePtr, src: DevicePtr, len: usize) -> Result<()> {
            self.inner.copy_h2d(dst, src, len)
        }
        fn memset_d8(&self, dst: DevicePtr, value: u8, len: usize) -> Result<()> {
            self.inner.memset_d8(dst, value, len)
        }
        fn memset_d8_2d(&self, dst: DevicePtr, pitch: usize, value: u8, width: usize, height: usize) -> Result<()> {
            self.inner.memset_d8_2d(dst, pitch, value, width, height)
        }
        fn copy_d2h(&self, dst: DevicePtr, src: DevicePtr, len: usize) -> Result<()> {
            self.inner.copy_d2h(dst, src, len)
        }
        fn copy_d2d(&self, dst: DevicePtr, src: DevicePtr, len: usize) -> Result<()> {
            if Some(self.copies.fetch_add(1, Ordering::SeqCst)) == self.fail_copy {
                return Err(KernelError::OutOfMemory {
                    device: self.device(),
                    requested: len,
                    available: 0,
                });
            }
            self.queued.lock().unwrap().push((dst, src, len));
            Ok(())
        }
        fn as_any(&self) -> &dyn Any {
            self
        }
    }

    /// Both arrangements: 16 tokens × 32 B = 512 B per (layer, part) slice,
    /// 2 layers × 2 parts = 2048 B per page.
    #[test]
    fn layouts_place_pages() {
        let lm = LayerMajorLayout::new(2, &kv(), 16, 10);
        assert_eq!(lm.page_bytes(), 2048);
        assert_eq!(lm.operand(1, 1), Operand { offset: 3 * 10 * 512, page_stride: 512 });
        let s = lm.slices(3);
        assert_eq!(s.len(), 4);
        assert_eq!(s[1], 10 * 512 + 3 * 512..10 * 512 + 4 * 512);

        let tm = TokenMajorLayout::new(2, &kv(), 16, 10);
        assert_eq!(tm.page_bytes(), 2048);
        assert_eq!(tm.operand(1, 0), Operand { offset: 1024, page_stride: 2048 });
        assert_eq!(tm.slices(3), vec![6144..8192]);
    }

    /// Distinct ids, LIFO reuse, and an all-or-nothing capacity refusal.
    #[test]
    fn alloc_free_reuse_and_capacity() {
        let Some(ctx) = test_ctx() else { return };
        let spec = Arc::new(AppendCacheSpec::new(1, 16, 2, kv()));
        let mut p = pool(&ctx, spec, 8 * 2048);
        let cap = p.capacity();
        assert!(cap >= 8);

        let a = p.alloc(3).unwrap();
        assert_eq!(a.len(), 3);
        assert!(a[0] != a[1] && a[1] != a[2] && a[0] != a[2]);
        assert_eq!(p.allocated(), 3);

        p.free(&a[1..2]);
        assert_eq!(p.allocated(), 2);
        assert_eq!(p.alloc(1).unwrap(), vec![a[1]]); // LIFO: just-freed page first

        let err = p.alloc(cap).unwrap_err();
        assert!(matches!(err, KernelError::OutOfMemory { .. }));
        assert_eq!(p.allocated(), 3);

        let all: Vec<Page> = vec![a[0], a[1], a[2]];
        p.free(&all);
        assert_eq!(p.allocated(), 0);
        assert!(p.reclaim(usize::MAX).unwrap() > 0);
        assert_eq!(p.vmm.committed_bytes(), 0);
    }

    /// Append preserve shares: same ids, one more holder per page.
    #[test]
    fn append_preserve_shares() {
        let Some(ctx) = test_ctx() else { return };
        let spec = Arc::new(AppendCacheSpec::new(1, 16, 2, kv()));
        let mut p = pool(&ctx, spec, 8 * 2048);
        let a = p.alloc(2).unwrap();
        assert_eq!(p.preserve(&a).unwrap(), a);
        p.free(&a);
        assert_eq!(p.allocated(), 2); // still held by the second holder
        p.free(&a);
        assert_eq!(p.allocated(), 0);
    }

    /// Rolling preserve copies every slice into fresh pages.
    #[test]
    fn rolling_preserve_copies() {
        let Some(ctx) = test_ctx() else { return };
        let stream = ctx.default_stream().clone();
        for kind in [LayoutKind::LayerMajor, LayoutKind::TokenMajor] {
            let mut spec = RollingCacheSpec::new(32, 16, 2, kv(), 0);
            spec.core.layout = kind;
            let mut p = pool(&ctx, Arc::new(spec), 8 * 2048);
            let copies = Arc::new(DeferredCopies::new(stream.clone(), None, false));
            p.stream = copies.clone();
            let src = p.alloc(2).unwrap();
            let mut fill = 0.0f32;
            let mut expect = Vec::new();
            for &q in &src {
                for s in p.layout.slices(q) {
                    let data: Vec<f32> = (0..s.len() / 4).map(|i| fill + i as f32).collect();
                    upload(&ctx, &*stream, p.ptr(s.start), &data);
                    expect.push(data);
                    fill += 1000.0;
                }
            }
            let dst = p.preserve(&src).unwrap();
            assert!(dst.iter().all(|q| !src.contains(q)));
            assert_eq!(copies.drains.load(Ordering::SeqCst), 1);
            assert!(copies.queued.lock().unwrap().is_empty());
            let got: Vec<Vec<f32>> = dst
                .iter()
                .flat_map(|&q| p.layout.slices(q))
                .map(|s| download(&ctx, &*stream, p.ptr(s.start), s.len() / 4))
                .collect();
            assert_eq!(got, expect, "{kind:?}");
        }
    }

    #[test]
    fn failed_snapshot_copy_drains_before_returning_pages() {
        let Some(ctx) = test_ctx() else { return };
        let spec = Arc::new(RollingCacheSpec::new(32, 16, 2, kv(), 0));
        let mut p = pool(&ctx, spec, 8 * 2048);
        let src = p.alloc(1).unwrap();
        let copies = Arc::new(DeferredCopies::new(
            ctx.default_stream().clone(),
            Some(1),
            false,
        ));
        p.stream = copies.clone();

        assert!(matches!(
            p.preserve(&src),
            Err(KernelError::Driver {
                op: "kv_snapshot_copy",
                ..
            })
        ));
        assert_eq!(copies.drains.load(Ordering::SeqCst), 1);
        assert!(copies.queued.lock().unwrap().is_empty());
        assert_eq!(p.allocated(), 1);
        p.free(&src);
        assert_eq!(p.allocated(), 0);
    }

    #[test]
    fn undrained_snapshot_pages_are_not_reused() {
        let Some(ctx) = test_ctx() else { return };
        let spec = Arc::new(RollingCacheSpec::new(32, 16, 2, kv(), 0));
        let mut p = pool(&ctx, spec, 8 * 2048);
        let src = p.alloc(1).unwrap();
        let copies = Arc::new(DeferredCopies::new(
            ctx.default_stream().clone(),
            None,
            true,
        ));
        p.stream = copies.clone();

        assert!(matches!(
            p.preserve(&src),
            Err(KernelError::DeviceLost { .. })
        ));
        assert_eq!(copies.drains.load(Ordering::SeqCst), 1);
        assert!(!copies.queued.lock().unwrap().is_empty());
        assert_eq!(p.allocated(), 2);
        assert_eq!(p.reclaim(usize::MAX).unwrap(), 0);
        // The poisoned context is torn down; neither source nor target is reused.
    }

    /// Prewarm maps physical without handing out pages.
    #[test]
    fn prewarm_maps_without_allocating() {
        let Some(ctx) = test_ctx() else { return };
        let spec = Arc::new(AppendCacheSpec::new(1, 16, 2, kv()));
        let mut p = pool(&ctx, spec, 16 * 2048);
        assert_eq!(p.prewarm(4 * 2048).unwrap(), 4 * 2048);
        assert!(p.vmm.committed_bytes() > 0);
        assert_eq!(p.allocated(), 0);
        let before = p.vmm.committed_bytes();
        p.alloc(4).unwrap();
        assert_eq!(p.vmm.committed_bytes(), before); // already mapped
    }
}
