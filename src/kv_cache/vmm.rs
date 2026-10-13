//! Step 1 — the physical layer: one pool's VMM adapter
//! (`docs/kv-cache-design.md` step 1). Interface skeleton only — bodies are
//! `todo!()` pending review.
//!
//! Address and physical are two ledgers: `new` reserves the address space;
//! [`premap`](VmmManager::premap) pre-warms physical without acquiring;
//! [`ensure`](VmmManager::ensure) acquires physical under a VA range on
//! demand. The caller sees ONLY virtual addresses, acquired and returned
//! through ONE protocol:
//!
//! - **acquire** = [`ensure`](VmmManager::ensure): map any still-unmapped
//!   unit the range touches, and +1 the refcount of EVERY unit the range
//!   intersects — crossing a unit boundary acquires several;
//! - **return** = [`release`](VmmManager::release): −1 the refcount of every
//!   intersecting unit (no driver call — pure accounting);
//! - **reclaim** = [`reclaim`](VmmManager::reclaim): sweep the units whose
//!   refcount reached zero, unmap + free as much physical as asked for.
//!
//! The unit refcount is THE reclamation oracle: a unit with refs > 0 holds
//! live upper-layer data and is never touched; refs == 0 means no holder —
//! pool, sequence, or (future) prefix-tree node — can reach its VA, so
//! unmapping is safe. Every holder acquires through `ensure` (a prefix
//! cache hit must `ensure` too, or its shared pages lose their physical
//! early). The pairing discipline is the one invariant to keep: a missed
//! `release` leaks physical (safe direction); a doubled one unmaps live
//! pages (crashes) — asserted in debug builds.
//!
//! One `VmmManager` per pool, all against the same `DeviceContext` — the
//! DEVICE VMM is the shared thing: physical freed by one pool's `reclaim`
//! is physical any pool's next `ensure` can take (the cross-type
//! interchange).
//!
//! The adapter is also where the driver's `unsafe` ends: its own methods
//! are safe because the refcounts establish what the driver cannot check —
//! a reclaimed unit has no holder, so no enqueued-but-unfinished kernel can
//! still read it (kernels only read pages present in an index table, and
//! only holders put pages there).

#![allow(dead_code)]
#![allow(unused_variables)]  // skeleton: todo!() bodies do not read params yet

use std::sync::Arc;

use hal_api::backend::DeviceContext;
use hal_api::error::Result;
use hal_api::memory::{PhysicalBlock, VirtualMemory, VirtualRange};

/// One pool's physical layer: reserve-once, grow-on-demand.
///
/// Lifetime: `DeviceContext::virtual_memory` LENDS the VMM rather than
/// handing it over, so the adapter keeps the context alive and re-borrows per
/// call — every pool's `VmmManager` clones the same context `Arc`.
pub struct VmmManager {
    ctx: Arc<dyn DeviceContext>,
    /// The device's page-table granularity: every size and offset in this
    /// file is a multiple of it. Cached once; capabilities never regress.
    granularity: usize,
    /// The one reservation, granted at `new` and never redrawn.
    range: VirtualRange,
    /// The MappingUnit grid pitch: `granularity_multiple × granularity`, fixed
    /// at `new`.
    unit_bytes: usize,
    /// One cell per grid position — the physical-side ledger: which block
    /// sits there, how many holders acquired it, and its heat.
    units: Vec<Cell>,
    /// The heat clock: incremented on every refcount-to-zero transition,
    /// stamping the cell's `heat`. The anti-thrash ordering source for
    /// [`Self::reclaim`] — reserved state; the mechanism stays fully
    /// internal (no API surface changes when it lands).
    tick: u64,
}

/// One MappingUnit grid cell — the physical-side ledger: the block that
/// sits at this grid position, its holder count, and its heat.
struct Cell {
    /// The physical block mapped at this grid position; `None` = unmapped.
    block: Option<PhysicalBlock>,
    /// Live `ensure` acquisitions covering this unit. Zero (with a block
    /// present) = reclaim candidate; positive = never reclaimed.
    refs: u32,
    /// The heat — the anti-thrash ordering stamp for [`VmmManager::reclaim`]:
    /// the tick at which the refcount last reached zero. LARGER = hotter
    /// (more recently emptied — the free chain's head, the most likely next
    /// `alloc`), so the sweep goes COLDEST-first. A 0→1→0 fast cycle
    /// re-stamps hot (liveness proven). `u64::MAX` = never used (including
    /// `premap`-warmed cells) — ranks last, preserving the pre-warmed
    /// runway. Meaningful only while `refs == 0` and a block is present.
    heat: u64,
}

impl VmmManager {
    /// Reserves `va_bytes` of address space — the step-1 "definition
    /// interface", both sizes in one call:
    ///
    /// - `va_bytes` — how much address space to lock. May oversubscribe
    ///   freely (VA is the buffer, not the capacity; physical is the real
    ///   arbiter). The pool's page capacity DERIVES from it
    ///   (`va_bytes / page_bytes`); the range is never redrawn.
    /// - `granularity_multiple` — the MappingUnit size in granularities
    ///   (`unit = this × granularity`): one map/unmap step covers that many
    ///   granularities. A multiple by construction — no alignment
    ///   validation exists to get wrong.
    ///
    /// No physical is committed here — `new` only locks addresses. Eager
    /// warm-up is a separate [`Self::premap`] (the caller's layout decides
    /// WHERE; this layer stays layout-blind).
    ///
    /// `Err` when the device offers no VMM (`FeatureSet::virtual_memory`
    /// unset — a startup-time capability error, not a runtime one) or the
    /// reservation itself fails.
    pub fn new(
        ctx: Arc<dyn DeviceContext>,
        va_bytes: usize,
        granularity_multiple: usize,
    ) -> Result<Self> {
        todo!("interface review pending")
    }

    /// The reservation's absolute device VA base — the address every kernel
    /// operand of this pool derives from; every offset taken by this
    /// interface is relative to it.
    pub fn base(&self) -> usize {
        todo!("interface review pending")
    }

    /// Reserved bytes (the VA cap; the pool's page capacity derives from it).
    pub fn va_bytes(&self) -> usize {
        todo!("interface review pending")
    }

    /// The device granularity (diagnostic read; every size here is its
    /// multiple by construction).
    pub fn granularity(&self) -> usize {
        todo!("interface review pending")
    }

    /// The MappingUnit size (`granularity_multiple × granularity`) — the
    /// refcount and reclamation granularity (diagnostic read).
    pub fn unit_bytes(&self) -> usize {
        todo!("interface review pending")
    }

    /// Pre-warms `[offset, offset + bytes)` WITHOUT acquiring: maps the
    /// physical behind every still-unmapped unit the range intersects, but
    /// leaves every refcount at zero — no holder, no pairing obligation
    /// (this is the primitive's whole reason to exist apart from `ensure`).
    /// The mapped units land as never-used (heat = MAX): swept LAST, so
    /// reclaim pressure does not quietly undo the pre-warm. Idempotent
    /// (already-mapped units are skipped); a partial failure leaves refs-0
    /// mappings — harmless, ordinary reclaim candidates.
    ///
    /// WHERE to pre-warm is the caller's LAYOUT knowledge, not this layer's:
    /// under LayerMajor the early-use VA is page-major stripes — pages cut
    /// vertically, so the first K pages touch the HEAD of every (layer,
    /// part) region, not a contiguous prefix (a contiguous pre-map would
    /// land entirely in layer 0). [`KvCachePool::prewarm`](super::KvCachePool::prewarm)
    /// computes the stripes. Keeping a floor of physical is the scheduler's
    /// policy (reclaim target = committed − floor), not this layer's.
    pub fn premap(&mut self, offset: usize, bytes: usize) -> Result<()> {
        todo!("interface review pending")
    }

    /// ACQUIRES `[offset, offset + bytes)`: for every grid unit the range
    /// INTERSECTS — if unmapped, allocate + map physical behind it; then +1
    /// its refcount (a range crossing unit boundaries acquires several).
    /// The acquire half of the protocol: every `ensure` must be paired with
    /// one [`Self::release`] by the same holder, or the physical leaks.
    ///
    /// `Err(OutOfMemory)` is RECOVERABLE — the caller evicts and retries
    /// (step 1: growth failure never crashes). A failed `ensure` may leave
    /// some units newly mapped at refs == 0 — harmless, they are ordinary
    /// reclaim candidates.
    pub fn ensure(&mut self, offset: usize, bytes: usize) -> Result<()> {
        todo!("interface review pending")
    }

    /// RETURNS `[offset, offset + bytes)`: −1 the refcount of every
    /// intersecting unit — pure accounting, ZERO driver calls. A unit's
    /// transition to zero stamps its heat ([`Self::reclaim`]'s ordering
    /// clock). The return half of the protocol: a `release` without a
    /// matching `ensure` drops someone else's physical early — asserted in
    /// debug builds.
    pub fn release(&mut self, offset: usize, bytes: usize) {
        todo!("interface review pending")
    }

    /// Sweeps the zero-ref units and returns up to `target_bytes` of physical
    /// to the device (whole grid cells only — a unit is the indivisible
    /// quantum of unmap; "half a unit released" is unrepresentable).
    /// Unmapped + free means the bytes are available to ANY pool again (the
    /// cross-type interchange). Returns the bytes actually released — less
    /// than the target when the empty units ran out.
    ///
    /// Sweep order — COLDEST-first by [`Cell::heat`] (the anti-thrash
    /// default): the unit emptied longest ago is the least likely to be
    /// re-used, while a JUST-emptied unit is the free chain's head — the
    /// most likely next `alloc` — so it is naturally avoided. Never-used
    /// units rank last (they are the pre-committed growth runway; reclaiming
    /// them undoes the pre-commit). Caller contract, which the refcounts
    /// cannot see: no enqueued-but-unfinished kernel may still read a swept
    /// unit — hold at a step boundary with the stream drained; frequency and
    /// anti-thrash pacing are the scheduler's.
    pub fn reclaim(&mut self, target_bytes: usize) -> Result<usize> {
        todo!("interface review pending")
    }

    /// Physical bytes currently committed — the watermark input for the
    /// step-5 scheduler (quota and eviction policy stay above this layer).
    pub fn committed_bytes(&self) -> usize {
        todo!("interface review pending")
    }

    /// Re-borrows the VMM from the context (see the struct docs for why it
    /// is not stored). Unchecked `expect` is sound: `new` refused to build
    /// on a context without the capability.
    fn vm(&self) -> &dyn VirtualMemory {
        todo!("interface review pending")
    }
}
