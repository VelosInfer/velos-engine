//! Step 1 — the physical layer: one pool's VMM adapter
//! (`docs/kv-cache-design.md` step 1).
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

use std::ops::Range;
use std::sync::Arc;

use hal_api::backend::DeviceContext;
use hal_api::device::DeviceId;
use hal_api::error::{KernelError, Result};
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
    map_unit_bytes: usize,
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
    /// reservation itself fails. `va_bytes` is rounded UP to a whole number
    /// of units, so the grid has no partial cell.
    pub fn new(
        ctx: Arc<dyn DeviceContext>,
        va_bytes: usize,
        granularity_multiple: usize,
    ) -> Result<Self> {
        const OP: &str = "kv_cache.vmm.new";
        let Some(vm) = ctx.virtual_memory() else {
            return Err(KernelError::Unsupported { op: OP, backend: ctx.backend_name() });
        };
        if va_bytes == 0 || granularity_multiple == 0 {
            return Err(KernelError::InvalidArgument {
                op: OP,
                detail: format!(
                    "va_bytes ({va_bytes}) and granularity_multiple ({granularity_multiple}) must be positive"
                ),
            });
        }
        let granularity = vm.granularity();
        let map_unit_bytes = granularity_multiple * granularity;
        let n_units = va_bytes.div_ceil(map_unit_bytes);
        let range = vm.reserve(n_units * map_unit_bytes, granularity)?;
        let units = (0..n_units).map(|_| Cell { block: None, refs: 0, heat: u64::MAX }).collect();
        Ok(Self { ctx, granularity, range, map_unit_bytes, units, tick: 0 })
    }

    /// The reservation's absolute device VA base — the address every kernel
    /// operand of this pool derives from; every offset taken by this
    /// interface is relative to it.
    pub fn base(&self) -> usize {
        self.range.ptr.base as usize + self.range.ptr.byte_offset
    }

    /// Pointer at a reservation-relative offset, preserving backend handle identity.
    pub(crate) fn ptr(&self, offset: usize) -> hal_api::tensor::DevicePtr {
        hal_api::tensor::DevicePtr { byte_offset: self.range.ptr.byte_offset + offset, ..self.range.ptr }
    }

    /// Reserved bytes (the VA cap; the pool's page capacity derives from it).
    pub fn va_bytes(&self) -> usize {
        self.range.size
    }

    /// The device this reservation lives on (for error reports above).
    pub fn device(&self) -> DeviceId {
        self.ctx.device()
    }

    /// The device granularity (diagnostic read; every size here is its
    /// multiple by construction).
    pub fn granularity(&self) -> usize {
        self.granularity
    }

    /// The MappingUnit size (`granularity_multiple × granularity`) — the
    /// refcount and reclamation granularity (diagnostic read).
    pub fn map_unit_bytes(&self) -> usize {
        self.map_unit_bytes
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
        let units = self.units_of("kv_cache.vmm.premap", offset, bytes)?;
        for u in units {
            self.map_unit(u)?;
        }
        Ok(())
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
        let units = self.units_of("kv_cache.vmm.ensure", offset, bytes)?;
        // Map everything first, acquire after: a failure part-way leaves no
        // refcount taken, so the caller has nothing to pair.
        for u in units.clone() {
            self.map_unit(u)?;
        }
        for u in units {
            self.units[u].refs += 1;
        }
        Ok(())
    }

    /// RETURNS `[offset, offset + bytes)`: −1 the refcount of every
    /// intersecting unit — pure accounting, ZERO driver calls. A unit's
    /// transition to zero stamps its heat ([`Self::reclaim`]'s ordering
    /// clock). The return half of the protocol: a `release` without a
    /// matching `ensure` drops someone else's physical early — asserted in
    /// debug builds.
    pub fn release(&mut self, offset: usize, bytes: usize) {
        let units = self
            .units_of("kv_cache.vmm.release", offset, bytes)
            .expect("release of a range outside the reservation");
        for u in units {
            let cell = &mut self.units[u];
            debug_assert!(cell.refs > 0, "release without a matching ensure (unit {u})");
            cell.refs = cell.refs.saturating_sub(1);
            if cell.refs == 0 {
                self.tick += 1;
                cell.heat = self.tick;
            }
        }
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
        let mut candidates: Vec<usize> = (0..self.units.len())
            .filter(|&u| self.units[u].refs == 0 && self.units[u].block.is_some())
            .collect();
        candidates.sort_by_key(|&u| self.units[u].heat);
        let mut released = 0;
        for u in candidates {
            if released >= target_bytes {
                break;
            }
            self.unmap_unit(u)?;
            released += self.map_unit_bytes;
        }
        Ok(released)
    }

    /// Physical bytes currently committed — the watermark input for the
    /// step-5 scheduler (quota and eviction policy stay above this layer).
    pub fn committed_bytes(&self) -> usize {
        self.units.iter().filter(|c| c.block.is_some()).count() * self.map_unit_bytes
    }

    /// Re-borrows the VMM from the context (see the struct docs for why it
    /// is not stored). Unchecked `expect` is sound: `new` refused to build
    /// on a context without the capability.
    fn vm(&self) -> &dyn VirtualMemory {
        self.ctx.virtual_memory().expect("VmmManager built on a context without VMM")
    }

    /// The grid units `[offset, offset + bytes)` intersects; `Err` when the
    /// range leaves the reservation. Empty for `bytes == 0`.
    fn units_of(&self, op: &'static str, offset: usize, bytes: usize) -> Result<Range<usize>> {
        let end = offset.checked_add(bytes).filter(|&e| e <= self.range.size).ok_or_else(|| {
            KernelError::InvalidArgument {
                op,
                detail: format!(
                    "range [{offset}, +{bytes}) exceeds the {}-byte reservation",
                    self.range.size
                ),
            }
        })?;
        if bytes == 0 {
            return Ok(0..0);
        }
        Ok(offset / self.map_unit_bytes..end.div_ceil(self.map_unit_bytes))
    }

    /// Allocates + maps physical behind unit `u` if it is unmapped; a freshly
    /// mapped unit starts never-used (heat = MAX).
    fn map_unit(&mut self, u: usize) -> Result<()> {
        if self.units[u].block.is_some() {
            return Ok(());
        }
        let vm = self.vm();
        let block = vm.allocate_physical(self.map_unit_bytes)?;
        // SAFETY: `u * map_unit_bytes` and `block.size == map_unit_bytes` are
        // granularity multiples, the unit lies inside the reservation (the
        // grid covers exactly `range.size`), and the cell records it unmapped.
        if let Err(e) = unsafe { vm.map(self.range, u * self.map_unit_bytes, block) } {
            // SAFETY: `block` was just allocated here and never mapped.
            let _ = unsafe { vm.free_physical(block) };
            return Err(e);
        }
        self.units[u] = Cell { block: Some(block), refs: 0, heat: u64::MAX };
        Ok(())
    }

    /// Unmaps + frees unit `u`'s physical. Caller guarantees the unit is
    /// mapped and no in-flight work still reads it.
    fn unmap_unit(&mut self, u: usize) -> Result<()> {
        let block = self.units[u].block.expect("unmap of an unmapped unit");
        // Borrow the context field alone so the cell stays writable below.
        let vm = self.ctx.virtual_memory().expect("VmmManager built on a context without VMM");
        // SAFETY: the unit is mapped (`block` present) at this grid offset,
        // and the caller guarantees no enqueued work still reads it.
        unsafe { vm.unmap(self.range, u * self.map_unit_bytes, self.map_unit_bytes)? };
        self.units[u].block = None;
        self.units[u].heat = u64::MAX;
        // SAFETY: `block` came from this VMM and was unmapped just above.
        unsafe { vm.free_physical(block) }
    }
}

/// Returns everything to the device: unmaps + frees every mapped unit, then
/// the reservation. The owning pool is gone, so no holder remains.
impl Drop for VmmManager {
    fn drop(&mut self) {
        for u in 0..self.units.len() {
            if self.units[u].block.is_some() {
                let _ = self.unmap_unit(u);
            }
        }
        // SAFETY: the range came from this VMM and every unit was unmapped above.
        let _ = unsafe { self.vm().release(self.range) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kv_cache::test_ctx as open_ctx;

    /// A reservation of exactly `units` one-granularity units — the
    /// smallest VA each test needs, whatever the device granularity.
    fn vmm_of(ctx: Arc<dyn DeviceContext>, units: usize) -> VmmManager {
        let g = ctx.virtual_memory().unwrap().granularity();
        VmmManager::new(ctx, units * g, 1).unwrap()
    }

    /// `new` rounds the reservation up to whole units and commits nothing.
    #[test]
    fn new_reserves_whole_units_without_physical() {
        let Some(ctx) = open_ctx() else { return };
        let vmm = VmmManager::new(ctx, 1, 2).unwrap();
        assert_eq!(vmm.map_unit_bytes(), 2 * vmm.granularity());
        assert_eq!(vmm.va_bytes(), vmm.map_unit_bytes());
        assert_eq!(vmm.committed_bytes(), 0);
        assert_ne!(vmm.base(), 0);
    }

    /// A range crossing a unit boundary maps and acquires both units; a
    /// re-`ensure` of mapped units commits nothing new.
    #[test]
    fn ensure_maps_every_intersected_unit() {
        let Some(ctx) = open_ctx() else { return };
        let mut vmm = vmm_of(ctx, 2);
        let u = vmm.map_unit_bytes();
        vmm.ensure(u - 1, 2).unwrap();
        assert_eq!(vmm.committed_bytes(), 2 * u);
        vmm.ensure(0, u).unwrap();
        assert_eq!(vmm.committed_bytes(), 2 * u);
        assert!(vmm.ensure(vmm.va_bytes(), 1).is_err());
    }

    /// Held units are never reclaimed; released ones go coldest-first, and
    /// premapped (never-used) ones go last.
    #[test]
    fn reclaim_respects_refs_and_heat() {
        let Some(ctx) = open_ctx() else { return };
        let mut vmm = vmm_of(ctx, 4);
        let u = vmm.map_unit_bytes();
        vmm.premap(0, u).unwrap(); // unit 0: never used
        vmm.ensure(u, 3 * u).unwrap(); // units 1..4 held
        vmm.release(2 * u, u); // unit 2 empties first (coldest)
        vmm.release(u, u); // unit 1 empties next
        assert_eq!(vmm.committed_bytes(), 4 * u);

        // One unit: the coldest released one (2), not 1 nor the premapped 0.
        assert_eq!(vmm.reclaim(1).unwrap(), u);
        assert!(vmm.units[2].block.is_none());
        assert!(vmm.units[1].block.is_some() && vmm.units[0].block.is_some());

        // Everything reclaimable: units 1 and 0; unit 3 is still held.
        assert_eq!(vmm.reclaim(usize::MAX).unwrap(), 2 * u);
        assert!(vmm.units[3].block.is_some());
        assert_eq!(vmm.committed_bytes(), u);

        vmm.release(3 * u, u);
        assert_eq!(vmm.reclaim(usize::MAX).unwrap(), u);
        assert_eq!(vmm.committed_bytes(), 0);
    }

    /// Two holders of one unit: the unit survives reclaim until both return.
    #[test]
    fn shared_unit_survives_until_last_release() {
        let Some(ctx) = open_ctx() else { return };
        let mut vmm = vmm_of(ctx, 1);
        let u = vmm.map_unit_bytes();
        vmm.ensure(0, u).unwrap();
        vmm.ensure(0, u).unwrap();
        vmm.release(0, u);
        assert_eq!(vmm.reclaim(usize::MAX).unwrap(), 0);
        vmm.release(0, u);
        assert_eq!(vmm.reclaim(usize::MAX).unwrap(), u);
    }
}
