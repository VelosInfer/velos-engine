//! The cache a scheduler drives, in token coordinates.
//!
//! [`ContextCache`] is the interface: look up a cached prefix, allocate pages for
//! a request's tokens, hand out its page table, publish what was computed, release.
//! It speaks in tokens and plain keys, never in pages or pools, so what drives it
//! knows nothing of the layout below. [`KvContext`] implements it over this
//! module's [`KvCacheManager`] and [`PrefixCache`]: request page tables, joint
//! prefix restore, and completed-step Append dedup with block-aligned state
//! checkpoints.

use std::any::Any;
use std::collections::HashMap;
use std::error::Error;
use std::mem::ManuallyDrop;
use std::ops::Range;

use hal_api::error::KernelError;

use super::{Family, KvCacheManager, KvPageTable, PrefixCache, PrefixMatch};

/// What an operation of the cache can fail with.
pub type CacheError = Box<dyn Error + Send + Sync>;
pub type CacheResult<T> = Result<T, CacheError>;

/// What the cache requires of whoever plans prefill, read once.
#[derive(Clone, Copy, Debug)]
pub struct CacheConstraints {
    /// Greater than zero; where an unfinished prefill chunk ends must be a
    /// multiple of it. Derived from the pools' token granularity, so the caller
    /// never deals in pages.
    pub prefill_chunk_alignment: usize,
    /// Checkpoint granularity of a stateful cache; state is saved only where a
    /// step ends on it. `Some` must be positive and a multiple of the prefill
    /// alignment; `None` adds no splitting requirement.
    pub state_checkpoint_alignment: Option<usize>,
}

/// The result of [`ContextCache::lookup`].
pub struct PrefixHit {
    /// The prefix length that can be adopted outright: every cache type can resume
    /// from there (the joint frontier of the prefix tree), not the length the
    /// content matched. 0 is a miss.
    pub tokens: usize,
    /// A later checkpoint worth stopping at (say, where the content matched deeper
    /// than the joint frontier). Greater than `tokens`, within the lookup limit and
    /// aligned to the state checkpoint alignment. A suggestion only: nothing up to
    /// it is computed or held.
    pub checkpoint_hint: Option<usize>,
    /// What [`ContextCache::allocate`] adopts the hit with. Holds no reference:
    /// dropping it gives the hit up.
    pub handle: Box<dyn Any>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AllocateOutcome {
    /// `[0, end)` all have slots.
    Ready,
    /// Not enough room now; releasing other requests may make it.
    NoCapacity,
    /// Would not fit even with every allocatable resource to itself (a context past
    /// the address or physical limit, or the longest context the engine serves).
    /// Retrying or preempting will not help.
    Unsatisfiable,
}

/// The token range a request computes in a step: `(key, range)`.
pub type Span = (u64, Range<usize>);

/// Token coordinates to page tables. It keeps no frontier of what is computed: the
/// caller owns that.
///
/// An operation finishes any device-to-device copy it started before returning. A
/// caller that issues `allocate`, `cache_computed` and `release` only while no step
/// is in flight needs no fence.
///
/// `key` names a request to the cache: unique among live requests, and not reused
/// for another request while the first has a table.
pub trait ContextCache {
    fn constraints(&self) -> CacheConstraints;

    /// For request `key`, which has no table yet. Returns the prefix, no longer than
    /// `max_tokens`, that can be adopted; takes no page reference, though it may
    /// split index nodes and refresh the LRU. A failed index query is a miss.
    /// What follows is `allocate` for the same request with this hit, or dropping
    /// it, with no other call in between.
    fn lookup(&mut self, key: u64, namespace: &str, tokens: &[u32], max_tokens: usize) -> PrefixHit;

    /// Makes the request's page table cover `[0, end)`. `hit` is given only for the
    /// first allocation: the hit prefix is adopted, then `[hit.tokens, end)` is
    /// allocated; later calls only extend the table. Capacity is checked first
    /// (evicting prefix nodes and reclaiming if that helps); when short, it returns
    /// `NoCapacity` or `Unsatisfiable` without leaving the adopted prefix behind or
    /// touching what other requests computed.
    fn allocate(&mut self, key: u64, hit: Option<PrefixHit>, end: usize) -> CacheResult<AllocateOutcome>;

    /// Checks that a step may run: every span's table exists and covers exactly up
    /// to the span's end. Allocates nothing.
    fn prepare(&mut self, spans: &[Span]) -> CacheResult<()>;

    /// The request's page table, for the runner to address its cache with.
    fn table(&self, key: u64) -> Option<&KvPageTable>;

    /// The storage backing the page tables lent to a step.
    fn manager(&self) -> &KvCacheManager;

    /// Publishes the prefix `[0, computed)` of a request whose step completed, for
    /// later lookups to reuse (captures rolling snapshots, replaces duplicate pages
    /// with shared ones). When the index is actually written is up to the cache: for
    /// instance only after crossing a whole page.
    fn cache_computed(&mut self, key: u64, namespace: &str, tokens: &[u32], computed: usize) -> CacheResult<()>;

    /// Gives up the request's page table (finished, preempted). Shared prefix nodes
    /// keep their own pages. A no-op for a request without a table.
    fn release(&mut self, key: u64) -> CacheResult<()>;

    /// Device completion could not be established: from now on nothing is
    /// allocated, nothing is released, and the storage is kept for good.
    fn poison(&mut self);

    fn poisoned(&self) -> bool;
}

/// [`ContextCache`] over a [`KvCacheManager`]: the manager's pools, a prefix index
/// above them, and the page tables of the live requests.
pub struct KvContext {
    /// Never dropped once poisoned (see the `Drop` impl).
    manager: ManuallyDrop<KvCacheManager>,
    /// Per pool, the most pages the cache may hand out, pages held for good
    /// (`held`) included.
    page_limits: Vec<usize>,
    /// Per pool, the pages already allocated when the cache took the manager, which
    /// the caller keeps for as long as the cache lives (the decode graphs' padding
    /// table). They count against `page_limits` but are not any request's, and are
    /// not prefix snapshots either.
    held: Vec<usize>,
    /// The longest context one request may have.
    max_context: usize,
    entries: HashMap<u64, KvPageTable>,
    /// Per request, the whole-segment frontier (a multiple of `alignment`) its prefix
    /// was last published at. A step that has not crossed another segment boundary has
    /// nothing new for the index, so [`ContextCache::cache_computed`] returns at once:
    /// walking the prefix tree for every sequence of every decode step costs more than
    /// the rest of the host side of a step.
    published: HashMap<u64, usize>,
    poisoned: bool,
    prefixes: PrefixCache,
    alignment: usize,
    /// The token spacing of rolling-state snapshots: a request's state is copied into
    /// the prefix index only at a multiple of this (always of `alignment`). Each copy
    /// is a whole state page, so a spacing as fine as `alignment` costs a
    /// request a copy every `alignment` decoded tokens.
    state_interval: usize,
    has_state: bool,
    max_active_requests: usize,
    max_snapshot_slots: usize,
}

impl KvContext {
    pub fn new(manager: KvCacheManager, page_limits: Vec<usize>, max_active_requests: usize, max_snapshot_slots: usize) -> Self {
        let alignment = manager.segment_alignment().max(1);
        let has_state = manager.pools().iter().any(|p| p.spec().family() == Family::Rolling);
        let held = manager.pools().iter().map(|p| p.allocated()).collect();
        Self {
            manager: ManuallyDrop::new(manager),
            page_limits,
            held,
            max_context: usize::MAX,
            entries: HashMap::new(),
            published: HashMap::new(),
            poisoned: false,
            prefixes: PrefixCache::new(alignment),
            alignment,
            state_interval: alignment,
            has_state,
            max_active_requests,
            max_snapshot_slots,
        }
    }

    /// Refuse (as [`AllocateOutcome::Unsatisfiable`]) any request whose context
    /// would pass `tokens`: the longest one the runner can execute, which no cache
    /// capacity changes.
    pub fn with_max_context(mut self, tokens: usize) -> Self {
        self.max_context = tokens;
        self
    }

    /// Copy a request's rolling state into the prefix index only every `tokens`
    /// tokens (rounded up to a multiple of the segment alignment, which is also the
    /// default). A coarser spacing leaves fewer places for a later request to resume
    /// from, and spares the running ones a state copy at every segment boundary.
    pub fn with_state_interval(mut self, tokens: usize) -> Self {
        self.state_interval = tokens.max(1).div_ceil(self.alignment) * self.alignment;
        self
    }

    fn drop_entry(&mut self, key: u64) {
        if self.poisoned {
            return;
        }
        self.published.remove(&key);
        if let Some(mut table) = self.entries.remove(&key) {
            self.manager.release_tokens_page(&mut table);
        }
    }

    fn fits(&self, additional: &[usize]) -> bool {
        self.manager
            .pools()
            .iter()
            .enumerate()
            .all(|(i, pool)| additional[i] <= self.page_limits[i].min(pool.capacity()).saturating_sub(pool.allocated()))
    }

    fn evict_one(&mut self, protected: Option<&PrefixMatch>) -> usize {
        match protected {
            Some(hit) => self.prefixes.evict_lru_leaves_excluding(&mut self.manager, 1, hit),
            None => self.prefixes.evict_lru_leaves(&mut self.manager, 1),
        }
    }

    fn make_room(&mut self, additional: &[usize], protected: Option<&PrefixMatch>) -> bool {
        while !self.fits(additional) {
            if self.evict_one(protected) == 0 {
                return false;
            }
        }
        true
    }

    /// Physical pressure is separate from page-id capacity. Every retry must
    /// reclaim backing or retire a node; callers also bound the retry count.
    fn recover_physical(&mut self, protected: Option<&PrefixMatch>, evict: bool) -> CacheResult<bool> {
        let mut reclaimed = self.manager.reclaim(usize::MAX)?;
        if reclaimed > 0 && !evict {
            return Ok(true);
        }
        let evicted = self.evict_one(protected);
        if evicted > 0 {
            reclaimed = reclaimed.saturating_add(self.manager.reclaim(usize::MAX)?);
        }
        Ok(reclaimed > 0 || evicted > 0)
    }

    fn restore(&mut self, hit: &PrefixMatch) -> CacheResult<Option<KvPageTable>> {
        // Append references already count in allocated(); Rolling adopts a
        // private copy. Protect the source until copying has finished.
        let additional: Vec<_> = self
            .manager
            .pools()
            .iter()
            .map(|p| if p.spec().family() == Family::Rolling { p.pages_for(hit.reuse_tokens()) } else { 0 })
            .collect();
        if !self.make_room(&additional, Some(hit)) {
            return Ok(None);
        }
        let attempts = self.prefixes.num_nodes() + 2;
        for attempt in 0..attempts {
            match self.prefixes.restore_from_match(&mut self.manager, hit) {
                Ok(Some(table)) => return Ok(Some(table)),
                Ok(None) => return Err("prefix match became stale before adoption".into()),
                Err(KernelError::OutOfMemory { .. }) => {
                    if attempt + 1 == attempts || !self.recover_physical(Some(hit), attempt > 0)? {
                        return Ok(None);
                    }
                }
                Err(e) => {
                    self.poisoned |= matches!(e, KernelError::DeviceLost { .. });
                    return Err(e.into());
                }
            }
        }
        unreachable!()
    }

    fn grow(&mut self, table: &mut KvPageTable, end: usize) -> CacheResult<AllocateOutcome> {
        if end < table.tokens() {
            return Err("cache allocation cannot move a table backwards".into());
        }
        let additional: Vec<_> = self
            .manager
            .pools()
            .iter()
            .enumerate()
            .map(|(i, p)| p.pages_for(end).saturating_sub(table.pages(i).len()))
            .collect();
        if !self.make_room(&additional, None) {
            return Ok(AllocateOutcome::NoCapacity);
        }
        let attempts = self.prefixes.num_nodes() + 2;
        for attempt in 0..attempts {
            match self.manager.allocate_tokens_page(table, end - table.tokens()) {
                Ok(()) => return Ok(AllocateOutcome::Ready),
                Err(KernelError::OutOfMemory { .. }) => {
                    if attempt + 1 == attempts || !self.recover_physical(None, attempt > 0)? {
                        return Ok(AllocateOutcome::NoCapacity);
                    }
                }
                Err(e) => {
                    self.poisoned |= matches!(e, KernelError::DeviceLost { .. });
                    return Err(e.into());
                }
            }
        }
        unreachable!()
    }

    /// Rolling pages are private: pool occupancy minus active tables is the
    /// actual snapshot occupancy. `table` is temporarily outside `entries`.
    fn snapshot_fits(&self, table: &KvPageTable) -> bool {
        self.manager.pools().iter().enumerate().all(|(i, pool)| {
            if pool.spec().family() != Family::Rolling {
                return true;
            }
            let active = table.pages(i).len() + self.entries.values().map(|t| t.pages(i).len()).sum::<usize>();
            let snapshots = pool.allocated().saturating_sub(active).saturating_sub(self.held[i]);
            let need = pool.pages_for(table.tokens());
            need <= self.max_snapshot_slots.saturating_sub(snapshots)
                && need <= self.page_limits[i].min(pool.capacity()).saturating_sub(pool.allocated())
        })
    }

    fn save_computed(&mut self, table: &mut KvPageTable, namespace: &str, tokens: &[u32]) -> CacheResult<()> {
        // Dedup is unconditional, including when no state snapshot can fit.
        // It may also release duplicate pages before a state-copy allocation.
        self.prefixes.save_tokens(&mut self.manager, namespace, tokens, table, false)?;
        if !self.has_state || self.max_snapshot_slots == 0 || table.tokens() == 0 || table.tokens() % self.state_interval != 0 {
            return Ok(());
        }
        let hit = self.prefixes.find_prefix(&self.manager, namespace, tokens, table.tokens());
        if hit.reuse_tokens() == table.tokens() {
            return Ok(()); // This exact frontier already has all state snapshots.
        }
        while !self.snapshot_fits(table) {
            if self.evict_one(None) == 0 {
                tracing::debug!(computed = table.tokens(), "state checkpoint skipped: capacity");
                return Ok(());
            }
        }
        match self.prefixes.save_tokens(&mut self.manager, namespace, tokens, table, true) {
            Ok(()) => Ok(()),
            Err(KernelError::OutOfMemory { .. }) => {
                // Optional state capture must not undo successful execution or
                // prevent Append publication after any partial tree update.
                tracing::debug!(computed = table.tokens(), "state checkpoint skipped: physical memory");
                self.manager.reclaim(usize::MAX)?;
                self.prefixes.save_tokens(&mut self.manager, namespace, tokens, table, false)?;
                Ok(())
            }
            Err(e) => Err(e.into()),
        }
    }

    fn append_pages(&self) -> usize {
        self.manager.pools().iter().filter(|p| p.spec().family() == Family::Append).map(|p| p.allocated()).sum()
    }
}

impl ContextCache for KvContext {
    fn constraints(&self) -> CacheConstraints {
        CacheConstraints {
            prefill_chunk_alignment: self.alignment,
            state_checkpoint_alignment: (self.has_state && self.max_snapshot_slots > 0).then_some(self.alignment),
        }
    }

    fn lookup(&mut self, _key: u64, namespace: &str, tokens: &[u32], max: usize) -> PrefixHit {
        let matched = self.prefixes.find_prefix(&self.manager, namespace, tokens, max);
        let reused = matched.reuse_tokens();
        let checkpoint_hint =
            (self.has_state && self.max_snapshot_slots > 0 && matched.matched_tokens() > reused).then_some(matched.matched_tokens());
        tracing::debug!(matched = matched.matched_tokens(), reused, "kv prefix lookup");
        PrefixHit { tokens: reused, checkpoint_hint, handle: Box::new(matched) }
    }

    fn allocate(&mut self, key: u64, hit: Option<PrefixHit>, end: usize) -> CacheResult<AllocateOutcome> {
        if self.poisoned {
            return Err("cannot allocate KV after device completion failed".into());
        }
        // What no waiting or preempting can fix: a context past the length served, or
        // past what a pool could ever give one request once what is held for good
        // is out of it.
        if end > self.max_context
            || self.manager.pools().iter().enumerate().any(|(i, p)| {
                p.pages_for(end) > self.page_limits[i].min(p.capacity()).saturating_sub(self.held[i])
            })
        {
            return Ok(AllocateOutcome::Unsatisfiable);
        }
        if let Some(mut table) = self.entries.remove(&key) {
            if hit.is_some() {
                self.entries.insert(key, table);
                return Err(format!("request {key}: prefix hit for a request with a table").into());
            }
            let result = self.grow(&mut table, end);
            self.entries.insert(key, table);
            return result;
        }
        if self.entries.len() >= self.max_active_requests {
            return Ok(AllocateOutcome::NoCapacity);
        }
        let mut table = if let Some(hit) = hit {
            let matched = hit.handle.downcast::<PrefixMatch>().map_err(|_| "foreign prefix hit")?;
            if matched.reuse_tokens() != hit.tokens || hit.tokens > end {
                return Err("prefix hit does not match the planned range".into());
            }
            let Some(table) = self.restore(&matched)? else {
                return Ok(AllocateOutcome::NoCapacity);
            };
            table
        } else {
            self.manager.new_page_table()
        };
        let result = self.grow(&mut table, end);
        if matches!(result, Ok(AllocateOutcome::Ready)) {
            self.entries.insert(key, table);
        } else {
            self.manager.release_tokens_page(&mut table);
        }
        result
    }

    fn prepare(&mut self, spans: &[Span]) -> CacheResult<()> {
        for (key, range) in spans {
            let table = self.entries.get(key).ok_or_else(|| format!("request {key}: missing cache table"))?;
            if table.tokens() != range.end {
                return Err(format!("request {key}: table holds {} tokens, step ends at {}", table.tokens(), range.end).into());
            }
            for (i, pool) in self.manager.pools().iter().enumerate() {
                if table.pages(i).len() < pool.pages_for(range.end) {
                    return Err(format!("request {key}: incomplete page table for pool {i}").into());
                }
            }
        }
        Ok(())
    }

    fn manager(&self) -> &KvCacheManager {
        &self.manager
    }

    fn table(&self, key: u64) -> Option<&KvPageTable> {
        self.entries.get(&key)
    }

    fn cache_computed(&mut self, key: u64, namespace: &str, tokens: &[u32], computed: usize) -> CacheResult<()> {
        let frontier = computed / self.alignment * self.alignment;
        if self.published.get(&key) == Some(&frontier) && self.entries.get(&key).is_some_and(|t| t.tokens() == computed) && computed <= tokens.len() {
            return Ok(());
        }
        let mut table = self.entries.remove(&key).ok_or_else(|| format!("request {key}: missing computed cache table"))?;
        let before = self.append_pages();
        let result = if computed != table.tokens() || computed > tokens.len() {
            Err(format!("request {key}: computed {computed}, allocated {}, known {}", table.tokens(), tokens.len()).into())
        } else {
            self.save_computed(&mut table, namespace, tokens)
        };
        if result.as_ref().err().is_some_and(|e| matches!(e.downcast_ref::<KernelError>(), Some(KernelError::DeviceLost { .. }))) {
            self.poisoned = true;
        }
        if result.is_ok() {
            self.published.insert(key, frontier);
        }
        self.entries.insert(key, table);
        tracing::debug!(key, computed, append_pages_before = before, append_pages_after = self.append_pages(), "kv cache committed");
        result
    }

    fn release(&mut self, key: u64) -> CacheResult<()> {
        self.drop_entry(key);
        Ok(())
    }

    fn poison(&mut self) {
        self.poisoned = true;
    }

    fn poisoned(&self) -> bool {
        self.poisoned
    }
}

impl KvContext {
    /// Gives every page the live requests and the prefix index hold back to the
    /// manager.
    fn release_all(&mut self) {
        for (_, mut table) in self.entries.drain() {
            self.manager.release_tokens_page(&mut table);
        }
        self.published.clear();
        self.prefixes.release_all(&mut self.manager);
    }
}

impl Drop for KvContext {
    fn drop(&mut self) {
        // After a failed device completion check no storage can be reused, whatever
        // owned it: keep the manager (and with it the pools and their contexts).
        if self.poisoned {
            return;
        }
        self.release_all();
        // SAFETY: dropped exactly once, here; `self.manager` is not used again.
        unsafe { ManuallyDrop::drop(&mut self.manager) };
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use hal_api::dtype::DType;

    use super::*;
    use crate::kv_cache::{AppendCacheSpec, CacheSpec, KvCachePool, PartSpec, RollingCacheSpec, VmmManager, build_layout};

    const NS: &str = "model";

    fn cache(active: usize, snapshots: usize, append_pages: usize) -> KvContext {
        cache_holding(active, snapshots, append_pages, 0).0
    }

    /// A cache whose pools also hold `held` pages each for good (a table taken before
    /// the cache is built, which the caller keeps), the limits counting them.
    fn cache_holding(active: usize, snapshots: usize, append_pages: usize, held: usize) -> (KvContext, KvPageTable) {
        crate::register();
        let backend = hal_api::Registry::global().select_best().unwrap();
        let ctx = backend.open(backend.devices().unwrap()[0]).unwrap();
        let part = PartSpec { shape: vec![1, 8], dtype: DType::F32 };
        let specs: Vec<Arc<dyn CacheSpec>> = vec![
            Arc::new(AppendCacheSpec::new(1, 16, 1, vec![part.clone(), part.clone()])),
            Arc::new(RollingCacheSpec::new(1, 1, 1, vec![part.clone(), part], 16)),
        ];
        let limits = vec![append_pages + held, active + snapshots + held];
        let pools = specs
            .into_iter()
            .zip(&limits)
            .map(|(spec, &pages)| {
                let bytes = build_layout(spec.layout(), spec.layers(), spec.parts(), spec.units_per_page(), 1).page_bytes();
                let vmm = VmmManager::new(ctx.clone(), pages * bytes, 1).unwrap();
                KvCachePool::new(spec, vmm, ctx.default_stream().clone()).unwrap()
            })
            .collect();
        let mut manager = KvCacheManager::new(pools);
        let mut padding = manager.new_page_table();
        if held > 0 {
            manager.allocate_tokens_page(&mut padding, 1).unwrap();
        }
        (KvContext::new(manager, limits, active, snapshots), padding)
    }

    fn commit(cache: &mut KvContext, key: u64, tokens: &[u32], end: usize) {
        assert_eq!(cache.allocate(key, None, end).unwrap(), AllocateOutcome::Ready);
        cache.cache_computed(key, NS, tokens, end).unwrap();
    }

    #[test]
    fn fallback_recompute_dedups_past_the_match_without_forging_a_state_checkpoint() {
        let mut cache = cache(2, 4, 16);
        let tokens: Vec<_> = (0..80).collect();
        commit(&mut cache, 1, &tokens, 32);
        commit(&mut cache, 1, &tokens, 56);
        let original = cache.entries[&1].pages(0)[..3].to_vec();
        cache.release(1).unwrap();
        let hit = cache.lookup(2, NS, &tokens, 79);
        assert_eq!((hit.tokens, hit.checkpoint_hint), (32, Some(48)));
        assert_eq!(cache.allocate(2, Some(hit), 71).unwrap(), AllocateOutcome::Ready);
        let private = cache.entries[&2].pages(0).to_vec();
        assert_ne!(private[2], original[2]);
        assert_eq!(cache.manager.pools()[0].allocated(), 6);
        cache.cache_computed(2, NS, &tokens, 71).unwrap();
        assert_eq!(&cache.entries[&2].pages(0)[..3], &original);
        assert_eq!(cache.entries[&2].pages(0)[4], private[4]); // partial tail stays private
        assert_eq!(cache.manager.pools()[0].allocated(), 5);
        let hit = cache.lookup(3, NS, &tokens, 79);
        assert_eq!(hit.tokens, 32); // no state@48 or @64 was manufactured at 71
        cache.release(2).unwrap();
        assert_eq!(cache.allocate(3, Some(hit), 48).unwrap(), AllocateOutcome::Ready);
        cache.cache_computed(3, NS, &tokens, 48).unwrap();
        cache.release(3).unwrap();
        assert_eq!(cache.lookup(4, NS, &tokens, 48).tokens, 48);
        assert_eq!(cache.lookup(5, "other-model", &tokens, 79).tokens, 0);
    }

    #[test]
    fn disabled_snapshots_still_dedup_and_extra_state_slots_do_not_raise_active_limit() {
        let mut cache = cache(2, 0, 8);
        let tokens: Vec<_> = (0..64).collect();
        commit(&mut cache, 1, &tokens, 32);
        let hit = cache.lookup(2, NS, &tokens, 63);
        assert_eq!((hit.tokens, hit.checkpoint_hint), (0, None));
        assert_eq!(cache.allocate(2, Some(hit), 32).unwrap(), AllocateOutcome::Ready);
        assert_eq!(cache.manager.pools()[0].allocated(), 4);
        cache.cache_computed(2, NS, &tokens, 32).unwrap();
        assert_eq!(cache.manager.pools()[0].allocated(), 2);
        assert_eq!(cache.manager.pools()[1].allocated(), 2);
        cache.release_all();
        assert!(cache.manager.pools().iter().all(|p| p.allocated() == 0));

        let mut cache = self::cache(1, 4, 8);
        commit(&mut cache, 1, &tokens, 32);
        assert_eq!(cache.allocate(2, None, 16).unwrap(), AllocateOutcome::NoCapacity);
        assert_eq!(cache.entries.len(), 1);
    }

    #[test]
    fn eviction_uses_real_occupancy_and_respects_snapshot_budget() {
        let mut cache = cache(1, 1, 4);
        let tokens: Vec<_> = (0..64).collect();
        commit(&mut cache, 1, &tokens, 16);
        commit(&mut cache, 1, &tokens, 32);
        commit(&mut cache, 1, &tokens, 48);
        assert_eq!(cache.manager.pools()[1].allocated(), 2); // one active + one snapshot
        cache.release(1).unwrap();
        assert_eq!(cache.lookup(2, NS, &tokens, 63).tokens, 48);
        // An unrelated request can use all four pages after old cache eviction.
        assert_eq!(cache.allocate(2, None, 64).unwrap(), AllocateOutcome::Ready);
        assert_eq!(cache.manager.pools()[0].allocated(), 4);
        assert_eq!(cache.allocate(2, None, 80).unwrap(), AllocateOutcome::Unsatisfiable);
        assert_eq!(cache.entries[&2].tokens(), 64);
        cache.release(2).unwrap();
        cache.release(2).unwrap();
        assert!(cache.manager.pools().iter().all(|p| p.allocated() == 0));
    }

    /// A request that grows a token per step, as in decode, publishes a whole segment
    /// when it completes one and nothing in between; a later request reuses all of
    /// it, and a released request is published afresh if its key comes back.
    #[test]
    fn a_token_at_a_time_publishes_each_whole_segment() {
        let mut cache = cache(2, 4, 16);
        let tokens: Vec<_> = (0..64).collect();
        for end in 1..=40 {
            commit(&mut cache, 1, &tokens, end);
        }
        let nodes = cache.prefixes.num_nodes();
        assert!(nodes > 0);
        for end in 41..=47 {
            commit(&mut cache, 1, &tokens, end);
            assert_eq!(cache.prefixes.num_nodes(), nodes, "end {end} is inside a segment");
        }
        commit(&mut cache, 1, &tokens, 48);
        assert!(cache.prefixes.num_nodes() > nodes);
        cache.release(1).unwrap();
        assert_eq!(cache.lookup(2, NS, &tokens, 63).tokens, 48);
        // The key returns with a fresh table: its first step publishes again.
        let before = cache.prefixes.num_nodes();
        let other: Vec<_> = (100..164).collect();
        commit(&mut cache, 1, &other, 16);
        assert!(cache.prefixes.num_nodes() > before);
    }

    /// With a coarser state interval only its multiples get a snapshot; the pages are
    /// published at every segment all the same.
    #[test]
    fn state_snapshots_follow_the_interval() {
        let mut cache = cache(2, 4, 16).with_state_interval(40); // rounds up to 48
        let tokens: Vec<_> = (0..96).collect();
        for end in [16, 32, 48, 64, 80] {
            commit(&mut cache, 1, &tokens, end);
        }
        assert_eq!(cache.manager.pools()[1].allocated(), 2); // the active state and the one at 48
        cache.release(1).unwrap();
        assert_eq!(cache.lookup(2, NS, &tokens, 95).tokens, 48);
    }

    #[test]
    fn incomplete_execution_is_never_published() {
        let mut cache = cache(1, 2, 8);
        let tokens: Vec<_> = (0..64).collect();
        assert_eq!(cache.allocate(1, None, 48).unwrap(), AllocateOutcome::Ready);
        assert!(cache.cache_computed(1, NS, &tokens, 32).is_err());
        assert_eq!(cache.prefixes.num_nodes(), 0);
        assert_eq!(cache.entries[&1].tokens(), 48);
    }

    #[test]
    fn a_poisoned_cache_allocates_and_releases_nothing() {
        let mut cache = cache(1, 1, 4);
        let tokens: Vec<_> = (0..32).collect();
        commit(&mut cache, 1, &tokens, 16);
        cache.poison();
        assert!(cache.poisoned());
        assert!(cache.allocate(2, None, 16).is_err());
        cache.release(1).unwrap();
        assert!(cache.table(1).is_some(), "storage of a poisoned cache is kept");
    }

    #[test]
    fn a_context_past_the_serving_limit_is_unsatisfiable_whatever_the_capacity() {
        let mut cache = cache(2, 0, 16).with_max_context(48);
        assert_eq!(cache.allocate(1, None, 49).unwrap(), AllocateOutcome::Unsatisfiable);
        assert!(cache.table(1).is_none(), "nothing was allocated for it");
        assert_eq!(cache.allocate(1, None, 48).unwrap(), AllocateOutcome::Ready);
        // A running request cannot grow past it either.
        assert_eq!(cache.allocate(1, None, 49).unwrap(), AllocateOutcome::Unsatisfiable);
        assert_eq!(cache.entries[&1].tokens(), 48);
    }

    /// The decode graphs' padding table is allocated before the cache is built and
    /// kept: it counts against the pools' limits, but it is no request's and no
    /// prefix snapshot.
    #[test]
    fn pages_held_for_good_are_neither_requests_nor_snapshots() {
        let (mut cache, _padding) = cache_holding(1, 1, 4, 1);
        let tokens: Vec<_> = (0..64).collect();
        commit(&mut cache, 1, &tokens, 16);
        commit(&mut cache, 1, &tokens, 32);
        commit(&mut cache, 1, &tokens, 48);
        // The held slot, the active state and one snapshot: the snapshot budget of 1
        // was not spent on the held slot.
        assert_eq!(cache.manager.pools()[1].allocated(), 3);
        cache.release(1).unwrap();
        assert_eq!(cache.lookup(2, NS, &tokens, 63).tokens, 48);
        // Five pages would fit the pool's limit (4 for requests + 1 held) if the held
        // page were a request's.
        assert_eq!(cache.allocate(3, None, 80).unwrap(), AllocateOutcome::Unsatisfiable);
    }
}
