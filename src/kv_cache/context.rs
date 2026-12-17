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

/// A miss produced without consulting the prefix index.
struct DisabledPrefix;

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

    /// Keep physical reclamation out of periods where the scheduler has work in flight.
    fn set_inflight(&mut self, _active: bool) {}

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
    fn allocate(&mut self, key: u64, hit: Option<PrefixHit>, end: usize,
    ) -> CacheResult<AllocateOutcome>;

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
    fn cache_computed(&mut self, key: u64, namespace: &str, tokens: &[u32], computed: usize,
    ) -> CacheResult<()>;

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
    inflight: bool,
    prefixes: PrefixCache,
    prefix_caching: bool,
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
    pub fn new(
        manager: KvCacheManager,
        page_limits: Vec<usize>,
        max_active_requests: usize,
        max_snapshot_slots: usize,
    ) -> Self {
        let alignment = manager.segment_alignment().max(1);
        let has_state = manager
            .pools()
            .iter()
            .any(|p| p.spec().family() == Family::Rolling);
        let held = manager.pools().iter().map(|p| p.allocated()).collect();
        Self {
            manager: ManuallyDrop::new(manager),
            page_limits,
            held,
            max_context: usize::MAX,
            entries: HashMap::new(),
            published: HashMap::new(),
            poisoned: false,
            inflight: false,
            prefixes: PrefixCache::new(alignment),
            prefix_caching: true,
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

    /// Enables or disables the prefix index while retaining ordinary KV storage.
    ///
    /// Intended for startup configuration. Disabling drops any indexed prefix
    /// references, and skips matching, publication, Append dedup and rolling
    /// snapshots. Live request tables keep their own pages.
    pub fn with_prefix_caching(mut self, enabled: bool) -> Self {
        if !enabled && self.prefix_caching && !self.poisoned {
            self.prefixes.release_all(&mut self.manager);
            self.prefixes = PrefixCache::new(self.alignment);
            self.published.clear();
        }
        self.prefix_caching = enabled;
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
        if !self.prefix_caching {
            return 0;
        }
        match protected {
            Some(hit) => self
                .prefixes
                .evict_lru_leaves_excluding(&mut self.manager, 1, hit),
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
        if self.inflight {
            return Ok(false);
        }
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
            .map(|p| {
                if p.spec().family() == Family::Rolling {
                    p.pages_for(hit.reuse_tokens())
                } else {
                    0
                }
            })
            .collect();
        if !self.make_room(&additional, Some(hit)) {
            return Ok(None);
        }
        let mut retry_limit = None;
        let mut failures = 0;
        loop {
            match self.prefixes.restore_from_match(&mut self.manager, hit) {
                Ok(Some(table)) => return Ok(Some(table)),
                Ok(None) => return Err("prefix match became stale before adoption".into()),
                Err(KernelError::OutOfMemory { .. }) => {
                    let limit = *retry_limit.get_or_insert_with(|| self.allocation_retry_limit());
                    failures += 1;
                    if failures >= limit || !self.recover_physical(Some(hit), failures > 1)? {
                        return Ok(None);
                    }
                }
                Err(e) => {
                    self.poisoned |= matches!(e, KernelError::DeviceLost { .. });
                    return Err(e.into());
                }
            }
        }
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
        let mut retry_limit = None;
        let mut failures = 0;
        loop {
            match self
                .manager
                .allocate_tokens_page(table, end - table.tokens())
            {
                Ok(()) => return Ok(AllocateOutcome::Ready),
                Err(KernelError::OutOfMemory { .. }) => {
                    let limit = *retry_limit.get_or_insert_with(|| self.allocation_retry_limit());
                    failures += 1;
                    if failures >= limit || !self.recover_physical(None, failures > 1)? {
                        return Ok(AllocateOutcome::NoCapacity);
                    }
                }
                Err(e) => {
                    self.poisoned |= matches!(e, KernelError::DeviceLost { .. });
                    return Err(e.into());
                }
            }
        }
    }

    /// Compute the finite retry budget only after physical allocation failed.
    fn allocation_retry_limit(&self) -> usize {
        if self.prefix_caching {
            self.prefixes.num_nodes().saturating_add(2)
        } else {
            2
        }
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
    fn set_inflight(&mut self, active: bool) {
        self.inflight = active;
    }

    fn constraints(&self) -> CacheConstraints {
        CacheConstraints {
            prefill_chunk_alignment: self.alignment,
            state_checkpoint_alignment: (self.prefix_caching
                && self.has_state
                && self.max_snapshot_slots > 0)
                .then_some(self.state_interval),
        }
    }

    fn lookup(&mut self, _key: u64, namespace: &str, tokens: &[u32], max: usize) -> PrefixHit {
        if !self.prefix_caching || self.poisoned {
            return PrefixHit {
                tokens: 0,
                checkpoint_hint: None,
                handle: Box::new(DisabledPrefix),
            };
        }
        let matched = self
            .prefixes
            .find_prefix(&self.manager, namespace, tokens, max);
        let reused = matched.reuse_tokens();
        // Radix edges follow Append pages. Only a completed state interval can
        // add a new joint restore point inside the matched prefix.
        let checkpoint_hint = self.constraints().state_checkpoint_alignment
            .map(|interval| matched.matched_tokens() / interval * interval)
            .filter(|&depth| depth > reused);
        tracing::debug!(
            matched = matched.matched_tokens(),
            reused,
            "kv prefix lookup"
        );
        PrefixHit {
            tokens: reused,
            checkpoint_hint,
            handle: Box::new(matched),
        }
    }

    fn allocate(
        &mut self,
        key: u64,
        hit: Option<PrefixHit>,
        end: usize,
    ) -> CacheResult<AllocateOutcome> {
        if self.poisoned {
            return Err("cannot allocate KV after device completion failed".into());
        }
        if !self.prefix_caching
            && hit.as_ref().is_some_and(|hit| {
                hit.tokens != 0
                    || hit.checkpoint_hint.is_some()
                    || !hit.handle.is::<DisabledPrefix>()
            })
        {
            return Err(
                "prefix caching is disabled: only this cache's miss handle may be supplied".into(),
            );
        }
        // What no waiting or preempting can fix: a context past the length served, or
        // past what a pool could ever give one request once what is held for good
        // is out of it.
        if end > self.max_context
            || self.manager.pools().iter().enumerate().any(|(i, p)| {
                p.pages_for(end)
                    > self.page_limits[i]
                        .min(p.capacity())
                        .saturating_sub(self.held[i])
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
        let mut table = if !self.prefix_caching {
            self.manager.new_page_table()
        } else if let Some(hit) = hit {
            let matched = hit
                .handle
                .downcast::<PrefixMatch>()
                .map_err(|_| "foreign prefix hit")?;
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

    fn cache_computed(
        &mut self,
        key: u64,
        namespace: &str,
        tokens: &[u32],
        computed: usize,
    ) -> CacheResult<()> {
        if self.poisoned {
            return Err("cannot publish KV after device completion failed".into());
        }
        if !self.prefix_caching {
            let table = self
                .entries
                .get(&key)
                .ok_or_else(|| format!("request {key}: missing computed cache table"))?;
            return if computed != table.tokens() || computed > tokens.len() {
                Err(format!(
                    "request {key}: computed {computed}, allocated {}, known {}",
                    table.tokens(),
                    tokens.len()
                )
                .into())
            } else {
                Ok(())
            };
        }
        let frontier = computed / self.alignment * self.alignment;
        if self.published.get(&key) == Some(&frontier)
            && self
                .entries
                .get(&key)
                .is_some_and(|t| t.tokens() == computed)
            && computed <= tokens.len()
        {
            return Ok(());
        }
        let mut table = self
            .entries
            .remove(&key)
            .ok_or_else(|| format!("request {key}: missing computed cache table"))?;
        let before = self.append_pages();
        let result = if computed != table.tokens() || computed > tokens.len() {
            Err(format!(
                "request {key}: computed {computed}, allocated {}, known {}",
                table.tokens(),
                tokens.len()
            )
            .into())
        } else {
            self.save_computed(&mut table, namespace, tokens)
        };
        if result.as_ref().err().is_some_and(|e| {
            matches!(
                e.downcast_ref::<KernelError>(),
                Some(KernelError::DeviceLost { .. })
            )
        }) {
            self.poisoned = true;
        }
        if result.is_ok() {
            self.published.insert(key, frontier);
        }
        self.entries.insert(key, table);
        tracing::debug!(
            key,
            computed,
            append_pages_before = before,
            append_pages_after = self.append_pages(),
            "kv cache committed"
        );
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
        if self.prefix_caching {
            self.prefixes.release_all(&mut self.manager);
        }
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

    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use hal_api::backend::{DeviceContext, Kernels};
    use hal_api::device::{Capabilities, DeviceId, DeviceProperties};
    use hal_api::dtype::DType;
    use hal_api::memory::{
        DeviceAllocator, IpcMemory, MemoryKind, PhysicalBlock, VirtualMemory, VirtualRange,
    };
    use hal_api::stream::{ComputePartition, GraphCapture, Stream, StreamPriority};
    use hal_api::tensor::DevicePtr;

    use super::*;
    use crate::kv_cache::{AppendCacheSpec, CacheSpec, KvCachePool, PartSpec, RollingCacheSpec, VmmManager, build_layout,
    };

    const NS: &str = "model";

    fn cache(active: usize, snapshots: usize, append_pages: usize) -> KvContext {
        cache_holding(active, snapshots, append_pages, 0).0
    }

    /// A cache whose pools also hold `held` pages each for good (a table taken before
    /// the cache is built, which the caller keeps), the limits counting them.
    fn cache_holding(active: usize, snapshots: usize, append_pages: usize, held: usize,
    ) -> (KvContext, KvPageTable) {
        crate::register();
        let backend = hal_api::Registry::global().select_best().unwrap();
        let ctx = backend.open(backend.devices().unwrap()[0]).unwrap();
        let part = PartSpec { shape: vec![1, 8], dtype: DType::F32 ,
        };
        let specs: Vec<Arc<dyn CacheSpec>> = vec![
            Arc::new(AppendCacheSpec::new(1, 16, 1, vec![part.clone(), part.clone()],
            )),
            Arc::new(RollingCacheSpec::new(1, 1, 1, vec![part.clone(), part], 16)),
        ];
        let limits = vec![append_pages + held, active + snapshots + held];
        let pools = specs
            .into_iter()
            .zip(&limits)
            .map(|(spec, &pages)| {
                let bytes = build_layout(spec.layout(), spec.layers(), spec.parts(), spec.units_per_page(), 1,
                ).page_bytes();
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
    fn disabled_prefix_caching_keeps_full_prefill_and_reuses_released_capacity() {
        let mut cache = cache(2, 4, 4).with_prefix_caching(false);
        let tokens: Vec<_> = (0..32).collect();
        assert_eq!(cache.constraints().prefill_chunk_alignment, 16);
        assert_eq!(cache.constraints().state_checkpoint_alignment, None);
        for key in [1, 2] {
            let hit = cache.lookup(key, NS, &tokens, tokens.len());
            assert_eq!((hit.tokens, hit.checkpoint_hint), (0, None));
            assert_eq!(
                cache.allocate(key, Some(hit), 32).unwrap(),
                AllocateOutcome::Ready
            );
            cache.prepare(&[(key, 0..32)]).unwrap();
            cache.cache_computed(key, NS, &tokens, 32).unwrap();
        }
        assert_ne!(
            cache.table(1).unwrap().pages(0),
            cache.table(2).unwrap().pages(0)
        );
        assert_eq!(cache.manager.pools()[0].allocated(), 4);
        assert_eq!(cache.manager.pools()[1].allocated(), 2);
        assert_eq!(cache.prefixes.num_nodes(), 0);
        assert!(cache.published.is_empty());
        assert_eq!(
            cache.allocate(3, None, 16).unwrap(),
            AllocateOutcome::NoCapacity
        );
        cache.release(1).unwrap();
        cache.release(2).unwrap();
        assert!(cache.manager.pools().iter().all(|p| p.allocated() == 0));
        let hit = cache.lookup(3, NS, &tokens, tokens.len());
        assert_eq!(hit.tokens, 0);
        assert_eq!(
            cache.allocate(3, Some(hit), 32).unwrap(),
            AllocateOutcome::Ready
        );
        assert!(
            cache.cache_computed(3, NS, &tokens, 16).is_err(),
            "disabled publication still validates completed work"
        );
        cache.cache_computed(3, NS, &tokens, 32).unwrap();
        cache.release(3).unwrap();
        assert!(cache.manager.pools().iter().all(|p| p.allocated() == 0));
    }

    #[test]
    fn disabling_prefix_caching_releases_index_refs_but_keeps_live_kv() {
        let mut cache = cache(1, 2, 4);
        let tokens: Vec<_> = (0..32).collect();
        commit(&mut cache, 1, &tokens, 32);
        assert_eq!(cache.manager.pools()[1].allocated(), 2);
        cache = cache.with_prefix_caching(false);
        assert_eq!(cache.table(1).unwrap().tokens(), 32);
        assert_eq!(cache.manager.pools()[1].allocated(), 1);
        assert_eq!(cache.prefixes.num_nodes(), 0);
        assert_eq!(cache.lookup(2, NS, &tokens, 32).tokens, 0);
        cache.release(1).unwrap();
        assert!(cache.manager.pools().iter().all(|p| p.allocated() == 0));
    }

    #[test]
    fn disabled_prefix_caching_rejects_foreign_hits_and_preserves_poisoned_storage() {
        let mut source = cache(1, 2, 4);
        let tokens: Vec<_> = (0..32).collect();
        commit(&mut source, 1, &tokens, 32);
        source.release(1).unwrap();
        let foreign = source.lookup(2, NS, &tokens, 32);
        assert_eq!(foreign.tokens, 32);
        let mut disabled = cache(1, 2, 4).with_prefix_caching(false);
        assert!(disabled.allocate(2, Some(foreign), 32).is_err());
        let forged_miss = PrefixHit {
            tokens: 0,
            checkpoint_hint: None,
            handle: Box::new(()),
        };
        assert!(disabled.allocate(2, Some(forged_miss), 32).is_err());
        assert!(disabled.manager.pools().iter().all(|p| p.allocated() == 0));
        let miss = disabled.lookup(2, NS, &tokens, 32);
        assert_eq!(
            disabled.allocate(2, Some(miss), 32).unwrap(),
            AllocateOutcome::Ready
        );
        disabled.poison();
        assert!(disabled.cache_computed(2, NS, &tokens, 32).is_err());
        disabled.release(2).unwrap();
        assert_eq!(disabled.table(2).unwrap().tokens(), 32);
    }

    #[derive(Default)]
    struct FaultPlan {
        reserves: usize,
        state_range: Option<DevicePtr>,
        remaining_failures: usize,
    }

    #[derive(Default)]
    struct FaultControl {
        plan: Mutex<FaultPlan>,
        failed_maps: AtomicUsize,
        freed_blocks: AtomicUsize,
    }

    impl FaultControl {
        fn fail_state_maps(&self, count: usize) {
            self.plan.lock().unwrap().remaining_failures = count;
        }
    }

    /// Delegates real storage operations, failing only selected physical maps.
    /// Every state part is one granularity wide, so a fresh state really needs
    /// new backing rather than sharing a previously mapped physical unit.
    struct FaultVm {
        inner: Arc<dyn DeviceContext>,
        control: Arc<FaultControl>,
    }

    impl VirtualMemory for FaultVm {
        fn device(&self) -> DeviceId {
            self.inner.device()
        }
        fn granularity(&self) -> usize {
            self.inner.virtual_memory().unwrap().granularity()
        }
        fn reserve(&self, size: usize, align: usize) -> hal_api::error::Result<VirtualRange> {
            let range = self.inner.virtual_memory().unwrap().reserve(size, align)?;
            let mut plan = self.control.plan.lock().unwrap();
            plan.reserves += 1;
            if plan.reserves == 2 {
                plan.state_range = Some(range.ptr);
            }
            Ok(range)
        }
        unsafe fn release(&self, range: VirtualRange) -> hal_api::error::Result<()> {
            unsafe { self.inner.virtual_memory().unwrap().release(range) }
        }
        fn allocate_physical(&self, size: usize) -> hal_api::error::Result<PhysicalBlock> {
            self.inner.virtual_memory().unwrap().allocate_physical(size)
        }
        unsafe fn free_physical(&self, block: PhysicalBlock) -> hal_api::error::Result<()> {
            unsafe {
                self.inner.virtual_memory().unwrap().free_physical(block)?;
            }
            self.control.freed_blocks.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
        unsafe fn map(
            &self,
            range: VirtualRange,
            offset: usize,
            block: PhysicalBlock,
        ) -> hal_api::error::Result<()> {
            {
                let mut plan = self.control.plan.lock().unwrap();
                if plan.state_range == Some(range.ptr) && plan.remaining_failures > 0 {
                    if plan.remaining_failures != usize::MAX {
                        plan.remaining_failures -= 1;
                    }
                    self.control.failed_maps.fetch_add(1, Ordering::SeqCst);
                    return Err(KernelError::OutOfMemory {
                        device: self.device(),
                        requested: block.size,
                        available: 0,
                    });
                }
            }
            unsafe {
                self.inner
                    .virtual_memory()
                    .unwrap()
                    .map(range, offset, block)
            }
        }
        unsafe fn unmap(
            &self,
            range: VirtualRange,
            offset: usize,
            size: usize,
        ) -> hal_api::error::Result<()> {
            unsafe {
                self.inner
                    .virtual_memory()
                    .unwrap()
                    .unmap(range, offset, size)
            }
        }
    }

    struct FaultContext {
        inner: Arc<dyn DeviceContext>,
        vm: FaultVm,
    }

    impl DeviceContext for FaultContext {
        fn device(&self) -> DeviceId {
            self.inner.device()
        }
        fn backend_name(&self) -> &'static str {
            self.inner.backend_name()
        }
        fn properties(&self) -> &DeviceProperties {
            self.inner.properties()
        }
        fn capabilities(&self) -> &Capabilities {
            self.inner.capabilities()
        }
        fn allocator(&self) -> &dyn DeviceAllocator {
            self.inner.allocator()
        }
        fn create_stream(
            &self,
            priority: StreamPriority,
        ) -> hal_api::error::Result<Arc<dyn Stream>> {
            self.inner.create_stream(priority)
        }
        fn default_stream(&self) -> &Arc<dyn Stream> {
            self.inner.default_stream()
        }
        fn graph_capture(&self) -> Option<&dyn GraphCapture> {
            self.inner.graph_capture()
        }
        fn virtual_memory(&self) -> Option<&dyn VirtualMemory> {
            Some(&self.vm)
        }
        fn ipc_memory(&self) -> Option<&dyn IpcMemory> {
            self.inner.ipc_memory()
        }
        fn root_partition(&self) -> Option<&dyn ComputePartition> {
            self.inner.root_partition()
        }
        fn kernels(&self) -> &dyn Kernels {
            self.inner.kernels()
        }
        fn comm_provider(&self) -> Option<&dyn hal_api::ops::collective::CommProvider> {
            self.inner.comm_provider()
        }
        fn as_any(&self) -> &dyn Any {
            self
        }
    }

    fn fault_cache(
        active: usize,
        snapshots: usize,
        append_pages: usize,
    ) -> (KvContext, Arc<FaultControl>, Arc<dyn DeviceContext>) {
        crate::register();
        let backend = hal_api::Registry::global().select_best().unwrap();
        let inner = backend.open(backend.devices().unwrap()[0]).unwrap();
        let control = Arc::new(FaultControl::default());
        let ctx: Arc<dyn DeviceContext> = Arc::new(FaultContext {
            inner: inner.clone(),
            vm: FaultVm {
                inner,
                control: control.clone(),
            },
        });
        let part = PartSpec {
            shape: vec![ctx.virtual_memory().unwrap().granularity() / DType::F32.size_bytes()],
            dtype: DType::F32,
        };
        let specs: Vec<Arc<dyn CacheSpec>> = vec![
            Arc::new(AppendCacheSpec::new(
                1,
                16,
                1,
                vec![part.clone(), part.clone()],
            )),
            Arc::new(RollingCacheSpec::new(1, 1, 1, vec![part.clone(), part], 16)),
        ];
        let limits = vec![append_pages, active + snapshots];
        let pools = specs
            .into_iter()
            .zip(&limits)
            .map(|(spec, &pages)| {
                let bytes = build_layout(
                    spec.layout(),
                    spec.layers(),
                    spec.parts(),
                    spec.units_per_page(),
                    1,
                )
                .page_bytes();
                let vmm = VmmManager::new(ctx.clone(), pages * bytes, 1).unwrap();
                KvCachePool::new(spec, vmm, ctx.default_stream().clone()).unwrap()
            })
            .collect();
        (
            KvContext::new(KvCacheManager::new(pools), limits, active, snapshots),
            control,
            ctx,
        )
    }

    fn fill_state(cache: &KvContext, ctx: &dyn DeviceContext, key: u64, byte: u8) {
        let pool = &cache.manager.pools()[1];
        let page = cache.table(key).unwrap().pages(1)[0];
        for range in pool.layout().slices(page) {
            ctx.default_stream()
                .memset_d8(
                    DevicePtr {
                        base: pool.base() as u64,
                        byte_offset: range.start,
                    },
                    byte,
                    range.len(),
                )
                .unwrap();
        }
        ctx.default_stream().synchronize().unwrap();
    }

    fn read_state(cache: &KvContext, ctx: &dyn DeviceContext, key: u64) -> Vec<u8> {
        let pool = &cache.manager.pools()[1];
        let page = cache.table(key).unwrap().pages(1)[0];
        let pin = ctx
            .allocator()
            .allocate(pool.page_bytes(), 64, MemoryKind::HostPinned)
            .unwrap();
        let mut offset = 0;
        for range in pool.layout().slices(page) {
            let dst = DevicePtr {
                byte_offset: pin.ptr.byte_offset + offset,
                ..pin.ptr
            };
            let src = DevicePtr {
                base: pool.base() as u64,
                byte_offset: range.start,
            };
            ctx.default_stream()
                .copy_d2h(dst, src, range.len())
                .unwrap();
            offset += range.len();
        }
        ctx.default_stream().synchronize().unwrap();
        // SAFETY: pin is host-addressable, holds every copied byte, and the
        // stream completed above. It is freed only after copying into the Vec.
        let bytes = unsafe {
            std::slice::from_raw_parts(
                (pin.ptr.base as usize + pin.ptr.byte_offset) as *const u8,
                offset,
            )
            .to_vec()
        };
        unsafe {
            ctx.allocator().deallocate(pin).unwrap();
        }
        bytes
    }

    #[test]
    fn disabled_cache_reclaims_partial_backing_and_bounds_repeated_oom() {
        let (cache, faults, _ctx) = fault_cache(1, 2, 4);
        let mut cache = cache.with_prefix_caching(false);
        faults.fail_state_maps(usize::MAX);
        assert_eq!(
            cache.allocate(1, None, 16).unwrap(),
            AllocateOutcome::NoCapacity
        );
        assert_eq!(
            faults.failed_maps.load(Ordering::SeqCst),
            2,
            "repeated partial progress must not make retries unbounded"
        );
        assert!(
            faults.freed_blocks.load(Ordering::SeqCst) > 2,
            "the first retry reclaimed real unused Append backing"
        );
        assert!(cache.table(1).is_none());
        assert!(cache.manager.pools().iter().all(|p| p.allocated() == 0));
        assert!(!cache.poisoned());
        faults.fail_state_maps(0);
        assert_eq!(cache.allocate(1, None, 16).unwrap(), AllocateOutcome::Ready);
        cache.prepare(&[(1, 0..16)]).unwrap();
        cache.release(1).unwrap();
    }

    #[test]
    fn prefix_restore_oom_evicts_other_leaves_and_preserves_its_state_source() {
        let (mut cache, faults, ctx) = fault_cache(1, 2, 4);
        let tokens: Vec<_> = (0..16).collect();
        assert_eq!(cache.allocate(1, None, 16).unwrap(), AllocateOutcome::Ready);
        fill_state(&cache, &*ctx, 1, 0x5a);
        cache.cache_computed(1, NS, &tokens, 16).unwrap();
        cache.release(1).unwrap();
        assert_eq!(cache.allocate(9, None, 16).unwrap(), AllocateOutcome::Ready);
        fill_state(&cache, &*ctx, 9, 0xa5);
        cache.cache_computed(9, "other-model", &tokens, 16).unwrap();
        cache.release(9).unwrap();
        cache.manager.reclaim(usize::MAX).unwrap();
        let hit = cache.lookup(2, NS, &tokens, 16);
        assert_eq!(hit.tokens, 16);
        faults.fail_state_maps(usize::MAX);
        assert_eq!(
            cache.allocate(2, Some(hit), 16).unwrap(),
            AllocateOutcome::NoCapacity
        );
        assert_eq!(faults.failed_maps.load(Ordering::SeqCst), 2);
        assert_eq!(
            cache.lookup(3, "other-model", &tokens, 16).tokens,
            0,
            "the unrelated leaf was evicted"
        );
        let hit = cache.lookup(2, NS, &tokens, 16);
        assert_eq!(
            hit.tokens, 16,
            "the required restore source remains indexed"
        );
        faults.fail_state_maps(0);
        assert_eq!(
            cache.allocate(2, Some(hit), 16).unwrap(),
            AllocateOutcome::Ready
        );
        assert!(
            read_state(&cache, &*ctx, 2)
                .iter()
                .all(|&byte| byte == 0x5a),
            "restored data comes from the protected snapshot"
        );
        cache.release(2).unwrap();
    }

    #[test]
    fn disabled_poisoned_cache_drop_keeps_physical_backing() {
        let (cache, faults, _ctx) = fault_cache(1, 1, 4);
        let mut cache = cache.with_prefix_caching(false);
        assert_eq!(cache.allocate(1, None, 16).unwrap(), AllocateOutcome::Ready);
        let before = faults.freed_blocks.load(Ordering::SeqCst);
        cache.poison();
        drop(cache);
        assert_eq!(faults.freed_blocks.load(Ordering::SeqCst), before,
            "unknown device completion must not release backing, even with the prefix index disabled");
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
        assert_eq!(cache.constraints().state_checkpoint_alignment, Some(48));
        let tokens: Vec<_> = (0..96).collect();
        for end in [16, 32, 48, 64, 80] {
            commit(&mut cache, 1, &tokens, end);
        }
        assert_eq!(cache.manager.pools()[1].allocated(), 2); // the active state and the one at 48
        cache.release(1).unwrap();
        assert_eq!(cache.lookup(2, NS, &tokens, 95).tokens, 48);
    }

    #[test]
    fn shared_prefix_hints_follow_state_interval_without_coarsening_radix_edges() {
        let mut cache = cache(2, 4, 256).with_state_interval(512);
        let constraints = cache.constraints();
        assert_eq!(constraints.prefill_chunk_alignment, 16);
        assert_eq!(constraints.state_checkpoint_alignment, Some(512));

        let original: Vec<u32> = (0..1536).collect();
        commit(&mut cache, 1, &original, 1536);
        cache.release(1).unwrap();
        for (common, expected) in [(511, None), (513, Some(512)), (800, Some(512)), (1024, Some(1024))] {
            let mut branch = original.clone();
            branch[common] += 1;
            let hit = cache.lookup(2, NS, &branch, branch.len() - 1);
            assert_eq!((hit.tokens, hit.checkpoint_hint), (0, expected));
            let matched = cache.prefixes.find_prefix(&cache.manager, NS, &branch, branch.len() - 1);
            assert_eq!(matched.matched_tokens(), common / 16 * 16);
        }

        // A checkpoint inserted inside an existing edge becomes usable on the next lookup.
        commit(&mut cache, 2, &original, 512);
        cache.release(2).unwrap();
        let hit = cache.lookup(3, NS, &original, 800);
        assert_eq!((hit.tokens, hit.checkpoint_hint), (512, None));
        let hit = cache.lookup(3, NS, &original, 1025);
        assert_eq!((hit.tokens, hit.checkpoint_hint), (512, Some(1024)));
    }

    #[test]
    fn zero_snapshot_slots_disable_hints_but_preserve_append_matching() {
        let mut cache = cache(1, 0, 64).with_state_interval(512);
        let tokens: Vec<u32> = (0..800).collect();
        commit(&mut cache, 1, &tokens, 800);
        cache.release(1).unwrap();
        assert_eq!(cache.constraints().state_checkpoint_alignment, None);
        let hit = cache.lookup(2, NS, &tokens, 799);
        assert_eq!((hit.tokens, hit.checkpoint_hint), (0, None));
        assert_eq!(cache.prefixes.find_prefix(&cache.manager, NS, &tokens, 799).matched_tokens(), 784);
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
