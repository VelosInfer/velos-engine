//! Scheduler cache adapter: request page tables, joint prefix restore, and
//! completed-step Append dedup / block-aligned state checkpoints.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use hal_api::error::KernelError;

use crate::kv_cache::{Family, KvCacheManager, KvPageTable, PrefixCache, PrefixMatch};
use crate::scheduler::cache::{AllocateOutcome, CacheConstraints, CacheView, ContextCacheManager, PrefixHit};
use crate::scheduler::types::{InterfaceResult, RequestId, TokenContext};
use crate::scheduler::worker::ExecutionBatch;

/// Cache and worker run serially on the engine thread. Only the scheduler
/// knows which allocated tokens have actually completed execution.
pub(crate) struct KvState {
    pub manager: KvCacheManager,
    pub page_limits: Vec<usize>,
    pub entries: HashMap<RequestId, KvPageTable>,
    /// Device completion could not be established; retain all storage.
    pub poisoned: bool,
}

pub(crate) type SharedKv = Rc<RefCell<KvState>>;

pub(crate) struct KvContextCache {
    state: SharedKv,
    prefixes: PrefixCache,
    alignment: usize,
    has_state: bool,
    max_active_requests: usize,
    max_snapshot_slots: usize,
}

impl KvState {
    fn drop_entry(&mut self, id: RequestId) {
        if self.poisoned {
            return;
        }
        if let Some(mut table) = self.entries.remove(&id) {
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
}

impl KvContextCache {
    pub fn new(state: SharedKv, max_active_requests: usize, max_snapshot_slots: usize) -> Self {
        let s = state.borrow();
        let alignment = s.manager.segment_alignment().max(1);
        let has_state = s.manager.pools().iter().any(|p| p.spec().family() == Family::Rolling);
        drop(s);
        Self { state, prefixes: PrefixCache::new(alignment), alignment, has_state, max_active_requests, max_snapshot_slots }
    }

    fn evict_one(&mut self, s: &mut KvState, protected: Option<&PrefixMatch>) -> usize {
        match protected {
            Some(hit) => self.prefixes.evict_lru_leaves_excluding(&mut s.manager, 1, hit),
            None => self.prefixes.evict_lru_leaves(&mut s.manager, 1),
        }
    }

    fn make_room(&mut self, s: &mut KvState, additional: &[usize], protected: Option<&PrefixMatch>) -> bool {
        while !s.fits(additional) {
            if self.evict_one(s, protected) == 0 {
                return false;
            }
        }
        true
    }

    /// Physical pressure is separate from page-id capacity. Every retry must
    /// reclaim backing or retire a node; callers also bound the retry count.
    fn recover_physical(&mut self, s: &mut KvState, protected: Option<&PrefixMatch>, evict: bool) -> InterfaceResult<bool> {
        let mut reclaimed = s.manager.reclaim(usize::MAX)?;
        if reclaimed > 0 && !evict {
            return Ok(true);
        }
        let evicted = self.evict_one(s, protected);
        if evicted > 0 {
            reclaimed = reclaimed.saturating_add(s.manager.reclaim(usize::MAX)?);
        }
        Ok(reclaimed > 0 || evicted > 0)
    }

    fn restore(
        &mut self,
        s: &mut KvState,
        hit: &PrefixMatch,
    ) -> InterfaceResult<Option<KvPageTable>> {
        // Append references already count in allocated(); Rolling adopts a
        // private copy. Protect the source until copying has finished.
        let additional: Vec<_> = s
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
        if !self.make_room(s, &additional, Some(hit)) {
            return Ok(None);
        }
        let attempts = self.prefixes.num_nodes() + 2;
        for attempt in 0..attempts {
            match self.prefixes.restore_from_match(&mut s.manager, hit) {
                Ok(Some(table)) => return Ok(Some(table)),
                Ok(None) => return Err("prefix match became stale before adoption".into()),
                Err(KernelError::OutOfMemory { .. }) => {
                    if attempt + 1 == attempts || !self.recover_physical(s, Some(hit), attempt > 0)? {
                        return Ok(None);
                    }
                }
                Err(e) => {
                    s.poisoned |= matches!(e, KernelError::DeviceLost { .. });
                    return Err(e.into());
                }
            }
        }
        unreachable!()
    }

    fn grow(
        &mut self,
        s: &mut KvState,
        table: &mut KvPageTable,
        end: usize,
    ) -> InterfaceResult<AllocateOutcome> {
        if end < table.tokens() {
            return Err("cache allocation cannot move a table backwards".into());
        }
        let additional: Vec<_> = s
            .manager
            .pools()
            .iter()
            .enumerate()
            .map(|(i, p)| p.pages_for(end).saturating_sub(table.pages(i).len()))
            .collect();
        if !self.make_room(s, &additional, None) {
            return Ok(AllocateOutcome::NoCapacity);
        }
        let attempts = self.prefixes.num_nodes() + 2;
        for attempt in 0..attempts {
            match s.manager.allocate_tokens_page(table, end - table.tokens()) {
                Ok(()) => return Ok(AllocateOutcome::Ready),
                Err(KernelError::OutOfMemory { .. }) => {
                    if attempt + 1 == attempts || !self.recover_physical(s, None, attempt > 0)? {
                        return Ok(AllocateOutcome::NoCapacity);
                    }
                }
                Err(e) => {
                    s.poisoned |= matches!(e, KernelError::DeviceLost { .. });
                    return Err(e.into());
                }
            }
        }
        unreachable!()
    }

    /// Rolling pages are private: pool occupancy minus active tables is the
    /// actual snapshot occupancy. `table` is temporarily outside entries.
    fn snapshot_fits(&self, s: &KvState, table: &KvPageTable) -> bool {
        s.manager.pools().iter().enumerate().all(|(i, pool)| {
            if pool.spec().family() != Family::Rolling {
                return true;
            }
            let active = table.pages(i).len() + s.entries.values().map(|t| t.pages(i).len()).sum::<usize>();
            let snapshots = pool.allocated().saturating_sub(active);
            let need = pool.pages_for(table.tokens());
            need <= self.max_snapshot_slots.saturating_sub(snapshots)
                && need <= s.page_limits[i].min(pool.capacity()).saturating_sub(pool.allocated())
        })
    }

    fn save_computed(&mut self, s: &mut KvState, table: &mut KvPageTable, ctx: TokenContext<'_>) -> InterfaceResult<()> {
        let namespace = &ctx.namespace.0;
        // Dedup is unconditional, including when no state snapshot can fit.
        // It may also release duplicate pages before a state-copy allocation.
        self.prefixes.save_tokens_with_snapshots(&mut s.manager, namespace, ctx.token_ids, table, false)?;
        if !self.has_state || self.max_snapshot_slots == 0 || table.tokens() == 0 || table.tokens() % self.alignment != 0 {
            return Ok(());
        }
        let hit = self.prefixes.find_prefix(&s.manager, namespace, ctx.token_ids, table.tokens());
        if hit.reuse_tokens() == table.tokens() {
            return Ok(()); // This exact frontier already has all state snapshots.
        }
        while !self.snapshot_fits(s, table) {
            if self.evict_one(s, None) == 0 {
                tracing::debug!(computed = table.tokens(), "state checkpoint skipped: capacity");
                return Ok(());
            }
        }
        match self.prefixes.save_tokens_with_snapshots(&mut s.manager, namespace, ctx.token_ids, table, true) {
            Ok(()) => Ok(()),
            Err(KernelError::OutOfMemory { .. }) => {
                // Optional state capture must not undo successful execution or
                // prevent Append publication after any partial tree update.
                tracing::debug!(computed = table.tokens(), "state checkpoint skipped: physical memory");
                s.manager.reclaim(usize::MAX)?;
                self.prefixes.save_tokens_with_snapshots(&mut s.manager, namespace, ctx.token_ids, table, false)?;
                Ok(())
            }
            Err(e) => Err(e.into()),
        }
    }
}

impl ContextCacheManager for KvContextCache {
    fn constraints(&self) -> CacheConstraints {
        CacheConstraints {
            prefill_chunk_alignment: self.alignment,
            state_checkpoint_alignment: (self.has_state && self.max_snapshot_slots > 0).then_some(self.alignment),
        }
    }

    fn lookup(&mut self, _id: RequestId, ctx: TokenContext<'_>, max: usize) -> PrefixHit {
        let s = self.state.borrow();
        let matched = self.prefixes.find_prefix(&s.manager, &ctx.namespace.0, ctx.token_ids, max);
        let tokens = matched.reuse_tokens();
        let checkpoint_hint =
            (self.has_state && self.max_snapshot_slots > 0 && matched.matched_tokens() > tokens).then_some(matched.matched_tokens());
        tracing::debug!(matched = matched.matched_tokens(), reused = tokens, "kv prefix lookup");
        PrefixHit { tokens, checkpoint_hint, handle: Box::new(matched) }
    }

    fn allocate(
        &mut self,
        id: RequestId,
        hit: Option<PrefixHit>,
        end: usize,
    ) -> InterfaceResult<AllocateOutcome> {
        let shared = self.state.clone();
        let mut s = shared.borrow_mut();
        if s.poisoned {
            return Err("cannot allocate KV after device completion failed".into());
        }
        if s.manager
            .pools()
            .iter()
            .enumerate()
            .any(|(i, p)| p.pages_for(end) > s.page_limits[i].min(p.capacity()))
        {
            return Ok(AllocateOutcome::Unsatisfiable);
        }
        if s.entries.contains_key(&id) {
            if hit.is_some() {
                return Err(format!("{id:?}: prefix hit for a request with a table").into());
            }
            let mut table = s.entries.remove(&id).expect("checked above");
            let result = self.grow(&mut s, &mut table, end);
            s.entries.insert(id, table);
            return result;
        }
        if s.entries.len() >= self.max_active_requests {
            return Ok(AllocateOutcome::NoCapacity);
        }
        let mut table = if let Some(hit) = hit {
            let matched = hit.handle.downcast::<PrefixMatch>().map_err(|_| "foreign prefix hit")?;
            if matched.reuse_tokens() != hit.tokens || hit.tokens > end {
                return Err("prefix hit does not match the planned range".into());
            }
            let Some(table) = self.restore(&mut s, &matched)? else {
                return Ok(AllocateOutcome::NoCapacity);
            };
            table
        } else {
            s.manager.new_page_table()
        };
        let result = self.grow(&mut s, &mut table, end);
        if matches!(result, Ok(AllocateOutcome::Ready)) {
            s.entries.insert(id, table);
        } else {
            s.manager.release_tokens_page(&mut table);
        }
        result
    }

    fn prepare(&mut self, batch: &ExecutionBatch<'_>) -> InterfaceResult<CacheView> {
        let s = self.state.borrow();
        for item in &batch.items {
            let table = s.entries.get(&item.request_id).ok_or_else(|| format!("{:?}: missing cache table", item.request_id))?;
            if table.tokens() != item.token_range.end {
                return Err(
                    format!("{:?}: table holds {} tokens, step ends at {}", item.request_id, table.tokens(), item.token_range.end).into()
                );
            }
            for (i, pool) in s.manager.pools().iter().enumerate() {
                if table.pages(i).len() < pool.pages_for(item.token_range.end) {
                    return Err(format!("{:?}: incomplete page table for pool {i}", item.request_id).into());
                }
            }
        }
        Ok(Box::new(()))
    }

    fn cache_computed(
        &mut self,
        id: RequestId,
        ctx: TokenContext<'_>,
        computed: usize,
    ) -> InterfaceResult<()> {
        let shared = self.state.clone();
        let mut s = shared.borrow_mut();
        let mut table = s
            .entries
            .remove(&id)
            .ok_or_else(|| format!("{id:?}: missing computed cache table"))?;
        let before: usize = s
            .manager
            .pools()
            .iter()
            .filter(|p| p.spec().family() == Family::Append)
            .map(|p| p.allocated())
            .sum();
        let result = if computed != table.tokens() || computed > ctx.token_ids.len() {
            Err(format!("{id:?}: computed {computed}, allocated {}, known {}", table.tokens(), ctx.token_ids.len()).into())
        } else {
            self.save_computed(&mut s, &mut table, ctx)
        };
        if result.as_ref().err().is_some_and(|e| {
            matches!(
                e.downcast_ref::<KernelError>(),
                Some(KernelError::DeviceLost { .. })
            )
        }) {
            s.poisoned = true;
        }
        s.entries.insert(id, table);
        let after: usize = s
            .manager
            .pools()
            .iter()
            .filter(|p| p.spec().family() == Family::Append)
            .map(|p| p.allocated())
            .sum();
        tracing::debug!(
            ?id,
            computed,
            append_pages_before = before,
            append_pages_after = after,
            "kv cache committed"
        );
        result
    }

    fn release(&mut self, id: RequestId) -> InterfaceResult<()> {
        self.state.borrow_mut().drop_entry(id);
        Ok(())
    }
}

impl Drop for KvContextCache {
    fn drop(&mut self) {
        if self.state.borrow().poisoned {
            // Retain the pools and their contexts, even when this adapter is
            // used without EngineCore. No storage can be reused after failure.
            std::mem::forget(self.state.clone());
            return;
        }
        let mut s = self.state.borrow_mut();
        let s = &mut *s;
        for (_, mut table) in s.entries.drain() {
            s.manager.release_tokens_page(&mut table);
        }
        self.prefixes.release_all(&mut s.manager);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kv_cache::{AppendCacheSpec, CacheSpec, KvCachePool, PartSpec, RollingCacheSpec, VmmManager, build_layout};
    use crate::scheduler::types::CacheNamespace;
    use hal_api::dtype::DType;
    use std::sync::Arc;

    fn cache(active: usize, snapshots: usize, append_pages: usize) -> (KvContextCache, SharedKv) {
        crate::register();
        let backend = hal_api::Registry::global().select_best().unwrap();
        let ctx = backend.open(backend.devices().unwrap()[0]).unwrap();
        let part = PartSpec { shape: vec![1, 8], dtype: DType::F32 };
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
                let bytes = build_layout(spec.layout(), spec.layers(), spec.parts(), spec.units_per_page(), 1).page_bytes();
                let vmm = VmmManager::new(ctx.clone(), pages * bytes, 1).unwrap();
                KvCachePool::new(spec, vmm, ctx.default_stream().clone()).unwrap()
            })
            .collect();
        let state = Rc::new(RefCell::new(KvState {
            manager: KvCacheManager::new(pools),
            page_limits: limits,
            entries: HashMap::new(),
            poisoned: false,
        }));
        (KvContextCache::new(state.clone(), active, snapshots), state)
    }

    fn context<'a>(ns: &'a CacheNamespace, tokens: &'a [u32]) -> TokenContext<'a> {
        TokenContext { namespace: ns, prompt_len: tokens.len(), token_ids: tokens }
    }

    fn commit(cache: &mut KvContextCache, id: u64, ns: &CacheNamespace, tokens: &[u32], end: usize) {
        assert_eq!(cache.allocate(RequestId(id), None, end).unwrap(), AllocateOutcome::Ready);
        cache.cache_computed(RequestId(id), context(ns, tokens), end).unwrap();
    }

    #[test]
    fn fallback_recompute_dedups_past_the_match_without_forging_a_state_checkpoint() {
        let (mut cache, state) = cache(2, 4, 16);
        let ns = CacheNamespace("model".into());
        let tokens: Vec<_> = (0..80).collect();
        commit(&mut cache, 1, &ns, &tokens, 32);
        commit(&mut cache, 1, &ns, &tokens, 56);
        let original = state.borrow().entries[&RequestId(1)].pages(0)[..3].to_vec();
        cache.release(RequestId(1)).unwrap();
        let hit = cache.lookup(RequestId(2), context(&ns, &tokens), 79);
        assert_eq!((hit.tokens, hit.checkpoint_hint), (32, Some(48)));
        assert_eq!(cache.allocate(RequestId(2), Some(hit), 71).unwrap(), AllocateOutcome::Ready);
        let private = state.borrow().entries[&RequestId(2)].pages(0).to_vec();
        assert_ne!(private[2], original[2]);
        assert_eq!(state.borrow().manager.pools()[0].allocated(), 6);
        cache.cache_computed(RequestId(2), context(&ns, &tokens), 71).unwrap();
        {
            let s = state.borrow();
            assert_eq!(&s.entries[&RequestId(2)].pages(0)[..3], &original);
            assert_eq!(s.entries[&RequestId(2)].pages(0)[4], private[4]); // partial tail stays private
            assert_eq!(s.manager.pools()[0].allocated(), 5);
        }
        let hit = cache.lookup(RequestId(3), context(&ns, &tokens), 79);
        assert_eq!(hit.tokens, 32); // no state@48 or @64 was manufactured at 71
        cache.release(RequestId(2)).unwrap();
        assert_eq!(cache.allocate(RequestId(3), Some(hit), 48).unwrap(), AllocateOutcome::Ready);
        cache.cache_computed(RequestId(3), context(&ns, &tokens), 48).unwrap();
        cache.release(RequestId(3)).unwrap();
        assert_eq!(cache.lookup(RequestId(4), context(&ns, &tokens), 48).tokens, 48);
        let other = CacheNamespace("other-model".into());
        assert_eq!(cache.lookup(RequestId(5), context(&other, &tokens), 79).tokens, 0);
    }

    #[test]
    fn disabled_snapshots_still_dedup_and_extra_state_slots_do_not_raise_active_limit() {
        let (mut cache, state) = cache(2, 0, 8);
        let ns = CacheNamespace("model".into());
        let tokens: Vec<_> = (0..64).collect();
        commit(&mut cache, 1, &ns, &tokens, 32);
        let hit = cache.lookup(RequestId(2), context(&ns, &tokens), 63);
        assert_eq!((hit.tokens, hit.checkpoint_hint), (0, None));
        assert_eq!(cache.allocate(RequestId(2), Some(hit), 32).unwrap(), AllocateOutcome::Ready);
        assert_eq!(state.borrow().manager.pools()[0].allocated(), 4);
        cache.cache_computed(RequestId(2), context(&ns, &tokens), 32).unwrap();
        assert_eq!(state.borrow().manager.pools()[0].allocated(), 2);
        assert_eq!(state.borrow().manager.pools()[1].allocated(), 2);
        drop(cache);
        assert!(state.borrow().manager.pools().iter().all(|p| p.allocated() == 0));

        let (mut cache, state) = self::cache(1, 4, 8);
        commit(&mut cache, 1, &ns, &tokens, 32);
        assert_eq!(cache.allocate(RequestId(2), None, 16).unwrap(), AllocateOutcome::NoCapacity);
        assert_eq!(state.borrow().entries.len(), 1);
    }

    #[test]
    fn eviction_uses_real_occupancy_and_respects_snapshot_budget() {
        let (mut cache, state) = cache(1, 1, 4);
        let ns = CacheNamespace("model".into());
        let tokens: Vec<_> = (0..64).collect();
        commit(&mut cache, 1, &ns, &tokens, 16);
        commit(&mut cache, 1, &ns, &tokens, 32);
        commit(&mut cache, 1, &ns, &tokens, 48);
        assert_eq!(state.borrow().manager.pools()[1].allocated(), 2); // one active + one snapshot
        cache.release(RequestId(1)).unwrap();
        assert_eq!(cache.lookup(RequestId(2), context(&ns, &tokens), 63).tokens, 48);
        // An unrelated request can use all four pages after old cache eviction.
        assert_eq!(cache.allocate(RequestId(2), None, 64).unwrap(), AllocateOutcome::Ready);
        assert_eq!(state.borrow().manager.pools()[0].allocated(), 4);
        assert_eq!(cache.allocate(RequestId(2), None, 80).unwrap(), AllocateOutcome::Unsatisfiable);
        assert_eq!(state.borrow().entries[&RequestId(2)].tokens(), 64);
        cache.release(RequestId(2)).unwrap();
        cache.release(RequestId(2)).unwrap();
        assert!(state.borrow().manager.pools().iter().all(|p| p.allocated() == 0));
    }

    #[test]
    fn incomplete_execution_is_never_published() {
        let (mut cache, state) = cache(1, 2, 8);
        let ns = CacheNamespace("model".into());
        let tokens: Vec<_> = (0..64).collect();
        assert_eq!(cache.allocate(RequestId(1), None, 48).unwrap(), AllocateOutcome::Ready);
        assert!(cache.cache_computed(RequestId(1), context(&ns, &tokens), 32).is_err());
        assert_eq!(cache.prefixes.num_nodes(), 0);
        assert_eq!(state.borrow().entries[&RequestId(1)].tokens(), 48);
    }
}
