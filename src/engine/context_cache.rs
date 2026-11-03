//! [`KvContextCache`]: the scheduler's [`ContextCacheManager`] over the
//! engine's [`KvCacheManager`] — one page table per request, no prefix
//! sharing yet (every lookup misses, `cache_computed` records nothing).
//!
//! The tables live in [`KvState`], shared with the worker, which reads them
//! to run a step. The scheduler drives both on one thread, one call at a
//! time, so a `RefCell` is enough.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use crate::kv_cache::{KvCacheManager, KvPageTable};
use crate::scheduler::cache::{AllocateOutcome, CacheConstraints, CacheView, ContextCacheManager, PrefixHit};
use crate::scheduler::types::{InterfaceResult, RequestId, TokenContext};
use crate::scheduler::worker::ExecutionBatch;

/// The cache state the context cache and the worker share.
pub(crate) struct KvState {
    pub manager: KvCacheManager,
    /// Pages each pool may hand out: the configured size, at most its capacity.
    pub page_limits: Vec<usize>,
    /// Each request's page table. The scheduler owns how much of it is
    /// computed; the table covers up to the end of its last allocation.
    pub entries: HashMap<RequestId, KvPageTable>,
}

pub(crate) type SharedKv = Rc<RefCell<KvState>>;

pub(crate) struct KvContextCache {
    state: SharedKv,
    alignment: usize,
}

impl KvContextCache {
    pub fn new(state: SharedKv) -> Self {
        let alignment = state.borrow().manager.segment_alignment().max(1);
        Self { state, alignment }
    }
}

impl KvState {
    /// Returns `id`'s pages to the pools, if it holds any.
    fn drop_entry(&mut self, id: RequestId) {
        if let Some(mut table) = self.entries.remove(&id) {
            self.manager.release_tokens_page(&mut table);
        }
    }

    /// Whether growing `id`'s table to `end` fits the pools, given the pages
    /// it already holds.
    fn check_capacity(&self, id: RequestId, end: usize) -> AllocateOutcome {
        let held = self.entries.get(&id);
        for (i, pool) in self.manager.pools().iter().enumerate() {
            let limit = self.page_limits[i].min(pool.capacity());
            let want = pool.pages_for(end);
            if want > limit {
                return AllocateOutcome::Unsatisfiable;
            }
            let need = want.saturating_sub(held.map_or(0, |t| t.pages(i).len()));
            if need > limit.saturating_sub(pool.allocated()) {
                return AllocateOutcome::NoCapacity;
            }
        }
        AllocateOutcome::Ready
    }
}

impl ContextCacheManager for KvContextCache {
    fn constraints(&self) -> CacheConstraints {
        CacheConstraints { prefill_chunk_alignment: self.alignment }
    }

    fn lookup(&mut self, _id: RequestId, _ctx: TokenContext<'_>, _max: usize) -> PrefixHit {
        PrefixHit { tokens: 0, handle: Box::new(()) }
    }

    fn allocate(&mut self, id: RequestId, hit: Option<PrefixHit>, end: usize) -> InterfaceResult<AllocateOutcome> {
        let mut s = self.state.borrow_mut();
        let s = &mut *s;
        match (s.entries.contains_key(&id), &hit) {
            (true, Some(_)) => return Err(format!("{id:?}: prefix hit for a request with a table").into()),
            (_, Some(h)) if h.tokens != 0 => return Err(format!("{id:?}: foreign prefix hit").into()),
            _ => {}
        }
        let outcome = s.check_capacity(id, end);
        if outcome != AllocateOutcome::Ready {
            return Ok(outcome);
        }
        let fresh = !s.entries.contains_key(&id);
        let table = s.entries.entry(id).or_insert_with(|| s.manager.new_page_table());
        let grow = end.saturating_sub(table.tokens());
        if let Err(e) = s.manager.allocate_tokens_page(table, grow) {
            // Checked above, so only the backend refusing physical lands here.
            // A failed allocation leaves the table's tokens unchanged; a fresh
            // table goes back so no pages are left behind.
            if fresh {
                s.drop_entry(id);
            }
            tracing::warn!(?id, error = %e, "kv allocation failed");
            return Ok(AllocateOutcome::NoCapacity);
        }
        Ok(AllocateOutcome::Ready)
    }

    fn prepare(&mut self, batch: &ExecutionBatch<'_>) -> InterfaceResult<CacheView> {
        let s = self.state.borrow();
        for item in &batch.items {
            // The runner takes a step's tokens as the table's trailing ones.
            let held = s.entries.get(&item.request_id).map_or(0, |t| t.tokens());
            if held != item.token_range.end {
                return Err(format!("{:?}: table holds {held} tokens, step ends at {}", item.request_id, item.token_range.end).into());
            }
        }
        Ok(Box::new(()))
    }

    fn cache_computed(&mut self, _id: RequestId, _ctx: TokenContext<'_>, _computed: usize) -> InterfaceResult<()> {
        Ok(())
    }

    fn release(&mut self, id: RequestId) -> InterfaceResult<()> {
        self.state.borrow_mut().drop_entry(id);
        Ok(())
    }
}
