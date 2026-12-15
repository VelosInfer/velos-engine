//! KvCacheManager — the type table and the per-sequence cache states
//! (`docs/kv-cache-design.md` step 4).

#![allow(dead_code)]

use std::ops::Range;
use std::sync::Arc;

use hal_api::error::{KernelError, Result};
use hal_api::stream::Stream;

use super::cache_spec::{CacheSlot, CacheSpec, Family, Page, PoolId};
use super::kv_cache_pool::{CachePartAddress, KvCachePool, PageState};

/// One sequence's cache state — its (sequence × type) progress, in two
/// truths:
///
/// - **logical** — [`tokens`](Self::tokens): allocated token coverage. The
///   scheduler separately tracks how much has actually been computed. It is
///   not derivable from the pages because a rolling account saturates;
/// - **materialised** — the owned pages per type, in FILL order.
///
/// **Family-blind by construction** — one shape serves both families; only
/// the interpretation of a position differs:
/// - **Append**: page `i` holds tokens `[i·page_tokens, (i+1)·page_tokens)`
///   — token order;
/// - **Rolling**: slots fill in order; once the account is full (the ring
///   spans `C = len × page_tokens` slots, `len = ceil(ratio / page_tokens)`),
///   token `t` lives at slot `t % C` — the write cursor is DERIVED at
///   index-build time (`tokens % C`), never stored.
pub struct KvPageTable {
    /// The sequence's allocated token end. Advances only
    /// on a fully successful `allocate_tokens_page` — all-or-nothing, so a failed one
    /// can be retried as-is.
    tokens: usize,
    /// Owned pages per type (one Vec per pool, fill order).
    owned: Vec<Vec<Page>>,
    specs: Arc<[Arc<dyn CacheSpec>]>,
}

impl KvPageTable {
    /// A read-only address snapshot for an in-flight step. The original table
    /// remains the sole owner of its pages and stays allocated until completion.
    pub(crate) fn snapshot(&self) -> Self {
        Self { tokens: self.tokens, owned: self.owned.clone(), specs: self.specs.clone() }
    }
    /// A table that claims `tokens` and owns no pages, for doubles of the cache.
    #[cfg(test)]
    pub(crate) fn detached(tokens: usize) -> Self {
        Self { tokens, owned: Vec::new(), specs: Arc::default() }
    }

    /// Allocated token coverage; callers may publish it as a cached prefix only
    /// after execution completes. Also determines the rolling write cursor.
    pub fn tokens(&self) -> usize {
        self.tokens
    }

    /// Number of pool accounts in this table.
    pub(crate) fn pool_count(&self) -> usize {
        self.owned.len()
    }

    /// Resolve an allocated token's write location using this pool's packing or ring.
    pub fn token_slot(&self, pool: PoolId, position: usize) -> Result<CacheSlot> {
        let invalid = || KernelError::InvalidArgument {
            op: "KvPageTable::token_slot",
            detail: format!("pool {} has no slot for position {position} ({} tokens reserved)", pool.0, self.tokens),
        };
        if position >= self.tokens {
            return Err(invalid());
        }
        let spec = self.specs.get(pool.0).ok_or_else(invalid)?;
        let (logical_page, slot) = spec.token_location(position);
        let page = *self.owned[pool.0].get(logical_page).ok_or_else(invalid)?;
        let slot = u32::try_from(slot).map_err(|_| invalid())?;
        Ok(CacheSlot { page, slot })
    }

    /// The pages owned in pool `pool`, in fill order — what index building
    /// reads (Append: page `t / page_tokens`; Rolling: ring slot `t % C`).
    pub fn pages(&self, pool: usize) -> &[Page] {
        &self.owned[pool]
    }
}

/// The model's KV cache: the type table IS the pool list — one
/// [`KvCachePool`] per cache type, each owning its `VmmManager` (all against the
/// same device context's VMM — that sharing is the cross-type physical
/// interchange). The manager holds the per-sequence states and (future)
/// prefix-cache state; it knows no type and no family — see [`KvPageTable`]
/// for why the state needs neither.
pub struct KvCacheManager {
    pools: Vec<KvCachePool>,
    /// All request tables on this rank share the pools' immutable addressing rules.
    specs: Arc<[Arc<dyn CacheSpec>]>,
}

impl KvCacheManager {
    /// Assembles the model's type table; each pool was built with its spec
    /// and its own `VmmManager` (same device context, separate reservations).
    pub fn new(pools: Vec<KvCachePool>) -> Self {
        let specs = pools.iter().map(KvCachePool::spec).collect();
        Self { pools, specs }
    }

    /// The type table (one pool per cache type).
    pub fn pools(&self) -> &[KvCachePool] {
        &self.pools
    }

    /// Enqueues a zero fill for one privately owned page. Keep the page
    /// allocated until the stream drains, including after a partial enqueue.
    pub fn clear_page(&self, stream: &dyn Stream, pool: PoolId, page: Page) -> Result<()> {
        const OP: &str = "kv_cache.clear_page";
        let storage = self.pools.get(pool.0).ok_or_else(|| KernelError::InvalidArgument {
            op: OP, detail: format!("pool {} is outside the cache", pool.0),
        })?;
        if storage.vmm.device() != stream.device() {
            return Err(KernelError::DeviceMismatch { op: OP, expected: storage.vmm.device(), actual: stream.device() });
        }
        if !matches!(storage.state.get(page as usize), Some(PageState::Allocated { refs: 1 })) {
            return Err(KernelError::InvalidArgument {
                op: OP, detail: format!("pool {} page {page} must be allocated and privately owned", pool.0),
            });
        }
        storage.layout.clear_page(stream, storage.ptr(0), page)
    }

    /// Snapshot the ranges of a private page for deferred initialization.
    /// Its request stays in flight until all writes to these ranges have drained.
    pub(crate) fn private_page_slices(&self, pool: PoolId, page: Page) -> Result<Vec<(hal_api::tensor::DevicePtr, usize)>> {
        let storage = self.pools.get(pool.0).filter(|p| {
            matches!(p.state.get(page as usize), Some(PageState::Allocated { refs: 1 }))
        }).ok_or_else(|| KernelError::InvalidArgument {
            op: "kv_cache.private_page_slices",
            detail: format!("pool {} page {page} must be allocated and privately owned", pool.0),
        })?;
        Ok(storage.layout.slices(page).into_iter().map(|range| (storage.ptr(range.start), range.len())).collect())
    }

    #[cfg(any(test, feature = "test-stubs"))]
    pub(crate) fn page_slices(&self, pool: PoolId, page: Page) -> Vec<(hal_api::tensor::DevicePtr, usize)> {
        let pool = &self.pools[pool.0];
        pool.layout.slices(page).into_iter().map(|range| (pool.ptr(range.start), range.len())).collect()
    }

    /// Verify a model's declarations against these reservations before lending addresses.
    /// Rolling checkpoint cadence is chosen by the engine when constructing the pools.
    pub(crate) fn validate_storage(
        &self,
        device: hal_api::device::DeviceId,
        declarations: &[Arc<dyn CacheSpec>],
    ) -> Result<()> {
        let count = declarations.len();
        if count != self.pools.len() {
            return Err(KernelError::InvalidArgument {
                op: "kv_cache.validate_storage",
                detail: format!("model declares {count} pools, cache has {}", self.pools.len()),
            });
        }
        for (id, (expected, pool)) in declarations.iter().zip(&self.pools).enumerate() {
            let actual = &pool.spec;
            if pool.vmm.device() != device
                || actual.family() != expected.family()
                || actual.core() != expected.core()
            {
                return Err(KernelError::InvalidArgument {
                    op: "kv_cache.validate_storage",
                    detail: format!("pool {id} device or storage disagrees with its declaration"),
                });
            }
        }
        Ok(())
    }

    /// Returns static address facts for one part of one layer. The manager
    /// resolves the pool id, while the pool resolves its layout.
    pub fn cache_part_address(&self, pool: PoolId, layer: usize, part: usize) -> Result<CachePartAddress<'_>> {
        self.pools
            .get(pool.0)
            .ok_or_else(|| KernelError::InvalidArgument {
                op: "kv_cache.part_address",
                detail: format!("pool {} is outside the cache", pool.0),
            })?
            .part_address(layer, part)
    }

    /// A fresh state: zero tokens, one empty account per pool — uniform,
    /// no family knowledge needed to open an account. (A prefix-cache hit
    /// would construct a state pre-filled with the shared prefix's tokens
    /// and pages — reserved extension point.)
    pub fn new_page_table(&self) -> KvPageTable {
        KvPageTable { tokens: 0, owned: vec![Vec::new(); self.pools.len()], specs: self.specs.clone() }
    }

    /// Reserve one scratch page in a specific pool without advancing a request.
    pub(crate) fn reserve_pool_page(&mut self, table: &mut KvPageTable, pool: usize) -> Result<Page> {
        if pool >= self.pools.len() || pool >= table.pool_count() {
            return Err(KernelError::InvalidArgument {
                op: "kv_cache.reserve_pool_page", detail: format!("padding pool {pool} is outside the cache"),
            });
        }
        let pages = self.pools[pool].alloc(1)?;
        let page = pages[0];
        table.owned[pool].extend(pages);
        Ok(page)
    }

    /// A table that names the pages a sequence of `tokens` would hold, without
    /// any pool having handed them out (every page id is 0). It carries the
    /// *shape* of such a sequence for a dry run that reads no cache; handing it to
    /// anything that writes the cache corrupts page 0.
    pub fn sizing_table(&self, tokens: usize) -> KvPageTable {
        KvPageTable {
            tokens,
            owned: self.pools.iter().map(|p| vec![0; p.pages_for(tokens)]).collect(),
            specs: self.specs.clone(),
        }
    }

    /// Maps physical for about `physical_budget` bytes of pool `pool`'s first pages,
    /// ahead of use (see [`KvCachePool::prewarm`]); returns the bytes warmed.
    /// The mapping is not undone by reclaim until a page there has been used and
    /// released.
    pub fn prewarm(&mut self, pool: usize, physical_budget: usize) -> Result<usize> {
        self.pools[pool].prewarm(physical_budget)
    }

    /// Reserves cache capacity for `n` more tokens of the sequence:
    /// `end = state.tokens + n`, and on success `state.tokens = end` — the
    /// state owns the logical progress, no `t` parameter duplicates it.
    ///
    /// ONE uniform loop, no family match: the family arithmetic is already
    /// carried by `pages_for` (delegated to the spec — `ceil` vs `min`), so
    /// `delta = pages_for(end) − owned.len()` is correct for both families
    /// — append grows without bound; rolling saturates at the window, after
    /// which new tokens overwrite existing pages via modulo addressing (no
    /// allocation at all).
    ///
    /// On failure, every page added by this call is returned and the old
    /// table, including its token count, remains unchanged.
    ///
    /// Extension points reserved here: prefix-cache hits (ref++ into the
    /// owned list instead of allocating — same site); rolling-family
    /// boundary checkpoints — a step-5 POLICY need; with `family()` removed
    /// (zero consumers after the family-blind refactor) that is the
    /// sanctioned explicit trait extension, not a reason to keep a dead
    /// read now.
    pub fn allocate_tokens_page(&mut self, state: &mut KvPageTable, n: usize) -> Result<()> {
        let end = state
            .tokens
            .checked_add(n)
            .ok_or_else(|| KernelError::InvalidArgument {
                op: "allocate_tokens_page",
                detail: "token count overflow".into(),
            })?;
        let before: Vec<_> = state.owned.iter().map(Vec::len).collect();
        for i in 0..self.pools.len() {
            let pool = &mut self.pools[i];
            let owned = &mut state.owned[i];
            let need = pool.pages_for(end);
            if need > owned.len() {
                match pool.alloc(need - owned.len()) {
                    Ok(fresh) => owned.extend(fresh),
                    Err(e) => {
                        for (j, &len) in before.iter().enumerate().take(i) {
                            self.pools[j].free(&state.owned[j][len..]);
                            state.owned[j].truncate(len);
                        }
                        return Err(e);
                    }
                }
            }
        }
        state.tokens = end;
        Ok(())
    }

    /// Returns a finished sequence's pages to the pools — the counterpart of
    /// [`Self::allocate_tokens_page`], and exactly as family-blind: one uniform loop
    /// (each pool's owned list → `pool.free`), no match anywhere. Pure
    /// accounting on the fast path (page refs −−, unit acquires returned via
    /// `vmm.release`); reclaiming the freed physical is the scheduler's
    /// separate [`Self::reclaim`](KvCachePool::reclaim) call, paced by its
    /// own policy. After this the table holds zero tokens and no pages.
    ///
    /// Extension points reserved (same sites as `allocate_tokens_page`): the ROLLING
    /// family's boundary checkpoint is step-5 POLICY that must run BEFORE
    /// release (releasing without checkpointing loses the window history);
    /// a prefix-cache hit takes the other exit — the tree node acquires
    /// (`ensure` + ref++) instead of the pages being freed.
    pub fn release_tokens_page(&mut self, state: &mut KvPageTable) {
        for i in 0..self.pools.len() {
            self.pools[i].free(&state.owned[i]);
            state.owned[i].clear();
        }
        state.tokens = 0;
    }

    /// Reclaims unused physical mappings across pools at a drained step boundary.
    /// Mapping granularity can make the returned byte count exceed the target.
    pub fn reclaim(&mut self, target_bytes: usize) -> Result<usize> {
        let mut reclaimed = 0usize;
        for pool in &mut self.pools {
            let remaining = target_bytes.saturating_sub(reclaimed);
            if remaining == 0 {
                break;
            }
            reclaimed = reclaimed.saturating_add(pool.reclaim(remaining)?);
        }
        Ok(reclaimed)
    }

    // ===== The prefix-cache seam =====
    //
    // The manager serves THREE verbs over an opaque [`PrefixSegment`]
    // handle; a prefix-cache component (chained-hash table OR radix tree —
    // the manager never knows which) owns the TOPOLOGY (segmentation,
    // matching, eviction) and treats the handle as a token it only stores
    // on its nodes and hands back. Dependency is ONE-WAY (prefix → manager);
    // the manager holds no tree, no hashes, no node links.

    /// SAVE one token SEGMENT's pages into a node payload — the prefix
    /// component calls this when inserting a node for `span`
    /// (`[span.start, span.end)` of the live sequence). ONE family-blind
    /// rule per pool: ask the spec ([`CacheSpec::get_segment_payload`]) which owned
    /// pages the node holds and whether `span.end` is a depth the pool can
    /// be restored at; hold those pages via `pool.preserve` (share or copy,
    /// the pool's own call) and record the validity. WHEN to save is the
    /// caller's choice — any span works: a span ending off some pool's
    /// checkpoint unit just leaves that pool invalid at this node, and
    /// [`find_reuse_depth`](Self::find_reuse_depth) sees it.
    ///
    /// The live sequence keeps its own holds — saving never disturbs it.
    ///
    /// With `capture_rolling` false the node still saves append history, for a
    /// caller that cannot afford rolling snapshots: the skipped rolling payloads
    /// stay invalid and can be filled at a later frontier.
    pub fn save_segment(
        &mut self,
        state: &KvPageTable,
        span: Range<usize>,
        capture_rolling: bool,
    ) -> Result<PrefixSegment> {
        assert!(
            span.start <= span.end && span.end <= state.tokens,
            "span {span:?} outside the cached {} tokens",
            state.tokens
        );
        let mut pages = Vec::with_capacity(self.pools.len());
        let mut valid = Vec::with_capacity(self.pools.len());
        for i in 0..self.pools.len() {
            if !capture_rolling && self.pools[i].spec().family() == Family::Rolling {
                pages.push(Vec::new());
                valid.push(false);
                continue;
            }
            let (range, ok) = self.pools[i]
                .spec()
                .get_segment_payload(span.clone(), state.tokens);
            match self.pools[i].preserve(&state.owned[i][range]) {
                Ok(held) => {
                    pages.push(held);
                    valid.push(ok);
                }
                Err(e) => {
                    // Undo the pools already captured (indices 0..i).
                    for j in 0..pages.len() {
                        self.pools[j].free(&pages[j]);
                    }
                    return Err(e);
                }
            }
        }
        Ok(PrefixSegment { pages, valid, span })
    }

    /// The per-pool reuse frontier along a matched `path` — the MANAGER's
    /// own coverage math, ONE family-blind rule: a pool is reusable at a
    /// segment end iff `save_segment` marked it valid there (append: the end sits
    /// on a page boundary; rolling: its cadence fired at the frontier).
    ///
    /// - `per_pool[i]` = the deepest segment end valid for pool `i` (0 if
    ///   none);
    /// - `joint` = the deepest segment end valid for EVERY pool — where the
    ///   pools' checkpoint units coincide. When save points miss their
    ///   common multiple, only some pools are valid there and the joint
    ///   falls back to an earlier common point (or 0 = cold).
    ///
    /// Only the path's contiguous prefix from token 0 counts. A deterministic
    /// read, no policy — so it lives here, not in the prefix component.
    pub fn find_reuse_depth(&self, path: &[&PrefixSegment]) -> ReuseFrontier {
        let n_pools = self.pools.len();
        let mut per_pool = vec![0; n_pools];
        let mut joint = 0;
        let mut depth = 0;
        for seg in path {
            if seg.span.start != depth {
                break; // not contiguous: the match ends here
            }
            depth = seg.span.end;
            let mut all_valid = n_pools > 0;
            for i in 0..n_pools {
                if seg.valid[i] {
                    per_pool[i] = depth;
                } else {
                    all_valid = false;
                }
            }
            if all_valid {
                joint = depth;
            }
        }
        ReuseFrontier { per_pool, joint }
    }

    /// ADOPT at the JOINT checkpoint point — fills a fresh table from
    /// `path`, every pool reused to the one common depth
    /// `r' = find_reuse_depth(path).joint`, so the whole state is coherent at
    /// `r'` with NO per-pool replay beyond it. `r' == 0` (no segment end is
    /// valid for every pool) yields a cold table. Returns the table seeded
    /// at `r'` — `owned` filled per pool, `tokens = r'`.
    ///
    /// Per pool, via `pool.preserve`: Append SHARES the path's segment pages
    /// up to `r'` (`retain`) — its payloads are increments (each page held
    /// by the node it filled in, valid or not), so they are concatenated
    /// into exactly `r' / page_tokens` pages; Rolling COPIES the snapshot of the segment ending AT
    /// `r'` (its payloads are whole-ring snapshots; private ring, the node's
    /// snapshot stays pristine). Each adopted page gains a holder; the path's
    /// nodes keep theirs.
    ///
    /// (A per-pool adopt — pools ending at different depths, each rolling
    /// pool's `[reuse_i..matched]` gap replayed independently — is a future
    /// variant built on [`ReuseFrontier::per_pool`]; it needs
    /// `KvPageTable.tokens` to become per-pool first, deferred since the
    /// divergence is transient — replay reconverges every pool to matched.)
    pub fn restore_from_segments(&mut self, path: &[&PrefixSegment]) -> Result<KvPageTable> {
        let r = self.find_reuse_depth(path).joint;
        let mut table = self.new_page_table();
        if r == 0 {
            return Ok(table);
        }
        for i in 0..self.pools.len() {
            let mut src: Vec<Page> = Vec::new();
            for seg in path {
                if seg.span.end > r {
                    break;
                }
                match self.pools[i].spec().family() {
                    // Increments: concatenate every segment up to r.
                    Family::Append => src.extend_from_slice(&seg.pages[i]),
                    // Snapshots: only the one AT r (valid by `joint`'s definition).
                    Family::Rolling => {
                        if seg.span.end == r {
                            src.extend_from_slice(&seg.pages[i]);
                        }
                    }
                }
            }
            match self.pools[i].preserve(&src) {
                Ok(held) => table.owned[i] = held,
                Err(e) => {
                    self.release_tokens_page(&mut table);
                    return Err(e);
                }
            }
        }
        table.tokens = r;
        Ok(table)
    }

    /// RELEASE one node's holds (the prefix component evicting a node) —
    /// consumes the handle so a double release cannot happen: page refs −−
    /// per pool; shared append pages just lose one holder, exclusive
    /// rolling copies return to the free list. The freed PHYSICAL is the
    /// scheduler's separate `reclaim`, as always.
    pub fn release_segment(&mut self, seg: PrefixSegment) {
        for i in 0..self.pools.len() {
            self.pools[i].free(&seg.pages[i]);
        }
    }

    /// The page quantum `L` every prefix-tree boundary must sit on: the LCM
    /// of the Append pools' checkpoint units (`page_tokens`), so a node end
    /// never cuts an append page (rolling cadences are NOT included — they
    /// only decide where a node is a rolling reuse point). 1 when there is
    /// no Append pool. Also the natural prefill chunk alignment. No policy
    /// here: whether all Append pools share one `page_tokens` (then `L` is
    /// simply that value) is the configuring layer's choice.
    pub fn segment_alignment(&self) -> usize {
        let mut l = 1;
        for pool in &self.pools {
            let spec = pool.spec();
            if spec.family() == Family::Append {
                let unit = spec.checkpoint_unit();
                l = extend_alignment(l, unit).expect("cache alignment overflow");
            }
        }
        l
    }

    /// Splits a node's segment at token depth `at` (`span.start < at <
    /// span.end`, `at` a multiple of [`Self::segment_alignment`]) — the
    /// radix tree splitting an edge where a request forks. Pure data move:
    /// no page allocated, freed, or re-counted.
    /// - upper `[start, at)`: Append keeps pages `start/pt .. at/pt` (valid —
    ///   `at` is page-aligned); Rolling holds nothing (invalid — no snapshot
    ///   was taken at `at`);
    /// - lower `[at, end)`: Append keeps the remaining pages; Rolling keeps
    ///   the original snapshot and validity (it was taken at `end`).
    pub fn split_segment(&self, seg: PrefixSegment, at: usize) -> (PrefixSegment, PrefixSegment) {
        let PrefixSegment { mut pages, valid, span } = seg;
        assert!(span.start < at && at < span.end, "split point {at} not inside {span:?}");
        let n = self.pools.len();
        let mut upper = PrefixSegment { pages: Vec::with_capacity(n), valid: Vec::with_capacity(n), span: span.start..at };
        let mut lower = PrefixSegment { pages: Vec::with_capacity(n), valid: Vec::with_capacity(n), span: at..span.end };
        for i in 0..n {
            let mut held = std::mem::take(&mut pages[i]);
            let spec = self.pools[i].spec();
            match spec.family() {
                Family::Append => {
                    let pt = spec.checkpoint_unit();
                    // Pages filled in [start, at) — the same rule as `get_segment_payload`.
                    let tail = held.split_off(at / pt - span.start / pt);
                    upper.pages.push(held);
                    upper.valid.push(at % pt == 0);
                    lower.pages.push(tail);
                    lower.valid.push(valid[i]);
                }
                Family::Rolling => {
                    upper.pages.push(Vec::new());
                    upper.valid.push(false);
                    lower.pages.push(held);
                    lower.valid.push(valid[i]);
                }
            }
        }
        (upper, lower)
    }

    /// Back-fills an EXISTING node from the live sequence: for every pool
    /// still invalid in `seg` AND holding nothing there, asks
    /// [`CacheSpec::get_segment_payload`] again and, if valid now, holds
    /// those pages (`pool.preserve`) and marks it valid. In practice this is
    /// a rolling snapshot taken because a later request passed
    /// `seg.span.end` at its frontier on cadence; Append pools are already
    /// valid on aligned nodes and are left untouched (an invalid append
    /// payload already holds the node's own pages — re-taking the
    /// sequence's would double them). On `Err` the pools filled so far stay
    /// filled (each fill is complete and valid on its own).
    pub fn fill_segment(&mut self, seg: &mut PrefixSegment, state: &KvPageTable) -> Result<()> {
        assert!(seg.span.end <= state.tokens, "segment {:?} beyond the cached {} tokens", seg.span, state.tokens);
        for i in 0..self.pools.len() {
            if seg.valid[i] || !seg.pages[i].is_empty() {
                continue;
            }
            let (range, ok) = self.pools[i].spec().get_segment_payload(seg.span.clone(), state.tokens);
            if ok {
                seg.pages[i] = self.pools[i].preserve(&state.owned[i][range])?;
                seg.valid[i] = true;
            }
        }
        Ok(())
    }

    /// Replaces the live sequence's DUPLICATE append pages with the node's:
    /// for each Append pool, over `seg.span`, every owned page that differs
    /// from the node's is swapped — the node's page is `retain`ed into the
    /// table and the sequence's own copy `free`d (back to the free chain
    /// now, not at request end). Rolling pools are skipped (their ring is
    /// private and still being written). Only FULL pages are swapped — node
    /// boundaries are aligned, so every page in `seg.span` is full. Caller
    /// contract: at a step boundary (a freed page may be re-handed-out and
    /// overwritten). Per pool all-or-nothing: on `Err` that pool's table is
    /// unchanged.
    pub fn dedup_segment(&mut self, state: &mut KvPageTable, seg: &PrefixSegment) -> Result<()> {
        assert!(seg.span.end <= state.tokens, "segment {:?} beyond the cached {} tokens", seg.span, state.tokens);
        for i in 0..self.pools.len() {
            let spec = self.pools[i].spec();
            if spec.family() != Family::Append {
                continue;
            }
            let (range, _) = spec.get_segment_payload(seg.span.clone(), state.tokens);
            assert_eq!(seg.pages[i].len(), range.len(), "segment {:?} does not hold pool {i}'s pages", seg.span);
            // Pair up the differing pages: take the node's, drop the sequence's.
            let mut take = Vec::new();
            let mut give_back = Vec::new();
            for k in 0..range.len() {
                let own = state.owned[i][range.start + k];
                let node = seg.pages[i][k];
                if own != node {
                    take.push(node);
                    give_back.push(own);
                }
            }
            if take.is_empty() {
                continue;
            }
            self.pools[i].preserve(&take)?; // Append: retain, same ids
            self.pools[i].free(&give_back);
            for k in 0..range.len() {
                state.owned[i][range.start + k] = seg.pages[i][k];
            }
        }
        Ok(())
    }
}

pub(crate) fn extend_alignment(alignment: usize, unit: usize) -> Option<usize> {
    (alignment / gcd(alignment, unit)).checked_mul(unit)
}

/// Greatest common divisor (for the LCM in `segment_alignment`).
fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// One prefix-cache NODE's payload — the opaque handle crossing the seam
/// between the manager and whatever prefix structure sits above it (chained
/// hash OR radix tree). The prefix component stores one per node and never
/// looks inside; the manager produces ([`save_segment`](KvCacheManager::save_segment)),
/// consumes ([`restore_from_segments`](KvCacheManager::restore_from_segments)) and frees
/// ([`release_segment`](KvCacheManager::release_segment)) it.
///
/// INCREMENTAL per node (not a whole-prefix snapshot — that duplicated
/// pages across consecutive nodes): append pools store the pages FILLED in
/// this segment, rolling pools store a frontier snapshot only AT cadence
/// points. A full reuse assembles the path.
///
/// Node boundaries are FREE: an append page is held by the node in which it
/// fills, so no partial page is ever held and consecutive nodes never
/// double-count one. Alignment only decides REUSABILITY — a node is a joint
/// reuse point only where every pool's checkpoint unit divides its end
/// (append: `page_tokens`; rolling: `checkpoint_gap`), so the prefix
/// component should split chunks on their common multiple.
pub struct PrefixSegment {
    /// Per pool, the pages this node holds: append = the pages filled in
    /// the segment (fill order); rolling = a frontier snapshot or EMPTY.
    /// Family-blind storage; what was held is the spec's call at `save_segment`.
    pages: Vec<Vec<Page>>,
    /// Per pool, whether the pool can be restored at `span.end` from the
    /// path ending at this node — kept apart from `pages` because an append
    /// node can hold pages yet be invalid (its end falls inside a page).
    valid: Vec<bool>,
    /// This node's token segment `[from, to)`.
    span: Range<usize>,
}

impl PrefixSegment {
    /// This node's token segment — the prefix component's own topology key
    /// (where it split a node); the one thing it reads back. Pages stay
    /// opaque: reuse math is the manager's ([`find_reuse_depth`](KvCacheManager::find_reuse_depth)),
    /// not derived from this handle by the prefix component.
    pub fn span(&self) -> Range<usize> {
        self.span.clone()
    }
}

/// The per-pool reuse frontier of a matched path (output of
/// [`find_reuse_depth`](KvCacheManager::find_reuse_depth)): what the scheduler
/// reads to decide reuse, and what [`restore_from_segments`](KvCacheManager::restore_from_segments)
/// consumes.
pub struct ReuseFrontier {
    /// Per pool, the deepest segment end along the path where that pool has
    /// a payload (0 if none). Pool order. The future per-pool adopt builds
    /// on this directly.
    per_pool: Vec<usize>,
    /// The coherent joint depth — the deepest segment end where EVERY pool
    /// has a payload, so the sequence can start uniformly with no replay
    /// beyond it. `0` ⇒ no such segment ⇒ cold start.
    joint: usize,
}

impl ReuseFrontier {
    /// Per-pool deepest reusable depth (pool order).
    pub fn per_pool(&self) -> &[usize] {
        &self.per_pool
    }

    /// The coherent joint depth (0 = cold start).
    pub fn joint(&self) -> usize {
        self.joint
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use hal_api::backend::DeviceContext;
    use hal_api::dtype::DType;

    use super::*;
    use crate::kv_cache::test_ctx;
    use crate::kv_cache::{AppendCacheSpec, CacheSpec, PartSpec, RollingCacheSpec, VmmManager};

    /// K and V, 1 head × 8 dims of bf16 (16 B per unit) — one layer, so a
    /// 16-token page is 2 × 256 B = 512 B and a state cell 2 × 16 B = 32 B.
    fn kv() -> Vec<PartSpec> {
        let p = PartSpec { shape: vec![1, 8], dtype: DType::Bf16 };
        vec![p.clone(), p]
    }

    /// Three pools: full (Append, 16-token pages), swa (Rolling, window 32,
    /// 16-token pages), state (Rolling, ratio = page_tokens = 1).
    /// `swa_gap` / `state_gap` are the rolling pools' checkpoint cadences. Each pool
    /// reserves just 16 pages — enough for every test below.
    fn manager(ctx: &Arc<dyn DeviceContext>, swa_gap: usize, state_gap: usize) -> KvCacheManager {
        let specs: Vec<Arc<dyn CacheSpec>> = vec![
            Arc::new(AppendCacheSpec::new(1, 16, 1, kv())),
            Arc::new(RollingCacheSpec::new(32, 16, 1, kv(), swa_gap)),
            Arc::new(RollingCacheSpec::new(1, 1, 1, kv(), state_gap)),
        ];
        let mut pools = Vec::new();
        for spec in specs {
            let vmm = VmmManager::new(ctx.clone(), 16 * 512, 1).unwrap();
            pools.push(KvCachePool::new(spec, vmm, ctx.default_stream().clone()).unwrap());
        }
        KvCacheManager::new(pools)
    }

    #[test]
    fn resolves_compressed_and_rolling_slots_and_layer_addresses() {
        let Some(ctx) = test_ctx() else { return };
        let c4 = AppendCacheSpec::new(4, 16, 2, kv());
        let mut c128 = AppendCacheSpec::new(128, 256, 2, kv());
        c128.core.layout = crate::kv_cache::LayoutKind::TokenMajor;
        let specs: [Arc<dyn CacheSpec>; 4] = [
            Arc::new(c4), Arc::new(c128),
            Arc::new(RollingCacheSpec::new(6, 4, 1, kv(), 0)),
            Arc::new(RollingCacheSpec::new(1, 1, 1, kv(), 0)),
        ];
        let mut pools = Vec::new();
        for spec in specs {
            let vmm = VmmManager::new(ctx.clone(), 64 * 1024, 1).unwrap();
            pools.push(KvCachePool::new(spec, vmm, ctx.default_stream().clone()).unwrap());
        }
        let mut manager = KvCacheManager::new(pools);
        let mut table = manager.new_page_table();
        manager.allocate_tokens_page(&mut table, 257).unwrap();
        let cases = [
            (0, 3, 0, 0), (0, 4, 0, 1), (0, 15, 0, 3), (0, 16, 1, 0),
            (1, 127, 0, 0), (1, 128, 0, 1), (1, 255, 0, 1), (1, 256, 1, 0),
            (2, 7, 1, 3), (2, 8, 0, 0), (3, 0, 0, 0), (3, 256, 0, 0),
        ];
        for (pool, position, index, slot) in cases {
            assert_eq!(table.token_slot(PoolId(pool), position).unwrap(), CacheSlot { page: table.pages(pool)[index], slot });
        }
        // One unit is 16 bytes. Layer 1's V is the fourth part. LayerMajor
        // reserves a region per part, while TokenMajor packs four parts per page.
        let lm = &manager.pools()[0];
        let addr = manager.cache_part_address(PoolId(0), 1, 1).unwrap();
        assert_eq!(addr.base, lm.ptr(3 * lm.capacity() * 64));
        assert_eq!((addr.page_stride, addr.slot_stride), (64, 16));
        let tm = &manager.pools()[1];
        let addr = manager.cache_part_address(PoolId(1), 1, 1).unwrap();
        assert_eq!(addr.base, tm.ptr(3 * 32));
        assert_eq!((addr.page_stride, addr.slot_stride), (128, 16));
        assert!(manager.cache_part_address(PoolId(4), 0, 0).is_err());
        assert!(manager.cache_part_address(PoolId(0), 2, 0).is_err());
        assert!(manager.cache_part_address(PoolId(0), 0, 2).is_err());
        assert!(table.token_slot(PoolId(4), 0).is_err());
        assert!(table.token_slot(PoolId(0), 257).is_err());
        manager.release_tokens_page(&mut table);
        assert!(table.token_slot(PoolId(3), 0).is_err());
    }

    fn allocated(m: &KvCacheManager) -> Vec<usize> {
        let mut out = Vec::new();
        for pool in m.pools() {
            out.push(pool.allocated());
        }
        out
    }

    #[test]
    fn clear_page_zeros_only_the_selected_pool_and_page() {
        use crate::kv_cache::LayoutKind;
        use crate::testutil::{download, upload};

        let Some(ctx) = test_ctx() else { return };
        let stream = ctx.create_stream(ctx.default_stream().priority()).unwrap();
        let parts = vec![
            PartSpec { shape: vec![2], dtype: DType::F32 },
            PartSpec { shape: vec![5], dtype: DType::F32 },
        ];
        let mut pools = Vec::new();
        for layout in [LayoutKind::LayerMajor, LayoutKind::TokenMajor] {
            let mut spec = AppendCacheSpec::new(1, 4, 3, parts.clone());
            spec.core.layout = layout;
            let vmm = VmmManager::new(ctx.clone(), 16 * 1024, 1).unwrap();
            pools.push(KvCachePool::new(Arc::new(spec), vmm, ctx.default_stream().clone()).unwrap());
        }
        let mut manager = KvCacheManager::new(pools);
        let mut table = manager.new_page_table();
        manager.allocate_tokens_page(&mut table, 12).unwrap();
        for target in [PoolId(0), PoolId(1)] {
            for pool in [PoolId(0), PoolId(1)] {
                for &page in table.pages(pool.0) {
                    for (dst, bytes) in manager.page_slices(pool, page) {
                        upload(&ctx, &*stream, dst, &vec![7.0; bytes / 4]);
                    }
                }
            }
            let middle = table.pages(target.0)[1];
            manager.clear_page(&*stream, target, middle).unwrap();
            for pool in [PoolId(0), PoolId(1)] {
                for &page in table.pages(pool.0) {
                    let want = if pool == target && page == middle { 0.0 } else { 7.0 };
                    for (src, bytes) in manager.page_slices(pool, page) {
                        assert_eq!(download(&ctx, &*stream, src, bytes / 4), vec![want; bytes / 4]);
                    }
                }
            }
        }
        let page = table.pages(0)[0];
        manager.release_tokens_page(&mut table);
        assert!(manager.clear_page(&*stream, PoolId(0), page).is_err());
        assert!(manager.clear_page(&*stream, PoolId(2), page).is_err());
    }

    /// Append grows without bound; swa saturates at its window's pages;
    /// state stays at one page. Release returns everything.
    #[test]
    fn allocate_tokens_page_grows_per_family() {
        let Some(ctx) = test_ctx() else { return };
        let mut m = manager(&ctx, 0, 0);
        let mut t = m.new_page_table();

        m.allocate_tokens_page(&mut t, 10).unwrap();
        assert_eq!(allocated(&m), [1, 1, 1]);
        m.allocate_tokens_page(&mut t, 30).unwrap(); // 40 tokens
        assert_eq!(allocated(&m), [3, 2, 1]);
        m.allocate_tokens_page(&mut t, 100).unwrap(); // 140 tokens
        assert_eq!(allocated(&m), [9, 2, 1]);
        assert_eq!(t.tokens(), 140);
        let state_page = t.pages(2)[0];
        m.allocate_tokens_page(&mut t, 1).unwrap();
        assert_eq!(t.pages(2), [state_page]); // same page, reused in place

        m.release_tokens_page(&mut t);
        assert_eq!(t.tokens(), 0);
        assert_eq!(allocated(&m), [0, 0, 0]);
    }

    #[test]
    fn growth_failure_returns_earlier_pools_new_pages() {
        let Some(ctx) = test_ctx() else { return };
        let mut m = manager(&ctx, 0, 0);
        let mut table = m.new_page_table();
        m.allocate_tokens_page(&mut table, 16).unwrap();
        let old_pages = table.owned.clone();
        let available = m.pools[1].capacity() - m.pools[1].allocated();
        let blocker = m.pools[1].alloc(available).unwrap();
        let before = allocated(&m);

        assert!(matches!(
            m.allocate_tokens_page(&mut table, 32),
            Err(KernelError::OutOfMemory { .. })
        ));
        assert_eq!(table.tokens(), 16);
        assert_eq!(table.owned, old_pages);
        assert_eq!(allocated(&m), before);

        m.pools[1].free(&blocker);
        m.allocate_tokens_page(&mut table, 32).unwrap();
        assert_eq!(table.tokens(), 48);
        m.release_tokens_page(&mut table);
        assert_eq!(allocated(&m), [0, 0, 0]);
        assert!(m.reclaim(usize::MAX).unwrap() > 0);
        assert!(m.pools.iter().all(|pool| pool.vmm.committed_bytes() == 0));
    }

    #[test]
    fn saving_without_snapshots_keeps_append_history_and_can_fill_later() {
        let Some(ctx) = test_ctx() else { return };
        let mut m = manager(&ctx, 0, 0);
        let mut table = m.new_page_table();
        m.allocate_tokens_page(&mut table, 32).unwrap();
        let before = allocated(&m);
        let mut segment = m.save_segment(&table, 0..32, false).unwrap();
        assert_eq!(allocated(&m), before);
        assert_eq!(m.find_reuse_depth(&[&segment]).per_pool(), [32, 0, 0]);

        m.fill_segment(&mut segment, &table).unwrap();
        assert_eq!(m.find_reuse_depth(&[&segment]).joint(), 32);
        m.release_tokens_page(&mut table);
        m.release_segment(segment);
        assert_eq!(allocated(&m), [0, 0, 0]);
    }

    /// Capture at the live frontier, then adopt: append pages are shared
    /// (same ids), rolling pages are private copies.
    #[test]
    fn capture_and_adopt_joint() {
        let Some(ctx) = test_ctx() else { return };
        let mut m = manager(&ctx, 0, 0);
        let mut seq = m.new_page_table();
        m.allocate_tokens_page(&mut seq, 32).unwrap();
        let seg = m.save_segment(&seq, 0..32, true).unwrap();
        assert_eq!(seg.span(), 0..32);

        let f = m.find_reuse_depth(&[&seg]);
        assert_eq!(f.per_pool(), [32, 32, 32]);
        assert_eq!(f.joint(), 32);

        let mut hit = m.restore_from_segments(&[&seg]).unwrap();
        assert_eq!(hit.tokens(), 32);
        assert_eq!(hit.pages(0), seq.pages(0));
        for pool in 1..3 {
            assert_eq!(hit.pages(pool).len(), seq.pages(pool).len());
            assert!(hit.pages(pool).iter().all(|q| !seq.pages(pool).contains(q)));
        }

        m.release_tokens_page(&mut seq);
        m.release_tokens_page(&mut hit);
        m.release_segment(seg);
        assert_eq!(allocated(&m), [0, 0, 0]);
    }

    /// Off-cadence save: rolling pools contribute nothing, so the joint
    /// depth is 0 and adoption is a cold start.
    #[test]
    fn off_cadence_capture_is_cold() {
        let Some(ctx) = test_ctx() else { return };
        let mut m = manager(&ctx, 64, 64);
        let mut seq = m.new_page_table();
        m.allocate_tokens_page(&mut seq, 32).unwrap();
        let seg = m.save_segment(&seq, 0..32, true).unwrap();
        assert_eq!(m.find_reuse_depth(&[&seg]).per_pool(), [32, 0, 0]);
        let cold = m.restore_from_segments(&[&seg]).unwrap();
        assert_eq!(cold.tokens(), 0);
        m.release_tokens_page(&mut seq);
        m.release_segment(seg);
        assert_eq!(allocated(&m), [0, 0, 0]);
    }

    /// Different rolling cadences (swa every 32, state every 48): each pool
    /// snapshots on its own cadence, and the joint is the deepest segment end
    /// where all of them have one — 96 = LCM(32, 48) here.
    #[test]
    fn joint_is_deepest_common_checkpoint() {
        let Some(ctx) = test_ctx() else { return };
        let mut m = manager(&ctx, 32, 48);
        let mut seq = m.new_page_table();
        let mut path = Vec::new();
        let mut start = 0;
        // Segment ends: 32 (swa), 48 (state), 64 (swa), 96 (both), 112 (none).
        for end in [32, 48, 64, 96, 112] {
            m.allocate_tokens_page(&mut seq, end - start).unwrap();
            path.push(m.save_segment(&seq, start..end, true).unwrap());
            start = end;
        }
        let mut refs = Vec::new();
        for seg in &path {
            refs.push(seg);
        }

        let f = m.find_reuse_depth(&refs);
        assert_eq!(f.per_pool(), [112, 96, 96]);
        assert_eq!(f.joint(), 96);
        // Up to 64 no segment end is valid for all three pools: cold.
        assert_eq!(m.find_reuse_depth(&refs[..3]).per_pool(), [64, 64, 48]);
        assert_eq!(m.find_reuse_depth(&refs[..3]).joint(), 0);

        let mut hit = m.restore_from_segments(&refs).unwrap();
        assert_eq!(hit.tokens(), 96);
        assert_eq!(hit.pages(0), &seq.pages(0)[..6]); // 96 / 16 shared pages
        assert_eq!(hit.pages(1).len(), 2); // the swa ring at 96
        assert_eq!(hit.pages(2).len(), 1); // the state cell at 96

        m.release_tokens_page(&mut seq);
        m.release_tokens_page(&mut hit);
        for seg in path {
            m.release_segment(seg);
        }
        assert_eq!(allocated(&m), [0, 0, 0]);
    }

    /// Node boundaries off the page grid: a page belongs to the node it
    /// fills in, so no partial page is held and the path still concatenates
    /// to the full prefix; the off-grid node is just not an append reuse
    /// point.
    #[test]
    fn off_grid_nodes_hold_filled_pages_only() {
        let Some(ctx) = test_ctx() else { return };
        let mut m = manager(&ctx, 0, 0);
        let mut seq = m.new_page_table();
        m.allocate_tokens_page(&mut seq, 20).unwrap();
        let a = m.save_segment(&seq, 0..20, true).unwrap(); // page 0 full, page 1 not yet
        m.allocate_tokens_page(&mut seq, 28).unwrap();
        let b = m.save_segment(&seq, 20..48, true).unwrap(); // pages 1 and 2 fill here

        let f = m.find_reuse_depth(&[&a]);
        assert_eq!(f.per_pool(), [0, 20, 20]); // append not restorable at 20
        assert_eq!(f.joint(), 0);
        assert_eq!(m.find_reuse_depth(&[&a, &b]).joint(), 48);

        let mut hit = m.restore_from_segments(&[&a, &b]).unwrap();
        assert_eq!(hit.tokens(), 48);
        assert_eq!(hit.pages(0), seq.pages(0)); // exactly pages 0, 1, 2

        m.release_tokens_page(&mut seq);
        m.release_tokens_page(&mut hit);
        m.release_segment(a);
        m.release_segment(b);
        assert_eq!(allocated(&m), [0, 0, 0]);
    }

    /// The tree quantum is the LCM of the Append pools' page sizes; rolling
    /// cadences do not enter it.
    #[test]
    fn segment_alignment_is_append_page_lcm() {
        let Some(ctx) = test_ctx() else { return };
        let m = manager(&ctx, 48, 96);
        assert_eq!(m.segment_alignment(), 16);
        assert_eq!(gcd(16, 128), 16);
        assert_eq!(gcd(48, 32), 16);
    }

    /// A fork at 32 inside node A `[0, 64)`: split, then request B — which
    /// recomputed `[0, 32)` into its own pages — back-fills the rolling
    /// snapshots at 32 and swaps its duplicate append pages for the node's.
    #[test]
    fn split_fill_and_dedup() {
        let Some(ctx) = test_ctx() else { return };
        let mut m = manager(&ctx, 0, 0);
        let mut a = m.new_page_table();
        m.allocate_tokens_page(&mut a, 64).unwrap();
        let seg = m.save_segment(&a, 0..64, true).unwrap();
        let held = allocated(&m);

        // Split: pages only move, nothing is (re)counted.
        let (mut upper, lower) = m.split_segment(seg, 32);
        assert_eq!((upper.span(), lower.span()), (0..32, 32..64));
        assert_eq!(upper.pages[0], a.pages(0)[..2]);
        assert_eq!(lower.pages[0], a.pages(0)[2..]);
        assert_eq!(upper.valid, [true, false, false]); // no snapshot at 32
        assert_eq!(lower.valid, [true, true, true]);
        assert_eq!(allocated(&m), held);
        assert_eq!(m.find_reuse_depth(&[&upper]).joint(), 0);

        // B recomputes [0, 32) and passes 32 at its frontier.
        let mut b = m.new_page_table();
        m.allocate_tokens_page(&mut b, 32).unwrap();
        m.fill_segment(&mut upper, &b).unwrap();
        assert_eq!(upper.valid, [true, true, true]);
        assert_eq!(m.find_reuse_depth(&[&upper]).joint(), 32);

        let before = m.pools()[0].allocated();
        m.dedup_segment(&mut b, &upper).unwrap();
        assert_eq!(b.pages(0), upper.pages[0]); // B now reads A's pages
        assert_eq!(m.pools()[0].allocated(), before - 2); // B's copies freed
        m.dedup_segment(&mut b, &upper).unwrap(); // idempotent
        assert_eq!(m.pools()[0].allocated(), before - 2);

        m.release_tokens_page(&mut a);
        m.release_tokens_page(&mut b);
        m.release_segment(upper);
        m.release_segment(lower);
        assert_eq!(allocated(&m), [0, 0, 0]);
    }
}
