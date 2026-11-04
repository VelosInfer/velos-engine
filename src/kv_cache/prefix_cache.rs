//! PrefixCache — the prefix-sharing index above [`KvCacheManager`]
//! (`docs/kv-cache-design.md` step 5). A radix tree per cache namespace,
//! keyed by token ids at the page quantum `L = segment_alignment()`; each
//! node holds one opaque [`PrefixSegment`]. The tree owns TOPOLOGY only —
//! matching, splitting, LRU eviction; pages, validity and reuse depth stay
//! in the manager (one-way dependency: prefix cache → manager).
//!
//! Lifecycle of a request against it:
//! 1. [`find_prefix`](PrefixCache::find_prefix) → a [`PrefixMatch`] (path
//!    + joint reuse depth `r'`); splits an edge at the aligned match end;
//! 2. [`restore_from_match`](PrefixCache::restore_from_match) → a fresh `KvPageTable` at `r'`; the
//!    engine prefills `tokens[r'..]`;
//! 3. [`save_tokens`](PrefixCache::save_tokens) at every chunk boundary (and at the
//!    end): swaps the request's duplicate append pages for the tree's,
//!    back-fills rolling snapshots into existing nodes, saves the new tail;
//! 4. [`evict_lru_leaves`](PrefixCache::evict_lru_leaves) under memory pressure (LRU leaves).
//!
//! No node locks: a request that restored from a node holds its own refs on
//! the shared pages (append) or a private copy (rolling), so evicting the
//! node never pulls memory from under a running request.
//!
//! A [`PrefixMatch`] names nodes by [`NodeId`] — arena slot + generation.
//! Any change to what a node covers (a split or an eviction) retires its id,
//! so `restore_from_match` checks only the adopted path: a match is stale only if
//! one of its required nodes changed (re-match and retry); unrelated churn
//! elsewhere in the tree leaves it valid.

#![allow(dead_code)]

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};

use hal_api::error::Result;

use super::kv_cache_manager::{KvCacheManager, KvPageTable, PrefixSegment};

/// Token id as the tree keys it (the scheduler's `TokenId`).
pub type TokenId = u32;

/// A node's identity: its arena slot and the slot's generation when the node
/// was placed there. A freed slot bumps its generation, so an old id never
/// aliases a later node (u64: no wrap-around to reason about).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct NodeId {
    index: u32,
    generation: u64,
}

/// The empty prefix — slot 0, never freed.
const ROOT: NodeId = NodeId { index: 0, generation: 0 };

/// The prefix index: one radix tree per namespace (model version / adapter /
/// position-encoding variant — KV from different namespaces never mixes).
pub struct PrefixCache {
    /// Tokens per tree step — `KvCacheManager::segment_alignment()`, fixed
    /// at construction. Every node boundary is a multiple of it.
    align: usize,
    /// One tree per namespace.
    trees: HashMap<String, RadixTree>,
    /// The LRU clock, shared across namespaces so eviction ranks globally.
    clock: u64,
}

/// One namespace's tree: a generational arena of nodes, `ROOT` in slot 0.
struct RadixTree {
    slots: Vec<Slot>,
    /// Indices of empty slots, reused before the arena grows.
    free: Vec<u32>,
}

/// One arena slot: the node living there (`None` = empty) and the slot's
/// current generation.
struct Slot {
    generation: u64,
    node: Option<Node>,
}

/// One tree node: an edge of tokens from its parent, and the segment that
/// covers exactly that edge's token range.
struct Node {
    /// Edge label — this node's tokens (length a multiple of `align`;
    /// empty for `ROOT`).
    tokens: Vec<TokenId>,
    /// Children keyed by their edge's FIRST page (`align` tokens).
    children: HashMap<Vec<TokenId>, NodeId>,
    parent: NodeId,
    /// The payload covering `[depth − tokens.len(), depth)`; `None` only for
    /// `ROOT`.
    seg: Option<PrefixSegment>,
    /// Token depth at this node's end.
    depth: usize,
    /// LRU stamp — refreshed by `find_prefix` and `save_tokens`.
    last_access: u64,
}

/// The result of [`PrefixCache::find_prefix`] — what the gateway's
/// `lookup` reports and its `reserve` later restores from.
pub struct PrefixMatch {
    namespace: String,
    /// Required restore path (`ROOT` excluded), ending at `reuse`.
    /// Changes to a matched suffix beyond `reuse` do not invalidate this path.
    path: Vec<NodeId>,
    /// Matched content length, aligned down to `align`.
    matched: usize,
    /// The joint reuse depth `r'` (`find_reuse_depth(path).joint()`) — the
    /// position all pools can resume from; `≤ matched`.
    reuse: usize,
}

impl PrefixMatch {
    /// The joint reuse depth `r'` — the scheduler's `ready_tokens`.
    pub fn reuse_tokens(&self) -> usize {
        self.reuse
    }

    /// The aligned content-match length (diagnostic; `≥ reuse_tokens`).
    pub fn matched_tokens(&self) -> usize {
        self.matched
    }
}

/// Where a walk down the tree stopped.
struct Walk {
    /// Fully matched nodes, root-to-leaf (`ROOT` excluded).
    path: Vec<NodeId>,
    /// Token depth reached by `path`.
    depth: usize,
    /// The child whose edge matched only partially, and the aligned depth
    /// inside it where the match ends (`> depth`).
    partial: Option<(NodeId, usize)>,
}

impl RadixTree {
    fn new() -> Self {
        let root = Node {
            tokens: Vec::new(),
            children: HashMap::new(),
            parent: ROOT,
            seg: None,
            depth: 0,
            last_access: 0,
        };
        Self { slots: vec![Slot { generation: 0, node: Some(root) }], free: Vec::new() }
    }

    /// The node `id` names, or `None` if it was freed or retired since.
    fn get(&self, id: NodeId) -> Option<&Node> {
        let slot = self.slots.get(id.index as usize)?;
        if slot.generation != id.generation {
            return None;
        }
        slot.node.as_ref()
    }

    /// The live node `id` names (an internal id must be live).
    fn node(&self, id: NodeId) -> &Node {
        self.get(id).expect("stale node id")
    }

    fn node_mut(&mut self, id: NodeId) -> &mut Node {
        let slot = &mut self.slots[id.index as usize];
        assert_eq!(slot.generation, id.generation, "stale node id");
        slot.node.as_mut().expect("stale node id")
    }

    /// Stores `node` in a recycled slot or a new one.
    fn add(&mut self, node: Node) -> NodeId {
        match self.free.pop() {
            Some(index) => {
                let slot = &mut self.slots[index as usize];
                slot.node = Some(node);
                NodeId { index, generation: slot.generation }
            }
            None => {
                self.slots.push(Slot { generation: 0, node: Some(node) });
                NodeId { index: (self.slots.len() - 1) as u32, generation: 0 }
            }
        }
    }

    /// Takes node `id` out of its slot and retires the id (generation + 1);
    /// the slot is free for reuse.
    fn take(&mut self, id: NodeId) -> Node {
        assert!(id != ROOT, "ROOT is never removed");
        let slot = &mut self.slots[id.index as usize];
        assert_eq!(slot.generation, id.generation, "stale node id");
        let node = slot.node.take().expect("stale node id");
        slot.generation += 1;
        self.free.push(id.index);
        node
    }

    /// Walks `tokens[..limit]` (`limit` a multiple of `align`) down from
    /// `ROOT`, one `align`-token page at a time.
    fn walk(&self, tokens: &[TokenId], limit: usize, align: usize) -> Walk {
        let mut walk = Walk { path: Vec::new(), depth: 0, partial: None };
        let mut cur = ROOT;
        while walk.depth + align <= limit {
            let key = &tokens[walk.depth..walk.depth + align];
            let Some(&child) = self.node(cur).children.get(key) else {
                break;
            };
            let edge = &self.node(child).tokens;
            let common = aligned_common(edge, &tokens[walk.depth..limit], align);
            if common < edge.len() {
                walk.partial = Some((child, walk.depth + common));
                break;
            }
            walk.path.push(child);
            walk.depth += edge.len();
            cur = child;
        }
        walk
    }

    /// Splits node `id` at token depth `at` (strictly inside its edge, a
    /// multiple of `align`) into an upper node `[start, at)` and a lower node
    /// `[at, end)` — BOTH under new ids, retiring `id` (any match through it
    /// is stale: what it named changed). Returns the upper node.
    fn split(&mut self, mgr: &KvCacheManager, id: NodeId, at: usize, align: usize) -> NodeId {
        let old = self.take(id);
        let start = old.depth - old.tokens.len();
        let (upper_seg, lower_seg) = mgr.split_segment(old.seg.expect("split of ROOT"), at);
        let mut upper_tokens = old.tokens;
        let lower_tokens = upper_tokens.split_off(at - start);
        let lower_key = lower_tokens[..align].to_vec();
        let upper_key = upper_tokens[..align].to_vec();

        let grandchildren: Vec<NodeId> = old.children.values().copied().collect();
        let lower = self.add(Node {
            tokens: lower_tokens,
            children: old.children,
            parent: ROOT, // set below, once the upper node exists
            seg: Some(lower_seg),
            depth: old.depth,
            last_access: old.last_access,
        });
        for child in grandchildren {
            self.node_mut(child).parent = lower;
        }
        let mut children = HashMap::new();
        children.insert(lower_key, lower);
        let upper = self.add(Node {
            tokens: upper_tokens,
            children,
            parent: old.parent,
            seg: Some(upper_seg),
            depth: at,
            last_access: old.last_access,
        });
        self.node_mut(lower).parent = upper;
        // Same first page as the retired node, so the upper node takes its
        // key in the parent.
        self.node_mut(old.parent).children.insert(upper_key, upper);
        upper
    }

    /// Detaches leaf `id` from its parent and frees it; returns its segment.
    fn remove_leaf(&mut self, id: NodeId, align: usize) -> PrefixSegment {
        let node = self.take(id);
        let key = node.tokens[..align].to_vec();
        self.node_mut(node.parent).children.remove(&key);
        node.seg.expect("remove of ROOT")
    }

    /// Whether `id` is a live non-root node without children.
    fn is_leaf(&self, id: NodeId) -> bool {
        match self.get(id) {
            Some(node) => id != ROOT && node.children.is_empty(),
            None => false,
        }
    }

    /// Ids of every live non-root node.
    fn live_ids(&self) -> Vec<NodeId> {
        let mut ids = Vec::new();
        for i in 1..self.slots.len() {
            let slot = &self.slots[i];
            if slot.node.is_some() {
                ids.push(NodeId { index: i as u32, generation: slot.generation });
            }
        }
        ids
    }
}

/// Length of the common prefix of `edge` and `rest`, aligned DOWN to `align`.
fn aligned_common(edge: &[TokenId], rest: &[TokenId], align: usize) -> usize {
    let n = edge.len().min(rest.len());
    let mut c = 0;
    while c < n && edge[c] == rest[c] {
        c += 1;
    }
    c / align * align
}

impl PrefixCache {
    /// An empty cache stepping at `align` tokens — pass the manager's
    /// [`segment_alignment`](KvCacheManager::segment_alignment).
    pub fn new(align: usize) -> Self {
        assert!(align > 0, "prefix alignment must be positive");
        Self { align, trees: HashMap::new(), clock: 0 }
    }

    /// Longest cached prefix of `tokens` in `namespace`, capped at
    /// `max_tokens`, aligned DOWN to `align` (a fork mid-page is matched to
    /// the page before it — the tail is recomputed into the request's own
    /// pages). If the aligned end falls inside an edge, that edge is SPLIT
    /// there ([`KvCacheManager::split_segment`]) so the path ends on a node
    /// boundary — a structural change only: no page is allocated or freed
    /// (it does retire the split node's id). The reuse depth is the manager's
    /// `find_reuse_depth(path).joint()`. Refreshes the path's LRU stamps.
    pub fn find_prefix(
        &mut self,
        mgr: &KvCacheManager,
        namespace: &str,
        tokens: &[TokenId],
        max_tokens: usize,
    ) -> PrefixMatch {
        let align = self.align;
        let limit = tokens.len().min(max_tokens) / align * align;
        let tree = self.trees.entry(namespace.to_string()).or_insert_with(RadixTree::new);
        let mut walk = tree.walk(tokens, limit, align);
        if let Some((child, at)) = walk.partial {
            walk.path.push(tree.split(mgr, child, at, align));
            walk.depth = at;
        }
        self.clock += 1;
        for &id in &walk.path {
            tree.node_mut(id).last_access = self.clock;
        }
        let mut segs = Vec::with_capacity(walk.path.len());
        for &id in &walk.path {
            segs.push(tree.node(id).seg.as_ref().expect("live node"));
        }
        let reuse = mgr.find_reuse_depth(&segs).joint();
        walk.path.retain(|&id| tree.node(id).depth <= reuse);
        PrefixMatch { namespace: namespace.to_string(), path: walk.path, matched: walk.depth, reuse }
    }

    /// A fresh page table at the match's reuse depth `r'`
    /// ([`KvCacheManager::restore_from_segments`] over the path, truncated to
    /// the nodes ending `≤ r'`). `Ok(None)` when the match is stale — one of
    /// the nodes it restores from was split or evicted since (its id
    /// retired): re-match and retry. `Err` is the manager's (e.g. OOM
    /// copying a rolling snapshot).
    pub fn restore_from_match(&self, mgr: &mut KvCacheManager, m: &PrefixMatch) -> Result<Option<KvPageTable>> {
        if m.reuse == 0 {
            return Ok(Some(mgr.new_page_table()));
        }
        let Some(tree) = self.trees.get(&m.namespace) else {
            return Ok(None);
        };
        let mut segs = Vec::new();
        for &id in &m.path {
            let Some(node) = tree.get(id) else {
                return Ok(None);
            };
            segs.push(node.seg.as_ref().expect("live node"));
        }
        let table = mgr.restore_from_segments(&segs)?;
        debug_assert_eq!(table.tokens(), m.reuse);
        Ok(Some(table))
    }

    /// Indexes the live sequence's KV up to `floor(state.tokens() / align)
    /// × align` (`tokens` = its token ids, at least that long). Call at every
    /// chunk boundary and at the end — a rolling snapshot can only be taken
    /// at the live frontier, so a skipped boundary loses it for good.
    ///
    /// Walking `tokens` down the tree:
    /// - an EXISTING node on the path: swap the request's duplicate append
    ///   pages for the node's ([`KvCacheManager::dedup_segment`]), then
    ///   back-fill pools still invalid there ([`KvCacheManager::fill_segment`]
    ///   — in practice a rolling snapshot at the live frontier). Dedup runs
    ///   first so snapshot allocation failure cannot retain these duplicates;
    /// - a fork inside an edge: split it at the aligned fork point (retires
    ///   the split node's id);
    /// - the uncovered tail: one new node via [`KvCacheManager::save_segment`].
    ///
    /// Must run at a step boundary (the dedup frees pages the just-finished
    /// step may still read on another stream — same contract as `reclaim`).
    pub fn save_tokens(
        &mut self,
        mgr: &mut KvCacheManager,
        namespace: &str,
        tokens: &[TokenId],
        state: &mut KvPageTable,
    ) -> Result<()> {
        self.save_tokens_with_snapshots(mgr, namespace, tokens, state, true)
    }

    /// Like [`Self::save_tokens`], with optional rolling snapshot capture.
    /// When the snapshot budget is exhausted, `false` still deduplicates and
    /// indexes full append pages. Existing rolling snapshots remain intact.
    /// A failed snapshot allocation can be retried with capture disabled;
    /// completed dedup and fills remain valid.
    pub fn save_tokens_with_snapshots(
        &mut self,
        mgr: &mut KvCacheManager,
        namespace: &str,
        tokens: &[TokenId],
        state: &mut KvPageTable,
        capture_rolling: bool,
    ) -> Result<()> {
        let align = self.align;
        let end = state.tokens() / align * align;
        assert!(tokens.len() >= end, "{} token ids for {end} cached tokens", tokens.len());
        self.clock += 1;
        let tree = self.trees.entry(namespace.to_string()).or_insert_with(RadixTree::new);
        let mut cur = ROOT;
        let mut depth = 0;
        while depth < end {
            let key = &tokens[depth..depth + align];
            let Some(&child) = tree.node(cur).children.get(key) else {
                // The uncovered tail: one new node.
                let seg = mgr.save_segment_with_snapshots(state, depth..end, capture_rolling)?;
                let id = tree.add(Node {
                    tokens: tokens[depth..end].to_vec(),
                    children: HashMap::new(),
                    parent: cur,
                    seg: Some(seg),
                    depth: end,
                    last_access: self.clock,
                });
                tree.node_mut(cur).children.insert(key.to_vec(), id);
                break;
            };
            let edge_len = tree.node(child).tokens.len();
            let common = aligned_common(&tree.node(child).tokens, &tokens[depth..end], align);
            let node = if common < edge_len { tree.split(mgr, child, depth + common, align) } else { child };
            mgr.dedup_segment(state, tree.node(node).seg.as_ref().expect("live node"))?;
            if capture_rolling {
                mgr.fill_segment(tree.node_mut(node).seg.as_mut().expect("live node"), state)?;
            }
            tree.node_mut(node).last_access = self.clock;
            depth = tree.node(node).depth;
            cur = node;
        }
        Ok(())
    }

    /// Evicts up to `max_nodes` least-recently-used LEAVES across all
    /// namespaces ([`KvCacheManager::release_segment`] each; a parent that
    /// becomes a leaf joins the candidates). Returns the number evicted. An
    /// evicted node's id retires, staling only the matches through it. The
    /// freed physical is the scheduler's separate `pool.reclaim`.
    pub fn evict_lru_leaves(&mut self, mgr: &mut KvCacheManager, max_nodes: usize) -> usize {
        self.evict_lru_leaves_inner(mgr, max_nodes, None)
    }

    /// Evicts cache leaves while keeping the nodes needed to restore `protected`.
    /// The matched suffix beyond its joint frontier remains evictable. Once
    /// restored, the request owns its pages and no exclusion is necessary.
    pub fn evict_lru_leaves_excluding(&mut self, mgr: &mut KvCacheManager, max_nodes: usize, protected: &PrefixMatch) -> usize {
        self.evict_lru_leaves_inner(mgr, max_nodes, Some(protected))
    }

    fn evict_lru_leaves_inner(&mut self, mgr: &mut KvCacheManager, max_nodes: usize, protected: Option<&PrefixMatch>) -> usize {
        let protected_nodes: HashSet<_> = protected.into_iter().flat_map(|m| m.path.iter().copied()).collect();
        let is_protected = |ns: &str, id: NodeId| protected.is_some_and(|m| m.namespace == ns) && protected_nodes.contains(&id);
        // Min-heap of (last_access, namespace, node) over current leaves.
        let mut heap = BinaryHeap::new();
        for (ns, tree) in &self.trees {
            for id in tree.live_ids() {
                if tree.is_leaf(id) && !is_protected(ns, id) {
                    heap.push(Reverse((tree.node(id).last_access, ns.clone(), id)));
                }
            }
        }
        let mut evicted = 0;
        while evicted < max_nodes {
            let Some(Reverse((_, ns, id))) = heap.pop() else {
                break;
            };
            let tree = self.trees.get_mut(&ns).expect("namespace present");
            let parent = tree.node(id).parent;
            mgr.release_segment(tree.remove_leaf(id, self.align));
            evicted += 1;
            if tree.is_leaf(parent) && !is_protected(&ns, parent) {
                heap.push(Reverse((tree.node(parent).last_access, ns, parent)));
            }
        }
        evicted
    }

    /// Releases every node (shutdown / namespace reset). The trees keep
    /// their (now empty) arenas so slot generations keep counting — an old
    /// match can never alias a node inserted afterwards.
    pub fn release_all(&mut self, mgr: &mut KvCacheManager) {
        for tree in self.trees.values_mut() {
            for id in tree.live_ids() {
                let node = tree.take(id);
                mgr.release_segment(node.seg.expect("non-root node"));
            }
            tree.node_mut(ROOT).children.clear();
        }
    }

    /// Number of nodes held (diagnostic; `ROOT`s excluded).
    pub fn num_nodes(&self) -> usize {
        let mut n = 0;
        for tree in self.trees.values() {
            n += tree.live_ids().len();
        }
        n
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use hal_api::backend::DeviceContext;
    use hal_api::dtype::DType;

    use super::*;
    use crate::kv_cache::test_ctx;
    use crate::kv_cache::{AppendCacheSpec, CacheSpec, KvCachePool, PartSpec, RollingCacheSpec, VmmManager};

    /// 1 layer, K/V of 1 head × 8 bf16 — a 16-token page is 512 B.
    fn kv() -> Vec<PartSpec> {
        let p = PartSpec { shape: vec![1, 8], dtype: DType::Bf16 };
        vec![p.clone(), p]
    }

    /// full (Append, 16-token pages), plus — when `hybrid` — swa (window 32)
    /// and state, both snapshotting at every frontier (gap 0). 16 pages each.
    fn manager(ctx: &Arc<dyn DeviceContext>, hybrid: bool) -> KvCacheManager {
        let mut specs: Vec<Arc<dyn CacheSpec>> = vec![Arc::new(AppendCacheSpec::new(1, 16, 1, kv()))];
        if hybrid {
            specs.push(Arc::new(RollingCacheSpec::new(32, 16, 1, kv(), 0)));
            specs.push(Arc::new(RollingCacheSpec::new(1, 1, 1, kv(), 0)));
        }
        let mut pools = Vec::new();
        for spec in specs {
            let vmm = VmmManager::new(ctx.clone(), 16 * 512, 1).unwrap();
            pools.push(KvCachePool::new(spec, vmm, ctx.default_stream().clone()).unwrap());
        }
        KvCacheManager::new(pools)
    }

    fn allocated(m: &KvCacheManager) -> usize {
        let mut n = 0;
        for pool in m.pools() {
            n += pool.allocated();
        }
        n
    }

    /// Token ids `base..base + n`.
    fn ids(base: u32, n: usize) -> Vec<TokenId> {
        let mut v = Vec::with_capacity(n);
        for i in 0..n {
            v.push(base + i as u32);
        }
        v
    }

    /// A runs `n` tokens and indexes them.
    fn run(m: &mut KvCacheManager, pc: &mut PrefixCache, tokens: &[TokenId]) -> KvPageTable {
        let mut t = m.new_page_table();
        m.allocate_tokens_page(&mut t, tokens.len()).unwrap();
        pc.save_tokens(m, "ns", tokens, &mut t).unwrap();
        t
    }

    /// Append-only: a fork at 40 matches down to the page boundary 32,
    /// splitting A's node there, and restores A's first two pages.
    #[test]
    fn fork_matches_to_page_boundary() {
        let Some(ctx) = test_ctx() else { return };
        let mut m = manager(&ctx, false);
        let mut pc = PrefixCache::new(m.segment_alignment());
        let a_tokens = ids(0, 64);
        let mut a = run(&mut m, &mut pc, &a_tokens);
        assert_eq!(pc.num_nodes(), 1);

        let mut b_tokens = ids(0, 40);
        b_tokens.extend(ids(1000, 40));
        let hit = pc.find_prefix(&m, "ns", &b_tokens, usize::MAX);
        assert_eq!((hit.matched_tokens(), hit.reuse_tokens()), (32, 32));
        assert_eq!(pc.num_nodes(), 2); // [0, 32) + [32, 64)

        let mut b = pc.restore_from_match(&mut m, &hit).unwrap().unwrap();
        assert_eq!(b.tokens(), 32);
        assert_eq!(b.pages(0), &a.pages(0)[..2]);

        m.release_tokens_page(&mut a);
        m.release_tokens_page(&mut b);
        pc.release_all(&mut m);
        assert_eq!(allocated(&m), 0);
    }

    /// Hybrid: after a split the rolling pools are invalid at 32, so B cold
    /// starts; B's insert at 32 back-fills the snapshots and swaps its
    /// duplicate append pages for A's — and C then reuses to 32.
    #[test]
    fn insert_backfills_and_dedups() {
        let Some(ctx) = test_ctx() else { return };
        let mut m = manager(&ctx, true);
        let mut pc = PrefixCache::new(m.segment_alignment());
        let mut a = run(&mut m, &mut pc, &ids(0, 64));

        let mut b_tokens = ids(0, 32);
        b_tokens.extend(ids(1000, 32));
        let hit = pc.find_prefix(&m, "ns", &b_tokens, usize::MAX);
        assert_eq!((hit.matched_tokens(), hit.reuse_tokens()), (32, 0));
        let mut b = pc.restore_from_match(&mut m, &hit).unwrap().unwrap();
        assert_eq!(b.tokens(), 0);

        m.allocate_tokens_page(&mut b, 32).unwrap(); // B recomputes [0, 32)
        let before = m.pools()[0].allocated();
        pc.save_tokens(&mut m, "ns", &b_tokens, &mut b).unwrap();
        assert_eq!(b.pages(0), &a.pages(0)[..2]); // duplicates swapped out
        assert_eq!(m.pools()[0].allocated(), before - 2);

        let c = pc.find_prefix(&m, "ns", &b_tokens[..48], usize::MAX);
        assert_eq!(c.reuse_tokens(), 32); // snapshots back-filled at 32

        m.release_tokens_page(&mut a);
        m.release_tokens_page(&mut b);
        pc.release_all(&mut m);
        assert_eq!(allocated(&m), 0);
    }

    #[test]
    fn joint_fallback_dedups_past_match_end_without_snapshots() {
        let Some(ctx) = test_ctx() else { return };
        for end in [64, 71] {
            let mut m = manager(&ctx, true);
            let mut pc = PrefixCache::new(m.segment_alignment());
            let tokens = ids(0, end);
            let mut a = run(&mut m, &mut pc, &tokens[..32]);
            m.allocate_tokens_page(&mut a, 16).unwrap();
            pc.save_tokens_with_snapshots(&mut m, "ns", &tokens, &mut a, false).unwrap();

            let hit = pc.find_prefix(&m, "ns", &tokens, usize::MAX);
            assert_eq!((hit.matched_tokens(), hit.reuse_tokens()), (48, 32));
            let mut b = pc.restore_from_match(&mut m, &hit).unwrap().unwrap();
            m.allocate_tokens_page(&mut b, end - 32).unwrap();
            assert_ne!(b.pages(0)[2], a.pages(0)[2]);
            let tail = b.pages(0)[3..].to_vec();
            let before: Vec<_> = m.pools().iter().map(|p| p.allocated()).collect();

            // The step ends past the matching prefix, possibly mid-page.
            pc.save_tokens_with_snapshots(&mut m, "ns", &tokens, &mut b, false).unwrap();
            assert_eq!(&b.pages(0)[..3], a.pages(0));
            assert_eq!(&b.pages(0)[3..], tail.as_slice());
            assert_eq!(m.pools()[0].allocated(), before[0] - 1);
            for (pool, before) in m.pools()[1..].iter().zip(&before[1..]) {
                assert_eq!(pool.allocated(), *before);
            }
            let next = pc.find_prefix(&m, "ns", &tokens, usize::MAX);
            assert_eq!((next.matched_tokens(), next.reuse_tokens()), (64, 32));

            m.release_tokens_page(&mut a);
            m.release_tokens_page(&mut b);
            pc.release_all(&mut m);
            assert_eq!(allocated(&m), 0);
        }
    }

    #[test]
    fn snapshot_oom_does_not_prevent_existing_page_dedup() {
        let Some(ctx) = test_ctx() else { return };
        // Enough append pages to fill the much larger rolling slots. Their
        // capacity may be rounded up by the device's VMM granularity.
        let specs: Vec<(Arc<dyn CacheSpec>, usize)> = vec![
            (Arc::new(AppendCacheSpec::new(1, 16, 1, kv())), 1024 * 512),
            (Arc::new(RollingCacheSpec::new(1, 1, 1, vec![PartSpec { shape: vec![16384], dtype: DType::F32 }], 16)), 2 * 65536),
        ];
        let pools = specs
            .into_iter()
            .map(|(spec, bytes)| {
                let vmm = VmmManager::new(ctx.clone(), bytes, 1).unwrap();
                KvCachePool::new(spec, vmm, ctx.default_stream().clone()).unwrap()
            })
            .collect();
        let mut m = KvCacheManager::new(pools);
        let mut pc = PrefixCache::new(m.segment_alignment());
        let tokens = ids(0, 48);
        let mut a = m.new_page_table();
        m.allocate_tokens_page(&mut a, 48).unwrap();
        pc.save_tokens_with_snapshots(&mut m, "ns", &tokens, &mut a, false).unwrap();
        let mut b = m.new_page_table();
        m.allocate_tokens_page(&mut b, 32).unwrap();
        let mut fillers = Vec::new();
        while m.pools()[1].allocated() < m.pools()[1].capacity() {
            let mut filler = m.new_page_table();
            m.allocate_tokens_page(&mut filler, 1).unwrap();
            fillers.push(filler);
        }
        let before = m.pools()[0].allocated();

        let err = pc.save_tokens(&mut m, "ns", &tokens, &mut b).unwrap_err();
        assert!(matches!(err, hal_api::error::KernelError::OutOfMemory { .. }));
        assert_eq!(b.pages(0), &a.pages(0)[..2]);
        assert_eq!(m.pools()[0].allocated(), before - 2);
        pc.save_tokens_with_snapshots(&mut m, "ns", &tokens, &mut b, false).unwrap();
        assert_eq!(pc.find_prefix(&m, "ns", &tokens, 32).reuse_tokens(), 0);

        for table in &mut fillers {
            m.release_tokens_page(table);
        }
        m.release_tokens_page(&mut a);
        m.release_tokens_page(&mut b);
        pc.release_all(&mut m);
        assert_eq!(allocated(&m), 0);
    }

    /// Chunked inserts build one node per chunk; re-visiting an existing node
    /// is a no-op for pages.
    #[test]
    fn chunked_insert_extends_the_path() {
        let Some(ctx) = test_ctx() else { return };
        let mut m = manager(&ctx, true);
        let mut pc = PrefixCache::new(m.segment_alignment());
        let tokens = ids(0, 64);
        let mut a = m.new_page_table();
        m.allocate_tokens_page(&mut a, 32).unwrap();
        pc.save_tokens(&mut m, "ns", &tokens, &mut a).unwrap();
        m.allocate_tokens_page(&mut a, 32).unwrap();
        let before = allocated(&m);
        pc.save_tokens(&mut m, "ns", &tokens, &mut a).unwrap();
        assert_eq!(pc.num_nodes(), 2);
        // Only the new node's rolling snapshots were added (2 swa + 1 state).
        assert_eq!(allocated(&m), before + 3);
        assert_eq!(pc.find_prefix(&m, "ns", &tokens, usize::MAX).reuse_tokens(), 64);
        assert_eq!(pc.find_prefix(&m, "ns", &tokens, 40).reuse_tokens(), 32); // capped

        m.release_tokens_page(&mut a);
        pc.release_all(&mut m);
        assert_eq!(allocated(&m), 0);
    }

    /// LRU leaves go first, parents follow once childless; eviction stales
    /// outstanding matches; namespaces never mix.
    #[test]
    fn evict_lru_leaves_and_stale_matches() {
        let Some(ctx) = test_ctx() else { return };
        let mut m = manager(&ctx, false);
        let mut pc = PrefixCache::new(m.segment_alignment());
        let mut a = run(&mut m, &mut pc, &ids(0, 64));
        let mut b_tokens = ids(0, 32);
        b_tokens.extend(ids(1000, 32));
        let mut b = run(&mut m, &mut pc, &b_tokens); // splits: [0,32) + two leaves
        assert_eq!(pc.num_nodes(), 3);
        assert_eq!(pc.find_prefix(&m, "other", &b_tokens, usize::MAX).matched_tokens(), 0);

        let hit = pc.find_prefix(&m, "ns", &b_tokens, usize::MAX); // refreshes B's leaf
        assert_eq!(pc.evict_lru_leaves(&mut m, 1), 1); // A's leaf is the oldest
        // Evicting a node off the match's path leaves the match valid.
        let mut c = pc.restore_from_match(&mut m, &hit).unwrap().expect("unrelated eviction");
        assert_eq!(c.tokens(), 64);
        assert_eq!(pc.find_prefix(&m, "ns", &ids(0, 64), usize::MAX).matched_tokens(), 32);

        assert_eq!(pc.evict_lru_leaves(&mut m, 10), 2); // B's leaf, then the now-childless root child
        assert_eq!(pc.num_nodes(), 0);
        assert!(pc.restore_from_match(&mut m, &hit).unwrap().is_none()); // its own nodes are gone
        m.release_tokens_page(&mut a);
        m.release_tokens_page(&mut b);
        m.release_tokens_page(&mut c);
        assert_eq!(allocated(&m), 0);
    }

    #[test]
    fn protected_eviction_keeps_joint_but_releases_matched_suffix() {
        let Some(ctx) = test_ctx() else { return };
        let mut m = manager(&ctx, true);
        let mut pc = PrefixCache::new(m.segment_alignment());
        let tokens = ids(0, 48);
        let mut a = run(&mut m, &mut pc, &tokens[..32]);
        m.allocate_tokens_page(&mut a, 16).unwrap();
        pc.save_tokens_with_snapshots(&mut m, "ns", &tokens, &mut a, false).unwrap();
        let mut other = run(&mut m, &mut pc, &ids(1000, 16));
        let hit = pc.find_prefix(&m, "ns", &tokens, usize::MAX);
        assert_eq!((hit.matched_tokens(), hit.reuse_tokens()), (48, 32));

        assert_eq!(pc.evict_lru_leaves_excluding(&mut m, usize::MAX, &hit), 2);
        assert_eq!(pc.num_nodes(), 1);
        let mut restored = pc.restore_from_match(&mut m, &hit).unwrap().expect("joint remains live");
        assert_eq!(restored.tokens(), 32);
        assert_eq!(restored.pages(0), &a.pages(0)[..2]);
        assert_eq!(pc.evict_lru_leaves_excluding(&mut m, 1, &hit), 0);

        m.release_tokens_page(&mut a);
        m.release_tokens_page(&mut other);
        m.release_tokens_page(&mut restored);
        pc.release_all(&mut m);
        assert_eq!(allocated(&m), 0);
    }

    /// A split retires the node it cuts: a match through that node is stale,
    /// a match through the new upper node is fine. Slot reuse never revives
    /// an old id.
    #[test]
    fn split_and_slot_reuse_stale_only_affected_matches() {
        let Some(ctx) = test_ctx() else { return };
        let mut m = manager(&ctx, false);
        let mut pc = PrefixCache::new(m.segment_alignment());
        let a_tokens = ids(0, 64);
        let mut a = run(&mut m, &mut pc, &a_tokens);
        let whole = pc.find_prefix(&m, "ns", &a_tokens, usize::MAX); // path: [0, 64)

        let mut b_tokens = ids(0, 32);
        b_tokens.extend(ids(1000, 32));
        let fork = pc.find_prefix(&m, "ns", &b_tokens, usize::MAX); // splits at 32
        assert!(pc.restore_from_match(&mut m, &whole).unwrap().is_none()); // [0, 64) was cut
        let mut b = pc.restore_from_match(&mut m, &fork).unwrap().expect("path through the new upper node");
        assert_eq!(b.tokens(), 32);

        // release_all frees every slot; new nodes reuse them under new generations.
        pc.release_all(&mut m);
        let mut a2 = run(&mut m, &mut pc, &a_tokens);
        assert!(pc.restore_from_match(&mut m, &fork).unwrap().is_none());

        m.release_tokens_page(&mut a);
        m.release_tokens_page(&mut b);
        m.release_tokens_page(&mut a2);
        pc.release_all(&mut m);
        assert_eq!(allocated(&m), 0);
    }
}
