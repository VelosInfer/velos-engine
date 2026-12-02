//! CacheSpec — the seam below which cache-type differences live
//! (`docs/kv-cache-design.md` step 2; reviewed decision: **data + behaviour
//! behind a trait, and the concrete type IS the family** — no separate
//! lifecycle tag).
//!
//! Shared data lives in [`CacheSpecCore`] (Rust's composition answer to a base
//! class); the two family structs embed it, and only their `CacheSpec`
//! behaviour differs.

#![allow(dead_code)]

use std::ops::Range;
use std::sync::Arc;

use hal_api::dtype::DType;

/// The index of a pool in both the model declaration and the rank's cache manager.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoolId(pub usize);

/// The pool's internal currency (design step 2): one cache page's id. The
/// page is the pool's allocation and accounting unit — `KvPageTable` holds
/// page ids, the index table maps them; its token coverage is
/// [`CacheSpecCore::page_tokens`].
pub type Page = u32;

/// Physical address indices for one semantic unit in a pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheSlot {
    pub page: Page,
    pub slot: u32,
}

/// One part of one layer's entry — 【K, V】, 【ck,cV】.
///
/// `shape` is ONE semantic unit's full tensor shape, outermost first — K/V:
/// `[kv_heads, head_dim]`; a GDN SSM state: `[v_heads, k_dim, v_dim]`; a
/// conv state: `[conv_dim, kernel − 1]`. Kept whole (not pre-multiplied) so
/// kernel strides can be derived from it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PartSpec {
    /// One semantic unit's shape, outermost dimension first.
    pub shape: Vec<usize>,
    /// Storage dtype.
    pub dtype: DType,
}

/// How the composition is ARRANGED in memory — the switchable layout axis.
/// The inventory (one layer's `parts`, replicated across `layers`) is the
/// same either way; only the offset arithmetic differs, so this is a plain
/// field on the spec, not a family behaviour.
///
/// This is the SPEC-side DECLARATION; pool construction maps it to the
/// runtime deployment descriptor (`Arc<dyn Layout>`, one implementation per
/// kind — see `build_layout`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LayoutKind {
    /// Each (layer, part) is a contiguous region of `capacity × stride`
    /// bytes, ordered layer 0's parts, layer 1's, ... — the kernel-ecosystem
    /// default (per-layer NHD strides are natural; FlashInfer-native).
    #[default]
    LayerMajor,
    /// All of one token's (layer, part) pieces are contiguous in a record;
    /// records are back to back — one contiguous extent per entry
    /// (single-range swap/evict; the envelope form). Requires the kernel to
    /// honour the resulting non-standard token/page strides (the pending
    /// GPU-verification item of `kv-cache-options.md`).
    TokenMajor,
}

/// The shared data every spec carries — the composition form of a "base
/// struct": the two granularities, the layer count, the composition, and the
/// layout kind, with the common accessors implemented once here.
///
/// All layers of a spec are HOMOGENEOUS (same parts). Layer heterogeneity
/// — different shapes or different granularities — is expressed by splitting
/// into separate specs / pools, which the granularity-separation rule
/// requires anyway (parts with different quanta cannot share an entry).
#[derive(Clone, PartialEq, Eq)]
pub struct CacheSpecCore {
    /// The SEMANTIC granularity, in TOKENS. Its meaning is fixed by the
    /// family: Append = tokens per compression unit, the materialisation
    /// boundary (1 = full, 4/128 = csa); Rolling = the eviction window
    /// (1 = state, W = swa's window size).
    pub ratio: usize,
    /// The ALLOCATION granularity — tokens per page, independent of `ratio`
    /// (vLLM's block_size, HAL's `page_size`): sets the index-table scale
    /// and the minimum allocation unit. For compressed types it MUST be an
    /// integer multiple of `ratio` (a page packs `page_tokens/ratio`
    /// compression units); for full (`ratio = 1`) any value works.
    pub page_tokens: usize,
    /// Number of layers this type covers; every layer holds the same parts.
    pub layers: usize,
    /// The composition of ONE SEMANTIC UNIT of one layer — replicated
    /// across `layers` and packed `page_tokens/ratio` per page. Parts must
    /// share the unit's granularity: co-allocated, co-freed, co-addressed
    /// (e.g. K/V, a state's conv and SSM tensors, data plus its
    /// quantization scale table).
    pub parts: Vec<PartSpec>,
    /// How the composition is arranged (see [`LayoutKind`]); default
    /// [`LayoutKind::LayerMajor`].
    pub layout: LayoutKind,
}

impl CacheSpecCore {
    /// The composition of one semantic unit of one layer.
    pub fn parts(&self) -> &[PartSpec] {
        &self.parts
    }

    /// The layer count (all layers homogeneous).
    pub fn layers(&self) -> usize {
        self.layers
    }

    /// The allocation granularity: tokens per page.
    pub fn page_tokens(&self) -> usize {
        self.page_tokens
    }

    /// The layout kind this spec asks for.
    pub fn layout(&self) -> LayoutKind {
        self.layout
    }

    /// Builds the core (LayerMajor default). Asserts only what holds for
    /// every family — positive granularities and layer count, a non-empty
    /// composition. The `page_tokens`-multiple-of-`ratio` constraint is
    /// Append's (Rolling's `ratio` is a window, not a per-page unit), so
    /// [`AppendCacheSpec::new`] asserts it.
    pub fn new(ratio: usize, page_tokens: usize, layers: usize, parts: Vec<PartSpec>) -> Self {
        assert!(ratio > 0 && page_tokens > 0 && layers > 0, "ratio, page_tokens and layers must be positive");
        assert!(!parts.is_empty(), "a cache spec needs at least one part");
        Self { ratio, page_tokens, layers, parts, layout: LayoutKind::default() }
    }
}

/// The family discriminant: which of the two growth behaviours this spec
/// implements — returned as a PURE query; the pool's `preserve` matches on
/// it (the pool's one branch) to pick share-vs-copy.
///
/// - `Append` — the pages ARE history: holders never write another
///   holder's pages, so adopting them is a re-`retain` (share, no copy);
/// - `Rolling` — the ring OVERWRITES: any holder that advances writes
///   into its ring pages, so a COPY is the only way to keep a source
///   pristine and a holder private.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    /// Growing: data is history — share.
    Append,
    /// Rolling: overwrite in place — copy.
    Rolling,
}

/// One cache type's self-description: **data + the behaviour that interprets
/// it**. `KvCachePool` calls these methods and holds no family knowledge —
/// full / compressed / state semantics stay below this interface, and WHICH
/// family a spec is, is carried by its concrete type (no separate tag).
///
/// Pools store the spec as `Arc<dyn CacheSpec>`, so the handle also clones
/// out to whoever derives facts (kernel operand shapes, budgets) without
/// borrow conflicts.
pub trait CacheSpec: Send + Sync {
    /// Storage geometry shared by the model declaration and the allocated pool.
    fn core(&self) -> &CacheSpecCore;

    /// Apply the engine's checkpoint cadence when deploying this storage.
    fn with_checkpoint_gap(self: Arc<Self>, gap: usize) -> Arc<dyn CacheSpec>;

    /// Logical page and in-page unit for a token position (including a partial
    /// compression unit). The request's page table supplies the physical page.
    fn token_location(&self, position: usize) -> (usize, usize);

    /// The conversion behaviour: pages a sequence of `seq_len` tokens
    /// needs. `seq_len` is the CUMULATIVE length (target state), not a
    /// delta — the tail-page case makes delta arithmetic wrong (a 16-token
    /// page holding 4 tokens needs 0 new pages for 2 more tokens).
    /// - `AppendCacheSpec`: `ceil(seq_len / page_tokens)`;
    /// - `RollingCacheSpec`: `ceil(min(seq_len, ratio) / page_tokens)` —
    ///   only the last `ratio` tokens (the window) are kept, so the ring
    ///   saturates at `ceil(ratio / page_tokens)` pages (state: 1).
    fn pages_for(&self, seq_len: usize) -> usize;

    /// The composition of ONE layer (all layers homogeneous — heterogeneous
    /// layers split into separate specs/pools). Parts must share the entry's
    /// granularity (ratio): co-allocated, co-freed, co-addressed; parts with
    /// DIFFERENT granularities (fine KV vs compressed history) are different
    /// CacheSpecs / different pools.
    fn parts(&self) -> &[PartSpec] {
        self.core().parts()
    }

    /// How many layers this type covers.
    fn layers(&self) -> usize {
        self.core().layers()
    }

    /// Semantic units packed per page — the layout's packing density
    /// (what `build_layout` needs; the raw `page_tokens`/`ratio` pair is
    /// family knowledge: Append = `page_tokens / ratio`; Rolling decides
    /// per sub-form — token units for swa, one whole-sequence cell for
    /// state). Derived, like [`Self::pages_for`]: how it comes about stays
    /// below this trait.
    fn units_per_page(&self) -> usize;

    /// The growth behaviour (see [`Family`]) — a PURE query: the pool's
    /// `preserve` matches on it to pick share-vs-copy. Never shapes data.
    fn family(&self) -> Family;

    /// The checkpoint UNIT in tokens: a prefix node ending at a positive
    /// multiple of it can restore this type exactly. Append = `page_tokens`
    /// (fixed — a whole page; a csa page is a whole number of compression
    /// units, so its boundary is also a materialisation boundary); Rolling
    /// = its configurable `checkpoint_gap` (0 = every depth). Different
    /// types may use different units; the joint reuse point is wherever all
    /// of them coincide (see `KvCacheManager::find_reuse_depth`).
    fn checkpoint_unit(&self) -> usize;

    /// What a prefix node covering `span` holds for this type: `(pages,
    /// valid)` — `pages` indexes the sequence's owned pages (fill order),
    /// `valid` says whether `span.end` is a depth this type can be restored
    /// at. The two are separate: an Append node may hold pages yet be
    /// invalid (its end falls inside a page). `tokens` is the live
    /// sequence's cached length.
    /// - `AppendCacheSpec`: the pages FILLED inside the span,
    ///   `start/pt .. end/pt` — each page belongs to the node in which it
    ///   becomes full, so consecutive nodes concatenate to exactly the
    ///   prefix's full pages and no partial page is ever held; valid iff
    ///   `span.end` is a multiple of `page_tokens`;
    /// - `RollingCacheSpec`: the whole ring, only when `span.end` is a
    ///   checkpoint AND the live frontier (`span.end == tokens` — a ring
    ///   cannot be read back in time); otherwise no pages and invalid.
    fn get_segment_payload(&self, span: Range<usize>, tokens: usize) -> (Range<usize>, bool);

    /// How the composition is arranged in memory (see [`LayoutKind`]).
    fn layout(&self) -> LayoutKind {
        self.core().layout()
    }
}

/// The growing family: data is history — append-only, prefix-cacheable
/// as-is, its checkpoint unit fixed at one page. `ratio` is the compression
/// granularity (semantic, the materialisation boundary): 1 = full, 4/128 =
/// csa; `page_tokens` the allocation granularity (k × ratio).
#[derive(Clone)]
pub struct AppendCacheSpec {
    /// Shared data (composition).
    pub core: CacheSpecCore,
}

/// The rolling family: a ring covering the last `ratio` tokens, overwritten
/// as the sequence advances — boundaries (sequence end / eviction / next
/// agent turn / speculative rollback) must checkpoint the current ring, or
/// the rolling history is lost and prefix reuse fails (recompute =
/// re-prefill). `ratio` is the eviction window in tokens: 1 = state
/// (whole-sequence cell), W = swa's window size; the ring spans
/// `ceil(ratio / page_tokens)` pages.
#[derive(Clone)]
pub struct RollingCacheSpec {
    /// Shared data (composition).
    pub core: CacheSpecCore,
    /// The snapshot CADENCE in tokens (0 = every depth): a snapshot copies
    /// the whole ring, so a larger gap trades fewer copies for a longer
    /// bounded replay (`matched − r'`).
    pub checkpoint_gap: usize,
}

impl AppendCacheSpec {
    /// Builds the spec; `parts` is ONE semantic unit's composition (K/V,
    /// compressed aggregates, ...), replicated across `layers` and packed
    /// `page_tokens/ratio` per page. Asserts the granularity constraint:
    /// `page_tokens` is an integer multiple of `ratio` (a page packs whole
    /// compression units).
    pub fn new(ratio: usize, page_tokens: usize, layers: usize, parts: Vec<PartSpec>) -> Self {
        assert!(
            ratio > 0 && page_tokens % ratio == 0,
            "page_tokens ({page_tokens}) must be a multiple of ratio ({ratio})"
        );
        Self { core: CacheSpecCore::new(ratio, page_tokens, layers, parts) }
    }
}

impl RollingCacheSpec {
    /// Builds the spec; `parts` is ONE semantic unit's composition (K/V per
    /// token for swa, the state tensor for state), replicated across
    /// `layers`. **Convention: the state form passes `ratio = 1,
    /// page_tokens = 1`** — its token axis degenerates (one whole-sequence
    /// cell per page); it makes the family's
    /// [`units_per_page`](CacheSpec::units_per_page) uniformly
    /// `page_tokens`. `checkpoint_gap`: see the field.
    pub fn new(
        ratio: usize,
        page_tokens: usize,
        layers: usize,
        parts: Vec<PartSpec>,
        checkpoint_gap: usize,
    ) -> Self {
        Self { core: CacheSpecCore::new(ratio, page_tokens, layers, parts), checkpoint_gap }
    }
}

impl CacheSpec for AppendCacheSpec {
    fn with_checkpoint_gap(self: Arc<Self>, _gap: usize) -> Arc<dyn CacheSpec> {
        self
    }
    fn core(&self) -> &CacheSpecCore {
        &self.core
    }
    fn token_location(&self, position: usize) -> (usize, usize) {
        let page_tokens = self.core.page_tokens;
        (position / page_tokens, (position % page_tokens) / self.core.ratio)
    }
    fn pages_for(&self, seq_len: usize) -> usize {
        seq_len.div_ceil(self.core.page_tokens)
    }
    fn units_per_page(&self) -> usize {
        self.core.page_tokens / self.core.ratio
    }
    fn family(&self) -> Family {
        Family::Append
    }
    fn checkpoint_unit(&self) -> usize {
        self.core.page_tokens
    }
    fn get_segment_payload(&self, span: Range<usize>, _tokens: usize) -> (Range<usize>, bool) {
        // Pages are history: any past span can be captured, not just the frontier.
        let pt = self.core.page_tokens;
        let valid = span.end > 0 && span.end % pt == 0;
        (span.start / pt..span.end / pt, valid)
    }
}

impl CacheSpec for RollingCacheSpec {
    fn with_checkpoint_gap(mut self: Arc<Self>, gap: usize) -> Arc<dyn CacheSpec> {
        Arc::make_mut(&mut self).checkpoint_gap = gap;
        self
    }
    fn core(&self) -> &CacheSpecCore {
        &self.core
    }
    fn token_location(&self, position: usize) -> (usize, usize) {
        let page_tokens = self.core.page_tokens;
        let ring_pages = self.core.ratio.div_ceil(page_tokens);
        ((position / page_tokens) % ring_pages, position % page_tokens)
    }
    fn pages_for(&self, seq_len: usize) -> usize {
        seq_len.min(self.core.ratio).div_ceil(self.core.page_tokens)
    }
    fn units_per_page(&self) -> usize {
        // swa (token entries) and state (page_tokens == 1 by convention) unify on it.
        self.core.page_tokens
    }
    fn family(&self) -> Family {
        Family::Rolling
    }
    fn checkpoint_unit(&self) -> usize {
        self.checkpoint_gap
    }
    fn get_segment_payload(&self, span: Range<usize>, tokens: usize) -> (Range<usize>, bool) {
        let gap = self.checkpoint_gap;
        let on_cadence = span.end > 0 && (gap == 0 || span.end % gap == 0);
        if on_cadence && span.end == tokens {
            (0..self.pages_for(span.end), true)
        } else {
            (0..0, false)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kv() -> Vec<PartSpec> {
        let p = PartSpec { shape: vec![2, 8], dtype: DType::Bf16 };
        vec![p.clone(), p]
    }

    /// Append pages grow without bound; the tail page absorbs tokens.
    #[test]
    fn append_pages_for_is_ceil() {
        let full = AppendCacheSpec::new(1, 16, 4, kv());
        assert_eq!(full.pages_for(0), 0);
        assert_eq!(full.pages_for(1), 1);
        assert_eq!(full.pages_for(16), 1);
        assert_eq!(full.pages_for(17), 2);
        assert_eq!(full.units_per_page(), 16);
        assert_eq!(full.family(), Family::Append);
        assert_eq!(full.layout(), LayoutKind::LayerMajor);
        assert_eq!(full.layers(), 4);
        assert_eq!(full.parts().len(), 2);

        // csa: 4 tokens per compression unit, 16-token page packs 4 units.
        let csa = AppendCacheSpec::new(4, 16, 4, kv());
        assert_eq!(csa.units_per_page(), 4);
        assert_eq!(csa.pages_for(100), 7);
    }

    /// Rolling pages saturate at the window's page count.
    #[test]
    fn rolling_pages_for_saturates() {
        // swa: window 64 tokens / 16-token pages = 4-page ring.
        let swa = RollingCacheSpec::new(64, 16, 2, kv(), 32);
        assert_eq!(swa.pages_for(0), 0);
        assert_eq!(swa.pages_for(17), 2);
        assert_eq!(swa.pages_for(64), 4);
        assert_eq!(swa.pages_for(10_000), 4);
        assert_eq!(swa.units_per_page(), 16);
        assert_eq!(swa.family(), Family::Rolling);
        assert_eq!(swa.checkpoint_unit(), 32);

        // state: one whole-sequence cell.
        let state = RollingCacheSpec::new(1, 1, 2, kv(), 0);
        assert_eq!(state.pages_for(10_000), 1);
        assert_eq!(state.units_per_page(), 1);

        // A window that is not a page multiple rounds the ring up.
        assert_eq!(RollingCacheSpec::new(40, 16, 1, kv(), 0).pages_for(1000), 3);
    }

    #[test]
    #[should_panic(expected = "multiple of ratio")]
    fn append_rejects_partial_compression_unit() {
        AppendCacheSpec::new(3, 16, 1, kv());
    }

    /// Append holds the pages filled inside the span and is valid only on a
    /// page boundary; Rolling holds the whole ring, at its cadence on the
    /// live frontier only.
    #[test]
    fn segment_payload_and_validity() {
        let full = AppendCacheSpec::new(1, 16, 1, kv());
        assert_eq!(full.checkpoint_unit(), 16);
        assert_eq!(full.get_segment_payload(32..64, 100), (2..4, true));
        assert_eq!(full.get_segment_payload(0..20, 100), (0..1, false)); // page 1 not full yet
        assert_eq!(full.get_segment_payload(20..48, 100), (1..3, true)); // page 1 belongs here
        assert_eq!(full.get_segment_payload(20..30, 100), (1..1, false)); // inside one page

        let swa = RollingCacheSpec::new(32, 16, 1, kv(), 48);
        assert_eq!(swa.get_segment_payload(64..96, 96), (0..2, true));
        assert_eq!(swa.get_segment_payload(64..96, 100), (0..0, false)); // not the frontier
        assert_eq!(swa.get_segment_payload(64..80, 80), (0..0, false)); // off cadence
    }
}
