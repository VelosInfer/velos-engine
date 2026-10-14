//! CacheSpec — the seam below which cache-type differences live
//! (`docs/kv-cache-design.md` step 2; reviewed decision: **data + behaviour
//! behind a trait, and the concrete type IS the family** — no separate
//! lifecycle tag).
//!
//! Shared data lives in [`CacheSpecCore`] (Rust's composition answer to a base
//! class); the two family structs embed it, and only their `CacheSpec`
//! behaviour differs.
//!
//! Interface skeleton only — every body is `todo!()` pending review.

#![allow(dead_code)]
#![allow(unused_variables)]  // skeleton: todo!() bodies do not read params yet

use hal_api::dtype::DType;

/// The pool's internal currency (design step 2): one cache page's id. The
/// page is the pool's allocation and accounting unit — `KvPageTable` holds
/// page ids, the index table maps them; its token coverage is
/// [`CacheSpecCore::page_tokens`].
pub type Page = u32;

/// One part of one layer's entry — 【K, V】, 【ck,cV】.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PartSpec {
    /// Attention (or state) heads in this part.
    pub heads: usize,
    /// Per-head dimension.
    pub head_dim: usize,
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
pub struct CacheSpecCore {
    /// The SEMANTIC granularity — tokens per compression unit. Its meaning
    /// is fixed by the family: Append = the materialisation boundary
    /// (1 = full, 4/128 = csa); Rolling = the ring size in PAGES
    /// (1 = state, W/page_tokens = swa's window of W tokens).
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
    /// The snapshot CADENCE — minimum NEW TOKENS since this type's last
    /// checkpoint to re-snapshot (0 = every boundary): the knob that
    /// bounds the replay cost (`matched − r'`). Cost-structure-tied, hence
    /// per-type: an Append snapshot is free (re-`retain`) → gap 0; a
    /// Rolling snapshot copies the whole ring (swa's is window-sized) → a
    /// positive gap trades copy frequency for bounded replay length.
    pub checkpoint_gap: usize,
}

impl CacheSpecCore {
    /// The composition of one semantic unit of one layer.
    pub fn parts(&self) -> &[PartSpec] {
        todo!("interface review pending")
    }

    /// The layer count (all layers homogeneous).
    pub fn layers(&self) -> usize {
        todo!("interface review pending")
    }

    /// The allocation granularity: tokens per page.
    pub fn page_tokens(&self) -> usize {
        todo!("interface review pending")
    }

    /// The layout kind this spec asks for.
    pub fn layout(&self) -> LayoutKind {
        todo!("interface review pending")
    }

    /// The snapshot cadence (see the field docs).
    pub fn checkpoint_gap(&self) -> usize {
        todo!("interface review pending")
    }

    /// Builds the core (LayerMajor default). Asserts the granularity
    /// constraint: compressed types need `page_tokens` to be an integer
    /// multiple of `ratio`.
    pub fn new(
        ratio: usize,
        page_tokens: usize,
        layers: usize,
        parts: Vec<PartSpec>,
        checkpoint_gap: usize,
    ) -> Self {
        todo!("interface review pending")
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
    /// The conversion behaviour: pages a sequence of `seq_len` tokens
    /// needs. `seq_len` is the CUMULATIVE length (target state), not a
    /// delta — the tail-page case makes delta arithmetic wrong (a 16-token
    /// page holding 4 tokens needs 0 new pages for 2 more tokens).
    /// - `AppendCacheSpec`: `ceil(seq_len / page_tokens)`;
    /// - `RollingCacheSpec`: `min(ceil(seq_len / page_tokens), ratio)` —
    ///   the ring saturates at `ratio` pages (ratio = 1 is state).
    fn pages_for(&self, seq_len: usize) -> usize;

    /// The composition of ONE layer (all layers homogeneous — heterogeneous
    /// layers split into separate specs/pools). Parts must share the entry's
    /// granularity (ratio): co-allocated, co-freed, co-addressed; parts with
    /// DIFFERENT granularities (fine KV vs compressed history) are different
    /// CacheSpecs / different pools.
    fn parts(&self) -> &[PartSpec];

    /// How many layers this type covers.
    fn layers(&self) -> usize;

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

    /// The snapshot cadence — what the manager reads per pool to decide
    /// refresh-or-carry at a boundary (see [`CacheSpecCore::checkpoint_gap`]).
    fn checkpoint_gap(&self) -> usize;

    /// How the composition is arranged in memory (see [`LayoutKind`]).
    fn layout(&self) -> LayoutKind;
}

/// The growing family: data is history — append-only, prefix-cacheable
/// as-is, no checkpoint needed. `ratio` is the compression granularity
/// (semantic, the materialisation boundary): 1 = full, 4/128 = csa;
/// `page_tokens` the allocation granularity (k × ratio).
pub struct AppendCacheSpec {
    /// Shared data (composition).
    pub core: CacheSpecCore,
}

/// The rolling family: a ring of `ratio` PAGES, overwritten as the
/// sequence advances — boundaries (sequence end / eviction / next agent
/// turn / speculative rollback) must checkpoint the current ring, or the
/// rolling history is lost and prefix reuse fails (recompute = re-prefill).
/// `ratio` is the ring size in pages: 1 = state (whole-sequence cell),
/// W/page_tokens = swa's window of W tokens.
pub struct RollingCacheSpec {
    /// Shared data (composition).
    pub core: CacheSpecCore,
}

impl AppendCacheSpec {
    /// Builds the spec; `parts` is ONE semantic unit's composition (K/V,
    /// compressed aggregates, ...), replicated across `layers` and packed
    /// `page_tokens/ratio` per page. `checkpoint_gap` is normally 0 here —
    /// an append snapshot is a free re-`retain`, so every boundary is
    /// worth one.
    pub fn new(
        ratio: usize,
        page_tokens: usize,
        layers: usize,
        parts: Vec<PartSpec>,
        checkpoint_gap: usize,
    ) -> Self {
        todo!("interface review pending")
    }
}

impl RollingCacheSpec {
    /// Builds the spec; `parts` is ONE semantic unit's composition (K/V per
    /// token for swa, the state tensor for state), replicated across
    /// `layers`. **Convention: the state form passes `page_tokens = 1`** —
    /// its token axis degenerates (one whole-sequence cell per page), and
    /// this is also what distinguishes state from a one-page-ring swa
    /// (`ratio == 1` for both); it makes the family's
    /// [`units_per_page`](CacheSpec::units_per_page) uniformly
    /// `page_tokens`.
    ///
    /// `checkpoint_gap` is the copy-frequency/replay-length trade: a
    /// rolling snapshot copies the whole ring, so a positive gap pays
    /// fewer copies for a longer bounded replay (`matched − r'`).
    pub fn new(
        ratio: usize,
        page_tokens: usize,
        layers: usize,
        parts: Vec<PartSpec>,
        checkpoint_gap: usize,
    ) -> Self {
        todo!("interface review pending")
    }
}

impl CacheSpec for AppendCacheSpec {
    fn pages_for(&self, seq_len: usize) -> usize {
        todo!("interface review pending") // ceil(seq_len / core.page_tokens)
    }
    fn parts(&self) -> &[PartSpec] {
        todo!("interface review pending") // forward to core.parts()
    }
    fn layers(&self) -> usize {
        todo!("interface review pending") // forward to core.layers()
    }
    fn units_per_page(&self) -> usize {
        todo!("interface review pending") // core.page_tokens / core.ratio
    }
    fn family(&self) -> Family {
        todo!("interface review pending") // Family::Append
    }
    fn checkpoint_gap(&self) -> usize {
        todo!("interface review pending") // forward to core.checkpoint_gap (0 — snapshots are free)
    }
    fn layout(&self) -> LayoutKind {
        todo!("interface review pending") // forward to core.layout()
    }
}

impl CacheSpec for RollingCacheSpec {
    fn pages_for(&self, seq_len: usize) -> usize {
        todo!("interface review pending") // min(ceil(seq_len / core.page_tokens), core.ratio)
    }
    fn parts(&self) -> &[PartSpec] {
        todo!("interface review pending") // forward to core.parts()
    }
    fn layers(&self) -> usize {
        todo!("interface review pending") // forward to core.layers()
    }
    fn units_per_page(&self) -> usize {
        todo!("interface review pending") // core.page_tokens — swa (token entries) and state (page_tokens == 1 by convention) unify on it
    }
    fn family(&self) -> Family {
        todo!("interface review pending") // Family::Rolling
    }
    fn checkpoint_gap(&self) -> usize {
        todo!("interface review pending") // forward to core.checkpoint_gap — the copy-frequency/​replay-length trade
    }
    fn layout(&self) -> LayoutKind {
        todo!("interface review pending") // forward to core.layout()
    }
}
