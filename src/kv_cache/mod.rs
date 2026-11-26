//! KV cache (`docs/kv-cache-design.md`).
//!
//! Five units:
//!
//! - [`cache_spec`]: the seam below which cache-type differences live —
//!   two concrete implementations, `AppendCacheSpec` (growing family;
//!   ratio = compression granularity) and `RollingCacheSpec` (rolling
//!   family; ratio = window). The concrete type IS the family; no separate
//!   lifecycle tag;
//! - [`vmm`]: the step-1 physical layer — one `VmmManager` per pool over the
//!   device context's VMM; `new` reserves + pre-commits, `ensure`/`reclaim`
//!   speak VA ranges only (the caller never sees MappingUnits);
//! - [`kv_cache_pool`]: the uniform interpreter — calls the spec interface,
//!   holds no type or family knowledge; the page-deployment descriptor
//!   ([`Layout`](kv_cache_pool::Layout)) is likewise one-impl-per-arrangement
//!   behind a trait;
//! - [`kv_cache_manager`]: the type table IS the pool list, plus the
//!   per-sequence `KvPageTable` — family-blind like everything else;
//! - [`prefix_cache`]: the prefix-sharing index above the manager — a
//!   radix tree per namespace at the page quantum, topology only (pages and
//!   reuse depth stay in the manager).

mod cache_spec;
mod context;
mod kv_cache_manager;
mod kv_cache_pool;
mod prefix_cache;
mod vmm;

pub use cache_spec::{
    AppendCacheSpec, CacheSpec, CacheSpecCore, Family, LayoutKind, PartSpec, RollingCacheSpec, Page,
};
pub use context::{
    AllocateOutcome, CacheConstraints, CacheError, CacheResult, ContextCache, KvContext, PrefixHit, Span,
};
pub use kv_cache_manager::{KvCacheManager, KvPageTable, PrefixSegment, ReuseFrontier};
pub use kv_cache_pool::{
    build_layout, KvCachePool, LayerMajorLayout, Layout, Operand, TokenMajorLayout,
};
pub use prefix_cache::{PrefixCache, PrefixMatch};
pub use vmm::VmmManager;

/// Opens the selected backend's first device for kv_cache tests, or `None`
/// (with a note) when this host has no device or the device offers no VMM.
#[cfg(test)]
fn test_ctx() -> Option<std::sync::Arc<dyn hal_api::backend::DeviceContext>> {
    crate::register();
    let backend = hal_api::Registry::global().select_best().ok()?;
    let device = *backend.devices().unwrap_or_default().first()?;
    let ctx = backend.open(device).ok()?;
    if ctx.virtual_memory().is_none() {
        eprintln!("device has no VMM; skipping");
        return None;
    }
    Some(ctx)
}

// State bindings must use the same byte packing as the pools.
pub(crate) use kv_cache_pool::unit_bytes as part_bytes;
