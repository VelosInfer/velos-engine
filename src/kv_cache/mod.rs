//! KV cache — interface skeleton under review (`docs/kv-cache-design.md`).
//!
//! Three review units, bodies deferred (`todo!()`) until the interface
//! review concludes:
//!
//! - [`cache_spec`]: the seam below which cache-type differences live —
//!   two concrete implementations, `AppendCacheSpec` (growing family;
//!   ratio = compression granularity) and `RollingCacheSpec` (rolling
//!   family; ratio = window). The concrete type IS the family; no separate
//!   lifecycle tag;
//! - [`kv_cache_pool`]: the uniform interpreter — calls the spec interface,
//!   holds no family knowledge;
//! - [`kv_cache_manager`]: the type table (`CacheType`) + the only family
//!   dispatch (execution needs the per-sequence ledger).

mod cache_spec;
mod kv_cache_manager;
mod kv_cache_pool;

pub use cache_spec::{
    AppendCacheSpec, CacheSpec, CacheSpecCore, Family, LayoutKind, PartSpec, RollingCacheSpec, Page,
};
pub use kv_cache_manager::{KvCacheManager, KvPageTable};
pub use kv_cache_pool::{MemBacking, KvCachePool, Layout};
