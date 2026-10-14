//! KV cache — interface skeleton under review (`docs/kv-cache-design.md`).
//!
//! Four review units, bodies deferred (`todo!()`) until the interface
//! review concludes:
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
//!   per-sequence `KvPageTable` — family-blind like everything else.

mod cache_spec;
mod kv_cache_manager;
mod kv_cache_pool;
mod vmm;

pub use cache_spec::{
    AppendCacheSpec, CacheSpec, CacheSpecCore, Family, LayoutKind, PartSpec, RollingCacheSpec, Page,
};
pub use kv_cache_manager::{KvCacheManager, KvPageTable, PrefixSegment, ReuseFrontier};
pub use kv_cache_pool::{
    build_layout, KvCachePool, LayerMajorLayout, Layout, Operand, TokenMajorLayout,
};
pub use vmm::VmmManager;
