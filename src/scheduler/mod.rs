//! 调度层：请求/批次/预算的逻辑合同与 SchedulerCore。
//!
//! 本模块只依赖标准库，不得引用 `kv_cache` / `nn` / `hal_api`。
//! Engine 侧通过 [`ContextCacheManager`] 与 [`WorkerExecutor`] 两个 trait
//! 的适配器接入（后续放在组合根，不在本模块内）。
//! 详细语义见 `docs/scheduler-design.md`。

#![forbid(unsafe_code)]

pub mod cache;
pub mod policy;
pub mod scheduler_core;
pub mod types;
pub mod worker;

pub use cache::{ContextCacheManager, LookupError};
pub use policy::{CandidateSource, SchedulingPolicy};
pub use scheduler_core::*;
pub use types::PendingTokens;
pub use worker::{InFlight, WorkerCapabilities, WorkerExecutor};
