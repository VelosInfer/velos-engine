//! Neural-net composition core + the reusable block pool.
//!
//! - [`Module`] is the one engine-side abstraction (module bodies call
//!   `hal_api::Executor` directly); [`Ctx`] is the ambient side context and
//!   [`Inputs`] the per-forward inputs.
//! - [`Model`] is an ordered stack of layers — a layer is just a `Module`, so
//!   the wiring inside it (norm, residual, sub-layer order) lives in the block.
//! - [`blocks`] is the **pool** of reusable blocks (gated attention, the
//!   decoder layer, MLP, `QkvPrepare`, the helpers) the model families in
//!   [`crate::models`] assemble.

pub mod blocks;
mod batch;
mod kv_meta;
mod model;
mod module;
mod parallel;
mod prefill_plan;
mod segment;
mod stage;

pub use batch::ForwardBatch;
pub use kv_meta::KvMeta;
pub use model::{Model, PostProcess};
pub use module::{CacheSlot, Ctx, Inputs, KvCacheInputs, LayerKv, LinearAttnInputs, LinearLayerState, Module};
pub use parallel::ParallelSpec;
pub use prefill_plan::PrefillPlan;
pub use segment::{Eager, Enter, ExecuteType, OUT, Replay, run_segments};
pub(crate) use stage::stage;
