//! Neural-net composition core + the reusable block pool.
//!
//! - A [`Module`] owns an ordered sequence of executable [`Segment`]s.
//!   [`Ctx`] is the ambient side context and
//!   [`Inputs`] the per-forward inputs.
//! - [`Model`] is an ordered stack of layers — a layer is just a `Module`, so
//!   the wiring inside it (norm, residual, sub-layer order) lives in the block.
//! - [`blocks`] is the **pool** of reusable blocks (gated attention, the
//!   decoder layer, MLP, `QkvPrepare`, the helpers) the model families in
//!   [`crate::models`] assemble.

pub mod blocks;
mod batch;
mod kv_binding;
mod kv_meta;
mod model;
mod model_instance;
mod module;
mod parallel;
mod prefill_plan;
mod segment;
mod stage;
mod step_meta;

pub use batch::ForwardBatch;
pub use kv_binding::{BlockTableSpec, RequestSlotSpec, KvBinding, ModelCacheBinder, StepCacheSpec};
pub use kv_meta::KvMeta;
pub use model::{Model, PostProcess};
pub use crate::kv_cache::{CacheSlot, PoolId};
pub use model_instance::{InstanceConfig, ModelInstance};
pub use step_meta::{CacheIndices, CacheRows, StepInput};
pub(crate) use step_meta::{Padding, StepLayout, StepMeta, TableSpec};
pub use module::{replay_all, replay_none, replay_piecewise, AttentionInputs, Ctx, Inputs, KvCacheInputs, LayerKv, LinearAttnInputs, LinearLayerState, Module, SegmentPolicy};
pub use parallel::{GroupRefs, Groups, ParallelSpec, Placement};
pub use prefill_plan::{PlanSizes, PrefillPlan, ResidentPlan};
pub use segment::{OUT, Segment, SegmentCaptureProfile, run_segments};
pub(crate) use stage::stage;
