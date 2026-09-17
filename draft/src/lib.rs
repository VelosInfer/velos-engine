//! VelosInfer — minimal parallel-execution abstractions (imperative).
//!
//! Deliberately tiny, three granularities:
//! - [`op`] — [`Op`](op::Op) leaf ops (1-in-1-out on the activation stream),
//!   including communication as an op ([`CommOp`](op::CommOp)). Weights are op
//!   state; residuals are plain code ([`residual_add`](op::residual_add)).
//! - [`module`] — [`Module`](module::Module): a **sub-block** (attention / MLP /
//!   MoE) whose `forward` threads the stream, inserting comm + residual per
//!   parallel degree.
//! - [`layer`] — [`DecoderLayer`](layer::DecoderLayer): one full transformer
//!   layer composed of modules, and [`run`](layer::run) for the full stack.
//!
//! No graph IR: the fixed straight-line transformer forward doesn't need one,
//! and static replay (CUDA-graph capture) is the HAL's job. Everything else —
//! mesh, scheduling, runtime, HAL wiring — is omitted until needed; bodies are
//! mocks.

pub mod layer;
pub mod module;
pub mod op;
