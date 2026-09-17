//! Ops — leaf operations with a uniform 1-in-1-out interface on the activation
//! stream. Weights are op state; communication is an op too (comm-as-op).
//!
//! Modules call these **imperatively** — `h = op.forward(h, ctx)` — there is no
//! graph IR. Multi-input structure (residuals) is plain code, see
//! [`residual_add`]. Bodies are mocks (identity); each `forward` records its
//! name into [`Ctx`] so tests can see what ran.

use std::cell::RefCell;
use std::collections::HashMap;

/// Minimal mock tensor: a shape tag.
#[derive(Clone, Debug)]
pub struct Tensor {
    /// Logical shape.
    pub shape: Vec<usize>,
}

impl Tensor {
    /// A tensor of the given shape.
    pub fn new(shape: impl Into<Vec<usize>>) -> Self {
        Self { shape: shape.into() }
    }
}

/// Side inputs + a launch trace. Real fields (mask / positions / KV cache /
/// stream) land with execution; the trace is a mock tracing hook.
#[derive(Debug, Default)]
pub struct Ctx {
    trace: RefCell<Vec<String>>,
    /// Plans built in the per-forward planning phase and reused across layers,
    /// keyed by op identity. Reserved; empty in the mock. A real key would be
    /// (layer, op-role) since the same role repeats every layer.
    plans: RefCell<HashMap<String, Plan>>,
}

impl Ctx {
    /// A fresh context.
    pub fn new() -> Self {
        Self::default()
    }
    /// Record that an op ran.
    pub fn record(&self, name: &str) {
        self.trace.borrow_mut().push(name.to_string());
    }
    /// The ops that have run so far, in order.
    pub fn trace(&self) -> Vec<String> {
        self.trace.borrow().clone()
    }
    /// Stash a [`Plan`] built in the planning phase, keyed by op identity, for
    /// the run phase to pull back. Called once per forward, before the layer loop.
    pub fn install_plan(&self, key: &str, plan: Plan) {
        self.plans.borrow_mut().insert(key.to_string(), plan);
    }
    /// Fetch the [`Plan`] for an op key, if one was planned. Pulled at run time.
    pub fn plan_for(&self, key: &str) -> Option<Plan> {
        self.plans.borrow().get(key).cloned()
    }
}

/// Parallel axis a collective spans.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Axis {
    /// Tensor parallel.
    Tp,
    /// Expert parallel.
    Ep,
}

/// Per-forward metadata that planning depends on — shapes / batch / seq-lens,
/// NOT data values. Identical across all layers in one forward, which is why a
/// [`Plan`] built from it can be reused layer-to-layer. Mock: just the shape.
#[derive(Clone, Debug)]
pub struct Meta {
    /// Activation shape this forward runs at (real: + seq_lens, page tables...).
    pub shape: Vec<usize>,
}

/// Opaque result of [`Op::plan`] — workspace, index/page tables, chosen algo.
/// Built once per forward from [`Meta`], stashed in [`Ctx`], consumed at run.
/// Reserved: the mock holds nothing real.
#[derive(Clone, Debug)]
pub struct Plan;

/// A leaf op: one hidden-states tensor in, one out. Weights live in op state.
pub trait Op: std::fmt::Debug {
    /// Op name (for tracing / inspection).
    fn name(&self) -> &str;
    /// Reserved planning phase. Ops whose kernels need shape-dependent setup
    /// (attention page tables, algo selection, workspace) override this to
    /// return `Some(plan)`. The engine calls it once per forward, before the
    /// layer loop, and stashes the result via [`Ctx::install_plan`]; `forward`
    /// then pulls it back via [`Ctx::plan_for`]. Default: no planning needed.
    ///
    /// Mock: no op needs planning yet, so the default returns `None`.
    fn plan(&self, meta: &Meta) -> Option<Plan> {
        let _ = meta; // reserved; the mock plans nothing
        None
    }
    /// Mock forward: record the launch and pass the tensor through.
    fn forward(&self, x: Tensor, ctx: &Ctx) -> Tensor {
        ctx.record(self.name());
        x
    }
}

/// A (mock) matrix multiply. Its `weight` is op state, not a dataflow input.
#[derive(Debug)]
pub struct Gemm {
    /// Role of this projection (e.g. `qkv_proj`, `router`).
    pub name: String,
    /// The weight this gemm owns (loaded, possibly sharded — mock here).
    pub weight: Tensor,
}
impl Gemm {
    /// A gemm with the given role and a mock (empty) weight.
    pub fn new(name: &str) -> Self {
        Self { name: name.into(), weight: Tensor::new(vec![]) }
    }
}
impl Op for Gemm {
    fn name(&self) -> &str {
        &self.name
    }
}

/// A (mock) attention op (consumes hidden + KV via `Ctx` in a real impl).
#[derive(Debug)]
pub struct Attention;
impl Op for Attention {
    fn name(&self) -> &str {
        "attention"
    }
}

/// A (mock) MoE expert feed-forward op.
#[derive(Debug)]
pub struct ExpertFfn;
impl Op for ExpertFfn {
    fn name(&self) -> &str {
        "expert_ffn"
    }
}

/// Communication as an op (comm-as-op), bound to a mesh axis. Still 1-in-1-out.
///
/// Lowering (HAL's job — mock here): by default a collective is issued on the
/// **compute stream**, right after the op that produced its input, so it is
/// serialized with compute. That is exactly what [`Op::forward`] models — the
/// inline, always-correct path, and what the modules call today.
///
/// To **overlap** comm with independent compute, the HAL instead issues the
/// collective on a dedicated **comm stream** and brackets it with events: the
/// producing compute records an event, the comm stream waits on it before
/// reading the input, and downstream consumers wait on a comm-completion event
/// before using the result. That opt-in path is reserved on [`CommSched`] /
/// [`CommOp::forward_sched`] below; the mock ignores scheduling and stays inline.
#[derive(Debug)]
pub enum CommOp {
    /// Sum partials across the axis -> replicated (TP row-parallel epilogue).
    AllReduce(Axis),
    /// Token dispatch/combine across experts (EP).
    AllToAll(Axis),
}
impl Op for CommOp {
    fn name(&self) -> &str {
        match self {
            CommOp::AllReduce(_) => "all_reduce",
            CommOp::AllToAll(_) => "all_to_all",
        }
    }
}

/// Where a collective is scheduled relative to the compute stream. Reserved for
/// the HAL lowering; the mock always behaves as [`CommSched::Inline`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CommSched {
    /// Issue on the compute stream, after the producing op — serialized with
    /// compute. Simplest and always correct; what [`Op::forward`] models today.
    #[default]
    Inline,
    /// Issue on a dedicated comm stream to overlap with independent compute.
    /// The HAL must bracket it with events (producer-records / comm-waits /
    /// consumer-waits); see [`CommOp`].
    Overlap,
}

/// Opaque handle to a cross-stream sync point (a CUDA event in the real HAL).
/// Consumers wait on it before reading an overlapped collective's result.
/// Reserved: the mock never produces a real one.
#[derive(Clone, Copy, Debug)]
pub struct CommEvent;

impl CommOp {
    /// Reserved overlap entry point. A real HAL issues this collective per
    /// `sched` — on a dedicated comm stream when [`CommSched::Overlap`] — and
    /// returns a [`CommEvent`] for downstream consumers to wait on;
    /// [`CommSched::Inline`] degenerates to plain [`Op::forward`] with no event.
    ///
    /// Mock: records the launch like `forward`, ignores `sched`, returns no event.
    pub fn forward_sched(&self, x: Tensor, ctx: &Ctx, sched: CommSched) -> (Tensor, Option<CommEvent>) {
        let _ = sched; // reserved; the mock has no streams/events to schedule
        (self.forward(x, ctx), None)
    }
}

/// Residual add — structural, expressed as plain code (not a stream op). Checks
/// the skip shape matches (the imperative equivalent of a shape-consistency
/// check), records `add`, and returns the (mock) sum.
pub fn residual_add(block_out: Tensor, input: Tensor, ctx: &Ctx) -> Tensor {
    assert_eq!(block_out.shape, input.shape, "residual shape mismatch");
    ctx.record("add");
    block_out // mock: real add returns block_out + input
}
