//! V6 eager, synchronous speculative execution through the existing scheduler.
//!
//! Target / proposer / cache are separate. The cache is the only writer of
//! committed state. The target's fork must deeply isolate KV, conv and recurrent
//! state; this CPU implementation uses Clone snapshots, not device transactions.
//! Greedy target matching is exact. Stochastic rejection sampling is not enabled.

mod proposer;
mod runtime;
/// Proposed accelerator interfaces. No serving adapter implements them yet.
pub mod contracts;
pub mod reference;

pub use proposer::{NgramProposer, ProposalInput, Proposer};
pub use runtime::{CommitRecord, RuntimeStats, TransactionalCache, TransactionalWorker, runtime};

use crate::scheduler::types::{InterfaceResult, TokenId};

/// Forward features stay inside the runner, never in scheduler metadata.
#[derive(Clone, Debug, PartialEq)]
pub struct TargetRow {
    pub hidden: Vec<f32>,
    pub logits: Vec<f32>,
}

pub(crate) use runtime::target_logprobs;

/// Model-specific adapter. State must own every mutable request resource.
/// Clone MUST make an isolated fork; shared mutable device pointers are invalid.
/// An accelerator adapter must instead implement snapshot / replay and completion
/// fencing before it can satisfy this reference contract.
pub trait TargetModel {
    type State: Clone;

    fn vocab_size(&self) -> usize;
    fn initial_state(&self) -> Self::State;
    fn forward(&self, state: &mut Self::State, token: TokenId, position: usize)
        -> InterfaceResult<TargetRow>;
}

#[cfg(test)]
mod tests;
