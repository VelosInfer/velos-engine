//! Generic function-level V6 design seams. Native GPU execution uses the
//! ModelRunner / QwenMtpProposer / RunnerWorker function composition instead
//! of implementing every generic trait here; see docs/speculative-v6.md.
//!
//! The existing scheduler WorkerExecutor / ContextCacheManager stay unchanged.
//! These interfaces live below them, inside the runner and cache adapters.
//! No Clone bound is placed on device state or tensor leases.

use std::{error::Error, fmt, path::Path};

use hal_api::dtype::DType;

use crate::scheduler::{
    types::{InterfaceResult, RequestId, SamplingParams, TokenId, TokenLogprobs},
    worker::{DraftTokens, ExecutionBatch, RequestVersion},
};

/// Actual query coordinates. Reserved capacity is deliberately not a field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuerySpan {
    start: usize,
    known_end: usize,
    verify_end: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContractError {
    EmptyQuery,
    QueryRowMismatch,
    NonDecodeDraft,
    PositionOverflow,
    InvalidOutputCount,
    InvalidFrontier,
}

impl fmt::Display for ContractError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl Error for ContractError {}

impl QuerySpan {
    /// Positions have already been corrected for actual pending input counts.
    /// Drafts are legal only for a single, steady-state anchor row.
    pub fn new(start: usize, known_end: usize, drafts: usize) -> Result<Self, ContractError> {
        if start >= known_end {
            return Err(ContractError::EmptyQuery);
        }
        if drafts != 0 && known_end - start != 1 {
            return Err(ContractError::NonDecodeDraft);
        }
        let verify_end = known_end
            .checked_add(drafts)
            .ok_or(ContractError::PositionOverflow)?;
        Ok(Self {
            start,
            known_end,
            verify_end,
        })
    }

    pub fn start(self) -> usize {
        self.start
    }
    pub fn known_end(self) -> usize {
        self.known_end
    }
    pub fn verify_end(self) -> usize {
        self.verify_end
    }
    pub fn rows(self) -> usize {
        self.verify_end - self.start
    }
    pub fn draft_count(self) -> usize {
        self.verify_end - self.known_end
    }

    /// Last output is uniformly left unforwarded, even an accepted draft EOS.
    /// For chunked prefill, the retained row includes all known query rows.
    pub fn acceptance_frontier(self, outputs: usize) -> Result<AcceptanceFrontier, ContractError> {
        if outputs == 0 || outputs > self.draft_count() + 1 {
            return Err(ContractError::InvalidOutputCount);
        }
        let end = self
            .known_end
            .checked_add(outputs - 1)
            .ok_or(ContractError::PositionOverflow)?;
        Ok(AcceptanceFrontier {
            end,
            feature_row: end - self.start - 1,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AcceptanceFrontier {
    /// Exclusive target-state end; last returned output is excluded.
    pub end: usize,
    /// Row whose features condition that last output / the next proposal.
    pub feature_row: usize,
}

/// Owns storage OR a pool lease which prevents reuse until all accesses finish.
/// Frame-borrowed Tensor<'frame> and bare DevicePtr cannot satisfy this contract.
/// Drop must fence outstanding accesses or defer reclamation to an event queue.
pub trait TensorLease {
    fn shape(&self) -> &[usize];
    fn dtype(&self) -> DType;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FeatureStage {
    DecoderOutput,
    FinalNormalized,
}

pub struct TargetFeatures<T> {
    pub tensor: T,
    /// Must match the checkpoint recipe, not inferred from buffer identity.
    pub stage: FeatureStage,
}

pub struct TargetOutput<T> {
    pub features: TargetFeatures<T>,
    /// Every query row predicts the next token; global-vocabulary semantics.
    pub logits: T,
    pub span: QuerySpan,
}

/// ModelRunner refactoring seam. Target state is a cache-owned transaction view.
pub trait ModelExecution {
    type Tensor: TensorLease;
    type TargetState;

    fn embed_tokens(&mut self, token_ids: &[TokenId]) -> InterfaceResult<Self::Tensor>;
    fn forward_target(
        &mut self,
        state: &mut Self::TargetState,
        span: QuerySpan,
        embeddings: &Self::Tensor,
    ) -> InterfaceResult<Self::Tensor>;
    fn final_norm_target(&mut self, hidden: &Self::Tensor) -> InterfaceResult<Self::Tensor>;
    /// Shared lm_head, including TP communication; input is already normalized.
    fn project_logits(&mut self, normalized: &Self::Tensor) -> InterfaceResult<Self::Tensor>;
    fn retain_proposer_features(
        &mut self,
        decoder_hidden: &Self::Tensor,
        normalized_hidden: &Self::Tensor,
    ) -> InterfaceResult<TargetFeatures<Self::Tensor>>;
    fn select_rows(
        &mut self,
        tensor: &Self::Tensor,
        rows: &[usize],
    ) -> InterfaceResult<Self::Tensor>;

    /// Concrete orchestration; adapters implement the operations, not a second loop.
    /// Caller must check token count == span.rows() before any device submission.
    fn execute_target(
        &mut self,
        state: &mut Self::TargetState,
        span: QuerySpan,
        token_ids: &[TokenId],
    ) -> InterfaceResult<TargetOutput<Self::Tensor>> {
        if token_ids.len() != span.rows() {
            return Err(ContractError::QueryRowMismatch.into());
        }
        let embeddings = self.embed_tokens(token_ids)?;
        let hidden = self.forward_target(state, span, &embeddings)?;
        let normalized = self.final_norm_target(&hidden)?;
        let logits = self.project_logits(&normalized)?;
        let features = self.retain_proposer_features(&hidden, &normalized)?;
        Ok(TargetOutput {
            features,
            logits,
            span,
        })
    }
}

/// Learned Qwen adapter. Its recurrent/KV state must be separate from target state.
pub trait QwenMtpExecution: ModelExecution {
    type DraftState;

    /// Reconcile the previous proposal's scratch state with the accepted history.
    /// Trim rejected/unscheduled tails; replay shifted token/target-feature pairs.
    /// history includes the selected last output; features cover the target query.
    fn align_mtp_prefix(
        &mut self,
        state: &mut Self::DraftState,
        history: &[TokenId],
        target_features: &TargetFeatures<Self::Tensor>,
        span: QuerySpan,
        frontier: AcceptanceFrontier,
    ) -> InterfaceResult<()>;
    /// pre_fc norms -> concatenate [embedding, features] -> fc [H, 2H].
    /// Validate FeatureStage against the loaded MTP recipe.
    fn fuse_mtp_inputs(
        &mut self,
        embedding: &Self::Tensor,
        features: &TargetFeatures<Self::Tensor>,
    ) -> InterfaceResult<Self::Tensor>;
    fn forward_mtp(
        &mut self,
        state: &mut Self::DraftState,
        position: usize,
        fused: &Self::Tensor,
    ) -> InterfaceResult<Self::Tensor>;
    fn final_norm_mtp(&mut self, hidden: &Self::Tensor) -> InterfaceResult<Self::Tensor>;
}

pub enum ProposalEvidence<T> {
    /// Greedy target matching; no stochastic p/q guarantee.
    Deterministic,
    /// Full normalized q under the recorded draft sampling recipe.
    /// Chosen-token q alone is insufficient for residual resampling.
    Distribution {
        probabilities: T,
        recipe: SamplingParams,
    },
}

pub struct DeviceProposal<T> {
    pub metadata: DraftTokens,
    pub evidence: ProposalEvidence<T>,
}

pub struct ProposeInput<'a, T> {
    pub request_id: RequestId,
    /// The next version to which this proposal will belong if commit succeeds.
    pub publish_version: RequestVersion,
    pub proposal_id: u64,
    pub history: &'a [TokenId],
    pub frontier_features: &'a TargetFeatures<T>,
    /// Newly selected last output; excluded from committed target state.
    pub anchor_token: TokenId,
    pub anchor_position: usize,
    pub max_tokens: usize,
    pub sampling: &'a SamplingParams,
}

/// Runner invokes this after restoring the selected target frontier.
/// The mutable draft view belongs to the same unpublished cache transaction.
pub trait DeviceProposer<M: ModelExecution> {
    type DraftState;

    fn max_draft_tokens(&self) -> usize;
    fn propose(
        &mut self,
        model: &mut M,
        state: &mut Self::DraftState,
        input: ProposeInput<'_, M::Tensor>,
    ) -> InterfaceResult<DeviceProposal<M::Tensor>>;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FinalTokenSource {
    TargetSample,
    AcceptedDraft,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Disposition {
    Continue,
    Terminal,
}

pub struct Selection {
    pub output_tokens: Vec<TokenId>,
    pub target_logprobs: Vec<TokenLogprobs>,
    pub accepted_drafts: usize,
    pub final_source: FinalTokenSource,
    pub disposition: Disposition,
    pub frontier: AcceptanceFrontier,
}

/// Counter domain and cursor travel with the transaction; abort discards changes.
/// TP ranks share one logical stream, not independent per-rank samples.
pub struct RngCursor {
    pub seed: u64,
    pub output_index: usize,
    pub rejection_counter: u64,
}

pub struct VerifyInput<'a, T> {
    pub target: &'a TargetOutput<T>,
    /// Exactly the scheduled prefix, not the full available proposal.
    pub draft_tokens: &'a [TokenId],
    pub evidence: &'a ProposalEvidence<T>,
    pub sampling: &'a SamplingParams,
    pub remaining_output_tokens: usize,
}

pub trait DeviceVerifier<T: TensorLease> {
    /// Implementations reject unsupported stochastic mode before enqueueing work.
    /// Apply EOS / length truncation, then derive the frontier from output count.
    /// Logprobs use untransformed target logits as required by scheduler types.
    fn verify(
        &mut self,
        input: VerifyInput<'_, T>,
        rng: &mut RngCursor,
    ) -> InterfaceResult<Selection>;
}

/// Private batch state below CacheReservation. It also owns staged evidence,
/// output history and RNG updates; none are visible before backend commit.
pub trait SpeculativeTransaction<T: TensorLease> {
    type TargetState;
    type DraftState;

    fn target_state_mut(
        &mut self,
        request_id: RequestId,
    ) -> InterfaceResult<&mut Self::TargetState>;
    fn draft_state_mut(&mut self, request_id: RequestId) -> InterfaceResult<&mut Self::DraftState>;
    fn rng_mut(&mut self, request_id: RequestId) -> InterfaceResult<&mut RngCursor>;
    fn proposal_evidence(
        &self,
        request_id: RequestId,
        version: RequestVersion,
        proposal_id: u64,
        prefix_len: usize,
    ) -> InterfaceResult<&ProposalEvidence<T>>;
    fn stage_selection(
        &mut self,
        request_id: RequestId,
        selection: Selection,
    ) -> InterfaceResult<()>;
    fn stage_proposal(&mut self, proposal: DeviceProposal<T>) -> InterfaceResult<()>;
}

/// Failure returns the handle so the outer Cache adapter can still abort.
pub struct BackendCommitFailure<X> {
    pub error: crate::scheduler::types::InterfaceError,
    pub transaction: X,
}

/// Cache owns authorization and publication. Runner executes replay forwards.
/// This first contract is synchronous: no dependent speculative batch in flight.
pub trait DeviceStateBackend<T: TensorLease> {
    type Transaction: SpeculativeTransaction<T>;
    type Snapshot;
    type Completion;

    fn begin_batch(&mut self, batch: &ExecutionBatch<'_>) -> InterfaceResult<Self::Transaction>;
    /// Before first mutation: snapshot every conv/GDN slab, MTP state, and
    /// mutable rolling KV content; paged KV uses private/COW writable tails.
    fn snapshot_request(
        &mut self,
        transaction: &mut Self::Transaction,
        request_id: RequestId,
    ) -> InterfaceResult<Self::Snapshot>;
    /// Queue restoration on the execution stream (or insert event waits).
    /// Runner then replays only accepted target inputs from that snapshot.
    fn restore_snapshot(
        &mut self,
        transaction: &mut Self::Transaction,
        snapshot: &Self::Snapshot,
    ) -> InterfaceResult<()>;
    fn stage_frontier(
        &mut self,
        transaction: &mut Self::Transaction,
        request_id: RequestId,
        frontier: AcceptanceFrontier,
    ) -> InterfaceResult<()>;
    /// Includes target, MTP, snapshot/restore copies and collective operations.
    fn record_completion(
        &mut self,
        transaction: &mut Self::Transaction,
    ) -> InterfaceResult<Self::Completion>;
    fn wait_completion(&mut self, completion: &Self::Completion) -> InterfaceResult<()>;
    /// Reject unfinished access / inconsistent rank decisions before publication.
    /// On error nothing is published and the handle is returned.
    fn commit(
        &mut self,
        transaction: Self::Transaction,
        completion: &Self::Completion,
    ) -> Result<(), BackendCommitFailure<Self::Transaction>>;
    /// Must fence even when wait/restore failed; can invalidate and release the
    /// whole request, keeping Scheduler history for subsequent recomputation.
    fn abort(&mut self, transaction: Self::Transaction) -> InterfaceResult<()>;
}

/// Correctness-first implementation of target rollback. Rejected speculative
/// state is restored and only accepted inputs are replayed; no logits are needed
/// during replay. The retained original output leases remain immutable/valid.
/// Caller must abort on error and wait for completion before committing.
pub fn restore_target_frontier<M, B>(
    model: &mut M,
    backend: &mut B,
    transaction: &mut B::Transaction,
    snapshot: &B::Snapshot,
    request_id: RequestId,
    span: QuerySpan,
    query_tokens: &[TokenId],
    frontier: AcceptanceFrontier,
) -> InterfaceResult<()>
where
    M: ModelExecution,
    B: DeviceStateBackend<M::Tensor>,
    B::Transaction: SpeculativeTransaction<M::Tensor, TargetState = M::TargetState>,
{
    if query_tokens.len() != span.rows() {
        return Err(ContractError::QueryRowMismatch.into());
    }
    if frontier.end < span.known_end()
        || frontier.end > span.verify_end()
        || frontier.feature_row != frontier.end - span.start() - 1
    {
        return Err(ContractError::InvalidFrontier.into());
    }
    if frontier.end != span.verify_end() {
        backend.restore_snapshot(transaction, snapshot)?;
        let replay = QuerySpan::new(span.start(), frontier.end, 0)?;
        let tokens = &query_tokens[..replay.rows()];
        let embedding = model.embed_tokens(tokens)?;
        let state = transaction.target_state_mut(request_id)?;
        model.forward_target(state, replay, &embedding)?;
    }
    backend.stage_frontier(transaction, request_id, frontier)
}

pub trait RankCoordinator {
    /// Driver validates/broadcasts selection before any rank chooses its replay.
    /// Receivers reconstruct exact tokens/frontier/EOS and proposal identity.
    fn agree_selection(
        &mut self,
        request_id: RequestId,
        selection: &mut Selection,
    ) -> InterfaceResult<()>;
    fn agree_proposal(&mut self, proposal: &mut DraftTokens) -> InterfaceResult<()>;
    /// Every rank acknowledges successful staging before cache publication.
    fn prepare_commit(&mut self, batch_id: u64) -> InterfaceResult<()>;
}

/// Engine/NN adapter operations to add through HAL Executor + backend dispatch.
/// These are proposed signatures, not existing HAL APIs.
pub trait ModelPrimitives<T: TensorLease> {
    type Routing;
    type ExpertWeights;

    fn gather_rows(&mut self, table: &T, indices: &[TokenId]) -> InterfaceResult<T>;
    fn concat_last_dim(&mut self, left: &T, right: &T) -> InterfaceResult<T>;
    fn silu_mul(&mut self, gate: &T, up: &T) -> InterfaceResult<T>;
    fn moe_route(&mut self, router_logits: &T, top_k: usize) -> InterfaceResult<Self::Routing>;
    fn moe_dispatch(&mut self, hidden: &T, routing: &Self::Routing) -> InterfaceResult<T>;
    fn expert_gemm(
        &mut self,
        dispatched: &T,
        weights: &Self::ExpertWeights,
        routing: &Self::Routing,
    ) -> InterfaceResult<T>;
    fn moe_combine(&mut self, expert_output: &T, routing: &Self::Routing) -> InterfaceResult<T>;
}

pub struct TensorRequirement {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: DType,
}

pub struct RankLayout {
    pub rank: usize,
    pub tensor_parallel: usize,
    pub expert_parallel: usize,
}

/// Extend the existing weight recipe/daemon, sharing embedding/head allocations.
pub trait MtpWeightRecipe {
    type Config;
    type TargetWeights;
    type MtpWeights;

    fn list_mtp_weights(
        &self,
        config: &Self::Config,
        layout: &RankLayout,
    ) -> InterfaceResult<Vec<TensorRequirement>>;
    fn load_mtp_weights(
        &self,
        checkpoint: &Path,
        config: &Self::Config,
        layout: &RankLayout,
        shared_target: &Self::TargetWeights,
    ) -> InterfaceResult<Self::MtpWeights>;
    fn validate_mtp_weights(
        &self,
        config: &Self::Config,
        weights: &Self::MtpWeights,
    ) -> InterfaceResult<()>;
}

/// Startup seam: construct matched adapters with one shared transaction store.
/// Validate capabilities/weights/TP compatibility before starting SchedulerCore.
pub trait RankAdapterFactory {
    type Config;
    type Weights;
    type Worker: crate::scheduler::worker::WorkerExecutor;
    type Cache: crate::scheduler::cache::ContextCacheManager;

    fn build_rank_adapters(
        &self,
        config: &Self::Config,
        layout: &RankLayout,
        weights: &Self::Weights,
    ) -> InterfaceResult<(Self::Worker, Self::Cache)>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_rejection_depth_and_bonus_has_a_valid_feature_row() {
        for k in 1..=4 {
            let span = QuerySpan::new(9, 10, k).unwrap();
            for outputs in 1..=k + 1 {
                let f = span.acceptance_frontier(outputs).unwrap();
                assert_eq!(f.end, 10 + outputs - 1);
                assert_eq!(f.feature_row, outputs - 1);
                assert!(f.end <= span.verify_end());
            }
        }
    }

    #[test]
    fn accepted_draft_eos_still_leaves_last_output_unforwarded() {
        let span = QuerySpan::new(9, 10, 4).unwrap();
        // Two accepted drafts, the second EOS: do not keep its computed state.
        assert_eq!(
            span.acceptance_frontier(2).unwrap(),
            AcceptanceFrontier {
                end: 11,
                feature_row: 1
            }
        );
    }

    #[test]
    fn prefill_and_mixed_positions_use_actual_query_coordinates() {
        let prefill = QuerySpan::new(3, 8, 0).unwrap();
        assert_eq!(
            prefill.acceptance_frontier(1).unwrap(),
            AcceptanceFrontier {
                end: 8,
                feature_row: 4
            }
        );
        let decode = QuerySpan::new(24, 25, 2).unwrap();
        assert_eq!(decode.acceptance_frontier(2).unwrap().end, 26);
    }

    #[test]
    fn rejects_invalid_ranges_and_counts_before_execution() {
        assert_eq!(QuerySpan::new(3, 3, 0), Err(ContractError::EmptyQuery));
        assert_eq!(QuerySpan::new(0, 8, 1), Err(ContractError::NonDecodeDraft));
        let span = QuerySpan::new(3, 4, 2).unwrap();
        assert_eq!(
            span.acceptance_frontier(0),
            Err(ContractError::InvalidOutputCount)
        );
        assert_eq!(
            span.acceptance_frontier(4),
            Err(ContractError::InvalidOutputCount)
        );
    }

    #[test]
    fn checked_position_arithmetic_at_usize_limit() {
        assert_eq!(
            QuerySpan::new(usize::MAX - 1, usize::MAX, 1),
            Err(ContractError::PositionOverflow)
        );
        let span = QuerySpan::new(usize::MAX - 2, usize::MAX - 1, 1).unwrap();
        assert_eq!(span.acceptance_frontier(2).unwrap().end, usize::MAX);
    }
}
