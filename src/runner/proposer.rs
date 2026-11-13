//! Native proposer below the scheduler: device state and target features stay here.
use crate::scheduler::types::{InterfaceResult, RequestId, TokenId};
use crate::speculative::{TargetRow, NgramProposer, Proposer, ProposalInput};

pub struct NativeProposalInput<'a> {
    pub request_id: RequestId,
    /// History including the newly selected final, unforwarded output token.
    pub history: &'a [TokenId],
    pub query_start: usize,
    /// Target features of newly committed rows; rejected query rows are excluded.
    /// Logits can be empty on non-sampling rows when requires_all_target_logits is false.
    pub committed_rows: &'a [TargetRow],
    pub max_tokens: usize,
}

pub trait NativeProposer {
    fn max_draft_tokens(&self) -> usize;
    /// Custom proposers retain the full-logit contract unless they opt out.
    fn requires_all_target_logits(&self) -> bool { true }
    fn requires_prompt_replay(&self) -> bool { false }
    /// Also reconcile committed state when max_tokens is zero (chunked prefill).
    fn propose(&mut self, input: NativeProposalInput<'_>) -> InterfaceResult<Vec<TokenId>>;
    fn release(&mut self, request_id: RequestId);
}

impl NativeProposer for NgramProposer {
    fn max_draft_tokens(&self) -> usize { <Self as Proposer<()>>::max_draft_tokens(self) }
    fn propose(&mut self, input: NativeProposalInput<'_>) -> InterfaceResult<Vec<TokenId>> {
        let Some(target) = input.committed_rows.last() else { return Ok(Vec::new()); };
        <Self as Proposer<()>>::propose(self, ProposalInput {
            history: input.history, state: &(), target, max_tokens: input.max_tokens,
        })
    }
    fn release(&mut self, _request_id: RequestId) {}
}
