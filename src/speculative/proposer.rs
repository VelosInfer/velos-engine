use crate::scheduler::types::{InterfaceResult, TokenId};

use super::TargetRow;

/// Features at the accepted frontier plus the newly sampled, unforwarded token.
/// A learned MTP adapter can combine that token's embedding with `target.hidden`.
pub struct ProposalInput<'a, S> {
    pub history: &'a [TokenId],
    pub state: &'a S,
    pub target: &'a TargetRow,
    pub max_tokens: usize,
}

/// The runner calls this after verification. Request history is immutable, and
/// scratch MTP state must not alias the target's committed state.
pub trait Proposer<S> {
    fn max_draft_tokens(&self) -> usize;
    fn propose(&self, input: ProposalInput<'_, S>) -> InterfaceResult<Vec<TokenId>>;
}

/// A real, weight-free vLLM-style proposer: continue an earlier matching suffix.
pub struct NgramProposer {
    max_ngram: usize,
    max_draft: usize,
}

impl NgramProposer {
    pub fn new(max_ngram: usize, max_draft: usize) -> Self {
        Self { max_ngram, max_draft }
    }
}

impl<S> Proposer<S> for NgramProposer {
    fn max_draft_tokens(&self) -> usize {
        self.max_draft
    }

    fn propose(&self, input: ProposalInput<'_, S>) -> InterfaceResult<Vec<TokenId>> {
        let h = input.history;
        let limit = input.max_tokens.min(self.max_draft);
        if limit == 0 { return Ok(Vec::new()); }
        for n in (1..=self.max_ngram.min(h.len().saturating_sub(1))).rev() {
            let suffix = &h[h.len() - n..];
            for start in (0..h.len() - n).rev() {
                if &h[start..start + n] == suffix {
                    let end = (start + n + limit).min(h.len());
                    return Ok(h[start + n..end].to_vec());
                }
            }
        }
        Ok(Vec::new())
    }
}
