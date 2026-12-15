//! Step shape matching: the policy's key and the running batch's actual shape.
//!
//! This module is pure logic — no device, no kernels, no `Executor` — so it can
//! be unit-tested without a backend. See `docs/design/step-strategy.md` §2.1–2.3
//! for the design this implements.
//!
//! # Relationships
//!
//! - [`StepShape`] is declared by the caller in a [`super::graph_strategy_table::StrategyConfig`]
//!   (one entry per strategy to record).
//! - [`ActualShape`] is derived once per step from the scheduler's
//!   [`StepBatch`](super::StepBatch) (see `ActualShape::from_batch`, a thin
//!   summary — row count, request count, per-request query lengths).
//! - A strategy's matcher scores one shape against one actual batch. Nothing
//!   here knows about graphs, recording, or scratch — that is
//!   handled by the runner when preparing a strategy.

/// A strategy's declared shape key. Matching semantics live on the strategy's
/// matcher, so this type only carries the dimensions that a matcher may inspect.
///
/// This is the caller-facing counterpart of [`hal_api::ops::attention::PagedPrefillShape`]
/// lifted to the runner level — the same shape information, but used here to
/// pick a strategy before any attention op is reached, not to plan one
/// scheduler call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepShape {
    /// Upper bound on requests (sequences) in the batch. The batch may hold
    /// fewer — the gap is padding.
    pub max_requests: usize,
    /// Upper bound on total query rows (new tokens) across the batch — the
    /// bucket's token capacity.
    pub max_tokens: usize,
    /// Longest context (cached + new tokens) any one request may hold once the
    /// step has run. Bounds the block-table capacity this strategy's resident
    /// scratch reserves. Independent of
    /// `max_tokens`/`max_requests`: a request can be short on tokens this step
    /// yet long on context (an old decode row), or the reverse (a fresh
    /// long-prompt prefill chunk).
    pub max_context: usize,
    /// Canonical query lengths for this key. A matcher may use this as an exact
    /// key, a prefix key with padding, or ignore it for a fully bounded eager
    /// strategy.
    pub query_lens: Vec<usize>,
}

/// A summary of one real step's shape, derived from the scheduler's
/// [`StepBatch`](super::StepBatch) — only what strategy matchers need to score
/// candidates, nothing cache- or device-specific.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActualShape {
    /// Requests (sequences) in the batch.
    pub requests: usize,
    /// Total query rows (new tokens) across the batch.
    pub tokens: usize,
    /// Longest context any one request holds once the step has run.
    pub max_context: usize,
    /// Each request's query row count, in batch order. The per-request
    /// breakdown is kept because a strategy matcher may use the distribution,
    /// not just the total.
    pub query_lens: Vec<usize>,
}

impl ActualShape {
    /// Derives the shape summary from one scheduler step.
    pub fn from_batch(batch: &super::StepBatch<'_>) -> Self {
        Self::from_seqs(batch.seqs)
    }

    pub(super) fn from_seqs(seqs: &[super::SeqStep<'_>]) -> Self {
        let query_lens = seqs.iter().map(|seq| seq.tokens.len()).collect();
        let tokens = seqs.iter().map(|seq| seq.tokens.len()).sum();
        let max_context = seqs
            .iter()
            .map(|seq| seq.table.tokens())
            .max()
            .unwrap_or(0);
        Self {
            requests: seqs.len(),
            tokens,
            max_context,
            query_lens,
        }
    }
}

/// The cost returned by a strategy's shape matcher.
///
/// `Ord`'s derived order is the priority order the design calls for (design
/// doc §2.3): [`Fit::Exact`] outranks every [`Fit::Padded`], and among
/// `Padded` the smaller padding count wins. [`Fit::None`] is excluded from
/// comparison by the caller (`StrategyTable::select` filters it out first) —
/// its placement in the enum still has to sort after every real fit so that an
/// accidental `min` over an unfiltered list fails loudly rather than silently
/// preferring a shape that does not actually fit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Fit {
    /// No padding needed.
    Exact,
    /// Fits, but `.0` rows of padding are needed to reach this strategy's
    /// bucket capacity.
    Padded(usize),
    /// Does not fit this strategy's declared shape.
    None,
}

/// A strategy-owned matcher. It receives the strategy's shape key and the
/// actual step shape, then returns the selection cost.
pub type ShapeMatcher = fn(&StepShape, &ActualShape) -> Fit;

fn bounds(shape: &StepShape, actual: &ActualShape) -> Option<usize> {
    if actual.requests > shape.max_requests
        || actual.tokens > shape.max_tokens
        || actual.max_context > shape.max_context
    {
        None
    } else {
        Some(shape.max_tokens.saturating_sub(actual.tokens))
    }
}

/// Matches a bounded shape with arbitrary per-request query lengths.
pub fn fit_bounded(shape: &StepShape, actual: &ActualShape) -> Fit {
    match bounds(shape, actual) {
        Some(0) => Fit::Exact,
        Some(padding) => Fit::Padded(padding),
        None => Fit::None,
    }
}

/// Matches a canonical query-length key, allowing a shorter actual prefix to
/// be padded to the strategy's rows.
pub fn fit_query_key(shape: &StepShape, actual: &ActualShape) -> Fit {
    let Some(padding) = bounds(shape, actual) else {
        return Fit::None;
    };
    if actual.query_lens.len() > shape.query_lens.len()
        || actual
            .query_lens
            .iter()
            .zip(&shape.query_lens)
            .any(|(actual, key)| actual != key)
    {
        return Fit::None;
    }
    if padding == 0 && actual.requests == shape.max_requests {
        Fit::Exact
    } else {
        Fit::Padded(padding)
    }
}

/// Matches a one-request shape whose row count may be padded up to the key.
pub fn fit_single_request(shape: &StepShape, actual: &ActualShape) -> Fit {
    if actual.requests != 1 {
        return Fit::None;
    }
    match bounds(shape, actual) {
        Some(0) => Fit::Exact,
        Some(padding) => Fit::Padded(padding),
        None => Fit::None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn actual(lens: &[usize], context: usize) -> ActualShape {
        ActualShape {
            requests: lens.len(),
            tokens: lens.iter().sum(),
            max_context: context,
            query_lens: lens.to_vec(),
        }
    }

    #[test]
    fn uniform_prefers_exact_and_counts_padding_rows() {
        let shape = StepShape {
            max_requests: 4,
            max_tokens: 4,
            max_context: 32,
            query_lens: vec![1; 4],
        };
        assert_eq!(fit_query_key(&shape, &actual(&[1, 1, 1, 1], 8)), Fit::Exact);
        assert_eq!(fit_query_key(&shape, &actual(&[1, 1], 8)), Fit::Padded(2));
        assert_eq!(fit_query_key(&shape, &actual(&[2], 8)), Fit::None);
    }

    #[test]
    fn single_request_rejects_mixes() {
        let shape = StepShape {
            max_requests: 1,
            max_tokens: 8,
            max_context: 32,
            query_lens: vec![8],
        };
        assert_eq!(fit_single_request(&shape, &actual(&[8], 8)), Fit::Exact);
        assert_eq!(fit_single_request(&shape, &actual(&[3], 8)), Fit::Padded(5));
        assert_eq!(fit_single_request(&shape, &actual(&[4, 4], 8)), Fit::None);
    }

    #[test]
    fn ragged_only_obeys_bounds() {
        let shape = StepShape {
            max_requests: 4,
            max_tokens: 8,
            max_context: 32,
            query_lens: Vec::new(),
        };
        assert_eq!(fit_bounded(&shape, &actual(&[2, 3], 8)), Fit::Padded(3));
        assert_eq!(fit_bounded(&shape, &actual(&[4, 4], 8)), Fit::Exact);
        assert_eq!(fit_bounded(&shape, &actual(&[2], 33)), Fit::None);
    }
}
