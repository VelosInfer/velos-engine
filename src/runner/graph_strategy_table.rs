//! Step strategy declarations, matching, and the recording owned by each entry.

use hal_api::ops::attention::PagedGraphMode;

use super::graph::GraphSlot;
use super::graph_strategy_shape::{
    fit_bounded, fit_query_key, fit_single_request, ActualShape, Fit, ShapeMatcher, StepShape,
};
use super::StepLimits;
use crate::nn::{replay_all, replay_none, SegmentCaptureProfile, SegmentPolicy};

/// Selects the strategy catalog when the engine starts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ExecutionMode {
    #[default]
    Eager,
    Graph,
}

#[derive(Clone, Debug)]
pub struct StrategyConfig {
    pub strategies: Vec<StrategySpec>,
}

#[derive(Clone, Debug)]
pub struct StrategySpec {
    pub shape: StepShape,
    pub matcher: ShapeMatcher,
    pub segment_policy: SegmentPolicy,
    pub capture: Option<CaptureShape>,
}

/// Physical layout shared by every replay of one recording.
#[derive(Clone, Copy, Debug)]
pub struct CaptureShape {
    pub rows: usize,
    pub requests: usize,
    /// Set when the attention launch is captured and must survive replanning.
    pub attention: Option<PagedGraphMode>,
}

impl StrategySpec {
    pub(super) fn capture_shape(&self, limits: StepLimits) -> Option<CaptureShape> {
        let layout = self.capture?;
        let shape = &self.shape;
        (shape.max_requests > 0 && shape.max_requests <= limits.max_seqs
            && shape.max_requests <= shape.max_tokens && shape.max_tokens <= limits.max_tokens
            && shape.max_context > 0 && shape.max_context <= limits.max_context
            && layout.rows >= shape.max_tokens && layout.requests >= shape.max_requests
            && layout.requests <= layout.rows && layout.rows <= i32::MAX as usize)
            .then_some(layout)
    }
}

fn mixed_tokens(key: &StepShape, actual: &ActualShape) -> Fit {
    if actual.requests > 1 && actual.tokens > actual.requests {
        fit_bounded(key, actual)
    } else {
        Fit::None
    }
}

fn tokenwise(profile: &SegmentCaptureProfile) -> bool {
    !profile.requires_stable_plan && !profile.requires_query_len_bound
}

fn token_buckets(limit: usize) -> Vec<usize> {
    if limit == 0 { return Vec::new(); }
    let mut buckets: Vec<_> = std::iter::successors(Some(1usize), |n| n.checked_mul(2))
        .take_while(|&n| n < limit).collect();
    buckets.push(limit);
    buckets
}

fn decode_buckets(limit: usize) -> Vec<usize> {
    if limit == 0 { return Vec::new(); }
    let mut buckets: Vec<_> = std::iter::successors(Some(1usize), |&n| {
        n.checked_add(match n { 1..=7 => n, 8..=63 => 8, 64..=127 => 16, 128..=255 => 32, _ => n })
    }).take_while(|&n| n < limit).collect();
    buckets.push(limit);
    buckets
}

impl StrategyConfig {
    pub fn for_mode(mode: ExecutionMode, limits: StepLimits) -> Self {
        let mut strategies = Vec::new();
        let mut add = |requests, tokens, query_lens, matcher: ShapeMatcher, segment_policy: SegmentPolicy, capture| {
            strategies.push(StrategySpec {
                shape: StepShape { max_requests: requests, max_tokens: tokens, max_context: limits.max_context, query_lens },
                matcher, segment_policy, capture,
            });
        };
        if mode == ExecutionMode::Graph {
            for n in decode_buckets(limits.max_seqs.min(limits.max_tokens)) {
                let capture = CaptureShape { rows: n, requests: n, attention: Some(PagedGraphMode { uniform_q_len: 1 }) };
                add(n, n, vec![1; n], fit_query_key, replay_all, Some(capture));
            }

            let single_limit = limits.max_tokens.min(limits.max_context);
            for n in token_buckets(single_limit).into_iter().filter(|&n| n > 1) {
                // A separate padding request keeps the recorded batch size fixed even at the key.
                let Some(rows) = n.checked_add(1) else { continue };
                let capture = CaptureShape { rows, requests: 2, attention: Some(PagedGraphMode { uniform_q_len: 0 }) };
                add(1, n, vec![n], fit_single_request, replay_all, Some(capture));
            }

            if limits.max_seqs >= 2 && limits.max_context > 1 {
                let max_rows = limits.max_seqs.saturating_mul(limits.max_context).min(limits.max_tokens);
                for n in token_buckets(max_rows).into_iter().filter(|&n| n >= 3) {
                    let requests = limits.max_seqs.min(n - 1);
                    // Leave room for padding while keeping a multi-token request in the recording.
                    let capture = CaptureShape { rows: n, requests: (requests + 1).min(n - 1), attention: None };
                    add(requests, n, Vec::new(), mixed_tokens, tokenwise, Some(capture));
                }
            }
        }
        add(limits.max_seqs, limits.max_tokens, Vec::new(), fit_bounded, replay_none, None);
        Self { strategies }
    }
}

pub struct Strategy {
    pub spec: StrategySpec,
    pub(super) slot: Option<GraphSlot>,
}

pub struct StrategyTable {
    pub(super) entries: Vec<Strategy>,
}

impl StrategyTable {
    pub fn from_config(config: StrategyConfig) -> Self {
        let entries = config.strategies.into_iter().map(|spec| Strategy { spec, slot: None }).collect();
        Self { entries }
    }

    /// Prefer the smallest padding. Entries declared first win ties with the eager fallback.
    pub fn select(&self, actual: &ActualShape) -> Option<usize> {
        let mut best_index = None;
        let mut best_fit = None;

        for (index, strategy) in self.entries.iter().enumerate() {
            let fit = (strategy.spec.matcher)(&strategy.spec.shape, actual);
            if fit == Fit::None {
                continue;
            }

            let should_replace = match best_fit {
                None => true,
                Some(current) => fit < current,
            };
            if should_replace {
                best_index = Some(index);
                best_fit = Some(fit);
            }
        }

        best_index
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::replay_all;

    fn actual(lens: &[usize], context: usize) -> ActualShape {
        ActualShape {
            requests: lens.len(),
            tokens: lens.iter().sum(),
            max_context: context,
            query_lens: lens.to_vec(),
        }
    }

    #[test]
    fn selection_uses_each_strategy_matcher() {
        let table = StrategyTable::from_config(StrategyConfig {
            strategies: vec![
                StrategySpec {
                    shape: StepShape {
                        max_requests: 4,
                        max_tokens: 4,
                        max_context: 32,
                        query_lens: vec![1; 4],
                    },
                    matcher: fit_query_key,
                    segment_policy: replay_all,
                    capture: Some(CaptureShape { rows: 4, requests: 4, attention: Some(PagedGraphMode { uniform_q_len: 1 }) }),
                },
                StrategySpec {
                    shape: StepShape {
                        max_requests: 4,
                        max_tokens: 8,
                        max_context: 32,
                        query_lens: Vec::new(),
                    },
                    matcher: fit_bounded,
                    segment_policy: replay_none,
                    capture: None,
                },
            ],
        });

        assert_eq!(table.select(&actual(&[1, 1, 1, 1], 8)), Some(0));
        assert_eq!(table.select(&actual(&[2, 2], 8)), Some(1));
        assert_eq!(table.select(&actual(&[1, 1], 33)), None);
    }
    #[test]
    fn startup_modes_register_and_match_their_strategies() {
        let limits = StepLimits { max_tokens: 13, max_seqs: 4, max_context: 32 };
        let eager = StrategyTable::from_config(StrategyConfig::for_mode(ExecutionMode::Eager, limits));
        assert_eq!(eager.entries.len(), 1);
        assert!(eager.entries[0].spec.capture.is_none());
        let graph = StrategyTable::from_config(StrategyConfig::for_mode(ExecutionMode::Graph, limits));
        assert_eq!(graph.entries.iter().filter(|s| s.spec.capture.is_none()).count(), 1);
        let pick = |lens: &[usize]| {
            let actual = actual(lens, 16);
            assert_eq!(eager.select(&actual), Some(0));
            &graph.entries[graph.select(&actual).unwrap()].spec
        };
        let decode = pick(&[1, 1, 1]).capture_shape(limits).unwrap();
        assert_eq!((decode.rows, decode.requests, decode.attention.unwrap().uniform_q_len), (4, 4, 1));
        let prefill = pick(&[5]);
        let single = prefill.capture_shape(limits).unwrap();
        assert_eq!((single.rows, single.requests, single.attention.unwrap().uniform_q_len), (9, 2, 0));
        let plan = SegmentCaptureProfile { requires_stable_plan: true, ..Default::default() };
        let length = SegmentCaptureProfile { requires_query_len_bound: true, ..Default::default() };
        for profile in [plan, length] {
            assert!((prefill.segment_policy)(&profile));
        }
        let mixed = pick(&[1, 4]);
        assert!(std::ptr::eq(mixed, pick(&[2, 2, 3])));
        assert_eq!(mixed.capture.unwrap().rows, 8);
        assert!(mixed.capture.unwrap().attention.is_none());
        assert!((mixed.segment_policy)(&Default::default()));
        for profile in [plan, length] {
            assert!(!(mixed.segment_policy)(&profile));
        }
        assert_eq!(pick(&[1, 2]).capture.unwrap().rows, 4);
        assert_eq!(pick(&[7, 6]).capture.unwrap().rows, 13);
        assert!(graph.select(&actual(&[14], 16)).is_none());
    }

    #[test]
    fn buckets_pad_by_at_most_their_step() {
        assert_eq!(decode_buckets(4), [1, 2, 4]);
        assert_eq!(decode_buckets(1), [1]);
        assert_eq!(decode_buckets(20), [1, 2, 4, 8, 16, 20]);
        let b = decode_buckets(256);
        assert_eq!(b[..9], [1, 2, 4, 8, 16, 24, 32, 40, 48]);
        assert_eq!(b[b.len() - 4..], [160, 192, 224, 256]);
        for n in 1..=256usize {
            let bucket = *b.iter().find(|&&x| x >= n).unwrap();
            let step = if n < 8 { n } else if n <= 64 { 8 } else if n <= 128 { 16 } else { 32 };
            assert!(bucket - n <= step.max(1), "{n} pads to {bucket}");
        }
    }
}
