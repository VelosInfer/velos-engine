//! Step strategy declarations, matching, and the recording owned by each entry.

use hal_api::ops::attention::PagedGraphMode;

use super::graph::GraphSlot;
use super::graph_strategy_shape::{
    fit_bounded, fit_query_key, fit_single_request, ActualShape, Fit, ShapeMatcher, StepShape,
};
use super::StepLimits;
use crate::target::{Lane, TargetId, LayoutId};
use crate::device_config::{Buckets, GraphPolicy, DEFAULT_FULL};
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

impl Buckets {
    fn resolve(self, min: usize, cap: usize, auto: fn(usize) -> Vec<usize>) -> Result<Vec<usize>, String> {
        let mut keys = match self {
            Self::Disabled => return Ok(Vec::new()),
            Self::Auto => auto(cap),
            Self::Explicit(ns) => {
                let mut keys = ns.to_vec();
                keys.sort_unstable();
                if keys.first().is_some_and(|&n| n < min) || keys.windows(2).any(|w| w[0] == w[1]) {
                    return Err(format!("invalid or duplicate graph buckets {ns:?}, minimum is {min}"));
                }
                keys
            }
        };
        keys.retain(|&n| n >= min && n <= cap);
        Ok(keys)
    }
}

impl StrategyConfig {
    /// Compatibility entry point for direct Runner users without a device profile.
    pub fn for_mode(mode: ExecutionMode, limits: StepLimits) -> Self {
        let id = TargetId { lane: Lane::Unified, layout: LayoutId::Full };
        Self::for_target(id, DEFAULT_FULL.unified, mode, limits).expect("valid default unified graph policy")
    }

    pub(crate) fn for_target(
        id: TargetId, policy: GraphPolicy, mode: ExecutionMode, limits: StepLimits,
    ) -> Result<Self, String> {
        if mode == ExecutionMode::Eager {
            return Ok(Self::with_fallback(limits, Vec::new()));
        }
        Self::expand(id.lane, policy, limits).map_err(|e| format!("{id:?}: {e}"))
    }

    fn expand(lane: Lane, policy: GraphPolicy, limits: StepLimits) -> Result<Self, String> {
        let mut graphs = Vec::new();
        let seqs = limits.max_seqs.min(limits.max_tokens);
        let single = limits.max_tokens.min(limits.max_context).min(i32::MAX as usize - 1);
        let rows = limits.max_tokens.min(limits.max_seqs.saturating_mul(limits.max_context));
        let GraphPolicy { full, piecewise } = policy;
        match lane {
            Lane::Unified => {
                // Full covers both uniform decode and single prompts. A key of 1 is decode only.
                for n in full.resolve(1, seqs, decode_buckets)? {
                    graphs.push(Self::decode(limits, n, true));
                }
                for n in full.resolve(1, single, token_buckets)?.into_iter().filter(|&n| n > 1) {
                    graphs.push(Self::single_full(limits, n));
                }
                if seqs >= 2 && limits.max_context > 1 {
                    for n in piecewise.resolve(3, rows, token_buckets)? {
                        graphs.push(Self::piecewise(limits, n, true));
                    }
                }
            }
            Lane::Prefill => {
                let single_keys = full.resolve(2, single, token_buckets)?;
                graphs.extend(single_keys.iter().map(|&n| Self::single_full(limits, n)));
                for n in piecewise.resolve(2, rows.min(i32::MAX as usize - 1), token_buckets)? {
                    // Auto may generate the same key for both. Full wins single-request
                    // ties. Only build the second entry if it can serve multiple prompts.
                    if single_keys.contains(&n) {
                        if matches!((full, piecewise), (Buckets::Explicit(_), Buckets::Explicit(_))) {
                            return Err(format!("duplicate explicit prefill token bucket {n}"));
                        }
                        if seqs < 2 || n == 2 {
                            continue;
                        }
                    }
                    graphs.push(Self::piecewise(limits, n, false));
                }
            }
            Lane::Decode => {
                let batches = full.resolve(1, seqs, decode_buckets)?;
                graphs.extend(batches.iter().map(|&n| Self::decode(limits, n, true)));
                for n in piecewise.resolve(1, seqs, decode_buckets)? {
                    if batches.contains(&n) {
                        return Err(format!("duplicate Full and Piecewise decode BS {n}"));
                    }
                    graphs.push(Self::decode(limits, n, false));
                }
            }
        }
        Ok(Self::with_fallback(limits, graphs))
    }

    pub(crate) fn has_capture(&self, limits: StepLimits) -> bool {
        self.strategies.iter().any(|s| s.capture_shape(limits).is_some())
    }

    fn decode(limits: StepLimits, n: usize, full: bool) -> StrategySpec {
        StrategySpec {
            shape: StepShape { max_requests: n, max_tokens: n, max_context: limits.max_context, query_lens: vec![1; n] },
            matcher: fit_query_key,
            segment_policy: if full { replay_all } else { tokenwise },
            capture: Some(CaptureShape {
                rows: n, requests: n, attention: full.then_some(PagedGraphMode { uniform_q_len: 1 }),
            }),
        }
    }

    fn piecewise(limits: StepLimits, n: usize, mixed: bool) -> StrategySpec {
        let requests = limits.max_seqs.min(n - 1);
        // Unified keeps the mixed layout. PD also accepts a single prompt
        // and keeps a dummy sequence at the exact key.
        let (rows, slots) = if mixed { (n, (requests + 1).min(n - 1)) } else { (n + 1, requests + 1) };
        StrategySpec {
            shape: StepShape { max_requests: requests, max_tokens: n, max_context: limits.max_context, query_lens: Vec::new() },
            matcher: if mixed { mixed_tokens } else { fit_bounded },
            segment_policy: tokenwise,
            capture: Some(CaptureShape { rows, requests: slots, attention: None }),
        }
    }

    fn single_full(limits: StepLimits, n: usize) -> StrategySpec {
        // A separate padding request keeps the recorded batch size fixed even at the key.
        StrategySpec {
            shape: StepShape { max_requests: 1, max_tokens: n, max_context: limits.max_context, query_lens: vec![n] },
            matcher: fit_single_request,
            segment_policy: replay_all,
            capture: Some(CaptureShape {
                rows: n + 1, requests: 2, attention: Some(PagedGraphMode { uniform_q_len: 0 }),
            }),
        }
    }

    fn with_fallback(limits: StepLimits, mut strategies: Vec<StrategySpec>) -> Self {
        strategies.push(StrategySpec {
            shape: StepShape {
                max_requests: limits.max_seqs, max_tokens: limits.max_tokens,
                max_context: limits.max_context, query_lens: Vec::new(),
            },
            matcher: fit_bounded,
            segment_policy: replay_none,
            capture: None,
        });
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
    use Buckets::{Auto, Disabled, Explicit};

    fn policy_table(lane: Lane, limits: StepLimits, full: Buckets, piecewise: Buckets) -> StrategyTable {
        let id = TargetId { lane, layout: LayoutId::Full };
        let policy = GraphPolicy { full, piecewise };
        StrategyTable::from_config(StrategyConfig::for_target(id, policy, ExecutionMode::Graph, limits).unwrap())
    }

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
    fn pd_prefill_selects_single_full_batched_piecewise_and_eager() {
        let limits = StepLimits { max_tokens: 32, max_seqs: 1, max_context: 32 };
        let table = policy_table(Lane::Prefill, limits, Explicit(&[8]), Explicit(&[16, 64]));
        assert_eq!(table.entries.len(), 3);
        let pick = |tokens| &table.entries[table.select(&actual(&[tokens], 32)).unwrap()].spec;
        let full = pick(6);
        let capture = full.capture_shape(limits).unwrap();
        assert_eq!((capture.rows, capture.requests, capture.attention.unwrap().uniform_q_len), (9, 2, 0));
        let piecewise = pick(12);
        let capture = piecewise.capture_shape(limits).unwrap();
        assert_eq!((capture.rows, capture.requests), (17, 2));
        assert!(capture.attention.is_none());
        assert!((piecewise.segment_policy)(&Default::default()));
        for profile in [
            SegmentCaptureProfile { requires_stable_plan: true, ..Default::default() },
            SegmentCaptureProfile { requires_query_len_bound: true, ..Default::default() },
        ] {
            assert!((full.segment_policy)(&profile));
            assert!(!(piecewise.segment_policy)(&profile));
        }
        assert!(pick(17).capture.is_none());
        assert!(table.select(&actual(&[4, 4], 32)).is_none());

        let multi = StepLimits { max_seqs: 2, max_context: 12, ..limits };
        let table = policy_table(Lane::Prefill, multi, Explicit(&[8]), Explicit(&[16]));
        for lens in [[4, 4], [4, 8], [6, 10]] {
            let index = table.select(&actual(&lens, 12)).unwrap();
            let capture = table.entries[index].spec.capture_shape(multi).unwrap();
            assert_eq!((capture.rows, capture.requests), (17, 3));
            assert!(capture.attention.is_none());
        }
        let index = table.select(&actual(&[10, 10], 12)).unwrap();
        assert!(table.entries[index].spec.capture.is_none());
    }

    #[test]
    fn pd_decode_uses_only_uniform_buckets_and_keeps_the_eager_fallback() {
        let limits = StepLimits { max_tokens: 128, max_seqs: 128, max_context: 256 };
        let table = policy_table(Lane::Decode, limits, Auto, Disabled);
        let captures: Vec<_> = table.entries.iter().filter_map(|s| s.spec.capture).collect();
        assert_eq!(captures.len() + 1, table.entries.len());
        assert!(captures.iter().all(|c| c.rows == c.requests && c.attention.unwrap().uniform_q_len == 1));
        for (bs, rows) in [(8, 8), (9, 16), (63, 64), (64, 64), (65, 80)] {
            let index = table.select(&actual(&vec![1; bs], 128)).unwrap();
            assert_eq!(table.entries[index].spec.capture.unwrap().rows, rows);
        }
        let eager = table.select(&actual(&[2], 128)).unwrap();
        assert!(table.entries[eager].spec.capture.is_none());
    }

    #[test]
    fn every_device_target_expands_its_own_policy_with_one_eager_fallback() {
        use crate::device_config::DeviceConfig;
        let limits = StepLimits { max_tokens: 64, max_seqs: 32, max_context: 64 };
        for total in [78, 132, 80] {
            let device = DeviceConfig::for_sms(total);
            let check = |lane, layout, policy| {
                let id = TargetId { lane, layout };
                for mode in [ExecutionMode::Eager, ExecutionMode::Graph] {
                    let cfg = StrategyConfig::for_target(id, policy, mode, limits).unwrap();
                    let enabled = mode == ExecutionMode::Graph && lane != Lane::Prefill;
                    assert_eq!(cfg.has_capture(limits), enabled, "{total} {id:?}");
                    assert_eq!(cfg.strategies.iter().filter(|s| s.capture.is_none()).count(), 1);
                    assert!(cfg.strategies.last().unwrap().capture.is_none());
                }
            };
            check(Lane::Unified, LayoutId::Full, device.full.unified);
            if total == 80 {
                assert!(device.partitions.is_empty());
                continue;
            }
            check(Lane::Prefill, LayoutId::Full, device.full.prefill);
            check(Lane::Decode, LayoutId::Full, device.full.decode);
            for row in device.partitions {
                check(Lane::Prefill, LayoutId::Split(row.id), row.prefill.graph);
                check(Lane::Decode, LayoutId::Split(row.id), row.decode.graph);
            }
        }
    }

    #[test]
    fn explicit_decode_buckets_are_local_bounded_and_unambiguous() {
        use crate::device_config::DeviceConfig;
        let limits = StepLimits { max_tokens: 64, max_seqs: 64, max_context: 128 };
        let device = DeviceConfig::for_sms(78);
        let mut small = device.partitions[0].clone();
        small.decode.graph = GraphPolicy { full: Explicit(&[4, 16, 128]), piecewise: Explicit(&[8]) };
        let compile = |row: &crate::device_config::SplitSpec| {
            let id = TargetId { lane: Lane::Decode, layout: LayoutId::Split(row.id) };
            StrategyConfig::for_target(id, row.decode.graph, ExecutionMode::Graph, limits)
        };
        let table = StrategyTable::from_config(compile(&small).unwrap());
        assert_eq!(table.entries.len(), 4);
        for (bs, rows, full) in [(3, 4, true), (6, 8, false), (9, 16, true)] {
            let index = table.select(&actual(&vec![1; bs], 32)).unwrap();
            let capture = table.entries[index].spec.capture.unwrap();
            assert_eq!((capture.rows, capture.attention.is_some()), (rows, full));
        }
        let index = table.select(&actual(&[1; 17], 32)).unwrap();
        assert!(table.entries[index].spec.capture.is_none());
        for other in device.partitions {
            let cfg = compile(other).unwrap();
            assert_eq!(cfg.strategies.len(), decode_buckets(64).len() + 1);
        }
        for invalid in [Explicit(&[0]), Explicit(&[2, 2]), Explicit(&[8])] {
            small.decode.graph.full = invalid;
            assert!(compile(&small).is_err());
        }
    }

    #[test]
    fn unified_and_prefill_expand_full_and_piecewise_independently() {
        let limits = StepLimits { max_tokens: 16, max_seqs: 4, max_context: 32 };
        let unified = policy_table(Lane::Unified, limits, Disabled, Explicit(&[8]));
        let prefill = policy_table(Lane::Prefill, limits, Auto, Auto);
        let capture = |table: &StrategyTable, lens: &[usize]| {
            let index = table.select(&actual(lens, 16)).unwrap();
            table.entries[index].spec.capture
        };
        assert!(capture(&unified, &[1, 1]).is_none());
        assert!(capture(&unified, &[6]).is_none());
        assert!(capture(&unified, &[2, 4]).unwrap().attention.is_none());
        assert!(capture(&prefill, &[6]).unwrap().attention.is_some());
        assert!(capture(&prefill, &[2, 4]).unwrap().attention.is_none());
        let id = TargetId { lane: Lane::Prefill, layout: LayoutId::Full };
        let conflicting = GraphPolicy { full: Explicit(&[8]), piecewise: Explicit(&[8]) };
        assert!(StrategyConfig::for_target(id, conflicting, ExecutionMode::Graph, limits).is_err());
        let disabled = policy_table(Lane::Unified, limits, Disabled, Disabled);
        assert_eq!(disabled.entries.len(), 1);
        assert!(capture(&disabled, &[1]).is_none());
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
