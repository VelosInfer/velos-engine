//! Physical layouts and mixed-load placement. Full-device routing and the
//! lifetime of active layouts belong to the coordinator.
use std::num::NonZeroUsize;

use super::Budget;
use crate::device_config::DeviceConfig;
pub use crate::device_config::{SplitSpec, TargetSpec};
pub use crate::target::SplitId;

/// The same rows that the engine realizes as Green Contexts.
pub fn partitions(total_sms: u32) -> Option<&'static [SplitSpec]> {
    let rows = DeviceConfig::for_sms(total_sms).partitions;
    (!rows.is_empty()).then_some(rows)
}

/// Independent per-step token budgets for P and D. Each selected request
/// costs at least one token, so the shared builder's request counter cannot
/// run out before the token budget. Recompute on P can include output tokens.
pub(crate) fn token_budgets(total_tokens: usize) -> [Budget; 2] {
    let prefill =
        Budget { total_tokens, prefill_tokens: total_tokens, decode_tokens: total_tokens, max_requests: total_tokens };
    [prefill, Budget { prefill_tokens: 0, ..prefill }]
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum DecodeLoad {
    Planned(NonZeroUsize),
    Forecast(NonZeroUsize),
}

pub(crate) trait PlacementPolicy {
    fn select_split(&self, load: DecodeLoad) -> Option<&SplitSpec>;
}

impl PlacementPolicy for [SplitSpec] {
    fn select_split(&self, load: DecodeLoad) -> Option<&SplitSpec> {
        let (DecodeLoad::Planned(n) | DecodeLoad::Forecast(n)) = load;
        self.iter().find(|row| row.decode_bs.contains(&n.get()))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TransitionMode {
    Strict,
    AllowDecodeTail,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixed_boundary_is_inclusive_at_64_for_planned_and_predicted_batches() {
        for total in [78, 132] {
            let splits = partitions(total).unwrap();
            for n in [1, 8, 9, 32, 63, 64, 65, 1024, usize::MAX] {
                let bs = NonZeroUsize::new(n).unwrap();
                for load in [DecodeLoad::Planned(bs), DecodeLoad::Forecast(bs)] {
                    let spec = splits.select_split(load).unwrap();
                    let expected = match total {
                        132 => (100, 32),
                        _ if n < 64 => (70, 8),
                        _ => (62, 16),
                    };
                    assert_eq!((spec.prefill.sms, spec.decode.sms), expected);
                }
            }
        }
        assert!(partitions(80).is_none());
    }

    #[test]
    fn placement_follows_the_declared_ranges_independently_of_split_ids() {
        let template = &partitions(78).unwrap()[0];
        let rows = [
            SplitSpec { decode_bs: 1..=4, id: SplitId(7), ..template.clone() },
            SplitSpec { decode_bs: 5..=9, id: SplitId(2), ..template.clone() },
            SplitSpec { decode_bs: 10..=usize::MAX, id: SplitId(5), ..template.clone() },
        ];
        for (n, expected) in [(4, 7), (5, 2), (9, 2), (10, 5)] {
            let bs = NonZeroUsize::new(n).unwrap();
            for load in [DecodeLoad::Planned(bs), DecodeLoad::Forecast(bs)] {
                assert_eq!(rows.select_split(load).unwrap().id, SplitId(expected));
            }
        }
    }
}
