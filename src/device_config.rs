//! One device declaration supplies both mixed-load routing and the recording
//! policy of each target. Only targets used by the selected mode are built.
use std::ops::RangeInclusive;

use crate::target::SplitId;
use Buckets::{Auto, Disabled};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Buckets {
    /// No capture for this part of the target's policy.
    Disabled,
    /// Use the lane's standard batch-size or token ladder.
    Auto,
    /// Only the listed keys that fit this runner's limits.
    Explicit(&'static [usize]),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GraphPolicy {
    pub full: Buckets,
    pub piecewise: Buckets,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct FullConfig {
    pub unified: GraphPolicy,
    pub prefill: GraphPolicy,
    pub decode: GraphPolicy,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TargetSpec {
    pub sms: u32,
    pub graph: GraphPolicy,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SplitSpec {
    /// Actual or forecast decode requests, before graph padding.
    pub decode_bs: RangeInclusive<usize>,
    pub id: SplitId,
    pub prefill: TargetSpec,
    pub decode: TargetSpec,
}

pub(crate) struct DeviceConfig {
    pub full: FullConfig,
    pub partitions: &'static [SplitSpec],
}

pub(crate) const DEFAULT_FULL: FullConfig = FullConfig {
    unified: GraphPolicy { full: Auto, piecewise: Auto },
    prefill: GraphPolicy { full: Disabled, piecewise: Disabled },
    decode: GraphPolicy { full: Auto, piecewise: Disabled },
};

const SM78: DeviceConfig = DeviceConfig {
    full: DEFAULT_FULL,
    partitions: checked(
        78,
        &[
            SplitSpec {
                decode_bs: 1..=63,
                id: SplitId(0),
                prefill: TargetSpec { sms: 70, graph: GraphPolicy { full: Disabled, piecewise: Disabled } },
                decode: TargetSpec { sms: 8, graph: GraphPolicy { full: Auto, piecewise: Disabled } },
            },
            SplitSpec {
                decode_bs: 64..=usize::MAX,
                id: SplitId(1),
                prefill: TargetSpec { sms: 62, graph: GraphPolicy { full: Disabled, piecewise: Disabled } },
                decode: TargetSpec { sms: 16, graph: GraphPolicy { full: Auto, piecewise: Disabled } },
            },
        ],
    ),
};

const SM132: DeviceConfig = DeviceConfig {
    full: DEFAULT_FULL,
    partitions: checked(
        132,
        &[SplitSpec {
            decode_bs: 1..=usize::MAX,
            id: SplitId(0),
            prefill: TargetSpec { sms: 100, graph: GraphPolicy { full: Disabled, piecewise: Disabled } },
            decode: TargetSpec { sms: 32, graph: GraphPolicy { full: Auto, piecewise: Disabled } },
        }],
    ),
};

impl DeviceConfig {
    /// Devices without a split table can still use ordinary full-device execution.
    pub(crate) fn for_sms(total_sms: u32) -> &'static Self {
        match total_sms {
            78 => &SM78,
            132 => &SM132,
            _ => &Self { full: DEFAULT_FULL, partitions: &[] },
        }
    }
}

/// Every positive BS must match exactly one partition at compile time.
const fn checked(total: u32, rows: &[SplitSpec]) -> &[SplitSpec] {
    let mut end = 0;
    let mut i = 0;
    while i < rows.len() {
        let row = &rows[i];
        let bs = &row.decode_bs;
        assert!(end < usize::MAX && *bs.start() == end + 1, "gap or overlap in PD decode BS ranges");
        assert!(*bs.start() <= *bs.end(), "empty PD decode BS range");
        assert!(row.prefill.sms > 0 && row.decode.sms > 0 && row.prefill.sms + row.decode.sms == total);
        let mut j = 0;
        while j < i {
            assert!(rows[j].id.0 != row.id.0, "duplicate PD split ID");
            j += 1;
        }
        end = *bs.end();
        i += 1;
    }
    assert!(end == usize::MAX, "PD decode BS ranges must cover all positive sizes");
    rows
}
