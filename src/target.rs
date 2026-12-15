//! Logical execution identities shared by scheduling and execution. A split
//! refers to one pair of actual contexts for the lifetime of this engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Lane {
    Unified,
    Prefill,
    Decode,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SplitId(pub u16);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LayoutId {
    Full,
    Split(SplitId),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TargetId {
    pub lane: Lane,
    pub layout: LayoutId,
}
