//! Segments: the pieces a layer's forward is made of, and what each can promise.
//!
//! A [`Module`](super::Module) is a list of **segments** run in order over one
//! layer [`Frame`]. Splitting a layer this way costs nothing in eager execution,
//! and lets a strategy capture part of a step. The strategy's capture decision
//! tells the recorder where to start and end each captured stretch.
//!
//! # Capture requirements
//!
//! Every launch the segment issues takes only addresses and shapes that are the
//! same on every step of the same shape: it never bakes in a value computed on the
//! host from this step's batch (a length, a slot, a token id). A segment that does,
//! such as a prefill attention planned for this step's ragged lengths, is
//! run directly between captured stretches.
//!
//! # One frame per layer
//!
//! A layer's segments share the layer's [`Frame`]: every allocation of every
//! segment comes from it, and it is dropped when the layer ends. What one segment
//! hands the next is filed in the frame under a name ([`Frame::put`], taken back
//! with [`Frame::take`]); anything not filed is private to the segment, and the
//! segments share no other state, since each is a call of its own.
//!
//! The frame is also what makes a partial replay possible. The walk calls
//! [`Frame::checkpoint`] before each segment and [`Frame::resume`] before each one
//! that runs, which do nothing on an ordinary frame. On a recording frame the first
//! notes where the cursors stood and what was filed; on a replaying frame the second
//! puts that back, so a segment that runs between replayed graphs finds the tensors
//! the skipped segments before it made, and allocates where the recorded one did.

use hal_api::error::Result;

use crate::tensor_mem::{Frame, Tensor};

use super::{Ctx, Inputs, Module};

/// What must stay stable across replays, beyond the bucket's tensor shapes and addresses.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SegmentCaptureProfile {
    /// The launch consumes a per-step plan whose captured arguments must survive re-planning.
    pub requires_stable_plan: bool,
    /// Per-request query lengths determine the launch geometry.
    pub requires_query_len_bound: bool,
}

/// An executable part of a module. Its weights and capture requirements live
/// with the code that issues its launches.
pub trait Segment: Send {
    /// Additional requirements for replay beyond fixed tensor shapes and addresses.
    fn capture_profile(&self) -> SegmentCaptureProfile {
        SegmentCaptureProfile::default()
    }

    /// Execute this segment against the layer frame.
    fn run<'f>(
        &self,
        h: &Tensor<'f>,
        frame: &'f Frame<'f>,
        ctx: &Ctx<'_>,
        inputs: &Inputs<'_>,
    ) -> Result<()>;
}

/// The name under which a module's last segment files its output.
pub const OUT: &str = "out";

/// Runs the module's segments in order on the shared frame.
pub fn run_segments<'f, M: Module + ?Sized>(
    module: &M,
    h: &Tensor<'f>,
    frame: &'f Frame<'f>,
    ctx: &Ctx<'_>,
    inputs: &Inputs<'_>,
) -> Result<Tensor<'f>> {
    for segment in module.segments() {
        segment.run(h, frame, ctx, inputs)?;
    }
    frame.take(OUT)
}
