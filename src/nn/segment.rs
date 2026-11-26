//! Segments: the pieces a layer's forward is made of, and what each can promise.
//!
//! A [`Module`](super::Module) is a list of **segments** run in order over one
//! layer [`Frame`]. Splitting a layer this way costs nothing in eager execution,
//! and it is what lets a CUDA graph cover *part* of a step: each segment says
//! whether it can be recorded and replayed ([`Replay`]), and an [`ExecuteType`]
//! decides, unit by unit, whether the walk over the model runs it, skips it because
//! a recorded graph already covers it, or records it.
//!
//! # What `Replay::Yes` promises
//!
//! Every launch the segment issues takes only addresses and shapes that are the
//! same on every step of the same shape: it never bakes in a value computed on the
//! host from this step's batch (a length, a slot, a token id). A segment that does,
//! such as a prefill attention planned for this step's ragged lengths, is
//! [`Replay::No`] and runs every step.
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

use crate::tensor_mem::{DeviceArena, Frame, Tensor};

use super::{Ctx, Inputs, Module};

/// Whether a segment's launches can be recorded into a graph and replayed. See the
/// [module docs](self) for what `Yes` promises.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Replay {
    /// Replayable: only fixed addresses and shapes, no per-step host values.
    Yes,
    /// Runs every step, outside any graph.
    No,
}

/// The name under which a module's last segment files its output.
pub const OUT: &str = "out";

/// What an [`ExecuteType`] tells the walk to do with a unit of work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Enter {
    /// Run it.
    Run,
    /// Do not: a recorded graph covers it.
    Skip,
}

/// How a walk over the layer stack executes its units: eagerly ([`Eager`]), as a
/// recording or as a replay. For each unit of the stack's forward, in order, it
/// decides whether the unit runs. A unit is a layer segment or the copy that ends
/// each layer. What comes before the stack (the embedding) and after it (the
/// post-processing) is not a unit: the caller runs it every step, outside whatever
/// the execute type records.
pub trait ExecuteType {
    fn enter(&mut self, replay: Replay) -> Result<Enter>;

    /// Called once, after the last unit of the walk and before anything the caller
    /// runs next. A recording closes the stretch it has open here, so the launches
    /// that follow the stack are not captured.
    fn end(&mut self) -> Result<()> {
        Ok(())
    }

    /// The frame layer `layer` runs in. A recording hands out frames that note
    /// their layer's steps, a replay frames that can bring them back.
    fn layer_frame<'a>(&mut self, arena: &'a DeviceArena, _layer: usize) -> Result<Frame<'a>> {
        Ok(arena.frame())
    }

    /// Layer `layer` is done; `frame` is its frame, about to drop.
    fn layer_done(&mut self, _layer: usize, _frame: &Frame<'_>) {}
}

/// Runs every unit: ordinary eager execution.
pub struct Eager;

impl ExecuteType for Eager {
    fn enter(&mut self, _: Replay) -> Result<Enter> {
        Ok(Enter::Run)
    }
}

/// Runs every segment of `module` in order over `frame` and returns what it filed
/// under [`OUT`]: the default [`Module::forward`].
pub fn run_segments<'f, M: Module + ?Sized>(
    module: &M,
    h: &Tensor<'f>,
    frame: &'f Frame<'f>,
    ctx: &Ctx<'_>,
    inputs: &Inputs<'_>,
) -> Result<Tensor<'f>> {
    for i in 0..module.segments() {
        module.run_segment(i, h, frame, ctx, inputs)?;
    }
    frame.take(OUT)
}
