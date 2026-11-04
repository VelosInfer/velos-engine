//! K-way ring of scratch arenas with event-gated recycling — for overlapping a
//! layer's work with the next layer's across streams. It round-robins slots and,
//! before reusing a slot, makes the stream wait on that slot's last-use event,
//! so a rewind never races in-flight work. Peak memory = `slots * bytes_each`,
//! bounded regardless of layer count. See `docs/tensor-memory.md` §6–§7.
//!
//! Usage per layer: [`begin`](ScratchRing::begin) (waits on the slot's prior
//! work, returns a frame) → allocate + enqueue ops → drop the frame →
//! [`end`](ScratchRing::end) (records completion, advances the ring).

use std::sync::Arc;

use hal_api::backend::DeviceContext;
use hal_api::error::Result;
use hal_api::stream::{Event, Stream};

use super::arena::{DeviceArena, Frame};

/// A ring of equally-sized scratch arenas guarded by per-slot completion events.
pub struct ScratchRing {
    arenas: Vec<DeviceArena>,
    last_use: Vec<Option<Box<dyn Event>>>,
    cursor: usize,
    pending: Option<usize>,
}

impl ScratchRing {
    /// Builds `slots` arenas of `bytes_each` from `ctx`. `slots` = overlap depth
    /// + 1 (2 covers one-layer-ahead overlap; 1 degenerates to a single arena).
    pub fn new(ctx: Arc<dyn DeviceContext>, slots: usize, bytes_each: usize) -> Result<Self> {
        assert!(slots >= 1, "ScratchRing needs at least one slot");
        let mut arenas = Vec::with_capacity(slots);
        for _ in 0..slots {
            arenas.push(DeviceArena::with_capacity(ctx.clone(), bytes_each)?);
        }
        Ok(Self {
            last_use: (0..slots).map(|_| None).collect(),
            arenas,
            cursor: 0,
            pending: None,
        })
    }

    /// Number of slots (the memory multiplier over single-layer scratch).
    pub fn slots(&self) -> usize {
        self.arenas.len()
    }

    /// Claims the next slot: makes `stream` wait on that slot's previous work,
    /// then hands back a fresh [`Frame`] to fill. Pair with [`ScratchRing::end`]
    /// after the layer's ops are enqueued (drop the frame first).
    pub fn begin<'a>(&'a mut self, stream: &'a dyn Stream) -> Result<Frame<'a>> {
        assert!(
            self.pending.is_none(),
            "ScratchRing::begin called twice without end"
        );
        let slot = self.cursor;
        if let Some(ev) = self.last_use[slot].take() {
            stream.wait_event(ev.as_ref())?; // gate reuse behind prior consumers
        }
        self.pending = Some(slot);
        Ok(self.arenas[slot].frame_for_ring(stream))
    }

    /// Records completion of this layer's ops on `stream` into the slot (so it
    /// isn't reused until they finish) and advances the ring. Call once, after
    /// the [`ScratchRing::begin`] frame has been dropped.
    pub fn end(&mut self, stream: &dyn Stream) -> Result<()> {
        let slot = self.pending.take().expect("ScratchRing::end without begin");
        self.last_use[slot] = Some(stream.record_event()?);
        self.cursor = (slot + 1) % self.arenas.len();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use hal_api::dtype::DType;

    fn open_ctx() -> Option<Arc<dyn DeviceContext>> {
        crate::register();
        let backend = hal_api::Registry::global().select_best().ok()?;
        let device = *backend.devices().unwrap_or_default().first()?;
        backend.open(device).ok()
    }

    #[test]
    fn ring_rotates_slots_and_each_frame_starts_fresh() {
        let Some(ctx) = open_ctx() else {
            eprintln!("no device on this host; skipping");
            return;
        };
        let stream = ctx.default_stream().clone();
        let mut ring = ScratchRing::new(ctx.clone(), 2, 4096).unwrap();
        assert_eq!(ring.slots(), 2);

        let mut offsets = Vec::new();
        for _ in 0..4 {
            // 4 "layers" over a 2-slot ring
            let f = ring.begin(&*stream).unwrap();
            let t = f.tensor(DType::F32, &[16]);
            offsets.push(t.ptr().byte_offset);
            drop(f);
            ring.end(&*stream).unwrap();
        }
        assert!(offsets.iter().all(|&off| off == 0), "each frame rewinds its slot");
    }
}
