//! Bump-offset arena over one `hal_api` allocation, plus the `Frame` scope that
//! rewinds it and the `Tensor` handle it hands out.
//!
//! Safety model: `frame(&mut self)` takes the arena exclusively, `tensor(&self)`
//! borrows the frame shared, and the bump cursor is `Cell` interior-mutable — so
//! "rewind while a tensor is still alive" simply does not typecheck. Distinct
//! tensors are distinct offsets (bump never overlaps), which is what makes
//! handing out `TensorMut` sound.

use core::marker::PhantomData;
use std::cell::Cell;
use std::sync::Arc;

use hal_api::backend::DeviceContext;
use hal_api::device::DeviceId;
use hal_api::dtype::DType;
use hal_api::error::Result;
use hal_api::memory::{Allocation, MemoryKind};
use hal_api::shape::{Layout, Shape, MAX_RANK};
use hal_api::tensor::{DevicePtr, TensorDesc, TensorMut, TensorRef};

use super::dtype::dtype_bytes;

/// A tensor placed in an arena: a device pointer + descriptor, tied by lifetime
/// to the [`Frame`] it came from. Convert to `hal_api` views to feed kernels.
#[derive(Debug)]
pub struct Tensor<'a> {
    ptr: DevicePtr,
    desc: TensorDesc,
    device: DeviceId,
    _frame: PhantomData<&'a ()>,
}

impl Tensor<'_> {
    /// Read-only view for an operand.
    pub fn as_ref(&self) -> TensorRef<'_> {
        TensorRef { ptr: self.ptr, desc: self.desc, device: self.device, lifetime: PhantomData }
    }
    /// Writable view for an output. Exclusive by `&mut self`.
    pub fn as_mut(&mut self) -> TensorMut<'_> {
        TensorMut { ptr: self.ptr, desc: self.desc, device: self.device, lifetime: PhantomData }
    }
    /// Shape/dtype/layout descriptor.
    pub fn desc(&self) -> &TensorDesc {
        &self.desc
    }
    /// Device the bytes live on.
    pub fn device(&self) -> DeviceId {
        self.device
    }
    /// Backing pointer (base + byte offset within the slab).
    pub fn ptr(&self) -> DevicePtr {
        self.ptr
    }

    /// Views for an **in-place** op: an exclusive output and a read-only input
    /// over the *same* bytes. Only use for ops whose contract permits exact
    /// aliasing (e.g. `rms_norm`); partial overlap would be UB.
    ///
    /// Sound at the Rust level because both are owned descriptors (copies of
    /// ptr/desc), not references into `self`; they only share the `&mut self`
    /// lifetime, so `self` stays locked while they live. The device-memory
    /// aliasing is intended and upheld by the op's documented contract.
    pub fn as_inout(&mut self) -> (TensorMut<'_>, TensorRef<'_>) {
        let out = TensorMut { ptr: self.ptr, desc: self.desc, device: self.device, lifetime: PhantomData };
        let input = TensorRef { ptr: self.ptr, desc: self.desc, device: self.device, lifetime: PhantomData };
        (out, input)
    }
}

/// What backs an arena's bytes.
enum Backing {
    /// A real slab owned from `ctx`'s allocator; freed once on drop.
    Real { ctx: Arc<dyn DeviceContext>, slab: Allocation },
    /// No real memory: sizing/dry-run mode that only tracks the cursor.
    Counting,
}

/// A bump allocator over one reserved region (or a virtual counting region).
pub struct DeviceArena {
    device: DeviceId,
    base: DevicePtr,
    capacity: usize,
    align: usize,
    cursor: Cell<usize>,
    high_water: Cell<usize>,
    backing: Backing,
}

impl DeviceArena {
    /// Reserves `bytes` from `ctx`'s allocator (real memory). Freed on drop.
    pub fn with_capacity(ctx: Arc<dyn DeviceContext>, bytes: usize) -> Result<Self> {
        let align = ctx.allocator().preferred_alignment();
        let slab = ctx.allocator().allocate(bytes.max(1), align, MemoryKind::Device)?;
        let device = ctx.device();
        Ok(Self {
            device,
            base: slab.ptr,
            capacity: slab.size,
            align,
            cursor: Cell::new(0),
            high_water: Cell::new(0),
            backing: Backing::Real { ctx, slab },
        })
    }

    /// A counting arena: backs no memory, only records the high-water mark, for
    /// the shape-only sizing pass. `align` should match the target allocator's
    /// `preferred_alignment` so the measured peak matches a real run.
    pub fn counting(device: DeviceId, align: usize) -> Self {
        Self {
            device,
            base: DevicePtr { base: 0, byte_offset: 0 },
            capacity: usize::MAX,
            align: align.max(1),
            cursor: Cell::new(0),
            high_water: Cell::new(0),
            backing: Backing::Counting,
        }
    }

    /// Opens a scope; all tensors allocated from it are freed when it drops.
    pub fn frame(&mut self) -> Frame<'_> {
        Frame { mark: self.cursor.get(), arena: self }
    }

    /// Peak bytes ever in use — the number to size a real arena from.
    pub fn high_water(&self) -> usize {
        self.high_water.get()
    }

    /// Total reserved bytes (`usize::MAX` for a counting arena).
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Device the arena serves.
    pub fn device(&self) -> DeviceId {
        self.device
    }

    /// Sub-allocates `bytes` at the aligned cursor; advances it. Shared `&self`
    /// (cursor is `Cell`) so many tensors can be taken from one frame.
    fn bump(&self, bytes: usize) -> DevicePtr {
        let start = self.cursor.get().next_multiple_of(self.align);
        let end = start + bytes;
        assert!(end <= self.capacity, "arena out of memory: need {end} bytes, capacity {}", self.capacity);
        self.cursor.set(end);
        if end > self.high_water.get() {
            self.high_water.set(end);
        }
        DevicePtr { base: self.base.base, byte_offset: self.base.byte_offset + start }
    }
}

impl Drop for DeviceArena {
    fn drop(&mut self) {
        if let Backing::Real { ctx, slab } = &self.backing {
            // SAFETY: `slab` came from this ctx's allocator and is freed exactly
            // once here; no Frame/Tensor can still borrow it (they hold &mut/&).
            let _ = unsafe { ctx.allocator().deallocate(*slab) };
        }
    }
}

/// A scope over a [`DeviceArena`]. Holds the arena exclusively; on drop it
/// rewinds the cursor to where the frame started — a bulk free of every tensor
/// taken from it.
pub struct Frame<'a> {
    arena: &'a mut DeviceArena,
    mark: usize,
}

impl Frame<'_> {
    /// Allocates a contiguous tensor of `dtype` and `shape` in the arena.
    pub fn tensor(&self, dtype: DType, shape: &[usize]) -> Tensor<'_> {
        let elems: usize = shape.iter().product();
        let ptr = self.arena.bump(elems * dtype_bytes(dtype));
        Tensor { ptr, desc: TensorDesc { dtype, shape: to_shape(shape), layout: Layout::Contiguous }, device: self.arena.device, _frame: PhantomData }
    }

    /// Allocates a tensor with the same dtype and shape as `other`.
    pub fn tensor_like(&self, other: &Tensor<'_>) -> Tensor<'_> {
        let s = &other.desc.shape;
        self.tensor(other.desc.dtype, &s.dims[..s.rank as usize])
    }
}

impl Drop for Frame<'_> {
    fn drop(&mut self) {
        self.arena.cursor.set(self.mark);
    }
}

/// Builds a fixed-capacity `Shape` from a slice of extents.
fn to_shape(dims: &[usize]) -> Shape {
    assert!(dims.len() <= MAX_RANK, "rank {} exceeds MAX_RANK {MAX_RANK}", dims.len());
    let mut s = Shape { rank: dims.len() as u8, dims: [0; MAX_RANK] };
    s.dims[..dims.len()].copy_from_slice(dims);
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    use hal_api::device::{DeviceKind, OpGroup};
    use hal_api::{Executor, Registry};

    fn open_ctx() -> Option<Arc<dyn DeviceContext>> {
        crate::register();
        let backend = Registry::global().select_best().ok()?;
        let device = *backend.devices().unwrap_or_default().first()?;
        backend.open(device).ok()
    }

    // Deterministic, no backend needed: a counting arena's offset/rewind math.
    #[test]
    fn counting_arena_offsets_align_rewind_and_track_high_water() {
        let dev = DeviceId { kind: DeviceKind::Cpu, index: 0 };
        let mut arena = DeviceArena::counting(dev, 256);
        {
            let f = arena.frame();
            let a = f.tensor(DType::F32, &[4]); // 16 B at offset 0
            let b = f.tensor(DType::F32, &[8]); // 32 B, aligned up to 256
            assert_eq!(a.ptr().byte_offset, 0);
            assert_eq!(b.ptr().byte_offset, 256);
            assert_eq!(a.desc().shape.rank, 1);
        } // frame drops -> rewind
        assert_eq!(arena.high_water(), 256 + 32); // peak survives the rewind
        let f = arena.frame();
        let c = f.tensor(DType::F32, &[4]);
        assert_eq!(c.ptr().byte_offset, 0); // reused from the base
    }

    #[test]
    #[should_panic(expected = "out of memory")]
    fn overflowing_a_capped_arena_panics() {
        let dev = DeviceId { kind: DeviceKind::Cpu, index: 0 };
        let mut arena = DeviceArena::counting(dev, 1);
        arena.capacity = 8; // simulate a tiny real slab
        let f = arena.frame();
        let _ = f.tensor(DType::F32, &[4]); // 16 B > 8 B -> panic
    }

    // In-place rms_norm over the *same* arena buffer via `as_inout`, on the real
    // backend. Skips where there's no device or the backend lacks the Norm group.
    #[test]
    fn as_inout_runs_rms_norm_in_place() {
        const HID: usize = 4;
        let Some(ctx) = open_ctx() else {
            eprintln!("no device on this host; skipping");
            return;
        };
        if !ctx.capabilities().op_groups.contains(&OpGroup::Norm) {
            eprintln!("backend has no Norm group; skipping");
            return;
        }
        let stream = ctx.default_stream().clone();
        let exec = Executor::new(ctx.clone(), stream);
        let mut arena = DeviceArena::with_capacity(ctx.clone(), 4096).unwrap();

        let frame = arena.frame();
        let mut x = frame.tensor(DType::F32, &[HID]);
        let w = frame.tensor(DType::F32, &[HID]);

        // CPU backend: host address = DevicePtr.base + byte_offset.
        let host = |t: &Tensor<'_>| -> *mut f32 {
            let p = t.ptr();
            (p.base + p.byte_offset as u64) as *mut f32
        };
        let (xp, wp) = (host(&x), host(&w));
        let xv = [1.0f32, 2.0, 3.0, 4.0];
        let wv = [1.0f32; HID];
        unsafe {
            std::ptr::copy_nonoverlapping(xv.as_ptr(), xp, HID);
            std::ptr::copy_nonoverlapping(wv.as_ptr(), wp, HID);
        }

        // out and input alias x exactly — the in-place path.
        let (out, input) = x.as_inout();
        exec.rms_norm(out, input, w.as_ref(), 1e-6).expect("rms_norm runs");

        let got = unsafe { std::slice::from_raw_parts(xp as *const f32, HID) };
        let inv = 1.0 / (xv.iter().map(|v| v * v).sum::<f32>() / HID as f32 + 1e-6).sqrt();
        for i in 0..HID {
            assert!((got[i] - xv[i] * inv).abs() < 1e-5, "{} vs {}", got[i], xv[i] * inv);
        }
    }
}
