//! Bump-offset arena over one `hal_api` allocation, plus the `Frame` scope that
//! rewinds it and the `Tensor` handle it hands out.
//!
//! Safety model: `frame(&mut self)` takes the arena exclusively, `tensor(&self)`
//! borrows the frame shared, and the bump cursor is `Cell` interior-mutable — so
//! "rewind while a tensor is still alive" simply does not typecheck. Distinct
//! tensors are distinct offsets (bump never overlaps), which is what makes
//! handing out `TensorMut` sound.

use core::marker::PhantomData;
use std::cell::{Cell, RefCell};
use std::sync::Arc;

use hal_api::backend::DeviceContext;
use hal_api::device::DeviceId;
use hal_api::dtype::DType;
use hal_api::error::{KernelError, Result};
use hal_api::memory::{Allocation, MemoryKind, Workspace};
use hal_api::shape::{Layout, MAX_RANK, Shape};
use hal_api::stream::Stream;
use hal_api::tensor::{DevicePtr, TensorDesc, TensorMut, TensorRef};
use hal_api::{Executor, PinnedScratch};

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
    poisoned: Cell<bool>,
}

impl DeviceArena {
    /// Reserves `bytes` from `ctx`'s allocator (real memory). Freed on drop.
    pub fn with_capacity(ctx: Arc<dyn DeviceContext>, bytes: usize) -> Result<Self> {
        let align = ctx.allocator().preferred_alignment();
        let slab = ctx
            .allocator()
            .allocate(bytes.max(1), align, MemoryKind::Device)?;
        let device = ctx.device();
        Ok(Self {
            device,
            base: slab.ptr,
            capacity: slab.size,
            align,
            cursor: Cell::new(0),
            high_water: Cell::new(0),
            backing: Backing::Real { ctx, slab },
            poisoned: Cell::new(false),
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
            poisoned: Cell::new(false),
        }
    }

    /// Opens a scope; all tensors allocated from it are freed when it drops.
    pub fn frame(&mut self) -> Frame<'_> {
        let stream = match &self.backing {
            Backing::Real { ctx, .. } => Some(FrameStream::Owned(ctx.default_stream().clone())),
            Backing::Counting => None,
        };
        self.frame_with_stream(stream, false)
    }

    /// Opens a frame whose asynchronous resources use `stream`. Use this when
    /// executing on a stream other than the context's default stream.
    pub fn frame_on(&mut self, stream: Arc<dyn Stream>) -> Frame<'_> {
        self.frame_with_stream(Some(FrameStream::Owned(stream)), true)
    }

    /// ScratchRing already gates device reuse with events. Only host staging
    /// requires a host-side drain when such a frame is dropped.
    pub(crate) fn frame_for_ring<'a>(&'a mut self, stream: &'a dyn Stream) -> Frame<'a> {
        self.frame_with_stream(Some(FrameStream::Borrowed(stream)), false)
    }

    fn frame_with_stream<'a>(
        &'a mut self,
        stream: Option<FrameStream<'a>>,
        drain_on_drop: bool,
    ) -> Frame<'a> {
        assert!(
            !self.poisoned.get(),
            "cannot reuse an arena with unconfirmed device work"
        );
        Frame {
            mark: self.cursor.get(),
            arena: self,
            stream,
            staging: RefCell::new(Vec::new()),
            drain_on_drop,
            finished: false,
        }
    }

    /// False after synchronization failed: backing must never be reused.
    pub fn completion_known(&self) -> bool {
        !self.poisoned.get()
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
        if self.poisoned.get() {
            // Retain both the allocation and its context when completion could
            // not be established. Device teardown, not normal reuse, owns it.
            std::mem::forget(std::mem::replace(&mut self.backing, Backing::Counting));
            return;
        }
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
    stream: Option<FrameStream<'a>>,
    staging: RefCell<Vec<PinnedScratch>>,
    drain_on_drop: bool,
    finished: bool,
}

enum FrameStream<'a> {
    Owned(Arc<dyn Stream>),
    Borrowed(&'a dyn Stream),
}

impl FrameStream<'_> {
    fn get(&self) -> &dyn Stream {
        match self {
            Self::Owned(stream) => &**stream,
            Self::Borrowed(stream) => *stream,
        }
    }
}

/// A view of host staging retained by the frame, including on helper errors.
/// Dropping this view never frees memory still referenced by queued copies.
pub(crate) struct Staging<'f> {
    workspace: Workspace<'f>,
}

impl Staging<'_> {
    pub(crate) fn workspace(&self) -> Workspace<'_> {
        Workspace {
            ptr: self.workspace.ptr,
            size: self.workspace.size,
            lifetime: PhantomData,
        }
    }
}

impl Frame<'_> {
    pub(crate) fn pinned_scratch(&self, exec: &Executor, bytes: usize) -> Result<Staging<'_>> {
        let pin = exec.pinned_scratch(bytes)?;
        let ws = pin.workspace();
        let workspace = Workspace {
            ptr: ws.ptr,
            size: ws.size,
            lifetime: PhantomData,
        };
        self.staging.borrow_mut().push(pin);
        Ok(Staging { workspace })
    }

    /// Waits before publishing results or releasing any frame-owned staging.
    /// Drop also calls this, so early returns from nested helpers are covered.
    pub fn finish(mut self) -> Result<()> {
        let result = self.drain();
        self.finished = true;
        result
    }

    fn drain(&self) -> Result<()> {
        if self.arena.poisoned.get() {
            return Err(KernelError::DeviceLost {
                device: self.arena.device,
                detail: "frame completion is unknown".into(),
            });
        }
        if let Some(stream) = &self.stream {
            if let Err(e) = stream.get().synchronize() {
                self.arena.poisoned.set(true);
                return Err(KernelError::DeviceLost {
                    device: self.arena.device,
                    detail: format!("frame synchronization failed: {e}"),
                });
            }
        }
        Ok(())
    }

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
        if !self.finished && (self.drain_on_drop || !self.staging.get_mut().is_empty()) {
            let _ = self.drain();
        }
        if self.arena.poisoned.get() {
            // A failed synchronization is not permission to free pinned input
            // or output buffers. Keep them until process/device teardown.
            std::mem::forget(std::mem::take(self.staging.get_mut()));
            return;
        }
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

    use hal_api::stream::{Event, StreamPriority};
    use std::any::Any;
    use std::sync::{
        Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    };
    use std::time::Duration;

    /// Delays host uploads until a drain, and can fail after an earlier upload
    /// was accepted. Checks host allocation ownership before dereferencing it.
    struct DeferredUploads {
        inner: Arc<dyn Stream>,
        context: std::sync::Weak<dyn DeviceContext>,
        baseline_refs: AtomicUsize,
        copies: AtomicUsize,
        drains: AtomicUsize,
        fail_drain: AtomicBool,
        queued: Mutex<Vec<(DevicePtr, DevicePtr, usize)>>,
    }

    impl DeferredUploads {
        fn new(ctx: &Arc<dyn DeviceContext>) -> Self {
            Self {
                inner: ctx.default_stream().clone(),
                context: Arc::downgrade(ctx),
                baseline_refs: AtomicUsize::new(0),
                copies: AtomicUsize::new(0),
                drains: AtomicUsize::new(0),
                fail_drain: AtomicBool::new(false),
                queued: Mutex::new(Vec::new()),
            }
        }
    }

    impl Stream for DeferredUploads {
        fn device(&self) -> DeviceId {
            self.inner.device()
        }
        fn priority(&self) -> StreamPriority {
            self.inner.priority()
        }
        fn synchronize(&self) -> Result<()> {
            self.drains.fetch_add(1, Ordering::SeqCst);
            if !self.queued.lock().unwrap().is_empty() {
                assert!(
                    self.context.strong_count() > self.baseline_refs.load(Ordering::SeqCst),
                    "staging freed before drain"
                );
            }
            if self.fail_drain.load(Ordering::SeqCst) {
                return Err(KernelError::Timeout {
                    op: "test_frame_drain",
                    millis: 1,
                });
            }
            for (dst, src, len) in std::mem::take(&mut *self.queued.lock().unwrap()) {
                self.inner.copy_h2d(dst, src, len)?;
            }
            self.inner.synchronize()
        }
        fn synchronize_timeout(&self, _: Duration) -> Result<()> {
            self.synchronize()
        }
        fn is_complete(&self) -> Result<bool> {
            Ok(self.queued.lock().unwrap().is_empty())
        }
        fn record_event(&self) -> Result<Box<dyn Event>> {
            self.synchronize()?;
            self.inner.record_event()
        }
        fn wait_event(&self, event: &dyn Event) -> Result<()> {
            self.inner.wait_event(event)
        }
        fn enqueue_host_callback(
            &self,
            callback: Box<dyn FnOnce() + Send + 'static>,
        ) -> Result<()> {
            self.synchronize()?;
            self.inner.enqueue_host_callback(callback)
        }
        fn copy_h2d(&self, dst: DevicePtr, src: DevicePtr, len: usize) -> Result<()> {
            if self.copies.fetch_add(1, Ordering::SeqCst) == 1 {
                return Err(KernelError::Internal("second upload failed".into()));
            }
            self.queued.lock().unwrap().push((dst, src, len));
            Ok(())
        }
        fn copy_d2h(&self, dst: DevicePtr, src: DevicePtr, len: usize) -> Result<()> {
            self.inner.copy_d2h(dst, src, len)
        }
        fn copy_d2d(&self, dst: DevicePtr, src: DevicePtr, len: usize) -> Result<()> {
            self.inner.copy_d2d(dst, src, len)
        }
        fn as_any(&self) -> &dyn Any {
            self
        }
    }

    fn upload_then_fail(frame: &Frame<'_>, exec: &Executor) -> Result<()> {
        let mut dst = frame.tensor(DType::U8, &[4]);
        let staging = frame.pinned_scratch(exec, 4)?;
        // SAFETY: this is newly allocated, host-accessible pinned memory.
        unsafe { std::ptr::write_bytes(staging.workspace().ptr.base as *mut u8, 7, 4) };
        exec.copy_h2d(dst.as_mut(), staging.workspace())?;
        exec.copy_h2d(dst.as_mut(), staging.workspace())?;
        Ok(())
    }

    #[test]
    fn helper_failure_keeps_staging_alive_until_frame_drains() {
        let Some(ctx) = open_ctx() else { return };
        let stream = Arc::new(DeferredUploads::new(&ctx));
        let exec = Executor::new(ctx.clone(), stream.clone());
        let mut arena = DeviceArena::with_capacity(ctx.clone(), 64).unwrap();
        let baseline = Arc::strong_count(&ctx);
        stream.baseline_refs.store(baseline, Ordering::SeqCst);
        {
            let frame = arena.frame_on(stream.clone());
            assert!(upload_then_fail(&frame, &exec).is_err());
            assert_eq!(stream.queued.lock().unwrap().len(), 1);
            assert_eq!(stream.drains.load(Ordering::SeqCst), 0);
            assert!(Arc::strong_count(&ctx) > baseline);
            // Drop performs the completion gate even without an explicit finish.
        }
        assert!(arena.completion_known());
        assert!(stream.queued.lock().unwrap().is_empty());
        assert_eq!(Arc::strong_count(&ctx), baseline);
        let frame = arena.frame_on(stream);
        assert_eq!(frame.tensor(DType::U8, &[4]).ptr().byte_offset, 0);
    }

    #[test]
    fn ring_uses_its_stream_for_staging_but_keeps_plain_scratch_asynchronous() {
        let Some(ctx) = open_ctx() else { return };
        let stream = Arc::new(DeferredUploads::new(&ctx));
        let exec = Executor::new(ctx.clone(), stream.clone());
        let mut ring = crate::tensor_mem::ScratchRing::new(ctx.clone(), 1, 64).unwrap();
        stream.baseline_refs.store(Arc::strong_count(&ctx), Ordering::SeqCst);
        {
            let frame = ring.begin(&*stream).unwrap();
            let _scratch = frame.tensor(DType::U8, &[4]);
        }
        assert_eq!(stream.drains.load(Ordering::SeqCst), 0, "scratch-only frames keep event-based reuse");
        ring.end(&*stream).unwrap();
        let before = stream.drains.load(Ordering::SeqCst);
        {
            let frame = ring.begin(&*stream).unwrap();
            assert!(upload_then_fail(&frame, &exec).is_err());
        }
        assert_eq!(stream.drains.load(Ordering::SeqCst), before + 1, "staging drains the ring's actual stream");
        assert!(stream.queued.lock().unwrap().is_empty());
        ring.end(&*stream).unwrap();
    }

    #[test]
    fn failed_drain_quarantines_staging_and_arena_backing() {
        let Some(ctx) = open_ctx() else { return };
        let stream = Arc::new(DeferredUploads::new(&ctx));
        let exec = Executor::new(ctx.clone(), stream.clone());
        let mut arena = DeviceArena::with_capacity(ctx.clone(), 64).unwrap();
        let baseline = Arc::strong_count(&ctx);
        stream.baseline_refs.store(baseline, Ordering::SeqCst);
        stream.fail_drain.store(true, Ordering::SeqCst);
        {
            let frame = arena.frame_on(stream.clone());
            assert!(upload_then_fail(&frame, &exec).is_err());
            assert!(matches!(
                frame.finish(),
                Err(KernelError::DeviceLost { .. })
            ));
        }
        assert!(!arena.completion_known());
        drop(arena);
        // The pinned allocation AND arena context stay alive. Leaking these
        // small allocations is deliberate: completion was never established.
        assert_eq!(Arc::strong_count(&ctx), baseline + 1);
        assert_eq!(stream.queued.lock().unwrap().len(), 1);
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
        let exec = Executor::new(ctx.clone(), stream.clone());
        let mut arena = DeviceArena::with_capacity(ctx.clone(), 4096).unwrap();

        let frame = arena.frame();
        let mut x = frame.tensor(DType::F32, &[HID]);
        let w = frame.tensor(DType::F32, &[HID]);

        // Backend-agnostic seed/read: staging + stream copies, no device deref.
        let xv = [1.0f32, 2.0, 3.0, 4.0];
        let wv = [1.0f32; HID];
        crate::testutil::upload(&ctx, &*stream, x.ptr(), &xv);
        crate::testutil::upload(&ctx, &*stream, w.ptr(), &wv);

        // out and input alias x exactly — the in-place path.
        let (out, input) = x.as_inout();
        exec.rms_norm(out, input, w.as_ref(), 1e-6).expect("rms_norm runs");

        let got = crate::testutil::download(&ctx, &*stream, x.ptr(), HID);
        let inv = 1.0 / (xv.iter().map(|v| v * v).sum::<f32>() / HID as f32 + 1e-6).sqrt();
        for i in 0..HID {
            assert!((got[i] - xv[i] * inv).abs() < 1e-5, "{} vs {}", got[i], xv[i] * inv);
        }
    }
}
