//! Bump-offset arena over one `hal_api` allocation, plus the `Frame` scope that
//! rewinds it and the `Tensor` handle it hands out.
//!
//! Safety model: `tensor(&self)` borrows its frame shared and the bump cursor is
//! `Cell` interior-mutable, so a frame cannot drop (rewind) while its tensors are
//! alive. Several frames may be open on one arena, but they are a stack: only the
//! youngest may allocate and they must drop youngest first (both checked at
//! runtime), otherwise a rewind would free memory an older frame still hands out.
//! Distinct tensors are distinct offsets (bump never overlaps), which is what
//! makes handing out `TensorMut` sound.
//!
//! The arena also owns a pinned host region, cut by its own cursor under the same
//! frame discipline ([`Frame::pinned_scratch`]). Frames know nothing about
//! streams: rewinding a frame makes its device and host bytes reusable at once,
//! so whoever queued asynchronous work that reads or writes them must have
//! synchronized before the frame drops.

use core::marker::PhantomData;
use std::cell::{Cell, RefCell};
use std::sync::Arc;

use hal_api::backend::DeviceContext;
use hal_api::device::DeviceId;
use hal_api::dtype::DType;
use hal_api::error::{KernelError, Result};
use hal_api::memory::{Allocation, MemoryKind, Workspace};
use hal_api::quant::{PackFormat, QuantGranularity, QuantScheme, QuantizedTensorMut, QuantizedTensorRef, ScaleLayout};
use hal_api::shape::{Layout, MAX_RANK, Shape};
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

impl<'a> Tensor<'a> {
    /// A tensor over memory that is already placed, from its address and
    /// description: a re-description of a tensor's own bytes, or a window of one.
    ///
    /// The caller guarantees `ptr`/`desc` name live memory of the frame `'a`
    /// stands for, and that no other `&mut` view of those bytes is in use.
    pub(crate) fn from_parts(ptr: DevicePtr, desc: TensorDesc, device: DeviceId) -> Self {
        Self { ptr, desc, device, _frame: PhantomData }
    }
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

/// A quantized tensor placed in an arena: the packed payload and the block scales
/// as two arena tensors, plus the format metadata `hal_api` needs to read them.
/// Convert to `hal_api` views to feed kernels, like [`Tensor`].
#[derive(Debug)]
pub struct QuantTensor<'a> {
    packed: Tensor<'a>,
    scales: Tensor<'a>,
    scheme: QuantScheme,
    pack: PackFormat,
    scale_layout: ScaleLayout,
    logical_shape: Shape,
}

impl QuantTensor<'_> {
    /// Read-only view for an operand.
    pub fn as_ref(&self) -> QuantizedTensorRef<'_> {
        QuantizedTensorRef {
            packed: self.packed.as_ref(),
            scales: self.scales.as_ref(),
            zero_points: None,
            group_bias: None,
            scheme: self.scheme,
            pack: self.pack,
            scale_layout: self.scale_layout,
            logical_shape: self.logical_shape,
        }
    }
    /// Writable view for the destination of a quantize op. Exclusive by `&mut self`.
    pub fn as_mut(&mut self) -> QuantizedTensorMut<'_> {
        QuantizedTensorMut {
            packed: self.packed.as_mut(),
            scales: self.scales.as_mut(),
            zero_points: None,
            scheme: self.scheme,
            pack: self.pack,
            scale_layout: self.scale_layout,
            logical_shape: self.logical_shape,
        }
    }
    /// Logical (dequantized) extents.
    pub fn logical_shape(&self) -> &Shape {
        &self.logical_shape
    }
    /// Device the bytes live on.
    pub fn device(&self) -> DeviceId {
        self.packed.device
    }
}

/// Either kind of arena tensor, for code that holds both without caring which.
/// Kernels still take the concrete views: match to reach them.
#[derive(Debug)]
pub enum AnyTensor<'a> {
    Dense(Tensor<'a>),
    Quant(QuantTensor<'a>),
}

impl AnyTensor<'_> {
    /// Extents of the values the tensor represents: the shape itself for a dense
    /// tensor, the dequantized extents for a quantized one.
    pub fn logical_shape(&self) -> &Shape {
        match self {
            AnyTensor::Dense(t) => &t.desc.shape,
            AnyTensor::Quant(q) => q.logical_shape(),
        }
    }
    /// Device the bytes live on.
    pub fn device(&self) -> DeviceId {
        match self {
            AnyTensor::Dense(t) => t.device(),
            AnyTensor::Quant(q) => q.device(),
        }
    }
    /// The dense tensor, if this is one.
    pub fn as_dense(&self) -> Option<&Tensor<'_>> {
        match self {
            AnyTensor::Dense(t) => Some(t),
            AnyTensor::Quant(_) => None,
        }
    }
    /// The quantized tensor, if this is one.
    pub fn as_quant(&self) -> Option<&QuantTensor<'_>> {
        match self {
            AnyTensor::Quant(q) => Some(q),
            AnyTensor::Dense(_) => None,
        }
    }
}

impl<'a> From<Tensor<'a>> for AnyTensor<'a> {
    fn from(t: Tensor<'a>) -> Self {
        AnyTensor::Dense(t)
    }
}

impl<'a> From<QuantTensor<'a>> for AnyTensor<'a> {
    fn from(q: QuantTensor<'a>) -> Self {
        AnyTensor::Quant(q)
    }
}

/// What backs an arena's bytes.
enum Backing {
    /// Slabs owned from `ctx`'s allocator; freed once on drop. `pinned` is the
    /// host staging region, absent when none was requested.
    Real { ctx: Arc<dyn DeviceContext>, slab: Allocation, pinned: Option<Allocation> },
    /// No real memory: sizing/dry-run mode that only tracks the cursors.
    Counting,
}

/// A bump cursor with its high-water mark.
struct Cursor {
    at: Cell<usize>,
    high_water: Cell<usize>,
}

impl Cursor {
    fn new() -> Self {
        Self { at: Cell::new(0), high_water: Cell::new(0) }
    }

    /// Advances past `bytes` at `align`; returns the start offset.
    fn bump(&self, bytes: usize, align: usize, capacity: usize, what: &str) -> usize {
        let start = self.at.get().next_multiple_of(align);
        let end = start + bytes;
        assert!(end <= capacity, "{what} out of memory: need {end} bytes, capacity {capacity}");
        self.at.set(end);
        if end > self.high_water.get() {
            self.high_water.set(end);
        }
        start
    }
}

/// A bump allocator over one reserved device region (or a virtual counting
/// region), plus an optional pinned host region cut the same way.
pub struct DeviceArena {
    device: DeviceId,
    base: DevicePtr,
    capacity: usize,
    align: usize,
    cursor: Cursor,
    pinned_base: DevicePtr,
    pinned_capacity: usize,
    pinned_cursor: Cursor,
    backing: Backing,
    /// How many times a workspace is charged ([`Frame::workspace`]): 1 on a real
    /// arena, more on a counting one, so an arena sized from it has room behind
    /// every workspace.
    workspace_factor: usize,
    /// Number of open frames; only the youngest may allocate, because dropping
    /// it rewinds the cursors past anything an older frame took meanwhile.
    depth: Cell<usize>,
}

impl DeviceArena {
    /// Reserves `bytes` of device memory from `ctx`'s allocator, with no pinned
    /// host region. Freed on drop.
    pub fn with_capacity(ctx: Arc<dyn DeviceContext>, bytes: usize) -> Result<Self> {
        Self::with_pinned(ctx, bytes, 0)
    }

    /// Like [`with_capacity`](Self::with_capacity), plus `pinned_bytes` of pinned
    /// host memory for [`Frame::pinned_scratch`].
    pub fn with_pinned(ctx: Arc<dyn DeviceContext>, bytes: usize, pinned_bytes: usize) -> Result<Self> {
        let align = ctx.allocator().preferred_alignment();
        let slab = ctx.allocator().allocate(bytes.max(1), align, MemoryKind::Device)?;
        let pinned = if pinned_bytes == 0 {
            None
        } else {
            match ctx.allocator().allocate(pinned_bytes, align, MemoryKind::HostPinned) {
                Ok(p) => Some(p),
                Err(e) => {
                    // SAFETY: `slab` came from this allocator and is not used again.
                    let _ = unsafe { ctx.allocator().deallocate(slab) };
                    return Err(e);
                }
            }
        };
        let device = ctx.device();
        Ok(Self {
            device,
            base: slab.ptr,
            capacity: slab.size,
            align,
            cursor: Cursor::new(),
            pinned_base: pinned.map_or(DevicePtr { base: 0, byte_offset: 0 }, |p| p.ptr),
            pinned_capacity: pinned.map_or(0, |p| p.size),
            pinned_cursor: Cursor::new(),
            backing: Backing::Real { ctx, slab, pinned },
            workspace_factor: 1,
            depth: Cell::new(0),
        })
    }

    /// A counting arena: backs no memory, only records the high-water marks, for
    /// the shape-only sizing pass. `align` should match the target allocator's
    /// `preferred_alignment` so the measured peak matches a real run. Its pinned
    /// scratch has no host memory behind it: never write through it.
    pub fn counting(device: DeviceId, align: usize) -> Self {
        Self::counting_with_workspace_factor(device, align, 1)
    }

    /// A counting arena that charges every workspace `factor` times its size (see
    /// [`Frame::workspace`]). Activations and staging are counted exactly; the
    /// scratch an operator asks for is sized by the operator's backend, which is
    /// what a margin is for.
    pub fn counting_with_workspace_factor(device: DeviceId, align: usize, factor: usize) -> Self {
        Self {
            device,
            base: DevicePtr { base: 0, byte_offset: 0 },
            capacity: usize::MAX,
            align: align.max(1),
            cursor: Cursor::new(),
            pinned_base: DevicePtr { base: 0, byte_offset: 0 },
            pinned_capacity: usize::MAX,
            pinned_cursor: Cursor::new(),
            backing: Backing::Counting,
            workspace_factor: factor.max(1),
            depth: Cell::new(0),
        }
    }

    /// Opens a scope; all tensors and pinned scratch allocated from it are freed
    /// when it drops.
    pub fn frame(&self) -> Frame<'_> {
        self.open(Trace::Off)
    }

    /// A frame that notes, before each step of its layer, the state a replay will
    /// need (see [`Frame::checkpoint`]). Take the result with
    /// [`Frame::take_trace`] before the frame drops.
    pub(crate) fn frame_recording(&self) -> Frame<'_> {
        self.open(Trace::Record(RefCell::new(LayerTrace::default())))
    }

    /// A frame that can bring back what `trace` recorded (see [`Frame::resume`]).
    pub(crate) fn frame_replaying(&self, trace: Arc<LayerTrace>) -> Frame<'_> {
        self.open(Trace::Replay(trace))
    }

    fn open(&self, trace: Trace) -> Frame<'_> {
        let depth = self.depth.get();
        self.depth.set(depth + 1);
        let (mark, pinned_mark) = (self.cursor.at.get(), self.pinned_cursor.at.get());
        Frame {
            arena: self,
            mark,
            pinned_mark,
            depth,
            slots: RefCell::new(Vec::new()),
            trace,
            anchor: Cell::new(FramePos { device: mark, pinned: pinned_mark }),
        }
    }

    /// Peak device bytes ever in use: the number to size a real arena from.
    pub fn high_water(&self) -> usize {
        self.cursor.high_water.get()
    }

    /// Peak pinned host bytes ever in use.
    pub fn pinned_high_water(&self) -> usize {
        self.pinned_cursor.high_water.get()
    }

    /// Total reserved device bytes (`usize::MAX` for a counting arena).
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Total reserved pinned host bytes (`usize::MAX` for a counting arena).
    pub fn pinned_capacity(&self) -> usize {
        self.pinned_capacity
    }

    /// Device the arena serves.
    pub fn device(&self) -> DeviceId {
        self.device
    }

    /// Sub-allocates `bytes` at the aligned cursor; advances it. Shared `&self`
    /// (cursor is `Cell`) so many tensors can be taken from one frame.
    fn bump(&self, bytes: usize) -> DevicePtr {
        let start = self.cursor.bump(bytes, self.align, self.capacity, "arena");
        DevicePtr { base: self.base.base, byte_offset: self.base.byte_offset + start }
    }

    /// Pinned memory is host-addressable and callers use `base` as the host
    /// address, so the cut offset is folded into `base`.
    fn bump_pinned(&self, bytes: usize) -> DevicePtr {
        let start = self.pinned_cursor.bump(bytes, self.align, self.pinned_capacity, "pinned arena");
        DevicePtr { base: self.pinned_base.base + start as u64, byte_offset: self.pinned_base.byte_offset }
    }
}

impl Drop for DeviceArena {
    fn drop(&mut self) {
        if let Backing::Real { ctx, slab, pinned } = &self.backing {
            // SAFETY: both regions came from this ctx's allocator and are freed
            // exactly once here; no Frame/Tensor can still borrow them.
            unsafe {
                let _ = ctx.allocator().deallocate(*slab);
                if let Some(pinned) = pinned {
                    let _ = ctx.allocator().deallocate(*pinned);
                }
            }
        }
    }
}

/// A scope over a [`DeviceArena`]. On drop it rewinds both cursors to where the
/// frame started, a bulk free of every tensor and pinned buffer taken from it.
/// It does not synchronize: work queued against its memory must be complete by
/// then.
///
/// A frame also keeps a table of **named tensors**: [`put`](Frame::put) files a
/// tensor under a key and [`take`](Frame::take) hands it back, which is how the
/// pieces of one layer pass tensors to each other without sharing locals. The keys
/// mean nothing here. What a frame can do with the table is be *traced*: a
/// recording frame ([`DeviceArena::frame_recording`]) notes, before each step of a
/// layer, where its cursors stood and which keys were live; a replaying frame
/// ([`DeviceArena::frame_replaying`]) puts exactly that back on
/// [`resume`](Frame::resume), so a step that runs after others were skipped finds
/// the tensors they made, at the addresses they were made at.
pub struct Frame<'a> {
    arena: &'a DeviceArena,
    mark: usize,
    pinned_mark: usize,
    depth: usize,
    /// The named tensors currently on offer, as plain addresses.
    slots: RefCell<Vec<Slot>>,
    trace: Trace,
    /// Where the cursors stood at the last [`resume`](Frame::resume), or at the
    /// start: a cursor still there means nothing was allocated since.
    anchor: Cell<FramePos>,
}

/// Where a [`Frame`] has allocated up to, on both regions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FramePos {
    device: usize,
    pinned: usize,
}

/// One named tensor of a frame: its address and description, not a borrow.
#[derive(Clone, Copy, Debug)]
struct Slot {
    key: &'static str,
    ptr: DevicePtr,
    desc: TensorDesc,
    device: DeviceId,
}

/// The frame's state when a step of its layer was about to start.
#[derive(Clone, Debug)]
struct Checkpoint {
    pos: FramePos,
    slots: Vec<Slot>,
}

/// What a recording frame saw of its layer: one [`Checkpoint`] per step, in order.
/// A replaying frame is built from it.
#[derive(Clone, Debug, Default)]
pub struct LayerTrace {
    at: Vec<Checkpoint>,
}

/// Whether, and how, a frame follows a [`LayerTrace`].
enum Trace {
    Off,
    Record(RefCell<LayerTrace>),
    Replay(Arc<LayerTrace>),
}

/// A window of the arena's pinned host region. Reading or writing it from the
/// host is only valid on a real arena.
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
    /// The frame's current allocation position.
    fn position(&self) -> FramePos {
        FramePos { device: self.arena.cursor.at.get(), pinned: self.arena.pinned_cursor.at.get() }
    }

    /// Moves the allocation position to `pos`, taken earlier from this frame. A
    /// forward move skips over what a step that was not run would have allocated;
    /// the frame still rewinds to its own mark when it drops.
    fn seek(&self, pos: FramePos) {
        self.assert_innermost();
        assert!(
            pos.device >= self.mark && pos.pinned >= self.pinned_mark,
            "seek to a position before the frame started"
        );
        self.arena.cursor.at.set(pos.device);
        self.arena.pinned_cursor.at.set(pos.pinned);
        // Keep the high-water marks honest: the skipped allocations were made.
        self.arena.cursor.high_water.set(self.arena.cursor.high_water.get().max(pos.device));
        self.arena.pinned_cursor.high_water.set(self.arena.pinned_cursor.high_water.get().max(pos.pinned));
    }

    /// `bytes` of pinned host memory, valid until the frame drops. Copies queued
    /// from or into it must complete (synchronize) before then.
    pub(crate) fn pinned_scratch(&self, bytes: usize) -> Staging<'_> {
        self.assert_innermost();
        let ptr = self.arena.bump_pinned(bytes);
        Staging { workspace: Workspace { ptr, size: bytes, lifetime: PhantomData } }
    }

    fn assert_innermost(&self) {
        assert_eq!(
            self.depth + 1,
            self.arena.depth.get(),
            "allocation from a frame that has a younger frame still open"
        );
    }

    /// Scratch for an operator that takes its temporaries as a workspace: `bytes`
    /// (at least one) of device memory, as a `U8` tensor. **Every workspace is
    /// requested here**, not through [`tensor`](Self::tensor), so that whatever
    /// margin sizing wants behind workspaces is applied in this one place: a
    /// counting arena charges `workspace_factor` times `bytes` (and hands out the
    /// same address), the real arena exactly `bytes`.
    pub fn workspace(&self, bytes: usize) -> Tensor<'_> {
        self.assert_innermost();
        let n = bytes.max(1);
        let ptr = self.arena.bump(n.saturating_mul(self.arena.workspace_factor));
        Tensor { ptr, desc: TensorDesc { dtype: DType::U8, shape: to_shape(&[n]), layout: Layout::Contiguous }, device: self.arena.device, _frame: PhantomData }
    }

    /// Pinned host memory used as an operator's workspace (the attention plan stages
    /// its work lists through it): [`pinned_scratch`](Self::pinned_scratch), charged
    /// like [`workspace`](Self::workspace).
    pub(crate) fn pinned_workspace(&self, bytes: usize) -> Staging<'_> {
        self.assert_innermost();
        let ptr = self.arena.bump_pinned(bytes.saturating_mul(self.arena.workspace_factor));
        Staging { workspace: Workspace { ptr, size: bytes, lifetime: PhantomData } }
    }

    /// Allocates a contiguous tensor of `dtype` and `shape` in the arena: an
    /// activation, counted exactly. Not for scratch: see [`workspace`](Self::workspace).
    pub fn tensor(&self, dtype: DType, shape: &[usize]) -> Tensor<'_> {
        debug_assert!(dtype != DType::U8, "scratch is requested with Frame::workspace, so that its margin is applied in one place");
        self.assert_innermost();
        let elems: usize = shape.iter().product();
        let ptr = self.arena.bump(elems * dtype_bytes(dtype));
        Tensor { ptr, desc: TensorDesc { dtype, shape: to_shape(shape), layout: Layout::Contiguous }, device: self.arena.device, _frame: PhantomData }
    }

    /// Allocates a tensor with the same dtype and shape as `other`.
    pub fn tensor_like(&self, other: &Tensor<'_>) -> Tensor<'_> {
        let s = &other.desc.shape;
        self.tensor(other.desc.dtype, &s.dims[..s.rank as usize])
    }

    /// Allocates a quantized tensor with dequantized extents `logical_shape`: the
    /// packed payload and its block scales, the latter sized for `scale_layout`.
    ///
    /// Only FP8 E4M3 with `Block` granularity over a 2-D shape is supported so
    /// far; anything else panics.
    pub fn quant_tensor(
        &self,
        scheme: QuantScheme,
        pack: PackFormat,
        scale_layout: ScaleLayout,
        logical_shape: &[usize],
    ) -> QuantTensor<'_> {
        let (dtype, num_scales) = match (scheme, logical_shape) {
            (QuantScheme::Fp8E4M3 { granularity: QuantGranularity::Block { rows, cols } }, &[m, k]) => {
                (DType::F8E4M3, scale_layout.num_scales(m.div_ceil(rows), k.div_ceil(cols)))
            }
            _ => panic!("quant_tensor: unsupported scheme {scheme:?} for shape {logical_shape:?}"),
        };
        let packed = self.tensor(dtype, logical_shape);
        let scales = self.tensor(DType::F32, &[num_scales]);
        QuantTensor { packed, scales, scheme, pack, scale_layout, logical_shape: to_shape(logical_shape) }
    }
}

impl Frame<'_> {
    /// Files `t` under `key`, for a later [`take`](Self::take) or
    /// [`get`](Self::get) on this frame. The key is only a name: one name, one
    /// tensor at a time. `t` must have come from this frame.
    pub fn put(&self, key: &'static str, t: Tensor<'_>) {
        debug_assert!(self.holds(t.ptr, self.arena.cursor.at.get()), "`{key}` was not allocated from this frame");
        let mut slots = self.slots.borrow_mut();
        debug_assert!(slots.iter().all(|s| s.key != key), "`{key}` put twice");
        slots.push(Slot { key, ptr: t.ptr, desc: t.desc, device: t.device });
    }

    /// The tensor filed under `key`, removed from the table; an error if none is.
    pub fn take(&self, key: &'static str) -> Result<Tensor<'_>> {
        self.take_opt(key).ok_or_else(|| KernelError::Internal(format!("no tensor `{key}` in this frame")))
    }

    /// The tensor filed under `key`, removed from the table, if there is one.
    pub fn take_opt(&self, key: &'static str) -> Option<Tensor<'_>> {
        let mut slots = self.slots.borrow_mut();
        let at = slots.iter().position(|s| s.key == key)?;
        let s = slots.swap_remove(at);
        Some(Tensor { ptr: s.ptr, desc: s.desc, device: s.device, _frame: PhantomData })
    }

    /// A read-only view of the tensor filed under `key`, which stays filed.
    pub fn get(&self, key: &'static str) -> Option<TensorRef<'_>> {
        let slots = self.slots.borrow();
        let s = slots.iter().find(|s| s.key == key)?;
        Some(TensorRef { ptr: s.ptr, desc: s.desc, device: s.device, lifetime: PhantomData })
    }

    /// Whether `ptr` lies in this frame's device bytes, up to the offset `upto`.
    fn holds(&self, ptr: DevicePtr, upto: usize) -> bool {
        let base = self.arena.base;
        ptr.base == base.base
            && ptr.byte_offset >= base.byte_offset
            && (self.mark..=upto).contains(&(ptr.byte_offset - base.byte_offset))
    }

    /// On a recording frame, notes the state before step `step` of its layer:
    /// where the cursors stand and which tensors are filed. Steps are noted in
    /// order, from 0. Does nothing on any other frame.
    pub(crate) fn checkpoint(&self, step: usize) {
        if let Trace::Record(trace) = &self.trace {
            let mut trace = trace.borrow_mut();
            debug_assert_eq!(trace.at.len(), step, "steps are checkpointed in order");
            trace.at.push(Checkpoint { pos: self.position(), slots: self.slots.borrow().clone() });
        }
    }

    /// On a replaying frame, puts back the state the recording noted before step
    /// `step`: the cursors move there and the filed tensors are the ones filed
    /// then, so what the steps skipped since would have allocated and filed is in
    /// place. Does nothing on any other frame.
    ///
    /// If steps ran since the last resume, they must have allocated exactly what
    /// the recorded ones did, or this is an error: the frame has drifted from its
    /// recording, and the addresses a recorded graph holds no longer line up.
    pub(crate) fn resume(&self, step: usize) -> Result<()> {
        let Trace::Replay(trace) = &self.trace else { return Ok(()) };
        let cp = trace
            .at
            .get(step)
            .ok_or_else(|| KernelError::Internal(format!("the recorded layer has no step {step}")))?;
        let here = self.position();
        let behind = here.device <= cp.pos.device && here.pinned <= cp.pos.pinned;
        if !behind || (here != self.anchor.get() && here != cp.pos) {
            return Err(KernelError::Internal(format!(
                "layer frame drifted from its recording before step {step}: at {here:?}, recorded {:?}",
                cp.pos
            )));
        }
        debug_assert!(cp.slots.iter().all(|s| self.holds(s.ptr, cp.pos.device)), "a recorded tensor lies outside the frame");
        self.seek(cp.pos);
        *self.slots.borrow_mut() = cp.slots.clone();
        self.anchor.set(cp.pos);
        Ok(())
    }

    /// What a recording frame noted, leaving it empty; `None` on any other frame.
    pub(crate) fn take_trace(&self) -> Option<LayerTrace> {
        match &self.trace {
            Trace::Record(trace) => Some(trace.take()),
            _ => None,
        }
    }
}

impl Drop for Frame<'_> {
    fn drop(&mut self) {
        assert!(
            self.arena.depth.get() == self.depth + 1 || std::thread::panicking(),
            "frames must be dropped youngest first"
        );
        self.arena.depth.set(self.depth);
        self.arena.cursor.at.set(self.mark);
        self.arena.pinned_cursor.at.set(self.pinned_mark);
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
        let arena = DeviceArena::counting(dev, 256);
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
    fn quant_tensor_sizes_scales_for_the_layout() {
        let dev = DeviceId { kind: DeviceKind::Cpu, index: 0 };
        let scheme = QuantScheme::Fp8E4M3 { granularity: QuantGranularity::Block { rows: 1, cols: 128 } };
        // 3 tokens x 256 -> a 3 x 2 block grid.
        let arena = DeviceArena::counting(dev, 256);
        let f = arena.frame();
        let q = f.quant_tensor(scheme, PackFormat::Linear, ScaleLayout::RowMajor, &[3, 256]);
        let v = q.as_ref();
        assert_eq!(v.packed.desc.dtype, DType::F8E4M3);
        assert_eq!(v.scales.desc.shape.dims[0], 6);
        assert_eq!(v.logical_shape.dims[..2], [3, 256]);
        assert_eq!(arena.high_water(), 768 + 6 * 4);

        // TMA-aligned: tokens padded 3 -> 4, so 2 x 4 scales.
        let arena = DeviceArena::counting(dev, 256);
        let f = arena.frame();
        let q = f.quant_tensor(scheme, PackFormat::Linear, ScaleLayout::MnMajorTmaAligned, &[3, 256]);
        assert_eq!(q.as_ref().scales.desc.shape.dims[0], 8);
    }

    #[test]
    fn any_tensor_reports_logical_shape_and_variant() {
        let dev = DeviceId { kind: DeviceKind::Cpu, index: 0 };
        let scheme = QuantScheme::Fp8E4M3 { granularity: QuantGranularity::Block { rows: 1, cols: 128 } };
        let arena = DeviceArena::counting(dev, 256);
        let f = arena.frame();
        let dense: AnyTensor = f.tensor(DType::F32, &[2, 5]).into();
        let quant: AnyTensor = f.quant_tensor(scheme, PackFormat::Linear, ScaleLayout::RowMajor, &[3, 256]).into();
        assert_eq!(dense.logical_shape().dims[..2], [2, 5]);
        assert_eq!(quant.logical_shape().dims[..2], [3, 256]);
        assert_eq!(dense.device(), dev);
        assert_eq!(quant.device(), dev);
        assert!(dense.as_dense().is_some() && dense.as_quant().is_none());
        assert!(quant.as_quant().is_some() && quant.as_dense().is_none());
    }

    #[test]
    #[should_panic(expected = "unsupported scheme")]
    fn quant_tensor_rejects_unsupported_schemes() {
        let dev = DeviceId { kind: DeviceKind::Cpu, index: 0 };
        let arena = DeviceArena::counting(dev, 256);
        let f = arena.frame();
        let scheme = QuantScheme::Int8 { granularity: QuantGranularity::PerTensor };
        let _ = f.quant_tensor(scheme, PackFormat::Linear, ScaleLayout::RowMajor, &[3, 256]);
    }

    #[test]
    fn pinned_scratch_is_cut_by_its_own_cursor_and_rewinds_with_the_frame() {
        let dev = DeviceId { kind: DeviceKind::Cpu, index: 0 };
        let arena = DeviceArena::counting(dev, 256);
        let f = arena.frame();
        let first = f.pinned_scratch(10);
        assert_eq!(first.workspace().ptr.base, 0);
        for _ in 0..3 {
            let g = arena.frame();
            let a = g.pinned_scratch(10);
            assert_eq!(a.workspace().ptr.base, 256); // same slot every round
            let _ = g.tensor(DType::F32, &[4]);
        }
        assert_eq!(f.pinned_scratch(10).workspace().ptr.base, 256);
        assert_eq!(arena.pinned_high_water(), 256 + 10);
        assert_eq!(arena.high_water(), 16);
    }

    #[test]
    fn real_pinned_region_is_reused_across_frames() {
        let Some(ctx) = open_ctx() else { return };
        let arena = DeviceArena::with_pinned(ctx, 64, 1024).unwrap();
        assert!(arena.pinned_capacity() >= 1024);
        let mut seen = Vec::new();
        for round in 0u8..3 {
            let frame = arena.frame();
            let staging = frame.pinned_scratch(4);
            let ptr = staging.workspace().ptr;
            // SAFETY: freshly cut from a real pinned region of at least 4 bytes.
            unsafe { std::ptr::write_bytes(ptr.base as *mut u8, round, 4) };
            seen.push(ptr.base);
        }
        assert!(seen.windows(2).all(|w| w[0] == w[1]), "same host bytes every round");
        let frame = arena.frame();
        let (a, b) = (frame.pinned_scratch(4), frame.pinned_scratch(4));
        assert_ne!(a.workspace().ptr.base, b.workspace().ptr.base, "live buffers are distinct");
    }

    #[test]
    #[should_panic(expected = "pinned arena out of memory")]
    fn pinned_scratch_without_a_pinned_region_panics() {
        let Some(ctx) = open_ctx() else { panic!("pinned arena out of memory (no device)") };
        let arena = DeviceArena::with_capacity(ctx, 64).unwrap();
        let f = arena.frame();
        let _ = f.pinned_scratch(4);
    }

    #[test]
    fn younger_frame_rewinds_to_its_mark_and_keeps_older_tensors() {
        let dev = DeviceId { kind: DeviceKind::Cpu, index: 0 };
        let arena = DeviceArena::counting(dev, 256);
        let f = arena.frame();
        let older = f.tensor(DType::F32, &[4]); // offset 0
        for _ in 0..3 {
            let g = arena.frame();
            let a = g.tensor(DType::F32, &[4]);
            assert_eq!(a.ptr().byte_offset, 256); // same slot every round
        }
        assert_eq!(older.ptr().byte_offset, 0);
        let next = f.tensor(DType::F32, &[4]);
        assert_eq!(next.ptr().byte_offset, 256);
    }

    #[test]
    #[should_panic(expected = "younger frame still open")]
    fn older_frame_cannot_allocate_while_a_younger_one_is_open() {
        let dev = DeviceId { kind: DeviceKind::Cpu, index: 0 };
        let arena = DeviceArena::counting(dev, 256);
        let f = arena.frame();
        let _g = arena.frame();
        let _ = f.tensor(DType::F32, &[4]);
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
        let arena = DeviceArena::with_capacity(ctx.clone(), 4096).unwrap();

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

#[cfg(test)]
mod trace_tests {
    use super::*;

    use hal_api::device::DeviceKind;

    fn counting() -> DeviceArena {
        DeviceArena::counting(DeviceId { kind: DeviceKind::Cpu, index: 0 }, 64)
    }

    #[test]
    fn a_tensor_is_filed_by_name_and_taken_once() {
        let arena = counting();
        let f = arena.frame();
        let t = f.tensor(DType::F32, &[4]);
        let ptr = t.ptr();
        f.put("t", t);
        assert_eq!(f.get("t").unwrap().ptr, ptr, "a view leaves it filed");
        assert_eq!(f.take("t").unwrap().ptr(), ptr);
        assert!(f.take_opt("t").is_none());
        assert!(f.take("t").is_err());
    }

    /// What a replay needs from a recording: a fresh frame, told to resume before a
    /// step, files the tensors that step's predecessors had filed, at their
    /// addresses, and allocates from where the recorded frame stood.
    #[test]
    fn a_replaying_frame_brings_back_what_skipped_steps_filed() {
        let arena = counting();
        let (a_ptr, next, trace) = {
            let f = arena.frame_recording();
            f.checkpoint(0);
            let a = f.tensor(DType::F32, &[16]);
            let a_ptr = a.ptr();
            f.put("a", a);
            f.tensor(DType::F32, &[8]); // private to the step, but it moves the cursor
            f.checkpoint(1);
            let next = f.tensor(DType::F32, &[2]).ptr();
            (a_ptr, next, f.take_trace().expect("a recording frame has a trace"))
        };

        let f = arena.frame_replaying(Arc::new(trace));
        f.resume(1).unwrap(); // step 0 was skipped
        assert_eq!(f.take("a").unwrap().ptr(), a_ptr);
        assert!(f.take_opt("a").is_none(), "a tensor is taken once");
        assert_eq!(f.tensor(DType::F32, &[2]).ptr(), next, "allocation resumes where the recording left off");
    }

    #[test]
    fn a_replaying_frame_notices_when_it_drifts() {
        let arena = counting();
        let trace = {
            let f = arena.frame_recording();
            f.checkpoint(0);
            f.tensor(DType::F32, &[16]);
            f.checkpoint(1);
            f.take_trace().unwrap()
        };
        let f = arena.frame_replaying(Arc::new(trace));
        f.resume(0).unwrap();
        f.tensor(DType::F32, &[4]); // step 0 ran, but allocated less than it did when recorded
        assert!(f.resume(1).is_err());
    }

    #[test]
    fn checkpoint_and_resume_do_nothing_on_an_ordinary_frame() {
        let arena = counting();
        let f = arena.frame();
        f.checkpoint(0);
        f.resume(0).unwrap();
        assert!(f.take_trace().is_none());
    }
}

#[cfg(test)]
mod workspace_tests {
    use super::*;

    use hal_api::device::DeviceKind;

    fn device() -> DeviceId {
        DeviceId { kind: DeviceKind::Cpu, index: 0 }
    }

    /// A workspace is the one allocation a sizing arena charges extra for: it hands
    /// out the same addresses a real arena would, but counts `factor` times the
    /// bytes, so the arena sized from it has room behind every workspace.
    #[test]
    fn a_counting_arena_charges_workspaces_a_factor_and_activations_nothing_extra() {
        let plain = DeviceArena::counting(device(), 64);
        let charged = DeviceArena::counting_with_workspace_factor(device(), 64, 3);
        for arena in [&plain, &charged] {
            let f = arena.frame();
            let a = f.tensor(DType::F32, &[16]); // 64 B, an activation
            let w = f.workspace(100);
            let b = f.tensor(DType::F32, &[16]);
            assert_eq!((a.ptr().byte_offset, w.ptr().byte_offset), (0, 64), "addresses of what comes before");
            assert_eq!(w.desc().dtype, DType::U8);
            assert_eq!(b.ptr().byte_offset, if std::ptr::eq(arena, &plain) { 192 } else { 384 });
        }
        assert_eq!(plain.high_water(), 192 + 64);
        assert_eq!(charged.high_water(), 384 + 64);
        // Pinned workspaces are charged the same way; staging is not.
        let f = charged.frame();
        f.pinned_scratch(10);
        assert_eq!(charged.pinned_high_water(), 10);
        f.pinned_workspace(10);
        assert_eq!(charged.pinned_high_water(), 64 + 30);
    }

    #[test]
    fn a_workspace_is_at_least_one_byte() {
        let arena = DeviceArena::counting(device(), 1);
        let f = arena.frame();
        assert_eq!(f.workspace(0).desc().shape.dims[0], 1);
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "Frame::workspace")]
    fn scratch_is_not_requested_as_a_u8_activation() {
        let arena = DeviceArena::counting(device(), 1);
        let f = arena.frame();
        let _ = f.tensor(DType::U8, &[16]);
    }
}
