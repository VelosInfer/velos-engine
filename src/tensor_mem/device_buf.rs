//! A device allocation owned outside any arena: fixed buffers whose address must
//! not move, such as a graph bucket's packed metadata and attention scratch.

use std::sync::Arc;

use hal_api::backend::DeviceContext;
use hal_api::error::Result;
use hal_api::memory::{Allocation, MemoryKind, Workspace};
use hal_api::tensor::DevicePtr;

/// An owned device allocation, freed on drop. The stream must be idle by then.
pub(crate) struct DeviceBuf {
    ctx: Arc<dyn DeviceContext>,
    alloc: Allocation,
}

impl DeviceBuf {
    pub(crate) fn new(ctx: &Arc<dyn DeviceContext>, bytes: usize) -> Result<Self> {
        let alloc = ctx.allocator().allocate(bytes.max(1), ctx.allocator().preferred_alignment().max(256), MemoryKind::Device)?;
        Ok(Self { ctx: ctx.clone(), alloc })
    }

    pub(crate) fn ptr(&self) -> DevicePtr {
        self.alloc.ptr
    }

    /// The bytes actually allocated (at least one).
    pub(crate) fn size(&self) -> usize {
        self.alloc.size
    }

    pub(crate) fn workspace(&self, bytes: usize) -> Workspace<'_> {
        Workspace { ptr: self.alloc.ptr, size: bytes, lifetime: core::marker::PhantomData }
    }
}

impl Drop for DeviceBuf {
    fn drop(&mut self) {
        // SAFETY: allocated from this context's allocator and released once; the
        // runner synchronizes every step, so no launch still refers to it.
        let _ = unsafe { self.ctx.allocator().deallocate(self.alloc) };
    }
}
