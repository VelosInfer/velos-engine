//! Completion can fail after enqueue; owners must drain or quarantine.
use std::{any::Any, sync::{Arc, atomic::{AtomicUsize, Ordering}}, time::Duration};
use hal_api::{Registry, Executor, DeviceId, DevicePtr, DType, Result, KernelError};
use hal_api::stream::{Stream, StreamPriority, Event};
use velos_infer::tensor_mem::{DeviceArena, OwnedTensor};
use velos_infer::kv_cache::{AppendCacheSpec, CacheSpec, KvCachePool, PartSpec, VmmManager};

struct PendingStream {
    inner: Arc<dyn Stream>,
    drains: AtomicUsize,
    fail: bool,
}
impl Stream for PendingStream {
    fn device(&self) -> DeviceId { self.inner.device() }
    fn priority(&self) -> StreamPriority { self.inner.priority() }
    fn synchronize(&self) -> Result<()> {
        self.drains.fetch_add(1, Ordering::SeqCst);
        if self.fail { Err(KernelError::InvalidArgument { op: "injected drain", detail: "unknown completion".into() }) }
        else { self.inner.synchronize() }
    }
    fn synchronize_timeout(&self, _: Duration) -> Result<()> { self.synchronize() }
    fn is_complete(&self) -> Result<bool> { Ok(false) }
    fn record_event(&self) -> Result<Box<dyn Event>> { self.inner.record_event() }
    fn wait_event(&self, e: &dyn Event) -> Result<()> { self.inner.wait_event(e) }
    fn enqueue_host_callback(&self, cb: Box<dyn FnOnce() + Send + 'static>) -> Result<()> { self.inner.enqueue_host_callback(cb) }
    fn copy_h2d(&self, d: DevicePtr, s: DevicePtr, n: usize) -> Result<()> { self.inner.copy_h2d(d, s, n) }
    fn copy_d2h(&self, d: DevicePtr, s: DevicePtr, n: usize) -> Result<()> { self.inner.copy_d2h(d, s, n) }
    fn copy_d2d(&self, d: DevicePtr, s: DevicePtr, n: usize) -> Result<()> { self.inner.copy_d2d(d, s, n) }
    fn as_any(&self) -> &dyn Any { self }
}

#[test]
fn async_owners_drain_and_failed_drains_retain_the_stream() {
    velos_infer::register();
    let backend = Registry::global().select_best().unwrap();
    let ctx = backend.open(backend.devices().unwrap()[0]).unwrap();
    for fail in [false, true] {
        let stream = Arc::new(PendingStream { inner: ctx.default_stream().clone(), drains: AtomicUsize::new(0), fail });
        let exec = Executor::new(ctx.clone(), stream.clone());
        let scratch = exec.pinned_scratch(64).unwrap();
        let arena = DeviceArena::with_capacity_on_stream(ctx.clone(), stream.clone(), 256).unwrap();
        let tensor = OwnedTensor::new(ctx.clone(), stream.clone(), DType::F32, &[16]).unwrap();
        drop(scratch);
        drop(arena);
        drop(tensor);
        assert_eq!(stream.drains.load(Ordering::SeqCst), 3);
        let spec: Arc<dyn CacheSpec> = Arc::new(AppendCacheSpec::new(1, 16, 1,
            vec![PartSpec { shape: vec![4], dtype: DType::F32 }]));
        let vm = VmmManager::new(ctx.clone(), 4096, 1).unwrap();
        let mut pool = KvCachePool::new(spec, vm, stream.clone()).unwrap();
        assert_eq!(pool.alloc(1).is_err(), fail);
        drop(pool);
        assert_eq!(stream.drains.load(Ordering::SeqCst), 5);
        drop(exec);
        let weak = Arc::downgrade(&stream);
        drop(stream);
        // A failed drain preserves a context/stream owner for each quarantined
        // allocation; successful drains release every guard normally.
        assert_eq!(weak.upgrade().is_some(), fail);
    }
}
