//! Init-time memory sizing via a dry run.
//!
//! [`measure`] binds a **dry-run** [`Executor`](hal_api::Executor::sizing) to the
//! real context — ops are skipped (no compute), so the forward can run against a
//! *counting* [`DeviceArena`] with dummy pointers — and returns the arena
//! high-water mark. Feed that to [`DeviceArena::with_capacity`] for the real run.
//! Workspace sizes come from the backend's `*_workspace_size` queries (which the
//! dry-run executor still runs for real), never guessed here.

use std::sync::Arc;

use hal_api::backend::DeviceContext;
use hal_api::error::Result;
use hal_api::Executor;

use crate::nn::{Ctx, ParallelSpec};
use crate::tensor_mem::{DeviceArena, Frame};

/// Runs `body` once against a dry-run executor + a counting arena, and returns
/// the peak bytes the forward touched. `body` builds and runs the model on the
/// given frame (all allocations counted), issuing ops through `ctx.exec` (skipped
/// under dry run).
pub fn measure(
    real: &Arc<dyn DeviceContext>,
    spec: ParallelSpec,
    body: impl FnOnce(&Frame<'_>, &Ctx<'_>) -> Result<()>,
) -> Result<usize> {
    let exec = Executor::sizing(real.clone(), real.default_stream().clone());
    let align = real.allocator().preferred_alignment();
    let mut arena = DeviceArena::counting(real.device(), align);
    {
        let frame = arena.frame();
        let cx = Ctx { exec: &exec, spec, comm: None };
        body(&frame, &cx)?;
    }
    Ok(arena.high_water())
}

#[cfg(test)]
mod tests {
    use super::*;

    use hal_api::device::OpGroup;
    use hal_api::dtype::DType;
    use hal_api::Registry;

    use crate::models::tiny::{norm_weight_count, TinyModel};
    use crate::models::{ModelConfig, ModelFactory, Weights};
    use crate::tensor_mem::Tensor;

    const T: usize = 4;
    const H: usize = 8;

    fn cfg() -> ModelConfig {
        ModelConfig { n_layers: 3, hidden: H, qo_heads: 2, kv_heads: 2, head_dim: 4, page_size: 16, eps: 1e-6 }
    }

    // Build the tiny model on `frame` and run one forward; asserts shape.
    fn build_and_forward(frame: &Frame<'_>, cx: &Ctx<'_>) -> Result<()> {
        let c = cfg();
        let hidden = frame.tensor(DType::F32, &[T, H]);
        let wt: Vec<Tensor> = (0..norm_weight_count(c.n_layers)).map(|_| frame.tensor(DType::F32, &[H])).collect();
        let weights = Weights { norm: wt.iter().map(|t| t.as_ref()).collect() };
        let model = TinyModel.build(&c, &weights);
        let out = model.forward(hidden, frame, cx)?;
        assert_eq!(&out.desc().shape.dims[..2], &[T, H]);
        Ok(())
    }

    #[test]
    fn measured_capacity_fits_the_real_run() {
        crate::register();
        let Ok(backend) = Registry::global().select_best() else {
            eprintln!("no backend; skipping");
            return;
        };
        let Some(&device) = backend.devices().unwrap_or_default().first() else {
            eprintln!("no device; skipping");
            return;
        };
        let real = backend.open(device).unwrap();
        for g in [OpGroup::Norm, OpGroup::Matmul, OpGroup::Attention] {
            if !real.capabilities().op_groups.contains(&g) {
                eprintln!("backend missing {g:?}; skipping");
                return;
            }
        }

        // 1) Dry run to size the arena.
        let bytes = measure(&real, ParallelSpec::single(), build_and_forward).unwrap();
        assert!(bytes > 0, "a non-trivial forward must need some memory");

        // 2) Real run in an arena sized exactly to the measurement — must not OOM.
        let exec = Executor::new(real.clone(), real.default_stream().clone());
        let mut arena = DeviceArena::with_capacity(real.clone(), bytes).unwrap();
        {
            let frame = arena.frame();
            let cx = Ctx { exec: &exec, spec: ParallelSpec::single(), comm: None };
            build_and_forward(&frame, &cx).expect("real run fits the measured capacity");
        }
        assert_eq!(arena.high_water(), bytes, "real run's peak matches the dry-run measurement");
    }
}
