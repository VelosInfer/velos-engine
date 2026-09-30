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
use hal_api::{Capabilities, Executor};

use crate::nn::ParallelSpec;
use crate::tensor_mem::{DeviceArena, Frame};

/// Runs `body` once against a dry-run executor + a counting arena, and returns
/// the peak bytes the forward touched.
///
/// `body` is the forward driver: it owns the frame's allocations (all counted),
/// builds the [`Ctx`](crate::nn::Ctx) — including the per-forward `positions`
/// it is responsible for — and runs the model, issuing ops through `exec`
/// (skipped under dry run). Sizing stays out of the model's input plumbing by
/// handing the driver the pieces rather than a ready-made `Ctx`.
pub fn measure(
    real: &Arc<dyn DeviceContext>,
    spec: ParallelSpec,
    body: impl FnOnce(&Frame<'_>, &Executor, ParallelSpec, &Capabilities) -> Result<()>,
) -> Result<usize> {
    let exec = Executor::sizing(real.clone(), real.default_stream().clone());
    let align = real.allocator().preferred_alignment();
    let mut arena = DeviceArena::counting(real.device(), align);
    {
        let frame = arena.frame();
        body(&frame, &exec, spec, real.capabilities())?;
    }
    Ok(arena.high_water())
}

#[cfg(test)]
mod tests {
    use super::*;

    use hal_api::device::OpGroup;
    use hal_api::dtype::DType;
    use hal_api::ops::position::RopeParams;
    use hal_api::Registry;

    use crate::models::tiny::TinyModel;
    use crate::models::{AttentionWeights, LayerWeights, MlpWeights, ModelConfig, ModelFactory, Weights};
    use crate::nn::blocks::{DecoderConfig, QkvPrepare};
    use crate::nn::{Ctx, Inputs};

    const T: usize = 4;
    const H: usize = 8;

    fn cfg() -> ModelConfig {
        ModelConfig {
            n_layers: 3,
            decoder: DecoderConfig {
                hidden: H,
                // Wider head shard than the residual stream, so the o_proj is in the
                // counted path (as in the real config).
                qo_heads: 4,
                kv_heads: 2,
                head_dim: 4,
                page_size: 16,
                eps: 1e-6,
                rope: RopeParams { rotary_dim: 2, rope_theta: 1e4, rope_scale: 1.0, interleave: false },
                attn_output_gate: false,
            },
        }
    }

    // The forward driver: allocate the per-forward `positions` input, build the
    // `Ctx` + `Inputs`, then run the model. Mirrors what a worker does on the real
    // path, so the dry-run allocation sequence matches the real run's.
    fn build_and_forward(frame: &Frame<'_>, exec: &Executor, spec: ParallelSpec, caps: &Capabilities) -> Result<()> {
        let c = cfg();
        let positions = frame.tensor(DType::I32, &[T]);
        let cx = Ctx { exec, spec, comm: None, capabilities: caps };

        let hidden = frame.tensor(DType::Bf16, &[T, H]);
        let hd = c.decoder.head_dim as usize;
        let qw = QkvPrepare::widths(&c.decoder, spec);

        // The weights mirror the model's structure: even layers have attention.
        let mut layers = Vec::with_capacity(c.n_layers);
        for l in 0..c.n_layers {
            let attention = (l % 2 == 0).then(|| AttentionWeights {
                input_norm: crate::testutil::view(&frame.tensor(DType::Bf16, &[H])),
                qkv_proj: crate::testutil::placeholder_fp8_weight(frame, qw.fused, H),
                o_proj: crate::testutil::placeholder_fp8_weight(frame, H, qw.q_size),
                q_norm: crate::testutil::view(&frame.tensor(DType::Bf16, &[hd])),
                k_norm: crate::testutil::view(&frame.tensor(DType::Bf16, &[hd])),
            });
            let mlp = MlpWeights { norm: crate::testutil::view(&frame.tensor(DType::Bf16, &[H])) };
            layers.push(LayerWeights { attention, mlp });
        }
        let weights = Weights { layers };

        let model = TinyModel.build(&c, &weights);
        let inputs = Inputs { positions: positions.as_ref() };
        let out = model.forward(hidden, frame, &cx, &inputs)?;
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
        for g in [
            OpGroup::Norm,
            OpGroup::Matmul,
            OpGroup::Attention,
            OpGroup::Position,
            OpGroup::Transform,
            OpGroup::Quant,
        ] {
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
            build_and_forward(&frame, &exec, ParallelSpec::single(), real.capabilities())
                .expect("real run fits the measured capacity");
        }
        assert_eq!(arena.high_water(), bytes, "real run's peak matches the dry-run measurement");
    }
}
