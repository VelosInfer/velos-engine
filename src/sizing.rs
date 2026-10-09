//! Init-time memory sizing via a dry run.
//!
//! [`measure`] drives the model's forward against a **dry-run**
//! [`Executor`](hal_api::Executor::sizing) — ops are skipped (no compute), so it
//! can run against a *counting* [`DeviceArena`] with dummy pointers — and returns
//! the arena high-water mark. Feed that to [`DeviceArena::with_capacity`] for the
//! real run. Workspace sizes come from the backend's `*_workspace_size` queries
//! (which the dry-run executor still runs for real), never guessed here.

use std::sync::Arc;

use hal_api::backend::DeviceContext;
use hal_api::error::Result;
use hal_api::ops::collective::Communicator;
use hal_api::Executor;

use crate::nn::{Ctx, ParallelSpec};
use crate::tensor_mem::{DeviceArena, Frame};

/// Sizes the arena for one forward, and returns the peak bytes it touched.
///
/// The model is built **once**, by the caller; `forward` *is* its forward —
/// allocate the batch's tensors from `frame` and run the model through `ctx`.
/// `measure` supplies only the ambient side (a dry-run executor, a counting
/// arena, and the [`Ctx`] they make up), so a model needs no bespoke sizing body
/// — and the same `forward` then runs the real pass, which is what keeps the
/// measurement from drifting from what the real run touches.
///
/// `forward` takes `&Ctx` rather than the pieces, so staging a batch, building
/// the [`Ctx`], and the forward itself are spelled once.
pub fn measure(
    real: &Arc<dyn DeviceContext>,
    spec: ParallelSpec,
    comm: Option<&dyn Communicator>,
    forward: impl Fn(&Frame<'_>, &Ctx<'_>) -> Result<()>,
) -> Result<usize> {
    let exec = Executor::sizing(real.clone(), real.default_stream().clone());
    let align = real.allocator().preferred_alignment();
    let mut arena = DeviceArena::counting(real.device(), align);
    {
        let frame = arena.frame();
        let cx = Ctx { exec: &exec, spec, comm, capabilities: real.capabilities() };
        forward(&frame, &cx)?;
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
    use crate::nn::Inputs;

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

    /// The model's weights, in the persistent arena — allocated once, outside the
    /// per-forward arena that `measure` sizes.
    fn weights<'f>(frame: &'f Frame<'_>, spec: ParallelSpec) -> Weights<'f> {
        let c = cfg();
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
        Weights { layers }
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
        let spec = ParallelSpec::single();

        // Weights are persistent — the model is built **once** — so they live in
        // their own arena, outside the per-forward one `measure` sizes.
        let mut weights_arena = DeviceArena::with_capacity(real.clone(), 1 << 16).unwrap();
        let weights_frame = weights_arena.frame();
        let model = TinyModel.build(&cfg(), &weights(&weights_frame, spec));

        // The one description of a forward: allocate the batch's tensors from the
        // frame, then run the model. `measure` drives it dry; the real run below
        // drives it for real — the same closure, so they cannot drift apart.
        let forward = |frame: &Frame<'_>, cx: &Ctx<'_>| -> Result<()> {
            let hidden = frame.tensor(DType::Bf16, &[T, H]);
            let positions = frame.tensor(DType::I32, &[T]);
            let inputs = Inputs { positions: positions.as_ref() };
            let out = model.forward(hidden, frame, cx, &inputs)?;
            assert_eq!(&out.desc().shape.dims[..2], &[T, H], "hidden shape preserved");
            Ok(())
        };

        // 1) Dry run to size the arena.
        let bytes = measure(&real, spec, None, &forward).unwrap();
        assert!(bytes > 0, "a non-trivial forward must need some memory");

        // 2) Real run in an arena sized exactly to the measurement — must not OOM.
        let exec = Executor::new(real.clone(), real.default_stream().clone());
        let mut arena = DeviceArena::with_capacity(real.clone(), bytes).unwrap();
        {
            let frame = arena.frame();
            let cx = Ctx { exec: &exec, spec, comm: None, capabilities: real.capabilities() };
            forward(&frame, &cx).expect("real run fits the measured capacity");
        }
        assert_eq!(arena.high_water(), bytes, "real run's peak matches the dry-run measurement");
    }
}
