//! A custom small model as a worked example: heterogeneous layers assembled from
//! the shared block pool. Even layers are `[Attention, MLP]`; odd layers are
//! `[MLP]` only — to show that a factory can build each layer differently.

use crate::nn::blocks::{AttentionModule, MlpModule};
use crate::nn::{Layer, Model, Module};

use super::{ModelConfig, ModelFactory, Weights};

/// Example architecture: alternating full / MLP-only layers.
pub struct TinyModel;

impl ModelFactory for TinyModel {
    fn name(&self) -> &str {
        "tiny"
    }

    fn build<'w>(&self, cfg: &ModelConfig, weights: &Weights<'w>) -> Model<'w> {
        // Pull pre-norm weights left-to-right as blocks are assembled.
        let mut wi = 0usize;
        let mut next = || {
            let t = weights.norm[wi];
            wi += 1;
            t
        };

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            let modules: Vec<Box<dyn Module + 'w>> = if l % 2 == 0 {
                vec![
                    Box::new(AttentionModule {
                        norm_w: next(),
                        eps: cfg.eps,
                        qo_heads: cfg.qo_heads,
                        kv_heads: cfg.kv_heads,
                        head_dim: cfg.head_dim,
                        page_size: cfg.page_size,
                    }),
                    Box::new(MlpModule { norm_w: next(), eps: cfg.eps }),
                ]
            } else {
                vec![Box::new(MlpModule { norm_w: next(), eps: cfg.eps })]
            };
            layers.push(Layer::new(modules));
        }
        Model::new(layers)
    }
}

/// Pre-norm weights this model needs for `n_layers`, in factory-consumption
/// order: 2 per even layer (attention + MLP), 1 per odd layer (MLP).
pub fn norm_weight_count(n_layers: usize) -> usize {
    (0..n_layers).map(|l| if l % 2 == 0 { 2 } else { 1 }).sum()
}

// <!-- APPEND-TEST -->

#[cfg(test)]
mod tests {
    use super::*;

    use std::sync::Arc;

    use hal_api::backend::DeviceContext;
    use hal_api::device::OpGroup;
    use hal_api::dtype::DType;
    use hal_api::{Executor, Registry};

    use crate::nn::Ctx;
    use crate::tensor_mem::DeviceArena;

    fn open_ctx() -> Option<Arc<dyn DeviceContext>> {
        crate::register();
        let backend = Registry::global().select_best().ok()?;
        let device = *backend.devices().unwrap_or_default().first()?;
        backend.open(device).ok()
    }

    #[test]
    fn tiny_model_factory_builds_heterogeneous_layers_and_runs() {
        const T: usize = 4;
        const H: usize = 8;

        let Some(ctx) = open_ctx() else {
            eprintln!("no device on this host; skipping");
            return;
        };

        // 监视器里可直接查看具体值 /nat (hal_api_cpu::context::CpuContext *)(ctx.ptr.pointer.pointer + 16)
        for g in [OpGroup::Norm, OpGroup::Matmul, OpGroup::Attention] {
            if !ctx.capabilities().op_groups.contains(&g) {
                eprintln!("backend missing {g:?}; skipping");
                return;
            }
        }
        let stream = ctx.default_stream().clone();
        let exec = Executor::new(ctx.clone(), stream.clone());
        let mut arena = DeviceArena::with_capacity(ctx.clone(), 1 << 20).unwrap();
        let frame = arena.frame();

        let cfg = ModelConfig {
            n_layers: 3,
            hidden: H,
            qo_heads: 2,
            kv_heads: 2,
            head_dim: 4,
            page_size: 16,
            eps: 1e-6,
        };
        let hidden = frame.tensor(DType::F32, &[T, H]);
        let wt: Vec<_> = (0..norm_weight_count(cfg.n_layers)).map(|_| frame.tensor(DType::F32, &[H])).collect();

        // Backend-agnostic seeding: staging + stream copies, no device deref.
        let input: Vec<f32> = (0..T * H).map(|i| (i as f32 * 0.1).sin()).collect();
        crate::testutil::upload(&ctx, &*stream, hidden.ptr(), &input);
        let ones = vec![1.0f32; H];
        for w in &wt {
            crate::testutil::upload(&ctx, &*stream, w.ptr(), &ones);
        }
        let weights = Weights { norm: wt.iter().map(|t| t.as_ref()).collect() };

        let model = TinyModel.build(&cfg, &weights);
        assert_eq!(model.n_layers(), cfg.n_layers);

        let cx = Ctx { exec: &exec };
        let out = model.forward(hidden, &frame, &cx).expect("tiny model runs end-to-end");
        assert_eq!(&out.desc().shape.dims[..2], &[T, H], "hidden shape preserved");
    }
}
