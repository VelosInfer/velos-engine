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

    use hal_api::backend::KernelBackend;
    use hal_api::device::{DeviceId, OpGroup};
    use hal_api::dtype::DType;
    use hal_api::ops::collective::{CommId, Communicator};
    use hal_api::{Executor, Registry};

    use crate::nn::{Ctx, ParallelSpec};
    use crate::tensor_mem::DeviceArena;

    /// Records the op name of everything the executor issues, so a test can
    /// prove the post-hook chain sees launches and `prepare` alike.
    #[derive(Default)]
    struct OpCounter(std::sync::Mutex<Vec<&'static str>>);

    impl hal_api::trace::OpTrace for OpCounter {
        fn on_launch(&self, call: &hal_api::trace::OpCall<'_>) {
            self.0.lock().unwrap().push(call.op);
        }
    }

    #[test]
    fn tiny_model_single_card() {
        exercise(ParallelSpec::single());
    }
    #[test]
    fn tiny_model_under_tp2() {
        // tp=2: one OS thread per rank, joined into a real Collective group.
        // Runs on both backends — the CPU reference reduces across threads on
        // its single device, a GPU build across NCCL ranks (needs >= 2 GPUs).
        exercise(ParallelSpec::tp(2));
    }

    fn exercise(spec: ParallelSpec) {
        crate::register();
        let Ok(backend) = Registry::global().select_best() else {
            eprintln!("no backend; skipping");
            return;
        };
        let devices = backend.devices().unwrap_or_default();
        let Some(&probe_dev) = devices.first() else {
            eprintln!("no device on this host; skipping");
            return;
        };

        // Probe capabilities once. tp>1 additionally needs the Collective group;
        // both backends now report it (CPU reduces across threads, GPU via NCCL).
        let probe = backend.open(probe_dev).expect("open probe context");
        for g in [OpGroup::Norm, OpGroup::Matmul, OpGroup::Attention] {
            if !probe.capabilities().op_groups.contains(&g) {
                eprintln!("backend missing {g:?}; skipping");
                return;
            }
        }
        let comm_id: Option<CommId> = if spec.tp > 1 {
            if !probe.capabilities().op_groups.contains(&OpGroup::Collective) {
                eprintln!("backend has no Collective group; skipping tp>1");
                return;
            }
            let provider = probe.comm_provider().expect("Collective implies a comm_provider");
            Some(provider.new_comm_id().unwrap())
        } else {
            None
        };
        drop(probe);

        // One OS thread per rank — the model's SPMD workers. rank 0's shared
        // `comm_id` joins them into one group. Ranks land on distinct devices
        // where the backend has them (a real multi-GPU run needs >= tp GPUs);
        // the single-device CPU reference puts every rank-thread on device 0 and
        // reduces across them.
        let tp = spec.tp.max(1) as usize;
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..tp)
                .map(|rank| {
                    let backend = backend.clone();
                    let device = devices[rank % devices.len()];
                    scope.spawn(move || run_rank(backend, device, spec, rank as i32, comm_id))
                })
                .collect();
            for h in handles {
                h.join().expect("rank thread panicked");
            }
        });
    }

    /// One tensor-parallel rank: open its own context, join the group (when
    /// sharded), and run the tiny model forward end-to-end on its shard.
    fn run_rank(
        backend: Arc<dyn KernelBackend>,
        device: DeviceId,
        spec: ParallelSpec,
        rank: i32,
        comm_id: Option<CommId>,
    ) {
        const T: usize = 4;
        const H: usize = 8;

        let ctx = backend.open(device).expect("open device context");
        // Join the TP group before any other work, so all ranks rendezvous
        // before diverging; `None` on a single card (no collective issued).
        let comm: Option<Arc<dyn Communicator>> = comm_id.map(|id| {
            let provider = ctx.comm_provider().expect("collective-capable backend");
            provider
                .create_communicator(spec.tp as i32, rank, &id)
                .expect("join communicator")
        });

        let stream = ctx.default_stream().clone();
        let mut exec = Executor::new(ctx.clone(), stream.clone());
        // A post hook proves the forward's whole op stream is observable.
        let counter = Arc::new(OpCounter::default());
        exec.add_post_hook(counter.clone());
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

        let cx = Ctx { exec: &exec, spec, comm: comm.as_deref() };
        let out = model.forward(hidden, &frame, &cx).expect("tiny model runs end-to-end");
        assert_eq!(&out.desc().shape.dims[..2], &[T, H], "hidden shape preserved");

        // The post-hook chain saw the whole op stream, prepare and launches.
        let ops = counter.0.lock().unwrap();
        assert!(
            ops.iter().any(|&op| op == "prepare_paged_prefill"),
            "[rank {rank}] post hook observed the two-phase prepare: {ops:?}",
        );
        assert!(
            ops.iter().any(|&op| op == "rms_norm" || op == "paged_prefill"),
            "[rank {rank}] post hook observed launches: {ops:?}",
        );
        if spec.tp > 1 {
            assert!(
                ops.iter().any(|&op| op == "all_reduce"),
                "[rank {rank}] tp>1 issues a real all_reduce: {ops:?}",
            );
        }
    }
}
