//! The worked example: a Qwen3.5 **full-attention** layer at the checkpoint's
//! own shapes, assembled from the shared block pool. The tests run a single
//! layer — enough to exercise the whole attention pipeline end to end, and the
//! shape a GPU run is checked against for precision.
//!
//! The layer is a [`Qwen3TransformerLayer`] — a pre-norm decoder block that does
//! `h = h + attn(ln(h))` then `h = h + mlp(ln(h))` internally; a factory can
//! build each layer differently (`attention: None` gives an MLP-only layer). The
//! attention sub-layer is [`Qwen3Attention`], assembled SGLang-style:
//! `input_layernorm`, then the `forward_prepare_native` QKV pipeline (fused
//! projection → split → QK-norm → RoPE, via
//! [`QkvPrepare`](crate::nn::blocks::QkvPrepare)) before the attention launch.

use crate::nn::blocks::qwen3::{Qwen3Attention, Qwen3GatedDeltaNet, Qwen3TransformerLayer, TokenMixer};
use crate::nn::blocks::MlpModule;
use crate::nn::{Model, Module};

use super::{MixerWeights, ModelConfig, ModelFactory, Weights};

/// Example architecture: alternating full / MLP-only layers.
pub struct TinyModel;

impl ModelFactory for TinyModel {
    fn name(&self) -> &str {
        "tiny"
    }

    fn build<'w>(&self, cfg: &ModelConfig, weights: &Weights<'w>) -> Model<'w> {
        debug_assert_eq!(weights.layers.len(), cfg.n_layers(), "weights must cover every layer");

        let mut layers: Vec<Box<dyn Module + 'w>> = Vec::with_capacity(weights.layers.len());
        // Linear-attention layers index their state pools by ordinal among
        // themselves, not by layer position.
        let mut linear_ordinal = 0;
        for lw in &weights.layers {
            // The bundles go straight through: the blocks consume the same
            // weight bundles the loader filled in.
            let mixer = lw.mixer.map(|m| match m {
                MixerWeights::Full(weights) => TokenMixer::Full(Qwen3Attention { weights, cfg: cfg.decoder }),
                MixerWeights::Linear(weights) => {
                    let cfg = cfg.linear.expect("a linear-attention layer needs `ModelConfig::linear`");
                    let state_index = linear_ordinal;
                    linear_ordinal += 1;
                    TokenMixer::Linear(Qwen3GatedDeltaNet { weights, cfg, state_index })
                }
            });
            layers.push(Box::new(Qwen3TransformerLayer {
                mixer,
                mlp: MlpModule { weights: lw.mlp, cfg: cfg.decoder },
            }));
        }
        Model::new(layers)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::sync::Arc;

    use hal_api::backend::{DeviceContext, KernelBackend};
    use hal_api::device::{DeviceId, OpGroup};
    use hal_api::dtype::DType;
    use hal_api::error::Result;
    use hal_api::ops::collective::{CommId, Communicator};
    use hal_api::ops::position::RopeParams;
    use hal_api::stream::Stream;
    use hal_api::{Executor, Registry};

    use crate::models::{AttentionWeights, LayerKind, LayerWeights, MixerWeights, MlpWeights};
    use crate::nn::blocks::{DecoderConfig, QkvPrepare};
    use crate::nn::{Ctx, ForwardBatch, ParallelSpec};
    use crate::tensor_mem::{DeviceArena, Frame};

    /// Tokens the test runs, and the checkpoint's hidden width.
    const T: usize = 4;
    const H: usize = 2048;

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
        exercise(ParallelSpec::single(), false);
    }
    #[test]
    fn tiny_model_under_tp2() {
        // tp=2: one OS thread per rank, joined into a real Collective group.
        // Runs on both backends — the CPU reference reduces across threads on
        // its single device, a GPU build across NCCL ranks (needs >= 2 GPUs).
        exercise(ParallelSpec::tp(2), false);
    }
    /// The gated attention path (`attn_out ⊙ σ(gate)`) — what the checkpoint
    /// sets (`attn_output_gate: true`).
    #[test]
    fn tiny_model_gated_single_card() {
        exercise(ParallelSpec::single(), true);
    }

    /// SGLang `forward_prepare_native` as a block: fused QKV projection → split
    /// → QK-norm → RoPE. Runs on both backends (Norm + Matmul + Position),
    /// with and without the attention-output gate.
    #[test]
    fn qkv_prepare_forward_prepare_native() {
        const T: usize = 4;
        const HID: usize = 16;
        const QO: u32 = 2;
        const KV: u32 = 2;
        const HD: u32 = 4;

        crate::register();
        let Ok(backend) = Registry::global().select_best() else {
            eprintln!("no backend; skipping");
            return;
        };
        let Some(&dev) = backend.devices().unwrap_or_default().first() else {
            eprintln!("no device; skipping");
            return;
        };
        let ctx = backend.open(dev).expect("open device context");
        for g in [OpGroup::Norm, OpGroup::Matmul, OpGroup::Position, OpGroup::Transform, OpGroup::Quant] {
            if !ctx.capabilities().op_groups.contains(&g) {
                eprintln!("backend missing {g:?}; skipping");
                return;
            }
        }

        let stream = ctx.default_stream().clone();
        let exec = Executor::new(ctx.clone(), stream.clone());
        let mut arena = DeviceArena::with_capacity(ctx.clone(), 1 << 20).unwrap();
        let frame = arena.frame();

        // Shared weights + positions (per-head QK-norm weight is [head_dim]).
        // bf16, matching the activation chain the block derives from `hidden`.
        let qn = frame.tensor(DType::Bf16, &[HD as usize]);
        let kn = frame.tensor(DType::Bf16, &[HD as usize]);
        let pos = frame.tensor(DType::I32, &[T]);
        let ones = vec![1.0f32; HD as usize];
        crate::testutil::upload_bf16(&ctx, &*stream, qn.ptr(), &ones);
        crate::testutil::upload_bf16(&ctx, &*stream, kn.ptr(), &ones);
        crate::testutil::upload_i32(&ctx, &*stream, pos.ptr(), &(0..T as i32).collect::<Vec<_>>());

        let cx = Ctx { exec: &exec, spec: ParallelSpec::single(), comm: None, capabilities: ctx.capabilities() };
        // Partial rotary: only the first half of each head is rotated.
        let rope = RopeParams { rotary_dim: (HD as usize) / 2, rope_theta: 1e4, rope_scale: 1.0, interleave: false };

        for gated in [false, true] {
            let hidden = frame.tensor(DType::Bf16, &[T, HID]);
            let hv: Vec<f32> = (0..T * HID).map(|i| (i as f32 * 0.1).sin()).collect();
            crate::testutil::upload_bf16(&ctx, &*stream, hidden.ptr(), &hv);

            let cfg = DecoderConfig {
                hidden: HID,
                qo_heads: QO,
                kv_heads: KV,
                head_dim: HD,
                page_size: 16,
                eps: 1e-6,
                rope,
                attn_output_gate: gated,
            };
            // The fused projection weight this config produces — sized by the
            // block's own width arithmetic, so it matches the split.
            let wq = QkvPrepare::widths(&cfg, ParallelSpec::single());
            let qkv_proj = crate::testutil::placeholder_fp8_weight(&frame, wq.fused, HID);

            let prep = QkvPrepare { qkv_proj, q_norm_w: qn.as_ref(), k_norm_w: kn.as_ref(), cfg };
            let out = prep.forward(pos.as_ref(), &hidden, &frame, &cx).expect("qkv prepare runs");

            assert_eq!(&out.q.desc().shape.dims[..3], &[T, QO as usize, HD as usize], "q shape");
            assert_eq!(&out.k.desc().shape.dims[..3], &[T, KV as usize, HD as usize], "k shape");
            assert_eq!(&out.v.desc().shape.dims[..3], &[T, KV as usize, HD as usize], "v shape");
            assert_eq!(out.gate.is_some(), gated, "gate present iff attn_output_gate");
            if let Some(g) = &out.gate {
                assert_eq!(&g.desc().shape.dims[..3], &[T, QO as usize, HD as usize], "gate shape");
            }
        }
    }

    fn exercise(spec: ParallelSpec, gated: bool) {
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
        for g in [
            OpGroup::Norm,
            OpGroup::Matmul,
            OpGroup::Attention,
            OpGroup::Position,
            OpGroup::Transform,
            OpGroup::Quant,
        ] {
            if !probe.capabilities().op_groups.contains(&g) {
                eprintln!("backend missing {g:?}; skipping");
                return;
            }
        }
        if gated && !probe.capabilities().op_groups.contains(&OpGroup::Elementwise) {
            eprintln!("backend has no Elementwise group; skipping the gated path");
            return;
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
                    scope.spawn(move || run_rank(backend, device, spec, rank as i32, comm_id, gated))
                })
                .collect();
            for h in handles {
                h.join().expect("rank thread panicked");
            }
        });
    }

    /// One tensor-parallel rank: open its own context, join the group (when
    /// sharded), size the arena by a dry run of the same forward, then run the
    /// tiny model end-to-end on its shard in exactly that much memory.
    fn run_rank(
        backend: Arc<dyn KernelBackend>,
        device: DeviceId,
        spec: ParallelSpec,
        rank: i32,
        comm_id: Option<CommId>,
        gated: bool,
    ) {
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

        // Weights are persistent — the model is built **once** and reused by the
        // sizing dry run and the real run — so they live in their own arena,
        // outside the per-forward one. The positions are batch data, staged here
        // too: the dry run below cannot stage, since its counting arena has
        // placeholder pointers.
        let mut persistent = DeviceArena::with_capacity(ctx.clone(), weights_bytes(&cfg(gated), spec)).unwrap();
        let pframe = persistent.frame();
        let weights = tiny_weights(&pframe, spec, gated, &ctx, &*stream);
        let positions = pframe.tensor(DType::I32, &[T]);
        crate::testutil::upload_i32(&ctx, &*stream, positions.ptr(), &(0..T as i32).collect::<Vec<_>>());
        let model = TinyModel.build(&cfg(gated), &weights);
        assert_eq!(model.n_layers(), cfg(gated).n_layers());

        // The one description of a forward: allocate the batch's tensors from the
        // frame, then run the model. The same closure runs both passes below —
        // once with the executor in sizing mode, once for real — so the sizing
        // cannot drift from the run.
        let forward = |frame: &Frame<'_>, cx: &Ctx<'_>| -> Result<()> {
            let hidden = frame.tensor(DType::Bf16, &[T, H]);
            // The engine builds this batch's paged-attention state once (the
            // ragged metadata + the prefill plan, both shared by every attention
            // layer) and threads it in via `Inputs`.
            let batch = ForwardBatch::stub_single_request(frame, cx, &cfg(gated).decoder, positions.as_ref(), T)?;
            batch.with_inputs(cx, |inputs| {
                let out = model.forward(hidden, frame, cx, inputs)?;
                assert_eq!(&out.desc().shape.dims[..2], &[T, H], "hidden shape preserved");
                Ok(())
            })
        };

        // One executor drives both passes; its sizing switch is flipped between
        // them. The measurement and the real run therefore issue through the very
        // same executor (and the same hooks), which is what keeps them from
        // drifting apart — and the caller, not a wrapper, decides when each pass
        // runs and what arena it runs against.
        let mut exec = Executor::new(ctx.clone(), stream.clone());
        // A post hook proves the real pass's whole op stream is observable. Sizing
        // vetoes each op before the post chain, so the counter records only the
        // real pass.
        let counter = Arc::new(OpCounter::default());
        exec.add_post_hook(counter.clone());

        // Pass 1 — size the arena: flip to sizing mode and dry-run the forward
        // against a counting allocator. Every op is a no-op (shapes and workspace
        // sizes are still computed), so the counting arena's placeholder pointers
        // are never dereferenced; its high-water is the capacity the real run needs.
        exec.set_sizing(true);
        let bytes = {
            let mut counting = DeviceArena::counting(ctx.device(), ctx.allocator().preferred_alignment());
            {
                let frame = counting.frame();
                let cx = Ctx { exec: &exec, spec, comm: comm.as_deref(), capabilities: ctx.capabilities() };
                forward(&frame, &cx).expect("dry-run sizing of the tiny model");
            }
            counting.high_water()
        };
        assert!(bytes > 0, "[rank {rank}] a non-trivial forward must need some memory");

        // Pass 2 — the real run: flip sizing off and run the same forward in an
        // arena sized exactly to the measurement. An under-count would trip the
        // arena's own OOM assert, so this doubles as a sizing check.
        exec.set_sizing(false);
        let mut arena = DeviceArena::with_capacity(ctx.clone(), bytes).unwrap();
        {
            let frame = arena.frame();
            let cx = Ctx { exec: &exec, spec, comm: comm.as_deref(), capabilities: ctx.capabilities() };
            forward(&frame, &cx).expect("tiny model runs end-to-end");
        }
        assert_eq!(
            arena.high_water(),
            bytes,
            "[rank {rank}] the real run's peak matches the dry-run measurement",
        );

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
        // The SGLang QKV pipeline ran: dynamic activation quantization, the dense
        // projection, the split repack and the RoPE launch.
        assert!(
            ops.iter().any(|&op| op == "quantize"),
            "[rank {rank}] attention layer quantized the activation: {ops:?}",
        );
        assert!(
            ops.iter().any(|&op| op == "quant_gemm"),
            "[rank {rank}] attention layer ran the dense QKV projection: {ops:?}",
        );
        assert!(
            ops.iter().any(|&op| op == "materialize"),
            "[rank {rank}] attention layer split the fused projection: {ops:?}",
        );
        assert!(
            ops.iter().any(|&op| op == "rope"),
            "[rank {rank}] attention layer applied RoPE: {ops:?}",
        );
        // The residual connection is in the stream.
        assert!(
            ops.iter().any(|&op| op == "add"),
            "[rank {rank}] sub-layers are wrapped in a residual add: {ops:?}",
        );
        if gated {
            assert!(
                ops.iter().any(|&op| op == "sigmoid_and_mul"),
                "[rank {rank}] gated attention applied attn_out ⊙ σ(gate): {ops:?}",
            );
        }
        if spec.tp > 1 {
            assert!(
                ops.iter().any(|&op| op == "all_reduce"),
                "[rank {rank}] tp>1 issues a real all_reduce: {ops:?}",
            );
        }
    }

    /// A Qwen3.5 **full-attention** layer's config, taken from the checkpoint's
    /// `config.json` (`text_config`): 2048 hidden, 16 query / 2 KV heads of 256
    /// lanes (so the head shard, 4096, is wider than `hidden` and the `o_proj`
    /// maps it back down), gated output, partial rotary.
    ///
    /// One layer: enough to exercise the whole attention pipeline, and the shape
    /// a GPU run is checked against.
    fn cfg(gated: bool) -> ModelConfig {
        ModelConfig {
            // Tiny decides attention vs MLP-only from its weights, not from here.
            layers: vec![LayerKind::FullAttention; 1],
            linear: None,
            decoder: DecoderConfig {
                hidden: H,
                qo_heads: 16,
                kv_heads: 2,
                head_dim: 256,
                page_size: 16,
                eps: 1e-6,
                // `partial_rotary_factor` 0.25 of the 256 lanes, NeoX layout (what
                // Qwen uses). M-RoPE is not modelled yet.
                rope: RopeParams { rotary_dim: 64, rope_theta: 1e7, rope_scale: 1.0, interleave: false },
                attn_output_gate: gated,
            },
            vocab_size: 0,
            max_position_embeddings: 0,
            quant: None,
        }
    }

    /// Bytes the persistent weight arena must hold. A checkpoint's weights dwarf
    /// the activations, and `measure` sizes only the activations — so this one is
    /// derived from the shapes the config produces rather than guessed (a loader
    /// owns this memory in production). The slack covers the arena's per-tensor
    /// 64-byte alignment.
    fn weights_bytes(c: &ModelConfig, spec: ParallelSpec) -> usize {
        let d = c.decoder;
        let (h, hd) = (d.hidden, d.head_dim as usize);
        let w = QkvPrepare::widths(&d, spec);
        // One FP8 projection: packed bytes + one f32 per 128x128 block.
        let fp8 = |n: usize, k: usize| n * k + 4 * (n.div_ceil(128) * k.div_ceil(128));
        let attention = h * 2 + hd * 4 + fp8(w.fused, h) + fp8(h, w.q_size);
        let mlp = h * 2;
        c.n_layers() * (attention + mlp) + 4096
    }

    /// The tiny model's weights, in the **persistent** arena (outside the
    /// per-forward one `measure` sizes), with the norm weights staged. They mirror
    /// the model's structure: even layers have attention, odd ones MLP only; every
    /// sub-layer has a pre-norm.
    fn tiny_weights<'f>(
        frame: &'f Frame<'_>,
        spec: ParallelSpec,
        gated: bool,
        ctx: &Arc<dyn DeviceContext>,
        stream: &dyn Stream,
    ) -> Weights<'f> {
        let c = cfg(gated);
        let hd = c.decoder.head_dim as usize;
        let qw = QkvPrepare::widths(&c.decoder, spec);
        let ones = vec![1.0f32; H];
        let qk_ones = vec![1.0f32; hd];

        let mut layers = Vec::with_capacity(c.n_layers());
        for l in 0..c.n_layers() {
            let mixer = if l % 2 == 0 {
                let input_norm = frame.tensor(DType::Bf16, &[H]);
                let qn = frame.tensor(DType::Bf16, &[hd]);
                let kn = frame.tensor(DType::Bf16, &[hd]);
                crate::testutil::upload_bf16(ctx, stream, input_norm.ptr(), &ones);
                crate::testutil::upload_bf16(ctx, stream, qn.ptr(), &qk_ones);
                crate::testutil::upload_bf16(ctx, stream, kn.ptr(), &qk_ones);
                Some(MixerWeights::Full(AttentionWeights {
                    input_norm: crate::testutil::view(&input_norm),
                    qkv_proj: crate::testutil::placeholder_fp8_weight(frame, qw.fused, H),
                    o_proj: crate::testutil::placeholder_fp8_weight(frame, H, qw.q_size),
                    q_norm: crate::testutil::view(&qn),
                    k_norm: crate::testutil::view(&kn),
                }))
            } else {
                None
            };
            let mlp_norm = frame.tensor(DType::Bf16, &[H]);
            crate::testutil::upload_bf16(ctx, stream, mlp_norm.ptr(), &ones);
            let mlp = MlpWeights { norm: crate::testutil::view(&mlp_norm) };
            layers.push(LayerWeights { mixer, mlp });
        }
        Weights { layers }
    }
}
