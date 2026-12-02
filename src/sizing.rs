//! Init-time memory sizing via a dry run.
//!
//! A forward's peak device memory is measured by running it with the
//! [`Executor`](hal_api::Executor) switched into **sizing** mode
//! ([`Executor::set_sizing`]): every op becomes a no-op — no compute, no
//! prepare, no H2D staging — while shape and `*_workspace_size` arithmetic still
//! runs. So the forward can be walked against a *counting*
//! [`DeviceArena`](crate::tensor_mem::DeviceArena::counting), whose placeholder
//! pointers are never dereferenced; its high-water mark is the capacity the real
//! run needs. Feed that to
//! [`with_capacity`](crate::tensor_mem::DeviceArena::with_capacity), flip sizing
//! back off, and run the *same* forward for real.
//!
//! Driving both passes from one executor — rather than a wrapper function that
//! owns the dry run — lets the caller decide when each pass runs and against what
//! arena, and guarantees the measurement and the real run issue through the exact
//! same executor and hooks, so they cannot drift apart. The canonical shape is
//! the test below (and the `tests/forward.rs` integration test):
//!
//! ```ignore
//! let mut exec = Executor::new(ctx.clone(), stream);
//! exec.set_sizing(true);
//! let (bytes, pinned) = {
//!     let mut counting = DeviceArena::counting(ctx.device(), align);
//!     forward(&counting.frame(), &Ctx { exec: &exec, .. })?;
//!     (counting.high_water(), counting.pinned_high_water())
//! };
//! exec.set_sizing(false);
//! let mut arena = DeviceArena::with_pinned(ctx, bytes, pinned)?;
//! forward(&arena.frame(), &Ctx { exec: &exec, .. })?;
//! ```

#[cfg(test)]
mod tests {
    use hal_api::device::OpGroup;
    use hal_api::dtype::DType;
    use hal_api::error::Result;
    use hal_api::ops::position::RopeParams;
    use hal_api::{Executor, Registry};

    use crate::config::{DecoderConfig, LayerKind, ModelConfig};
    use crate::models::qwen3_5::model::layer;
    use crate::nn::blocks::{AttentionWeights, MlpWeights, QkvPrepare};
    use crate::nn::{Ctx, ForwardBatch, GroupRefs, Model, ParallelSpec, PostProcess};
    use crate::tensor_mem::{DeviceArena, Frame};

    const T: usize = 4;
    // DeepGEMM only carries variants for the checkpoint's (n, k) set, so the fp8
    // projections use its real shapes: qkv 5120x2048, o_proj 2048x4096.
    const H: usize = 2048;

    fn cfg() -> ModelConfig {
        ModelConfig {
            activation_dtype: Some(DType::Bf16),
            layers: vec![LayerKind::FullAttention; 3],
            decoder: DecoderConfig {
                hidden: H,
                // Wider head shard than the residual stream, so the o_proj is in the
                // counted path (as in the real config).
                qo_heads: 16,
                kv_heads: 2,
                head_dim: 256, // the only head_dim the flashinfer build supports
                page_size: 16,
                eps: 1e-6,
                rope: RopeParams { rotary_dim: 64, rope_theta: 1e4, rope_scale: 1.0, interleave: false },
                attn_output_gate: false,
            },
            vocab_size: 0,
            max_position_embeddings: 0,
            quant: None,
        }
    }

    /// The model, over placeholder weights in the persistent arena — allocated
    /// once, outside the per-forward arena the sizing pass measures.
    fn model<'f>(frame: &'f Frame<'_>, spec: ParallelSpec) -> Model<'f> {
        let c = cfg();
        let hd = c.decoder.head_dim as usize;
        let qw = QkvPrepare::widths(&c.decoder, spec);

        // Even layers have attention, odd ones are MLP only.
        let mut layers = Vec::with_capacity(c.n_layers());
        for l in 0..c.n_layers() {
            let attention = (l % 2 == 0).then(|| AttentionWeights {
                input_norm: crate::testutil::view(&frame.tensor(DType::Bf16, &[H])),
                qkv_proj: crate::testutil::placeholder_fp8_weight(frame, qw.fused, H),
                o_proj: crate::testutil::placeholder_fp8_weight(frame, H, qw.q_size),
                q_norm: crate::testutil::view(&frame.tensor(DType::Bf16, &[hd])),
                k_norm: crate::testutil::view(&frame.tensor(DType::Bf16, &[hd])),
            });
            let mlp = MlpWeights {
                norm: crate::testutil::view(&frame.tensor(DType::Bf16, &[H])),
                moe: crate::testutil::tiny_moe(&|d| frame.tensor(DType::Bf16, d), H),
            };
            layers.push(layer(&c.decoder, attention, mlp));
        }
        // The stack is all this test runs; the embedding and post-processing are
        // placeholders of the right shapes.
        let vocab = 16;
        let post = PostProcess {
            norm: crate::testutil::view(&frame.tensor(DType::Bf16, &[H])),
            lm_head: crate::testutil::placeholder_fp8_weight(frame, vocab, H),
            eps: c.decoder.eps,
        };
        let config = crate::nn::InstanceConfig {
            decoder: c.decoder, placement: crate::nn::Placement { spec, tp_rank: 0, ep_rank: 0 }, act: DType::Bf16,
        };
        Model::new(crate::testutil::view(&frame.tensor(DType::Bf16, &[vocab, H])), layers, post, config,
            Vec::new(), Default::default(), crate::models::qwen3_5::kv_binding::Qwen35CacheBinder::default())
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
            OpGroup::Elementwise,
            OpGroup::Moe,
        ] {
            if !real.capabilities().op_groups.contains(&g) {
                eprintln!("backend missing {g:?}; skipping");
                return;
            }
        }
        let spec = ParallelSpec::single();

        // Weights are persistent — the model is built **once** — so they live in
        // their own arena, outside the per-forward one the sizing pass measures.
        let weights_arena = DeviceArena::with_capacity(real.clone(), 64 << 20).unwrap();
        let weights_frame = weights_arena.frame();
        let model = model(&weights_frame, spec);
        let positions = weights_frame.tensor(DType::I32, &[T]);

        // The one description of a forward: allocate the batch's tensors from the
        // frame, then run the model. Both passes below run it — once with the
        // executor in sizing mode, once for real — so they cannot drift apart.
        let forward = |arena: &DeviceArena, frame: &Frame<'_>, cx: &Ctx<'_>| -> Result<()> {
            let hidden = frame.tensor(DType::Bf16, &[T, H]);
            let batch = ForwardBatch::stub_single_request(frame, cx, &cfg().decoder, positions.as_ref(), T)?;
            let inputs = batch.inputs(cx)?;
            let out = model.forward(hidden, arena, cx, &inputs)?;
            assert_eq!(&out.desc().shape.dims[..2], &[T, H], "hidden shape preserved");
            Ok(())
        };

        // One executor, flipped between the two passes.
        let exec = Executor::new(real.clone(), real.default_stream().clone());

        // 1) Sizing pass: dry-run the forward against a counting allocator.
        exec.set_sizing(true);
        let (bytes, pinned) = {
            let counting = DeviceArena::counting(real.device(), real.allocator().preferred_alignment());
            {
                let frame = counting.frame();
                let cx = Ctx { exec: &exec, aux: None, spec, groups: GroupRefs::default(), capabilities: real.capabilities() };
                forward(&counting, &frame, &cx).unwrap();
            }
            (counting.high_water(), counting.pinned_high_water())
        };
        assert!(bytes > 0, "a non-trivial forward must need some memory");

        // 2) Real pass: same executor, same forward, an arena sized to the
        // measurement — must not OOM.
        exec.set_sizing(false);
        let arena = DeviceArena::with_pinned(real.clone(), bytes, pinned).unwrap();
        {
            let frame = arena.frame();
            let cx = Ctx { exec: &exec, aux: None, spec, groups: GroupRefs::default(), capabilities: real.capabilities() };
            forward(&arena, &frame, &cx).expect("real run fits the measured capacity");
        }
        assert_eq!(arena.high_water(), bytes, "real run's peak matches the sizing measurement");
        assert_eq!(arena.pinned_high_water(), pinned, "so does its pinned peak");
    }
}

