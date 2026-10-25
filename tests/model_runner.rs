//! Scheduler-step integration with the first three GDN layers and one full
//! attention layer, using the loader's resident weight layout.
mod common;

use std::path::Path;
use std::sync::{Arc, Mutex};

use hal_api::Registry;
use hal_api::device::OpGroup;
use hal_api::dtype::DType;
use hal_api::trace::{OpCall, OpTrace};

use common::{Rng, bf16, cache_manager, download, linear_config, real_checkpoint_dir};
use velos_infer::config::LayerKind::{FullAttention as F, LinearAttention as L};
use velos_infer::models::family_from_file;
use velos_infer::nn::ParallelSpec;
use velos_infer::runner::{KvBinding, ModelRunner, RunnerConfig, SamplingParams, SeqStep, StepBatch};
use velos_infer::weight_daemon::WeightSlab;
use velos_infer::weights::Checkpoint;
use velos_infer::weights::components::Placement;
use velos_infer::weights::store_random;

#[derive(Default)]
struct Ops(Mutex<Vec<&'static str>>);
impl OpTrace for Ops {
    fn on_launch(&self, call: &OpCall<'_>) {
        self.0.lock().unwrap().push(call.op);
    }
}

fn hidden(rows: usize, width: usize, seed: u64) -> Vec<u8> {
    let mut rng = Rng::new(seed);
    (0..rows * width).flat_map(|_| bf16(rng.uniform(-1.0, 1.0))).collect()
}

#[test]
fn four_layers_prefill_decode_and_mixed_batch() {
    velos_infer::register();
    let Ok(backend) = Registry::global().select_best() else { return };
    let Some(device) = backend.devices().unwrap().first().copied() else { return };
    let ctx = backend.open(device).unwrap();
    if ctx.virtual_memory().is_none() {
        eprintln!("backend has no virtual memory; skipping runner test");
        return;
    }
    for group in [
        OpGroup::Norm,
        OpGroup::Matmul,
        OpGroup::Quant,
        OpGroup::Attention,
        OpGroup::Position,
        OpGroup::Transform,
        OpGroup::LinearAttention,
        OpGroup::Elementwise,
    ] {
        if !ctx.capabilities().op_groups.contains(&group) {
            eprintln!("backend missing {group:?}; skipping runner test");
            return;
        }
    }
    let checkpoint = real_checkpoint_dir();
    let path = checkpoint
        .as_ref()
        .map(|d| d.join("config.json"))
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen3.5-tiny/config.json"));
    let family = family_from_file(&path).unwrap();
    let c = family.config();
    assert_eq!(c.layers, [L, L, L, F]);
    let spec = ParallelSpec::single();
    let lin = linear_config(&path, &c.decoder);
    let at = Placement { spec, tp_rank: 0, ep_rank: 0 };
    let layout = family.get_weights_meta(&at).unwrap();
    let mut weights = WeightSlab::allocate_for_weights(ctx.clone(), &layout).unwrap();
    match checkpoint {
        Some(dir) => family.load_weights(&Checkpoint::open(&dir).unwrap(), &at, &mut weights).unwrap(),
        None => store_random(&layout, &mut weights, 0x5eed).unwrap(),
    }
    weights.finish_loading();
    family.check_weight_meta(&at, &weights).unwrap();
    let model = family.build_model(&weights).unwrap();
    let mut kv = cache_manager(&ctx, c, lin, spec, 8);
    let binding = KvBinding::new(c, &kv, spec, DType::Bf16, device);
    assert_eq!(binding.linear_layers().len(), 3);
    assert_eq!(binding.attn_layers().len(), 1);
    let mut runner =
        ModelRunner::new(ctx.clone(), model, c, &kv, RunnerConfig { spec, act: DType::Bf16, comm: None }).unwrap();
    let ops = Arc::new(Ops::default());
    let _hook = runner.add_post_hook(ops.clone());
    let sample = Some(SamplingParams::greedy());

    // Validate before launching anything, including explicit hidden length.
    assert!(runner.execute(&StepBatch { seqs: &[] }).is_err());
    let mut a = kv.new_page_table();
    kv.allocate_tokens_page(&mut a, 4).unwrap();
    for tokens in [&[][..], &[1, 2, 3, 4, 5][..]] {
        assert!(runner.execute(&StepBatch { seqs: &[SeqStep { table: &a, tokens, sample: None }] }).is_err());
    }
    let seqs = [SeqStep { table: &a, tokens: &[1, 2, 3, 4], sample }];
    assert!(runner.execute_with_hidden(&StepBatch { seqs: &seqs }, &[0]).is_err());
    assert!(ops.0.lock().unwrap().is_empty());

    let prompt_hidden = hidden(4, c.decoder.hidden, 7);
    let out = runner.execute_with_hidden(&StepBatch { seqs: &seqs }, &prompt_hidden).unwrap();
    assert_eq!(out.sampled, [Some(0)]); // sampling remains a bringup stub
    let first_arena = runner.arena_bytes();
    assert!(first_arena > 0);
    for name in ["causal_conv1d", "gated_delta_prefill", "rms_norm_gated"] {
        assert_eq!(ops.0.lock().unwrap().iter().filter(|&&op| op == name).count(), 3, "three GDN layers: {name}");
    }
    assert_eq!(ops.0.lock().unwrap().iter().filter(|&&op| op == "paged_prefill").count(), 1);
    let slot = a.pages(binding.state_pool().unwrap())[0];
    let read_state = || {
        binding
            .state_slabs(slot)
            .map(|(ptr, bytes)| download(&ctx, &**ctx.default_stream(), ptr, bytes))
            .collect::<Vec<_>>()
    };
    let before = read_state();
    assert!(before.iter().all(|slab| slab.iter().any(|&byte| byte != 0)), "every GDN layer wrote its state");

    // Decode reuses the same state slot and appends KV after the prompt.
    ops.0.lock().unwrap().clear();
    kv.allocate_tokens_page(&mut a, 1).unwrap();
    let seqs = [SeqStep { table: &a, tokens: &[5], sample }];
    let decode_hidden = hidden(1, c.decoder.hidden, 11);
    runner.execute_with_hidden(&StepBatch { seqs: &seqs }, &decode_hidden).unwrap();
    assert_eq!(a.pages(binding.state_pool().unwrap()), [slot]);
    assert_eq!(runner.arena_bytes(), first_arena, "decode reuses the activation arena");
    assert_eq!(ops.0.lock().unwrap().iter().filter(|&&op| op == "gated_delta_decode").count(), 3);
    let after = read_state();
    assert!(before.iter().zip(&after).all(|(a, b)| a != b), "decode updates all conv and recurrent states");

    // Replaying the same five input rows as one prefill must leave the same
    // recurrent state as prefill + decode. This catches accidental state reset
    // and differences between the scan and single-token paths.
    let mut replay = kv.new_page_table();
    kv.allocate_tokens_page(&mut replay, 5).unwrap();
    let seqs = [SeqStep { table: &replay, tokens: &[1, 2, 3, 4, 5], sample: None }];
    runner.execute_with_hidden(&StepBatch { seqs: &seqs }, &[prompt_hidden, decode_hidden].concat()).unwrap();
    let replay_slot = replay.pages(binding.state_pool().unwrap())[0];
    for (index, ((ptr, bytes), split)) in binding.state_slabs(replay_slot).zip(&after).enumerate() {
        let whole = download(&ctx, &**ctx.default_stream(), ptr, bytes);
        let floats = |data: &[u8]| -> Vec<f32> {
            if index % 2 == 0 {
                data.chunks_exact(2).map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16)).collect()
            } else {
                data.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
            }
        };
        let (split, whole) = (floats(split), floats(&whole));
        let diff: f32 = split.iter().zip(&whole).map(|(a, b)| (a - b).powi(2)).sum();
        let norm: f32 = whole.iter().map(|v| v * v).sum();
        let error = (diff / norm.max(1e-30)).sqrt();
        assert!(error < 0.05, "state slab {index}: prefill+decode vs full prefill relative L2 {error}");
    }
    kv.release_tokens_page(&mut replay);

    // One decode request and a new 20-token prefill spanning two KV pages.
    ops.0.lock().unwrap().clear();
    kv.allocate_tokens_page(&mut a, 1).unwrap();
    let mut b = kv.new_page_table();
    kv.allocate_tokens_page(&mut b, 20).unwrap();
    let prompt: Vec<_> = (0..20).collect();
    let seqs = [SeqStep { table: &a, tokens: &[6], sample }, SeqStep { table: &b, tokens: &prompt, sample: None }];
    let out = runner.execute_with_hidden(&StepBatch { seqs: &seqs }, &hidden(21, c.decoder.hidden, 13)).unwrap();
    assert_eq!(out.sampled, [Some(0), None]);
    assert_eq!(ops.0.lock().unwrap().iter().filter(|&&op| op == "gated_delta_prefill").count(), 3);
    runner.sync().unwrap();
    kv.release_tokens_page(&mut a);
    kv.release_tokens_page(&mut b);
}
