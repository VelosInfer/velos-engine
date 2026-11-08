//! Scheduler-step integration over every configured layer — GDN and full
//! attention mixers, the sparse MoE MLP, embedding and greedy sampling — using
//! the loader's resident weight layout. Runs the checkpoint named by
//! `VELOS_TEST_WEIGHTS` when present, else random weights on the BF16 fixture.
mod common;

use std::path::Path;
use std::sync::{Arc, Mutex};

use hal_api::Registry;
use hal_api::device::OpGroup;
use hal_api::dtype::DType;
use hal_api::trace::{OpCall, OpTrace};

use common::{Rng, bf16, cache_manager, download, linear_config, real_checkpoint_dir};
use velos_infer::chat_template::ChatTemplate;
use velos_infer::config::LayerKind;
use velos_infer::models::family_from_file;
use velos_infer::nn::ParallelSpec;
use velos_infer::runner::{KvBinding, ModelRunner, RunnerConfig, SamplingParams, SeqStep, StepBatch};
use velos_infer::tokenizer::Tokenizer;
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

fn count(ops: &Ops, name: &str) -> usize {
    ops.0.lock().unwrap().iter().filter(|&&op| op == name).count()
}

#[test]
fn all_layers_prefill_decode_and_mixed_batch() {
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
        OpGroup::Moe,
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
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen3.5-tiny-bf16/config.json"));
    let family = family_from_file(&path).unwrap();
    let c = family.config();
    let n_lin = c.layers.iter().filter(|&&k| k == LayerKind::LinearAttention).count();
    let n_full = c.layers.iter().filter(|&&k| k == LayerKind::FullAttention).count();
    let in_vocab = |s: &Option<u32>| matches!(s, Some(id) if (*id as usize) < c.vocab_size);
    let spec = ParallelSpec::single();
    let lin = linear_config(&path, &c.decoder);
    let at = Placement { spec, tp_rank: 0, ep_rank: 0 };
    let layout = family.get_weights_meta(&at).unwrap();
    let mut weights = WeightSlab::allocate_for_weights(ctx.clone(), &layout).unwrap();
    let text_dir = checkpoint.clone().filter(|d| d.join("tokenizer.json").is_file());
    match checkpoint {
        Some(dir) => family.load_weights(&Checkpoint::open(&dir).unwrap(), &at, &mut weights).unwrap(),
        None => store_random(&layout, &mut weights, 0x5eed).unwrap(),
    }
    weights.finish_loading();
    family.check_weight_meta(&at, &weights).unwrap();
    let model = family.build_model(&weights).unwrap();
    let mut kv = cache_manager(&ctx, c, lin, spec, 8);
    let binding = KvBinding::new(c, &kv, spec, DType::Bf16, device);
    assert_eq!(binding.linear_layers().len(), n_lin);
    assert_eq!(binding.attn_layers().len(), n_full);
    let mut runner =
        ModelRunner::new(ctx.clone(), model, c, &kv, RunnerConfig { spec, act: DType::Bf16, comm: None }).unwrap();
    let ops = Arc::new(Ops::default());
    let _hook = runner.add_post_hook(ops.clone());
    let sample = Some(SamplingParams { logprobs: Some(3), ..SamplingParams::greedy() });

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
    assert!(out.sampled.iter().all(in_vocab), "sampled {:?}", out.sampled);
    let probabilities = out.logprobs[0].as_ref().unwrap();
    assert_eq!(probabilities.top.len(), 3);
    assert_eq!(probabilities.top[0].0, out.sampled[0].unwrap());
    assert_eq!(probabilities.top[0].1, probabilities.logprob);
    assert!(probabilities.logprob.is_finite() && probabilities.logprob < 0.0);
    assert!(probabilities.top.windows(2).all(|pair| pair[0].1 >= pair[1].1));
    let first_arena = runner.arena_bytes();
    assert!(first_arena > 0);
    for name in ["causal_conv1d", "gated_delta_prefill", "rms_norm_gated"] {
        assert_eq!(count(&ops, name), n_lin, "one per GDN layer: {name}");
    }
    assert_eq!(count(&ops, "paged_prefill"), n_full);
    // Every layer's MoE runs SiLU·up over its routed experts.
    assert!(count(&ops, "silu_and_mul") >= c.n_layers());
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
    assert_eq!(count(&ops, "gated_delta_decode"), n_lin);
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
    assert!(in_vocab(&out.sampled[0]) && out.sampled[1].is_none(), "sampled {:?}", out.sampled);
    assert!(out.logprobs[0].is_some() && out.logprobs[1].is_none());
    assert_eq!(count(&ops, "gated_delta_prefill"), n_lin);
    runner.sync().unwrap();
    kv.release_tokens_page(&mut a);
    kv.release_tokens_page(&mut b);

    // Token ids through the embedding: greedy-decode a few tokens, twice on
    // fresh tables. The same prompt must produce the same continuation.
    let prompt: Vec<u32> = std::env::var("VELOS_TEST_PROMPT_IDS")
        .ok()
        .map(|s| s.split(',').map(|t| t.trim().parse().unwrap()).collect())
        .unwrap_or_else(|| (1..=6).map(|t| t % c.vocab_size as u32).collect());
    let steps = 8;
    let mut generate = || {
        let mut t = kv.new_page_table();
        kv.allocate_tokens_page(&mut t, prompt.len()).unwrap();
        let mut next = runner.execute(&StepBatch { seqs: &[SeqStep { table: &t, tokens: &prompt, sample }] }).unwrap();
        let mut ids = Vec::new();
        for _ in 0..steps {
            assert!(in_vocab(&next.sampled[0]), "sampled {:?}", next.sampled);
            let id = next.sampled[0].unwrap();
            ids.push(id);
            kv.allocate_tokens_page(&mut t, 1).unwrap();
            next = runner.execute(&StepBatch { seqs: &[SeqStep { table: &t, tokens: &[id], sample }] }).unwrap();
        }
        runner.sync().unwrap();
        kv.release_tokens_page(&mut t);
        ids
    };
    let first = generate();
    let second = generate();
    eprintln!("greedy continuation of {prompt:?}: {first:?}");
    assert_eq!(first, second, "greedy decoding is deterministic");

    // Greedy and tempered rows in one step: the greedy rows are drawn by index
    // among the tempered one and still take the single-row greedy token.
    {
        let hot = SamplingParams { temperature: 0.8, top_k: 50, top_p: 0.9, ..SamplingParams::greedy() };
        let mut tables: Vec<_> = (0..3).map(|_| kv.new_page_table()).collect();
        for t in &mut tables {
            kv.allocate_tokens_page(t, prompt.len()).unwrap();
        }
        let mode = [sample, Some(hot), sample];
        let seqs: Vec<_> =
            tables.iter().zip(mode).map(|(table, sample)| SeqStep { table, tokens: &prompt, sample }).collect();
        let out = runner.execute(&StepBatch { seqs: &seqs }).unwrap();
        runner.sync().unwrap();
        assert!(in_vocab(&out.sampled[1]), "sampled {:?}", out.sampled);
        // Each greedy row takes a maximal token, and the single-row greedy token
        // is among them. On tied maxima the sampler picks any of them, so the
        // ids themselves need not equal `first[0]`.
        for (row, what) in [(0, "beside"), (2, "after")] {
            let lp = out.logprobs[row].as_ref().unwrap();
            assert_eq!(lp.logprob, lp.top[0].1, "greedy row {what} a tempered one takes a maximal token");
            assert!(
                lp.top.iter().any(|&(id, l)| id == first[0] && l == lp.logprob),
                "greedy row {what} a tempered one: {} is among its maximal tokens {:?}",
                first[0],
                lp.top
            );
        }
        for t in &mut tables {
            kv.release_tokens_page(t);
        }
    }

    // Out-of-range parameters are rejected before anything launches.
    let mut t = kv.new_page_table();
    kv.allocate_tokens_page(&mut t, prompt.len()).unwrap();
    for bad in [SamplingParams { temperature: -1.0, ..SamplingParams::greedy() }, SamplingParams { top_p: 0.0, ..SamplingParams::greedy() }] {
        ops.0.lock().unwrap().clear();
        let seqs = [SeqStep { table: &t, tokens: &prompt, sample: Some(bad) }];
        assert!(runner.execute(&StepBatch { seqs: &seqs }).is_err(), "{bad:?} accepted");
        assert!(ops.0.lock().unwrap().is_empty(), "{bad:?} launched before failing");
    }
    kv.release_tokens_page(&mut t);

    // Tempered top-k/top-p draws through the backend's sampling kernels: the
    // same seed must replay the same tokens.
    if ctx.capabilities().op_groups.contains(&OpGroup::Sampling) {
        let p = SamplingParams { temperature: 0.8, top_k: 50, top_p: 0.9, ..SamplingParams::greedy() };
        runner.set_seed(42);
        let first = decode(&mut runner, &mut kv, &prompt, steps, c.vocab_size, p);
        runner.set_seed(42);
        let second = decode(&mut runner, &mut kv, &prompt, steps, c.vocab_size, p);
        eprintln!("sampled continuation of {prompt:?} at {p:?}: {first:?}");
        assert_eq!(first, second, "seeded sampling replays");
    } else {
        eprintln!("backend has no Sampling op group; skipping tempered draws");
    }

    // A real chat prompt through the checkpoint's template and tokenizer, with
    // the greedy and sampled continuations decoded back to text. Printed for a
    // human to read; only the round trip is asserted.
    let Some(dir) = text_dir else {
        eprintln!("checkpoint has no tokenizer.json; skipping text generation");
        return;
    };
    let tok = Tokenizer::from_file(&dir.join("tokenizer.json")).unwrap();
    let template = ChatTemplate::load(&dir).unwrap();
    let context = serde_json::json!({
        "messages": [{"role": "user", "content": "用一句话介绍一下北京。"}],
        "add_generation_prompt": true,
        "enable_thinking": false,
    });
    let rendered = template.render(context.as_object().unwrap()).unwrap();
    let ids = tok.encode(&rendered).unwrap();
    assert_eq!(tok.decode(&ids, false).unwrap(), rendered, "prompt round-trips through the tokenizer");
    // The cache holds 8 pages; leave room for the continuation.
    let steps = 48;
    assert!(ids.len() + steps <= 8 * c.decoder.page_size as usize, "{}-token prompt too long", ids.len());
    eprintln!("rendered prompt ({} tokens): {rendered:?}", ids.len());
    let text = |out: &[u32]| tok.decode(out, false).unwrap();
    let out = greedy(&mut runner, &mut kv, &ids, steps, c.vocab_size);
    eprintln!("greedy text: {:?}", text(&out));
    if ctx.capabilities().op_groups.contains(&OpGroup::Sampling) {
        let p = SamplingParams { temperature: 0.8, top_k: 50, top_p: 0.9, ..SamplingParams::greedy() };
        runner.set_seed(42);
        let out = decode(&mut runner, &mut kv, &ids, steps, c.vocab_size, p);
        eprintln!("sampled text at {p:?}: {:?}", text(&out));
    }
}

/// Tensor parallelism through the runner: the vocab-parallel embedding and the
/// gathered `lm_head` logits. Every rank of tp=2 must draw the same greedy
/// tokens; on real weights they must also match tp=1's (random resident
/// tensors are not shards of one model, so the mock run checks only the ranks).
#[test]
fn tensor_parallel_greedy_matches_across_ranks() {
    velos_infer::register();
    let Ok(backend) = Registry::global().select_best() else { return };
    let devices = backend.devices().unwrap_or_default();
    let Some(&first) = devices.first() else { return };
    let probe = backend.open(first).unwrap();
    if probe.virtual_memory().is_none() || !probe.capabilities().op_groups.contains(&OpGroup::Collective) {
        eprintln!("backend lacks virtual memory or collectives; skipping tp runner test");
        return;
    }
    let checkpoint = real_checkpoint_dir();
    let path = checkpoint
        .as_ref()
        .map(|d| d.join("config.json"))
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen3.5-tiny-bf16/config.json"));
    let ckpt = checkpoint.as_ref().map(|d| Checkpoint::open(d).unwrap());
    let family = family_from_file(&path).unwrap();
    let c = family.config();
    let prompt: Vec<u32> = std::env::var("VELOS_TEST_PROMPT_IDS")
        .ok()
        .map(|s| s.split(',').map(|t| t.trim().parse().unwrap()).collect())
        .unwrap_or_else(|| (1..=6).map(|t| t % c.vocab_size as u32).collect());
    let tps: Vec<usize> = match std::env::var("VELOS_TEST_TP") {
        Ok(s) => s.split(',').map(|t| t.trim().parse().unwrap()).collect(),
        Err(_) => vec![1, 2],
    };

    let mut runs = Vec::new();
    for &tp in &tps {
        // One device per rank: NCCL rejects two ranks on the same GPU.
        if tp > devices.len() {
            eprintln!("tp={tp} needs {tp} devices, {} visible; skipping", devices.len());
            continue;
        }
        let spec = ParallelSpec::tp(tp as u32);
        let id = (tp > 1).then(|| probe.comm_provider().unwrap().new_comm_id().unwrap());
        let ranks: Vec<Vec<u32>> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..tp)
                .map(|rank| {
                    let (backend, device) = (backend.clone(), devices[rank]);
                    let (family, ckpt, path, prompt) = (&*family, ckpt.as_ref(), &path, &prompt);
                    scope.spawn(move || {
                        let ctx = backend.open(device).unwrap();
                        let comm = id.map(|id| {
                            ctx.comm_provider().unwrap().create_communicator(tp as i32, rank as i32, &id).unwrap()
                        });
                        let at = Placement { spec, tp_rank: rank, ep_rank: 0 };
                        let layout = family.get_weights_meta(&at).unwrap();
                        let mut weights = WeightSlab::allocate_for_weights(ctx.clone(), &layout).unwrap();
                        match ckpt {
                            Some(ckpt) => family.load_weights(ckpt, &at, &mut weights).unwrap(),
                            None => store_random(&layout, &mut weights, 0x5eed).unwrap(),
                        }
                        weights.finish_loading();
                        family.check_weight_meta(&at, &weights).unwrap();
                        let c = family.config();
                        let mut kv = cache_manager(&ctx, c, linear_config(path, &c.decoder), spec, 8);
                        let cfg = RunnerConfig { spec, act: DType::Bf16, comm };
                        let mut runner = ModelRunner::new(ctx.clone(), family.build_model(&weights).unwrap(), c, &kv, cfg).unwrap();
                        let ops = Arc::new(Ops::default());
                        let _hook = runner.add_post_hook(ops.clone());
                        let mut ids = greedy(&mut runner, &mut kv, prompt, 8, c.vocab_size);
                        // Tempered draws read the gathered logits on the device, so
                        // every rank's seeded draw must agree as well.
                        let p = SamplingParams { temperature: 0.8, top_k: 50, top_p: 0.9, ..SamplingParams::greedy() };
                        runner.set_seed(42);
                        ids.extend(decode(&mut runner, &mut kv, prompt, 8, c.vocab_size, p));
                        if tp > 1 {
                            // Embedding, every layer's two row-parallel outputs, and the logits.
                            assert!(count(&ops, "all_reduce") >= 2 * c.n_layers() + 2, "[rank {rank}] all_reduce count");
                        }
                        ids
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().expect("rank thread panicked")).collect()
        });
        for (rank, ids) in ranks.iter().enumerate() {
            assert_eq!(ids, &ranks[0], "tp={tp}: rank {rank} drew different tokens than rank 0");
        }
        eprintln!("tp={tp}: greedy then sampled continuation of {prompt:?}: {:?}", ranks[0]);
        runs.push(ranks[0][..8].to_vec());
    }
    if ckpt.is_some() && runs.len() == 2 {
        // Sharding reorders the reductions, so a long greedy run may drift; the
        // first token has the largest margin and must agree.
        assert_eq!(runs[1][0], runs[0][0], "tp={} vs tp={}: first greedy token", tps[1], tps[0]);
        let same = runs[0].iter().zip(&runs[1]).take_while(|(a, b)| a == b).count();
        eprintln!("tp={} matches tp={} for the first {same} of {} tokens", tps[1], tps[0], runs[0].len());
    }
}

/// Prefill `prompt`, then decode `steps` tokens greedily on a fresh table.
fn greedy(
    runner: &mut ModelRunner<'_>,
    kv: &mut velos_infer::kv_cache::KvCacheManager,
    prompt: &[u32],
    steps: usize,
    vocab: usize,
) -> Vec<u32> {
    decode(runner, kv, prompt, steps, vocab, SamplingParams::greedy())
}

/// Prefill `prompt`, then decode `steps` tokens drawn as `params` says on a
/// fresh table.
fn decode(
    runner: &mut ModelRunner<'_>,
    kv: &mut velos_infer::kv_cache::KvCacheManager,
    prompt: &[u32],
    steps: usize,
    vocab: usize,
    params: SamplingParams,
) -> Vec<u32> {
    let sample = Some(params);
    let mut t = kv.new_page_table();
    kv.allocate_tokens_page(&mut t, prompt.len()).unwrap();
    let mut next = runner.execute(&StepBatch { seqs: &[SeqStep { table: &t, tokens: prompt, sample }] }).unwrap();
    let mut ids = Vec::new();
    for _ in 0..steps {
        let id = next.sampled[0].expect("a sampling sequence draws a token");
        assert!((id as usize) < vocab, "sampled {id} outside the {vocab}-entry vocabulary");
        ids.push(id);
        kv.allocate_tokens_page(&mut t, 1).unwrap();
        next = runner.execute(&StepBatch { seqs: &[SeqStep { table: &t, tokens: &[id], sample }] }).unwrap();
    }
    runner.sync().unwrap();
    kv.release_tokens_page(&mut t);
    ids
}
