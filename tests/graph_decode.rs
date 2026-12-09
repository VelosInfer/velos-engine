//! Compare eager execution with the warmed strategy catalog on the same weights.
//! Op traces check the capture boundaries across single prefills, decode batches
//! and mixed batches sharing a token bucket.
mod common;

use std::path::Path;
use std::sync::{Arc, Mutex};

use hal_api::Registry;
use hal_api::device::OpGroup;
use hal_api::trace::{OpCall, OpTrace};

use common::{cache_manager, download};
use velos_infer::kv_cache::{KvCacheManager, KvPageTable};
use velos_infer::models::family_from_file;
use velos_infer::nn::ParallelSpec;
use velos_infer::runner::{ExecutionMode, StrategyConfig, ModelRunner, RunnerConfig, SamplingParams, SeqStep, SequenceRng, StepBatch, StepLimits, StepOutput, StepRunner};

/// Large enough for every step these tests take (the longest context is 512).
const LIMITS: StepLimits = StepLimits { max_tokens: 256, max_seqs: 8, max_context: 512 };
use velos_infer::weight_daemon::WeightSlab;
use velos_infer::nn::{Groups, Placement};
use velos_infer::weights::store_random;

#[derive(Default)]
struct Ops(Mutex<Vec<&'static str>>);
impl OpTrace for Ops {
    fn on_launch(&self, call: &OpCall<'_>) {
        self.0.lock().unwrap().push(call.op);
    }
}

impl Ops {
    fn take(&self) -> Vec<&'static str> {
        std::mem::take(&mut *self.0.lock().unwrap())
    }
}

fn count(ops: &[&str], name: &str) -> usize {
    ops.iter().filter(|&&o| o == name).count()
}

/// One decode step over `live` sequences of `kv`, each fed `tokens[i]`.
fn step(runner: &mut ModelRunner<'_>, kv: &mut KvCacheManager, tables: &mut [KvPageTable], live: &[usize], tokens: &[u32]) -> Vec<u32> {
    let sample = Some(SamplingParams::greedy());
    for &i in live {
        kv.allocate_tokens_page(&mut tables[i], 1).unwrap();
    }
    let toks: Vec<[u32; 1]> = live.iter().map(|&i| [tokens[i]]).collect();
    let seqs: Vec<SeqStep<'_>> =
        live.iter().zip(&toks).map(|(&i, t)| SeqStep { table: &tables[i], tokens: t, sample }).collect();
    let out = runner.execute(&StepBatch { kv, seqs: &seqs }).unwrap();
    out.sampled.iter().map(|s| s.expect("every decode sequence draws")).collect()
}

/// One decode step over the sequences of `plan`, each fed `tokens[i]` and drawing as
/// its entry says (`None`: it advances its state and draws nothing).
fn step_with(
    runner: &mut ModelRunner<'_>,
    kv: &mut KvCacheManager,
    tables: &mut [KvPageTable],
    plan: &[(usize, Option<SamplingParams>)],
    tokens: &[u32],
) -> StepOutput {
    for &(i, _) in plan {
        kv.allocate_tokens_page(&mut tables[i], 1).unwrap();
    }
    let toks: Vec<[u32; 1]> = plan.iter().map(|&(i, _)| [tokens[i]]).collect();
    let seqs: Vec<SeqStep<'_>> =
        plan.iter().zip(&toks).map(|(&(i, sample), t)| SeqStep { table: &tables[i], tokens: t, sample }).collect();
    runner.execute(&StepBatch { kv, seqs: &seqs }).unwrap()
}

/// Every segment of a decode step is replayable: one graph covers the step.
#[test]
fn graph_decode_matches_eager() {
    lockstep(false);
}

/// Attention is held out of the graphs, so each layer's attention runs eagerly
/// between replayed stretches: the piecewise replay a prefill step needs, here on
/// decode where it can be checked against the eager runner.
#[test]
fn piecewise_decode_matches_eager() {
    lockstep(true);
}

fn lockstep(eager_attention: bool) {
    let _ = tracing_subscriber::fmt().with_test_writer().with_env_filter("warn,velos_infer=info").try_init();
    velos_infer::register();
    let Ok(backend) = Registry::global().select_best() else { return };
    let Some(device) = backend.devices().unwrap().first().copied() else { return };
    let ctx = backend.open(device).unwrap();
    if !ctx.capabilities().features.graph_capture || ctx.virtual_memory().is_none() {
        eprintln!("backend cannot record graphs; skipping");
        return;
    }
    for group in [OpGroup::Norm, OpGroup::Matmul, OpGroup::Quant, OpGroup::Attention, OpGroup::Position, OpGroup::Transform, OpGroup::LinearAttention, OpGroup::Elementwise, OpGroup::Moe] {
        if !ctx.capabilities().op_groups.contains(&group) {
            eprintln!("backend missing {group:?}; skipping");
            return;
        }
    }
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen3.5-tiny-bf16/config.json");
    let family = family_from_file(&path).unwrap();
    let c = family.config();
    let spec = ParallelSpec::single();
    let at = Placement { spec, tp_rank: 0, ep_rank: 0 };
    let layout = family.get_weights_meta(&at).unwrap();
    let mut weights = WeightSlab::allocate_for_weights(ctx.clone(), &layout).unwrap();
    store_random(&layout, &mut weights, 0x5eed).unwrap();
    weights.finish_loading();

    let eager_model = family.build_model(&weights, at).unwrap();
    let graph_model = family.build_model(&weights, at).unwrap();
    let mut kv_e = cache_manager(&ctx, &eager_model, 32);
    let mut kv_g = cache_manager(&ctx, &graph_model, 32);

    let mut strategies = StrategyConfig::for_mode(ExecutionMode::Graph, LIMITS);
    if eager_attention {
        for spec in &mut strategies.strategies {
            if spec.capture.and_then(|c| c.attention).is_some_and(|m| m.uniform_q_len == 1) {
                spec.segment_policy = velos_infer::nn::replay_piecewise;
            }
        }
    }

    let mut eager =
        ModelRunner::new(ctx.clone(), eager_model, &mut kv_e, RunnerConfig { groups: Groups::default(), limits: LIMITS, strategies: StrategyConfig::for_mode(ExecutionMode::Eager, LIMITS) }).unwrap();
    let mut graphed = ModelRunner::new(
        ctx.clone(),
        graph_model,
        &mut kv_g,
        RunnerConfig { groups: Groups::default(), limits: LIMITS, strategies },
    )
    .unwrap();
    let ops = Arc::new(Ops::default());
    let _hook = graphed.add_post_hook(ops.clone());

    // Exercise both padded and exact single-request prefill keys.
    let prompts: [Vec<u32>; 3] = [(1..=5).collect(), (7..=22).collect(), (3..=4).collect()];
    let vocab = c.vocab_size as u32;
    let n_full = c.layers.iter().filter(|&&k| k == velos_infer::config::LayerKind::FullAttention).count();
    let sample = Some(SamplingParams::greedy());
    let mut te: Vec<KvPageTable> = Vec::new();
    let mut tg: Vec<KvPageTable> = Vec::new();
    let mut next = [0u32; 3];
    for (i, p) in prompts.iter().enumerate() {
        te.push(kv_e.new_page_table());
        tg.push(kv_g.new_page_table());
        kv_e.allocate_tokens_page(&mut te[i], p.len()).unwrap();
        kv_g.allocate_tokens_page(&mut tg[i], p.len()).unwrap();
        let a = eager.execute(&StepBatch { kv: &kv_e, seqs: &[SeqStep { table: &te[i], tokens: p, sample }] }).unwrap();
        let b = graphed.execute(&StepBatch { kv: &kv_g, seqs: &[SeqStep { table: &tg[i], tokens: p, sample }] }).unwrap();
        assert_eq!(a.sampled, b.sampled, "prefill of sequence {i}");
        next[i] = a.sampled[0].unwrap() % vocab;
    }
    let issued = ops.take();
    for op in ["paged_prefill", "causal_conv1d", "gated_delta_prefill", "paged_kv_append"] {
        assert_eq!(count(&issued, op), 0, "single-request prefills replay the full stack: {issued:?}");
    }

    // Decode in lockstep: 3 sequences (bucket 4, one padding row), then 2, then 1.
    let plan: [&[usize]; 12] = [
        &[0, 1, 2], &[0, 1, 2], &[0, 1, 2], &[0, 1, 2], &[0, 1, 2], &[0, 1],
        &[0, 1], &[0, 1], &[0, 1], &[1], &[1], &[1],
    ];
    for (n, live) in plan.iter().enumerate() {
        ops.take();
        let a = step(&mut eager, &mut kv_e, &mut te, live, &next);
        let b = step(&mut graphed, &mut kv_g, &mut tg, live, &next);
        assert_eq!(a, b, "decode step {n} over sequences {live:?}");
        for (&i, &t) in live.iter().zip(&a) {
            next[i] = t;
        }
        let issued = ops.take();
        if n > 0 && live.len() == plan[n - 1].len() {
            // A bucket that is already recorded replays: no layer launches. What
            // the step still issues is outside the graph: the embedding, the plan
            // re-prepare, the post-processing and the draw.
            assert_eq!(count(&issued, "gated_delta_decode"), 0, "step {n} replayed, issued {issued:?}");
            assert_eq!(count(&issued, "embedding"), 1, "the embedding is launched every step, issued {issued:?}");
            // Replayed attention issues nothing; held-out attention runs once per
            // full-attention layer.
            let want = if eager_attention { n_full } else { 0 };
            assert_eq!(count(&issued, "paged_prefill"), want, "step {n} replayed, issued {issued:?}");
            assert_eq!(count(&issued, "paged_kv_append"), 0, "the KV append is replayed, issued {issued:?}");
            assert_eq!(count(&issued, "prepare_paged_prefill"), 1, "step {n} re-plans in place, issued {issued:?}");
        }
    }

    // The recurrent state both runners ended with must agree.
    let read = |runner: &ModelRunner<'_>, kv: &KvCacheManager, t: &KvPageTable| {
        runner.state_slabs(kv, t).map(|(p, n)| download(&ctx, &**ctx.default_stream(), p, n)).collect::<Vec<_>>()
    };
    let (se, sg) = (read(&eager, &kv_e, &te[1]), read(&graphed, &kv_g, &tg[1]));
    for (i, (x, y)) in se.iter().zip(&sg).enumerate() {
        assert_eq!(x, y, "state slab {i} after the decode steps");
    }

    // Switch to a larger prefill bucket and back to a warmed decode bucket.
    let long: Vec<u32> = (1..=40).map(|t| t % vocab).collect();
    te.push(kv_e.new_page_table());
    tg.push(kv_g.new_page_table());
    kv_e.allocate_tokens_page(&mut te[3], long.len()).unwrap();
    kv_g.allocate_tokens_page(&mut tg[3], long.len()).unwrap();
    let a = eager.execute(&StepBatch { kv: &kv_e, seqs: &[SeqStep { table: &te[3], tokens: &long, sample }] }).unwrap();
    let b = graphed.execute(&StepBatch { kv: &kv_g, seqs: &[SeqStep { table: &tg[3], tokens: &long, sample }] }).unwrap();
    assert_eq!(a.sampled, b.sampled, "long prefill");
    let live = [1usize, 2];
    let (a, b) = (step(&mut eager, &mut kv_e, &mut te, &live, &next), step(&mut graphed, &mut kv_g, &mut tg, &live, &next));
    assert_eq!(a, b, "decode after a longer prefill");

    // A step where not everyone draws greedily: one sequence advances its state
    // and draws nothing, another asks for logprobs. It still replays a graph (no
    // layer launches) and agrees with the eager runner.
    let plan = [(1usize, None), (2, Some(SamplingParams { logprobs: Some(3), ..SamplingParams::greedy() }))];
    ops.take();
    let a = step_with(&mut eager, &mut kv_e, &mut te, &plan, &next);
    let b = step_with(&mut graphed, &mut kv_g, &mut tg, &plan, &next);
    assert_eq!(count(&ops.take(), "gated_delta_decode"), 0, "the step replayed a graph");
    assert_eq!(a.sampled, b.sampled);
    assert!(a.sampled[0].is_none() && a.logprobs[0].is_none() && b.logprobs[0].is_none());
    let (la, lb) = (a.logprobs[1].as_ref().unwrap(), b.logprobs[1].as_ref().unwrap());
    let ids = |l: &velos_infer::runner::TokenLogprobs| l.top.iter().map(|t| t.0).collect::<Vec<_>>();
    assert_eq!(ids(la), ids(lb));
    assert!((la.logprob - lb.logprob).abs() < 1e-2, "{} vs {}", la.logprob, lb.logprob);

    // The small batches share the eight-token graph. A 255-row mixed batch
    // replays the 256-row graph and appends one short request for padding.
    for lengths in [&[1usize, 4][..], &[1, 2, 4][..], &[2, 2, 4][..], &[1, 254][..]] {
        let chunks: Vec<Vec<_>> = lengths.iter().map(|&n| (1..=n as u32).map(|t| t % vocab).collect()).collect();
        let run = |runner: &mut ModelRunner<'_>, kv: &mut KvCacheManager, tables: &mut [KvPageTable]| {
            for (table, chunk) in tables.iter_mut().zip(&chunks) {
                kv.allocate_tokens_page(table, chunk.len()).unwrap();
            }
            let seqs = tables.iter().zip(&chunks)
                .map(|(table, tokens)| SeqStep { table, tokens, sample })
                .collect::<Vec<_>>();
            runner.execute(&StepBatch { kv, seqs: &seqs }).unwrap()
        };
        let a = run(&mut eager, &mut kv_e, &mut te);
        let b = run(&mut graphed, &mut kv_g, &mut tg);
        assert_eq!(a.sampled, b.sampled, "mixed batch {lengths:?}");
        let issued = ops.take();
        assert_eq!(count(&issued, "paged_prefill"), n_full, "mixed attention runs outside the graph");
        assert!(issued.contains(&"causal_conv1d"), "the ragged convolution runs outside the graph");
        assert!(issued.contains(&"gated_delta_prefill"), "the ragged scan runs outside the graph");
        assert_eq!(count(&issued, "paged_kv_append"), 0, "the token-wise segments replay");
    }

    // Drawing at a temperature needs operands the greedy draw does not (probabilities
    // over the whole vocabulary): sized at the step, so the arena always holds them.
    let hot = SamplingParams { temperature: 0.8, top_k: 0, top_p: 0.9, rng: Some(SequenceRng { seed: 7, output_index: 0 }), logprobs: None };
    let out = step_with(&mut graphed, &mut kv_g, &mut tg, &[(1, Some(hot)), (2, Some(SamplingParams::greedy()))], &next);
    assert!(out.sampled.iter().all(|t| t.is_some_and(|t| (t as usize) < c.vocab_size)), "{:?}", out.sampled);
}

/// A single-request prefill graph updates its ragged plan as query and context
/// lengths change, then leaves the same KV and recurrent state as eager decode.
#[test]
fn graph_prefill_matches_eager_with_changing_query_and_context() {
    let _ = tracing_subscriber::fmt().with_test_writer().with_env_filter("warn,velos_infer=info").try_init();
    velos_infer::register();
    let Ok(backend) = Registry::global().select_best() else { return };
    let Some(device) = backend.devices().unwrap().first().copied() else { return };
    if device.kind != hal_api::device::DeviceKind::Cuda {
        eprintln!("FA3 prefill needs CUDA; skipping");
        return;
    }
    let ctx = backend.open(device).unwrap();
    if ctx.properties().arch != "sm90" {
        eprintln!("FA3 prefill needs sm90; skipping");
        return;
    }
    if !ctx.capabilities().features.graph_capture || ctx.virtual_memory().is_none() {
        eprintln!("backend cannot record graphs; skipping");
        return;
    }
    for group in [OpGroup::Norm, OpGroup::Matmul, OpGroup::Quant, OpGroup::Attention, OpGroup::Position, OpGroup::Transform, OpGroup::LinearAttention, OpGroup::Elementwise, OpGroup::Moe] {
        if !ctx.capabilities().op_groups.contains(&group) {
            eprintln!("backend missing {group:?}; skipping");
            return;
        }
    }
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen3.5-tiny-bf16/config.json");
    let family = family_from_file(&path).unwrap();
    let vocab = family.config().vocab_size as u32;
    assert_eq!(vocab, 64);
    let spec = ParallelSpec::single();
    let at = Placement { spec, tp_rank: 0, ep_rank: 0 };
    let layout = family.get_weights_meta(&at).unwrap();
    let mut weights = WeightSlab::allocate_for_weights(ctx.clone(), &layout).unwrap();
    store_random(&layout, &mut weights, 0x5eed).unwrap();
    weights.finish_loading();

    let eager_model = family.build_model(&weights, at).unwrap();
    let graph_model = family.build_model(&weights, at).unwrap();
    let mut kv_e = cache_manager(&ctx, &eager_model, 64);
    let mut kv_g = cache_manager(&ctx, &graph_model, 64);
    let limits = StepLimits { max_tokens: 256, max_seqs: 2, max_context: 1024 };
    let mut eager =
        ModelRunner::new(ctx.clone(), eager_model, &mut kv_e, RunnerConfig { groups: Groups::default(), limits, strategies: StrategyConfig::for_mode(ExecutionMode::Eager, limits) }).unwrap();
    let mut graphed =
        ModelRunner::new(ctx.clone(), graph_model, &mut kv_g, RunnerConfig { groups: Groups::default(), limits, strategies: StrategyConfig::for_mode(ExecutionMode::Graph, limits) }).unwrap();
    let ops = Arc::new(Ops::default());
    let _hook = graphed.add_post_hook(ops.clone());
    let mut te = vec![kv_e.new_page_table()];
    let mut tg = vec![kv_g.new_page_table()];
    let sample = Some(SamplingParams { logprobs: Some(3), ..SamplingParams::greedy() });
    let mut next = [0u32; 1];
    let mut context = 0usize;

    // All three use the 256-token key: 257 captured rows and a second padding
    // request whose query length shrinks from 128 to 2 to 1 while KV grows.
    for q in [129usize, 255, 256] {
        kv_e.allocate_tokens_page(&mut te[0], q).unwrap();
        kv_g.allocate_tokens_page(&mut tg[0], q).unwrap();
        let tokens: Vec<u32> = (0..q).map(|i| (context + i + 1) as u32 % vocab).collect();
        ops.take();
        let a = eager.execute(&StepBatch { kv: &kv_e, seqs: &[SeqStep { table: &te[0], tokens: &tokens, sample }] }).unwrap();
        let b = graphed.execute(&StepBatch { kv: &kv_g, seqs: &[SeqStep { table: &tg[0], tokens: &tokens, sample }] }).unwrap();
        assert_eq!(a.sampled, b.sampled, "prefill q={q}, context={context}");
        let (la, lb) = (a.logprobs[0].as_ref().unwrap(), b.logprobs[0].as_ref().unwrap());
        assert!((la.logprob - lb.logprob).abs() < 1e-2, "prefill q={q}: {} vs {}", la.logprob, lb.logprob);
        let issued = ops.take();
        assert_eq!(count(&issued, "paged_prefill"), 0, "prefill q={q} replayed, issued {issued:?}");
        assert_eq!(count(&issued, "prepare_paged_prefill"), 1, "prefill q={q} re-plans in place, issued {issued:?}");
        next[0] = a.sampled[0].unwrap();
        context += q;
    }
    assert_eq!(context, 640);
    assert_eq!(te[0].tokens(), context);
    assert_eq!(tg[0].tokens(), context);

    let live = [0usize];
    let a = step(&mut eager, &mut kv_e, &mut te, &live, &next);
    let b = step(&mut graphed, &mut kv_g, &mut tg, &live, &next);
    assert_eq!(a, b, "decode after changing prefill query and context lengths");
    let issued = ops.take();
    assert_eq!(count(&issued, "paged_prefill"), 0, "decode replayed, issued {issued:?}");
    assert_eq!(count(&issued, "prepare_paged_prefill"), 1, "decode re-plans in place, issued {issued:?}");
}

/// Steady-state decode latency, eager against graphs, for a batch of 4. Not a
/// correctness test: run it with `--ignored --nocapture` on a GPU.
#[test]
#[ignore = "timing only"]
fn decode_step_latency() {
    use std::time::Instant;
    velos_infer::register();
    let Ok(backend) = Registry::global().select_best() else { return };
    let Some(device) = backend.devices().unwrap().first().copied() else { return };
    let ctx = backend.open(device).unwrap();
    if !ctx.capabilities().features.graph_capture {
        return;
    }
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen3.5-tiny-bf16/config.json");
    let family = family_from_file(&path).unwrap();
    let spec = ParallelSpec::single();
    let at = Placement { spec, tp_rank: 0, ep_rank: 0 };
    let layout = family.get_weights_meta(&at).unwrap();
    let mut weights = WeightSlab::allocate_for_weights(ctx.clone(), &layout).unwrap();
    store_random(&layout, &mut weights, 0x5eed).unwrap();
    weights.finish_loading();

    let mut results = Vec::new();
    // Graphs second, so any one-off cost (library init, JIT) lands on eager.
    for graphs in [false, true, false, true] {
        let model = family.build_model(&weights, at).unwrap();
        let mut kv = cache_manager(&ctx, &model, 64);
        let mode = if graphs { ExecutionMode::Graph } else { ExecutionMode::Eager };
        let mut runner =
            ModelRunner::new(ctx.clone(), model, &mut kv, RunnerConfig { groups: Groups::default(), limits: LIMITS, strategies: StrategyConfig::for_mode(mode, LIMITS) }).unwrap();
        let sample = Some(SamplingParams::greedy());
        let mut tables: Vec<KvPageTable> = (0..4).map(|_| kv.new_page_table()).collect();
        for (i, t) in tables.iter_mut().enumerate() {
            kv.allocate_tokens_page(t, 8 + i).unwrap();
            let prompt: Vec<u32> = (1..=(8 + i) as u32).collect();
            runner.execute(&StepBatch { kv: &kv, seqs: &[SeqStep { table: t, tokens: &prompt, sample }] }).unwrap();
        }
        let mut next = [3u32; 4];
        let live = [0usize, 1, 2, 3];
        for _ in 0..20 {
            let out = step(&mut runner, &mut kv, &mut tables, &live, &next);
            next.copy_from_slice(&out);
        }
        let start = Instant::now();
        let steps = 200;
        for _ in 0..steps {
            let out = step(&mut runner, &mut kv, &mut tables, &live, &next);
            next.copy_from_slice(&out);
        }
        let per = start.elapsed() / steps;
        eprintln!("[latency] graphs={graphs}: {per:?} per decode step (batch 4)");
        results.push((graphs, per));
    }
    let _ = results;
}
