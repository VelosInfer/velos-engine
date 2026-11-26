//! The activation arena is sized once, from the step limits. Whatever step stays
//! within them must fit, in eager mode and under decode graphs, and a step beyond
//! them is refused, never run.

mod common;

use std::path::Path;

use hal_api::Registry;
use hal_api::device::OpGroup;
use hal_api::dtype::DType;

use common::{Rng, cache_manager, linear_config};
use velos_infer::kv_cache::KvPageTable;
use velos_infer::models::family_from_file;
use velos_infer::nn::ParallelSpec;
use velos_infer::runner::{GraphConfig, KvBinding, ModelRunner, RunnerConfig, SamplingParams, SeqStep, StepBatch, StepLimits};
use velos_infer::weight_daemon::WeightSlab;
use velos_infer::weights::components::Placement;
use velos_infer::weights::store_random;

const LIMITS: StepLimits = StepLimits { max_tokens: 40, max_seqs: 4, max_context: 96 };

/// One sequence of the random schedule.
struct Seq {
    table: KvPageTable,
    ids: Vec<u32>,
}

fn run(graphs: bool) {
    velos_infer::register();
    let Ok(backend) = Registry::global().select_best() else { return };
    let Some(device) = backend.devices().unwrap().first().copied() else { return };
    let ctx = backend.open(device).unwrap();
    if ctx.virtual_memory().is_none() || (graphs && !ctx.capabilities().features.graph_capture) {
        return;
    }
    for group in [OpGroup::Norm, OpGroup::Matmul, OpGroup::Quant, OpGroup::Attention, OpGroup::Position, OpGroup::Transform, OpGroup::LinearAttention, OpGroup::Elementwise, OpGroup::Moe, OpGroup::Sampling] {
        if !ctx.capabilities().op_groups.contains(&group) {
            return;
        }
    }
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen3.5-tiny-bf16/config.json");
    let family = family_from_file(&path).unwrap();
    let c = family.config();
    let spec = ParallelSpec::single();
    let lin = linear_config(&path, &c.decoder);
    let at = Placement { spec, tp_rank: 0, ep_rank: 0 };
    let layout = family.get_weights_meta(&at).unwrap();
    let mut weights = WeightSlab::allocate_for_weights(ctx.clone(), &layout).unwrap();
    store_random(&layout, &mut weights, 0x5eed).unwrap();
    weights.finish_loading();

    let mut kv = cache_manager(&ctx, c, lin, spec, 64);
    let binding = KvBinding::new(c, &kv, spec, DType::Bf16, device);
    let mut pad = kv.new_page_table();
    kv.allocate_tokens_page(&mut pad, 1).unwrap();
    let graph = graphs.then(|| GraphConfig {
        buckets: GraphConfig::buckets_up_to(LIMITS.max_seqs),
        max_context: LIMITS.max_context,
        padding_page: pad.pages(binding.append_pool())[0],
        eager_attention: false,
    });
    let mut runner =
        ModelRunner::new(ctx.clone(), family.build_model(&weights).unwrap(), c, &kv, RunnerConfig { spec, act: DType::Bf16, comm: None, limits: LIMITS, graph }).unwrap();
    runner.warm_graphs();
    let arena = runner.arena_bytes();
    assert!(arena > 0);

    // A step beyond the limits is refused before it launches anything.
    let mut table = kv.new_page_table();
    kv.allocate_tokens_page(&mut table, LIMITS.max_tokens + 1).unwrap();
    let ids = vec![1u32; LIMITS.max_tokens + 1];
    let greedy = Some(SamplingParams::greedy());
    let too_many_tokens = [SeqStep { table: &table, tokens: &ids, sample: greedy }];
    assert!(runner.execute(&StepBatch { seqs: &too_many_tokens }).is_err(), "more tokens than max_tokens");
    let mut long = kv.new_page_table();
    kv.allocate_tokens_page(&mut long, LIMITS.max_context + 1).unwrap();
    let too_long = [SeqStep { table: &long, tokens: &ids[..1], sample: greedy }];
    assert!(runner.execute(&StepBatch { seqs: &too_long }).is_err(), "a context beyond max_context");
    let few: Vec<KvPageTable> = (0..LIMITS.max_seqs + 1)
        .map(|_| {
            let mut t = kv.new_page_table();
            kv.allocate_tokens_page(&mut t, 1).unwrap();
            t
        })
        .collect();
    let too_many_seqs: Vec<SeqStep<'_>> = few.iter().map(|t| SeqStep { table: t, tokens: &ids[..1], sample: greedy }).collect();
    assert!(runner.execute(&StepBatch { seqs: &too_many_seqs }).is_err(), "more sequences than max_seqs");

    // Random steps within the limits: prefill chunks, decodes, and mixes of them,
    // every row sampling or not, some asking for logprobs.
    let mut rng = Rng::new(0xa11);
    let pick = |rng: &mut Rng, n: usize| ((rng.uniform(0.0, 1.0) * n as f32) as usize).min(n - 1);
    let mut live: Vec<Seq> = Vec::new();
    let vocab = c.vocab_size as u32;
    for step in 0..120 {
        while live.len() < LIMITS.max_seqs && (live.is_empty() || rng.uniform(0.0, 1.0) < 0.3) {
            live.push(Seq { table: kv.new_page_table(), ids: Vec::new() });
        }
        // Which sequences take part, and how many new tokens each.
        let mut budget = LIMITS.max_tokens;
        let mut plan: Vec<(usize, usize)> = Vec::new();
        for (i, s) in live.iter().enumerate() {
            let held = s.ids.len();
            let room = LIMITS.max_context - held;
            if room == 0 || budget == 0 || (!plan.is_empty() && rng.uniform(0.0, 1.0) < 0.25) {
                continue;
            }
            let want = if held == 0 { 1 + pick(&mut rng, 24) } else if rng.uniform(0.0, 1.0) < 0.75 { 1 } else { 1 + pick(&mut rng, 6) };
            let new = want.min(room).min(budget);
            budget -= new;
            plan.push((i, new));
        }
        if plan.is_empty() {
            live.retain(|s| s.ids.len() < LIMITS.max_context);
            continue;
        }
        for &(i, new) in &plan {
            let s = &mut live[i];
            kv.allocate_tokens_page(&mut s.table, new).unwrap();
            s.ids.extend((0..new).map(|k| ((step * 7 + i * 3 + k) as u32 + 1) % vocab));
        }
        let samples: Vec<Option<SamplingParams>> = plan
            .iter()
            .map(|_| match pick(&mut rng, 4) {
                0 => None,
                1 => Some(SamplingParams { logprobs: Some(2), ..SamplingParams::greedy() }),
                2 => Some(SamplingParams { temperature: 0.8, top_p: 0.9, rng: Some(velos_infer::runner::SequenceRng { seed: step as u64, output_index: 0 }), ..SamplingParams::greedy() }),
                _ => greedy,
            })
            .collect();
        let seqs: Vec<SeqStep<'_>> = plan
            .iter()
            .zip(&samples)
            .map(|(&(i, new), &sample)| SeqStep { table: &live[i].table, tokens: &live[i].ids[live[i].ids.len() - new..], sample })
            .collect();
        let out = runner.execute(&StepBatch { seqs: &seqs }).unwrap();
        for (sample, token) in samples.iter().zip(&out.sampled) {
            assert_eq!(sample.is_some(), token.is_some());
        }
        // Retire the sequences that reached their limit.
        let mut i = 0;
        while i < live.len() {
            if live[i].ids.len() >= LIMITS.max_context {
                let mut gone = live.swap_remove(i);
                kv.release_tokens_page(&mut gone.table);
            } else {
                i += 1;
            }
        }
    }
    assert_eq!(runner.arena_bytes(), arena, "the arena is never regrown");
}

#[test]
fn eager_steps_within_the_limits_fit_the_arena() {
    run(false);
}

#[test]
fn graph_steps_within_the_limits_fit_the_arena() {
    run(true);
}
