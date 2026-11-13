//! Execution-path regressions using real model/cache state and a recording proposer.
mod common;

use std::{path::Path, sync::{Arc, Mutex}};
use hal_api::{DType, Registry};
use velos_infer::{
    engine::native_runtime,
    models::family_from_file,
    nn::ParallelSpec,
    runner::{ModelRunner, NativeProposalInput, NativeProposer, RunnerConfig, SamplingParams, SeqStep, StepBatch},
    scheduler::{cache::AllocateOutcome, types::{CacheNamespace, InterfaceResult, PendingTokens, RequestId, TokenContext},
        worker::{DecodeMode, ExecutionBatch, RequestVersion, SampleRequest, ScheduledDraft, WorkItem}},
    weight_daemon::WeightSlab,
    weights::{store_random, components::Placement},
};

#[derive(Debug, PartialEq)]
struct ProposalCall {
    query_start: usize,
    rows: usize,
    history: usize,
    budget: usize,
}

struct Recorder(Arc<Mutex<Vec<ProposalCall>>>);
impl NativeProposer for Recorder {
    fn max_draft_tokens(&self) -> usize { 2 }
    fn requires_prompt_replay(&self) -> bool { true }
    fn propose(&mut self, input: NativeProposalInput<'_>) -> InterfaceResult<Vec<u32>> {
        self.0.lock().unwrap().push(ProposalCall { query_start: input.query_start,
            rows: input.committed_rows.len(), history: input.history.len(), budget: input.max_tokens });
        Ok(Vec::new())
    }
    fn release(&mut self, _: RequestId) {}
}

#[test]
fn terminal_steps_skip_proposer_but_zero_budget_prefill_reconciles() {
    velos_infer::register();
    let backend = Registry::global().select_best().unwrap();
    let ctx = backend.open(backend.devices().unwrap()[0]).unwrap();
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen3.5-tiny-bf16/config.json");
    let family = family_from_file(&path).unwrap();
    let config = family.config();
    let spec = ParallelSpec::single();
    let layout = family.get_weights_meta(&Placement { spec, tp_rank: 0, ep_rank: 0 }).unwrap();
    let mut weights = WeightSlab::allocate_for_weights(ctx.clone(), &layout).unwrap();
    store_random(&layout, &mut weights, 0x5eed).unwrap();
    weights.finish_loading();
    let lin = common::linear_config(&path, &config.decoder);
    let runner_config = RunnerConfig { spec, act: DType::Bf16, comm: None };
    let calls = Arc::new(Mutex::new(Vec::new()));
    let manager = common::cache_manager(&ctx, config, lin, spec, 8);
    let limits = manager.pools().iter().map(|p| p.capacity()).collect();
    let runner = ModelRunner::new(ctx.clone(), family.build_model(&weights).unwrap(), config,
        &manager, runner_config.clone()).unwrap();
    let (mut cache, mut worker) = native_runtime(runner, manager, limits, Some(Box::new(Recorder(calls.clone()))));
    let ns = CacheNamespace("terminal".into());
    let context = |tokens| TokenContext { namespace: &ns, prompt_len: 4, token_ids: tokens };
    let params = Arc::new(velos_infer::scheduler::types::SamplingParams { temperature: 0.0,
        top_p: 1.0, seed: 0, stop_token_ids: Arc::from([]), logprobs: Some(3) });
    let sample = |remaining, params| Some(SampleRequest { params, output_index: 0,
        remaining_output_tokens: remaining, mode: DecodeMode::Normal });
    let prompt = [1, 2, 3, 4];

    for (start, end, remaining) in [(0, 2, None), (2, 4, Some(4))] {
        assert_eq!(cache.allocate(RequestId(1), None, end).unwrap(), AllocateOutcome::Ready);
        let batch = ExecutionBatch { items: vec![WorkItem { request_id: RequestId(1),
            version: RequestVersion::default(), scheduled_draft: None, next_draft_budget: 0,
            context: context(&prompt), pending_inputs: PendingTokens::NONE, token_range: start..end,
            sample: remaining.and_then(|n| sample(n, params.clone())) }] };
        let view = cache.prepare(&batch).unwrap();
        let flight = worker.launch(&batch, &view).unwrap();
        let report = worker.wait(flight).unwrap();
        assert_eq!(report.results[0].accepted_tokens.len(), usize::from(remaining.is_some()));
        cache.cache_computed(RequestId(1), context(&prompt), end).unwrap();
        assert_eq!(calls.lock().unwrap().len(), usize::from(start > 0), "wait must not prepare drafts");
        worker.prepare_drafts().unwrap();
    }
    assert_eq!(*calls.lock().unwrap(), [
        ProposalCall { query_start: 0, rows: 2, history: 4, budget: 0 },
        ProposalCall { query_start: 2, rows: 2, history: 5, budget: 0 },
    ]);
    cache.release(RequestId(1)).unwrap();
    worker.release(RequestId(1));

    // Obtain the actual first token rather than relying on random fixture output.
    let mut oracle_cache = common::cache_manager(&ctx, config, lin, spec, 8);
    let mut table = oracle_cache.new_page_table();
    oracle_cache.allocate_tokens_page(&mut table, prompt.len()).unwrap();
    let mut oracle = ModelRunner::new(ctx.clone(), family.build_model(&weights).unwrap(), config,
        &oracle_cache, runner_config).unwrap().with_target_rows();
    let expected = oracle.execute(&StepBatch { seqs: &[SeqStep { table: &table, query_start: 0,
        tokens: &prompt, sample: Some(SamplingParams { logprobs: Some(3), ..SamplingParams::greedy() }) }] }).unwrap();
    let token = expected.sampled[0].unwrap();
    for (remaining, stops) in [(1, vec![]), (4, vec![token])] {
        assert_eq!(cache.allocate(RequestId(2), None, 4).unwrap(), AllocateOutcome::Ready);
        let mut terminal_params = (*params).clone();
        terminal_params.stop_token_ids = stops.into();
        let batch = ExecutionBatch { items: vec![WorkItem { request_id: RequestId(2),
            version: RequestVersion::default(), scheduled_draft: None, next_draft_budget: 2,
            context: context(&prompt), pending_inputs: PendingTokens::NONE, token_range: 0..4,
            sample: sample(remaining, Arc::new(terminal_params)) }] };
        let view = cache.prepare(&batch).unwrap();
        let flight = worker.launch(&batch, &view).unwrap();
        let report = worker.wait(flight).unwrap();
        assert_eq!(report.results[0].accepted_tokens, [token]);
        assert_eq!(report.results[0].logprobs[0].top, expected.logprobs[0].as_ref().unwrap().top);
        assert_eq!(calls.lock().unwrap().len(), 2, "terminal step must not call the proposer");
        worker.prepare_drafts().unwrap();
        assert!(worker.take_draft_token_ids().is_empty());
        cache.release(RequestId(2)).unwrap();
        worker.release(RequestId(2));
    }
    oracle_cache.release_tokens_page(&mut table);
}

struct FixedDraft(u32);
impl NativeProposer for FixedDraft {
    fn max_draft_tokens(&self) -> usize { 1 }
    fn requires_all_target_logits(&self) -> bool { false }
    fn propose(&mut self, input: NativeProposalInput<'_>) -> InterfaceResult<Vec<u32>> {
        Ok(if input.max_tokens > 0 { vec![self.0] } else { Vec::new() })
    }
    fn release(&mut self, _: RequestId) {}
}

#[test]
fn mixed_normal_and_rejected_verification_preserve_sample_and_snapshot_mapping() {
    velos_infer::register();
    let backend = Registry::global().select_best().unwrap();
    let ctx = backend.open(backend.devices().unwrap()[0]).unwrap();
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen3.5-tiny-bf16/config.json");
    let family = family_from_file(&path).unwrap();
    let config = family.config();
    let spec = ParallelSpec::single();
    let layout = family.get_weights_meta(&Placement { spec, tp_rank: 0, ep_rank: 0 }).unwrap();
    let mut weights = WeightSlab::allocate_for_weights(ctx.clone(), &layout).unwrap();
    store_random(&layout, &mut weights, 0x5eed).unwrap();
    weights.finish_loading();
    let lin = common::linear_config(&path, &config.decoder);
    let runner_config = RunnerConfig { spec, act: DType::Bf16, comm: None };
    let mut oracle_cache = common::cache_manager(&ctx, config, lin, spec, 8);
    let mut oracle = ModelRunner::new(ctx.clone(), family.build_model(&weights).unwrap(), config,
        &oracle_cache, runner_config.clone()).unwrap().with_target_rows();
    let mut a = oracle_cache.new_page_table();
    let mut b = oracle_cache.new_page_table();
    let prompt = [1, 2, 3, 4];
    let other_prompt = [4, 3, 2, 1];
    let sample = Some(SamplingParams { logprobs: Some(3), ..SamplingParams::greedy() });
    oracle_cache.allocate_tokens_page(&mut a, 4).unwrap();
    let first = oracle.execute(&StepBatch { seqs: &[SeqStep {
        table: &a, query_start: 0, tokens: &prompt, sample }] }).unwrap();
    let first_token = first.sampled[0].unwrap();
    oracle_cache.allocate_tokens_page(&mut a, 1).unwrap();
    let next = oracle.execute(&StepBatch { seqs: &[SeqStep {
        table: &a, query_start: 4, tokens: &[first_token], sample }] }).unwrap();
    oracle_cache.allocate_tokens_page(&mut b, 4).unwrap();
    let other = oracle.execute(&StepBatch { seqs: &[SeqStep {
        table: &b, query_start: 0, tokens: &other_prompt, sample }] }).unwrap();
    let wrong = (next.sampled[0].unwrap() + 1) % config.vocab_size as u32;
    assert_ne!(wrong, next.sampled[0].unwrap());

    let manager = common::cache_manager(&ctx, config, lin, spec, 8);
    let limits = manager.pools().iter().map(|p| p.capacity()).collect();
    let runner = ModelRunner::new(ctx.clone(), family.build_model(&weights).unwrap(), config,
        &manager, runner_config).unwrap();
    let (mut cache, mut worker) = native_runtime(runner, manager, limits, Some(Box::new(FixedDraft(wrong))));
    let ns = CacheNamespace("mixed".into());
    let context = |tokens| TokenContext { namespace: &ns, prompt_len: 4, token_ids: tokens };
    let params = Arc::new(velos_infer::scheduler::types::SamplingParams { temperature: 0.0,
        top_p: 1.0, seed: 0, stop_token_ids: Arc::from([]), logprobs: Some(3) });
    let history = [prompt.as_slice(), &[first_token]].concat();
    for normal_first in [false, true, false] {
        assert_eq!(cache.allocate(RequestId(1), None, 4).unwrap(), AllocateOutcome::Ready);
        let batch = ExecutionBatch { items: vec![WorkItem { request_id: RequestId(1),
            version: RequestVersion::default(), scheduled_draft: None, next_draft_budget: 1,
            context: context(&prompt), pending_inputs: PendingTokens::NONE, token_range: 0..4,
            sample: Some(SampleRequest { params: params.clone(), output_index: 0,
                remaining_output_tokens: 4, mode: DecodeMode::Normal }) }] };
        let view = cache.prepare(&batch).unwrap();
        let flight = worker.launch(&batch, &view).unwrap();
        let report = worker.wait(flight).unwrap();
        assert_eq!(report.results[0].accepted_tokens, [first_token]);
        cache.cache_computed(RequestId(1), context(&prompt), 4).unwrap();
        assert!(worker.take_draft_token_ids().is_empty(), "drafts are post-commit work");
        worker.prepare_drafts().unwrap();
        let proposals = worker.take_draft_token_ids();
        assert_eq!(proposals.len(), 1);
        let proposal = &proposals[0];
        assert_eq!(proposal.token_ids, [wrong]);
        let mut items = vec![WorkItem { request_id: RequestId(1), version: proposal.version,
            scheduled_draft: Some(ScheduledDraft { proposal_id: proposal.proposal_id, token_ids: &proposal.token_ids }),
            next_draft_budget: 0, context: context(&history), pending_inputs: PendingTokens::NONE,
            token_range: 4..5, sample: Some(SampleRequest { params: params.clone(), output_index: 1,
                remaining_output_tokens: 3, mode: DecodeMode::Speculative { max_draft_tokens: 1 } }) },
            WorkItem { request_id: RequestId(2), version: RequestVersion::default(), scheduled_draft: None,
                next_draft_budget: 0, context: context(&other_prompt), pending_inputs: PendingTokens::NONE,
                token_range: 0..4, sample: Some(SampleRequest { params: params.clone(), output_index: 0,
                    remaining_output_tokens: 1, mode: DecodeMode::Normal }) }];
        if normal_first { items.reverse(); }
        for item in &items {
            assert_eq!(cache.allocate(item.request_id, None, item.reserved_end()).unwrap(), AllocateOutcome::Ready);
        }
        let batch = ExecutionBatch { items };
        let view = cache.prepare(&batch).unwrap();
        let flight = worker.launch(&batch, &view).unwrap();
        let report = worker.wait(flight).unwrap();
        assert_eq!(report.results.len(), 2);
        for (item, result) in batch.items.iter().zip(&report.results) {
            let expected = if item.request_id == RequestId(1) { &next } else { &other };
            assert_eq!(result.request_id, item.request_id);
            assert_eq!(result.accepted_tokens, [expected.sampled[0].unwrap()]);
            assert_eq!(result.verified_tokens, if item.request_id == RequestId(1) { 2 } else { 4 });
            let expected_lp = expected.logprobs[0].as_ref().unwrap();
            assert_eq!(result.logprobs.len(), 1);
            let actual = &result.logprobs[0];
            // Normal and speculative logprobs intentionally retain different subtraction precision.
            assert!((actual.logprob - expected_lp.logprob).abs() < 1e-5);
            assert_eq!(actual.top.len(), expected_lp.top.len());
            for ((token, p), (expected_token, expected_p)) in actual.top.iter().zip(&expected_lp.top) {
                assert_eq!(token, expected_token);
                assert!((p - expected_p).abs() < 1e-5);
            }
        }
        assert!(worker.take_draft_token_ids().is_empty());
        for id in [RequestId(1), RequestId(2)] { cache.release(id).unwrap(); worker.release(id); }
    }
    oracle_cache.release_tokens_page(&mut a);
    oracle_cache.release_tokens_page(&mut b);
}

#[test]
fn selective_logits_preserve_hidden_sampling_and_flat_row_indices() {
    velos_infer::register();
    let backend = Registry::global().select_best().unwrap();
    let ctx = backend.open(backend.devices().unwrap()[0]).unwrap();
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen3.5-tiny-bf16/config.json");
    let family = family_from_file(&path).unwrap();
    let config = family.config();
    let spec = ParallelSpec::single();
    let layout = family.get_weights_meta(&Placement { spec, tp_rank: 0, ep_rank: 0 }).unwrap();
    let mut weights = WeightSlab::allocate_for_weights(ctx.clone(), &layout).unwrap();
    store_random(&layout, &mut weights, 0x5eed).unwrap();
    weights.finish_loading();
    let lin = common::linear_config(&path, &config.decoder);
    let mut cache = common::cache_manager(&ctx, config, lin, spec, 8);
    let mut a = cache.new_page_table();
    let mut b = cache.new_page_table();
    cache.allocate_tokens_page(&mut a, 4).unwrap();
    cache.allocate_tokens_page(&mut b, 2).unwrap();
    let mut runner = ModelRunner::new(ctx, family.build_model(&weights).unwrap(), config, &cache,
        RunnerConfig { spec, act: DType::Bf16, comm: None }).unwrap().with_target_rows();
    for sampling in [false, true] {
        let seqs = [SeqStep { table: &a, query_start: 0, tokens: &[1, 2, 3, 4],
            sample: sampling.then(|| SamplingParams { logprobs: Some(3), ..SamplingParams::greedy() }) },
            SeqStep { table: &b, query_start: 0, tokens: &[4, 3], sample: None }];
        let batch = StepBatch { seqs: &seqs };
        let full = runner.execute(&batch).unwrap();
        for selected in [&[][..], &[5, 1, 5][..], &[0, 1, 2, 3, 4, 5][..]] {
            let out = runner.execute_with_target_logits(&batch, selected).unwrap();
            assert_eq!(out.sampled, full.sampled);
            assert_eq!(out.logprobs, full.logprobs);
            assert_eq!(out.rows.len(), 6);
            for (i, (row, expected)) in out.rows.iter().zip(&full.rows).enumerate() {
                assert_eq!(row.hidden, expected.hidden);
                if selected.contains(&i) || (sampling && i == 3) { assert_eq!(row.logits, expected.logits); }
                else { assert!(row.logits.is_empty()); }
            }
        }
        assert!(runner.execute_with_target_logits(&batch, &[6]).is_err());
        assert_eq!(runner.execute(&batch).unwrap().rows, full.rows);
    }
    cache.release_tokens_page(&mut a);
    cache.release_tokens_page(&mut b);
}
