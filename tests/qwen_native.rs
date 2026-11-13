//! Full native scheduler/runner/MTP test; explicitly opt in to checkpoint loading.
mod common;
use std::{path::PathBuf, sync::{Arc, mpsc}, time::{Duration, Instant}, collections::HashMap};
use hal_api::{Registry, DType};
use velos_infer::{models::family_from_file, nn::ParallelSpec, weight_daemon::WeightSlab,
    weights::{Checkpoint, store_random, components::Placement},
    runner::{ModelRunner, RunnerConfig, QwenMtpProposer, SeqStep, StepBatch},
    engine::native_runtime,
    scheduler::{SchedulerCore, SchedulerConfig, FcfsPolicy, SchedulerCommand, SchedulerEvent, FinishReason,
        types::{SamplingParams, RequestId, GenerationRequest, PromptInput, CacheNamespace}, policy::Budget}};

fn request(id: u64, prompt: Vec<u32>, length: usize, stop: Vec<u32>) -> SchedulerCommand {
    SchedulerCommand::Submit(GenerationRequest {
        request_id: RequestId(id), namespace: CacheNamespace("native-qwen".into()),
        prompt: PromptInput::Ready(prompt), max_new_tokens: length,
        sampling: Arc::new(SamplingParams { temperature: 0.0, top_p: 1.0, seed: 0,
            stop_token_ids: stop.into(), logprobs: Some(3) }),
    })
}

fn top_two(values: &[f32]) -> Vec<(usize, f32)> {
    let mut ids: Vec<_> = values.iter().copied().enumerate().collect();
    ids.select_nth_unstable_by(1, |a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    ids.truncate(2);
    ids.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    ids
}

fn difference(a: &[f32], b: &[f32]) -> serde_json::Value {
    assert_eq!(a.len(), b.len());
    assert!(a.iter().chain(b).all(|x| x.is_finite()));
    let max = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0_f32, f32::max);
    let rms = (a.iter().zip(b).map(|(x, y)| (*x as f64 - *y as f64).powi(2))
        .sum::<f64>() / a.len() as f64).sqrt();
    serde_json::json!({"exact":a == b,"max_abs":max,"rms":rms})
}

// Teacher forcing separates execution-shape differences from MTP proposals,
// acceptance decisions, rollback, and changes in the generated history.
fn parity(runner: &mut ModelRunner<'_>, manager: &mut velos_infer::kv_cache::KvCacheManager,
    prompt: &[u32], rank: usize, case_id: &str, count: usize) {
    let trace_positions = if std::env::var_os("VELOS_NATIVE_TRACE").is_some() { 12 } else { 0 };
    let mut serial = manager.new_page_table();
    manager.allocate_tokens_page(&mut serial, prompt.len()).unwrap();
    let prefill = runner.execute(&StepBatch { seqs: &[SeqStep {
        table: &serial, query_start: 0, tokens: prompt, sample: None,
    }] }).unwrap();
    let mut next = top_two(&prefill.rows.last().unwrap().logits)[0].0 as u32;
    let mut tokens = Vec::new();
    let mut expected = Vec::new();
    let mut expected_trace = Vec::new();
    for i in 0..count {
        tokens.push(next);
        manager.allocate_tokens_page(&mut serial, 1).unwrap();
        if i < trace_positions { velos_infer::nn::diagnostics::begin(); }
        let row = runner.execute(&StepBatch { seqs: &[SeqStep {
            table: &serial, query_start: prompt.len() + i, tokens: &[next], sample: None,
        }] }).unwrap().rows.remove(0);
        if i < trace_positions { expected_trace.push(velos_infer::nn::diagnostics::take()); }
        next = top_two(&row.logits)[0].0 as u32;
        expected.push(row);
    }
    let expected_state = runner.snapshot_state(&serial).unwrap().read_bytes().unwrap();
    manager.release_tokens_page(&mut serial);
    for chunk in 1..=5 {
        let mut table = manager.new_page_table();
        manager.allocate_tokens_page(&mut table, prompt.len()).unwrap();
        let actual = runner.execute(&StepBatch { seqs: &[SeqStep {
            table: &table, query_start: 0, tokens: prompt, sample: None,
        }] }).unwrap();
        assert_eq!(actual.rows, prefill.rows, "identical prefill must reproduce");
        let mut mismatches = Vec::new();
        for start in (0..count).step_by(chunk) {
            let end = (start + chunk).min(count);
            manager.allocate_tokens_page(&mut table, end - start).unwrap();
            if start < trace_positions { velos_infer::nn::diagnostics::begin(); }
            let actual = runner.execute(&StepBatch { seqs: &[SeqStep {
                table: &table, query_start: prompt.len() + start, tokens: &tokens[start..end], sample: None,
            }] }).unwrap();
            if start < trace_positions {
                let trace = velos_infer::nn::diagnostics::take();
                for position in start..end.min(trace_positions) {
                assert_eq!(trace.len(), expected_trace[position].len());
                for (index, ((label, a), (want_label, b))) in trace.iter().zip(&expected_trace[position]).enumerate() {
                    assert_eq!(label, want_label);
                    eprintln!("PARITY_RESULT {}", serde_json::json!({"rank":rank,"case_id":case_id,
                        "chunk":chunk,"trace":true,"index":index,"label":label,"trace_position":position,
                        "diff":difference(&a[position-start],&b[0])}));
                }
                }
            }
            for (i, row) in actual.rows.iter().enumerate() {
                let position = start + i;
                let reference = &expected[position];
                let want = top_two(&reference.logits);
                let got = top_two(&row.logits);
                let matches = want[0].0 == got[0].0;
                if !matches { mismatches.push(position); }
                eprintln!("PARITY_RESULT {}", serde_json::json!({
                    "rank":rank,"case_id":case_id,"chunk":chunk,"position":position,
                    "input_token":tokens[position],"top_expected":want,"top_actual":got,
                    "target_match":matches,"hidden":difference(&reference.hidden, &row.hidden),
                    "logits":difference(&reference.logits, &row.logits),
                }));
                if chunk == 1 || cfg!(feature = "stable-bf16") {
                    assert_eq!(row, reference, "teacher-forced replay changed at chunk {chunk} position {position}");
                }
            }
        }
        let actual_state = runner.snapshot_state(&table).unwrap().read_bytes().unwrap();
        eprintln!("PARITY_RESULT {}", serde_json::json!({"rank":rank,"case_id":case_id,
            "chunk":chunk,"summary":true,"mismatches":mismatches,
            "state_exact":actual_state == expected_state,
            "state_different_bytes":actual_state.iter().zip(&expected_state)
                .map(|(a,b)| a.iter().zip(b).filter(|(x,y)| x != y).count()).sum::<usize>()}));
        if chunk == 1 || cfg!(feature = "stable-bf16") { assert_eq!(actual_state, expected_state); }
        manager.release_tokens_page(&mut table);
    }
}

#[test]
#[ignore = "loads a complete checkpoint when VELOS_NATIVE_MODEL is set"]
fn native_qwen_target_and_learned_mtp() {
    let dir = std::env::var_os("VELOS_NATIVE_MODEL").map(PathBuf::from);
    let config = dir.as_ref().map(|d| d.join("config.json")).unwrap_or_else(||
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen3.5-tiny/bf16-config.json"));
    let tp: usize = std::env::var("VELOS_NATIVE_TP").unwrap_or_else(|_| "1".into()).parse().unwrap();
    let depths: Vec<usize> = std::env::var("VELOS_NATIVE_DEPTHS").unwrap_or_else(|_| "0,1,2,3,4".into())
        .split(',').map(|d| d.parse().unwrap()).collect();
    let output_len: usize = std::env::var("VELOS_NATIVE_TOKENS").unwrap_or_else(|_| "24".into()).parse().unwrap();
    let repeats: usize = std::env::var("VELOS_NATIVE_REPEATS").unwrap_or_else(|_| "1".into()).parse().unwrap();
    let benchmark = repeats > 1;
    let cases: Vec<(String, String, Vec<u32>, usize)> = if let Some(dir) = &dir {
        let tokenizer = tokenizers::Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();
        let inputs: serde_json::Value = serde_json::from_str(
            &std::env::var("VELOS_NATIVE_CASES").unwrap_or_else(|_| {
                serde_json::json!([{"id":"short","prompt":"The capital of France is",
                    "max_tokens":output_len}]).to_string()
            })).unwrap();
        inputs.as_array().unwrap().iter().map(|input| {
            let id = input["id"].as_str().unwrap().to_owned();
            let text = input["prompt"].as_str().unwrap().to_owned();
            let tokens = tokenizer.encode(text.as_str(), false).unwrap().get_ids().to_vec();
            let length = input["max_tokens"].as_u64().unwrap() as usize;
            assert!(!tokens.is_empty() && length >= 5);
            (id, text, tokens, length)
        }).collect()
    } else { vec![("fixture".into(), String::new(), vec![1,2,3,1,2,3,1,2,3], output_len)] };
    assert!(!cases.is_empty());
    velos_infer::register();
    let backend = Registry::global().select_best().unwrap();
    let devices = backend.devices().unwrap();
    assert!(!devices.is_empty());
    let ctx = backend.open(devices[0]).unwrap();
    let comm_id = if tp > 1 { Some(ctx.comm_provider().unwrap().new_comm_id().unwrap()) } else { None };
    let results = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for rank in 0..tp {
            let backend = backend.clone();
            let config = &config; let dir = &dir; let cases = &cases; let depths = &depths;
            let device = devices[rank % devices.len()];
            handles.push(scope.spawn(move || {
                let family = family_from_file(config).unwrap();
                let c = family.config();
                let ctx = backend.open(device).unwrap();
                let comm = comm_id.map(|id| ctx.comm_provider().unwrap().create_communicator(tp as i32, rank as i32, &id).unwrap());
                let spec = ParallelSpec { tp: tp as u32, ep: 1 };
                let at = Placement { spec, tp_rank: rank, ep_rank: 0 };
                let cfg = RunnerConfig { spec, act: DType::Bf16, comm };
                let checkpoint = dir.as_ref().map(|d| Checkpoint::open(d).unwrap());
                let layout = family.get_weights_meta(&at).unwrap();
                eprintln!("rank {rank} loading target {} bytes", layout.iter().map(|m| m.nbytes()).sum::<usize>());
                let mut weights = WeightSlab::allocate_for_weights(ctx.clone(), &layout).unwrap();
                match &checkpoint { Some(p) => family.load_weights(p, &at, &mut weights).unwrap(),
                    None => store_random(&layout, &mut weights, 0x5eed).unwrap() }
                weights.finish_loading();
                let layout = family.get_mtp_weights_meta(&at).unwrap();
                let mut mtp_weights = WeightSlab::allocate_for_weights(ctx.clone(), &layout).unwrap();
                match &checkpoint { Some(p) => family.load_mtp_weights(p, &at, &mut mtp_weights).unwrap(),
                    None => store_random(&layout, &mut mtp_weights, 0x1234).unwrap() }
                mtp_weights.finish_loading();
                eprintln!("rank {rank} weights loaded");
                if std::env::var_os("VELOS_NATIVE_PARITY").is_some() {
                    let model = family.build_model(&weights).unwrap();
                    let lin = common::linear_config(config, &c.decoder);
                    let mut manager = common::cache_manager(&ctx, c, lin, spec, 16);
                    let mut runner = ModelRunner::new(ctx.clone(), model, c, &manager, cfg.clone()).unwrap().with_target_rows();
                    for (id, _, prompt, length) in cases {
                        parity(&mut runner, &mut manager, prompt, rank, id, *length);
                    }
                    return Vec::new();
                }
                if !benchmark {
                    // Force a rejected tail at every possible prefix. Compare
                    // device conv/GDN bytes and next-step logits to an independent
                    // ordinary replay, using the complete checkpoint on each rank.
                    let model = family.build_model(&weights).unwrap();
                    let lin = common::linear_config(config, &c.decoder);
                    let mut manager = common::cache_manager(&ctx, c, lin, spec, 16);
                    let mut runner = ModelRunner::new(ctx.clone(), model, c, &manager, cfg.clone()).unwrap().with_target_rows();
                    let prompt = &cases[0].2;
                    let base = &prompt[..prompt.len().min(5)];
                    let tail: Vec<u32> = (1..=5).collect();
                    for retained in 1..=5 {
                        let mut speculative = manager.new_page_table();
                        let mut ordinary = manager.new_page_table();
                        for table in [&mut speculative, &mut ordinary] {
                            manager.allocate_tokens_page(table, base.len()).unwrap();
                            runner.execute(&StepBatch { seqs: &[SeqStep {
                                table, query_start: 0, tokens: base, sample: None,
                            }] }).unwrap();
                        }
                        let before = runner.snapshot_state(&speculative).unwrap();
                        manager.allocate_tokens_page(&mut speculative, tail.len()).unwrap();
                        runner.execute(&StepBatch { seqs: &[SeqStep {
                            table: &speculative, query_start: base.len(), tokens: &tail, sample: None,
                        }] }).unwrap();
                        runner.restore_state(&speculative, &before).unwrap();
                        runner.execute(&StepBatch { seqs: &[SeqStep {
                            table: &speculative, query_start: base.len(), tokens: &tail[..retained], sample: None,
                        }] }).unwrap();
                        manager.truncate_tokens_page(&mut speculative, base.len() + retained).unwrap();
                        manager.allocate_tokens_page(&mut ordinary, retained).unwrap();
                        runner.execute(&StepBatch { seqs: &[SeqStep {
                            table: &ordinary, query_start: base.len(), tokens: &tail[..retained], sample: None,
                        }] }).unwrap();
                        let actual = runner.snapshot_state(&speculative).unwrap().read_bytes().unwrap();
                        let expected = runner.snapshot_state(&ordinary).unwrap().read_bytes().unwrap();
                        assert_eq!(actual, expected, "device state replay mismatch at prefix {retained}");
                        assert!(!actual.is_empty(), "hybrid model must export recurrent state");
                        let mut logits = Vec::new();
                        for table in [&mut speculative, &mut ordinary] {
                            manager.allocate_tokens_page(table, 1).unwrap();
                            let out = runner.execute(&StepBatch { seqs: &[SeqStep {
                                table, query_start: base.len() + retained, tokens: &[6], sample: None,
                            }] }).unwrap();
                            logits.push(out.rows[0].logits.clone());
                        }
                        assert_eq!(logits[0], logits[1], "append KV continuation changed at prefix {retained}");
                        eprintln!("NATIVE_STATE_RESULT {}", serde_json::json!({
                            "rank":rank, "retained":retained, "state_bytes":actual.iter().map(Vec::len).sum::<usize>(),
                            "state_exact":true, "continuation_logits_exact":true,
                        }));
                        manager.release_tokens_page(&mut speculative);
                        manager.release_tokens_page(&mut ordinary);
                    }
                }
                let mut modes = Vec::new();
                for (case_id, prompt_text, prompt, output_len) in cases {
                let output_len = *output_len;
                let mut expected = None;
                for &depth in depths {
                    let model = family.build_model(&weights).unwrap();
                    let lin = common::linear_config(config, &c.decoder);
                    let manager = common::cache_manager(&ctx, c, lin, spec, 16);
                    let limits = manager.pools().iter().map(|p| p.capacity()).collect();
                    let runner = ModelRunner::new(ctx.clone(), model, c, &manager, cfg.clone()).unwrap();
                    let proposer = if depth == 0 { None } else {
                        Some(Box::new(QwenMtpProposer::new(ctx.clone(), family.build_mtp_model(&weights, &mtp_weights).unwrap(),
                            cfg.clone(), 4, 128, depth).unwrap()) as Box<dyn velos_infer::runner::NativeProposer>)
                    };
                    let (cache, worker) = native_runtime(runner, manager, limits, proposer);
                    let budget = Budget { total_tokens: 32, prefill_tokens: 32, decode_tokens: 16, max_requests: 4 };
                    let mut core = SchedulerCore::new(SchedulerConfig { speculative: depth > 0, ..SchedulerConfig::default() },
                        cache, worker, Box::new(FcfsPolicy::new(budget))).unwrap();
                    for iteration in 0..repeats {
                    let (commands, rx) = mpsc::channel();
                    let (tx, events) = mpsc::channel();
                    // Queue both requests before running, making scheduling
                    // independent of rank thread timing.
                    commands.send(request(1, prompt.clone(), output_len, Vec::new())).unwrap();
                    commands.send(request(2, prompt.clone(), 5, Vec::new())).unwrap();
                    let started = Instant::now();
                    let eos_prompt = prompt.to_vec();
                    let controller = std::thread::spawn(move || {
                        let mut tokens: HashMap<u64, Vec<u32>> = HashMap::new();
                        let mut arrivals = Vec::new();
                        let (mut done, mut batches, mut rows, mut selected) = (0, 0, 0, 0);
                        while done < 2 {
                            match events.recv_timeout(Duration::from_secs(180)).expect("native scheduler stalled") {
                                SchedulerEvent::Token { request_id, token_id, logprobs } => {
                                    if request_id.0 == 1 { arrivals.push(started.elapsed().as_secs_f64()); }
                                    let probs = logprobs.expect("target logprobs");
                                    assert!(probs.logprob.is_finite() && probs.logprob <= 0.0);
                                    tokens.entry(request_id.0).or_default().push(token_id);
                                }
                                SchedulerEvent::Finished { reason, .. } => { assert_eq!(reason, FinishReason::Length); done += 1; }
                                SchedulerEvent::CommandRejected { message, .. } => panic!("{message}"),
                                SchedulerEvent::StepStats(stats) => { batches += 1; rows += stats.verified_tokens;
                                    selected += stats.verified_tokens - stats.prefill_tokens - stats.decode_tokens; }
                            }
                        }
                        // Measured workload ends after the same two requests
                        // as the vLLM oracle; EOS correctness is a separate run.
                        if benchmark {
                            commands.send(SchedulerCommand::Shutdown).unwrap();
                            return (tokens, batches, rows, selected, events, arrivals);
                        }
                        let first = tokens[&1][0];
                        commands.send(request(3, eos_prompt.clone(), output_len, vec![first])).unwrap();
                        let mut eos = Vec::new();
                        loop {
                            match events.recv_timeout(Duration::from_secs(180)).expect("EOS stalled") {
                                SchedulerEvent::Token { token_id, .. } => eos.push(token_id),
                                SchedulerEvent::Finished { reason, .. } => { assert_eq!(reason, FinishReason::StopToken); break; }
                                SchedulerEvent::CommandRejected { message, .. } => panic!("{message}"),
                                _ => {}
                            }
                        }
                        assert_eq!(eos, vec![first]);
                        commands.send(SchedulerCommand::Shutdown).unwrap();
                        (tokens, batches, rows, selected, events, arrivals)
                    });
                    core.run(rx, tx).unwrap();
                    // Keep the receiver until run returns: Finished can precede
                    // the final StepStats event, including in a speculative batch.
                    let (tokens, mut batches, mut rows, mut selected, events, arrivals) = controller.join().unwrap();
                    let seconds = started.elapsed().as_secs_f64();
                    // Finished precedes the final StepStats. Count that event
                    // after run returns, outside the elapsed workload interval.
                    if benchmark {
                        for event in events.try_iter() {
                            if let SchedulerEvent::StepStats(stats) = event {
                                batches += 1;
                                rows += stats.verified_tokens;
                                selected += stats.verified_tokens - stats.prefill_tokens - stats.decode_tokens;
                            }
                        }
                    }
                    // Report every depth/case before failing the test, so one
                    // known mismatch does not hide the remaining regressions.
                    assert_eq!(tokens[&1].len(), output_len, "long request length changed");
                    assert_eq!(tokens[&2].len(), 5, "short request length changed");
                    let first_mismatch = expected.as_ref().and_then(|expected: &Vec<u32>| {
                        expected.iter().zip(&tokens[&1]).position(|(a, b)| a != b)
                    });
                    if expected.is_none() { expected = Some(tokens[&1].clone()); }
                    assert_eq!(tokens[&2], tokens[&1][..5]);
                    let result = serde_json::json!({"rank":rank,"depth":depth,"token_ids":tokens[&1],
                        "short_token_ids":tokens[&2],"case_id":case_id,"prompt":prompt_text,
                        "prompt_ids":prompt,"output_len":output_len,"logprobs_finite":true,
                        "eos_checked":!benchmark,
                        "seconds":seconds,"batches":batches,"rows":rows,"selected_drafts":selected,
                        "ttft_seconds":arrivals[0],
                        "tpot_seconds":(arrivals.last().unwrap() - arrivals[0]) / (arrivals.len() - 1) as f64,
                        "iteration":iteration,"warmup":benchmark && iteration < 2,
                        "target_match":first_mismatch.is_none(),"first_mismatch":first_mismatch,
                        "expected_token":first_mismatch.map(|i| expected.as_ref().unwrap()[i]),
                        "actual_token":first_mismatch.map(|i| tokens[&1][i]),
                        "workload":if benchmark {"mixed-length"} else {"correctness-mixed-eos"}});
                    eprintln!("NATIVE_RESULT {result}");
                    modes.push(result);
                    }
                    drop(core);
                }
                }
                assert!(modes.iter().all(|m| m["target_match"] == true),
                    "MTP changed target tokens; see all NATIVE_RESULT records");
                modes
            }));
        }
        handles.into_iter().map(|h| h.join().expect("native rank failed")).collect::<Vec<_>>()
    });
    for rank in 1..tp {
        assert_eq!(results[0].len(), results[rank].len(), "missing TP records");
        for (a, b) in results[0].iter().zip(&results[rank]) {
            assert_eq!(a["token_ids"], b["token_ids"], "TP ranks disagree");
        }
    }
}
