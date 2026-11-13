//! Run the actual SchedulerCore against the V6 synthetic CPU target and n-gram
//! proposer. Compare tokens and every committed KV / conv / delta state to replay.
use std::{sync::mpsc, thread};
use velos_infer::{
    scheduler::{FcfsPolicy, SchedulerCommand, SchedulerConfig, SchedulerCore, SchedulerEvent,
        policy::Budget, types::{CacheNamespace, GenerationRequest, PromptInput, RequestId, SamplingParams}},
    speculative::{NgramProposer, TargetModel, reference::CpuFixtureModel, runtime},
};

fn run(speculative: bool) -> (Vec<u32>, usize, usize) {
    let (cmd, commands) = mpsc::channel();
    let (events, rx) = mpsc::channel();
    cmd.send(SchedulerCommand::Submit(GenerationRequest {
        request_id: RequestId(1), namespace: CacheNamespace("v6-fixture".into()),
        prompt: PromptInput::Ready(vec![0, 1, 2, 3, 0, 1]), max_new_tokens: 32,
        sampling: std::sync::Arc::new(SamplingParams { temperature: 0.0, top_p: 1.0,
            seed: 0, stop_token_ids: std::sync::Arc::from([]), logprobs: None }),
    })).unwrap();
    let handle = thread::spawn(move || {
        let (mut cache, worker) = runtime(CpuFixtureModel, NgramProposer::new(3, 4), 128);
        cache.observe(|record| {
            let mut replay = CpuFixtureModel.initial_state();
            for (i, &t) in record.committed_tokens.iter().enumerate() {
                CpuFixtureModel.forward(&mut replay, t, i).unwrap();
            }
            assert_eq!(&replay, record.state, "committed state differs from ordinary replay");
        });
        let mut scheduler = SchedulerCore::new(
            SchedulerConfig { speculative, ..Default::default() },
            Box::new(cache), Box::new(worker), Box::new(FcfsPolicy::new(Budget {
                total_tokens: 64, prefill_tokens: 64, decode_tokens: 64, max_requests: 8,
            })),
        ).unwrap();
        scheduler.run(commands, events).unwrap();
    });
    let mut tokens = Vec::new();
    let mut batches = 0;
    let mut verified = 0;
    while let Ok(e) = rx.recv() {
        match e {
            SchedulerEvent::Token { token_id, .. } => tokens.push(token_id),
            SchedulerEvent::StepStats(s) => { batches += 1; verified += s.verified_tokens; }
            SchedulerEvent::Finished { .. } => cmd.send(SchedulerCommand::Shutdown).unwrap(),
            _ => {}
        }
    }
    handle.join().unwrap();
    (tokens, batches, verified)
}

fn main() {
    let ordinary = run(false);
    let spec = run(true);
    assert_eq!(ordinary.0, spec.0);
    println!("V6 synthetic CPU fixture: exact token and KV/conv/delta replay PASS");
    println!("ordinary: outputs={} batches={} target_rows={}", ordinary.0.len(), ordinary.1, ordinary.2);
    println!("v6 ngram: outputs={} batches={} target_rows={}", spec.0.len(), spec.1, spec.2);
    println!("These are functional counts, not a GPU speed benchmark or Qwen MTP result.");
}
