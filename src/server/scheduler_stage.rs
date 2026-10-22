//! The scheduler stage of the server pipeline: commands in, events out, on
//! the `velos-scheduler` thread. See [`SchedulerStage`].
//!
//! TODO(scheduler): its `run` loop is a PLACEHOLDER that echoes each prompt
//! back; replace the loop body with the real schedule → forward → sample
//! pass (or delegate to `crate::scheduler::SchedulerCore::run`) once that
//! lands. The channel contract here is the final one and does not change.

use std::collections::VecDeque;
use std::sync::mpsc::{Receiver, Sender, TryRecvError};
use std::time::Duration;

use crate::scheduler::types::{PromptInput, RequestId, TokenId};
use crate::scheduler::{FinishReason, SchedulerCommand, SchedulerEvent, StepStats};

/// Pause per step, standing in for a forward pass (makes streaming visible).
const STEP: Duration = Duration::from_millis(10);

struct Active {
    id: RequestId,
    tokens: Vec<TokenId>,
    next: usize,
    /// How many to play: `min(prompt, max_new_tokens)`.
    limit: usize,
    /// The prompt was cut short by `max_new_tokens`.
    truncated: bool,
}

/// The server pipeline's scheduler stage, shaped like the other stages
/// (`PromptStage::run` / `OutputStage::run`): commands in, events out.
///
/// TODO(scheduler): the current [`run`](Self::run) body is a PLACEHOLDER —
/// it plays each request's own prompt ids back, one token per step for every
/// active request at once, so the whole data path (template → encode →
/// schedule → decode → stream) runs end to end and the streamed text equals
/// the prompt. Swap it for the real scheduling + forward loop (or call
/// `crate::scheduler::SchedulerCore::run`) when ready.
pub(crate) struct SchedulerStage;

impl SchedulerStage {
    /// Runs until `commands` closes or a `Shutdown` arrives.
    pub fn run(self, commands: Receiver<SchedulerCommand>, events: Sender<SchedulerEvent>) {
        let mut active: VecDeque<Active> = VecDeque::new();
        loop {
            // Idle: block for work. Busy: take whatever arrived since the last step.
            if active.is_empty() {
                match commands.recv() {
                    Ok(c) => {
                        if !handle(c, &mut active, &events) {
                            return;
                        }
                    }
                    Err(_) => return,
                }
            }
            loop {
                match commands.try_recv() {
                    Ok(c) => {
                        if !handle(c, &mut active, &events) {
                            return;
                        }
                    }
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => return,
                }
            }
            if active.is_empty() {
                continue;
            }
            // TODO(scheduler): placeholder — one token played back per active
            // request. Replace with the real forward pass.
            if !step(&mut active, &events) {
                return;
            }
            std::thread::sleep(STEP);
        }
    }
}

/// One step: a token for every active request, then the step's stats.
/// `false` once the event receiver is gone.
fn step(active: &mut VecDeque<Active>, events: &Sender<SchedulerEvent>) -> bool {
    let batch = active.len();
    let mut tokens = 0;
    for _ in 0..batch {
        let mut a = active.pop_front().expect("batch counted above");
        if a.next < a.limit {
            let event = SchedulerEvent::Token { request_id: a.id, token_id: a.tokens[a.next], logprobs: None };
            if events.send(event).is_err() {
                return false;
            }
            a.next += 1;
            tokens += 1;
        }
        if a.next == a.limit {
            let reason = if a.truncated { FinishReason::Length } else { FinishReason::StopToken };
            if events.send(SchedulerEvent::Finished { request_id: a.id, reason }).is_err() {
                return false;
            }
        } else {
            active.push_back(a);
        }
    }
    let stats = StepStats { batch_requests: batch, decode_tokens: tokens, accepted_tokens: tokens, execute_time: STEP, ..StepStats::default() };
    events.send(SchedulerEvent::StepStats(stats)).is_ok()
}

/// Applies one command; `false` to stop.
fn handle(command: SchedulerCommand, active: &mut VecDeque<Active>, events: &Sender<SchedulerEvent>) -> bool {
    match command {
        SchedulerCommand::Submit(req) => {
            let rejected = |message: &str| SchedulerEvent::CommandRejected { request_id: req.request_id, message: message.into() };
            if active.iter().any(|a| a.id == req.request_id) {
                return events.send(rejected("duplicate request id")).is_ok();
            }
            let PromptInput::Ready(tokens) = req.prompt else {
                return events.send(rejected("the scheduler stage takes ready prompts only")).is_ok();
            };
            let limit = tokens.len().min(req.max_new_tokens);
            active.push_back(Active { id: req.request_id, truncated: limit < tokens.len(), tokens, next: 0, limit });
            true
        }
        SchedulerCommand::ProvidePrompt { request_id, .. } => events
            .send(SchedulerEvent::CommandRejected { request_id, message: "the scheduler stage takes ready prompts only".into() })
            .is_ok(),
        SchedulerCommand::Cancel(id) => {
            if let Some(i) = active.iter().position(|a| a.id == id) {
                active.remove(i);
                return events.send(SchedulerEvent::Finished { request_id: id, reason: FinishReason::Cancelled }).is_ok();
            }
            true
        }
        SchedulerCommand::Shutdown => {
            for a in active.drain(..) {
                let _ = events.send(SchedulerEvent::Finished { request_id: a.id, reason: FinishReason::Shutdown });
            }
            false
        }
    }
}
