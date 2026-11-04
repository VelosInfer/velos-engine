//! The two text stages around the scheduler, each on its own thread:
//!
//! - the PROMPT stage takes a [`Job`] from an HTTP handler, checks it, renders
//!   the chat template, encodes, and submits the ids
//!   (`SchedulerCommand::Submit`);
//! - the OUTPUT stage takes the scheduler's events, decodes each sequence's
//!   ids incrementally and sends the text to the request's handler — once per
//!   scheduler step (`StepStats` closes a step), not once per token.
//!
//! A request's [`Route`] (its decoder and the channel back to its handler) is
//! registered by the prompt stage BEFORE the request is submitted, so the
//! output stage finds it for the first event. A handler that has gone away
//! (client disconnected) shows as a closed channel: the prompt stage drops the
//! job, the output stage cancels the request.

use std::collections::HashMap;
use std::sync::mpsc::{Receiver, Sender};
use std::sync::{Arc, Mutex};

use tokio::sync::mpsc::UnboundedSender;

use crate::chat_template::ChatTemplate;
use crate::scheduler::types::{CacheNamespace, GenerationRequest, PromptInput, RequestId, SamplingParams, TokenId};
use crate::scheduler::{FinishReason, SchedulerCommand, SchedulerEvent};
use crate::tokenizer::{IncrementalDecoder, Tokenizer};

/// One chat request, as the HTTP handler hands it on: shape-checked, not yet
/// rendered.
pub(crate) struct Job {
    pub id: RequestId,
    /// The template's variables: `messages`, `tools`, switches.
    pub context: serde_json::Map<String, serde_json::Value>,
    /// `None`: up to the end of the context window.
    pub max_tokens: Option<usize>,
    pub sampling: Arc<SamplingParams>,
    pub sink: Sink,
}

pub(crate) type Sink = UnboundedSender<Output>;

/// What a request's handler receives, in this order: `Accepted` (or
/// `Failed`), then `Text`s, then `Finished` (or `Failed`).
#[derive(Debug)]
pub(crate) enum Output {
    Accepted { prompt_tokens: usize },
    Text(String),
    Finished { reason: FinishReason, completion_tokens: usize },
    Failed(Failure),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Failure {
    /// The request itself is wrong (HTTP 400).
    Invalid(String),
    /// The server failed it (HTTP 500).
    Internal(String),
}

pub(crate) type Routes = Arc<Mutex<HashMap<RequestId, Route>>>;

pub(crate) struct Route {
    decoder: IncrementalDecoder,
    sink: Sink,
    /// Decoded this step, not yet sent.
    pending: String,
    completion_tokens: usize,
}

/// The model-side facts the prompt stage checks against.
pub(crate) struct PromptStage {
    pub tokenizer: Arc<Tokenizer>,
    pub template: ChatTemplate,
    pub max_model_len: usize,
    pub namespace: CacheNamespace,
    pub routes: Routes,
    pub commands: Sender<SchedulerCommand>,
}

impl PromptStage {
    /// Serves `jobs` until every sender is gone.
    pub fn run(self, jobs: Receiver<Job>) {
        let specials = self.tokenizer.special_tokens();
        for job in jobs {
            if job.sink.is_closed() {
                tracing::debug!(request = job.id.0, "client gone before its prompt was prepared");
                continue;
            }
            match self.prepare(&job, &specials) {
                Ok((ids, max_new_tokens)) => self.submit(job, ids, max_new_tokens),
                Err(failure) => {
                    let _ = job.sink.send(Output::Failed(failure));
                }
            }
        }
        // The output stage keeps its own command sender for cancellations;
        // explicitly close the scheduler loop when the front end is gone.
        let _ = self.commands.send(SchedulerCommand::Shutdown);
    }

    /// The prompt's ids and the output budget.
    fn prepare(&self, job: &Job, specials: &[String]) -> Result<(Vec<TokenId>, usize), Failure> {
        let context = &job.context;
        if let Some(token) = context.values().find_map(|v| find_special(v, specials)) {
            return Err(Failure::Invalid(format!("the request contains the reserved token text `{token}`")));
        }
        let prompt = self.template.render(context).map_err(|e| Failure::Invalid(e.0))?;
        let ids = self.tokenizer.encode(&prompt).map_err(|e| Failure::Internal(e.to_string()))?;
        if ids.len() >= self.max_model_len {
            return Err(Failure::Invalid(format!(
                "the prompt is {} tokens; the model's context is {} tokens",
                ids.len(),
                self.max_model_len
            )));
        }
        let room = self.max_model_len - ids.len();
        let max_new_tokens = match job.max_tokens {
            None => room,
            Some(n) if n <= room => n,
            Some(n) => {
                return Err(Failure::Invalid(format!(
                    "max_tokens {n} plus the prompt's {} tokens exceeds the model's context of {} tokens",
                    ids.len(),
                    self.max_model_len
                )));
            }
        };
        Ok((ids, max_new_tokens))
    }

    fn submit(&self, job: Job, ids: Vec<TokenId>, max_new_tokens: usize) {
        // Accepted goes out before the route exists, so no output overtakes it.
        let _ = job.sink.send(Output::Accepted { prompt_tokens: ids.len() });
        let id = job.id;
        // Special tokens stay out of the text: the stop token ends the
        // sequence, it is not output.
        let route = Route { decoder: IncrementalDecoder::new(true), sink: job.sink, pending: String::new(), completion_tokens: 0 };
        self.routes.lock().expect("routes lock").insert(id, route);
        let request = GenerationRequest {
            request_id: id,
            namespace: self.namespace.clone(),
            prompt: PromptInput::Ready(ids),
            max_new_tokens,
            sampling: job.sampling,
        };
        if self.commands.send(SchedulerCommand::Submit(request)).is_err()
            && let Some(route) = self.routes.lock().expect("routes lock").remove(&id)
        {
            let _ = route.sink.send(Output::Failed(Failure::Internal("the scheduler has stopped".into())));
        }
    }
}

/// The first special token whose text appears in any string of `value`
/// (object keys included: tool schemas reach the prompt whole).
fn find_special<'s>(value: &serde_json::Value, specials: &'s [String]) -> Option<&'s str> {
    match value {
        serde_json::Value::String(s) => special_in(s, specials),
        serde_json::Value::Array(items) => items.iter().find_map(|v| find_special(v, specials)),
        serde_json::Value::Object(map) => map.iter().find_map(|(k, v)| special_in(k, specials).or_else(|| find_special(v, specials))),
        _ => None,
    }
}

fn special_in<'s>(s: &str, specials: &'s [String]) -> Option<&'s str> {
    if !s.contains('<') {
        return None; // every special token's text has one; skips most strings fast
    }
    specials.iter().find(|t| s.contains(t.as_str())).map(String::as_str)
}

/// The output stage: decodes the scheduler's token events back to text and
/// sends each request's text to its handler — once per step, not per token.
pub(crate) struct OutputStage {
    pub tokenizer: Arc<Tokenizer>,
    pub routes: Routes,
    pub commands: Sender<SchedulerCommand>,
}

impl OutputStage {
    /// Serves `events` until the scheduler's sender is gone.
    pub fn run(self, events: Receiver<SchedulerEvent>) {
        let OutputStage { tokenizer, routes, commands } = self;
        // Requests with text decoded this step.
        let mut dirty: Vec<RequestId> = Vec::new();
        for event in events {
            let mut routes = routes.lock().expect("routes lock");
            match event {
                SchedulerEvent::Token { request_id, token_id, .. } => {
                    let Some(route) = routes.get_mut(&request_id) else { continue };
                    route.completion_tokens += 1;
                    match route.decoder.step(&tokenizer, token_id) {
                        Ok(Some(text)) => {
                            if route.pending.is_empty() {
                                dirty.push(request_id);
                            }
                            route.pending.push_str(&text);
                        }
                        Ok(None) => {}
                        Err(e) => {
                            let route = routes.remove(&request_id).expect("route looked up above");
                            let _ = route.sink.send(Output::Failed(Failure::Internal(e.to_string())));
                            let _ = commands.send(SchedulerCommand::Cancel(request_id));
                        }
                    }
                }
                SchedulerEvent::StepStats(_) => {
                    for id in dirty.drain(..) {
                        let Some(route) = routes.get_mut(&id) else { continue };
                        let text = std::mem::take(&mut route.pending);
                        if route.sink.send(Output::Text(text)).is_err() {
                            tracing::debug!(request = id.0, "client gone; cancelling");
                            routes.remove(&id);
                            let _ = commands.send(SchedulerCommand::Cancel(id));
                        }
                    }
                }
                SchedulerEvent::Finished { request_id, reason } => {
                    tracing::debug!(request = request_id.0, ?reason, "finished");
                    let Some(mut route) = routes.remove(&request_id) else { continue };
                    if !route.pending.is_empty() {
                        let _ = route.sink.send(Output::Text(std::mem::take(&mut route.pending)));
                    }
                    let _ = route.sink.send(Output::Finished { reason, completion_tokens: route.completion_tokens });
                }
                SchedulerEvent::CommandRejected { request_id, message } => {
                    if let Some(route) = routes.remove(&request_id) {
                        let _ = route.sink.send(Output::Failed(Failure::Internal(message)));
                    }
                }
            }
        }
        // The scheduler is gone: fail whatever is still in flight.
        for (_, route) in routes.lock().expect("routes lock").drain() {
            let _ = route.sink.send(Output::Failed(Failure::Internal("the scheduler has stopped".into())));
        }
    }
}
