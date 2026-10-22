//! The OpenAI-compatible HTTP surface: `POST /v1/chat/completions` (a JSON
//! reply, or `stream: true` for server-sent events), `GET /v1/models`,
//! `GET /health`. With an API key configured, `/v1/*` wants
//! `Authorization: Bearer <key>`.
//!
//! A handler only checks the request's shape and builds its [`Job`]; the
//! template, the tokenizer and everything after run on the pipeline's
//! threads. It waits for the job's first output before answering, so a
//! request the prompt stage refuses gets a plain HTTP error even when it asked
//! for a stream.

use std::collections::VecDeque;
use std::convert::Infallible;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::Sender;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::rejection::JsonRejection;
use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::{header, StatusCode};
use axum::middleware::{self, Next};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{json, Map, Value};
use tokio::sync::mpsc::{unbounded_channel, UnboundedReceiver};

use super::pipeline::{Failure, Job, Output};
use crate::scheduler::types::{RequestId, SamplingParams, TokenId};
use crate::scheduler::FinishReason;

/// Request bodies above this are refused (a full context of text, with
/// room for tools).
const BODY_LIMIT: usize = 32 << 20;

/// What the API serves and its request defaults.
pub(crate) struct ModelInfo {
    /// The `model` requests name.
    pub name: String,
    pub max_model_len: usize,
    pub stop_token_ids: Arc<[TokenId]>,
    pub default_temperature: f32,
    pub default_top_p: f32,
    pub api_key: Option<String>,
}

#[derive(Clone)]
pub(crate) struct AppState {
    pub model: Arc<ModelInfo>,
    pub jobs: Sender<Job>,
    pub next_id: Arc<AtomicU64>,
}

pub(crate) fn router(state: AppState) -> Router {
    let v1 = Router::new()
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat_completions))
        .layer(middleware::from_fn_with_state(state.clone(), authorize));
    Router::new().route("/health", get(health)).merge(v1).layer(DefaultBodyLimit::max(BODY_LIMIT)).with_state(state)
}

async fn authorize(State(state): State<AppState>, request: Request, next: Next) -> Response {
    if let Some(key) = &state.model.api_key {
        let given = request
            .headers()
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.strip_prefix("Bearer "));
        if !given.is_some_and(|g| constant_time_eq(g.as_bytes(), key.as_bytes())) {
            return ApiError::new(StatusCode::UNAUTHORIZED, "invalid or missing API key").into_response();
        }
    }
    next.run(request).await
}

/// Equal without an early exit, so timing does not leak the key.
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

async fn health() -> StatusCode {
    StatusCode::OK
}

async fn models(State(state): State<AppState>) -> Json<Value> {
    let m = &state.model;
    Json(json!({
        "object": "list",
        "data": [{"id": m.name, "object": "model", "created": now(), "owned_by": "velos", "max_model_len": m.max_model_len}],
    }))
}

// ---- chat completions ------------------------------------------------------

/// The fields read; any other field a client sends is ignored.
#[derive(Deserialize)]
struct ChatRequest {
    model: Option<String>,
    messages: Vec<Value>,
    tools: Option<Vec<Value>>,
    stream: Option<bool>,
    stream_options: Option<StreamOptions>,
    max_tokens: Option<usize>,
    max_completion_tokens: Option<usize>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    seed: Option<u64>,
    n: Option<u32>,
    stop: Option<Value>,
    logprobs: Option<bool>,
    /// Template switches, e.g. `{"enable_thinking": false}` (as in vLLM).
    chat_template_kwargs: Option<Map<String, Value>>,
}

#[derive(Deserialize)]
struct StreamOptions {
    include_usage: Option<bool>,
}

/// A request that passed [`check`].
struct Checked {
    context: Map<String, Value>,
    max_tokens: Option<usize>,
    temperature: f32,
    top_p: f32,
    seed: Option<u64>,
    stream: bool,
    include_usage: bool,
}

async fn chat_completions(State(state): State<AppState>, body: Result<Json<ChatRequest>, JsonRejection>) -> Response {
    match serve_chat(state, body).await {
        Ok(response) => response,
        Err(e) => e.into_response(),
    }
}

async fn serve_chat(state: AppState, body: Result<Json<ChatRequest>, JsonRejection>) -> Result<Response, ApiError> {
    let Json(req) = body.map_err(|e| ApiError::invalid(e.body_text()))?;
    let model = &state.model;
    if let Some(name) = &req.model
        && name != &model.name
    {
        return Err(ApiError::new(StatusCode::NOT_FOUND, format!("the model `{name}` does not exist")));
    }
    let checked = check(req, model)?;
    let id = RequestId(state.next_id.fetch_add(1, Ordering::Relaxed));
    let sampling = SamplingParams {
        temperature: checked.temperature,
        top_p: checked.top_p,
        seed: checked.seed.unwrap_or(id.0),
        stop_token_ids: model.stop_token_ids.clone(),
        logprobs: None,
    };
    let (sink, mut outputs) = unbounded_channel();
    let job = Job { id, context: checked.context, max_tokens: checked.max_tokens, sampling: Arc::new(sampling), sink };
    state.jobs.send(job).map_err(|_| ApiError::unavailable("the prompt stage has stopped"))?;

    let prompt_tokens = match outputs.recv().await {
        Some(Output::Accepted { prompt_tokens }) => prompt_tokens,
        Some(Output::Failed(f)) => return Err(f.into()),
        Some(other) => return Err(ApiError::internal(format!("unexpected first output {other:?}"))),
        None => return Err(ApiError::unavailable("the pipeline has stopped")),
    };
    let meta = Meta { id: format!("chatcmpl-{}", id.0), created: now(), model: model.name.clone(), prompt_tokens };
    tracing::debug!(request = id.0, prompt_tokens, stream = checked.stream, "accepted");
    if checked.stream {
        Ok(stream_response(meta, outputs, checked.include_usage))
    } else {
        collect_response(meta, outputs).await
    }
}

/// Refuses what the pipeline cannot honour, and shapes the template's input.
fn check(req: ChatRequest, model: &ModelInfo) -> Result<Checked, ApiError> {
    if req.n.is_some_and(|n| n != 1) {
        return Err(ApiError::invalid("only `n` = 1 is supported"));
    }
    let has_stop = match &req.stop {
        None | Some(Value::Null) => false,
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(_) => true,
    };
    if has_stop {
        return Err(ApiError::invalid("`stop` is not supported yet"));
    }
    if req.logprobs == Some(true) {
        return Err(ApiError::invalid("`logprobs` is not supported yet"));
    }
    if req.messages.is_empty() {
        return Err(ApiError::invalid("`messages` must not be empty"));
    }
    let temperature = req.temperature.unwrap_or(model.default_temperature);
    if !(temperature.is_finite() && temperature >= 0.0) {
        return Err(ApiError::invalid(format!("`temperature` must be >= 0, got {temperature}")));
    }
    let top_p = req.top_p.unwrap_or(model.default_top_p);
    if !(top_p > 0.0 && top_p <= 1.0) {
        return Err(ApiError::invalid(format!("`top_p` must be in (0, 1], got {top_p}")));
    }
    let max_tokens = req.max_completion_tokens.or(req.max_tokens);
    if max_tokens == Some(0) {
        return Err(ApiError::invalid("`max_tokens` must be at least 1"));
    }
    let messages = req.messages.into_iter().enumerate().map(|(i, m)| normalize_message(i, m)).collect::<Result<Vec<_>, _>>()?;

    // Switches first, so they cannot replace the conversation itself.
    let mut context = req.chat_template_kwargs.unwrap_or_default();
    context.insert("messages".into(), Value::Array(messages));
    match req.tools {
        Some(tools) if !tools.is_empty() => {
            context.insert("tools".into(), Value::Array(tools));
        }
        _ => {
            context.remove("tools");
        }
    }
    context.insert("add_generation_prompt".into(), Value::Bool(true));
    Ok(Checked {
        context,
        max_tokens,
        temperature,
        top_p,
        seed: req.seed,
        stream: req.stream.unwrap_or(false),
        include_usage: req.stream_options.and_then(|o| o.include_usage).unwrap_or(false),
    })
}

/// Message `i` as the template takes it: an object with a string `role`;
/// text-only content; tool-call `arguments` as an object — the API sends them
/// as a JSON string, chat templates iterate them (vLLM converts the same way).
fn normalize_message(i: usize, mut message: Value) -> Result<Value, ApiError> {
    let Value::Object(m) = &mut message else {
        return Err(ApiError::invalid(format!("messages[{i}] must be an object")));
    };
    if !matches!(m.get("role"), Some(Value::String(_))) {
        return Err(ApiError::invalid(format!("messages[{i}].role must be a string")));
    }
    if let Some(Value::Array(parts)) = m.get("content") {
        for part in parts {
            if part.get("type").and_then(Value::as_str) != Some("text") || !part.get("text").is_some_and(Value::is_string) {
                return Err(ApiError::invalid(format!("messages[{i}].content: only text parts are supported")));
            }
        }
    }
    if let Some(Value::Array(calls)) = m.get_mut("tool_calls") {
        for call in calls {
            let Some(arguments) = call.get_mut("function").and_then(|f| f.get_mut("arguments")) else { continue };
            if let Value::String(text) = arguments {
                let parsed: Value = serde_json::from_str(text)
                    .map_err(|e| ApiError::invalid(format!("messages[{i}]: tool call arguments are not valid JSON: {e}")))?;
                if !parsed.is_object() {
                    return Err(ApiError::invalid(format!("messages[{i}]: tool call arguments must be a JSON object")));
                }
                *arguments = parsed;
            }
        }
    }
    Ok(message)
}

/// What every reply for one request repeats.
struct Meta {
    id: String,
    created: u64,
    model: String,
    prompt_tokens: usize,
}

fn usage(prompt_tokens: usize, completion_tokens: usize) -> Value {
    json!({"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens, "total_tokens": prompt_tokens + completion_tokens})
}

/// The API's `finish_reason`; a request that did not run to an end is an error.
fn finish_reason(reason: &FinishReason) -> Result<&'static str, ApiError> {
    match reason {
        FinishReason::StopToken => Ok("stop"),
        FinishReason::Length => Ok("length"),
        FinishReason::Cancelled => Err(ApiError::internal("the request was cancelled")),
        FinishReason::Shutdown => Err(ApiError::unavailable("the server is shutting down")),
        FinishReason::Failed(message) => Err(ApiError::internal(message.clone())),
    }
}

async fn collect_response(meta: Meta, mut outputs: UnboundedReceiver<Output>) -> Result<Response, ApiError> {
    let mut text = String::new();
    loop {
        match outputs.recv().await {
            Some(Output::Text(t)) => text.push_str(&t),
            Some(Output::Finished { reason, completion_tokens }) => {
                let body = json!({
                    "id": meta.id,
                    "object": "chat.completion",
                    "created": meta.created,
                    "model": meta.model,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": finish_reason(&reason)?}],
                    "usage": usage(meta.prompt_tokens, completion_tokens),
                });
                return Ok(Json(body).into_response());
            }
            Some(Output::Failed(f)) => return Err(f.into()),
            Some(Output::Accepted { .. }) => {}
            None => return Err(ApiError::internal("the pipeline dropped the request")),
        }
    }
}

fn stream_response(meta: Meta, outputs: UnboundedReceiver<Output>, include_usage: bool) -> Response {
    let chunks = Chunks { meta, outputs, include_usage, started: false, queued: VecDeque::new(), done: false };
    let stream = futures_util::stream::unfold(chunks, |mut c| async move { c.next().await.map(|e| (Ok::<_, Infallible>(e), c)) });
    Sse::new(stream).keep_alive(KeepAlive::default()).into_response()
}

/// The SSE body: a role chunk, a chunk per text delta, a finish chunk, the
/// usage chunk if asked for, then `[DONE]`. A failure after the stream has
/// started arrives as an `error` object in place of the finish chunk.
struct Chunks {
    meta: Meta,
    outputs: UnboundedReceiver<Output>,
    include_usage: bool,
    started: bool,
    queued: VecDeque<Event>,
    done: bool,
}

impl Chunks {
    async fn next(&mut self) -> Option<Event> {
        loop {
            if let Some(event) = self.queued.pop_front() {
                return Some(event);
            }
            if self.done {
                return None;
            }
            if !self.started {
                self.started = true;
                return Some(self.chunk(json!({"role": "assistant", "content": ""}), None));
            }
            match self.outputs.recv().await {
                Some(Output::Text(t)) => return Some(self.chunk(json!({"content": t}), None)),
                Some(Output::Finished { reason, completion_tokens }) => match finish_reason(&reason) {
                    Ok(finish) => {
                        let mut tail = vec![self.chunk(json!({}), Some(finish))];
                        if self.include_usage {
                            tail.push(self.usage_chunk(completion_tokens));
                        }
                        self.end_with(tail);
                    }
                    Err(e) => self.end_with(vec![e.event()]),
                },
                Some(Output::Failed(f)) => self.end_with(vec![ApiError::from(f).event()]),
                Some(Output::Accepted { .. }) => {}
                None => self.end_with(vec![ApiError::internal("the pipeline dropped the request").event()]),
            }
        }
    }

    /// Queues `tail` and `[DONE]`; nothing follows.
    fn end_with(&mut self, tail: Vec<Event>) {
        self.queued.extend(tail);
        self.queued.push_back(Event::default().data("[DONE]"));
        self.done = true;
    }

    fn chunk(&self, delta: Value, finish_reason: Option<&str>) -> Event {
        let body = json!({
            "id": self.meta.id,
            "object": "chat.completion.chunk",
            "created": self.meta.created,
            "model": self.meta.model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        });
        Event::default().data(body.to_string())
    }

    fn usage_chunk(&self, completion_tokens: usize) -> Event {
        let body = json!({
            "id": self.meta.id,
            "object": "chat.completion.chunk",
            "created": self.meta.created,
            "model": self.meta.model,
            "choices": [],
            "usage": usage(self.meta.prompt_tokens, completion_tokens),
        });
        Event::default().data(body.to_string())
    }
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

// ---- errors ----------------------------------------------------------------

/// An error reply in the OpenAI shape: `{"error": {"message", "type", …}}`.
#[derive(Debug)]
pub(crate) struct ApiError {
    status: StatusCode,
    message: String,
}

impl ApiError {
    fn new(status: StatusCode, message: impl Into<String>) -> Self {
        Self { status, message: message.into() }
    }

    fn invalid(message: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_REQUEST, message)
    }

    fn internal(message: impl Into<String>) -> Self {
        Self::new(StatusCode::INTERNAL_SERVER_ERROR, message)
    }

    fn unavailable(message: impl Into<String>) -> Self {
        Self::new(StatusCode::SERVICE_UNAVAILABLE, message)
    }

    fn body(&self) -> Value {
        let kind = match self.status.as_u16() {
            401 => "authentication_error",
            400..=499 => "invalid_request_error",
            503 => "service_unavailable",
            _ => "internal_server_error",
        };
        json!({"error": {"message": self.message, "type": kind, "param": null, "code": self.status.as_u16()}})
    }

    /// The error as a stream event, for a failure after the stream started.
    fn event(&self) -> Event {
        Event::default().data(self.body().to_string())
    }
}

impl From<Failure> for ApiError {
    fn from(f: Failure) -> Self {
        match f {
            Failure::Invalid(m) => Self::invalid(m),
            Failure::Internal(m) => {
                tracing::warn!(error = %m, "request failed");
                Self::internal(m)
            }
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.status, Json(self.body())).into_response()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model() -> ModelInfo {
        ModelInfo {
            name: "m".into(),
            max_model_len: 100,
            stop_token_ids: Arc::from(vec![1]),
            default_temperature: 0.7,
            default_top_p: 0.9,
            api_key: None,
        }
    }

    fn checked(body: Value) -> Result<Checked, ApiError> {
        check(serde_json::from_value(body).unwrap(), &model())
    }

    #[test]
    fn a_request_becomes_the_template_context() {
        let c = checked(json!({
            "messages": [
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "f", "arguments": "{\"x\": 1}"}}]},
            ],
            "tools": [{"type": "function", "function": {"name": "f"}}],
            "max_tokens": 5,
            "stream": true,
            "stream_options": {"include_usage": true},
            "chat_template_kwargs": {"enable_thinking": false, "messages": "ignored"},
        }))
        .unwrap();
        assert_eq!(c.context["messages"][1]["tool_calls"][0]["function"]["arguments"], json!({"x": 1}));
        assert_eq!(c.context["enable_thinking"], json!(false));
        assert_eq!(c.context["add_generation_prompt"], json!(true));
        assert!(c.context["tools"].is_array());
        assert_eq!((c.max_tokens, c.temperature, c.top_p, c.stream, c.include_usage), (Some(5), 0.7, 0.9, true, true));
    }

    #[test]
    fn unsupported_or_malformed_requests_are_refused() {
        let user = json!([{"role": "user", "content": "q"}]);
        for (body, needle) in [
            (json!({"messages": user, "n": 2}), "`n`"),
            (json!({"messages": user, "stop": ["x"]}), "`stop`"),
            (json!({"messages": user, "logprobs": true}), "`logprobs`"),
            (json!({"messages": []}), "empty"),
            (json!({"messages": user, "max_tokens": 0}), "max_tokens"),
            (json!({"messages": user, "top_p": 0}), "top_p"),
            (json!({"messages": [{"content": "q"}]}), "role"),
            (json!({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]}), "text parts"),
            (json!({"messages": [{"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": "{"}}]}]}), "not valid JSON"),
        ] {
            let e = checked(body).err().unwrap_or_else(|| panic!("accepted; wanted {needle}"));
            assert_eq!(e.status, StatusCode::BAD_REQUEST);
            assert!(e.message.contains(needle), "{} lacks {needle}", e.message);
        }
        // An empty `stop` is the same as none.
        assert!(checked(json!({"messages": user, "stop": []})).is_ok());
    }

    #[test]
    fn api_key_comparison() {
        assert!(constant_time_eq(b"secret", b"secret"));
        assert!(!constant_time_eq(b"secret", b"secreT"));
        assert!(!constant_time_eq(b"secret", b"secret!"));
    }
}
