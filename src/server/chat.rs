//! `velos-server <model_dir> --chat`: the same pipeline as the HTTP API, fed
//! from the console instead — a line is a user message, the reply streams
//! back as it decodes. Completed user and assistant turns are kept and sent
//! again with each new message.
//!
//! `/system TEXT` sets the system message, `/reset` forgets the conversation,
//! `/exit` (or Ctrl-D) quits. A line ending in `\` continues on the next one.

use std::io::{self, BufRead, Write};
use std::sync::Arc;
use std::sync::mpsc::Sender;
use std::time::Instant;

use serde_json::{Map, Value, json};

use super::api::ModelInfo;
use super::pipeline::{Failure, Job, Output};
use super::{ServerError, ServerResult};
use crate::scheduler::FinishReason;
use crate::scheduler::types::{RequestId, SamplingParams};

pub(crate) fn run(jobs: Sender<Job>, model: &ModelInfo) -> ServerResult<()> {
    let io_err = |e: io::Error| ServerError(format!("console: {e}"));
    let mut lines = io::stdin().lock().lines();
    let mut system: Option<String> = None;
    let mut history: Vec<Value> = Vec::new();
    eprintln!(
        "velos chat · {} · /system TEXT, /reset, /exit (Ctrl-D quits)",
        model.name
    );
    for id in 0u64.. {
        let Some(input) = read_message(&mut lines).map_err(io_err)? else {
            break;
        };
        match input.trim() {
            "" => continue,
            "/exit" | "/quit" => break,
            "/reset" => {
                history.clear();
                eprintln!("(conversation cleared)");
                continue;
            }
            cmd if cmd.starts_with("/system") => {
                let text = cmd["/system".len()..].trim();
                system = (!text.is_empty()).then(|| text.to_string());
                eprintln!("(system message {})", if system.is_some() { "set" } else { "cleared" });
                continue;
            }
            _ => {}
        }

        let mut messages: Vec<Value> = system
            .iter()
            .map(|s| json!({"role": "system", "content": s}))
            .collect();
        messages.extend(history.iter().cloned());
        let user = json!({"role": "user", "content": input});
        messages.push(user.clone());
        let mut context = Map::new();
        context.insert("messages".into(), Value::Array(messages));
        context.insert("add_generation_prompt".into(), Value::Bool(true));

        let sampling = SamplingParams {
            temperature: model.default_temperature,
            top_p: model.default_top_p,
            seed: id,
            stop_token_ids: model.stop_token_ids.clone(),
            logprobs: None,
        };
        let (sink, mut outputs) = tokio::sync::mpsc::unbounded_channel();
        let job = Job { id: RequestId(id), context, max_tokens: None, sampling: Arc::new(sampling), sink };
        jobs.send(job)
            .map_err(|_| ServerError("the prompt stage has stopped".into()))?;

        let started = Instant::now();
        let (mut reply, mut prompt_tokens) = (String::new(), 0);
        let mut stdout = io::stdout();
        loop {
            match outputs.blocking_recv() {
                Some(Output::Accepted { prompt_tokens: n }) => prompt_tokens = n,
                Some(Output::Text(t)) => {
                    print!("{t}");
                    stdout.flush().map_err(io_err)?;
                    reply.push_str(&t);
                }
                Some(Output::Finished { reason, completion_tokens }) => {
                    println!();
                    let secs = started.elapsed().as_secs_f64();
                    eprintln!(
                        "[{} · {prompt_tokens} prompt + {completion_tokens} completion tokens · {secs:.2}s]",
                        reason_name(&reason)
                    );
                    if matches!(reason, FinishReason::StopToken | FinishReason::Length) {
                        history.push(user);
                        history.push(json!({"role": "assistant", "content": reply}));
                    }
                    break;
                }
                Some(Output::Failed(Failure::Invalid(m) | Failure::Internal(m))) => {
                    if !reply.is_empty() {
                        println!();
                    }
                    eprintln!("error: {m}");
                    break;
                }
                None => return Err(ServerError("the pipeline has stopped".into())),
            }
        }
    }
    Ok(())
}

/// The next message, joining lines that end in `\`; `None` at end of input.
fn read_message(lines: &mut impl Iterator<Item = io::Result<String>>) -> io::Result<Option<String>> {
    eprint!("> ");
    let mut message = String::new();
    loop {
        let Some(line) = lines.next().transpose()? else {
            return Ok((!message.is_empty()).then_some(message));
        };
        match line.strip_suffix('\\') {
            Some(head) => {
                message.push_str(head);
                message.push('\n');
                eprint!(". ");
            }
            None => {
                message.push_str(&line);
                return Ok(Some(message));
            }
        }
    }
}

fn reason_name(reason: &FinishReason) -> String {
    match reason {
        FinishReason::StopToken => "stop".into(),
        FinishReason::Length => "length".into(),
        FinishReason::Cancelled => "cancelled".into(),
        FinishReason::Shutdown => "shutdown".into(),
        FinishReason::Failed(m) => format!("failed: {m}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backslash_continues_a_message() {
        let mut lines = ["first \\", "second", "next"].into_iter().map(|s| Ok(s.to_string()));
        assert_eq!(read_message(&mut lines).unwrap().as_deref(), Some("first \nsecond"));
        assert_eq!(read_message(&mut lines).unwrap().as_deref(), Some("next"));
        assert_eq!(read_message(&mut lines).unwrap(), None);
    }
}
