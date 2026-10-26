//! 主循环外层：命令处理、请求结束与失败清理（设计文档 §3、§8）。

use std::sync::mpsc::{Receiver, RecvError, Sender, TryRecvError};

use super::{FinishReason, SchedulerCommand, SchedulerCore, SchedulerEvent, step::StepOutcome};
use crate::scheduler::{
    request::{QueueState, RequestRuntime},
    types::{GenerationRequest, InterfaceResult, PromptInput, RequestId, TokenId},
};

/// 事件接收端断开时返回 Err：Core 停止新执行并清理（§3.3）。
pub(super) fn send(events: &Sender<SchedulerEvent>, event: SchedulerEvent) -> InterfaceResult<()> {
    events
        .send(event)
        .map_err(|_| "scheduler event receiver disconnected".into())
}

/// 处理一条命令后是否继续运行。
enum Flow {
    Continue,
    Shutdown,
}

impl SchedulerCore<'_> {
    pub(super) fn run_loop(
        &mut self,
        commands: &Receiver<SchedulerCommand>,
        events: &Sender<SchedulerEvent>,
    ) -> InterfaceResult<()> {
        loop {
            // 批次边界：先处理已排队的命令。
            loop {
                match commands.try_recv() {
                    Ok(c) => {
                        if let Flow::Shutdown = self.handle(c, events)? {
                            return self.shutdown(events);
                        }
                    }
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => return self.shutdown(events),
                }
            }
            match self.step(events)? {
                StepOutcome::Executed => {}
                // 无可执行工作：阻塞等待命令，不忙轮询。
                StepOutcome::Idle => match commands.recv() {
                    Ok(c) => {
                        if let Flow::Shutdown = self.handle(c, events)? {
                            return self.shutdown(events);
                        }
                    }
                    Err(RecvError) => return self.shutdown(events),
                },
            }
        }
    }

    fn handle(
        &mut self,
        command: SchedulerCommand,
        events: &Sender<SchedulerEvent>,
    ) -> InterfaceResult<Flow> {
        match command {
            SchedulerCommand::Submit(req) => self.submit(req, events)?,
            SchedulerCommand::ProvidePrompt {
                request_id,
                token_ids,
            } => self.provide_prompt(request_id, token_ids, events)?,
            SchedulerCommand::Cancel(id) => {
                if self.state.requests.contains_key(&id) {
                    self.finish(id, FinishReason::Cancelled, events)?;
                }
            }
            SchedulerCommand::Shutdown => return Ok(Flow::Shutdown),
        }
        Ok(Flow::Continue)
    }

    fn submit(
        &mut self,
        req: GenerationRequest,
        events: &Sender<SchedulerEvent>,
    ) -> InterfaceResult<()> {
        let id = req.request_id;
        if let Err(message) = validate_submit(&req) {
            return reject(events, id, message);
        }
        if self.state.requests.contains_key(&id) {
            return reject(events, id, "request id is already active".into());
        }
        let (tokens, queue) = match req.prompt {
            PromptInput::Ready(tokens) => (tokens, QueueState::Admission),
            PromptInput::Pending => (Vec::new(), QueueState::Blocked),
        };
        self.state.queue_mut(queue).push_back(id);
        self.state.requests.insert(
            id,
            RequestRuntime {
                namespace: req.namespace,
                prompt_len: tokens.len(),
                tokens,
                max_new_tokens: req.max_new_tokens,
                sampling: req.sampling,
                queue,
            },
        );
        Ok(())
    }

    fn provide_prompt(
        &mut self,
        id: RequestId,
        token_ids: Vec<TokenId>,
        events: &Sender<SchedulerEvent>,
    ) -> InterfaceResult<()> {
        if token_ids.is_empty() {
            return reject(events, id, "empty prompt".into());
        }
        let Some(req) = self.state.requests.get_mut(&id) else {
            return reject(events, id, "unknown request".into());
        };
        if req.queue != QueueState::Blocked {
            return reject(events, id, "request is not waiting for a prompt".into());
        }
        req.prompt_len = token_ids.len();
        req.tokens = token_ids;
        req.queue = QueueState::Admission;
        self.state.unqueue_from(QueueState::Blocked, id);
        self.state.admission.push_back(id);
        Ok(())
    }

    /// release 请求并发送 Finished。release 失败按 Core 级错误返回（§6.2）。
    pub(super) fn finish(
        &mut self,
        id: RequestId,
        reason: FinishReason,
        events: &Sender<SchedulerEvent>,
    ) -> InterfaceResult<()> {
        self.cache.release(id)?;
        self.worker.release(id);
        self.state.unqueue(id);
        self.state.requests.remove(&id);
        // 释放的容量可能让之前放不下的请求放得下。
        self.state.capacity_blocked = None;
        send(
            events,
            SchedulerEvent::Finished {
                request_id: id,
                reason,
            },
        )
    }

    /// 以 Shutdown 结束其余请求（同步模式下此时没有在途批次）。
    fn shutdown(&mut self, events: &Sender<SchedulerEvent>) -> InterfaceResult<()> {
        for id in self.active_ids() {
            self.finish(id, FinishReason::Shutdown, events)?;
        }
        Ok(())
    }

    /// Core 级失败后尽力清理：能 release 的请求发送 Failed；事件通道断开时只清理。
    pub(super) fn fail_all(&mut self, events: &Sender<SchedulerEvent>, message: &str) {
        for id in self.active_ids() {
            let released = self.cache.release(id).is_ok();
            self.worker.release(id);
            self.state.unqueue(id);
            self.state.requests.remove(&id);
            if released {
                let reason = FinishReason::Failed(message.to_owned());
                let _ = events.send(SchedulerEvent::Finished {
                    request_id: id,
                    reason,
                });
            }
        }
    }

    /// 按 running、admission、blocked 顺序列出活跃请求。
    fn active_ids(&self) -> Vec<RequestId> {
        let s = &self.state;
        s.running
            .iter()
            .chain(&s.admission)
            .chain(&s.blocked)
            .copied()
            .collect()
    }
}

fn reject(
    events: &Sender<SchedulerEvent>,
    request_id: RequestId,
    message: String,
) -> InterfaceResult<()> {
    send(
        events,
        SchedulerEvent::CommandRejected {
            request_id,
            message,
        },
    )
}

/// §3.2 的 Submit 校验。
fn validate_submit(req: &GenerationRequest) -> Result<(), String> {
    if let PromptInput::Ready(t) = &req.prompt
        && t.is_empty()
    {
        return Err("empty prompt".into());
    }
    if req.max_new_tokens == 0 {
        return Err("max_new_tokens must be > 0".into());
    }
    let s = &req.sampling;
    if !s.temperature.is_finite() || s.temperature < 0.0 {
        return Err("temperature must be finite and >= 0".into());
    }
    if !(s.top_p > 0.0 && s.top_p <= 1.0) {
        return Err("top_p must be in (0, 1]".into());
    }
    Ok(())
}
