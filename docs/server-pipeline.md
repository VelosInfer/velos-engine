# Server 流水线:线程与队列模型

OpenAI 兼容的 HTTP 服务 (`src/server/`) 把一次请求横跨"异步"和"同步"两个
世界:axum 的 async handler 负责收发 HTTP,三个同步线程负责文本前处理、调度和
解码。各环之间用通道 (channel) 串成单向流水线。

## 线程

- **HTTP(异步)**:tokio 多线程运行时上的 axum handler(`mod.rs` 的 `run`)。
  每个请求一个 async 任务。
- **velos-prompt(同步)**:`PromptStage::run` —— 校验、渲染 chat 模板、分词、提交。
- **velos-engine(同步)**:`EngineCore::spawn` 在线程内加载权重、构建模型、KV cache 和
  `ModelRunner`,随后运行 `SchedulerCore(KvContextCache, RunnerWorker, FcfsPolicy)`。
- **velos-output(同步)**:`OutputStage::run` —— 增量解码,按步回传文本。

三个同步线程用 `std::thread` 起(`start_pipeline`)。启动先等待 Engine 初始化成功,
再启动 prompt/output 两侧;初始化失败会直接返回错误。`scheduler_stage` 的 prompt 回显实现
仅在 `#[cfg(test)]` 下供 `start_echo_pipeline` 使用,不进入生产路径。

## 通道

四类通道:三条是进程级的固定管线,一条是每个请求各建一份的回传专线。

- **jobs** — 类型 `std::sync::mpsc`(无界),负载 `Job`
  - 生产者:HTTP handler(`state.jobs.send`)
  - 消费者:prompt 线程(`for job in jobs`)
  - 接收端阻塞:**阻塞**(普通线程 `recv`,空队列时线程挂起)
  - 作用:把 shape-check 过的请求交给文本前处理;`sink` 夹在 `Job` 里一并送入。

- **commands** — 类型 `std::sync::mpsc`(无界),负载 `SchedulerCommand`
  - 生产者:prompt 线程(`Submit`)、output 线程(`Cancel`)和 pipeline 生命周期管理(`Shutdown`),发送端被 clone
  - 消费者:engine 线程中的 SchedulerCore
  - 接收端阻塞:空闲时**阻塞**,忙时在批次边界读取待处理命令
  - 作用:向调度器提交 / 取消请求,或关闭引擎。

- **events** — 类型 `std::sync::mpsc`(无界),负载 `SchedulerEvent`
  - 生产者:engine 线程中的 SchedulerCore(`Token` / `StepStats` / `Finished` / `CommandRejected`)
  - 消费者:output 线程
  - 接收端阻塞:**阻塞**
  - 作用:把每步的 token 和状态送去解码。

- **sink / outputs** — 类型 `tokio::sync::mpsc::unbounded`,负载 `Output`,**每请求一条**
  - 生产者:prompt 线程(先发 `Accepted`)与 output 线程(`Text` / `Finished` / `Failed`)
  - 消费者:对应的 HTTP handler(`outputs.recv().await`)
  - 接收端阻塞:**非阻塞**(async `recv().await`,空队列时让出任务、不占线程)
  - 作用:把结果回传给发起请求的连接。

说明:四类通道的发送端 `send` 都不阻塞(无界通道,也无需 `.await`),所以同步
线程能投 tokio 通道、异步任务也能投 std 通道。是否阻塞只取决于**接收端**所在的
世界 —— 普通线程用阻塞的 `std mpsc`,async handler 用非阻塞的 `tokio mpsc`。

## 共享状态(非通道)

- **routes** — `Arc<Mutex<HashMap<RequestId, Route>>>`,prompt 与 output 线程共享。
  prompt 在提交前登记 `Route`(存 `sink` + 增量解码器);output 按 `request_id`
  查出 `sink` 回传。解决"结果该寄回哪条 sink"的查找。
- **AppState** — `model` / `jobs` 发送端 / `next_id` 计数器;每请求克隆一份(皆
  为 `Arc` / channel,克隆廉价)。

## 数据流

```text
                        (每请求一条 tokio 回传通道: sink → outputs)
         ┌──────────────────────────────────────────────────────────┐
         │                                                           │
HTTP handler ──jobs(std)──▶ prompt线程 ──commands(std)──▶ engine线程
 (async 任务)            PromptStage::run              SchedulerCore
     ▲                        │ 登记 routes                   │
     │                        │ 先发 Accepted(sink)            │ events(std)
     │                        ▼                               ▼
     └────────────────── output线程 OutputStage::run ◀─────────┘
            sink.send(Text/Finished)  查 routes 取 sink   Cancel ↺ commands
```

一条请求的时间线:

1. handler 建 `sink`/`outputs`,把 `sink` 装进 `Job`,`jobs.send` 投出。
2. prompt 线程取出 → 查特殊 token、渲染模板、编码 → 登记 `Route` → 用 `sink`
   回 `Accepted` → `commands.send(Submit)`。
3. SchedulerCore 规划并分配 KV,RunnerWorker 调 ModelRunner 执行真实 forward 与采样;
   wait 后确认完成,登记可复用前缀、去重,再逐步产出 `events`。
4. output 线程消费 `events`:`Token` 累积解码文本,`StepStats` 一步一次
   `sink.send(Text)`,`Finished` 发 `Finished`。
5. handler 的 `outputs.recv().await` 收到:非流式攒成一个 JSON,流式逐段转 SSE。

## 背压与断连

- 回传通道无界,`send` 不阻塞同步线程(有界通道在满时要么阻塞线程、要么需
  `.await`,而同步线程不能 await)。代价是消费过慢时内存增长。
- 客户端断开表现为 `sink` 关闭:prompt 阶段发现 `sink.is_closed()` 丢弃 job;
  output 阶段 `send` 失败则从 `routes` 移除并 `commands.send(Cancel)`,不拖累其他请求。
- output 线程按 `StepStats` 一步一次发文本,而非每 token 一次;Finished 前还会发送剩余文本。

## 采样与输出

HTTP 请求的 `seed` 传到 Scheduler,再由 RunnerWorker 连同已确认的 `output_index` 交给
runner。中间 prefill、前缀复用和历史重算不额外消耗请求随机位置。temperature 为 0 时
greedy;其余请求保持 batch forward / softmax,逐请求发射 sampling,统一取回结果。
Engine token 接口可返回原始 logits 的真实 logprobs;HTTP `logprobs` 选项目前仍明确拒绝,
OutputStage 只负责文本输出,不把尚未支持的概率字段暴露给 API。

## 关闭与控制台会话

`Pipeline` 保留 EngineCore 句柄和 command sender。HTTP 服务返回或 `--chat` 退出时,
显式发送 `Shutdown`,再 `join` engine 线程;Drop 也执行同样的清理。prompt/output 线程
启动中途失败时,已启动的 engine 同样会停止并 join。

不能只依赖前端 jobs sender 被丢弃:output 线程也持有用于 Cancel 的 commands sender,
会让空闲 engine 继续等待。PromptStage 在 jobs 通道结束时主动发送 Shutdown,
Pipeline 关闭时也显式发送;engine 退出后 events 关闭,OutputStage 将剩余 routes 报告为失败。

`--chat` 使用相同的真实 pipeline。成功以 StopToken 或 Length 结束后,同时将 user 输入和
assistant 回复写入会话历史,下一轮模板会包含完整对话;失败的回复不作为成功历史追加。
