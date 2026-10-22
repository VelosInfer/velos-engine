# Server 流水线:线程与队列模型

OpenAI 兼容的 HTTP 服务 (`src/server/`) 把一次请求横跨"异步"和"同步"两个
世界:axum 的 async handler 负责收发 HTTP,三个同步线程负责文本前处理、调度和
解码。各环之间用通道 (channel) 串成单向流水线。

## 线程

- **HTTP(异步)**:tokio 多线程运行时上的 axum handler(`mod.rs` 的 `run`)。
  每个请求一个 async 任务。
- **velos-prompt(同步)**:`PromptStage::run` —— 校验、渲染 chat 模板、分词、提交。
- **velos-scheduler(同步)**:当前是 `echo::run` 占位,将来换成 `SchedulerCore`。
- **velos-output(同步)**:`run_output` —— 增量解码,按步回传文本。

三个同步线程用 `std::thread` 起(`start_pipeline`)。

## 通道

四类通道:三条是进程级的固定管线,一条是每个请求各建一份的回传专线。

- **jobs** — 类型 `std::sync::mpsc`(无界),负载 `Job`
  - 生产者:HTTP handler(`state.jobs.send`)
  - 消费者:prompt 线程(`for job in jobs`)
  - 接收端阻塞:**阻塞**(普通线程 `recv`,空队列时线程挂起)
  - 作用:把 shape-check 过的请求交给文本前处理;`sink` 夹在 `Job` 里一并送入。

- **commands** — 类型 `std::sync::mpsc`(无界),负载 `SchedulerCommand`
  - 生产者:prompt 线程(`Submit`)与 output 线程(`Cancel`),发送端被 clone
  - 消费者:scheduler 线程
  - 接收端阻塞:**阻塞**
  - 作用:向调度器提交 / 取消请求。

- **events** — 类型 `std::sync::mpsc`(无界),负载 `SchedulerEvent`
  - 生产者:scheduler 线程(`Token` / `StepStats` / `Finished` / `CommandRejected`)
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
HTTP handler ──jobs(std)──▶ prompt线程 ──commands(std)──▶ scheduler线程
 (async 任务)                run()                        echo / Core
     ▲                        │ 登记 routes                   │
     │                        │ 先发 Accepted(sink)            │ events(std)
     │                        ▼                               ▼
     └────────────────── output线程 run_output() ◀────────────┘
            sink.send(Text/Finished)  查 routes 取 sink   Cancel ↺ commands
```

一条请求的时间线:

1. handler 建 `sink`/`outputs`,把 `sink` 装进 `Job`,`jobs.send` 投出。
2. prompt 线程取出 → 查特殊 token、渲染模板、编码 → 登记 `Route` → 用 `sink`
   回 `Accepted` → `commands.send(Submit)`。
3. scheduler 跑,逐步产出 `events`。
4. output 线程消费 `events`:`Token` 累积解码文本,`StepStats` 一步一次
   `sink.send(Text)`,`Finished` 发 `Finished`。
5. handler 的 `outputs.recv().await` 收到:非流式攒成一个 JSON,流式逐段转 SSE。

## 背压与断连

- 回传通道无界,`send` 不阻塞同步线程(有界通道在满时要么阻塞线程、要么需
  `.await`,而同步线程不能 await)。代价是消费过慢时内存增长。
- 客户端断开表现为 `sink` 关闭:prompt 阶段发现 `sink.is_closed()` 丢弃 job;
  output 阶段 `send` 失败则从 `routes` 移除并 `commands.send(Cancel)`,不拖累其他请求。
- scheduler 一步一次发文本(按 `StepStats`),而非每 token 一次。
