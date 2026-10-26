# 简化版 Scheduler 接口设计（Rust 初版）

本文是本版代码的接口依据。当前已实现同步、关投机的调度循环与默认策略 `FcfsPolicy`（§9）；
异步流水线、投机路径、缓存后端和模型执行适配器尚未实现。
KV 接口已按 `velos-engine` 的 `KvCacheManager` 接缝对齐。
调度模块位于 `src/scheduler/`，只依赖标准库，不依赖 `kv_cache`、`nn` 或 HAL。

## 1. 范围与结构

支持单进程、单 Scheduler、单 Worker、本地同步 KV cache、普通自回归生成、chunked prefill、
prefix reuse、Worker 内部投机解码，以及释放 KV 后重算的抢占。
在途批次数由 `SchedulerConfig::max_inflight_batches` 决定：默认 1 为同步模式，逐批
launch → wait；≥ 2 为异步流水线，Core 在前一批执行期间规划并 launch 下一批（§4.5、§8）。
两种模式共用同一套接口和同一个主循环，同步模式下所有在途相关字段为空。
请求输入是已经分词的 token；Engine 负责 tokenizer 和对外服务。

只有三个核心模块，以及一个由 Scheduler 持有的策略对象：

| 模块 | 职责 |
| --- | --- |
| `SchedulerCore` | 请求历史、三个队列、在途批次队列、主循环、执行顺序、输出发布 |
| `ContextCacheManager` | 可续算上下文查询、页表适配、执行前准备、逻辑确认和释放 |
| `WorkerExecutor` | 解释后端句柄、运行模型、返回采样结果 |
| `SchedulingPolicy` | 持有自己的 Budget 配置，在同一个决定中给出预算、候选顺序和切片大小，或选择抢占 |

```mermaid
flowchart LR
    E[Engine] -->|命令通道| S[SchedulerCore：自持循环]
    S -->|事件通道| E
    S -->|候选与运行时约束| P[SchedulingPolicy]
    P -->|策略 Budget 与工作选择 / 抢占| S
    S -->|lookup / reserve / commit / abort / release| C[ContextCacheManager]
    S -->|batch + opaque reservation| W[WorkerExecutor]
    W -->|InFlight 句柄 / ExecutionReport| S
```

Cache 和 Worker 没有独立的控制面调用链。两者使用匹配的后端适配器解释同进程句柄；
KV 内存访问属于数据面。Scheduler 中不出现 block、page、slot 或设备地址。

本版不拆 Kernel、Coordinator、ContentStore，不提供 Engine 驱动的 `step`，
不定义事务查询、epoch、lease、fence、远端传输、PP 流水线或特殊 context 形态。
投机采用 Worker 内部 draft + verify，不增加 draft 队列或独立模块。
资源管理的简化前提从"execute 返回即访问结束"改为"wait 返回即该批访问结束"：
ContextCacheManager 的 commit / abort / release 只在对应批次 wait 之后调用。

## 2. 请求与三个队列

Scheduler 内部保存一个请求表和三个队列。请求表拥有请求数据，队列只保存 ID：

```text
requests:  HashMap<RequestId, RequestRuntime>
admission: VecDeque<RequestId>   // Preempted 在队首，Waiting 在其后
running:   VecDeque<RequestId>   // Running，保持准入顺序
blocked:   VecDeque<RequestId>   // 等待 Engine 提供 prompt
inflight:  VecDeque<InFlightBatch>  // 已 launch 未 wait，按 launch 顺序；长度 ≤ max_inflight_batches
```

这些是 Core 的私有结构（前四项已在 `request.rs` 实现，`inflight` 随异步模式加入），不作为公共 Rust 类型暴露。每个非终态请求恰好在
admission / running / blocked 之一；`inflight` 记录批次而非请求，同一 running 请求
可以出现在多个在途批次中（异步模式）。`InFlightBatch` 保存 Worker 的 `InFlight`、
ContextCacheManager 的 `CacheReservation`、本批各项规划时的元数据（请求、乐观坐标、`pending_inputs`）。
Prefill / Decode 由逻辑 token 位置计算，不再各建一个队列。

| 触发 | 队列变化 |
| --- | --- |
| `Submit`，prompt 已准备好 | 进入 admission 尾部 |
| `Submit`，prompt 为 Pending | 进入 blocked |
| `ProvidePrompt` | blocked → admission 尾部 |
| reserve 成功，首次准入或恢复 | admission → running |
| 执行后尚未结束 | 留在 running |
| 抢占且 release 成功（只能抢占没有在途批次的请求） | running → admission **队首**，标记为 Preempted |
| reserve 返回 Unsatisfiable | release 后退出队列，发送 Finished { Failed } |
| 停止、长度上限、取消、关闭或失败 | 等该请求在途批次全部 wait / commit 后 release，退出队列，发送 Finished |

每个请求除原始配置、已确认历史和队列状态外，还记录在途批次数与在途输出区间
`pending: PendingTokens`（同步模式恒为 0 与 `[0, 0]`），以及"已结束待清理"标记：
请求在 commit 时判定结束（stop / 长度 / 取消）后，若仍有在途批次，先打标记、不再规划，
其后续在途结果一律视为 discarded，最后一个在途批次 commit 后才 release。

被抢占的请求已经发布过输出，Engine 侧流式响应处于半途；放回队首可避免它排在全部
新请求之后而长期饥饿（与 vLLM V1 `waiting.prepend_request` 一致）。
连续抢占多个时，后被抢占的位于更前面：抢占从 running 尾部（最晚准入者）开始，
因此恢复顺序与原准入顺序一致。

容量不足只表示本批不能执行，不进入 blocked，也不修改请求生命周期。
blocked 初版只处理 prompt 尚未就绪这一种明确依赖，唤醒方只有 Engine。

除上述在途记录外，每个请求只需保存：原始请求配置、完整已确认 token 历史、当前队列状态。
KV 覆盖由 ContextCacheManager 查询，Scheduler 不维护另一套物理容量账本。

## 3. Engine ↔ Scheduler

对应代码：`src/scheduler/scheduler_core/mod.rs`、`src/scheduler/types.rs`。

### 3.1 创建与运行

`SchedulerCore::new(config, cache, worker, policy)` 接收运行配置和三个依赖对象，校验其
静态约束后返回 `InterfaceResult<SchedulerCore>`：
- `prefill_chunk_alignment > 0`；
- `config.max_inflight_batches > 1` 时要求 `WorkerCapabilities::chained_inputs`。

`SchedulerConfig` 有 `max_inflight_batches: NonZeroUsize`（默认 1，同步）与
`speculative: bool`（默认 false）。二者是 Core 的运行模式开关，不是调度策略参数；
Budget 仍由策略持有。`speculative = false` 时不论 Worker 能力如何都只做普通执行。
`SchedulerCore` 是具体结构体而非 trait：只有一个实现，trait 带构造函数没有收益。
请求表与队列为私有字段；尚未实现的模式在 `new` 中拒绝（§9）。
策略通过 `Box<dyn SchedulingPolicy>` 注入，无需 registry、factory 或多种子策略。
Core 在 `speculative` 开启时读取 `WorkerExecutor::capabilities()`，将投机深度上限交给策略；
关闭或为 0 表示仅普通执行。
具体策略对象自己保存 Budget 配置；Scheduler 不通过 `SchedulerConfig` 或 `PolicyInput`
传入 Budget。策略返回的 Run 决定包含本批有效 Budget，Core 只负责校验它的正值、溢出、
对齐、Worker 能力和实际执行扣账，不替策略选择预算。

`SchedulerCore::run(commands, events)` 在执行线程中调用一次。
模型、ContextCacheManager、Worker 和 Core 在该线程内创建；它们不要求 Send，命令与事件通道仍可跨线程。
`SchedulerCore<'runtime>` 允许 Worker 借用 Engine `Model<'runtime>` 的权重，
不强迫模型或权重具有 static 生命周期。
Scheduler 自己等待命令、选批、执行、收结果、更新历史并发送事件。
Engine 不接触 BatchPlan、reservation、执行报告和 commit。

初版用标准库 `std::sync::mpsc` 通道，命令发送不会等待当前模型执行完成。
`run` 在批次边界（每次规划前）处理命令；没有在途批次且无可执行工作时阻塞在命令接收，
有在途批次时转去 wait 最早的批次，不做忙轮询。
本版接受标准库无界事件通道，不另外设计背压协议。

### 3.2 命令

| `SchedulerCommand` | 含义 |
| --- | --- |
| `Submit(GenerationRequest)` | 提交请求；prompt 可为 Ready 或 Pending |
| `ProvidePrompt { request_id, token_ids }` | 补齐 blocked 请求的输入 |
| `Cancel(request_id)` | 在下一个 batch 边界取消请求；该请求在途批次的结果被丢弃 |
| `Shutdown` | 不再规划新批次；全部在途批次结束后，结束其余请求并退出 |

`GenerationRequest` 包括 ID、cache namespace、prompt、最大生成长度和采样参数。
Ready prompt 与 `ProvidePrompt` 都以 `Vec<TokenId>` 交出所有权，Core 之后在其后原地追加输出。
Engine 在同一个 Core 生命周期内不得复用 RequestId。Ready prompt 必须非空，
`max_new_tokens > 0`；`temperature` 必须有限且非负，`top_p` 必须满足 `0 < top_p <= 1`。
`temperature = 0` 表示 greedy。默认 EOS 由 Engine 放进 `stop_token_ids`。
`logprobs: Option<usize>` 为 Some(k) 时要求每个输出附带所选 token 及前 k 个候选的对数概率。

无效 Submit、重复的活跃 ID、空的 ProvidePrompt 或对非 blocked 请求补输入，返回
`CommandRejected`，不影响原来的活跃请求。取消未知或已结束请求是无操作。
命令通道关闭等同 Shutdown。

### 3.3 事件与取消边界

| `SchedulerEvent` | 含义 |
| --- | --- |
| `Token { request_id, token_id, logprobs }` | 一次已经确认的新输出；logprobs 仅在请求要求时为 Some |
| `Finished { request_id, reason }` | StopToken / Length / Cancelled / Shutdown / Failed |
| `CommandRejected { request_id, message }` | 某条输入命令未被接受 |
| `StepStats(StepStats)` | 每个成功 commit 的批次一条调度指标，在该批 Token / Finished 之后 |

正常运行且清理成功时，每个已接受请求最终恰好一个 Finished；其 Token 按生成顺序排列，
并在 Finished 之前。投机一次确认多个输出时，依次发送多个 Token 事件。
采样出 stop token 时，先发送这个 Token，再以 StopToken 结束；Engine 如需隐藏 EOS，
在展示层处理。同一 token 同时满足 stop 与长度上限时，以 StopToken 为结束原因。
异步模式下事件只在 commit 之后发出，因此顺序与同步模式完全相同；在途批次的结果
不会提前可见。

logprobs 取自目标模型 logits 的 log_softmax，不含 temperature / top_p 处理；
投机时同样来自目标模型验证位置，不来自 draft 模型。

`StepStats` 包含批次请求数、prefill / decode 计算位置数、verified / accepted token 数、
本批形成前的候选访问数、lookup 次数、抢占次数、discarded 请求数、launch 时的在途批次数，
以及调度、执行与实际阻塞等待三段耗时。它是 §5.1 验证指标和异步重叠效果的出口，
只描述逻辑工作量，不含页表或显存细节；Engine 可忽略该事件，不影响请求语义。

Cancel / Shutdown 不打断已 launch 的批次。该批次的有效输出可以先于取消事件出现；
Core 在下一次规划新批次之前处理已排队命令。取消的最坏延迟约为一个 batch 的执行时间
（异步模式下另加至多 `max_inflight_batches - 1` 个已派发批次），主要由长 prefill chunk
决定；需要更低取消延迟时，由策略调小 Budget 的 `prefill_tokens`，不在批次中途插入取消点。
被取消请求仍在途的批次照常 wait / commit，但 Core 不发布其输出；该请求最后一个在途
批次 commit 后才 release 并发送 `Finished { Cancelled }`。

Shutdown 和输入断连都给剩余请求发送 Shutdown 终态。发送事件时若发现接收端断开，
Core 停止新执行、等在途批次结束、清理资源并让 run 返回错误。空闲时标准库通道不能主动
探测事件接收端断开，Engine 放弃事件接收时也应关闭全部命令发送端。若 run 返回 Err 或
事件通道异常关闭，Engine 将尚未收到 Finished 的请求统一视为失败，不再等待逐请求终态。

## 4. 上下文与 KV 的最小语义

### 4.1 输入内容

`TokenContext<'a>` 是借用视图：`namespace: &CacheNamespace`、`prompt_len`、`token_ids: &[TokenId]`。
token 序列是 prompt 加已确认输出，`0 < prompt_len <= token_ids.len()`；不包含在途批次
将产出的 token（见 §4.5）。
历史由 Scheduler 以 `Vec<TokenId>` 持有并原地追加，摊还 O(1)；不再每步把整段历史
拷贝成新的 `Arc<[TokenId]>`。视图只存在于一次 lookup、reserve 或 launch 调用期间；
Worker 须在 launch 返回前把所需 token 拷入自有缓冲区，因此 Core 在 commit 之后追加
历史不会与仍在途的批次冲突。Cache / Worker 若需跨调用保留内容（如前缀索引键），
自行拷贝所需部分。不引入内容注册、增量镜像或 ContentAck。
草稿 token 只存在于 Worker 内部状态，不放进 TokenContext 或请求历史。

`CacheNamespace` 由 Engine 保证隔离不同模型权重版本、adapter、位置语义及必要的租户域。
同一 namespace 内，ContextCacheManager 必须比较实际 token 前缀或使用可验证的内容索引。
仅凭 RequestId、序列长度或 token 区间不能判定 prefix 命中。

### 4.2 四个计数不混用

| 事实 | 权威方 | 含义 |
| --- | --- | --- |
| 已确认输出历史 | Scheduler | 已发送输出的逻辑历史，抢占时保留 |
| 已预留目标 `KvPageTable.tokens()` | `KvCacheManager` | reserve 成功即推进，不能据此认为模型已算完 |
| 在途前沿 | `ContextCacheManager` | 有效前沿加上全部在途批次的预留（乐观坐标）；reserve 推进，commit / abort 回收 |
| 有效前沿 `ready_tokens` | `ContextCacheManager` | 所有缓存类型可以共同续算的位置，执行完成且 commit 后才推进 |

同步模式下在途前沿与有效前沿在规划时相同；异步模式下两者之差即在途部分。
Scheduler 侧对应的是每个请求的 `pending: PendingTokens`（§4.5），只记个数区间，
不记位置。

ContextCacheManager 内部持有请求页表和有效前沿。lookup 返回 `ContextCoverage { ready_tokens }`，
不能直接返回页表 tokens，也不能返回内容索引的 matched 长度。
对共享前缀，返回可采用路径的 `reuse_frontier(path).joint()`；某些类型没有有效快照时
joint 可以为 0。本版不向 Scheduler 暴露 per_pool 深度。

初版仍只实现普通自回归 KV，普通 KV 的前沿代表连续前缀；接口名称不再承诺所有后端都
逐位置保存完整历史。Rolling / compressed 的实际执行支持留待后续。

初版不缓存末位 logits。Core 的 lookup 上限是 `known_tokens - 1`。
共享前缀必须选择不超过这个上限的合法路径 / 节点边界，不能把一个较大的 joint 简单
取 min 后假称后端可以 adopt。整页复用可能少命中一段，尾部重算即可。
例如长度 8 的 prompt，若共享节点粒度为 4，合法上限为 7，则只复用到 4。
已由当前请求持有的有效前沿不需要重新 adopt；正常生成时它本就不超过该上限。
已有页表的请求只返回自有 ready_tokens，无页表时才查询共享路径；初版不做活跃页表升级。

重算从当前 ready_tokens 开始，读取 Scheduler 保存的历史。
没有追平已知序列的 chunk 只补上下文；追平时才采样一个新输出，不重新发布历史 token。

### 4.3 WorkItem 与切片约束

```text
context.token_ids = prompt + 已确认输出
N                 = context.token_ids.len()
L                 = N + pending_inputs.max     // 乐观长度；同步模式 L == N
start             = 在途前沿（同步模式即 lookup.ready_tokens）
token forward     = [start, end)，0 <= start < end <= L
```

pending 非空时只允许 `[L - 1, L)`（稳态 decode，见 §4.5）。以下规则按乐观坐标叙述；
同步模式下 `L == N`，与原同步语义完全一致。

后端为计算范围提供 KV 读写视图。普通模式预留到 end；投机模式额外预留到 end + k，
其中 k 是 Core 最终允许的草稿上限。end 始终不超过 L，超出序列的草稿由 Worker
填充到后端私有写区，不向 Core 提供占位 token。所有长度加法必须检查溢出。

ContextCacheManager 的 constraints() 返回 CacheConstraints { prefill_chunk_alignment }，值大于零。
适配器从各池 token 粒度的 LCM 派生一次；Core / Policy 不接触 page_tokens 或 page ID。
Core 在 Budget 截短后，对 end < prompt_len 的 prefill 中间边界向下对齐。
若对齐后 end <= start，本批跳过该候选；最终 prompt 尾段和 decode / 历史输出回放
允许离格，ContextCacheManager 只在合法完整边界捕获共享前缀，离格尾部保持私有。

end == L 时必须带 SampleRequest，否则不采样、返回空输出序列。
SampleRequest 包括采样参数、已确认输出数 output_index、remaining_output_tokens 和 DecodeMode。
remaining_output_tokens 是 max_new_tokens 减去已确认输出数再减去 `pending_inputs.max`，
必须大于零。

### 4.4 投机范围与最终输出

DecodeMode 有 Normal 和 Speculative { max_draft_tokens } 两种。
为保持初版简单，只在稳态 decode（已有输出且 start == L - 1）启用投机。
prefill、重算 chunk，以及重算追平的本次执行使用 Normal；下一轮再允许投机。

Worker 内部生成至多 k 个草稿，目标模型计算最后一个已知 token 与草稿位置，
完成接受 / 拒绝验证。草稿可以不足 k，也可以退化为普通执行。
采样验证须保持目标模型分布，greedy 时保持目标模型选择，不能直接把草稿当作确认输出。
本版不规定 draft 模型算法或内部缓存结构，不增加 DraftExecutor 接口。

RequestExecutionResult 返回：

- accepted_tokens：最终可追加的 token 序列，包含接受的草稿以及 replacement / bonus。
- verified_tokens：目标模型实际计算的位置数，包括被拒绝的验证位置；不含 draft 模型成本。

Worker 在报告前按 remaining_output_tokens 截短，并在首个 stop token（含）处结束。
Core 再校验长度和 stop 边界；不接受 stop 之后的 token，也不自行修改合法报告。
无采样时 accepted_tokens 为空；Normal 恰好一个；投机为 1 到实际验证草稿数 + 1 个。

对有采样的结果统一采用以下 KV 合同：

```text
m = accepted_tokens.len() >= 1
最大可保留 KV 前沿 = end + m - 1
新的已知序列长度   = N + m
```

最后一个输出统一留到下一轮计算；即便提前 stop 导致该 token 的 KV 实际存在，也不把它
算入可保留前沿。这样无需额外公开 accepted draft 数或补采类型。
无采样时最大可保留前沿就是 end。

例：N=10、start=9、k=3，预留并验证到 13。若接受两个草稿再补采一个 token，m=3，
新历史长度为 13，但只保留 KV 到 12；若第一个草稿就被拒绝，m=1，只保留到 10。
被拒绝、多算以及最终输出位置之后的 KV 都不能进入有效前沿或共享前缀索引。

SampleRequest.output_index 以本轮执行前已确认输出数为基准；本轮接受的多 token
按逻辑位置使用随机序列。接受检验、拒绝重采及 bonus 的随机过程由 Worker 管理。
草稿重试或 KV 回放不重复发布输出。Worker 如保留跨调用的 draft 状态，必须自行校验其与
当前历史一致并清理失效状态；Core 在请求 release 后调用 `WorkerExecutor::release(id)`。

### 4.5 异步模式：在途输出与乐观坐标

`max_inflight_batches ≥ 2` 时，Core 在第 N 批执行期间规划第 N+1 批。第 N+1 批中
继续 decode 的请求，其输入是第 N 批尚未返回的输出。处理方式与 vLLM V1 async scheduling
一致：Core 只记录个数，具体 token 留在设备上由 Worker 接入。

**在途输出区间。** 每个请求维护 `pending: PendingTokens { min, max }`，为其全部在途批次
将产出的输出个数区间之和。同一组 token 是下一批的输入，因此 `Candidate.pending_outputs`
与 `WorkItem.pending_inputs` 用同一类型、取相同的值：

| 在途批次的该项 | 贡献 |
| --- | --- |
| 不采样（prefill 中间 chunk） | `[0, 0]` |
| Normal 采样 | `[1, 1]` |
| 投机深度 k | `[1, 1 + k]` |

规划时置入，wait / commit 后按实际结果移除。同步模式下规划时恒为 `[0, 0]`。

**乐观坐标。** 设已确认长度为 N，下一批按乐观长度 `L = N + pending.max` 规划：

```text
WorkItem.pending_inputs = pending
WorkItem.token_range    = [L - 1, L)           // pending 非空时必为稳态 decode
预留上限                = L + k'               // k' 为本批投机深度（Normal 为 0）
实际坐标                = 乐观坐标 − (pending.max − 实际在途输出数)
```

非投机在途时 `min == max`，乐观坐标即实际坐标。投机在途时实际坐标只有第 N 批执行完
才知道：Worker 在设备上读取第 N 批的接受数，修正位置、序列长度与 slot mapping，再执行
第 N+1 批；CPU 不等待。预留按上限，实际写入更少，多余部分在 commit 时裁掉。被拒绝位置
残留的 KV 会被按实际位置写入的数据覆盖，或因位于有效长度之后而不可见。

**可规划条件。** Core 只为满足以下条件的请求规划下一批，否则 `Candidate.schedulable = false`：

- 每个在途批次中该请求都是采样项（不能在 prefill 中间 chunk 之后接续，避免依赖未完成的 prompt）；
- 若 `pending.min < pending.max`（在途投机），要求 `WorkerCapabilities::optimistic_positions`；
  不支持时该请求等前一批 wait 后再规划，即对它退回逐批同步，其他请求不受影响；
- 剩余输出数按 `pending.max` 保守扣除后仍大于 0；`k'` 取值同 §5，并额外受该保守余量限制，
  保证即使在途批次全部接受也不会越过 `max_new_tokens`；
- 请求未被判定结束（stop / 长度 / 取消后只等在途批次清理，见 §2）。

以上均为暂时状态，不改变队列；相关在途批次 wait 后可能恢复为可规划。
同步模式下请求没有在途批次，`schedulable` 恒为 true。

**结果作废。** 第 N 批 commit 时若某请求结束（stop / 长度 / 取消），它在第 N+1 批中的
计算无效。Worker 已知该请求在第 N 批停止时，在第 N+1 批的结果中标 `discarded`；
Core 同时以自身记录为准：commit 时已判定结束的请求，其后续在途结果一律按 discarded
处理，不发布、不保留 KV，并计入 `StepStats.discarded_requests`。

**随机序列。** `SampleRequest.output_index` 是规划时的已确认输出数；实际随机序列位置为
`output_index + 实际在途输出数`，由 Worker 在设备侧得到，保证与同步执行的随机序列一致。

**HAL 依赖。** 乐观坐标要求 attention 能按长度上限 plan：`prepare_paged_prefill` 使用的
host 侧 `qo_indptr_host` / `kv_page_indptr_host` 为上限，kernel 按设备侧 `page_indptr` /
`last_page_len` 的实际值计算并屏蔽多余 tile。稳态投机 decode 每项 query 长度固定为
`1 + k'`，qo 维度不受影响，只有 KV 长度是上限。velos-kernel 的 hal_api 当前约定未写明
"host 侧可为上限"，FlashInfer 封装也尚未验证；确认前 Worker 应报告
`optimistic_positions = false`。

## 5. Budget 与策略模式

对应代码：`src/scheduler/policy.rs`。只有一个策略方法：

```rust,ignore
fn decide(&mut self, input: PolicyInput<'_>) -> SchedulingDecision;
```

输入是 running / admission 的按需只读候选视图 `CandidateSource`（见 §5.1–§5.3）、
CacheConstraints、Worker 投机深度上限、上次 reserve 容量不足的请求 ID，以及当前在途批次数。
blocked 不参与策略扫描。Budget 不属于输入；
它由具体策略对象持有，并在 `Run` 决定中返回本批有效值。
候选包含 ID、prompt 长度、已确认长度、有效前沿 ready_tokens、剩余输出数（已按在途上限
保守扣除），以及在途批次数、在途输出区间和 `schedulable`。同步模式下在途字段恒为空、
`schedulable` 恒为 true，策略无需区分模式。

策略返回以下决定之一：

| 决定 | 含义 |
| --- | --- |
| `Run { budget, selections }` | 返回策略根据自身配置决定的 Budget、顺序、计算上限和 DecodeMode；只能选 `schedulable` 的候选 |
| `Preempt(request_id)` | 选择一个没有在途批次的 running 请求释放 KV；重新查询、重新规划 |
| `Wait` | 当前没有可规划工作；有在途批次时 Core 转去 wait，否则阻塞等待 Engine 命令 |

Budget 保留四项：`total_tokens`、`prefill_tokens`、`decode_tokens`、`max_requests`。
Budget 是具体策略的组成部分，例如 `FcfsPolicy { budget: Budget }`；策略可以根据自己的
配置或内部状态返回固定或动态的本批预算。上层 Scheduler 不另设一个 Budget 再传给策略，
也不把 Budget 放进 PolicyInput。策略仍在一个决定里完成预算比例、排序、切片和抢占。
不再拆 BudgetPolicy、OrderingPolicy、SlicePolicy、PreemptionPolicy 或 BudgetAccountant。

对一个已知 token 范围 [s, e)，prompt 长度为 P，Core 允许的草稿上限为 k（普通模式为 0）：

```text
prefill_charge = max(0, min(e, P) - s)
decode_charge  = (e - s) - prefill_charge + k
total_charge   = e - s + k = prefill_charge + decode_charge
```

整批按最大目标模型工作量预扣并受四项上限约束。重算同样占 forward 预算，prefix 复用不收费。
实际 verified_tokens 不得超过预扣；被拒绝草稿仍消耗计算，不按 accepted 数退费。
Worker 少产生草稿时实际计算可少于上限；本批不重新派发余下预算。
draft 模型计算与其私有缓存成本由 Worker 内部限制，本版不另外建立预算维度。
三个 token 上限可独立设置，并不要求 total 上限等于另两个上限之和。

最后一个 prompt token 的计算记 prefill，并可采出首个输出；采样不额外记一次 forward。
因此 `decode_tokens = 0` 只限制 prompt 之后的位置计算，不额外承诺严格禁止首 token
采样的 StrictPrefill 模式。普通 decode 每请求每批计算一个位置，投机 decode 最多计算 1 + k 个位置；
恢复时可分块回放历史。

WorkSelection.max_tokens 包含已知 token 计算与草稿验证，decode_mode 决定是否申请投机。
Core 先满足已知范围并对齐，只有合法稳态 decode 才给草稿分配余量。
实际 k 取策略上限、Worker 能力、max_tokens 余量、剩余 total / decode Budget、
remaining_output_tokens - 1 的最小值；k 为 0 或不符合稳态条件时降为 Normal。
即将达到输出长度上限时也因此自然降级，不为一定用不到的输出额外验证。
扣账依据最终范围与 k，保证执行不超预算。策略同时决定预算比例、顺序、切片和投机深度。
Budget 按批计算，与在途批次无关：异步模式下每个在途批次各自受本批 Budget 约束，
稳态 decode 的计算量固定为 1 + k，不依赖前一批的实际接受数，因此乐观规划不影响扣账。
未知或重复请求、选择本次 decide 中未获取过或 `schedulable == false` 的候选、零长度选择、
非法 Budget、抢占非 running 或有在途批次的请求属于策略错误，
在 reserve 前拒绝该决定并使 run 返回错误；不需要独立 validator 模块。
因剩余预算无法得到非空范围的候选本批跳过，不改变其队列。
Run 最终必须能生成非空批次；存在可执行（`schedulable`）候选时返回空批次或 Wait 属于策略错误。

未来默认策略先采用 running 优先 + admission FCFS（被抢占请求在 admission 队首）+ chunked prefill。
发生容量不足时优先暂缓新准入、尝试已有 running；必要时选择 running 尾部进行抢占。
该策略已实现为 `FcfsPolicy`（`src/scheduler/fcfs.rs`），目前只产生 Normal。

### 5.1 候选准备与扫描约束

Candidate 只包含 ID 和长度等元数据，不复制 token 历史或 KV。单纯构造候选再遍历的
复杂度仍是 O(running + admission)，但 Cache lookup 还可能涉及内容匹配与前缀索引查询。
策略返回的 Budget 限制本批执行量，不能自动限制发生在策略决策之前的候选准备成本。
因此后续实现须遵守以下规约：

- Core 向 Policy 按需提供只读候选。策略实际访问某个请求时，才由 Core 调用 lookup
  并构造 Candidate；不得每轮先遍历整个 running / admission、全量 lookup 后 collect。
  Policy 仍不直接持有或调用 Cache / Worker，也不修改请求表和队列。
- 策略边获取候选、边选择、边按本节计费规则扣减计划预算。total_tokens 用尽或本批
  max_requests 已满时，停止获取候选，不再为后续请求 lookup。仅 prefill 或 decode
  子预算用尽时，可以继续寻找仍能使用其他预算的候选；Core 最终仍须校验并限制实际用量。
- 默认策略直接按 running 顺序和 admission FCFS 处理，不做全量候选排序。
  跳过暂不可调度请求时可能扫描更多候选；只有策略确实需要全局比较时，才承担全量扫描
  或排序的成本，不能由 PolicyInput 的形态强制所有策略提前扫描完整队列。
- 同一轮决策中，已查询的候选可以暂存供 Core 构造 batch 使用，避免重复 lookup。
  ready_tokens 仍只是提示，由 reserve 最终确认；reserve 失败或抢占后重新规划时，
  重新按需查询，不能复用可能失效的前沿。token 快照和执行项只为最终被选请求准备。

例如 running 有 128 个请求、admission 积压 1 万个请求，本批只需选前 32 个即可用尽
预算时，应处理到预算耗尽就停止，而不是先为全部 10128 个请求准备候选和缓存提示。
后续验证应分别记录候选访问数、lookup 次数及调度耗时，不能仅凭 GPU 推理通常更慢就
假定全量准备没有影响；当前接口声明阶段不承诺具体微秒级耗时。

参考 vLLM V1 的 `vllm/v1/core/sched/scheduler.py::Scheduler.schedule`：它直接从
running / waiting 逐个读取请求，在预算耗尽或准入数量达到上限时停止相应调度，处理到
需要前缀查询的等待请求时才查询缓存；临时列表主要收集本轮已选请求。

### 5.2 按需候选视图 `CandidateSource`

上述规约由 `PolicyInput.candidates: &mut dyn CandidateSource` 表达。视图由 Core 实现，
绑定一次 `decide` 调用：

```rust,ignore
pub trait CandidateSource {
    fn next_running(&mut self) -> Option<Candidate>;   // 按准入顺序
    fn next_admission(&mut self) -> Option<Candidate>; // 被抢占者在前，再按入队顺序
    fn running_tail(&self) -> Option<RequestId>;       // 抢占用，不 lookup
}
```

- 每次 `next_*` 才对该请求调用一次 `lookup` 并构造 Candidate；每个队列只顺序遍历一次。
- 选抢占受害者只需 ID，`running_tail` 不触发 lookup，并跳过有在途批次的请求。
- 在途字段（`inflight_batches`、`pending_outputs`、`schedulable`）来自 Core 自身记录，
  不需要 ContextCacheManager 参与。
- Core 记录本次已获取的候选：`Run.selections` 只能引用其中的请求，构造 batch 时直接
  复用其 ready_tokens，不重复 lookup。重新规划时新建视图，不复用旧结果。
- 视图天然统计候选访问数与 lookup 次数，经 `StepStats` 事件上报，作为 §5.1 的验证指标。

使用 `&mut dyn` 而非泛型迭代器，是因为策略以 `Box<dyn SchedulingPolicy>` 注入，
`decide` 必须保持对象安全。

### 5.3 lookup 失败的隔离

lookup 只读，不分配、不修改页表，因此失败可以按请求隔离，不必整体停机。
`lookup` 返回 `Result<ContextCoverage, LookupError>`，按影响范围分三类：

| 情况 | 例 | 处理 |
| --- | --- | --- |
| 共享前缀路径查询失败 | prefix 索引查询出错 | ContextCacheManager 内部降级为未命中：无自有页表时返回 `ready_tokens = 0`，不返回错误；只损失复用率 |
| `LookupError::Request` | 该请求自有页表与有效前沿不一致 | 视图记下该请求并跳过，继续返回下一个候选 |
| `LookupError::Backend` | 设备丢失、后端内部状态损坏 | 视图记下错误，之后所有 `next_*` 返回 `None` |

错误不交给策略，策略接口保持不可失败；`None` 可能表示队列取完或后端已失败，策略无需
区分。`decide` 返回后 Core 依次处理：

1. 有 Backend 错误：丢弃本次决定，按 §8 Core 级失败处理。
2. 有 Request 错误：逐个 release 该请求、移出队列并发送 `Finished { Failed }`；
   release 失败视为后端错误，升级为第 1 步。
3. 校验并执行本次决定。

初版对 Request 错误直接判 Failed。后续可放宽为先 release 页表、从 0 按历史重算，
再次失败才判 Failed；这需要逐请求重试计数以保证有界，本版不提供。

## 6. Scheduler ↔ ContextCacheManager

对应代码：`src/scheduler/cache.rs`。ContextCacheManager 是 `KvCacheManager` 的薄适配器，不增加独立服务。

| 方法 | 最小合同 |
| --- | --- |
| `constraints()` | 返回逻辑切片对齐约束，构造后保持不变 |
| `lookup(id, context, max_prefix_tokens)` | 返回内容匹配、可实际采用且不超过上限的联合续算前沿；共享路径失败降级为未命中，错误按 `LookupError` 区分请求级 / 后端级（§5.3） |
| `reserve(batch)` | 校验在途前沿、采用 / 扩展请求页表，按乐观上限准备整个 batch 的资源与执行视图；推进在途前沿 |
| `commit(reservation, report)` | 按值消耗句柄，按 reserve 顺序调用；以实际坐标确认 accepted 前缀，裁掉验证尾部，discarded 项不保留；之后 Core 才能发布输出 |
| `abort(reservation)` | 丢弃结果，允许释放本批请求整个页表以清理，无需恢复旧 KV；多批时由后往前 |
| `release(id)` | 解除请求页表持有；只在该请求没有在途批次时调用；物理 reclaim 由 ContextCacheManager 内部按需执行 |

`CacheReservation = Box<dyn Any>` 只保存同进程拥有所有权的后端事实，绑定一个 batch。
Cache 创建它，匹配的 Worker 适配器读取；Scheduler 不解释 payload。
借用 per-forward Frame 的 KvMeta 不放在句柄里，Worker 在 launch 内构造并拷入自有缓冲区。
commit / abort 都按值接收句柄，由类型系统保证每批恰好结束一次；Drop 不能代替两者。
所有 ContextCacheManager 方法返回前完成自己发起的 D2D；失败准备后可能不会调用 Worker，不能依赖
Worker 代为等待。失败清理、abort、release 和 reclaim 前同样先等待相关资源访问结束——
Core 保证这些调用发生在相关批次 wait 之后，因此 ContextCacheManager 不需要 fence。
commit 内 capture 触发的复制也要在 commit 返回前完成。

### 6.1 分配与有效上下文分开

Engine `KvCacheManager::reserve(table, n)` 负责资源准备，成功时即推进 table.tokens。
普通模式目标为 end，投机目标为 end + k；这只是预留上限，不是有效 KV 长度。
ContextCacheManager 另外保存 ready_tokens，只有采用已执行前缀或 Worker 成功且 commit 后才推进。
commit 接收 Core 校验过的 ExecutionReport，按 §4.4 计算可保留前沿；不再整段发布验证范围。
正常路径须将页表裁到可保留前沿，移除多余页面并让尾页之后的位置不可见。
若后端尚不支持安全裁尾，可 release 该请求整张页表并清零 ready_tokens，仍确认 accepted
输出；下一轮按历史重算。此时 commit 成功不承诺保留全部可用 KV，lookup 是下一轮权威。
不能只改 ready_tokens 却留下更长的 table.tokens，否则下次 reserve 前沿会冲突。
准备好 batch 不代表新 KV 已有效，不把 `KvCacheManager::reserve` 或 VMM 物理映射当作逻辑提交。
扩展前必须核对 table.tokens 等于该请求的在途前沿（无在途批次时即 WorkItem.start），
不满足时返回 PrefixChanged 并重新查询，不能对不一致的两个 usize 直接相减。
失败留下的准备状态必须先清理，不能混入下一批。

Ready 后，本批资源在 commit / abort 前不能被回收。
写入不能破坏其他请求或 prefix 节点所持有的数据；整页共享、私有尾页及 Rolling 拷贝
由后端适配器处理，不要求 Scheduler 为此增加快照事务。

### 6.2 失败时释放后重算

`KvCacheManager` 跨 pool 分配失败时，可能留下已分配页而不推进 tokens。
因此 ContextCacheManager 不承诺 allocator 事务或恢复执行前页表。最简单的实现方式是：reserve 任一
请求失败，就 release 本次 batch 所涉及请求的页表（包括失败项的部分分配），清零其有效
前沿，再返回 Unavailable；历史输出不受影响。Core 下一次必须重新 lookup，不能复用旧候选。

Unavailable 指出第一个无法满足的请求及原因：

- PrefixChanged：共享候选路径已失效，重新查询。
- NoCapacity：当前容量不足，可缩批或由策略选择整请求抢占。
- Unsatisfiable：即使该请求独占全部可分配资源也无法满足；Core 直接以 Failed 结束它，
  不交给策略抢占（§8.1）。

commit 是 ContextCacheManager 对执行结果的逻辑确认，不对应 `KvCacheManager` 中一个同名方法，也不是
VMM 的物理 commit。只有有效且属于最终历史的合法范围才可进入 prefix 索引；
捕获内容键使用原 context 加 accepted_tokens，排除拒绝草稿和末位未保留输出。可选的前缀捕获失败
只有在后端已清理新增引用 / 页面并结束复制时，才可降级为放弃本次共享；否则按后端错误处理。
commit 按值接收句柄；失败时返回 `CommitFailure { error, reservation }` 归还句柄，
Core 不发布输出，随后用它 abort，可以丢弃本批所有请求 KV。

release 只归还引用，不能声称显存立即可供其他池分配。ContextCacheManager 在容量压力下释放可驱逐
的 prefix 节点、调用 pool.reclaim，再尝试分配；Core 只决定请求级抢占。
超长上下文、VA 页容量耗尽或多次驱逐 / reclaim 后仍无进展，必须有界失败：
单请求超限返回 Unsatisfiable，不能报告为 NoCapacity 让 Core 无限抢占重试，
也不能 Wait 等待本地同步缓存不会产生的通知。
abort / release 失败时停止派发，尽力清理并让 run 返回 Err。
release 对不存在的页表成功，允许清理路径重复调用。

### 6.3 异步模式下的在途前沿

同一请求可能同时有多个在途批次。ContextCacheManager 为每个请求维护在途前沿，并遵守：

- **reserve**：从在途前沿（乐观坐标）向后扩展页表，推进在途前沿到本批预留上限；
  前一批未 commit 时不得依赖其实际长度。
- **commit**：Core 按 reserve 顺序（FIFO）调用。前序批次均已 commit，因此本批各项的实际
  起点已确定，ContextCacheManager 以实际坐标按 §4.4 计算可保留前沿，并把乐观多预留的部分退回。
  页表裁尾只能裁到"有效前沿与仍在途批次所需范围之并"，不能裁掉后续在途批次正在写的页。
  `discarded` 项不保留任何新 KV；若该请求已结束，后续在途批次也会被标 discarded。
- **abort**：失败时 Core 先 wait 全部在途批次，再按 reserve 的逆序 abort；ContextCacheManager 可整请求
  清零，与 §6.2 一致。
- **release**：只在该请求没有在途批次时调用。抢占、结束、取消都先等在途批次 wait / commit。

同步模式下每个请求至多一个在途批次，以上规则退化为 §6.1、§6.2。

## 7. Scheduler ↔ WorkerExecutor

对应代码：`src/scheduler/worker.rs`。执行拆成派发与等待两步，另有能力查询和逐请求清理：

```rust,ignore
fn capabilities(&self) -> WorkerCapabilities;
fn launch(&mut self, batch: &ExecutionBatch<'_>, reservation: &CacheReservation)
    -> InterfaceResult<InFlight>;
fn wait(&mut self, inflight: InFlight) -> InterfaceResult<ExecutionReport>;
fn release(&mut self, request_id: RequestId);
```

`WorkerCapabilities`：

| 字段 | 含义 | 不支持时 |
| --- | --- | --- |
| `max_draft_tokens` | 投机深度上限 | 0：只有 Normal |
| `chained_inputs` | 能把在途批次的输出留在设备上接入下一批（`pending_inputs` 非空） | 只能同步：`max_inflight_batches > 1` 时 `new` 返回 Err |
| `optimistic_positions` | 能按乐观坐标规划、在设备上用实际接受数修正位置 / 序列长度 / slot mapping（§4.5） | 在途投机请求不规划下一批，对它退回逐批同步 |

**launch** 入队设备工作后即返回。`batch` 与 `reservation` 只在调用期间借用，Worker 须在
返回前把 token、位置、slot mapping 拷入自有缓冲区（pinned / 设备）。返回 Err 表示没有
派发任何工作，Core 随后 abort 该 reservation。`InFlight = Box<dyn Any>` 只有同一 Worker
能解释，按值传给 wait。

**wait** 按 launch 顺序（FIFO）调用。返回时（无论成败）该批 kernel、必要的 prefix adopt /
pool.preserve 拷贝以及所有对 KV 的访问都已结束，使 Core 可以随后 commit、abort 或 release，
无需独立 fence 接口。跨批的设备侧状态可以继续保留，CPU 侧跨批状态在 wait 中更新。
同步模式下 Core 在 launch 后立即 wait。

**为什么等待放在 Worker 上。** 形式上对应 vLLM 的 `AsyncModelRunnerOutput.get_output()`，
但等待由 `worker.wait(handle)` 执行而不是 `handle.wait()`：ngram / suffix 等 CPU 草稿方法
需要在拿到上一批采样结果后于 CPU 侧更新 Worker 状态，wait 需要 `&mut self`；句柄因此可以
只是轻量标识，event 与 pinned 缓冲区由 Worker 统一管理和复用，不需要共享可变状态。
代价是 `Box<dyn Any>` 需要 downcast，句柄交错 Worker 只能在运行时发现（返回 Err）。
以后若 Worker 跨线程 / 跨进程，句柄内部换成 `Receiver` 或 RPC future，Core 调用方式不变。

**句柄的 Drop。** 失败清理时 Core 可能不经 wait 直接丢弃句柄（例如 launch 之后 reserve
后续批次失败、整体按 Core 级错误退出）。Drop 不得在设备仍可能访问相关缓冲区时释放或复用
它们：资源留在 Worker 的实现须在复用前自行确认该批完成；句柄持有资源的实现须在 Drop 中
先同步。正常路径上 Core 总是 wait 每个句柄。

**跨批状态。** 支持 `chained_inputs` 的 Worker 按 request_id 保留：上一批该请求的输出
token（设备上）、实际接受数、投机时的下一批草稿。launch 中 `pending_inputs` 非空的项从
这份状态接入输入并修正位置；Worker 已知某请求在前一批停止（stop / 长度）时，其本批结果
标 `discarded`。Core 在请求 release 后调用 `WorkerExecutor::release(id)` 清理；抢占后恢复
的请求从已确认历史重算，不会使用旧状态。

成功报告必须为 batch 中每个 request 恰好返回一项。Core 在 cache commit 前逐项校验：

- `discarded`：accepted_tokens 与 logprobs 为空；verified_tokens 不超过本项预扣。
- 无 sample：accepted_tokens 为空，verified_tokens 等于计算范围长度。
- Normal：恰好一个输出，verified_tokens 等于计算范围长度。
- Speculative：计算范围长度为 1；1 <= verified_tokens <= 1 + k，
  且 1 <= accepted_tokens.len() <= verified_tokens。
- 输出数不超过 remaining_output_tokens；若含 stop token，它必须是该序列最后一个。
- 请求了 logprobs 时，`logprobs` 与 accepted_tokens 等长，每项 top 长度不超过 k；
  未请求时为空。
- 计算和可保留前沿均不越过本批预留上限，所有长度运算安全。

正常拒绝草稿不是失败；仍 commit accepted 前缀。模型执行失败或报告不合法时按 §8 失败处理，
不发布其中任何新 token。没有部分请求成功的故障协议，部分 accepted 前缀与 discarded 都是
成功执行的正常结果。

初版优先使用同一 stream；若适配器使用其他 stream（如 vLLM 的 async output copy stream），
必须在 launch 内建立拷贝依赖，并在 wait 返回前等待相关访问结束。

## 8. Scheduler 内部循环与失败处理

以下是主循环顺序（同步部分已实现于 `scheduler_core/core_loop.rs` / `scheduler_core/step.rs`），不是 Engine 接口。同步与异步共用同一个循环，差别只在在途上限：

```text
loop {
    处理排队的 Submit / ProvidePrompt / Cancel / Shutdown
    if inflight.len() < max_inflight_batches 且未 Shutdown:
        新建 CandidateSource 视图（按需 lookup，见 §5.2；在途字段来自 Core 记录）
        policy.decide
        处理视图记录的 lookup 错误（§5.3）
        Run:
            为被选请求生成 WorkItem：同步按已确认历史；在途请求按乐观坐标 + pending_inputs（§4.5）
            按 Budget 截短、对齐、限制投机深度
            cache.reserve → worker.launch → 推入 inflight；更新各请求 pending
            if inflight 未满: continue                 // 先填满流水线
        Preempt: release（请求无在途批次）→ 移回 admission 队首；continue
        Wait: 落到下面
    if inflight 为空:
        若已 Shutdown：结束其余请求并退出；否则阻塞等待命令；continue
    取 inflight 队首 → worker.wait
    Core 校验报告；commit 时已判定结束的请求，其结果按 discarded 处理
    cache.commit(reservation, report)
    对非 discarded 项原地追加 accepted_tokens，依次发送 Token（附 logprobs）；更新 pending
    已结束且无在途批次的请求：cache.release、worker.release，移除并发送 Finished
    已结束但仍有在途批次的请求：打"待清理"标记，等其最后一个在途批次 commit 后再 release
    发送本批 StepStats
}
```

`max_inflight_batches == 1` 时，每次 launch 后流水线即满，下一步必为 wait，行为与逐批
同步执行完全一致。异步模式下，第 N 批的 wait 与第 N+1 批的规划 / launch 重叠，
`StepStats.wait_time` 显著小于 `execute_time` 说明重叠生效。

| 失败位置 | 处理 |
| --- | --- |
| lookup `Request` 错误 | 该请求无在途批次时 release 并以 Failed 结束；有在途批次时先打待清理标记；其他请求继续（§5.3） |
| lookup `Backend` 错误 | 丢弃本次决定，按下方后端 Err 处理 |
| reserve Unavailable（NoCapacity / PrefixChanged） | 队列与输出历史不变，但 KV 可已被清空；重新 lookup / 缩批 / 抢占；也可先 wait 在途批次释放容量 |
| reserve Unavailable（Unsatisfiable） | 仅该请求按待清理流程以 Failed 结束；重新规划（§8.1） |
| launch Err | abort 本批 reservation；然后按 Core 级错误处理（先 wait 其余在途批次） |
| wait Err / 报告不合法 | 该批及其后全部在途批次都可能依赖它的输出：先 wait 其余在途批次，再按 reserve 逆序全部 abort，不发布任何新 token，按 Core 级错误退出 |
| commit Err | 用 `CommitFailure` 归还的句柄 abort；其后在途批次同样 wait 后逆序 abort；不发布输出 |
| 后端 Err / 无法清理 / 策略不合法 | 停止新执行，wait 全部在途批次，尽力 release 所有活跃请求并返回 Err |

除 lookup 的请求级错误外，初版将非预期后端错误视为 Core 级失败，不实现复杂的逐请求
故障隔离或自动重试。
在仍可完成清理且事件通道可用时，为其余已接受请求发送 Failed 终态。
若后端已无法完成 release，run 返回错误；该后端实例须由调用方整体销毁，不能继续复用。

抢占只在批次边界进行，且只能抢占没有在途批次的请求；先 release，后迁移队列。
已确认输出历史不变；下一次运行重新 lookup，必要时回放 prompt 和历史输出。
这比 vLLM V1 严格（vLLM 允许抢占在途请求，迟到结果按 stale 丢弃，依赖 GPU stream 顺序
保证 block 复用安全）；本设计以"release 前相关批次已 wait"代替 stream 顺序约束，代价是
容量紧张时可抢占的候选更少，必要时 Core 可先 wait 在途批次再抢占。

### 8.1 推进保证

为避免"reserve 失败 → 抢占 → 再失败"的活锁，每一轮规划须满足：

- reserve 返回 `Unsatisfiable` 的请求不再参与重试或抢占：Core 以
  `Finished { Failed }` 结束它（有在途批次时走待清理流程），然后重新规划。
  ContextCacheManager 负责判定"独占全部可分配资源也放不下"（如上下文超出 VA / 物理上限），
  不得把这种情况报告为 NoCapacity。
- `NoCapacity` 时策略可以缩批或抢占；每次抢占都使 running 严格变短，因此单轮规划中
  抢占次数不超过本轮开始时的 running 长度。
- 所有可抢占候选都在途时，策略返回 Wait，Core 转去 wait 最早的在途批次；每次 wait 都
  使在途批次数严格减少，因此不会无限等待。
- running 为空、没有在途批次且候选仍报告 NoCapacity，说明 ContextCacheManager 误判：Core 将其当作
  Unsatisfiable 处理（Failed 结束该请求），不再无限重试。

于是只要存在可执行候选或在途批次，每一轮要么成功派发一个非空批次，要么完成一个在途批次，
要么让至少一个请求离开 running 或进入终态；规划在有限步内结束。

## 9. 本次交付与后续实现

`src/scheduler/` 包含五个接口模块：`types`、`scheduler_core`、`policy`、`cache`、`worker`，
以及第 1 步的实现：

| 文件 | 内容 |
| --- | --- |
| `fcfs.rs` | `FcfsPolicy`：running 优先 + admission FCFS + chunked prefill，容量不足时抢占 running 尾部；只产生 Normal |
| `budget.rs` | 本批剩余预算、已知范围截短与对齐（§4.3、§5），Core 与策略共用 |
| `candidates.rs` | Core 的 `CandidateSource`：按需 lookup，记录请求级 / 后端级错误与统计 |
| `request.rs` | 请求表与三个队列 |
| `scheduler_core/core_loop.rs` | 命令处理、结束 / 关闭 / 失败清理（`scheduler_core` 的子模块，直接访问 `SchedulerCore` 私有字段） |
| `scheduler_core/step.rs` | 一批的规划 → reserve → launch → wait → 校验 → commit → 发布 |
| `tests/` | 内存假 Cache / 确定性假 Worker 及闭环测试 |

**当前只实现同步、关投机的路径。** `SchedulerConfig` 有两个开关：

| 开关 | 默认 | 关闭 / 默认时的行为 | 开启 |
| --- | --- | --- | --- |
| `speculative` | false | 策略收到的 `max_draft_tokens` 恒为 0；策略若仍返回 `Speculative`，Core 一律按 Normal 规划，Worker 只收到 Normal 项；与 Worker 是否支持投机无关 | 未实现，`new` 返回 Err |
| `max_inflight_batches` | 1 | 同步：launch 后立即 wait | ≥ 2 未实现，`new` 返回 Err |

未实现的模式在构造时拒绝而非静默降级，避免调用方误以为已生效。
实现与接口合同的差异（均为合同允许的简化）：

- Core 对单步内的重新规划轮次设了上限，只用于发现违反 §8.1 的策略或 Cache，超限按 Core 级错误处理。
- reserve 返回 NoCapacity、且本批只有该请求、running 中也没有其他可抢占请求时，按 §8.1 最后一条视为 Unsatisfiable。
- `capacity_blocked` 在该请求成功执行或任一请求 release 后清空。

测试覆盖：生成到长度 / stop、分块 prefill 对齐、running 优先与按需 lookup、前缀复用与 namespace
隔离、抢占重算后输出连续、Unsatisfiable、lookup 请求级错误、Worker 失败 abort、取消与关闭、
Pending prompt、非法命令、logprobs、投机开关关闭时的降级，以及未实现模式的构造拒绝。
假 Cache / Worker 只验证调度逻辑，不代表真实 `KvCacheManager` 适配器与模型执行已接入。
velos-engine 的 `KvCacheManager` / Pool 目前同样是接口骨架；页表只读视图、生产 ForwardBatch
构造和持久 KV 读写路径仍需后续接入，详见 Engine 对接说明。

实现顺序：

1. 同步闭环（`max_inflight_batches = 1`，`speculative = false`）：分块 prefill、普通 decode、
   前缀复用、取消、容量不足及抢占重算。**已实现。**
2. 打开 `speculative`：Core 的投机深度限制与扣账、投机报告校验；全拒绝、部分接受、全接受、
   stop 截断和投机后页表裁尾。
3. 异步流水线（`max_inflight_batches = 2`，`optimistic_positions = false`）：在途 Normal decode
   与 discarded 处理；投机请求自动退回逐批同步。用 `StepStats` 的三段耗时评估收益。
4. 异步 + 乐观投机（`optimistic_positions = true`）：先在 velos-kernel 确认 attention 支持
   按长度上限 plan（§4.5 HAL 依赖），再实现设备侧位置修正。

PP 流水线、跨进程或远端执行需要新的适配层和资源完成协议，本版不提前塞入这些字段。

验证命令：

```sh
cargo check --offline --all-targets
cargo fmt --all -- --check
cargo clippy --offline --all-targets -- -D warnings
cargo doc --offline --no-deps
```
