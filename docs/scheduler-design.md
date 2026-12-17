# 简化版 Scheduler 接口设计（Rust 初版）

本文是本版代码的接口依据。当前已实现同步、关投机的调度循环与默认策略 `FcfsPolicy`（§9），
真实模型执行、请求级采样与 logprobs、混合 KV 前缀复用。
单卡 PD 也可用同一调度器驱动两个 worker，见下文的 [SM 分区配置](#单卡-pd-的-sm-分区配置)。
单通道内的异步流水线、投机路径仍是后续设计。

> **接口归属（现状）**：调度模块 `src/scheduler/` 不再自带 Cache / Worker 两个 trait 与 Engine 侧适配器，
> 而是依赖下层模块各自给出的接口，实现也由下层模块自己提供：
>
> | 本文中的名字 | 现在是 | 实现 |
> | --- | --- | --- |
> | `ContextCacheManager` | `kv_cache::ContextCache`（用 `u64` key、namespace 与 token 切片说话） | `kv_cache::KvContext` |
> | `WorkerExecutor` | `runner::StepRunner`（一次 `execute(StepBatch)`，同步） | `runner::ModelRunner`；TP 下包一层 `TpRunner` |
>
> Core 在 `scheduler_core/execute.rs` 把逻辑批次翻译成 `StepBatch`（页表取自 Cache，token 取自请求历史），
> 因此不再有 `CacheView`、`InFlight`、`WorkerCapabilities` 与 `launch` / `wait` 两步；§7 里异步与
> 投机相关的合同仍是目标设计，实现时再回到接口上。下文凡写 `ContextCacheManager` / `WorkerExecutor`
> 处，按上表对应理解。

KV 接口按 vLLM V1 `KVCacheManager` 的分工对齐 `velos-engine` 的 `KvCacheManager` / `PrefixCache`：
已计算 token 数由 Scheduler 持有，ContextCacheManager 只是 token 坐标到页表操作的薄转换层。

## 单卡 PD 的 SM 分区配置

卡内 PD 默认关闭。启动示例为 `vllm-server <model_dir> --pd --mode graph`，要求 TP=1、设备支持 Green Context 且有匹配的分区表。
`--pd` 默认使用 eager。显式选择 graph 时，Prefill 仍用 eager，Decode 在整卡和每个分区各自录制单 token 桶，缺图时在原目标执行 eager。

[Engine](../src/server/engine/pd.rs) 创建整卡和各对分区 stream，校验驱动实际分配的 SM 数。
[设备配置](../src/device_config.rs#L51) 集中定义整卡和分区。普通模式只展开 `full.unified`，PD 展开 `full.prefill`、`full.decode` 及每个分区的两个目标。每个目标的 `GraphPolicy` 分别声明 `full` 和 `piecewise`，支持 `Disabled`、`Auto` 或 `Explicit(&[...])`。当前 P 两项都禁用，D 只启用 Full Auto。每条可录图通道在相关 KV 池各预留一页，同通道各目标复用。

每条通道独立调用 `SchedulingPolicy::budget` 和 `schedule`。P 和 D 各自以 `max_num_batched_tokens` 为每步 token 总预算，默认 16,384，可通过 `--max-num-batched-tokens` 覆盖。未开启 PD 时，Prefill 和 Decode 共享这份预算。PD 模式没有额外的每批请求数限制。P 和普通模式按相同规则分块。P 可以把多个不同长度的 prompt 合在一起，下一条请求即使能独占一批完成，也可以按对齐要求使用当前批次的剩余预算。D 每请求消耗 1 token。两条通道各自最多一个在途批次。

`max_model_len` 限制单请求上下文，`max_num_seqs` 限制两条通道合计的活跃 KV 表数。64 个 Decode 与一个 Prefill 并发时，需至少 65 个 KV 名额及至少 64 个 Decode token 的预算。[Runner 容量](../src/server/engine/pd.rs) 按 KV 名额和 token 数能达到的最大请求数预留。

[分区表](../src/device_config.rs#L57) 的每行同时声明 `decode_bs` 闭区间、`SplitId` 和 P/D 目标的 SM 数与 Graph 策略。[PlacementPolicy](../src/scheduler/policy/pd.rs#L36) 只读取区间，实际与预测 Decode BS 都按同一列匹配。编译时检查每张表从 1 到 `usize::MAX` 连续覆盖且没有重叠。
双侧空闲时先组 Decode 并保留已选请求，再尝试组 Prefill。根据成功组出的批次绑定目标，Prefill 因 KV 不足无法准入时，Decode 仍用整卡。

| 成功组出的批次 | 132 SM（P/D） | 78 SM（P/D） |
| --- | --- | --- |
| 只有 Decode | 0/132 | 0/78 |
| 两侧都有，实际 Decode BS 1–63 | 100/32 | 70/8 |
| 两侧都有，实际 Decode BS ≥64 | 100/32 | 62/16 |
| 只有 Prefill | 132/0 | 78/0 |

BS 统计真实请求数。63 条即使补齐到 64 行 Graph，仍用 70/8。单通道所有目标串行复用同一份 arena 和 attention workspace，P、D 各自独立。
[Runner](../src/runner/targets.rs) 按 `TargetId` 一起选择 stream、executor 和策略表。一个目标的录制不能移到另一个分区重放。

### 在途任务与分区切换

每个通道最多一个在途批次。长 Prefill 占用分区时，Decode 始终使用配对分区。整卡 Prefill 在途时，Decode 等待。
仅旧 Decode 在途且新 Prefill 可以先启动时，使用未取消的在途及就绪 Decode 数预测下一步需求，受通道硬上限限制。
默认 `AllowDecodeTail` 允许新 Prefill 提前使用目标分区，旧 Decode 完成后下一步跟随新 Prefill。
独立创建的不同布局在过渡时可能短暂争用 SM。[路由](../src/scheduler/scheduler_core/pd.rs) 中的 `TransitionMode::Strict` 会等待不兼容的旧 Decode 结束。
取消停止计入需求，实际分区和 KV 仍保留到完成确认。Core 核对批次 ID 和目标后才提交结果。

## 1. 范围与结构

以下描述默认路径，支持单进程、单 Scheduler、单 Worker、本地同步 KV cache、普通自回归生成、chunked prefill、
prefix reuse，以及释放 KV 后重算的抢占。Worker 内部投机解码属于后续目标。
在途批次数由 `SchedulerConfig::max_inflight_batches` 决定：默认 1 为同步模式，逐批
launch → wait；≥ 2 的目标是异步流水线，Core 在前一批执行期间规划并 launch 下一批（§4.5、§8），
当前构造时拒绝。两种模式的设计共用一套接口，同步模式下所有在途相关字段为空。
请求输入是已经分词的 token；Engine 负责 tokenizer 和对外服务。

只有三个核心模块，以及一个由 Scheduler 持有的策略对象：

| 模块 | 职责 |
| --- | --- |
| `SchedulerCore` | 请求历史与已计算数、三个队列、在途批次队列、主循环、执行顺序、输出发布 |
| `ContextCacheManager` | 前缀查询、槽位分配、执行视图、登记已计算前缀和释放的薄转换层 |
| `WorkerExecutor` | 解释执行视图、运行模型、返回采样结果 |
| `SchedulingPolicy` | 持有自己的 Budget 配置，决定取哪些请求、按什么顺序选入、切片上限与抢占 |

```mermaid
flowchart LR
    E[Engine] -->|命令通道| S[SchedulerCore：自持循环]
    S -->|事件通道| E
    S -->|BatchBuilder：候选 / 选入结果| P[SchedulingPolicy]
    P -->|选入 / 抢占| S
    S -->|lookup / allocate / prepare / cache_computed / release| C[ContextCacheManager]
    S -->|batch + opaque view| W[WorkerExecutor]
    W -->|InFlight 句柄 / ExecutionReport| S
```

Cache 和 Worker 没有独立的控制面调用链。两者使用匹配的后端适配器解释同进程句柄；
KV 内存访问属于数据面。Scheduler 中不出现 block、page、slot 或设备地址。

本版不拆 Kernel、Coordinator、ContentStore，不提供 Engine 驱动的 `step`，
不定义事务查询、epoch、lease、fence、远端传输、PP 流水线或特殊 context 形态。
投机采用 Worker 内部 draft + verify，不增加 draft 队列或独立模块。
资源管理的简化前提从"execute 返回即访问结束"改为"wait 返回即该批访问结束"：
登记已计算前缀、释放和抢占只在相关批次 wait 之后发生。

## 2. 请求与三个队列

Scheduler 内部保存一个请求表和三个队列。请求表拥有请求数据，队列只保存 ID：

```text
requests:  HashMap<RequestId, RequestRuntime>
admission: VecDeque<RequestId>   // Preempted 在队首，Waiting 在其后
running:   VecDeque<RequestId>   // Running，保持准入顺序
blocked:   VecDeque<RequestId>   // 等待 Engine 提供 prompt
inflight:  VecDeque<InFlightBatch>  // 已 launch 未 wait，按 launch 顺序；长度 ≤ max_inflight_batches
```

这些是 Core 的私有结构（前四项已在 `scheduler_core/state.rs` 实现，`inflight` 随异步模式加入），不作为公共 Rust 类型暴露。每个非终态请求恰好在
admission / running / blocked 之一；`inflight` 记录批次而非请求，同一 running 请求
可以出现在多个在途批次中（异步模式）。`InFlightBatch` 保存 Worker 的 `InFlight`、
本批各项规划时的元数据（请求、乐观坐标、`pending_inputs`）。
Prefill / Decode 由逻辑 token 位置计算，不再各建一个队列。

| 触发 | 队列变化 |
| --- | --- |
| `Submit`，prompt 已准备好 | 进入 admission 尾部 |
| `Submit`，prompt 为 Pending | 进入 blocked |
| `ProvidePrompt` | blocked → admission 尾部 |
| allocate 成功，首次准入或恢复 | admission → running 尾部 |
| 执行后尚未结束 | 留在 running |
| 抢占且 release 成功（只能抢占没有在途批次的请求） | running → admission **队首**，已计算数清零，标记为 Preempted |
| allocate 返回 Unsatisfiable | release 后退出队列，发送 Finished { Failed } |
| 停止、长度上限、取消、关闭或失败 | 等该请求在途批次全部 wait 后 release，退出队列，发送 Finished |

每个请求记录已计算数 `computed`（vLLM 的 `num_computed_tokens`，§4.2），
以及在途批次数与在途输出区间 `pending: PendingTokens`（同步模式恒为 0 与 `[0, 0]`），
以及"已结束待清理"标记：请求在执行完成后判定结束（stop / 长度 / 取消）时，若仍有在途批次，
先打标记、不再规划，其后续在途结果一律视为 discarded，最后一个在途批次 wait 后才 release。

被抢占的请求已经发布过输出，Engine 侧流式响应处于半途；放回队首可避免它排在全部
新请求之后而长期饥饿（与 vLLM V1 `waiting.prepend_request` 一致）。
连续抢占多个时，后被抢占的位于更前面：抢占从 running 尾部（最晚准入者）开始，
因此恢复顺序与原准入顺序一致。

容量不足只表示本批不能执行，不进入 blocked，也不修改请求生命周期。
blocked 初版只处理 prompt 尚未就绪这一种明确依赖，唤醒方只有 Engine。

除上述记录外，每个请求保存原始请求配置、完整已确认 token 历史、当前队列状态，
以及可选的 `checkpoint_hint` 停步提示（§4.3）；提示不代表任何已计算内容或资源持有。
物理容量由 ContextCacheManager 在 allocate 时检查，Scheduler 不维护另一套物理容量账本。

## 3. Engine ↔ Scheduler

对应代码：`src/scheduler/scheduler_core/mod.rs`、`src/scheduler/types.rs`。

### 3.1 创建与运行

`SchedulerCore::new(config, cache, worker, policy)` 接收运行配置和三个依赖对象，校验其
静态约束后返回 `InterfaceResult<SchedulerCore>`：
- `prefill_chunk_alignment > 0`；
- `state_checkpoint_alignment` 为 Some 时，其值大于零且是 prefill 对齐的整数倍；
- `config.max_inflight_batches > 1` 时要求 `WorkerCapabilities::chained_inputs`。

`SchedulerConfig` 有 `max_inflight_batches: NonZeroUsize`（默认 1，同步）与
`speculative: bool`（默认 false）。二者是 Core 的运行模式开关，不是调度策略参数；
Budget 仍由策略持有。`speculative = false` 时不论 Worker 能力如何都只做普通执行。
`SchedulerCore` 是具体结构体而非 trait：只有一个实现，trait 带构造函数没有收益。
请求表与队列为私有字段；尚未实现的模式在 `new` 中拒绝（§9）。
策略通过 `Box<dyn SchedulingPolicy>` 注入，无需 registry、factory 或多种子策略。
Core 在 `speculative` 开启时读取 `WorkerExecutor::capabilities()`，将投机深度上限交给策略；
关闭或为 0 表示仅普通执行。
具体策略对象自己保存 Budget 配置；Scheduler 不通过 `SchedulerConfig` 传入 Budget。
Core 每次规划前调用 `SchedulingPolicy::budget()` 取本批有效 Budget，只负责校验它的正值、
对齐、Worker 能力和实际执行扣账，不替策略选择预算。

`SchedulerCore::run(commands, events)` 在执行线程中调用一次。
模型、ContextCacheManager、Worker 和 Core 在该线程内创建；它们不要求 Send，命令与事件通道仍可跨线程。
`SchedulerCore<'runtime>` 允许 Worker 借用 Engine `Model<'runtime>` 的权重，
不强迫模型或权重具有 static 生命周期。
Scheduler 自己等待命令、选批、执行、收结果、更新历史并发送事件。
Engine 不接触批次规划、执行视图、执行报告和已计算数。

生产入口由 `server::start_pipeline` 调用 `EngineCore::spawn`，在 `velos-engine` 线程内
装配 `SchedulerCore(KvContext, ModelRunner, FcfsPolicy)`。当前 Engine 只接受
`tp=1, ep=1, rank=0`；其余布局在加载模型前拒绝，尚未建立跨 rank 调度与通信器。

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
`Some(0)` 只返回所选 token 的 logprob；候选数为 `min(k, vocab_size)`。

Core 的 `execute` 将请求的 `seed` 与 `SampleRequest.output_index` 传给 runner 的
`SequenceRng`。输出序号由 Scheduler 的已确认输出数决定，中间 prefill、prefix restore
和抢占后的历史重算都不额外推进随机位置。当前 HAL 的 RNG 是 batch 共享值且包含行号，
因此 runner 保持整批 forward / softmax，对每个随机采样请求发射单行 sampling，再统一
拷回结果；每行使用自己的 seed 和 `output_index * 32` offset。固定 logits、相同后端与
采样算法下，随机流不受合批和请求排序影响；不承诺不同后端或 forward 数值变化后的输出完全相同。

无效 Submit、重复的活跃 ID、空的 ProvidePrompt 或对非 blocked 请求补输入，返回
`CommandRejected`，不影响原来的活跃请求。取消未知或已结束请求是无操作。
命令通道关闭等同 Shutdown。

### 3.3 事件与取消边界

| `SchedulerEvent` | 含义 |
| --- | --- |
| `Token { request_id, token_id, logprobs }` | 一次已经确认的新输出；logprobs 仅在请求要求时为 Some |
| `Finished { request_id, reason }` | StopToken / Length / Cancelled / Shutdown / Failed |
| `CommandRejected { request_id, message }` | 某条输入命令未被接受 |
| `StepStats(StepStats)` | 每个成功执行的批次一条调度指标，在该批 Token / Finished 之后 |

正常运行且清理成功时，每个已接受请求最终恰好一个 Finished；其 Token 按生成顺序排列，
并在 Finished 之前。投机一次确认多个输出时，依次发送多个 Token 事件。
采样出 stop token 时，先发送这个 Token，再以 StopToken 结束；Engine 如需隐藏 EOS，
在展示层处理。同一 token 同时满足 stop 与长度上限时，以 StopToken 为结束原因。
异步模式下事件只在对应批次 wait 并校验之后发出，因此顺序与同步模式完全相同；在途批次的结果
不会提前可见。

logprobs 取自目标模型 logits 的 log_softmax，不含 temperature / top_p 处理；
当前由 runner 根据原始 logits 计算，Worker 只转换返回值，不再填入占位概率。
投机目标同样使用目标模型验证位置，不使用 draft 模型的概率。

`StepStats` 包含批次请求数、prefill / decode 计算位置数、verified / accepted token 数、
本批形成前的候选访问数、lookup 次数、抢占次数、discarded 请求数、launch 时的在途批次数，
以及调度、执行与 wait 调用耗时。`schedule_time` 从开始规划到 prepare 完成、launch 开始前；
`execute_time` 包含 launch 与 wait；`wait_time` 只计 wait 调用，是执行耗时的子区间。
它是 §5.1 验证指标和未来异步重叠评估的出口，
只描述逻辑工作量，不含页表或显存细节；Engine 可忽略该事件，不影响请求语义。

Cancel / Shutdown 不打断已 launch 的批次。该批次的有效输出可以先于取消事件出现；
Core 在下一次规划新批次之前处理已排队命令。取消的最坏延迟约为一个 batch 的执行时间
（异步模式下另加至多 `max_inflight_batches - 1` 个已派发批次），主要由长 prefill chunk
决定；需要更低取消延迟时，由策略调小 Budget 的 `prefill_tokens`，不在批次中途插入取消点。
被取消请求仍在途的批次照常 wait，但 Core 不发布其输出；该请求最后一个在途
批次 wait 后才 release 并发送 `Finished { Cancelled }`。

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
拷贝成新的 `Arc<[TokenId]>`。视图只存在于一次 lookup、prepare、launch 或 cache_computed
调用期间；Worker 须在 launch 返回前把所需 token 拷入自有缓冲区，因此 Core 在 wait 之后追加
历史不会与仍在途的批次冲突。Cache / Worker 若需跨调用保留内容（如前缀索引键），
自行拷贝所需部分。不引入内容注册、增量镜像或 ContentAck。
草稿 token 只存在于 Worker 内部状态，不放进 TokenContext 或请求历史。

`CacheNamespace` 由 Engine 保证隔离不同模型权重版本、adapter、位置语义及必要的租户域。
同一 namespace 内，ContextCacheManager 必须比较实际 token 前缀或使用可验证的内容索引。
仅凭 RequestId、序列长度或 token 区间不能判定 prefix 命中。

### 4.2 已计算数由 Scheduler 持有

与 vLLM V1 的 `Request.num_computed_tokens` 相同，"KV 已算到哪里"由 Scheduler 记录，
ContextCacheManager 不维护另一份前沿，也不会背着 Scheduler 缩短它：

| 事实 | 权威方 | 含义 |
| --- | --- | --- |
| 已确认输出历史 | Scheduler | 已发送输出的逻辑历史，抢占时保留 |
| 已计算数 `computed` | Scheduler | `[0, computed)` 的 KV 已写入且可读；见下表 |
| 已分配槽位 `KvPageTable.tokens()` | `KvCacheManager` | allocate 成功即推进；同步模式在本批执行前也会超过 computed，不能据此认为模型已算完 |
| 已缓存内容 / joint 恢复位置 | `PrefixCache` / `KvCacheManager` | 内容匹配可比所有池共同可恢复的位置更深；只按 joint 采用前缀 |
| `checkpoint_hint` | Cache 提议，Scheduler 保存 | 建议实际停步的 token 位置；不推进 computed，也不证明已经存在该位置的 GDN 状态 |

| 时机 | `computed` |
| --- | --- |
| 在 admission 中（新请求、被抢占） | 0，且没有页表 |
| allocate 成功准入 | lookup 采用的前缀长度 |
| 本批执行成功并校验后 | 该项 `end`（投机时为 `end + m - 1`，§4.4） |
| 抢占 | 清零；release 页表后回到 admission |

running 请求不 lookup，下一批起点就是 `computed`。lookup 只对 admission 中、没有页表的请求
调用，返回 `PrefixHit.tokens`：可采用路径的 `find_reuse_depth(path).joint()`，不是内容
匹配长度；某些类型没有有效快照时可以为 0。本版不向 Scheduler 暴露 per_pool 深度。
命中在准入时一次性采用，初版不做活跃页表升级（与 vLLM 相同）。

当前 Engine 支持 Full Attention 的 Append K/V 和 GDN 的 Rolling 状态。恢复到 joint 时，
Append 页面共享，GDN 的 conv / recurrent 状态复制为请求私有状态；两者从同一位置续算。
GDN 并不逐位置保存完整历史，只有实际捕获的 checkpoint 能成为恢复点。

初版不缓存末位 logits。Core 的 lookup 上限是 `known_tokens - 1`。
共享前缀必须选择不超过这个上限的合法路径 / 节点边界，不能把一个较大的 joint 简单
取 min 后假称后端可以采用。整页复用可能少命中一段，尾部重算即可。
例如长度 8 的 prompt，若共享节点粒度为 4，合法上限为 7，且 4 处存在共同 checkpoint，
则复用到 4；GDN 未保存该位置时还需要回退到更早的共同恢复点。

重算从当前 `computed` 开始，读取 Scheduler 保存的历史。
没有追平已知序列的 chunk 只补上下文；追平时才采样一个新输出，不重新发布历史 token。

### 4.3 WorkItem 与切片约束

```text
context.token_ids = prompt + 已确认输出
N                 = context.token_ids.len()
L                 = N + pending_inputs.max     // 乐观长度；同步模式 L == N
start             = computed（异步模式为乐观坐标下的 computed，§4.5）
token forward     = [start, end)，0 <= start < end <= L
```

pending 非空时只允许 `[L - 1, L)`（稳态 decode，见 §4.5）。以下规则按乐观坐标叙述；
同步模式下 `L == N`，与原同步语义完全一致。

后端为计算范围提供 KV 读写视图。普通模式分配到 end；投机模式额外分配到 end + k，
其中 k 是 Core 最终允许的草稿上限。end 始终不超过 L，超出序列的草稿由 Worker
填充到后端私有写区，不向 Core 提供占位 token。所有长度加法必须检查溢出。

ContextCacheManager 的 constraints() 返回：

```rust
struct CacheConstraints {
    prefill_chunk_alignment: usize,
    state_checkpoint_alignment: Option<usize>,
}
```

prefill 对齐从 Append 池 token 粒度的 LCM 派生，值大于零；Core / Policy 不接触
page_tokens 或 page ID。状态对齐为 None 时不增加 checkpoint 切分要求；Some(B) 时，
B 必须为正且是 prefill 对齐的整数倍。GDN 的 B 取 `--prefix-state-interval`（默认 512）向上对齐到 Append 粒度的结果，
与 `RollingCacheSpec::checkpoint_gap` 一致。Radix Tree 仍按 Append 粒度分叉，状态页仍然一页一份完整状态。
Core 在 Budget 截短后，对 end < prompt_len 的 prefill 中间边界向下对齐。
若对齐后 end <= start，本批跳过该候选；最终 prompt 尾段和 decode / 历史输出回放
允许离格，ContextCacheManager 只在合法完整边界登记共享前缀，离格尾部保持私有。

状态缓存采用 **align** 语义：只在本步实际结束且对齐 B 的位置保存 checkpoint；一次执行
可以跨多个 block，经过的中间边界不会自动产生状态快照。Core 在扣账和 allocate 之前继续
裁剪候选 end：保留末尾完整 block 边界；从非对齐位置回放时，能到达下一边界则先在那里
结束；回放预算不足一个 block 时允许私有状态分段推进，不能因对齐而无法前进。
例如 B=16、prompt 长 70，预算足够时先执行 `[0,64)`、再执行 `[64,70)`，只捕获 state@64。
prompt 恰好长 64 时，不强制额外停在 48；若此前没有更早 checkpoint，重复请求受
`known_tokens - 1` 上限限制，可能无法采用 state@64。

`PrefixHit.checkpoint_hint: Option<usize>` 取内容匹配长度向下对齐到 B 的结果，仅当该点深于 joint 时才建议补存。
例如 Append 页长 16、B 为 512，共享 513 个 token 在 512 处分叉，共享 800 个则在 800 处分叉。
两者在没有更深可复用状态时都可以提示 512，已经复用到 512 时不再提示该点。提示必须
大于 `hit.tokens`、不超过 lookup 上限，并对齐状态 checkpoint 粒度；非法提示是 Cache
合同错误。准入成功后 Core 保存提示，跨预算受限的步骤保留，实际执行到达后清除，抢占时
重置。提示仅缩短候选范围，不突破预算或改变已计算数。例如 joint=2K、提示=3K，实际
在 3K 停步后才能补存 state@3K；直接执行到 4K 不会生成 state@3K。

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
新的已计算数     = end + m - 1
新的已知序列长度 = N + m
```

最后一个输出统一留到下一轮计算；即便提前 stop 导致该 token 的 KV 实际存在，也不把它
算入已计算数。这样无需额外公开 accepted draft 数或补采类型。
无采样时新的已计算数就是 end。

例：N=10、start=9、k=3，分配并验证到 13。若接受两个草稿再补采一个 token，m=3，
新历史长度为 13，已计算数为 12；若第一个草稿就被拒绝，m=1，已计算数为 10。
被拒绝、多算以及最终输出位置之后的 KV 都不计入已计算数，也不交给 `cache_computed`
进入共享前缀索引；这些槽位留在页表里，下一批按已计算数覆盖写入（与 vLLM 回退
`num_computed_tokens` 相同）。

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

规划时置入，wait 后按实际结果移除。同步模式下规划时恒为 `[0, 0]`。

**乐观坐标。** 设已确认长度为 N，下一批按乐观长度 `L = N + pending.max` 规划：

```text
WorkItem.pending_inputs = pending
WorkItem.token_range    = [L - 1, L)           // pending 非空时必为稳态 decode
分配上限                = L + k'               // k' 为本批投机深度（Normal 为 0）
实际坐标                = 乐观坐标 − (pending.max − 实际在途输出数)
```

与 vLLM 相同，Core 在规划时就按乐观坐标推进已计算数，wait 后按实际接受数回退；
ContextCacheManager 不感知在途批次，allocate 只是按上限扩展页表。
非投机在途时 `min == max`，乐观坐标即实际坐标。投机在途时实际坐标只有第 N 批执行完
才知道：Worker 在设备上读取第 N 批的接受数，修正位置、序列长度与 slot mapping，再执行
第 N+1 批；CPU 不等待。分配按上限，实际写入更少；被拒绝位置残留的 KV 会被按实际位置
写入的数据覆盖，或因位于已计算数之后而不可见。`cache_computed` 只在 wait 后按实际
已计算数调用。

**可规划条件。** Core 只为满足以下条件的请求规划下一批，否则 `Candidate.schedulable = false`：

- 每个在途批次中该请求都是采样项（不能在 prefill 中间 chunk 之后接续，避免依赖未完成的 prompt）；
- 若 `pending.min < pending.max`（在途投机），要求 `WorkerCapabilities::optimistic_positions`；
  不支持时该请求等前一批 wait 后再规划，即对它退回逐批同步，其他请求不受影响；
- 剩余输出数按 `pending.max` 保守扣除后仍大于 0；`k'` 取值同 §5，并额外受该保守余量限制，
  保证即使在途批次全部接受也不会越过 `max_new_tokens`；
- 请求未被判定结束（stop / 长度 / 取消后只等在途批次清理，见 §2）。

以上均为暂时状态，不改变队列；相关在途批次 wait 后可能恢复为可规划。
同步模式下请求没有在途批次，`schedulable` 恒为 true。

**结果作废。** 第 N 批 wait 后若某请求结束（stop / 长度 / 取消），它在第 N+1 批中的
计算无效。Worker 已知该请求在第 N 批停止时，在第 N+1 批的结果中标 `discarded`；
Core 同时以自身记录为准：已判定结束的请求，其后续在途结果一律按 discarded
处理，不发布、不计入已计算数，并计入 `StepStats.discarded_requests`。

**随机序列。** `SampleRequest.output_index` 是规划时的已确认输出数；实际随机序列位置为
`output_index + 实际在途输出数`，由 Worker 在设备侧得到，保证与同步执行的随机序列一致。

**HAL 依赖。** 乐观坐标要求 attention 能按长度上限 plan：`prepare_paged_prefill` 使用的
host 侧 `qo_indptr_host` / `kv_page_indptr_host` 为上限，kernel 按设备侧 `page_indptr` /
`last_page_len` 的实际值计算并屏蔽多余 tile。稳态投机 decode 每项 query 长度固定为
`1 + k'`，qo 维度不受影响，只有 KV 长度是上限。velos-kernel 的 hal_api 当前约定未写明
"host 侧可为上限"，FlashInfer 封装也尚未验证；确认前 Worker 应报告
`optimistic_positions = false`。

## 5. Budget 与策略模式

对应代码：`src/scheduler/policy/mod.rs`。策略有两个方法：

```rust,ignore
fn budget(&mut self) -> Budget;                    // 本批有效预算
fn schedule(&mut self, batch: &mut dyn BatchBuilder); // 取候选、逐个选入、必要时抢占
```

策略通过 `BatchBuilder` 从 running 与 admission 取候选，顺序完全由策略决定：可以先跑
running 再准入（FCFS），可以先准入，也可以两队交错、先取一批排序后再选。每选入一个，
Core 立即完成 lookup（仅 admission 请求）、截短、对齐、分配槽位和扣账，把结果
（`ScheduleOutcome`）告诉策略，策略据此继续、抢占或停止。不再有"先收集全部选择、
最后整批 reserve"的两段式决定，因此也没有 reserve 整批失败后的整轮重来。
blocked 不参与策略扫描。

候选包含 ID、prompt 长度、已确认长度、Core 记录的已计算数 `computed_tokens`（admission
请求恒为 0）、剩余输出数（已按在途上限保守扣除），以及在途批次数、在途输出区间和
`schedulable`。同步模式下在途字段恒为空、`schedulable` 恒为 true，策略无需区分模式。

| `BatchBuilder` 方法 | 含义 |
| --- | --- |
| `has_room()` | total 预算未用尽且 request 名额未满 |
| `max_draft_tokens()` | Worker 投机深度上限；投机关闭时为 0 |
| `next_running()` | running 下一个请求（准入顺序）；不 lookup；跳过本步准入的请求 |
| `next_admission()` | admission 下一个请求（被抢占者在前）；不 lookup；跳过本步被抢占的请求 |
| `schedule(selection)` | 选入：`Scheduled { tokens }` / `NoBudget` / `NoCapacity` / `Failed` |
| `running_tail()` | running 尾部尚未选入本批的请求，供选择抢占受害者 |
| `preempt(id)` | 抢占一个尚未选入本批的 running 请求，任何时候都可调用 |

`NoBudget` 与 `NoCapacity` 都不改变请求状态；`Failed` 表示独占也放不下（本步结束后 Core
以 Failed 结束它）或本次规划已因错误作废。

Budget 保留四项：`total_tokens`、`prefill_tokens`、`decode_tokens`、`max_requests`。
Budget 是具体策略的组成部分，例如 `FcfsPolicy { budget: Budget }`；策略可以根据自己的
配置或内部状态返回固定或动态的本批预算。上层 Scheduler 不另设一个 Budget 再传给策略。
策略在一次 `schedule` 里完成排序、切片上限、抢占和准入停止点。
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
选入未获取过、已选入或本步被抢占的请求，选入 `schedulable == false` 的候选，零长度选择，
非法 Budget，抢占非 running、已选入或有在途批次的请求，
都属于策略错误：本次规划作废并使 run 返回错误；不需要独立 validator 模块。
因剩余预算无法得到非空范围的候选返回 `NoBudget`，本批跳过，不改变其队列。
什么都没选入、也没有抢占或失败的请求，而 running / admission 仍非空，属于策略错误。

默认策略 `FcfsPolicy`（`src/scheduler/policy/fcfs.rs`）与 vLLM V1 的 FCFS 相同，目前只产生 Normal。
以下顺序与停止规则都写在策略里，Core 不强制：

- 先 running：按准入顺序逐个选入；`NoBudget` 跳过、继续看下一个（不严格 FCFS，让后面的
  decode 用掉剩余预算）；`NoCapacity` 时抢占 running 尾部（可能就是它自己）并重试，
  直到选入或抢占到它自己；
- 本步发生过抢占时不准入，被抢占者留在 admission 队首，下一步重新 lookup；
- 否则按 admission 顺序准入，遇到第一个 `NoBudget` / `NoCapacity` 就停止，
  不让后面的请求越过它，也不再为后面的请求 lookup。admission 请求不触发抢占。

其他策略可以改变这些选择，例如先准入以压低首 token 延迟、按优先级或租户份额统一排序
两个队列、为高优先级的 admission 请求抢占 running（测试见 §9）。

### 5.1 lookup 只给需要的请求

Candidate 只包含 ID 和长度等元数据，不复制 token 历史或 KV；取候选不 lookup。
前缀查询的成本与必要性因队列而异，规则与 vLLM V1 相同：

| 请求 | lookup | 起点 |
| --- | --- | --- |
| running | 从不 | Core 记录的 `computed` |
| admission（新请求、被抢占） | 每次 `schedule` 选入它时一次 | `PrefixHit.tokens`，同一调用内紧接着 allocate 采用 |

- running 请求已持有页表，已计算数由 Core 权威记录（§4.2），lookup 只会把同一个值读回来；
  初版也不做活跃页表升级，因此不查。
- admission 请求只在被选入时查询：策略浏览、排序候选不产生 lookup，只有真正尝试选入
  的请求才查。FCFS 在第一个选不上的请求处停止，每步最多浪费一次 lookup。
- lookup 与 allocate 在同一次 `schedule` 内完成，中间不夹其他 Cache 调用；allocate 内部
  若在恢复前驱逐，必须保护匹配源。截不出范围或 `NoCapacity` 时丢弃命中，再次选入时重新 lookup。
  被抢占者下一步重新 lookup，被驱逐的部分重算即可。
- 代价是策略在选入前看不到 admission 请求的前缀命中长度。需要按命中长度排序的策略
  （如 SGLang 的 LPM）出现时，再给 `BatchBuilder` 加显式的 `lookup(id)`，由策略按需付费。
- 规划中只为最终选入的请求准备执行项；token 快照只在 prepare / launch 期间借用。

例如 running 有 128 个请求、admission 积压 1 万个请求，本批只需选前 32 个即可用尽
预算时，处理到预算耗尽就停止：running 部分零 lookup，admission 部分只查到停止点。
候选访问数、lookup 次数及调度耗时经 `StepStats` 上报，作为验证指标。

### 5.2 构造器 `BatchBuilder`

`BatchBuilder` 由 Core 实现（`src/scheduler/scheduler_core/builder.rs`），绑定一次 `schedule` 调用。
两个队列各自只顺序遍历一次，但获取顺序、交错方式和抢占时机不受限制。Core 只守三条规则：

| 规则 | 原因 | 实现 |
| --- | --- | --- |
| 每个请求每步最多选入一次 | 槽位已分配、预算已扣 | 记录本步已选入集合 |
| 本步被抢占的请求不再取出、不能再选入 | 刚 release 又 allocate 是白做 | 放回 admission 队首时遍历位置同步后移，并记录被抢占集合 |
| 本步准入的请求不会再从 `next_running` 返回 | 它已在本批中 | `next_running` 跳过已选入的请求 |

- `schedule` 内 Core 先为 admission 请求 lookup，再按剩余 Budget 截短、对齐，调用
  `allocate`；成功才扣账、记入本批，admission 请求同时移入 running 尾部并把已计算数设为
  采用的前缀长度。
- `running_tail` / `preempt` 只考虑尚未选入本批的请求：已选入者的槽位已分配，抢占它
  需要回退扣账。按优先级从高到低选入的策略不受影响：尚未选入的 running 请求优先级都更低，
  受害者总能从中挑出，不需要像 vLLM PRIORITY 那样回退已选入的请求。
- 在途字段（`inflight_batches`、`pending_outputs`、`schedulable`）来自 Core 自身记录，
  不需要 ContextCacheManager 参与。

使用 `&mut dyn` 而非泛型，是因为策略以 `Box<dyn SchedulingPolicy>` 注入，
`schedule` 必须保持对象安全。

### 5.3 lookup 不失败

lookup 不获取页面引用、只对没有页表的请求调用，不返回错误；允许前缀索引切分和 LRU 更新。
前缀索引查询出错时 ContextCacheManager 降级为未命中（`tokens = 0`），只损失复用率。
后端整体故障在随后的 allocate / prepare 中以 Err 暴露，按 §8 Core 级失败处理。

## 6. Scheduler ↔ ContextCacheManager

对应代码：`src/kv_cache/context.rs`（接口 `ContextCache`，实现 `KvContext`）。它是 `KvCacheManager` + `PrefixCache`
的薄转换层，不增加独立服务，也不持有任何调度事实：已计算数在 Core（§4.2），
请求页表与前缀树在后端。每个方法都是一次 token 坐标到页表操作的直译：

| 方法 | 最小合同 | 后端操作 | vLLM V1 |
| --- | --- | --- | --- |
| `constraints()` | prefill / 状态 checkpoint 对齐，构造后不变 | `segment_alignment()` 与状态池能力 | — |
| `lookup(id, context, max)` | 只对没有页表的请求调用；返回不超过 max 的可采用前缀；不获取页面引用，允许 split / LRU 更新 | 现有 `find_prefix` + `find_reuse_depth().joint()` | `get_computed_blocks` |
| `allocate(id, hit, end)` | 页表覆盖到 end；首次分配时采用 hit；放不下返回 NoCapacity / Unsatisfiable，回滚本次页表资源 | `restore_from_match` + `allocate_tokens_page` | `allocate_slots` |
| `prepare(batch)` | 为本批生成执行视图，不分配 | 读页表组装 block table / slot mapping | 调度输出中的 block ids |
| `cache_computed(id, context, n)` | 整理 `[0, n)` 的完整 Append 页，并按实际前沿捕获状态 checkpoint | `save_tokens` / `dedup_segment` | `cache_blocks` |
| `release(id)` | 解除请求页表持有；无页表时为无操作 | `release_tokens_page` | `free` |

`CacheView = Box<dyn Any>` 是本批的执行视图，只保存同进程拥有所有权的数据，由 prepare
创建、借给 Worker launch，匹配的 Worker 适配器读取，Scheduler 不解释 payload。
它不持有 KV 资源：资源属于各请求页表，丢弃视图不释放任何东西，因此不需要
commit / abort 之类的批次级结束动作。借用 per-forward Frame 的 KvMeta 不放在视图里，
Worker 在 launch 内构造并拷入自有缓冲区。

所有方法返回前完成自己发起的 D2D（如 rolling 快照拷贝）。同步模式下 Core 只在没有在途
批次时调用 allocate / cache_computed / release，因此 ContextCacheManager 不需要 fence。

### 6.1 lookup 与 allocate

- lookup 直接使用已有 `PrefixCache::find_prefix`：允许 split 部分匹配的边并刷新 LRU，
  不增加只读查询接口。它不获取页面引用或创建请求页表，丢弃查询结果不需要资源释放。
- lookup 结果 `PrefixHit { tokens, checkpoint_hint, handle }` 中的 handle 是现有
  `PrefixMatch`，不持有引用。Core 在同一次 `schedule` 内紧接着对同一请求调用 allocate，
  期间不调用其他 Cache 方法；不采用的查询仍可能留下索引切分和 LRU 更新。
- allocate 先采用命中前缀（Append 共享页、Rolling 拷贝快照），再分配 `[hit.tokens, end)`；
  采用后的分配可以驱逐前缀节点、reclaim，请求页表已持有自己的引用，不受驱逐影响。
  恢复前需要回收时保护命中路径。首次分配在临时页表中完成，成功后才插入请求表；
  放不下时释放临时表，已有请求增长失败时回滚本次新增页，不影响已计算部分和其他请求。
- 投机时分配到 end + k；这只是槽位，Core 只把已确认的部分计入已计算数（§4.4）。

### 6.2 cache_computed：登记可复用前缀

每批执行成功并校验后，Core 对每个工作项调用 `cache_computed(id, context, computed)`。
同步适配器校验 `computed == table.tokens()`，此时才可用页表的分配范围登记已计算内容。
先整理完整 Append 页：以树中的共享页替换请求的重复页，并为新尾段建节点；再按实际
frontier、block 对齐和快照预算尝试捕获 Rolling 状态。状态必须包含同一位置的 conv 与
recurrent 两部分。已有节点先 dedup 再 fill，快照禁用、额度不足或捕获 OOM 时仍完成
Append 去重和登记，不能跳过整个 cache_computed。只有新增引用 / 页面已正确清理且复制
访问结束时，捕获 OOM 才能降级；其他设备或一致性错误按 Core 级错误处理。
拒绝草稿、末位未计算的输出与离格尾部都不在登记范围内。

例如 Full Attention 命中 3K、GDN joint 只有 2K，请求使用私有新页重算 `[2K,end)`。
即使一步执行到 4K，仍可在完成后把 `[2K,3K)` 的重复完整页换成缓存页的引用，并释放
新算出的重复页；不要求恰好在 3K 停步。仅实际在 3K 结束才能另行补存 state@3K（§4.3）。
去重必须等相关模型执行和复制结束，且以原缓存页仍可从索引找到为前提；下一批 Worker
重新读取请求页表。它消除可索引重复页的持续占用，不消除重算开销或执行期间的临时峰值。

### 6.3 容量与失败

release 只归还引用，不能声称显存立即可供其他池分配。ContextCacheManager 在容量压力下释放可驱逐
的 prefix 节点、调用 pool.reclaim，再尝试分配；Core 只决定请求级抢占。
容量按各 pool 的真实独立页面占用计算，不能累加共享页引用或提前扣除批后 dedup 收益。
GDN 池预留活动请求与快照两部分容量，适配器分别限制活动页表数和快照额度；每批请求预算
不能代替活动请求总量上限。`EngineConfig::prefix_state_slots` 默认为 `None`，实际使用
`max_num_seqs` 个快照 slot；服务启动参数 `--prefix-state-slots N` 可显式设置。
`Some(0)` / `--prefix-state-slots 0` 关闭状态快照和额外 checkpoint 切分，仍保留 Append 去重。
超长上下文、VA 页容量耗尽或多次驱逐 / reclaim 后仍无进展，必须有界失败：
单请求超限返回 Unsatisfiable，不能报告为 NoCapacity 让 Core 无限抢占重试。
allocate / prepare / cache_computed / release 返回 Err 时 Core 停止派发，尽力 release 全部
活跃请求并让 run 返回 Err。release 对不存在的页表成功，允许清理路径重复调用。

### 6.4 异步模式

ContextCacheManager 不感知在途批次。Core 按乐观坐标推进已计算数并 allocate 到乐观上限；
wait 后按实际接受数回退已计算数，再以实际值调用 cache_computed。页表中乐观多分配的槽位
留到下一批覆盖写入或请求结束时释放，不要求裁尾。release 只在该请求没有在途批次时调用。

## 7. Scheduler ↔ WorkerExecutor

对应代码：`src/scheduler/worker.rs`。执行拆成派发与等待两步，另有能力查询和逐请求清理：

```rust,ignore
fn capabilities(&self) -> WorkerCapabilities;
fn launch(&mut self, batch: &ExecutionBatch<'_>, view: &CacheView)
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

**launch** 的异步实现入队设备工作后返回；同步实现可以在这里执行完成，再由 wait 交付结果。
`batch` 与 `view` 只在调用期间借用，返回后仍需访问的 token、位置、slot mapping 必须先拷入
自有缓冲区（pinned / 设备）。返回 Err 表示没有派发任何工作，Core 按 Core 级错误处理。
一旦开始执行，结果或错误都放入句柄，由 wait 返回；当前同步实现没有句柄：Core 直接取得
`ModelRunner::execute` 的结果。异步设计里的 `InFlight = Box<dyn Any>` 只有同一 Worker
能解释，按值传给 wait。

**wait** 按 launch 顺序（FIFO）调用。普通完成与执行错误路径都先等待该批 kernel、必要的 prefix adopt /
pool.preserve 拷贝以及所有对 KV 的访问结束，使 Core 可以随后推进已计算数、
cache_computed 或 release，无需独立 fence 接口。跨批的设备侧状态可以继续保留，
CPU 侧跨批状态在 wait 中更新。同步模式下 Core 在 launch 后立即 wait。

Runner 的 `Frame` 统一持有上传、下载与 attention plan 使用的 pinned staging，helper
提前返回错误时也由 frame 的完成边界先 drain，再释放 staging 和复用 arena。如果同步失败而
无法确认设备访问结束，runner / cache 标记资源不可复用并返回致命错误；Engine 停止并保留
仍可能被设备访问的 arena、staging、权重和 KV，不能按普通失败路径释放这些 backing。

**为什么等待放在 Worker 上。** 形式上对应 vLLM 的 `AsyncModelRunnerOutput.get_output()`，
但等待由 `worker.wait(handle)` 执行而不是 `handle.wait()`：ngram / suffix 等 CPU 草稿方法
需要在拿到上一批采样结果后于 CPU 侧更新 Worker 状态，wait 需要 `&mut self`；句柄因此可以
只是轻量标识，event 与 pinned 缓冲区由 Worker 统一管理和复用，不需要共享可变状态。
代价是 `Box<dyn Any>` 需要 downcast，句柄交错 Worker 只能在运行时发现（返回 Err）。
以后若 Worker 跨线程 / 跨进程，句柄内部换成 `Receiver` 或 RPC future，Core 调用方式不变。

**句柄的 Drop。** 失败清理时 Core 可能不经 wait 直接丢弃句柄（例如异步模式下后续批次
launch 失败、整体按 Core 级错误退出）。Drop 不得在设备仍可能访问相关缓冲区时释放或复用
它们：资源留在 Worker 的实现须在复用前自行确认该批完成；句柄持有资源的实现须在 Drop 中
先同步。正常路径上 Core 总是 wait 每个句柄。

**跨批状态。** 支持 `chained_inputs` 的 Worker 按 request_id 保留：上一批该请求的输出
token（设备上）、实际接受数、投机时的下一批草稿。launch 中 `pending_inputs` 非空的项从
这份状态接入输入并修正位置；Worker 已知某请求在前一批停止（stop / 长度）时，其本批结果
标 `discarded`。Core 在请求 release 后调用 `WorkerExecutor::release(id)` 清理；抢占后恢复
的请求从已确认历史重算，不会使用旧状态。

成功报告必须为 batch 中每个 request 恰好返回一项。Core 在推进已计算数前逐项校验：

- `discarded`：accepted_tokens 与 logprobs 为空；verified_tokens 不超过本项预扣。
- 无 sample：accepted_tokens 为空，verified_tokens 等于计算范围长度。
- Normal：恰好一个输出，verified_tokens 等于计算范围长度。
- Speculative：计算范围长度为 1；1 <= verified_tokens <= 1 + k，
  且 1 <= accepted_tokens.len() <= verified_tokens。
- 输出数不超过 remaining_output_tokens；若含 stop token，它必须是该序列最后一个。
- 请求了 logprobs 时，`logprobs` 与 accepted_tokens 等长，每项 top 长度不超过 k；
  未请求时为空。
- 计算范围不越过本批已分配的槽位，所有长度运算安全。

正常拒绝草稿不是失败；仍确认 accepted 前缀。模型执行失败或报告不合法时按 §8 失败处理，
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
        budget = policy.budget()
        新建 BatchBuilder；policy.schedule(builder)，取候选的顺序与抢占时机由策略决定：
            选入 running 请求：起点 = computed，不 lookup；截短 → allocate
            选入 admission 请求：lookup → 截短 → allocate，成功即移入 running
            NoCapacity 时策略可抢占尚未选入的 running 请求（release，回 admission 队首）后重试
            （FcfsPolicy：先 running；本步无抢占时才准入；第一个选不上的 admission 处停止）
        Failed（独占也放不下）的请求：release 并发送 Finished { Failed }
        本批为空：有抢占 / 失败则重新规划，否则为策略错误
        为本批生成 WorkItem：同步按已确认历史；在途请求按乐观坐标 + pending_inputs（§4.5）
        cache.prepare → worker.launch → 推入 inflight；更新各请求 pending
        if inflight 未满: continue                 // 先填满流水线
    if inflight 为空:
        若已 Shutdown：结束其余请求并退出；否则阻塞等待命令；continue
    取 inflight 队首 → worker.wait
    Core 校验报告；已判定结束的请求，其结果按 discarded 处理
    推进各项已计算数（投机按实际接受数），cache.cache_computed 登记可复用前缀
    对非 discarded 项原地追加 accepted_tokens，依次发送 Token（附 logprobs）；更新 pending
    已结束且无在途批次的请求：cache.release、worker.release，移除并发送 Finished
    已结束但仍有在途批次的请求：打"待清理"标记，等其最后一个在途批次 wait 后再 release
    发送本批 StepStats
}
```

`max_inflight_batches == 1` 时，每次 launch 后流水线即满，下一步必为 wait，行为与逐批
同步执行完全一致。异步设计允许前一批设备执行与后一批规划 / launch 重叠。
同步实现没有单独的 wait 阶段，`wait_time` 恒为 0，不能据此推断重叠。评估异步收益还须结合在途批次数、
实际设备时间线及吞吐 / 延迟对照。

| 失败位置 | 处理 |
| --- | --- |
| allocate NoCapacity | 请求状态与页表不变；策略决定抢占后重试、跳过或停止（FCFS：running 抢占尾部，admission 停止准入）；也可先 wait 在途批次释放容量 |
| allocate Unsatisfiable | 仅该请求以 Failed 结束（有在途批次时走待清理流程），其他请求继续（§8.1） |
| allocate / prepare Err | 后端故障：按 Core 级错误处理 |
| launch Err | 没有派发任何工作；按 Core 级错误处理（先 wait 其余在途批次） |
| wait Err / 报告不合法 | 该批及其后全部在途批次都可能依赖它的输出：先 wait 其余在途批次，不推进已计算数、不发布任何新 token，按 Core 级错误退出 |
| cache_computed Err | 按 Core 级错误处理，不发布本批输出 |
| 后端 Err / 无法清理 / 策略不合法 | 停止新执行，wait 全部在途批次，尽力 release 所有活跃请求并返回 Err；完成状态未知的设备资源必须隔离，禁止释放或复用 |

没有批次级回滚：资源属于各请求页表，失败时逐请求 release 即可清理，已计算数之后的
槽位内容不会被读到。初版将非预期后端错误视为 Core 级失败，不实现复杂的逐请求
故障隔离或自动重试。
在仍可完成清理且事件通道可用时，为其余已接受请求发送 Failed 终态。
若后端已无法完成 release，run 返回错误；该后端实例不能继续复用。设备完成状态未知时，
销毁逻辑实例也不能释放仍可能被访问的物理资源，由后端隔离保留。

抢占可以发生在规划中的任何时候，但只能抢占没有在途批次、尚未选入本批的请求；
先 release，后迁移队列，已计算数清零，本步不再取出或选入它。已确认输出历史不变；
准入时重新 lookup，必要时回放 prompt 和历史输出。`FcfsPolicy` 与 vLLM 一致，本步发生过
抢占时不再准入新请求。
这比 vLLM V1 严格（vLLM 允许抢占在途请求，迟到结果按 stale 丢弃，依赖 GPU stream 顺序
保证 block 复用安全）；本设计以"release 前相关批次已 wait"代替 stream 顺序约束，代价是
容量紧张时可抢占的候选更少，必要时 Core 可先 wait 在途批次再抢占。

### 8.1 推进保证

为避免"分配失败 → 抢占 → 再失败"的活锁，每一轮规划须满足：

- allocate 返回 `Unsatisfiable` 的请求不再参与重试或抢占：Core 以
  `Finished { Failed }` 结束它（有在途批次时走待清理流程），其他请求继续。
  ContextCacheManager 负责判定"独占全部可分配资源也放不下"（如上下文超出 VA / 物理上限），
  不得把这种情况报告为 NoCapacity。
- 可被抢占的只有本轮开始时就在 running、且尚未选入本批的请求：本轮准入的请求已选入，
  被抢占者本轮不能再选入。因此不论策略按什么顺序抢占，单轮规划中抢占次数都不超过本轮
  开始时的 running 长度。FCFS 为 running 请求抢占尾部，最坏抢占到它自己为止。
- 策略不抢占时（FCFS 对 admission 请求即如此），running 中的请求继续执行并最终结束，
  释放容量。所有可抢占候选都在途时，Core 转去 wait 最早的在途批次；每次 wait 都使在途
  批次数严格减少。
- 本批为空但有抢占或失败时 Core 重新规划。空批轮次中没有请求被准入（否则本批非空），
  每轮都使 running 变短或使一个请求进入终态，因此连续的重新规划轮次有限。
- running 为空（没有请求持有页表）、没有在途批次时 allocate 仍报告 NoCapacity，
  说明 ContextCacheManager 误判：Core 将其当作 Unsatisfiable 处理（Failed 结束该请求）。

于是只要存在可执行候选或在途批次，每一轮要么成功派发一个非空批次，要么完成一个在途批次，
要么让至少一个请求离开 running 或进入终态；规划在有限步内结束。

## 9. 本次交付与后续实现

`src/scheduler/` 按参与方分模块，模块根放接口，实现放在子模块。接口模块是 `types`、`execution`、
`policy`、`scheduler_core`；`scheduler_core` 的子模块都是 Core 的私有实现，不对外导出。

| 文件 | 内容 |
| --- | --- |
| `types.rs` | Engine、Scheduler、Cache 与 Worker 共用的逻辑类型 |
| `execution.rs` | 一个批次的逻辑描述与结果：`ExecutionBatch`、`ExecutionReport` 等（§7） |
| `scheduler_core/execute.rs` | 把批次交给 `StepRunner`：核对页表、组装 `StepBatch`、校验并整理结果 |
| `policy/mod.rs` | `SchedulingPolicy`、`BatchBuilder` 接口与 `Budget`（§5） |
| `policy/fcfs.rs` | `FcfsPolicy`：running 优先 + admission FCFS + chunked prefill，容量不足时抢占 running 尾部；只产生 Normal |
| `scheduler_core/mod.rs` | `SchedulerCore`、`SchedulerConfig` 与 Engine 侧命令 / 事件类型（§3） |
| `scheduler_core/state.rs` | 请求表（含已计算数）与三个队列（§2） |
| `scheduler_core/core_loop.rs` | 命令处理、结束 / 关闭 / 失败清理（直接访问 `SchedulerCore` 私有字段，`step.rs` 同） |
| `scheduler_core/step.rs` | 一批的规划 → prepare → launch → wait → 校验 → 推进已计算数 / cache_computed → 发布 |
| `scheduler_core/builder.rs` | Core 的 `BatchBuilder`：取候选不 lookup，选入 admission 请求时 lookup 后紧接 allocate；不限定获取顺序，只守选入 / 抢占规则（§5.2）；统计 |
| `scheduler_core/budget.rs` | 本批剩余预算、已知范围截短与对齐（§4.3、§5） |
| `tests/` | 内存假 Cache / 确定性假 Worker 及闭环测试 |

**当前只实现同步、关投机的路径。** `SchedulerConfig` 有两个开关：

| 开关 | 默认 | 关闭 / 默认时的行为 | 开启 |
| --- | --- | --- | --- |
| `speculative` | false | 策略收到的 `max_draft_tokens` 恒为 0；策略若仍返回 `Speculative`，Core 一律按 Normal 规划，Worker 只收到 Normal 项；与 Worker 是否支持投机无关 | 未实现，`new` 返回 Err |
| `max_inflight_batches` | 1 | 同步：launch 后立即 wait | ≥ 2 未实现，`new` 返回 Err |

未实现的模式在构造时拒绝而非静默降级，避免调用方误以为已生效。
实现与接口合同的差异（均为合同允许的简化）：

- Core 对单步内的重新规划轮次设了上限，只用于发现违反 §8.1 的策略或 Cache，超限按 Core 级错误处理。
- allocate 返回 NoCapacity、而 running 为空时，按 §8.1 最后一条视为 Unsatisfiable。

测试覆盖：生成到长度 / stop、分块 prefill 对齐、running 不 lookup、admission 在第一个
选不上的请求处停止（预算与容量两种）、前缀复用与 namespace 隔离、抢占重算后输出连续、
策略自定顺序（先准入再跑 running、为 admission 请求抢占 running）、被抢占请求本步不能
重新选入、Unsatisfiable、Worker 失败、取消与关闭、Pending prompt、非法命令、logprobs、
投机开关关闭时的降级，以及未实现模式的构造拒绝。假 Cache 在 prepare 时核对 Core 给出的起点与自己观察到的
已计算数一致。align 测试还覆盖稀疏 checkpoint、尾部切分、预算受限的历史回放、跨步 hint
保留和非法提示拒绝；假 Cache / Worker 只验证调度逻辑。
真实链路为 `EngineCore → SchedulerCore → KvContext / ModelRunner`，
模型读写持久 Append K/V 与 GDN 状态；适配器在成功执行后登记前缀和去重。后端与 engine
测试分别验证页面引用、状态隔离、真实续算及容量处理，不能用 fake 测试替代这部分验证。
真实 Engine 测试还覆盖请求 seed 在 prefix reuse、其他请求采样及抢占重算后重放，真实
logprobs、取消后继续服务、事件通道断开后的退出，以及同步 launch 的执行计时。

实现顺序：

1. 同步闭环（`max_inflight_batches = 1`，`speculative = false`）：分块 prefill、普通 decode、
   前缀复用、取消、容量不足及抢占重算。**已实现。**
2. 打开 `speculative`：Core 的投机深度限制与扣账、投机报告校验；全拒绝、部分接受、全接受、
   stop 截断和投机后页表裁尾。
3. 异步流水线（`max_inflight_batches = 2`，`optimistic_positions = false`）：在途 Normal decode
   与 discarded 处理；投机请求自动退回逐批同步。结合 `StepStats`、设备时间线和吞吐 / 延迟评估收益。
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
