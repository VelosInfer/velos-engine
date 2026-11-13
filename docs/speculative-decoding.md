# 投机推理设计

| 项目 | 内容 |
| --- | --- |
| 版本 | V7，同步 develop 后，2026-11-08 |
| 范围 | 同步跨轮投机、ngram 与 Qwen MTP、混合 KV/state 恢复 |
| 原则 | 目标模型决定输出，草稿只提供候选；先完成验证与缓存提交，再发布输出 |
| 默认行为 | `max_draft_tokens = 0`，不开启投机 |

本文以当前可执行代码为准，不是性能达标声明。部分历史注释仍使用 V6 名称，或称
投机尚未实现；当前 native serving 已接入同步投机。异步流水线、随机拒绝采样和
通用设备事务接口仍未接入，不能据接口声明推断其已经可用。

## 1. 已实现范围与边界

| 能力 | 当前状态 |
| --- | --- |
| 草稿来源 | `NgramProposer`、`QwenMtpProposer` |
| 深度 | 配置为 0 关闭；开启时 1 到 4，调度可进一步截短 |
| 验证语义 | `temperature = 0` 时逐行与目标模型 argmax 比较 |
| 非 greedy 请求 | 使用普通采样，不验证草稿；启用 proposer 后仍可能有特征采集、MTP 对齐开销 |
| 批处理 | 同一目标批次可混合普通请求和投机请求 |
| 执行方式 | 同步；`launch` 内完成执行，`wait` 交付结果，无跨批执行重叠 |
| Engine 并行布局 | 当前服务装配仅接受 `tp=1, ep=1, rank=0` |
| Learned MTP | 一个 BF16 MTP 层，独立 append KV，复用目标 embedding 和 lm head |
| MTP 前缀命中 | 尚未缓存所需特征；准入时从位置 0 回放 |
| GPU | 需要相应原生库与构建依赖；源码树本身不是完整 GPU 运行环境 |

当前底座为 Engine `1d3b3d4`、Kernel `017b8ef`。服务可执行文件沿用上游新名称
`vllm-server` 和 `vllm-weightd`，这只是 Velos 内的入口名称，不是 Python vLLM。

Greedy 等价性依赖相同前缀下目标模型数值计算的一致性。验证算法正确不等于不同
kernel、batch shape、精度或硬件下必然逐 token 相同，见第 8 节。

## 2. 模块边界

```text
EngineCore
  -> SchedulerCore / FcfsPolicy
       -> KvContextCache: reserve / prepare / cache_computed / release
       -> RunnerWorker
            -> ModelRunner: target forward / features / state snapshot
            -> NativeProposer
                 -> NgramProposer
                 -> QwenMtpProposer: own runner + own KV + pair cursor
            -> ExecutionReport + next-round DraftTokens
       -> validate report -> commit cache -> publish tokens
```

| 组件 | 拥有的职责 | 不应承担的职责 |
| --- | --- | --- |
| Scheduler | 请求历史、版本、预算、草稿选取、完成条件、输出发布 | hidden state、设备指针和模型运算 |
| RunnerWorker | 整批预校验、目标验证、恢复重放、下一轮草稿编排 | FCFS 策略和公共前缀树管理 |
| ModelRunner | 位置与 attention metadata、forward、logits、特征、状态快照与 stream 完成 | 请求队列和 page accounting |
| KvContextCache | 目标页表、lookahead 容量、已计算边界、可复用前缀 | 用接受率推断 recurrent state |
| NativeProposer | 草稿生成及自己的跨轮状态 | 直接提交 token 或修改目标缓存 |
| Kernel / HAL | 设备算子、stream、内存和 native MoE 契约 | 接受/拒绝策略及 HTTP 输出 |

生产入口是 [Engine 装配](../src/engine/mod.rs)、[RunnerWorker](../src/engine/worker.rs)
与 [NativeProposer](../src/runner/proposer.rs)。
[speculative/runtime.rs](../src/speculative/runtime.rs) 是带可克隆状态的参考事务实现，
用于验证协议；不能把其深拷贝语义当作 GPU 指针的隔离机制。
[contracts.rs](../src/speculative/contracts.rs) 描述 `TensorLease`、`DeviceProposer`
等演进接口，native serving 当前采用具体函数组合，并未实现这里的全部 traits。

## 3. 一轮执行与跨轮交接

草稿在上一轮结束时生成，在下一轮经调度选取后验证。首个 prompt 批次没有上一轮
草稿，仍按普通 prefill 执行；追平历史并产生首个输出后，才能建立后续草稿。

```mermaid
sequenceDiagram
    participant S as Scheduler
    participant C as Target Cache
    participant W as RunnerWorker
    participant T as Target Runner
    participant P as Proposer
    S->>S: 选择已提交版本的草稿前缀，扣除验证预算
    S->>C: allocate + prepare，预留 anchor 和 k 个草稿位置
    S->>W: launch(ExecutionBatch)
    W->>W: 全批身份、位置、模式预校验
    W->>T: 保存投机项的 conv/GDN 状态
    W->>T: 混合批 forward(anchor + drafts)
    T-->>W: 验证/采样行 logits 与 decoder hidden
    W->>W: greedy 验证，截到 stop 或输出上限
    opt 存在未保留的查询尾部
        W->>T: 恢复状态并重放实际保留的前缀
    end
    W->>T: 确认 stream 完成
    W-->>S: wait 返回 ExecutionReport
    S->>S: 全批校验结果
    S->>C: 截断 lookahead，登记真实 computed frontier
    S->>S: 发布 token / 完成事件
    S->>W: prepare_drafts()，已结束请求先 release
    W->>P: 对齐已确认历史，生成下一轮草稿
    P-->>W: 与已提交版本绑定的 token 候选
    S->>W: take_draft_token_ids()
    W-->>S: 与新 committed_epoch 绑定的草稿
```

下一轮草稿在本轮目标校验、缓存提交和输出发布之后生成，不再阻塞已确认 token。
它仍是同步工作，会推迟下一轮调度，不代表与 target 并行或消除了草稿成本。
`draft_time` 单独记录该阶段，并包含在 `execute_time` 中；StepStats 在起草后发送。
`launch/wait` 的接口拆分目前不代表异步执行。`wait_time` 很小也不代表 GPU 空闲，
因为同步 worker 的主要工作在 `launch` 中完成。

### 调度条件与两种预算

只有同时满足以下条件才选取草稿：非首次准入、prompt 已完成、已知未计算范围恰为
最后一个 anchor、请求为 greedy、草稿版本及 anchor 匹配，而且有足够的验证预算。
Prefill、历史回放、无匹配草稿、随机采样都按 `Normal` 处理。

`k` 受已发布草稿长度、policy 深度、worker 上限、剩余输出数减 1、单项 token
上限及批次 total/decode 预算共同约束。目标侧按 `1 + k` 行计费，不按最终接受数
提前打折。保留额外的一个输出名额，是因为拒绝时有 replacement，全接受时有 bonus。

`next_draft_budget` 是下一轮 proposer 的独立上限，不是已经获准执行的目标查询行。
当前 builder 将其设为静态深度上限，再由 worker 按输出余量和终止状态截短，
尚无按接受率、延迟或批负载选择深度的控制器。

若额外 lookahead 分配返回 `NoCapacity` 或 `Unsatisfiable`，先去掉草稿重试普通
anchor，避免仅因可选投机空间不足而直接抢占或失败。设备错误等其他异常不做这种
降级。规则见 [builder.rs](../src/scheduler/scheduler_core/builder.rs) 和
[budget.rs](../src/scheduler/scheduler_core/budget.rs)。

## 4. Greedy 验证与接受边界

设 `s` 为查询起点，`e` 为已知查询的 exclusive end，`k` 为实际选中的草稿数。
稳态投机有 `e = s + 1`，目标输入是 `[anchor, d0, ..., d(k-1)]`。

| 数量 | 定义 |
| --- | --- |
| 验证范围 | `[s, e + k)`，共 `e - s + k` 行 |
| `m` | 本轮返回的输出数，稳态有 `1 <= m <= k + 1` |
| `retained` | `e - s + m - 1`，状态实际保留的查询行数 |
| `computed_end` | `e + m - 1`，目标状态的 exclusive end |
| frontier feature row | `retained - 1`，产生本轮最后输出的那一行特征 |

第 `j` 行 logits 预测其后继 token。若目标 argmax 等于 `dj`，继续；首次不等时
输出目标 replacement 并停止；全部相等时再从最后一行输出 bonus。平局选择较小
token ID。遇到 stop 或剩余输出上限立即截断，不再发布后续 token。Logprobs
来自对应的目标 logits，而不是 proposer 概率。

例：`s=10, e=11, k=3`，验证输入为 `[anchor, d0, d1, d2]`。

| 情形 | 输出 | m | computed_end | 保留的查询输入 |
| --- | --- | --- | --- | --- |
| 首个草稿拒绝 | `[replacement]` | 1 | 11 | `[anchor]` |
| 接受 d0，拒绝 d1 | `[d0, replacement]` | 2 | 12 | `[anchor, d0]` |
| 全接受 | `[d0, d1, d2, bonus]` | 4 | 14 | 全部 4 行 |
| d1 是接受的 stop | `[d0, d1]` | 2 | 12 | `[anchor, d0]` |

**最后一个已发布输出统一视为尚未 forward**，即使它恰好是已验证草稿里的 stop。
这样 Normal、replacement、bonus 和终止情况共享相同的边界约定，避免一位偏移。
中间 prefill 没有输出时，保留整个已知查询范围，`computed_end = e`。

预留容量不能替代实际查询长度。验证可能使用 `e+k`，恢复重放只使用
`computed_end`；attention 的可见 KV 长度和 causal offset 必须来自本次真实范围。
实现见 [KvMeta::from_ranges](../src/nn/kv_meta.rs)、
[WorkItem](../src/scheduler/worker.rs) 和 [QuerySpan](../src/speculative/contracts.rs)。

### 与设备采样路径的统一

普通推理通过共享的 `head_logits -> f32_logits` 路径完成 lm head、TP 词表重排和
设备端 cast。温度 0 调用设备 argmax，只回传 token ID；并列最大值固定选择最小
ID，不使用上游 top-k=1 的随机平局规则。NaN、正无穷或整行负无穷返回无效标记，
不能发布为 token。非 greedy 保留上游设备 softmax 和随机采样路径。

V7 的 TargetRow 采集使用同一 logits 路径。MTP target prefill 只投影采样位置，
验证批仍投影全部验证位置；拒绝后的无采样重放只采集 hidden。MTP 自身的对齐
在零预算时不计算 logits，有预算时只投影最后一行。选择性接口保留所有 hidden
行与原始 flat row 索引，没有投影的行明确以空 logits 表示。
`with_target_rows()` 配合普通 `execute()` 的完整采集契约不变；自定义 proposer
默认仍要求全行 logits，只有显式声明不需要时才启用选择性路径。
已投影位置仍回传全部词表 logits，hidden 仍回传主机，
在主机上验证并驱动 proposer。它不是设备端完整投机验证；普通 greedy 的紧凑回传
不能被计作 V7 已消除全词表传输。更新后必须重编原生 Velos kernel 库以包含 argmax。

## 5. 状态隔离、提交与失败

### 目标模型有两类状态

Append KV 保存逐位置 K/V。拒绝后，逻辑长度被截到 `computed_end`，多余页按缓存
策略释放；保留页中越界的旧字节不等于有效 KV，后续读取必须受实际长度约束。

Conv/GDN 是原地更新的滚动或递归状态。一次多行验证已经让它经过被拒绝 token，
仅缩短页表无法恢复。当前方案在验证前保存对应 slab，若
`retained < query_rows`，先恢复快照，再执行一遍保留的输入前缀。只在边界与全部
验证行一致时省去重放；EOS 或长度截断也可能触发恢复，并非只有预测错误才触发。

`StateSnapshot` 绑定 stream、目标 slot 和布局，复制完成后才标记有效。刷新失败
不能继续使用旧快照。Worker 按并发验证项的峰值复用快照槽位，普通项不做验证快照。
这省掉重复分配，但没有省掉每轮状态复制、同步以及拒绝后的 target 重算。

验证快照和前缀缓存 checkpoint 不是同一件事：前者保护当前未确认计算，后者服务
后续请求的已确认前缀复用。关闭 `prefix_state_slots` 不代表投机验证不需要快照。

### Arena 与完成边界

沿用上游的 device/pinned 双区域 sizing，以及逐层嵌套 frame：设备临时区在同一
stream 顺序内复用，避免保留所有层的中间结果。使用过 pinned host staging 的内层
frame 必须确认复制完成后才能覆盖；最外层 frame 在成功与失败路径都建立完成边界。
任何完成检查失败都会 poison arena，不再分配或复用，释放时隔离两块 backing。
测试诊断采集也计入 pinned sizing，避免仅在真实运行时增加未预留缓冲。

cuBLAS 使用上游缓存 handle 和调用方 workspace。workspace 可在同一 stream 内按序
复用，必须存活到相关 launch 完成；切换 stream 后重新设置 workspace，包括显式空
workspace。清理 cached handle 前确认设备工作完成，失败时不释放仍可能被访问的资源。

### 草稿身份与发布门槛

`DraftTokens` 绑定 `request_id`、`incarnation`、`committed_epoch`、
`anchor_position` 和 `proposal_id`。Scheduler 只能选其前缀，不能重排或替换；
Worker 在设备操作前复核身份与 token 前缀。请求 ID 复用不能复用旧 incarnation，
结束、抢占与失败清理必须释放旧草稿及 proposer 状态。

Worker 内部先暂存拥有独立所有权的历史与已保留 target rows。Scheduler 只有在
`wait` 成功、整批报告校验成功、所有缓存提交成功后才发布本批输出；先释放终止
请求，再调用 `prepare_drafts()`，最后接收对应新版本的草稿。
报告必须逐请求一一对应，包含正确查询行数、输出数量、已接受草稿前缀及 logprobs。

Native 路径不是可在任意异常后继续运行的完整事务引擎。执行或缓存提交失败走
Core 级清理，释放相关请求，不把半完成的本批输出交给客户端；内部部分更新不应
被解读为可以重试复用。若不能确认设备完成，则 poison/隔离相关资源，禁止回收给
下一批。参考事务模型的深拷贝回滚能力不能替代这条 native 故障边界。

发布后的草稿准备失败同样终止 Core 并清理剩余请求，但不能撤销已发布的正确目标
token。已完成请求保持成功，未完成请求收到失败；不得把起草失败伪装为空草稿继续
使用状态。结束、抢占和失败清理同时丢弃待起草输入，避免 request ID 复用时串用。

源码见 [快照与恢复](../src/runner/mod.rs)、[缓存提交](../src/engine/context_cache.rs)、
[报告校验和发布](../src/scheduler/scheduler_core/step.rs)。

## 6. 两种 Proposer

### Ngram

在已确认 token 历史中，从较长后缀向较短后缀搜索以前出现过的相同片段，复制其
后继 token 作为候选。服务装配的最长匹配窗口为 8，输出受深度预算约束；无匹配
返回空草稿。它不需要额外权重，但重复性弱时接受率可能很低。

当前 Ngram 保留完整 `TargetRow` 采集。它虽不使用模型 hidden/logits 来产生候选，
仍走兼容路径；空草稿
或普通请求不自动退回完全无 proposer 的低开销模式。这是尚待优化的接口粒度，
不能把“无草稿”当成“无投机开销”。

### Qwen MTP

MTP 输入按位置 `p` 对齐为 `(target_hidden[p], token[p+1])`，而不是同位置
token。这里的目标特征是 decoder 输出、最终 norm 之前的 hidden。模型先对
token embedding 与 hidden 分别做 pre-FC norm，再按 `[embedding, hidden]`
拼接，经 `H x 2H` FC、一个 full-attention MoE block、MTP final norm 和共享
lm head 生成候选。

每请求的 MTP `Entry` 有独立页表、已确认 pair `cursor` 和待配对 target features。
先截掉旧 scratch 尾部，把新确认的 shifted pairs 补到 cursor；缺少后继 token
的特征保留在 pending。只有 cursor 到达当前未 forward 的 anchor，才继续自回归
生成草稿。第一条候选来自对齐 forward 的输出，更多候选逐 token 执行 MTP，并用
上一步 MTP hidden 继续推进。生成结束后 scratch KV 截回 cursor，不作为已确认历史。

下一轮被拒绝或未选中的草稿不能直接当作真实 MTP 历史。对齐时重新使用目标确认
的 token/features。`max_tokens = 0` 只代表暂时不出草稿，不代表可以跳过 pair 对齐；
chunked prefill 必须继续累计状态。只有确认请求已终止才完全跳过 proposer。

当前 learned proposer 返回 `requires_prompt_replay = true`，准入的 prefix lookup
上限因此为 0。长 prompt、共享前缀和抢占后恢复可能付出明显成本。恢复目标 KV
并不能自动恢复 MTP pair cursor；未来缓存前缀时必须同时定义特征和 MTP 状态契约。

实现见 [mtp_proposer.rs](../src/runner/mtp_proposer.rs) 和
[MTP 模型与权重](../src/models/qwen3_5/mtp.rs)。随机权重模式仅用于执行链验证，
不能证明 learned 草稿的实际接受率或质量。

## 7. 性能成本与优化顺序

设一轮实际发布 `m` 个 token，比较相同负载下普通单 token decode 成本 `T1`。
下面是分项互不重复时的近似成本模型，不是当前已采集到的计时结果：

```text
T_round = T_target(1+k) + T_draft_align_and_generate
        + T_snapshot + T_restore_and_replay
        + T_host_transfer_and_sync + T_schedule_and_commit

T_per_output = E[T_round] / E[m]
speedup ~= T1 * E[m] / E[T_round]
```

只有总成本小于普通生成同样数量输出的成本才有收益。`k+1` 是输出上限，不是
保证的加速倍数；高接受率也可能被草稿成本、prefill 或数据搬运抵消。

| 当前成本 | 为什么可能变慢 | 后续方向，均不代表已实现 |
| --- | --- | --- |
| 验证行的 F32 全词表 logits 与全部 hidden 回传 host | MTP prefill/对齐已减少无用 logits，但验证仍在主机 | greedy 在设备端验证，只回传紧凑结果 |
| MTP 每请求对齐和串行草稿 forward | 深度增加带来额外小算子、同步与权重读取 | 独立批处理 draft 工作，复用 workspace，再评估多步融合 |
| 验证快照与拒绝重放 | 同一目标前缀可能 forward 两次 | 先测量恢复成本，再评估逐位置 checkpoint 或可回滚 state kernel |
| Learned MTP 禁用有效前缀跳过 | 短输出、长共享 prompt 难以摊销启动成本 | 联合缓存 target feature/MTP 状态，并检验命名空间与版本 |
| 每 forward sizing dry run | Host 遍历和 metadata 构造并未消失 | 按完整 shape/布局键缓存安全的执行计划 |
| 固定深度和串行下一轮草稿 | 低接受率或高并发时可能挤占主模型吞吐 | 基于实测净收益调节深度，允许按请求/批负载禁用 |
| 数值稳定策略 | 固定 tile 和逐 query attention 限制部分批量执行效率 | 将一致性策略独立评估，不宣称它是加速开关 |

建议优先顺序：先补分阶段计时与正确性守卫，再拆分不必要的行采集，其后做设备侧
greedy 验证与特征驻留，最后考虑 MTP batching、恢复机制和异步重叠。不能为追求
速度去掉 causal 长度、完成 fence 或状态恢复检查。

`max_draft_tokens = 0` 是干净的普通推理对照。只把某轮选中草稿数降到 0，仍然
可能保留 capture/MTP 开销，不适合作为性能报告中的“普通推理”。

## 8. 数值策略与 Kernel 配套

BF16 GEMM、attention 和 MoE 的计算形状可能影响舍入。普通一步一行与投机一次
多行使用不同 shape，即使算法上等价，也可能在接近的 logits 上选出不同 token。

可选 `stable-bf16` 对 BF16 linear 和 native MoE 使用 8 行 tile，尾部补齐独立
有效行；full attention 按各 query 的因果长度分别组织查询。它用于减少形状变化
带来的数值差异，会改变相对旧路径的舍入，也可能降低速度。比较时必须让普通和
投机两端同时启用或同时关闭，不能拿稳定策略对照另一种数值路径来宣称加速。
这也不是跨硬件、跨 kernel 版本 bitwise 一致的通用保证。

Engine 依赖同级 Kernel 的 HAL/CPU/CUDA crates。V7 使用的 vocabulary 展开、
张量变换和 native MoE 等能力需与 Engine 配套，不能只替换 Engine 源码或复用
不兼容的旧原生库。

`backend-cuda-moe` 当前接入的是限定形状的 vLLM/ATen BF16 MoE adapter，不是
通用的任意模型算子库。它检查 stream/设备、shape、workspace、地址重叠、ABI、
Torch 版本及配置的 manifest 标识；导出标识比较不等于 Rust 层重新计算动态库
文件哈希。原生库来源、构建和完整性验证仍须独立管理，本预览不包含该二进制产物。
参考 [HAL MoE](../../velos-kernel/crates/hal_api/src/moe.rs) 与
[CUDA adapter](../../velos-kernel/crates/backends/cuda/src/moe.rs)。

## 9. 验证与性能报告口径

| 契约 | 对应测试入口 |
| --- | --- |
| 深度 1 到 4 与普通 greedy 输出一致 | [engine_core.rs](../tests/engine_core.rs) |
| 各拒绝位置、stop、预算、过期草稿、失败不发布 | [参考协议测试](../src/speculative/tests.rs)，其中事务测试不等于 GPU 故障恢复验证 |
| Normal/投机混批行索引、终止跳过、零预算对齐 | [native_optimizations.rs](../tests/native_optimizations.rs) |
| 快照复用、部分复制失败、未完成快照拒绝 | [snapshot_reuse.rs](../tests/snapshot_reuse.rs) |
| frontier 位置与 overflow | [contracts.rs tests](../src/speculative/contracts.rs) |
| 真实 checkpoint 的 native MTP | [qwen_native.rs](../tests/qwen_native.rs)，opt-in，默认忽略 |

CPU 验证命令分别在对应仓库目录运行：

```sh
# velos-kernel
cargo test --locked --workspace

# velos-engine
cargo test --locked --all-targets
cargo test --locked --all-targets --features stable-bf16
cargo check --locked --bins --features stable-bf16
```

2026-11-08 同步后的 CPU 回归为 Kernel 142 项通过，Engine 默认 204 项、
stable-bf16 205 项通过，两种 Engine 模式各有 2 项原有忽略测试。
随后的首 token 优化本地回归为 Engine 默认 206 项、stable-bf16 207 项通过，
覆盖选择性 logits 数值/索引、提交后起草、终止清理与起草失败后的发布语义。

同日完成双 L40、TP=2、BF16 与 `stable-bf16` 的真实 checkpoint 验证。重新
编译自有 CUDA 库时发现 argmax 缺少数学常量头文件，补齐后构建与原生链接通过。
Kernel 集成测试 94 项通过，其中包含 CPU 契约与 CUDA 对照；GraphCapture
子检查因尚未实现而跳过，SM89 不运行 DeepGEMM 测试。真实 MTP 的四类文本、
深度 0 到 4、双 rank 共 40 组输出一致，10 组状态恢复及后续 logits 一致；
固定 token 分块回放的 640 个位置 hidden/logits 与 40 组最终状态逐位一致。

相同双请求混合长度负载下，每种配置 2 次预热、3 次正式测量取中位数，200 条
rank 记录全部保持输出一致。固定深度 2 相对普通推理的工作负载完成时间加速为
1.11 到 1.45 倍；短文本深度 4 约为 0.995 倍，差异很小，不应解释为显著退化。
优化前投机首 token 延迟更高，例如深度 1 的代码/推理样例从约 32/42 ms 增至
163/219 ms。该结果仅覆盖 native scheduler/runner、greedy、logprobs=3、
短输出和指定原生依赖，不是 HTTP 服务、高并发、其他硬件或相对 vLLM 的结论。
该历史测量复用了前缀缓存：普通推理可跳过热前缀，MTP 仍需从零回放。因此这些
差值是热请求的综合代价，不是等冷缓存下的纯投机开销，不能直接用来分解算子成本。

### 首 Token 优化后的复测

同日后续优化在相同双 L40 上重新通过 40 组完整模型/EOS 输出、10 组恢复、
640 个 hidden/logits 位置和 40 组最终状态检查；旧新版本输出一致。关闭跨请求
前缀复用、每配置两轮各 2 次预热加 5 次正式测量，取较慢 rank 的中位数如下。
总时延单位 ms，负载仍是长短双请求，非 HTTP。

| 场景 | 当前普通 | 旧版 MTP k=2 | 当前 MTP k=2 | vLLM eager | vLLM 编译/CUDA Graph |
| --- | ---: | ---: | ---: | ---: | ---: |
| 短文本 24+5 token | 469.9 | 394.3 | 364.5 | 1744.6 | 249.2 |
| 中文 64+5 token | 1204.3 | 910.3 | 839.4 | 4549.0 | 504.7 |
| 代码 64+5 token | 1234.5 | 812.2 | 700.9 | 4592.6 | 602.1 |
| 推理 64+5 token | 1280.0 | 1049.8 | 862.1 | 4712.3 | 698.2 |

MTP k=1 的冷前缀 TTFT 从 49.6/83.6/87.6/204.4 ms 降至
35.0/41.9/38.8/84.8 ms。短文本 k=1 总时延 329.3 ms，比 k=2 更合适。
热前缀仍有限制：代码/推理普通 TTFT 为 32.2/41.6 ms，而 MTP k=1 为
78.0/84.9 ms。目标 prefix cache 无法替代 MTP 特征与状态缓存。

vLLM 为 0.29.0，BF16/TP2/greedy/logprobs=3，同权重和 prompt IDs；eager
关闭编译、图、自定义 all-reduce 和异步调度，优化组恢复这些默认选项并确认
FULL_AND_PIECEWISE 图捕获。优化组每项 5 次正式样本，未测图加热前缀组合。
底层状态 dtype、KV 容量/布局、进程结构和舍入策略并不完全相同，不能称全参数
逐项等价。1792 条结果中 1680 条 Velos rank 记录跨旧新/深度/冷热输出一致；
112 条 vLLM 记录组内重复确定，但与 Velos 只有部分样例逐 token 相同。
与图优化 vLLM 比较，短文本和推理输出完全一致，中文和代码分别从第 18/35
个 token 起不同，尚未逐层定位。结论应是当前 Velos 首 token 更快、总时延
仍落后于图优化 vLLM，不是质量等价或全面超越 vLLM。

性能比较至少固定模型/权重版本、精度与数值策略、设备与并行度、原生库版本、
请求集合、输入/输出长度、并发、KV 容量、采样参数和冷热前缀状态。分别测试
`k=0/1/2/3/4` 与两种 proposer，并把编译、模型加载、warmup 与稳态分开。
与其他引擎比较时还应对齐 tokenizer、chat template、stop 与输出长度口径。

应报告 TTFT、端到端延迟、请求级 TPOT、输出 tokens/s、p50/p95、显存峰值，
以及每轮输出数、每位置接受率、实际选中/未使用草稿、对齐/验证/重放/复制耗时。
同步一轮可能一次发布多个 token，不能以 burst 内极短的事件间隔代替真实 TPOT。

现有 `StepStats` 有 schedule/execute/wait/draft 时间、verified/accepted token 数，
但存在以下边界：

- `accepted_tokens` 含 replacement/bonus，不是“接受的草稿数”。
- Native `verified_tokens` 记录主验证查询行，不累计恢复重放行和 MTP 行。
- 指标混合 prefill 与 decode，不能把两者总量直接当作草稿接受率。
- 现有字段不足以算完整设备工作量，阶段计时与草稿接受细分是后续待补项。

没有同配置 GPU 端到端测量前，不从 CPU 单测、单算子耗时或接受率推断优于普通
推理或其他引擎。

## 10. 配置与错误出口

服务参数使用 `--max-draft-tokens 0..4`，`--speculative-method ngram|qwen-mtp`。
真实 learned MTP 使用包含相应权重的 checkpoint；当前不能从 attached weight
daemon 方式加载 MTP。不要将测试随机权重的可运行性当作模型功能验收。

内部失败可能携带动态库路径或部署信息。HTTP JSON 与 SSE 通过统一 `ApiError`
出口屏蔽 5xx 原文，503 和其他 5xx 使用固定提示；原始详情留在服务端日志，
4xx 校验提示保持原行为。该边界不等于日志、CLI、模型输出或任意字符串都已脱敏。
设计文档及提交材料不应附带实际运行路径、凭证、私有日志或环境标识。
实现与回归见 [server/api.rs](../src/server/api.rs)。

## 11. 验证结论与总时延

真实模型权重、双 L40、TP=2、BF16 下，普通推理与 MTP 深度 1～4 已跑通：40 组输出对比、10 组回滚检查、640 个位置的 hidden/logits 对比通过。测试范围内，Velos 普通与投机输出一致。
但这是 native scheduler/runner 路径；HTTP 全链路和生产高并发尚未完成验收。

下面是预热后、关闭跨请求前缀复用、两个请求全部完成的总时延，越低越好：

| 场景 | Velos 普通 | Velos 投机 k=2 | 相对普通加速 | vLLM 编译+图 |
| --- | ---: | ---: | ---: | ---: |
| 短文本 | 469.9 ms | 364.5 ms | 1.29 倍 | 249.2 ms |
| 中文 | 1204.3 ms | 839.4 ms | 1.43 倍 | 504.7 ms |
| 代码 | 1234.5 ms | 700.9 ms | 1.76 倍 | 602.1 ms |
| 推理 | 1280.0 ms | 862.1 ms | 1.48 倍 | 698.2 ms |

![普通推理与投机 k=2 的总时延对比](images/speculative-latency.jpg)
