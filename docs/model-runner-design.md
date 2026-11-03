# Velos ModelRunner 设计

| 项目 | 内容 |
| --- | --- |
| 状态 | Draft — 用于架构评审 |
| 版本 | 0.3 |
| 最后核对 | 2026-10-21 |
| 适用范围 | `velos-engine` 单 rank 模型执行、paged KV cache、混合 full/linear attention |
| 参考实现 | [vLLM V1 GPUModelRunner](https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu_model_runner.py)、[vLLM KVCacheManager](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/kv_cache_manager.py)、[SGLang ModelRunner](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/model_executor/model_runner.py)、[SGLang ForwardBatch](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/model_executor/forward_batch_info.py)、[SGLang memory pool](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/memory_pool.py) |

> **设计结论**
>
> Velos 的 `ModelRunner` 应该是一个“单步执行器”：接收 scheduler 已经 reserve 好的 `PreparedStep`，把它编译成设备 metadata，提交一次 forward，并用 `StepHandle` 表达异步完成和资源回收。它不负责调度策略，也不拥有 page accounting。
>
> 当前实现已经形成可 bring-up 的同步执行链，但还缺少明确的 cache ownership、多 pool 绑定、事务式 reserve 和异步完成语义。vLLM 值得借鉴的是持久化输入与 cache group 组织，SGLang 值得借鉴的是显式 forward mode、`ScheduleBatch -> ForwardBatch` 分层和 hybrid state pool；两者的巨型 runner 都不应原样搬入 Rust。

## 四层运行状态 · 2026-10-21

当前模型顺序为 **GDN → GDN → GDN → gated full attention**。`Qwen35::build_model`
已将 loader 的 fused `in_proj_qkvz`、`in_proj_ba` 接到 GDN，三个线性层分别绑定自己的
conv/SSM state，full attention 使用独立的 append KV pool。状态形状来自 pool 的 `PartSpec::shape`，
Qwen 的私有配置无需重新放回公共 `ModelConfig`。

`execute_with_hidden` 支持显式传入 `[new_tokens, hidden]` activation bytes，用于前四层的实际
权重验证；模型带 `Head` 时，`execute` 从 token id 做 embedding。Qwen3.5 的 input、post-attention、Q/K
norm 使用 `1 + weight` 的 Gemma RMSNorm 约定。MLP 子层现在是稀疏 MoE（host 端路由 + 逐专家 GEMM），
runner 对需要采样的序列在最后一行执行 final norm、lm head 与采样（本段 MLP、embedding 与采样的描述已按
2026-11-03 的代码更新）。下面的四层验证使用显式 hidden，不等于端到端文本生成；全量检查点的端到端生成由
`tests/model_runner.rs` 覆盖。

集成检查涵盖三层 GDN 的 prefill/decode、单层 paged attention、跨页混合 batch，
并比较“一次 prefill 五个 token”和“prefill 四个 token 后 decode 一个 token”的 recurrent state。
`VELOS_TEST_WEIGHTS` 可指定真实 checkpoint 目录；不指定时使用 `.weight/qwen3.6-4layers`，
目录不存在则用四层 tiny fixture 和确定性随机权重。

当前接口、权重加载与 TP/EP 切分的完整实现说明见
[ModelRunner 实现与权重加载、切分](model-runner-implementation.md)。本文后续章节保留目标架构与对比，
其中 `PreparedStep`、`StepHandle`、`CacheLease` 等仍为目标类型。
历史环境、真实权重位置和本次验证命令记录在 [四层运行记录](model-runner-four-layer-run.md)。

## 阅读导航

1. [一页结论](#一页结论)：先看当前状态、缺口和目标边界。
2. [现状：当前 runner 到底做了什么](#现状当前-runner-到底做了什么)：对应仓库里的真实执行链。
3. [与 vLLM、SGLang 的对比](#与-vllmsglang-的对比)：设计取舍的依据。
4. [目标架构](#目标架构)：类型、模块和 ownership seam。
5. [单步协议与生命周期](#单步协议与生命周期)：从 reserve 到 reclaim 的完整顺序。
6. [落地计划与验收标准](#落地计划与验收标准)：如何从 bring-up 逐步收紧契约。

## 一页结论

### 当前状态

当前 `ModelRunner` 是一个可运行的同步竖向切片，执行路径如下：

```text
Scheduler allocate_tokens_page
  -> StepBatch / SeqStep
  -> StepRows::build
  -> sizing forward
  -> activation arena
  -> fresh recurrent state clear
  -> real forward
  -> K/V append 或 recurrent state update
  -> stream synchronize
  -> StepOutput
```

实现入口是 [`src/runner/mod.rs`](../src/runner/mod.rs)，KV operand 组装在 [`src/runner/kv_binding.rs`](../src/runner/kv_binding.rs)，page 分配和 accounting 在 [`src/kv_cache/kv_cache_manager.rs`](../src/kv_cache/kv_cache_manager.rs)。

### 生产化前的四个缺口

| 优先级 | 缺口 | 当前行为 | 影响 |
| --- | --- | --- | --- |
| P0 | 真实 I/O | `SeqStep::tokens` 只参与长度与 slot 计算；`execute` 的 hidden 使用零值；`execute_with_hidden` 接受显式 activations；sampled token 固定为 `0` | forward 结果没有模型语义，不能作为真实推理路径 |
| P0 | cache lifetime | `KvBinding` 保存 `'static` cache view，实际依赖 manager/pool 地址一直不变 | cache 重建、扩容和 runner 生命周期之间没有类型级保证 |
| P0 | pool 选择 | 通过 family 找第一个 append/rolling pool | 混合模型、多 attention shape 和多 cache group 无法表达 |
| P1 | 执行语义 | `execute` 内部同步 stream；`sync` 仍像异步 API 的补丁 | staging、arena、page reclaim 的安全边界不清晰 |

另有两个需要一起修正的契约问题：部分 wiring 路径使用 `assert!/expect`，以及 `KvCacheManager::allocate_tokens_page` 的文档承诺 all-or-nothing，但跨 pool 失败时还没有完整 rollback。

### 目标边界

`ModelRunner` 负责：

- 将 `PreparedStep` 编译成 packed input、位置、page indices、attention metadata 和 recurrent state metadata；
- 根据 `CachePlan` 将每个 layer 接到正确的 cache pool；
- 管理 compute stream、activation arena、persistent input buffer 和完成 event；
- 执行 embedding、decoder stack、final norm、lm head，以及 runner 所有的 sampler；
- 返回 `StepHandle`，让调用方知道何时可以复用 staging、释放 activation epoch、reclaim cache backing。

`ModelRunner` 不负责：

- request queue、continuous batching、优先级、抢占、停止条件；
- page free list、prefix cache policy、sequence accounting；
- tokenizer、权重加载和跨 rank 的调度策略。

### 目标形态

```text
Scheduler ── reserve/accounting ──> CacheAccounting
    │
    └── PreparedStep + CacheLease ──> ModelRunner
                                      │
                                      ├─ StepCompiler
                                      ├─ ForwardExecutor
                                      ├─ ModelIo / Sampler
                                      └─ CacheStorage views
                                             │
                                             └─ StepHandle ──> completion / reclaim
```

## 现状：当前 runner 到底做了什么

### 实际执行链

```mermaid
sequenceDiagram
    participant S as Scheduler
    participant K as KvCacheManager
    participant R as ModelRunner
    participant E as Executor
    participant M as Model layers

    S->>K: allocate_tokens_page(sequence table, new tokens)
    S->>R: StepBatch { table, tokens, sample }
    R->>R: StepRows::build + validation
    R->>E: sizing pass (counting arena)
    E-->>R: activation high-water
    R->>E: clear fresh recurrent state
    R->>M: real forward
    M->>M: append K/V or update recurrent state
    R->>E: synchronize stream
    E-->>R: sampled token
    R-->>S: StepOutput
    S->>K: release; reclaim after runner sync
```

### 当前模块分工

| 组件 | 当前职责 | 设计判断 |
| --- | --- | --- |
| `StepBatch` / `SeqStep` | 携带 page table、当前新增 token 和 sampling 参数 | 可作为 bring-up 输入；生产路径应升级为带 identity 的 `PreparedStep` |
| `StepRows` | 从 table 生成 packed rows、位置、page slots 和 batch metadata | 应拆为可独立测试的 `StepCompiler` |
| `KvBinding` | 初始化每个 full/linear layer 的设备 operand | 目前按 family 的第一个 pool 绑定，且依赖 `'static` view |
| `KvMeta` / `PrefillPlan` | 为一次 forward 构造 attention metadata | 当前默认一个 forward 一个 plan，隐含 homogeneous shape 假设 |
| `Executor` / `DeviceArena` | sizing、arena 分配、kernel 发射 | 同一 forward 做 sizing 与 real pass 是正确方向，应保留并加入 shape cache |
| `StepOutput` | 返回 sampled token | 目前只返回 sampled token（未请求采样的序列为 `None`），不返回 logits；应明确 logits 与 sampled 两种输出模式 |
| `KvCacheManager` | page 分配、sequence table、release/reclaim | 应继续由 scheduler/cache 层拥有 accounting，runner 只读稳定 storage view |

### Bring-up 限制

下面几项是当前代码的已知占位，不应被误读为最终协议：

- embedding、final norm、lm head 与采样已在 runner 内实现，但要求模型带 `Head`；不带 `Head` 的裸层栈输入零 hidden 且不能采样，`execute_with_hidden` 输入调用方准备的 activations；
- 采样在 host 与设备间往返：temperature 为 0 时在 host 上取 argmax，其余请求把 logits 在 host 上转成 F32 再上传，由设备 softmax 与后端 sampling kernel 抽样；
- MoE 路由在 host 上完成，需要读回 router logits 并同步，尚不支持 EP；
- `KvBinding::new`、部分 `KvMeta`/layout 校验仍以 panic 表达 wiring 错误；
- runner 通过 cache pool 的第一个 family 实例推断绑定关系；
- `execute` 已经等待 stream 完成，尚未真正返回异步完成句柄。

## 与 vLLM、SGLang 的对比

以下比较基于两者 `main` 分支在 2026-10-19 的源码，关注架构角色和边界，不追求逐行对应。vLLM V1 的 `GPUModelRunner` 是 worker 侧的厚模块；SGLang 则把高层 `ScheduleBatch` 转成面向 GPU 执行的 `ForwardBatch`。Velos 采用更小的 Rust 深模块，吸收边界和契约，不复制实现规模。

### 主对比表

| 维度 | Velos 当前 → 目标 | vLLM V1 | SGLang |
| --- | --- | --- | --- |
| Runner 输入 | `StepBatch` → `PreparedStep + CacheLease` | scheduler 结果加 runner 持有的 persistent `InputBatch` | `ScheduleBatch -> ForwardBatch` 两级结构 |
| forward mode | 当前隐式；目标显式 `ForwardMode` | prefill/decode、uniform/ubatch、CUDA graph 等由 runner/backend 组合决定 | 显式 `EXTEND`、`DECODE`、`MIXED`、`IDLE`、`TARGET_VERIFY` 等 |
| metadata | 每步构造 `KvMeta`/`PrefillPlan` | runner 持有 input、position、query starts、seq lens、request indices 等持久 buffer | `ForwardBatch` 直接持有 positions、seq lens、KV locations、sampling 和 speculative metadata |
| KV ownership | manager 与 binding 混合 → `CacheStorage` + `CacheAccounting` 分离 | `KVCacheBlocks` 等 opaque allocation result，按 cache group/spec 协调 | `ReqToTokenPool`、`TokenToKVPoolAllocator`、`KVCache` 三层分工 |
| 多 pool / hybrid | 当前取第一个 family pool → `CachePlan` 按 layer 显式绑定 | cache groups、KV specs、sliding window、external connector | full KV、SWA、index cache、Mamba/linear state 等独立 pool |
| 输入输出 | 当前 runner 内含 embedding / lm head / 采样（host argmax 或设备抽样），无 logits 输出模式 → `ModelIo + Sampler` | runner 内含 logits/sampler、async output copy | `forward()` 与 `sample()` 分开，便于异步和路径扩展 |
| 异步完成 | 当前同步 stream → `StepHandle + Event` | 独立 copy stream/event 将 sampled token 和 logprobs 搬回 host | forward stream、CUDA graph 和 overlap 路径由 runner 协调 |
| 图与性能 | 当前 sizing pass，无 graph cache → `BatchSignature` 与 graph shape cache | warmup、CUDA graph dispatcher、persistent buffers | eager runner、prefill graph runner、decode graph runner |
| speculative decode | 尚未实现 | proposer、rejection sampler、draft/target 路径集成在 worker runner | draft runner、target verify 和专门 forward modes |
| recurrent state | linear state prototype → 显式 state pool | 支持多种 attention/linear 组合，但细节分散在 worker/backend | Mamba/linear attention 使用独立 state pool 与 metadata |
| 代价与取舍 | 模块小、ownership 清楚；需要显式补齐 seam | 功能完整、吞吐优化丰富；runner 约 7,000+ 行，边界较厚 | mode 和 batch 分层清楚；Python runner 仍聚合较多 backend 责任 |

### 应该吸收的设计

| 借鉴点 | Velos 的落法 |
| --- | --- |
| vLLM 的 persistent input/metadata buffer | runner 复用 packed ids、positions、indptr、page indices 和 host-pinned staging，减少每步分配 |
| vLLM 的 cache group/spec 思路 | 用 `CachePlan` 描述 layer、pool、layout、dtype 和 addressing capability，不再依赖 pool 顺序 |
| vLLM 的异步 output copy | `StepHandle` 持有 output buffer 和 event；采样结果可在 copy stream 完成后交付 |
| SGLang 的 `ScheduleBatch -> ForwardBatch` | scheduler 产出高层 `PreparedStep`，`StepCompiler` 产出设备侧 `CompiledStep` |
| SGLang 的显式 forward mode | 让 `EXTEND`、`DECODE`、`MIXED`、`TARGET_VERIFY` 成为 plan 的输入，而不是通过长度猜测 |
| SGLang 的分层 memory pool | `CacheAccounting` 管 logical ownership，`CacheStorage` 管 VMM 地址与物理 backing；full KV 与 recurrent state 分开 |
| 两者的 graph shape 管理 | 以 `BatchSignature` 缓存 sizing/workspace，后续再加入固定 shape capture |

### 不直接照搬的内容

- 不把 scheduler policy、prefix admission、speculative policy 全塞进 `ModelRunner`；这些属于上层 orchestration。
- 不把所有 derived metadata 做成一个无法拆分的 `ForwardBatch`；full-attention metadata 和 recurrent-state metadata 应按 capability 分开。
- 不复制 vLLM 的巨型 worker；Rust 侧保持 `StepCompiler`、`ForwardExecutor`、`ModelIo`、`Sampler` 的深模块 seam。
- 不让一个 opaque batch 同时拥有 page accounting 和 device storage；这会重新制造当前 `'static` binding 的生命周期问题。

## 目标架构

### 模块关系

```mermaid
flowchart LR
    S[Scheduler] -->|PreparedStep| C[StepCompiler]
    A[CacheAccounting] -->|CacheLease| S
    CS[CacheStorage] -->|stable descriptors| C
    C -->|CompiledStep| E[ForwardExecutor]
    E --> IO[ModelIo]
    E --> L[Decoder layer stack]
    L --> K[KV append / recurrent state update]
    E --> SP[Sampler or logits output]
    E --> H[StepHandle + completion event]
    H --> S
```

### 核心对象

```rust
pub struct ModelBundle<'w> {
    pub model: Model<'w>,
    pub config: ModelConfig,
    pub cache_plan: CachePlan,
    pub io: ModelIo<'w>,
}

pub struct PreparedStep<'a> {
    pub sequences: &'a [PreparedSequence<'a>],
    pub total_rows: usize,
    pub mode: ForwardMode,
    pub signature: BatchSignature,
}

pub struct PreparedSequence<'a> {
    pub cache: CacheLease<'a>,
    pub input_ids: &'a [u32],
    pub sample: Option<SamplingParams>,
}

pub struct CacheHandle {
    pub storage: Arc<CacheStorage>,
    pub accounting: Arc<CacheAccountingHandle>,
}
```

对外 API 保持一个 facade，内部拆开职责：

```rust
impl ModelRunner {
    pub fn new(
        ctx: Arc<dyn DeviceContext>,
        bundle: ModelBundle<'_>,
        cache: CacheHandle,
        cfg: RunnerConfig,
    ) -> Result<Self>;

    pub fn execute(&mut self, step: &PreparedStep<'_>) -> Result<StepHandle>;

    pub fn wait(&mut self, handle: StepHandle) -> Result<StepOutput>;

    pub fn execute_blocking(&mut self, step: &PreparedStep<'_>) -> Result<StepOutput>;
}
```

| 模块 | 只负责什么 | 不负责什么 |
| --- | --- | --- |
| `RunnerPlan` | 校验 model/config/cache 的静态兼容性，保存 layer → pool 绑定 | reserve、调度、page free list |
| `StepCompiler` | 校验输入并生成 packed rows、indptr、slots、mode metadata | kernel launch、修改 accounting |
| `ForwardExecutor` | sizing、arena、staging、stream、event、kernel 发射 | sampling policy、prefix admission |
| `ModelIo` | embedding、final norm、lm head、logits 选择 | batch 调度、tokenizer |
| `Sampler` | temperature/top-k/top-p、RNG 和 sampled token | page ownership |
| `CacheStorage` | VMM reservation、layout、stable device address | sequence refcount、free list |
| `CacheAccounting` | reserve/release、prefix handle、reclaim、generation | layer operand 构造 |

### CachePlan：把隐含假设变成数据

```rust
pub struct CachePlan {
    pub attention: Vec<AttentionCacheBinding>,
    pub linear: Vec<LinearStateBinding>,
    pub attention_plans: Vec<AttentionPlanKey>,
}

pub struct AttentionCacheBinding {
    pub pool_id: PoolId,
    pub layer_index: usize,
    pub k: Operand,
    pub v: Operand,
    pub dtype: DType,
}

pub struct LinearStateBinding {
    pub pool_id: PoolId,
    pub state_index: usize,
    pub conv: Operand,
    pub ssm: Operand,
}
```

模型装配阶段就应检查 layer 数、page size、dtype、device、layout 和 parallel shard。只有存在对应 layer 时才构造 full-attention 或 recurrent metadata；full-only、linear-only 和 mixed 模型共享同一个 runner 接口。

`CacheStorage` 由 runner 和 scheduler 通过 `Arc` 共同持有；`CacheAccounting` 可以继续由 scheduler 串行修改。这样 runner 不借用 `&KvCacheManager`，也不需要把 cache pool 的设备地址伪装成 `'static` 借用。page 的 physical backing 只能在所有引用它的 `StepHandle` 完成后 reclaim。

## 单步协议与生命周期

### 从 reserve 到 submit

```mermaid
sequenceDiagram
    participant S as Scheduler
    participant A as CacheAccounting
    participant C as StepCompiler
    participant E as ForwardExecutor
    participant D as Device

    S->>A: reserve all pools
    A-->>S: CacheLease / page generation
    S->>C: PreparedStep
    C->>C: validate identity, rows, pages, mode
    C-->>E: CompiledStep
    E->>D: sizing / workspace lookup
    E->>D: clear fresh state
    E->>D: embedding -> layers -> IO -> sampler
    E-->>S: StepHandle(event, output, cache epoch)
    D-->>E: completion event
    S->>A: release/reclaim after completion
```

### `StepCompiler` 的检查

至少检查以下条件，并全部以 `Result` 返回：

- batch 非空，每个 `input_ids` 非空；
- `input_ids.len()` 不超过本序列本步已 reserve 的 query rows；
- page table 覆盖完整 cache length，page id 属于同一个 cache generation；
- `qo_indptr`、`kv_page_indptr`、`page_indices`、`last_page_len` 描述同一批 sequence；
- full-attention layer 有 attention binding，linear-attention layer 有 state slot；
- rows、pages、sequence count 可安全转换成 kernel 使用的整数类型；
- `PreparedStep::mode` 与 batch shape、模型 capability 相容。

每个新增 query row 的绝对位置是：

```text
[cache_tokens - new_tokens, cache_tokens)
```

输入 token、绝对位置、append slot 和 page table 必须来自同一次 reserve 快照，不能拼接不同 step 的 metadata。

### Sizing、forward 和 I/O

1. `StepCompiler` 生成 `CompiledStep`。
2. `ForwardExecutor` 用同一份 forward description 做 sizing；只计算 workspace 和 arena high-water，不发射真实 kernel。
3. 按 `BatchSignature` 缓存 sizing 结果。signature 至少包括 mode、序列数、每序列 query/cache length、attention plan、state presence、dtype 和 parallel spec。
4. 在同一条有序 compute stream 上清零新序列的 recurrent state。
5. 执行 `input_ids -> embedding -> decoder layers -> final norm -> lm_head`。
6. full-attention layer 写自己的 K/V slots；linear-attention layer 更新自己的 state slots。
7. 对需要采样的最后 query row 执行 sampler；否则返回 logits view。
8. 记录 completion event，返回 `StepHandle`。

```text
input_ids
   -> embedding
   -> decoder layers
   -> final norm
   -> lm_head
   -> logits
   -> sampler (optional)
```

`SamplingParams` 的约定：`temperature == 0` 是 greedy；正温度必须是有限值；`top_k == 0` 表示关闭；`top_p` 必须在 `(0, 1]`；RNG ownership 必须固定在 sampler 或 scheduler 之一。

### StepHandle 与状态机

```rust
pub struct StepHandle {
    pub completion: Box<dyn Event>,
    pub output: PendingOutput,
    pub staging: StepStaging,
    pub cache_epoch: CacheEpoch,
}
```

```text
Reserved ── compile ──> Compiled ── submit ──> Submitted
     ^                                             │
     │                                             │ completion event
     └──── reclaim after release <── Reclaimable <─ Completed
```

| 状态 | 允许操作 | 禁止操作 |
| --- | --- | --- |
| `Reserved` | 构造并校验 step metadata | 释放本步 page，或交给另一套 cache storage |
| `Compiled` | 分配 staging、arena、workspace | 修改 scheduler 的 accounting |
| `Submitted` | 做 host-side bookkeeping | 复用 staging、arena epoch、physical page |
| `Completed` | 消费 output，启动依赖 event 的 snapshot/copy | 在依赖 stream 未等待时 reclaim |
| `Reclaimable` | release page ref、回收 backing、复用 arena | 再次消费同一个 `StepHandle` |

### Stream 规则

默认可先使用一条 compute stream：

```text
compute stream: clear -> upload -> forward -> KV/state writes -> lm_head
copy stream:    rolling snapshot / prefix copy
event:          compute completion -> copy wait -> reclaim/reuse
```

不同 stream 之间必须通过 `record_event`/`wait_event` 建立依赖。bring-up 可以暂时把 copy stream 绑定到 compute stream，但限制应在 `RunnerPlan` 中验证并记录，不能依赖调用方默契。

## 错误、可观测性与不变量

### 错误模型

公共 runner 路径不应使用 `assert!`、`expect` 或 `debug_assert!` 处理外部输入、cache layout 和 device mismatch。建议统一到：

```rust
pub enum RunnerError {
    InvalidStep(String),
    CachePlanMismatch(String),
    DeviceMismatch,
    UnsupportedLayout(String),
    ShapeOverflow(String),
    OutOfMemory { retryable: bool, detail: String },
    StreamOrder(String),
    Sampling(String),
    Kernel(KernelError),
}
```

`reserve` 必须事务化：记录各 pool 的旧长度，按 pool 分配，任一失败就释放本次新增 page 并恢复旧长度；全部成功后才提交 sequence token length。`KvPageTable` 应带 manager/storage identity 或 generation，避免把其他 cache 实例的 table 传给当前 runner。

### Step trace

kernel trace 之外增加 step 级 trace：

```rust
pub struct StepTrace {
    pub step_id: u64,
    pub mode: ForwardMode,
    pub num_sequences: usize,
    pub total_rows: usize,
    pub cache_pages: usize,
    pub arena_bytes: usize,
    pub sizing_cache_hit: bool,
    pub sampled_sequences: usize,
}
```

这样可以区分 scheduler batch、compiler、sizing、kernel launch 和 completion latency，避免只看单个 kernel 而无法解释 step 级抖动。

### 长期不变量

1. 一个 query row 同时只有一个 token id、绝对位置和 append cache slot。
2. `qo_indptr`、`kv_page_indptr`、`page_indices`、`last_page_len` 来自同一 reserve 快照。
3. 每个 full-attention layer 只写自己的 K/V binding；每个 linear-attention layer 只更新自己的 state binding。
4. cache physical backing 的生命周期覆盖所有未完成的 `StepHandle`。
5. sizing pass 和 real pass 使用同一份 forward description。
6. malformed scheduler input、page id、shape overflow 和 layout mismatch 都以 `Result` 返回。

## 落地计划与验收标准

### 分阶段计划

| 阶段 | 目标 | 主要工作 | 退出条件 |
| --- | --- | --- | --- |
| Phase 0 | 固定 bring-up 契约 | `KvBinding`/`KvMeta` 增加 `Result` 路径；reserve rollback；layer/config 一致性检查；混合层集成测试 | 错误输入不 panic，reserve 失败无残留 allocation |
| Phase 1 | 补齐真实数据路径（embedding、final norm、lm head 与采样已落地） | logits 选择、packed input upload | token id 影响 logits，sample 不再固定为 `0`（已达成） |
| Phase 2 | 收紧 cache ownership | 拆 `CacheStorage`/`CacheAccounting`；引入 `CachePlan`、`PoolId`、generation；移除 cache 的 `'static` lifetime 假设 | runner 可独立于 manager accounting 生命周期存在 |
| Phase 3 | 支持异构模型 | 多 pool、full-only、linear-only、mixed、多个 attention plan、显式 `ForwardMode` | 同一 runner 接口覆盖三类模型和多种 shape |
| Phase 4 | 异步与性能 | `execute -> StepHandle`；event reclaim；persistent buffers；sizing cache；copy stream；评估 CUDA Graph | staging/arena/page 只能在 completion 后复用，性能路径可观测 |

### 验收清单

- [ ] 删除或 drop scheduler 的局部引用不会让 runner 的 cache device pointer 失效。
- [ ] 任意一个 pool reserve 失败都不会留下本次调用的部分 allocation。
- [ ] runner 不依赖 pool `Vec` 中“第一个 append/rolling pool”的位置。
- [ ] malformed step、page id、shape overflow 和 layout mismatch 都返回错误。
- [x] 输入 token id 实际参与 embedding，输出 token 来自真实 logits。
- [ ] `execute` 的异步/同步语义清晰，reclaim 只能在 completion 之后发生。
- [ ] full-only、linear-only、mixed full/linear 三种模型都通过同一个 runner facade。
- [ ] 不同 attention shape 可以使用不同 plan，不依赖 `debug_assert!` 暴露错误。
- [ ] CPU reference backend 覆盖 compiler、reserve rollback、真实 I/O 和结果选择。
- [ ] GPU backend 覆盖多 stream event 顺序、KV append 和 cache reclaim 生命周期。

## 参考源码与术语

### Velos 当前实现

- [`src/runner/mod.rs`](../src/runner/mod.rs)：`ModelRunner`、`StepBatch`、sizing/real forward 和当前同步语义。
- [`src/runner/kv_binding.rs`](../src/runner/kv_binding.rs)：layer 到 append/rolling pool 的 operand 绑定。
- [`src/kv_cache/kv_cache_manager.rs`](../src/kv_cache/kv_cache_manager.rs)：page table、reserve、release 和 reclaim。
- [`src/nn/kv_meta.rs`](../src/nn/kv_meta.rs)：paged attention metadata。
- [`src/nn/prefill_plan.rs`](../src/nn/prefill_plan.rs)：attention prefill plan。

### 术语

| 术语 | 含义 |
| --- | --- |
| `PreparedStep` | scheduler 已完成 reserve、可交给 runner 的单步输入契约 |
| `CacheLease` | 本步对 page table、generation 和 recurrent slot 的稳定引用 |
| `CacheStorage` | VMM reservation、layout、设备地址和 physical backing 视图 |
| `CacheAccounting` | page ownership、free list、prefix handle、release/reclaim 策略 |
| `BatchSignature` | 决定 metadata、workspace、arena 和 graph shape 的完整 batch key |
| `StepHandle` | 一次提交的唯一完成凭证，负责 output、staging 和 cache epoch 生命周期 |
| `ForwardMode` | `EXTEND`/`DECODE`/`MIXED`/`TARGET_VERIFY` 等显式执行模式 |

本文的目标是先把这些 seam 固定下来，再逐步提高 kernel、graph 和 speculative decoding 的覆盖面。任何新增优化都应先回答：它属于 scheduler、compiler、executor、I/O、sampler、storage 还是 accounting；如果无法回答，说明模块边界仍然不够清楚。
