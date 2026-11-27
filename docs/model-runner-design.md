# Velos ModelRunner 设计

| 项目 | 内容 |
| --- | --- |
| 状态 | 当前同步实现与后续目标架构 |
| 版本 | 0.4 |
| 最后核对 | 2026-11-03 |
| 适用范围 | `velos-engine` 单 rank 模型执行、paged KV cache、混合 full/linear attention |
| 参考实现 | [vLLM V1 GPUModelRunner](https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu_model_runner.py)、[vLLM KVCacheManager](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/kv_cache_manager.py)、[SGLang ModelRunner](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/model_executor/model_runner.py)、[SGLang ForwardBatch](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/model_executor/forward_batch_info.py)、[SGLang memory pool](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/memory_pool.py) |

> **设计结论**
>
> Velos 的 `ModelRunner` 应该是一个“单步执行器”：接收 scheduler 已经 reserve 好的 `PreparedStep`，把它编译成设备 metadata，提交一次 forward，并用 `StepHandle` 表达异步完成和资源回收。它不负责调度策略，也不拥有 page accounting。
>
> 当前实现已通过 `EngineCore → SchedulerCore → ModelRunner` 运行真实同步推理，包含请求级 RNG、真实 logprobs、跨 pool 分配回滚和执行后的混合缓存提交。`PreparedStep`、`StepHandle`、独立 cache storage 与异步完成仍是后续目标。vLLM 值得借鉴的是持久化输入与 cache group 组织，SGLang 值得借鉴的是显式 forward mode、`ScheduleBatch -> ForwardBatch` 分层和 hybrid state pool；两者的巨型 runner 都不应原样搬入 Rust。

## 四层运行状态 · 2026-10-21

当前模型顺序为 **GDN → GDN → GDN → gated full attention**。`Qwen35::build_model`
已将 loader 的 fused `in_proj_qkvz`、`in_proj_ba` 接到 GDN，三个线性层分别绑定自己的
conv/SSM state，full attention 使用独立的 append KV pool。状态形状来自 pool 的 `PartSpec::shape`，
Qwen 的私有配置无需重新放回公共 `ModelConfig`。

`execute` 在设备上按 token id 做 embedding。Qwen3.5 的 input、post-attention、Q/K
norm 使用 `1 + weight` 的 Gemma RMSNorm 约定。MLP 子层是稀疏 MoE，按 vLLM 0.27.1 在 Hopper 上的做法在设备上
完成，不读回数据：router 与 shared expert 走 cuBLAS；bf16 专家走 vLLM 的 CUTLASS MoE 流程（`moe_permute` →
CUTLASS 分组 GEMM → `silu_and_mul` → 分组 GEMM → `moe_unpermute`），FP8 专家走 vLLM 的 DeepGEMM 流程（128 行
对齐的 permute → 逐 token 量化 → DeepGEMM contiguous 分组 GEMM）；不超过 256 token 时 shared expert 在第二条
stream 上与路由专家并行。runner 对需要采样的序列在最后一行执行 final norm、lm head 与采样（本段
embedding 与采样的描述已按 2026-11-03 的代码更新，MoE 按 2026-11-08）。随机权重的层验证不等于端到端
文本生成；全量检查点的端到端生成由 `tests/model_runner.rs` 覆盖。

集成检查涵盖三层 GDN 的 prefill/decode、单层 paged attention、跨页混合 batch，
并比较“一次 prefill 五个 token”和“prefill 四个 token 后 decode 一个 token”的 recurrent state。
`VELOS_TEST_WEIGHTS` 可指定真实 checkpoint 目录；不指定时使用 `.weight/qwen3.6-4layers`，
目录不存在则用四层 tiny fixture 和确定性随机权重。

当前接口见 [`src/runner/mod.rs`](../src/runner/mod.rs)，权重来源与服务装配见
[`src/server/engine/`](../src/server/engine/)。本文后续章节保留目标架构与对比，其中 `PreparedStep`、
`StepHandle`、`CacheLease` 等仍为目标类型。Engine 支持张量并行（`tp >= 1, ep = 1`）：
同一进程内每个 rank 一个线程、一张设备，各自持有 scheduler / KV cache / runner 的完整副本。
rank 0 持有真实命令通道，把每次取命令的结果和每步的执行报告转发给其余 rank，
各 rank 因而做出相同的调度并提交相同的 token（见 [`src/server/engine/tp.rs`](../src/server/engine/tp.rs)）。
EP 和跨进程多 rank 尚未实现。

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
  -> 原始 logits / 请求级采样 / 可选 logprobs
  -> Frame::finish：drain 后释放 staging
  -> StepOutput → Worker.wait → cache_computed → 发布输出
```

实现入口是 [`src/runner/mod.rs`](../src/runner/mod.rs)，KV operand 组装在 [`src/runner/kv_binding.rs`](../src/runner/kv_binding.rs)，后处理与采样在 [`src/runner/sampler.rs`](../src/runner/sampler.rs)，page 分配和 accounting 在 [`src/kv_cache/kv_cache_manager.rs`](../src/kv_cache/kv_cache_manager.rs)。

### 当前仍保留的限制

| 优先级 | 缺口 | 当前行为 | 影响 |
| --- | --- | --- | --- |
| P0 | cache lifetime | `KvBinding` 保存 `'static` cache view，实际依赖 manager/pool 地址一直不变 | cache 重建、扩容和 runner 生命周期之间没有类型级保证 |
| P0 | pool 选择 | 通过 family 找第一个 append/rolling pool；当前 Qwen 混合模型可运行 | 多个同 family pool、异构 attention shape 和多个 cache group 尚未显式建模 |
| P1 | 执行性能 | `execute` 同步完成；请求级 RNG 暂以逐行 sampling kernel 实现 | 尚无异步执行重叠，随机采样每请求增加一次 kernel launch |
| P1 | 数据搬运 | logits 仍经过 host，未缓存 sizing 结果 | 需要后续设备侧处理与持久 buffer 优化 |

部分 wiring 路径仍使用 `assert!/expect`。`KvCacheManager::allocate_tokens_page` 已实现跨
pool 失败时的增量回滚；runner 的 `Frame` 已统一持有 staging，普通错误路径先 drain 再释放，
同步失败则隔离仍可能被访问的资源。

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
    R->>E: Frame::finish / synchronize stream
    E-->>R: sampled token + optional raw-logit logprobs
    R-->>S: StepOutput
    S->>K: cache_computed / checkpoint / dedup after wait
    S->>K: release finished requests
```

### 当前模块分工

| 组件 | 当前职责 | 设计判断 |
| --- | --- | --- |
| `StepBatch` / `SeqStep` | 携带 page table、当前新增 token 和 sampling 参数，含可选 `SequenceRng` 与 logprobs 需求 | 当前生产输入；带 identity 的 `PreparedStep` 仍为目标 |
| `StepRows` | 从 table 生成 packed rows、位置、page slots 和 batch metadata | 应拆为可独立测试的 `StepCompiler` |
| `KvBinding` | 初始化每个 full/linear layer 的设备 operand | 目前按 family 的第一个 pool 绑定，且依赖 `'static` view |
| `KvMeta` / `PrefillPlan` | 为一次 forward 构造 attention metadata | 当前默认一个 forward 一个 plan，隐含 homogeneous shape 假设 |
| `Executor` / `DeviceArena` | sizing、arena 分配、kernel 发射 | 同一 forward 做 sizing 与 real pass 是正确方向，应保留并加入 shape cache |
| `Frame` / `Staging` | 统一持有本步 pinned 缓冲区；`finish` / Drop 在释放前 drain | `frame_on` 使用实际执行 stream；同步失败时禁止复用 backing |
| `StepOutput` | 按序列返回 sampled token 和可选真实 logprobs；未请求采样的序列为 `None` | 不返回完整 logits；独立 logits 输出模式仍为目标 |
| `KvCacheManager` | page 分配、sequence table、release/reclaim | 应继续由 scheduler/cache 层拥有 accounting，runner 只读稳定 storage view |

### Bring-up 限制

下面几项是当前代码的执行边界与限制：

- embedding、final norm、lm head 与采样已在 runner 内实现；`Model::new(embed, layers, post)` 必须给出 embedding 表和 `PostProcess`（final norm、`lm_head`），没有不带它们的裸层栈；
- 采样在 host 与设备间往返：temperature 为 0 时在 host 上取 argmax，其余请求把 logits 在 host 上转成 F32 再上传，由设备 softmax 与后端 sampling kernel 抽样；
- MoE 的 top-k 路由、按专家分组、分组专家 GEMM 与加权合并都在设备上，不读回 router logits；bf16 与 FP8（128×128 block scale）专家都支持，尚不支持 EP；
- `KvBinding::new`、部分 `KvMeta`/layout 校验仍以 panic 表达 wiring 错误；
- runner 通过 cache pool 的第一个 family 实例推断绑定关系；
- `execute` 已经等待 stream 完成，尚未真正返回异步完成句柄。

### 当前采样与完成契约

Scheduler 持有已确认输出数。`SchedulerCore` 将每次采样的 `seed`、`output_index` 和
`logprobs` 需求完整传给 `SeqStep.sample`，其中 `rng: Some(SequenceRng { seed,
output_index })` 使用请求 seed 与 `output_index * 32` 的 offset。未提供请求 RNG 的独立
runner 调用使用固定种子 0 的独立流（runner 持有偏移）。中间 prefill 和历史重算不采样，不推进请求输出序号。

HAL 当前只支持整批共享 RNG，且行号属于随机流。因此 forward、LM head 和 softmax 保持
batch 执行，随机采样逐请求发射一行 kernel，在同一 stream 上统一拷回结果。固定 logits、
相同后端与采样算法下，同一请求的随机流不受合批、重排或其他请求结束影响；不同后端和
forward 数值差异不在逐 token 一致性的保证范围内。

`StepOutput.sampled` 和 `StepOutput.logprobs` 都按输入序列排列。logprobs 来自未经过
temperature / top-p 变换的原始 logits，经稳定 log-softmax 计算；`None` 不计算，
`Some(0)` 仅返回 sampled token 的值，`Some(k)` 额外返回按概率降序的前
`min(k, vocab_size)` 项。HTTP 当前仍拒绝 logprobs，Engine token 接口已返回真实结果。

`SchedulerCore` 在交给 runner 前做的预检错误直接返回；`ModelRunner::execute` 同步返回
`Result<StepOutput, StepError>`（设备完成无法确认时 `StepError::device_lost()` 为真，Core 据此把 Cache 标记为不可复用）。Frame 从第一次上传前就持有
本步 staging，metadata、prefill plan 与采样的提前失败不会提早释放 pinned
内存；`finish` / Drop 在资源释放前完成 drain。同步失败时 `completion_known()` 为 false，
arena、staging 和相关 KV / 权重被隔离保留，Engine 停止，不再复用该执行实例。

成功路径在 wait 后才推进 `computed`、调用 `cache_computed` 并发布输出。GDN checkpoint
仍只保存实际步末且 block 对齐的状态；Full Attention 的重复完整页在执行及相关复制结束后
去重。Worker 每批读取最新页表。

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

本节描述 `PreparedStep` / `StepHandle` 的后续目标。当前同步执行与资源完成边界见上文
“当前采样与完成契约”，尚未实现这里的 event 句柄、sizing cache 或独立 copy stream。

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

`SamplingParams` 的约定：`temperature == 0` 是 greedy；正温度必须是有限值；`top_k == 0` 表示关闭；`top_p` 必须在 `(0, 1]`。请求输出序号由 scheduler 持有，runner 按请求提供的 seed / output_index 派生采样位置；无请求 RNG 时才使用独立 runner 的全局流。

### Segment 与 Decode CUDA Graph

**Segment 抽象**（`nn/segment.rs`）：一个 `Module`（层）由有序的 segment 组成，共享**这一层的 `Frame`**（生命周期等于一层）。每个 segment 通过 `Module::replay(i, inputs)` 声明自己能否重放（`Replay::Yes` / `No`）：

- `Yes`：所有 launch 只用固定地址和固定形状，不把本步 host 算出的值（长度、slot、token id）烤进参数；
- `No`：每步都要在图外重新调用（例如 prefill 的 attention，plan 取决于本步各序列的长度）。

segment 之间通过这一层 `Frame` 的命名张量表（`Frame::put` / `take`）传递张量，没有别的通道；未放进表里的临时张量只属于这个 segment。`Frame` 本身只认名字，不知道名字的含义。录制时 `Model::forward_with` 在每个 segment 之前调用 `Frame::checkpoint`，记下此刻的分配游标和表里的内容；重放时在每个要运行的 segment 之前调用 `Frame::resume`，把游标和表恢复成录制时的样子。这是 `No` 的 segment 夹在已重放的图之间时，找回前面被跳过的 segment 产物的方式；恢复时如果游标和录制时不一致（前面运行过的 segment 分配得不同）会报错，不会静默读错地址。目前的切分：全注意力层是 `prepare`（Y）→ `attend`（decode 为 Y，prefill 为 N）→ `project`（Y）；GDN 层是 `project`（Y）→ `scan`（decode 为 Y，prefill 为 N）→ `project_out`（Y）；MoE/MLP 是单个 segment（Y，因为共享专家的 stream fork/join 不能跨图边界）。

**一次遍历，三种执行方式**（`ExecuteType`）：`Model::forward_with` 是对层栈的唯一一次遍历，每个 segment（以及层末拷贝）先问当前的 `ExecuteType`，遍历结束时调用一次 `end`。embedding 在遍历之前、final norm / lm head / cast 在遍历之后，不问 `ExecuteType`，每步都正常 launch：

- eager：`Eager`，全部运行；
- 录制：`Recorder`，遇到连续的 `Yes` 就 `begin_capture … end_capture` 成一张图（段首记 `Launch`，其余记 `Skip`），遇到 `No` 就先结束当前图并正常运行，每层的 `Frame` 由它换成会记检查点的录制 frame；`end` 时关闭仍开着的那张图，使其后的 head 不被捕获；
- 重放：`Replayer`，只按录制时给每个 unit 记下的角色走，不在重放时推断：`Launch(g)` 是一段连续 `Yes` 的第一个 unit，launch 第 g 张图并跳过；`Skip` 是同一段的其余 unit，跳过；`Run` 是 `No`，正常运行，该层的 `Frame` 由它换成能按录制恢复的 frame，用本步的输入运行。unit 的数量或 `Replay` 标记和录制不一致就报错。若录制里没有任何 `Run`，重放不需要任何层记录，用普通 frame。

纯 decode 步的所有 segment 都是 `Yes`，所以整个层栈录成一张图（embedding 和后处理在图外）；`GraphConfig::eager_attention` 把 attention 强制设成 `No`，用 decode 来验证 prefill 需要的分段重放。prefill 本身还不走 graph：GDN 的 conv/scan 这两个依赖 host 长度的 kernel 已经能用只由形状决定的上界（`max_seq_len_bound`）来 launch，并支持 padding 序列（`PAD_STATE_SLOT`），所以它们在 kernel 层可重放；缺的是 engine 侧按 token 数分桶、用 padding 序列补齐，以及 attention 的 plan workspace 在录制和重放之间的地址稳定。

**开关**只有一处：`RunnerConfig::graph`（`None` 为 eager）；服务端对应 `--decode-graphs`，默认关闭。两种模式跑的是同一份 forward 代码，差别只在输入放在哪里、遍历时 hook 怎么决定。

- **输入打包**：一步里随 step 变化的设备侧数据（token id、position、cache slot、attention 的 indptr / block table、state slot）打成一个 `i32` buffer（`runner/step_meta.rs`），一次 H2D。eager 按本步精确大小放进 frame；graph 按 bucket 大小放进地址固定的 buffer。
- **kernel 从设备读索引**：embedding 用 `Executor::embedding`（ids 在设备上），KV 写入用 `Executor::paged_kv_append`（slots 在设备上），不再有按 host 已知地址循环的 `copy_d2d`。
- **attention plan**：graph 模式用 `PagedGraphMode { uniform_q_len: 1 }`，plan 只取决于 batch 形状；每次重放前在图外就地重新 plan（同一块 workspace）。
- **bucket 与 padding**：batch 向上取到最近的 bucket（1、2、4、…），多出的行是单 token 的 padding 序列：K/V 写一个预留 page，state slot 为 `PAD_STATE_SLOT`（不读写状态）。预留 page 由 runner 构造时从 KV 池取得（`KvBinding::reserve_padding`），table 由 runner 持有；engine 只需在 KV 预算里留出 `ModelRunner::padding_pages()`。
- **哪些步走 graph**：每个序列在已有上下文上追加 1 个 token、至少一个序列要采样、batch 不超过最大 bucket。采样序列可以不是全部，也可以要 logprobs（尾部和 eager 走同一个 `sample`）。prefill、混合 batch、tensor parallel 都走 eager。
- **图的边界**：图覆盖 `Model::forward_with`，输入是 embedding 写入 `hidden` 的结果，输出是回写到 `hidden` 的最后一层输出，`hidden` 的地址由 arena 的确定性分配固定。embedding、final norm、lm head、cast 与采样都在重放前后由 runner 逐步 launch，采样与 eager 是同一个 `sample`（head 只算本步真实的采样行，不含 padding 行）。
- **arena 容量**：重放前没有 sizing 遍，而尾部（采样的 `[行数, 词表]` F32 概率与组合 kernel 的中间矩阵、采样 kernel 的小状态 workspace、logprobs 的 pinned 暂存）和 graph-stable 的层栈（decode 下第二条 stream 的 GEMM scratch 等）的分配都不同于 eager。所以 arena 在 `ModelRunner::new` 里按 `StepLimits`（`max_tokens`、`max_seqs`、`max_context`）一次量好：eager 方面对几个合成的最坏步（单序列长 prefill、`max_seqs` 个 decode、两者混合、全部序列各带长 chunk）、graph 方面对最大 bucket 的 graph 步，尾部都按"每行都采样、都要 logprobs"的贪心、温度、混合三种参数各量一遍，取最大值。attention plan 的 scratch 不随 batch 大小单调（最大的 batch 不拆分 KV、float scratch 为 0，几个短请求配很长的上下文反而最大），所以单独按形状网格扫描并并上 graph 模式小 batch 的上界，每个合成步里把它自己的 plan 换成这个上界的 2 倍；所有 workspace（GEMM、MoE 的 permute 与分组 GEMM、GDN prefill、采样、attention plan）都经 `Frame::workspace` / `pinned_workspace` 申请，这是唯一的入口：sizing 用的 counting arena 对每个 workspace 按 `WORKSPACE_FACTOR`（2）倍计费，真实 arena 按实际大小分配，所以新增算子只要走这个入口就自动有余量，不用逐个算子去看；激活与 staging 按实际大小计，不加余量。采样的大头不在 workspace 里：贪心抽样的 top-k 掩码 logits 与 softmax 概率两张 `[行数, 词表]` F32 矩阵（默认 `max_num_seqs` 为 1024、词表 248320 时各约 970 MiB）是 HAL 的 tensor 操作数（`SamplingTemps`），按 tensor 精确计，不乘余量；workspace 只剩 radix 直方图这类每行约 3 KiB 的 kernel 状态。（debug 构建里用 `Frame::tensor` 申请 `U8` 会直接报错，防止绕过这个入口。）之后任何一步都不再 sizing，arena 也不再增长，图的地址因而始终有效；超出 `StepLimits` 的步在 `execute` 入口被拒绝。
- **录制时机**：首次用到某个 bucket 时录制，或由 `warm_graphs()` 提前录制；录制失败会告警并关闭 graph，回到 eager。arena 不再增长，已录制的图始终有效。

### 显存预算

每个 rank 在启动时按下面的顺序分配显存（`src/server/engine/budget.rs`，由 `serve` 驱动）：

1. 权重；
2. activation arena：按 `StepLimits` 一次量好并分配（见上），之后不增长；
3. decode graph 的固定缓冲（每个 bucket 的元数据与 attention plan workspace）：`warm_graphs` 时分配；
4. KV 池只保留虚拟地址（`VmmManager::new` 不提交物理内存），所以它的大小是**物理内存的上限**，不是已占用的显存：此时设备上还空闲的显存乘以 `gpu_memory_utilization`（默认 0.9），按池折成页数，再与配置要求的页数取较小值作为各池的 cap。给出 `kv_cache_tokens` 时不按空闲显存算，沿用配置。各 rank 取所有 rank 能承受的最小 cap（`Rendezvous::agree_min`），因为 cap 影响准入与抢占，必须一致；
5. 每个池提前映射设备显存的 `kv_premap_fraction`（默认 2%，不超过该池的 cap，各池合计不超过预算），让最初的请求直接落在已有物理内存上，其余按需映射；
6. 校验：每个池的 cap 要放得下一条 `max_model_len` 的请求（graph 开启时再加一页 padding），各池合计放得下预算；否则带着具体数字报错，引擎不启动。graph 开启时 padding 表永久占每个池一页（state 池是一个 slot），池按配置要求的页数再加上这一页来定大小（`KvSizing::held`），所以恰好放得下 `max_num_seqs` 条请求的配置照常启动；`KvContext` 把建好时已被占用的页记为 held，不算作请求的页，也不算作前缀快照；
7. 把各块容量（空闲显存的变化、arena、graph 缓冲、各池的页大小、cap、提前映射量）打印到日志。

`StepLimits::max_context` 就是 `max_model_len`，但 runner 只在 `execute` 入口拒绝超限的步。准入在更上游：`KvContext::allocate` 对 `end > max_model_len` 的请求返回 `Unsatisfiable`（`with_max_context`），scheduler 只让这一个请求以 `Failed` 结束，引擎照常运行；HTTP 路径本来就在 `PromptStage` 里按 `max_model_len` 拒绝。

池之间共享设备的物理内存，所以各池的 cap 不是互相切分的份额：一个池归还的物理内存，另一个池下次映射就能用；设备已满时分配失败，由 scheduler 等待或抢占。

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

以下为目标错误分类；当前 API 使用 `KernelError`，执行后的错误由 Worker 的 wait 交付。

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
| Phase 0 | 固定 bring-up 契约 | `KvBinding`/`KvMeta` 增加 `Result` 路径；reserve rollback 已完成；继续收紧 layer/config 一致性检查 | 错误输入不 panic，reserve 失败无残留 allocation |
| Phase 1 | 真实数据路径已落地 | embedding、final norm、lm head、请求级 RNG、真实 logprobs；Frame 统一 staging 与同步完成保护 | token id 影响 logits，采样真实且请求 RNG 可重放；普通失败先 drain、设备完成未知时隔离资源 |
| Phase 2 | 收紧 cache ownership | 拆 `CacheStorage`/`CacheAccounting`；引入 `CachePlan`、`PoolId`、generation；移除 cache 的 `'static` lifetime 假设 | runner 可独立于 manager accounting 生命周期存在 |
| Phase 3 | 支持异构模型 | 多 pool、full-only、linear-only、mixed、多个 attention plan、显式 `ForwardMode` | 同一 runner 接口覆盖三类模型和多种 shape |
| Phase 4 | 异步与性能 | `execute -> StepHandle`；event reclaim；persistent buffers；sizing cache；copy stream；评估 CUDA Graph | staging/arena/page 只能在 completion 后复用，性能路径可观测 |

### 验收清单

- [ ] 删除或 drop scheduler 的局部引用不会让 runner 的 cache device pointer 失效。
- [x] 任意一个 pool reserve 失败都不会留下本次调用的部分 allocation。
- [ ] runner 不依赖 pool `Vec` 中“第一个 append/rolling pool”的位置。
- [ ] malformed step、page id、shape overflow 和 layout mismatch 都返回错误。
- [x] 输入 token id 实际参与 embedding，输出 token 来自真实 logits。
- [x] 当前 `execute` 同步完成，reclaim 只能在确认 completion 之后发生；异步句柄仍待实现。
- [x] 请求 seed / output_index 真正参与采样，返回原始 logits 的真实 logprobs。
- [x] Frame 统一保留 staging，提前失败先 drain；设备完成未知时不复用相关资源。
- [ ] full-only、linear-only、mixed full/linear 三种模型都通过同一个 runner facade。
- [ ] 不同 attention shape 可以使用不同 plan，不依赖 `debug_assert!` 暴露错误。
- [ ] CPU reference backend 覆盖 compiler、reserve rollback、真实 I/O 和结果选择。
- [ ] GPU backend 覆盖多 stream event 顺序、KV append 和 cache reclaim 生命周期。

## 参考源码与术语

### Velos 当前实现

- [`src/runner/mod.rs`](../src/runner/mod.rs)：`ModelRunner`、`StepBatch`、sizing/real forward 和当前同步语义。
- [`src/runner/kv_binding.rs`](../src/runner/kv_binding.rs)：layer 到 append/rolling pool 的 operand 绑定。
- [`src/runner/sampler.rs`](../src/runner/sampler.rs)：`Sampler`：final norm、`lm_head`、logits 转 F32 与逐行选 token（`GreedySampler`、`TemperedSampler`）、logprobs、独立 RNG 偏移，以及 `SamplingParams` 等采样接口类型。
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
