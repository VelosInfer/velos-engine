# VelosInfer 架构设计记录

> 自研 LLM 推理框架的组件划分与并行执行设计。本文件记录已达成一致的设计决策与边界,作为后续推进的锚点。

## 一、整体分层

![VelosInfer 整体架构](./architecture-overview.png) 参考

- **Serving 服务接入层**:Router、QoS、Auth、Tokenizer
- **Scheduler 调度层(纯运行期)**:对接tokenizer Request Queue Manager、Prefill/Decode Coordinator、Batch Scheduler(Continuous Batching)。只做决策,不碰切分
- **EngineController**:负责初始化流程，包括模型注册，config解析，线程拉起，驱动权重加载，deviceCtx stream生命周期管理等一些控制逻辑
- **Model Weight**:权重加载 / 量化 / LoRA;把权重准备成标准形态,供计算引擎按 rank 分片使用(含 LoRA 热切换等运行期职责)
- **Model Executor**:用来每个模型具体的layer和OP实现，提供计算逻辑，只关注本rank的计算逻辑，不处理并行切分，提供单卡原子计算能力，并交由parallel进行组装
- **parallel**:能感知到设备拓扑和并行计算方式，由本模块进行层与层、OP与OP之间的通信和计算的组装,pp并行由上层Secheduler 感知
- **KV Cache Pool**:KvBlock、Kv Prefix、Kv offload。贴着计算引擎用,显存向 HAL 借;被 Scheduler 的准入/抢占查询
- **Hardware Abstraction Layer (HAL) 硬件抽象层(只管单卡)**:Mem、kernel、stream、Graph、comm。完全不知道有几张卡,屏蔽 CUDA/ROCm/CANN/CPU 等后端

纵向组件:
- **Observability**:metrics / trace / logging,竖跨全栈横向监控

cadence(越靠运行期越"热"):Serving / Scheduler / 计算引擎每请求/每 step 动(热循环);EngineBuilder、Model Weight 的加载/分片在初始化期完成后基本静态(LoRA 切换等除外);HAL 每 step 执行但结构固定。


## 二、并行执行设计(核心)

### 2.1 三层抽象:Pipeline → Layer → OP

- **Pipeline** = compose(stages) + **Schedule**(职责不对称:比 Layer 多背一个流水调度,如 1F1B/interleaved,承接 PP 的时间维度编排)
- **Layer** = compose(ops) + 接缝定义(插入通信 OP)
- **OP** = 计算原子 | 通信原子

### 2.2 通信即 OP(comm-as-op)—— 性能命脉

把 `all-reduce / all-gather / reduce-scatter / all-to-all / send / recv` 降级为与 `gemm` 平级的 OP:
- 通信与计算在同一张图 → 可做 compute/comm overlap
- 能被 CUDA Graph 捕获、能与相邻算子融合

### 2.3 layer 自己实现编排,但从共享原语组装

**不建通用的多轴自动 reshard 引擎(过度设计,GSPMD/Alpa 深坑)。** 轴之间本就不完全正交,让每类 layer 自己实现所需的并行组合更务实、更 performant(Megatron/vLLM 路线)。但「自己实现」必须约束为:

- **纯 OP 共享**:`gemm / attention / expert_ffn` 一份,绝不为并行造变体
- **分片原语共享**:`split_qkv / all_to_all_dispatch / permute_tokens / reduce_scatter ...` 是公共库
- **layer 只负责把积木按自身结构拼起来 + hand-tune 通信位置**

重复被限制在「每类 layer 的编排配方」这一薄层。


### 2.5 各并行模式的归属与已知难点

- **TP**:Placement(权重按行/列切),comm = all-reduce / all-gather
- **SP**:与 TP 强耦合(共用 tp_group,沿 seq/hidden 交替切),comm = reduce-scatter / all-gather
- **EP**:结构性并行(gating→route→permute→all-to-all→expert→all-to-all→unpermute),切模式需重写
- **PP**:时间维度调度(最外层,切 stage),comm = send/recv,靠 Pipeline 的 Schedule 驱动

嵌套次序:**PP 最外 > (TP/SP/EP) 内 > DP 正交/最外**。已知难点:
- **EP + TP**:expert 权重二维分片,all-to-all 与 all-reduce 的插入顺序
- **PP + EP**:专家负载不均沿 stage 累积,会往上漏到 Scheduler(需给 Scheduler 一个只读拓扑视图)

## 三、选型立场

- 先走 **手写并行 layer + 共享原语库**,不上自动分片编译器;形态爆炸后再考虑
- 放弃「写一次跑任意并行」的理想:新组合 = 给受影响 layer 写新编排,反正也要 hand-tune 才有性能
- 守住:**算子/layer 单卡语义,并行「贴」上去;HAL 严格只管单卡;Scheduler 纯运行期**

