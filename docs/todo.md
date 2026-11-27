# 待办事项

2026-11-26 整理。每项写清位置、做法和验收，后面按顺序解决。`P1` 先做，`P2` 有空做，`P3` 看需要。

## 分层与命名

（已完成：runner 不再感知 `PrefillPlan`；eager 和 graph 共用 `ModelRunner::step`；`StepRows::layout`；删掉只有测试调用的 `sync`、`set_seed`，`add_post_hook` 只在 `test-stubs` 下可见。）

## ModelRunner 重构（一项项做，每项做之前先讨论方案和命名）

定位（已确认）：`ModelRunner` 和一个 rank 的设备 1:1，是控制面驱动的执行端、数据面的参与者。对外只有 init 和 `execute` 两个入口。它不管排批次、命令轮询和跨 rank 的结果一致（那是控制面，现在的 `TpRunner`、`Rendezvous`、`LeaderSource`），不关心自己是 TP 的哪一份或 PP 的哪一段，也不写具体模型的算子准备。通信分两种：控制面（各 rank 的 scheduler 同步，同进程通道）和数据面（模块内部的 collective，按轴分组）。

第一批（已决定，按顺序做）：

- [x] **R1 后处理和采样抽成独立的 `Sampler`**：final norm、`lm_head`、挑 token、logprobs、独立 RNG 偏移都放进 `Sampler`（`src/runner/sampler.rs`），runner 只持有一个 `Sampler` 并在每步后调 `sampler.sample(...)`。验收：`sampler.rs` 里不再出现 `ModelRunner`；model_runner、graph_decode、engine_core 通过，greedy 输出不变。
- [x] **R2 `KvBinding` 不让 engine 感知**：engine 的 `decode_graphs` 现在自己建一个临时 `KvBinding` 去 `reserve_padding`。改成 runner 在构造时自己预留 padding 页并持有那张表，engine 只说"要不要 graph"、"最多多大的 batch"。验收：`src/server/engine/` 里 grep 不到 `KvBinding`。
- [x] **R3 `Placement` 统一**：现在 `Placement { spec, tp_rank, ep_rank }` 在 `weights::components`，runner 另收一份 `spec`。把它挪到中立位置（`nn::parallel` 旁边），作为"本 rank 的执行策略"同时给权重加载、模型构建和 runner 用；`RunnerConfig` 里的 `spec` 并入它。后面加 PP 时在里面加 `pp_rank` 和本 stage 的层区间，加 CP 时加 `cp_rank`。验收：`RunnerConfig` 里不再有独立的 `spec`；全套测试通过。
- [x] **R4 `Groups` 拆轴**：数据面通信器按轴分组，`RunnerConfig.comm` 和 `Ctx.comm`（单个 TP 通信器）改成 `Groups`，每个有通信组的轴一个字段（现在只有 `tp`，EP、PP、CP 实现时再加）。模块各取所需的轴。验收：`Ctx` 里没有无轴名的 `comm`；tp=2 的测试通过。

之后（还没排期，做之前先讨论）：

- [ ] **R5 模型相关的算子准备移到模型实例**：`embed_input`、`check_tokens`、`kv_meta`、`bind_state`、`clear_fresh_state`、`StepMeta` 里的 GDN state slot 字段，都是具体模型（Qwen3.5 混合结构）的写法。runner 通过模型实例接口调用，自己不再调 `embedding`、`ForwardBatch`、`PrefillPlan`。要先定：`StepMeta` 的字段谁声明；接口放在 `ModelFamily::build_model` 返回的实例上还是 `Model` 上。
- [ ] **R6 收窄对外接口**：只留 `new` 和一个 `execute`（现在 inherent 和 trait 各一份，错误类型不同）；`arena_bytes`、`arena_pinned_bytes`、`graph_buffer_bytes` 合成一个返回结构体的报告方法。
- [ ] **R7 一次构造**：`ModelRunner::new` 之后 `arena` 还是 `Option`，要靠 `size_arena(&mut self)` 补；engine 还要另外调 `warm_graphs`。改成 `build` 一次返回可用的 runner（含 warm）。
- [ ] **R8 graph 抽成独立组件**：`src/runner/graph.rs`（约 500 行）含 slot、bucket、padding、录制和重放，只服务 decode。抽成 `GraphExecutor`（名字待定），runner 只选路径。要在 R1、R2、R7 之后做。
- [ ] **R9 批内排序移给 scheduler**：`execute` 里"短请求排前、长请求排后"是为了让 attention 后端切成两段连续 launch（见 `hopper_cut`），应由 scheduler 排批次时直接按这个顺序排。验收：`StepOutput` 顺序不再需要映射。
- [ ] **R10 `KvBinding` 的生命周期约定变成类型约束**：runner 持有指向 pool 保留区的 `'static` 视图，"runner 和 manager 一起重建"只写在文档里。想办法让重建 manager 必然重建 runner（比如 binding 带 pool 代次，`execute` 时校验）。
- [ ] **R11 PP 和 CP 的准备**：`KvBinding` 只绑本 stage 的层区间（现在遍历全部层）；首 stage 才有 embedding，末 stage 才有 head 和采样；`StepRows::build` 能取本 rank 的切片（CP）；`execute` 变成异步（PP 的 micro-batch 并行），要先定 scheduler 的路线：每个 rank 一个 scheduler 副本（stage 各自事件循环），还是单 scheduler 加一组 worker。

## 其他从这轮讨论里记下的

- [ ] **P3 attention 的 `LaunchInfo` 记录走了哪条路径**：后端对 `paged_prefill` 返回 `LaunchInfo::default()`，看不出这一步是只走 FA2，还是 FA2 加 Hopper 两次 launch。在 `LaunchInfo` 里写 `fa2`、`hopper` 或 `fa2+hopper`。位置：`velos-kernel/crates/backends/cuda/src/ops/attention.rs`。
- [ ] **P3 后端自己持有 attention scratch**：init 时按上界分配常驻的 int、float 和 pinned scratch，`prepare_paged_prefill`、`paged_prefill` 不再带 `PagedAttnWorkspace`，engine 的 `StablePlan` 缓冲和 `PrefillPlan` 的 workspace 都可以去掉。`paged_prefill_workspace_bound` 仍要保留，engine 做显存预算要用。要先验证 graph bucket 共用一份 scratch 是否可行（每次重放前都会重新 prepare），TP 下每个 rank 一份，aux stream 的 executor fork 要想清楚。
- [ ] **P3 下一步的 prepare 与上一步的 GPU 计算重叠**：调度只需要本步长度，scheduler 排完下一步 batch 后即可在 host 上 prepare。需要两份 workspace 轮换。先量 `prepare_paged_prefill` 在 TPOT 里占多少再决定做不做。


## 显存与采样

- [ ] **P2 graph padding 行占着一个不读写的 state slot**：`reserve_padding` 通过 `allocate_tokens_page` 在所有池各取一页，state 池的那个 slot 用不到（padding 行用 `PAD_STATE_SLOT`），而一个 GDN state slot 是全部线性注意力层的状态，不小。做法：`KvCacheManager` 增加"只在 append 池取页"的接口，`reserve_padding` 只占 append 池；`KvSizing::held` 相应改成分池，state 池不再多留一个。验收：`decode_graphs_leave_the_whole_cache_to_the_requests` 仍通过，state 池上限少 1。
- [ ] **P2 贪心采样再省显存**（需补 tie 测试并测 TPOT）
  - 现状：贪心走 `TopKTopPSamplingFromLogits`，要两个 `[rows, vocab]` F32 矩阵（现在已作为 tensor 精确计量）。默认 1024 行、词表 248320 时，采样尾部约 4.27 GiB。
  - 方案 1：改用 `TopKMaskLogits(k=1)` 加 `SamplingFromLogits`，只要一个矩阵，少一遍 softmax；这个矩阵还能和 `TemperedSampler` 的 `probs` 共用（同一条 stream 上先后使用）。估算 1024 行降到约 3.3 GiB（不共用）或 2.4 GiB（共用），256 行从 1.07 降到 0.83 或 0.59 GiB。代价：并列最大值的随机流会变。
  - 方案 2：写专用 argmax kernel，零 workspace，预计更快（未测）。
  - 方案 3：按行分块做 F32 转换和采样，让采样尾部显存和 `max_num_seqs` 解耦。只分块这两步，不分块 `lm_head` 的 GEMM，否则每块都要重读约 2 GB 权重。
  - 注：以上数字按 `velos_sampling_workspace_size` 的公式算，没有实测。
- [ ] **P3 final norm 只算采样行**：`src/runner/post_process.rs` 的 `ModelRunner::logits` 现在先对整个 `h`（`[tokens, hidden]`）做 final norm，再把采样行拷出来过 `lm_head`。改成先把采样行拷成 `[采样行数, hidden]`，再对这几行做 norm。RMSNorm 逐行独立，结果不变；长 prefill 时省掉对所有 token 的 norm 计算，也省掉一块 `[tokens, hidden]` 的临时缓冲。验收：greedy 输出不变（model_runner、graph_decode、engine_core 通过）；`arena_limits` 通过，合成的单条长 prefill 形状的 arena 峰值不增反降。
- [ ] **P3 核对各后端 `*_workspace_size` 对输入规模是否单调**（sizing 只量最大形状的前提）。已知 `sampling_softmax_bytes` 在 rows 大于 128 时变成 0，不单调，但被 radix 状态盖住，目前没有影响。

## 构建与工程

- [ ] **P1 FlashInfer 预编译 archive 过期会静默链接**：`velos-kernel/crates/backends/cuda/build.rs` 只检查 `libflashinfer_ffi.a` 和 stamp 是否存在，不比对源码哈希。这次 `VelosSamplingParams` 布局变了，其他机器和 CI 如果用旧 archive，会照常链接然后行为错误。做法：build.rs 比较 stamp 里的 `src=` 哈希和当前源码哈希，不一致就报错并提示 `scripts/build_flashinfer.sh sm90`。同时：其他 checkout 现在就要重跑这个脚本。
- [ ] **P2 `cargo test -p hal_api_cpu` 的 lib 测试编不过**：`Permute` 初始化缺 `token_mask` 字段（`velos-kernel/crates/backends/cpu/src/ops/moe.rs` 一带），和采样改动无关，之前就有。补上字段。

## 文档

- [ ] **P2** `docs/model-runner-design.md` 的「Bring-up 限制」里有过期描述："采样在 host 与设备间往返：temperature 为 0 时在 host 上取 argmax……"。现在采样全在设备上（greedy 是 top-k=1 抽样，其余是 softmax 加抽样 kernel）。顺带通读一遍那一节和 Phase 表。

## 较大的特性与遗留

- [ ] **P2 prefill 进 graph**（分段重放必须保留，这是它的目标）：engine 侧按 token 数分桶、用 padding 序列补齐，以及 attention plan 的 workspace 在录制和重放之间地址稳定。GDN 的 conv 和 scan 已经能用只由形状决定的上界 launch，kernel 层可重放。
- [ ] **P3 decode graph 支持 TP**：`graph_bucket` 目前要求 `tp <= 1`，TP 下 decode 走 eager。
- [ ] **P3 KV 池 `reclaim` 给预映射量留底**：别把 `kv_premap_fraction` 预映射的部分回收掉。
- [ ] **P3 清理**：独立 RNG（`rng: None` 的采样现在用固定种子 0 加 runner 持有的偏移，可以整体删掉，让每个采样都带请求 RNG），以及 scheduler 里未实现的 async 和 speculative 字段。
