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
- [x] **P2 贪心采样再省显存**：走了方案 2。`SamplingOps::argmax`（CUDA 是 `velos_argmax`，一个 block 一行）直接读 `lm_head` 输出的 bf16 logits，取最大值的最低下标。全是贪心行的 step 不再做 F32 拷贝，也没有 `[rows, vocab]` 矩阵和 kernel workspace。方案 3（给 tempered 行分块）没做。
  - 并列最大值现在取最低下标，不再随机。旧实现的随机流依赖行号：两个相同的贪心请求放进同一个 batch，输出会不同。真实解码里并列不少见，5 个 prompt 里有 3 个在 256 个 token 内碰到。
  - 测试：`velos-kernel/tests/argmax.rs`（CPU 与 CUDA 逐位一致，含并列、`indices`、NaN、−inf 和 +inf 行、248320 宽的词表）；`sampler.rs` 里的 `greedy_resolves_ties_to_the_lowest_id` 和 `greedy_draws_hold_no_matrices`。
  - TPOT（graph 模式，并发 1 / 64 / 128）：4.82 → 4.74、20.86 → 19.86、30.42 → 29.49 ms。
- [ ] **P3 final norm 只算采样行**：`src/runner/post_process.rs` 的 `ModelRunner::logits` 现在先对整个 `h`（`[tokens, hidden]`）做 final norm，再把采样行拷出来过 `lm_head`。改成先把采样行拷成 `[采样行数, hidden]`，再对这几行做 norm。RMSNorm 逐行独立，结果不变；长 prefill 时省掉对所有 token 的 norm 计算，也省掉一块 `[tokens, hidden]` 的临时缓冲。验收：greedy 输出不变（model_runner、graph_decode、engine_core 通过）；`arena_limits` 通过，合成的单条长 prefill 形状的 arena 峰值不增反降。
- [ ] **P3 核对各后端 `*_workspace_size` 对输入规模是否单调**（sizing 只量最大形状的前提）。已知 `sampling_softmax_bytes` 在 rows 大于 128 时变成 0，不单调，但被 radix 状态盖住，目前没有影响。

## decode 延迟（对照 vLLM，Qwen3.5-35B-A3B，H20，graph 模式，每请求 TPOT）

2026-11-28 的测量（128 token、不同 prompt，`--prefix-state-interval 1056`）：并发 1/2/4 比 vLLM 慢约 6% 到 8%，8 慢 4%，16 到 32 慢约 7%，48 到 128 慢 2% 到 3%；并发 3、5 到 7、12 反而快（padding 行不进 MoE 路由）。

- [x] **graph bucket 加密**：2 的幂改成"到 8 为 2 的幂，之后 8 一档到 64，16 一档到 128，32 一档到 256"，并发 48、96 少补行（48：18.2 → 17.1 ms，96：26.3 → 23.3 ms）。graph buffer 530 MiB（原 234 MiB）。
- [x] **`cache_computed` 跨过整段才发布**，并加 `--prefix-state-interval`（默认不变，每 16 token 一次 GDN 状态快照）。decode 时每个请求每 16 个 token 拷一次整页状态（61 MiB，host 约 0.28 ms，且在 GPU 空闲时同步等拷贝），并发 128 时均摊每步 2.3 ms。设成 1056（vLLM 对这个模型的块大小）后并发 64/128 从 20.0/29.3 降到 19.3/27.3 ms。默认值要不要改，是个产品取舍：后面请求能从哪些位置接着算会变粗。
- [x] **PDL（`VELOS_PDL=1`，默认关）**：我们自己的 decode kernel 开头加 `pdl_wait()`（`griddepcontrol.wait`，普通启动时是空操作，`velos-kernel/.../common.cuh`），graph 捕获结束后把"kernel → 这些 kernel"的边改成 programmatic 边（`graph.rs` 的 `pdl` 模块），这些 kernel 在 wait 之后再 `launch_dependents`，让后面的 kernel 提前启动。并发 1/2/4/8 的 TPOT：4.73/5.44/6.48/8.20 → 4.40/5.10/6.13/7.91 ms（约 −7%、−6%、−5%、−4%），并发 ≥ 16 约 −2%；5 个 prompt 的输出不变。目的地含 FlashInfer 的 `RMSNormKernel`（它自己就会 wait）时并发 1/2 为 4.36/5.06。
- [ ] **P2 PDL 扩到别的 kernel**：约 600 条边还是普通边，目的地是 cuBLAS 的 `nvjet_*`、FlashInfer 的 attention 和 rope、CUTLASS 的 grouped GEMM。只有确认它们开头会 wait 才能转（FlashInfer 的 norm 会，rope 的 `HeadParallelism` 和 attention 没有；cuBLAS 的 nvjet 我没能在库里查到）。每条转换的边约省 0.3 µs，估计再省 2% 到 4%。默认打开前还需要并发 > 1 的输出一致性测试跑久一点。
- [ ] **P2 step 间 host 空闲**：并发 1 约 0.2 ms（`cuGraphLaunch` 约 0.13 ms 加 H2D），并发 64 约 1.1 ms，128 约 2.5 ms，主要是调度、`run_batch`、`cache_computed` 和 publish，全在 GPU 空闲时串行做。做法见 `docs/scheduler-design.md` 的 async 一节：下一步的 token 直接从设备上的采样结果读，host 晚一步拿结果。
- [ ] **P2 `KvCachePool::preserve` 的状态快照拷贝**：每个 slice 一个 `copy_d2d`（约 60 个），再 `synchronize`，host 约 0.28 ms。可以合成一个批量拷贝 kernel，或者去掉同步（同一条 stream，但 `reclaim` 前要先排空）。
- [ ] **P2 `causal_conv1d` 的 decode 版**：现在 decode 也走 prefill 的分块 kernel，并发 64 时 17.6 µs（vLLM 的 `_causal_conv1d_update` 6 µs），30 层共多约 0.35 ms；每线程 8 个通道、向量化读写应能追平。
- [ ] **P2 MoE 胶水**：并发 1 到 4 的 permute、args、unpermute 比 vLLM 的 `fused_moe` 多约 8 µs 每层；并发 ≥ 8 时 slot 超过 32，走多 kernel 的 permute + gather，并发 32 时比 vLLM 多约 0.38 ms。做法：decode 专用 op（每个 (token, 专家) 一个 m=1 的 group，A 直接按 token 取，不排序不 gather）。
- [ ] **P3 `gated_delta_decode_kernel`** 并发 ≥ 32 时比 vLLM 的 `fused_recurrent_gated_delta_rule_packed_decode` 慢 10% 到 16%（并发 32 多约 0.2 ms）。
- [ ] **P3 小 kernel 融合**：residual add + RMSNorm、`l2_norm` ×2 + `rms_norm_gated`、full attention 的 q/k norm + rope + gate，每层各省一两个 kernel（并发 1 合计约 0.2 ms）。

## 性能优化方向汇总（对照 vLLM，2026-11-28 讨论）

**上限**：按每步读的权重字节算（bf16，专家按均匀路由，H20 实测约 3.67 TB/s），并发 1/2/4/8/16/32 的带宽下限约 1.6/2.2/3.3/5.3/8.6/13.3 ms，vLLM 分别是 4.38/5.02/6.10/7.88/10.35/13.74 ms。比 vLLM 快 30% 在并发 1 到 4 理论上可行（需要达到下限的 53% 到 77%），并发 8 要 95%，并发 16 以上做不到。所以并发 ≥ 16 要么改精度/用更多卡，要么只能追平。

近期，有数据支撑，按收益排：
- [ ] **专家 GEMM 调到接近带宽下限**：并发 1 时 gate_up 16.8 µs（只算带宽约 9 µs）、down 12.5 µs（约 4.6 µs），粗估每层省约 10 µs，合计约 0.4 ms。
- [ ] **MoE decode 专用 op**（见上面"MoE 胶水"）：并发 1 到 4 约 0.16 ms，并发 32 约 0.38 ms。要动 hal_api。token 数很小时每个 (token, 专家) 一个 m=1 的 group，A 直接按 token 取，不排序不 gather；重复专家会多读权重，阈值要实测。
- [ ] **异步调度**（见"step 间 host 空闲"）：并发 1 约 0.2 ms，并发 128 约 2.5 ms。
- [ ] **GDN decode 的 conv 和递推 kernel、小 kernel 融合**（见上）。
- [ ] **PDL 扩到别的 kernel，并把并发 > 1 的输出一致性测试跑久后再考虑默认打开**（见上）。
- [ ] **状态快照拷贝走单独的 copy stream**：现在每个 slice 一个 `copy_d2d` 加同步，且在 GPU 空闲时做；默认每 16 token 一次，并发 128 均摊约 2.3 ms/步。改成 copy stream 加事件依赖，`reclaim` 前先排空。

探索性，收益未知：
- [ ] **旁路 stream 预取权重到 L2**：并发 1 时一层约 100 µs、带宽下限约 33 µs，显存带宽大半时间闲着。小 kernel 阶段预取下一层的 `in_proj`/`out_proj`，或 GEMM1 执行时预取 GEMM2 的专家权重（8 个约 17 MB）。H20 的 L2 约 60 MB，预取的数据可能在用到之前被挤掉。粗估并发 1 可省 0% 到 9%。
- [ ] **大 batch 拆两个 micro-batch 交错执行**（并发 ≥ 32），让延迟型小 kernel 和带宽型 GEMM 重叠。
- [ ] **更多 stream 拆现有分支基本没用**：并发 1 的单层关键路径是串行的，能并行的（`in_proj_ba`、shared expert）已经在 aux stream 上；两个 `l2_norm` 并行只省约 1.4 µs/层，不如融成一个 kernel。
- [ ] **整条链路写 megakernel**：PDL 已经拿到 3% 到 7%；公开的对比（Llama-1B）里 CUDA graph 加 PDL 与 megakernel 只差 0.7% 到 4.6%，MoE 加 GDN 的混合结构更难，先不做。
- [ ] **专家权重 FP8/INT4**：并发 ≥ 8 唯一能大幅提速的办法（字节减半，并发 16 的下限约 8.6 → 4.8 ms），但会改精度，vLLM 也能跑 FP8，公平对比要 FP8 对 FP8。本地只有 bf16 检查点；DeepGEMM 的 contiguous 形态按 128 行对齐，decode 每专家只有 1 行，要先看 masked 形态的开销。
- [ ] **多卡 TP/EP**：每卡字节按卡数下降，但 vLLM 也能做；`graph_bucket` 目前要求 `tp <= 1`（见"较大的特性与遗留"）。
- [ ] **投机解码（MTP）暂缓**：检查点带 1 层 MTP（`mtp.*` 785 个张量），vLLM 0.27 支持 `qwen3_5_mtp`；scheduler 里有 `max_draft_tokens` 的占位，未实现。

体现框架优势的系统级方向（不靠纯 decode TPOT）：
- [ ] **端到端短请求（含 TTFT）**：短 prompt 的 TTFT velos 11 到 12 ms，vLLM 47 到 128 ms（取决于 `--max-num-seqs`）。`bench/vllm-moe-tuning.md` 第 6 节旧数据里含 TTFT 的 tokens/s 并发 4 为 +29%、并发 8 为 +44%（旧代码、相同 prompt，只能当线索）。要写一个开环压测：prompt 30 到 2000 token、输出 16 到 256 token、泊松到达，报 p50/p99 延迟和 goodput。
- [ ] **前缀复用对比**：vLLM 0.27 对这个混合模型默认不开前缀缓存（它自己的配置里 `enable_prefix_caching=False`）。可以用 `--enable-prefix-caching --mamba-cache-mode all|align`、`--mamba-block-size`、`--prefix-match-unit` 打开；按代码，attention 块至少约 1056 token（要让 attention 页不小于状态页），状态存储间隔的下限大概也是这个值（只读了代码，没测）。基准分三组：velos、vLLM 默认、vLLM 开缓存，共享前缀 300 到 4000 token，比 TTFT。
- [ ] **秒级重启**：weightd 常驻权重，引擎重启到可服务 2 到 4 秒，vLLM 带编译缓存要 50 到 80 秒。写一个"杀引擎到首 token"的计时脚本。
- [ ] **非 2 的幂并发**：padding 行不进 MoE 路由，并发 3、5、6、7、12 比 vLLM 快 1% 到 13%，当补充材料。

做对比时要注意：
- vLLM 同一配置不同次启动有约 6% 的波动（一次 4.13 ms，其余 4.38 到 4.40 ms），要用 `--max-num-seqs 128` 加调优过的 MoE config，并说明是哪一档。
- 并发测试用不同的 prompt；相同 prompt 激活的专家少，数字偏乐观。
- 测试脚本现在只在 `/tmp/velos_scripts/`（`conc2.py` 等），会丢，值得挪进 `bench/`。
- 这台机器的 GPU 会被别的任务占满，我们的后台进程（包括 vLLM 对比进程）也被外部清掉过几次；对比用的 vLLM 最好在自己的终端或 tmux 里起。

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
