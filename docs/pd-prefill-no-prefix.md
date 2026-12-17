# 关闭 Prefix Cache 后的 Prefill 性能定位

2026-12-17 · 单卡 NVIDIA H20 · Qwen3.5-35B-A3B BF16 · [明细 CSV](pd-prefill-no-prefix.csv) · [开启缓存时的对照](pd-vllm-prefix-cache-16k.md)

**本轮首 token 长尾主要来自 70 SM 下的 Prefill 吞吐下降及随后的排队。** 同一条 6,255 token 输入，整卡 Velos 与 vLLM 的 TTFT 中位数相差 4 ms。限制到 70 SM 后，即使没有并发 Decode，Velos 的中位数也增加 49 ms。固定到达序列下，70 SM 无 Decode 已经复现了混跑时的大部分延迟。

## 固定到达序列

每组 64 条，362,531 个输入 token，均成功。延迟单位为 ms。正常生成最多 128 token，遇 EOS 早停。只生成 1 个 token 用于去掉后续 Decode。下表 Velos 均为原始算子，只有强制分区行改变了 Prefill 路由。

| 引擎与预算 | 输出上限 | TTFT 均值 | P50 | P95 | 平均排队 | 平均 Prefill 跨度 | 70 SM 步 / 总步 | 有效 Prefill token/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| vLLM Graph 16K | 1 | 815.4 | 801.3 | 1,897.1 | 10.4 | 634.7 | — | — |
| Velos 整卡 16K | 1 | 1,042.3 | 983.3 | 2,192.9 | 344.2 | 690.6 | 0 / 39 | 19,793 |
| Velos 强制 70 SM 16K | 1 | 1,892.3 | 2,045.0 | 3,500.2 | 865.1 | 1,019.7 | 32 / 32 | 17,428 |
| Velos 整卡 8K | 1 | 1,047.9 | 1,141.6 | 1,898.0 | 486.6 | 554.0 | 0 / 52 | 19,507 |
| vLLM Graph 16K | 128 | 1,212.4 | 1,118.7 | 2,430.4 | 43.6 | 894.7 | — | — |
| Velos PD 16K | 128 | 1,915.5 | 1,986.8 | 3,721.2 | 877.9 | 1,030.4 | 28 / 32 | 17,428 |
| Velos PD 8K | 128 | 2,091.5 | 2,295.2 | 3,944.7 | 1,364.4 | 720.1 | 46 / 50 | 16,715 |

以整卡单 token 组为参照，强制 70 SM 将平均 TTFT 拉长 850 ms。其中 521 ms 来自首次发射前等待，329 ms 来自 Prefill 跨度。输入到达速率约 19,183 token/s，介于整卡 19,793 和 70 SM 的 17,428 之间。70 SM 的处理速度跟不上这段到达流量，积压后合批变大，跨多个批次的请求数也从 9/64 增至 17/64。正常 PD 平均每步调度计算只有 0.16 ms，API 入口到分词就绪平均 6.06 ms。队列里等得久与调度函数执行慢是两件事。

正常混跑时，16K 降至 8K 使平均 Prefill 跨度从 1,030 降到 720 ms，平均排队却从 878 升到 1,364 ms，跨批请求从 17 增至 36。单 token 整卡组 8K 的 P95 有下降，混跑未复现，建议保留 16K。

对照中 vLLM 的首 token 更快。正常混跑的 TPOT P95 和 E2E P95 分别为 vLLM 347.44 ms、15.62 s，Velos PD 33.93 ms、5.06 s。对话完成时间与首 token 延迟的排序不同。

## 单请求对照

串行请求，每个长度固定一条 BFCL 输入，每轮四个长度，先预热两轮。随后每个长度独立重复 8 次，输出上限 1。表内为 TTFT 中位数，单位 ms。

| 输入 token | vLLM Graph | Velos 整卡 78 SM | Velos 强制 70 SM | 强制 70 SM 且设置 cuBLAS 目标 |
|---:|---:|---:|---:|---:|
| 3409 | 203.99 | 182.39 | 219.03 | 200.48 |
| 4959 | 259.55 | 259.86 | 306.05 | 285.58 |
| 6255 | 325.98 | 329.92 | 379.36 | 362.59 |
| 7835 | 404.62 | 415.15 | 477.05 | 455.73 |

## GPU 时间落在哪里

独立采集 4 次相同的 6,255 token 请求，含采集窗口内首条。Nsight Systems 记录 CUDA kernel，每列是按请求平均的 kernel 时长之和，单位 ms。下列分组只列部分算子。融合、访存和并发边界不同，跨引擎分组只能用于定位方向。

| Kernel 分组 | vLLM | Velos 整卡 | 强制 70 SM | 强制 70 SM 且设置目标 |
|---|---:|---:|---:|---:|
| 全部 kernel | 308.63 | 319.53 | 368.94 | 352.10 |
| 稠密 GEMM（`nvjet*`） | 129.11 | 128.98 | 160.92 | 143.86 |
| Velos MoE 分组 GEMM | — | 96.96 | 107.95 | 107.98 |
| GDN 卷积 | 2.37 | 11.00 | 12.19 | 12.22 |
| GDN 递推及预处理 | 19.99 | 31.32 | 32.86 | 32.84 |
| 全注意力主 kernel | 23.08 | 25.70 | 27.85 | 27.99 |

1. 整卡到 70 SM 的 kernel 增量为 49.41 ms，其中稠密 GEMM 增加 31.94 ms，约占 65%。同一组每请求 120 次的 `128x216` GEMM 仍发射 `2×39` 个线程块，合计耗时从 41.25 增至 57.49 ms。
2. 临时构建调用 `cublasSetSmCountTarget(handle, 70)`，用 getter 确认设置成功。该组变成 `128x248`、`2×35` 个线程块，耗时 47.27 ms。全部稠密 GEMM 减少 17.06 ms，全部 kernel 减少 16.84 ms。算法和网格同时改变，不能单独归因于尾波。单 token 泊松回放的有效 Prefill 从 17,428 增至 18,062 token/s，TTFT P95 从 3,500 降至 2,933 ms。
3. 整卡上两端稠密 GEMM 基本持平。Velos 的 `causal_conv1d_kernel` 及 `gdn_chunk_prep_kernel`、`gdn_scan_sm90_kernel` 合计比 vLLM 的 `gdn_prefill_conv_kernel` 和 `delta_rule` 系列多约 20 ms。不同 MoE 实现等抵消了一部分差值。后续可分别测 `gdn_aux.cu`、`gated_delta_chunk.cu` 和 `gated_delta_scan_sm90.cu`。

## 正常 PD 的独立复测

强制分区的初筛版为全部 cuBLAS 句柄设置目标，仅测试单 token。下表改用同一份临时二进制，恢复自动分区，每轮重启，先用 6,255 token 预热 4 次。依次跑原始、提示、提示、原始。只有提示组给 `green.rs` 中 `units == 70` 的分区句柄设置 SM 目标，整卡和 Decode 保持默认。每组均生成最多 128 token。单位为 ms。

| 顺序 | 输出 token | 70 SM 步 / 总步 | 有效 Prefill token/s | 平均排队 | TTFT P50 | TTFT P95 | TPOT P95 | E2E P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 原始 | 3566 | 29 / 32 | 17,152 | 923.93 | 2,059.26 | 3,746.58 | 32.94 | 5,122.05 |
| 2 提示 | 3540 | 27 / 31 | 17,726 | 782.43 | 1,866.70 | 3,257.45 | 32.96 | 4,839.23 |
| 3 提示 | 3573 | 27 / 31 | 17,686 | 761.35 | 1,890.60 | 3,377.23 | 33.91 | 5,207.10 |
| 4 原始 | 3552 | 28 / 32 | 17,144 | 948.68 | 2,076.23 | 3,817.82 | 32.65 | 5,182.92 |

两轮分别计算 P95 后取算术平均，TTFT P95 从 3.782 s 降到 3.317 s（−12.3%），平均排队从 936 降至 772 ms，有效 Prefill 从 17,148 升至 17,706 token/s（+3.3%）。TPOT P95 在 32.65–33.91 ms 之间，E2E P95 未稳定改善。优先验证分区级 cuBLAS 提示，保留整卡与 Decode 现有策略。提示后吞吐仍低于本次输入速率，排队仍然存在。

## 复现与边界

- Velos Engine `9a21008`，Kernel `d334518`，vLLM 0.35.0，驱动 595.71.05。TP=1，最大序列 96，上下文 16,384。两端都指定 `--no-enable-prefix-caching`。Velos 使用 `--mode graph --pd`，Prefill Eager，Decode Graph Auto，混跑 70/8 SM。默认预算 16,384，8K 组另设 `--max-num-batched-tokens 8192`。vLLM 指定 `--enable-chunked-prefill --max-num-batched-tokens 16384 --language-model-only` 和 `FULL_AND_PIECEWISE`。
- 沿用 BFCL v4 Multi-Turn Base，种子 20261217。抽取原 200 条中的第 65–128 条，复用目标 3 请求/s 的指数间隔，首末发送相距 18.57 s，实测 3.39 请求/s。输入速率按首条之后 63 条的 token 总数除以该间隔。温度 0，种子 42，关闭思考。按请求 ID、轮次、到达计划和 token 数核对。vLLM 将工具放在 `chat_template_kwargs.tools`，沿用上轮核对过的输入。Velos 实算分块逐请求加总与提示长度一致，vLLM 指标核对输入总量、零前缀命中和零抢占。
- 客户端按首个非空 SSE 文本块统计 TTFT。TPOT 为每条请求的 (E2E − TTFT) / (输出 token 数 − 1)。Velos 排队从分词就绪到首次 Prefill 发射，跨度从首次发射到最后一块完成。有效 Prefill 速率按总输入除以各 Prefill 步执行时长之和，含派发与并发影响，排除空闲时间。vLLM 取 `request_queue_time_seconds` 与 `request_prefill_time_seconds` 增量，计时边界不同。正常生成组有 274 ms 平均 TTFT 未计入这两项，跨引擎优先比较客户端结果。
- 每组只回放一个固定序列。强制 70 SM 原始组最大客户端迟发 40.74 ms，其余组见 CSV。不同批次下的输出内容和长度存在差异，详见[已有精度记录](pd-precision.md)。本轮只验证性能，未验证数值一致性，未改仓库推理代码。分区提示仍需精度及多负载验证。
- 远程实验目录 `/root/autodl-tmp/velos-agent.A6a9S0/16k.sfAJ5B/prefill.jzKcBL`。`dataset.py`、`bench.py`、`measure.py` 生成和回放输入，`instrument.py` 为源码副本加计时及强制分区开关。`pdserve.sh`、`vllm.sh` 为启动参数，`tune/initial-kernel` 保留初筛实现，`scope.py`、`pairs.sh` 为分区复测。目录内运行 `python3 report.py` 汇总 CSV，`python3 kern.py graph pd split tuned` 核对 CUDA 分组。CSV 的 `graph/pd/split/tuned/eight` 分别对应 vLLM、默认 PD、强制 70、强制 70 加提示、8K PD。`short/normal` 对应 1/128 输出上限，`ctrl/hint` 对应独立复测。

