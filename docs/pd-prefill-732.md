# H20 上的分区 GEMM 和 GDN 卷积优化

2026-12-18，region-732。Velos Engine `5898226`，Kernel 基线 `d334518`。沿用[关闭 Prefix Cache 时的定位方法](pd-prefill-no-prefix.md)，本页所有比较都在新机完成。[逐轮数据](pd-prefill-732.csv)

## 常驻权重

直接从 `/autodl-fs/data/model/Qwen3.5-35B-A3B` 加载。单卡 BF16，TP=1、EP=1。首次从共享盘加载约 288 秒。常驻权重 slab 为 69,321,359,360 字节。独立的 `vllm-weightd` 发布 `/root/autodl-tmp/velos-732/weights/rank-tp0-ep0.json`。本次 PID 为 7343，后续以清单和进程实际状态为准。实验结束后保留权重进程。重启推理服务时复用这份清单，仅在实例重启或进程退出后需要重新加载。旧模型软链接未改动。

在本机工作目录复用最终版服务，执行以下命令。`serve` 绑定 `127.0.0.1:18481`，使用 `--weights-dir` 挂接权重。日志应出现 `source="attached"`。

```bash
cd /root/autodl-tmp/velos-732
bash serve final
```

## 改动

- 容器只暴露 `/dev/nvidia1`，CUDA 逻辑编号为 0。原先插件要求存在 `/dev/nvidia0`，导致 BackendUnavailable。`crates/backends/cuda/src/lib.rs` 识别任意编号的 GPU 节点，并继续要求 `nvidiactl`。基线也包含这个启动修复。
- `green.rs` 将驱动实际分配的 SM 数交给各 Green Context 的 `Cublas`。`ffi/cublas.rs` 在句柄首次创建时调用一次 `cublasSetSmCountTarget`。整卡维持默认。Prefill 和 Decode 均按所在分区设置，适用于 70/8 和 62/16。通过 cudarc 动态加载，无新增链接依赖。
- `csrc/gdn_aux.cu` 对卷积宽度 4 做编译期特化，去除循环内动态宽度判断，保留原来的累加顺序、初始状态、分块和写回逻辑。其他宽度继续用通用实现。

## BFCL 混跑

每轮 64 条 BFCL v4 Multi-Turn Base，共 362,531 个输入 token。种子 20261217，取原 200 条中的第 65–128 条。固定泊松到达计划，目标每秒 3 条，实测 3.39。每轮重启推理进程，预热 4 次，复用同一个权重进程。上下文和批次预算 16,384，最大并发序列 96，Prefix Cache 关闭。Prefill Eager，Decode Graph Auto，混跑 70/8 SM。温度 0，输出上限 128，遇 EOS 结束。

各轮独立计算分位数，再取各版本的算术平均，单位 ms。TTFT 从 HTTP 请求发送到首个非空 SSE 文本块。TPOT 按每条请求的 (E2E − TTFT) / (输出 token 数 − 1) 计算。

| 版本 | 轮数 | TTFT 均值 | TTFT P50 | TTFT P95 | TPOT P95 | E2E P95 |
|---|---:|---:|---:|---:|---:|---:|
| A 基线 | 3 | 1992.64 | 2080.96 | 3794.13 | 32.76 | 5218.19 |
| B 仅分区 GEMM | 2 | 1805.84 | 1884.75 | 3326.28 | 30.23 | 4827.10 |
| F 两项优化 | 3 | 1762.04 | 1802.53 | 3011.01 | 28.77 | 4493.85 |
| F 相对 A 降幅 | — | 11.57% | 13.38% | 20.64% | 12.19% | 13.88% |

主对照顺序为 A1、B1、B2、A2、F1、F2、A3、F3，字母对应表中三个版本。各轮输入哈希、提示长度与到达计划逐条核对。三轮对照的 TTFT P95 分别从 3866、3770、3746 ms 降至 3074、2980、2979 ms。回放仅覆盖一组固定到达序列，输出长度也有波动。单次时延降幅不宜外推到其他负载。

## 隔离 Prefill 和卷积

另用临时调度副本强制 Prefill 始终在 70 SM，串行回放同样的 64 条请求，每条仅输出 1 个 token，无后续 Decode。仓库没有保留强制路由。

| 指标 | A 基线 | B 仅分区 GEMM | F 两项优化 |
|---|---:|---:|---:|
| 平均 TTFT (ms) | 352.66 | 332.03 | 328.42 |
| TTFT P50 (ms) | 369.18 | 346.34 | 342.61 |
| TTFT P95 (ms) | 469.15 | 446.29 | 440.76 |

64 条的单 token 输出全部一致。最终版比基线平均减少 24.24 ms（6.9%），其中分区 GEMM 减少 20.63 ms，卷积再减少 3.61 ms。

整卡 CUDA Event 单独测量一次 BF16 卷积，8,192 通道，行步长 12,288，Q/K/V 分开写回，开启初始状态和 SiLU。新旧版本各两轮，每轮预热 30 次再测 5 组，每组 150 次（短输入 1,000 次），取组均值的中位数。

| token | 原始 (µs) | 特化 (µs) |
|---:|---:|---:|
| 1 | 3.37 | 2.82 |
| 512 | 29.49 | 17.85 |
| 6,255 | 367.13 | 228.78 |

四次微测的输出与卷积状态合并哈希一致。首轮组合构建曾链接旧卷积库，已排除 `c1/c2/conv70`。最终构建统一使用 `conv/` 下的三个归档，并通过 `nm` 核验宽度 4 的实例。

## 验证范围

- 设备节点 1 项、GEMM 4 项、Graph 4 项、GDN 辅助算子 18 项、GDN/MoE Graph 12 项通过。两分区 BF16 GEMM 相对独立 FP32 累加并转回 BF16 的参考值，最大绝对差 0.00391。分别验证了 70/8 和 62/16 SM。
- 混跑时 三轮配对中所有请求的首个非空文本块都一致，完整输出哈希分别有 10、6、10 条不同（每轮 64 条）。基线 A2、A3 相对 A1 也各有 3、2 条不同。首个文本块一致不能证明完整生成或 logits 一致。仍需结合[已知精度差异](pd-precision.md)单独核对。此次未进行 BFCL 正确率判分。
- 新机缺少原服务器的 CUDA 归档。推理副本使用项目脚本、FlashInfer 0.6.18 和本机已有的 CUTLASS 4.5 头文件构建 SM90 归档。仅启用单卡 BF16 所需的 CUDA、FlashInfer、Velos kernels 及 CUTLASS MoE。未验证默认全功能构建、DeepGEMM FP8 或多卡 NCCL。未修改仓库的 Cargo 配置。
- 远程工作目录 `/root/autodl-tmp/velos-732`。`bench.py`、`compare`、`results.py`、`bfcl.sha256`、`micro.cu` 和按轮保存的 JSONL 记录本次测试。`baseline`、`optimized`、`final` 分别是 A、B、F 二进制。`before70/after70/final70` 是串行对照，CSV 的内容差异列相对对应模式的第一轮基线。
