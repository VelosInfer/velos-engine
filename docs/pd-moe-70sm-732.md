# H20 70 SM 上的 BF16 MoE Grouped GEMM 对照

2026-12-18，region-732。建议当前长 Prefill 保留 Velos CUTLASS。对照的是单层两个投影的耗时之和，不能直接当作整层 MoE 或服务 TTFT。未改变 Velos 的运行依赖。

## 实测

目标 SM 数均为 70。两次独立进程的各投影中位数相加后取两轮平均。单位 ms，最后一列为 cuBLASLt 耗时相对 Velos 的变化，正数表示更慢。token 数指路由前的整批输入。详见[逐投影数据](pd-moe-70sm-732.csv)。

| token | 合成路由 | Velos CUTLASS | cuBLASLt 13.4 | 耗时变化 |
|---:|---|---:|---:|---:|
| 1024 | 均匀 | 0.655 | 0.640 | −2.3% |
| 1024 | 热点 | 0.703 | 0.680 | −3.2% |
| 4096 | 均匀 | 1.840 | 2.424 | +31.7% |
| 4096 | 热点 | 1.867 | 2.450 | +31.3% |
| 6255 | 均匀 | 2.701 | 2.903 | +7.5% |
| 6255 | 热点 | 2.708 | 2.997 | +10.7% |
| 16384 | 均匀 | 6.739 | 7.421 | +10.1% |
| 16384 | 热点 | 6.768 | 7.699 | +13.8% |

## 方法和边界

- 单卡 H20，先切出 8 SM，在余下的 70 SM Green Context 中单流执行，无并发 Decode。沿用 Qwen3.5-35B-A3B 的 256 个专家，每 token 选 8 个不同专家。均匀组从 256 个专家中抽取，热点组每次提议有一半概率从前 32 个专家中抽取，每个 token 内去重重抽。同长度不同进程复用相同种子。两种路由均为合成，未采集线上专家分布。
- 对每个专家分别计算 Gate+Up（N=1024，K=2048）和 Down（N=2048，K=512），M 为该专家收到的行数。BF16 输入和输出，FP32 累加。随机输入，两个投影独立测量，不含路由、重排、激活、合并和服务端调度。
- Velos 直接调用上一轮的 velos_cutlass_moe_gemm，含其设备端参数准备。cuBLASLt 提前准备好各专家指针和矩阵尺寸数组，不计元数据构造。双方独立使用 32 MiB 工作区。每个形状从 cuBLASLt 返回的 7 或 8 个候选中按 3 组、每组 3 次的 CUDA Event 中位数选最快。正式计时预热 3 次，取 5 组、每组 9 次的中位数。未穷举全部算法。
- CSV 的 numbers、repeat 指定 cuBLASLt SM 目标 70。auto 为第三次独立进程，仍用 70 SM 硬分区，仅省去库的 SM 目标提示，结论同向。三轮共 48 组最终选中算法的 BF16 输出与 CUTLASS 逐元素一致，仅针对测试数据。picked_index 为启发式候选列表下标。
- 独立程序只链接 Python 环境已有的 cuBLASLt 13.4，系统 CUDA 目录的 13.1.1.3 未导出所需分组接口。NVIDIA 在 [CUDA 库发布说明](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/) 中记录了 Hopper 支持。远端目录 /root/autodl-tmp/velos-732/moe70 保存 compare.cpp、run、stats.py 和原始数据。

## 优化判断

[上一轮真实模型 Nsight 采样](pd-prefill-70sm-732.md)中，6255 token 的 40 层专家 Gate+Up 和 Down 分别为 72.469 和 36.341 ms，合计 108.810 ms，占内核时间的 32.3%。按实际路由行数计算有效 BF16 算力约 115.7 TFLOP/s。Velos 已按分区设置持久化调度的 SM 数。适合先采集每层专家行数直方图，用实际路由算出 16、32、64 行分块下的额外计算量，再在 70 SM 上比较分块和融合激活。融合要保留原 BF16 舍入位置并核对输出。

可对照支持 SM90 的 [DeepGEMM BF16 分组入口](https://github.com/deepseek-ai/DeepGEMM/blob/main/csrc/apis/gemm.hpp) 和 [cuDNN GroupedGemmSm90](https://docs.nvidia.com/cudnn/operations/Matmul/gemm_fusions/grouped_gemm)。前者要核对[连续布局的对齐要求](https://github.com/deepseek-ai/DeepGEMM)，后者使用动态调度。两者都需要计入路由布局变换和填充成本，本轮没有测这两个库。
