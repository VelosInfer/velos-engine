# Velos 卡内 PD 精度定位

2026-12-17，单卡 H20，BF16 Qwen3.5-35B-A3B，engine 2defef2，kernel d334518，cuBLAS 13.1.1.3。原始用例见 original.log。诊断实验使用独立副本。原始日志、张量和脚本保存在 H20 测试机的 `/root/autodl-tmp/velos-pd.v78Mx4/precision.4O0f2i/`。下列层编号从 0 开始，解码步数从 1 开始，首个生成 token 在预填充阶段产生。

## 复现条件

单卡 TP=1，贪心解码，关闭前缀缓存。64 条 4 token 提示分别生成 16 token，同时提交一条 768 token 长提示，生成 8 token。并发上限 65，单步 token 预算 256，上下文上限 1024。基线先完成短请求，再运行长请求。比较同一请求的 token ID。

## 结论与证据

真实模型的 64 条解码与长提示词并发时，长请求加入解码导致矩阵行数由 64 变成 65。默认 cuBLAS 在投影矩阵乘法选用不同的 Split-K 内核。输入和权重相同，浮点计算及 BF16 舍入结果随矩阵形状变化。这个差异足以改变贪心采样结果，复现无需 PD 或 KV 缓存。

1. trace1.log 用同步完成的配对批次固定前三步解码为 64 行。长请求只生成 1 个或生成 8 个 token，第四步均使用整卡，前者保持 64 行，后者 65 行。比较同一提示词 The capital of China 的第二行。前三步整行词表分数逐位相同。
2. 第四步第 0 层，GDN 门控归一化后的 4096 个 BF16 输入相同，输出投影 2048 个值里 5 个相差一个可表示刻度。最大绝对差约 1.91e-6。第 0、1 层差异被残差舍入消除。第 2 层同类投影出现 7 个差值，残差后保留 3 个，第 15 层 MoE 首次更换一个入选专家。完整对比见 trace1.diff。
3. 第 7 步解码决定第 8 个生成 token。“对” (95895) 的原始分数从 17.125 变成 16.625，“正确” (97901) 两组都是 17.0。贪心选择因此翻转。8 条受影响请求为相同提示词的 8 个副本。
4. isolated.py 只读取一行门控输出和原始权重，通过 cuBLAS 直接计算，重复同一行 64 或 65 次。每个形状各自精确复现引擎的 2048 个值。single.sqlite 的时间线显示 64 行使用 nvjet_sm90_tst_80x64_64x11_2x1_v_bz_splitK_TNN，65 行使用 nvjet_sm90_tst_64x72_64x12_2x1_v_bz_splitK_TNT，均跟随 splitKreduce_kernel。single.log 保留了两者与 FP64 参考值的比较。不应将任一批量认作数学真值。
5. 受控实验中，只把 65 行且 K=4096、N=2048 的稠密投影拆为 64+1 行，原 64 条请求输出均恢复一致，目标行所有采集点逐位一致，详见 out.diff。只处理其他形状仍有相同差异，见 other.diff。禁用低精度归约也未消除差异，见 nored.diff。单算子不指定额外工作区时两个形状一致，但均与默认计算结果有差异，未作为修复。

## 异步复核

async-results.txt 记录原始异步调度下各次实际发生的批量和不同请求编号。async 源码仅增加两个可选的投影拆分开关。base 不拆分，gdn 只拆线性注意力输出投影，attn 只拆全注意力输出投影，both 两者都拆。基线在 64 并发、动态切换的 Eager 场景均复现 8 个差异。gdn 和 both 在两条用例的 Eager 和 Graph 本轮对照均无差异。attn 单独处理时有一组 Graph 输出改变。异步结果受加入步次影响，不能将本次对照当成所有批量的保证。

原始位置为 velos-engine/src/nn/blocks/linear_attention.rs 第 519 行、atten_module.rs 第 241 行、blocks/mod.rs 第 272 行和 velos-kernel/crates/backends/cuda/src/ffi/cublas.rs 第 264 至 283 行。建议先明确是否要求跨批量逐 token 一致。若需要，可对这些投影试验稳定的矩阵分块或固定归约策略，并覆盖更多批量、真实请求与吞吐回归。64+1 仅用于验证，未写入工作仓库。

## 查看结果

在上述诊断目录运行 python3 analyze.py trace1 可重算差异，python3 summary.py 可重建批量表。独立复现无需权重进程，在空闲 H20 上运行以下命令即可。

```bash
cd /root/autodl-tmp/velos-pd.v78Mx4/precision.4O0f2i
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
/root/miniconda3/bin/python3 isolated.py
```
