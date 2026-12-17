# H20 单卡 BFCL Agent 泊松回放 · vLLM Graph 与 Velos PD

2026-12-17。两套服务在同一块 H20 上先后运行，每套 200 条正式请求，400 条均成功。对比关注首次响应、流式生成和拿到完整回复的时间。之前的 [Velos 16K 预算与 PD 开关实验](pd-agent-poisson-16k.md) 单独保留，本表使用本轮重新测出的两组 HTTP 数据。

## 怎么读这次结果

- 目标 3 请求/秒时，vLLM 的首 token P95 快 1.29 秒。Velos PD 的端到端 P95 缩短 9.44 秒，输出吞吐低约 2%。需要完整工具参数才可继续的场景，端到端耗时更有参考价值。
- 目标 6 请求/秒时，Velos PD 的端到端 P95 缩短 6.56 秒，vLLM 的完成速率和输出吞吐更高。两者完成速率都低于实测到达率，存在排队。该档不能代表长期可持续吞吐。

## HTTP 实测

延迟列均为 P50 / P95。TTFT 和端到端用秒，TPOT 用毫秒。表中请求/s 为目标到达率，完成/s 为包含排空时间的完成速率。

| 请求/s | 引擎 | 成功数 | TTFT (s) | TPOT (ms) | 端到端 (s) | 完成/s | 输出 token/s |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1.5 | vLLM Graph | 64 | 0.36 / 0.72 | 13.54 / 69.14 | 0.97 / 2.52 | 1.74 | 83.59 |
| 1.5 | Velos PD | 64 | 0.41 / 0.99 | 12.67 / 18.95 | 0.94 / 2.19 | 1.74 | 84.15 |
| 3 | vLLM Graph | 64 | 0.87 / 2.07 | 90.27 / 241.74 | 4.91 / 14.60 | 2.89 | 156.18 |
| 3 | Velos PD | 64 | 2.05 / 3.36 | 26.33 / 31.51 | 3.41 / 5.16 | 2.72 | 153.08 |
| 6 | vLLM Graph | 72 | 4.84 / 7.45 | 201.77 / 743.06 | 14.13 / 19.23 | 3.38 | 167.98 |
| 6 | Velos PD | 72 | 6.80 / 11.26 | 24.51 / 28.32 | 7.54 / 12.68 | 2.97 | 140.55 |

下表为 Velos PD 相对 vLLM 的变化，按未四舍五入的指标计算。延迟负值表示更快，吞吐正值表示更高。末列是同档配对请求中输出文本哈希、输出长度不同的条数。

| 请求/s | TTFT P95 | TPOT P95 | 端到端 P95 | 完成/s | 输出 token/s | 文本 / 长度不同 |
|---:|---:|---:|---:|---:|---:|---:|
| 1.5 | +36.8% | -72.6% | -13.1% | -0.1% | +0.7% | 8 / 6 |
| 3 | +62.2% | -87.0% | -64.7% | -5.9% | -2.0% | 18 / 16 |
| 6 | +51.0% | -96.2% | -34.1% | -12.1% | -16.3% | 12 / 11 |

## 到达、流式间隔与显存

| 请求/s | 引擎 | 实测到达/s | 平均输出 token | SSE 间隔 P95 (ms) | 峰值在途 | 显存峰值 (MiB) | 最大提交延误 (ms) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1.5 | vLLM Graph | 1.73 | 48.02 | 82.39 | 8 | 88,297 | 3.32 |
| 1.5 | Velos PD | 1.73 | 48.38 | 23.38 | 6 | 75,401 | 2.73 |
| 3 | vLLM Graph | 3.39 | 54.02 | 529.05 | 34 | 88,297 | 1.90 |
| 3 | Velos PD | 3.39 | 56.27 | 33.64 | 18 | 75,401 | 1.91 |
| 6 | vLLM Graph | 6.08 | 49.71 | 759.29 | 71 | 88,297 | 16.17 |
| 6 | Velos PD | 6.08 | 47.31 | 28.98 | 42 | 75,401 | 1.92 |

## 对齐与测量

- 单卡 NVIDIA H20（97,871 MiB），驱动 595.71.05，本地 Qwen3.5-35B-A3B BF16，TP=1。上下文 16,384，最多 96 条活跃序列，开启分块预填充，每步预算 16,384，显存利用率参数 0.9，关闭前缀缓存。Velos 的 P、D 分别有各自预算，vLLM 采用统一调度。显存按 500 ms 采样，包含预留空间，不能直接换算成 KV 使用量。
- [BFCL v4 Multi-Turn Base](https://github.com/ShishirPatil/gorilla/blob/main/berkeley-function-call-leaderboard/bfcl_eval/data/BFCL_v4_multi_turn_base.json) 的 200 个场景各抽一轮，携带工具定义、用户历史和此前参考调用，不执行工具。按 1.5、3、6 分别抽取 64、64、72 条，输入 3,409 到 7,835 token。种子 20261217，首条在 0 秒发送，其后独立采样均值 1/目标速率的指数间隔。开环回放，实测到达率用 (N−1) 除以首尾发送时间差。
- vLLM 先测，释放显存后再加载 Velos。每套服务按 3、6、1.5 的顺序连续回放，每档前并发预热 5 条，前一档排空后再开始下一档。启动、录图、预热均不计时。vLLM 另做了接口兼容性预检。两端使用相同的回环地址、流式 `/v1/chat/completions` 客户端，温度 0，种子 42，关闭思考，遇 EOS 停止，最多输出 128 token。
- Velos 接收顶层 `tools`。vLLM 对原始请求的默认自动工具选择返回 400，指定 `tool_choice=none` 时首个样本输入从 6,255 变为 4,281 token。正式测试把工具原样放入 `chat_template_kwargs.tools`，两边均按非空正文统计，不启用工具调用解析。逐条校对场景、轮次、计划到达时间及 HTTP 用量。另用 Velos 原生模板与 tokenizer 对照 vLLM `/tokenize`，200 条输入 token ID 序列全部相同。
- TTFT 计到首个非空正文，端到端计到流结束。TPOT 为每请求的（端到端 − TTFT）除以（输出 token 数 − 1），排除输出少于 2 token 的请求。SSE 间隔按相邻非空正文块的间隔汇总，内容块和 token 未必一一对应。吞吐分母为首次发出至最后结束的时间。
- 每档一次配对回放。200 对中有 38 对输出文本哈希不同、33 对长度不同。未固定输出长度，未测工具正确率，也未更改 [Velos 精度相关实现](pd-precision.md)。差异涵盖整个服务栈，无法单独归因于 PD。跨档样本不同，轻载吞吐受请求到达速度限制。

## CUDA Graph 和分区核验

- vLLM 0.35.0，PyTorch 2.14.0+cu132，`FULL_AND_PIECEWISE`。日志确认完成 15 个 Full 和 27 个 Piecewise 档位录制，约 6 秒、0.43 GiB。运行时统计中出现 `FULL` 和 `NONE`，没有观察到 `PIECEWISE` 调度。最大录图档位为 192 token，本次长提示的预填充步可超过该范围。服务指标显示累计抢占为 0。
- Velos Engine `2defef2` 加 16K 默认预算变更，服务源码与提交 `ed5ec7a` 一致，Kernel `d334518`。PD 模式下 Prefill 为 Eager，Decode 为 Full Graph Auto。整卡及 8 SM 分区均有独立录图，混跑选择 70/8，整卡可单独执行 Decode。预热后共 2,721 步 Decode 使用 8 SM，未触发 62/16。最大实际 Decode 批量为 7，在 1、2、4、8 的录图档位覆盖范围内。分区调度计数不等于逐步 Graph Replay 计数。
- 两边均保留诊断日志。vLLM 开启 `--cudagraph-metrics`，Velos 开启 PD 调度 trace。

## 启动与复现

以下列出本次关键启动命令。两个服务依次使用同一端口，Velos 启动前由权重进程预加载模型。

```bash
export MODEL=/root/velos/Qwen3.5-35B-A3B
vllm serve "$MODEL" --served-model-name velos --host 127.0.0.1 --port 18481 \
  --dtype bfloat16 --tensor-parallel-size 1 --max-model-len 16384 --max-num-seqs 96 \
  --max-num-batched-tokens 16384 --gpu-memory-utilization 0.9 --no-enable-prefix-caching \
  --enable-chunked-prefill --language-model-only --cudagraph-metrics \
  --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE"}'
```

```bash
vllm-server "$MODEL" --served-model-name velos --host 127.0.0.1 --port 18481 \
  --weights-dir "$WEIGHTS" --max-model-len 16384 --max-num-seqs 96 \
  --no-enable-prefix-caching --mode graph --pd
```

`vllm-server` 是 Velos 的可执行文件，使用 16,384 默认预算。原服务器测试目录为 `/root/autodl-tmp/velos-agent.A6a9S0/16k.sfAJ5B/vllm.tMxR93`。该目录下 `bash rerun.sh` 在同级新目录中复跑，依赖上级的 Velos 构建、参考请求及本机模型和 Python 环境。`play.py` 负责回放，`verify.py` 对齐输入，`compare.py` 从已保存的日志和时间戳重新生成汇总文件。每请求原始记录见 `graph-*.jsonl` 和 `pd-*.jsonl`，输入哈希和逐请求长度见 `pairs.csv`。

[下载完整指标 CSV](pd-vllm-graph-16k.csv) · [原始 Agent 测试与数据构造](pd-agent-poisson.md)
