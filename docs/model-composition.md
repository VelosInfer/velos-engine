# VelosInfer 层/模型组合设计纪要

> 记录 engine 侧"算子块 → 层 → 模型"的组合与装配设计,作为推进锚点。
> 配套:`docs/tensor-memory.md`(内存)、`docs/kv-cache-design.md`(KV 缓存)、`docs/architecture.md`(总体)。

## 1. 目标与分层

引擎侧**只加一层抽象** `Module`;算子发射直接打 `hal_api::Executor`(它已是统一算子面),不再逐算子包 wrapper。分层:

```
models/  每架构一个 ModelFactory:从块池按配方装出 Model(factory_for 按 model_type 选)
nn/      组合核心 + 块池
  Module (trait)      唯一抽象,层即 Module;body 直接调 Executor
  Model  = Vec<Box<dyn Module>>   层栈;层内 norm/残差/子层顺序写在层块里
  blocks/  池子:通用子块 + 家族命名空间(blocks::qwen3 …)
  batch / kv_meta / prefill_plan  per-forward 批状态(引擎的 begin_forward)
tensor_mem/  arena / ScratchRing(激活/临时内存)
kv_cache/  KV 缓存接口骨架(cache_spec / pool / manager,评审中)
sizing.rs  init 期 sizing dry run
hal_api(外部)Executor → Kernels → 后端 kernel
```

## 2. 组合核心(`nn`)

- **`Ctx`**(ambient:进程/rank 常量,建一次、所有 module 共享):`exec` + `spec: ParallelSpec`(tp/ep 度,SPMD,各 rank 一致)+ `comm`(TP communicator,`tp > 1` 时存在)+ `capabilities`(后端能力报告,如 FP8 block-scale 布局)。
- **`Inputs`**(per-forward,每次前向都变):`positions`、paged-attention ragged 元数据(`PagedRagged`)、per-rank attention 形状(`PagedPrefillShape`)、prefill plan 句柄(`PreparedAttn`)。mask 等随模型长大;缓冲住 per-forward frame。
- **`Module` trait**(对象安全,仅对生命周期泛型 → 可 `Box<dyn Module>`):
  ```rust
  fn forward<'f,'a>(&self, h: &Tensor<'f>, frame: &'f Frame<'a>, ctx: &Ctx<'_>, inputs: &Inputs<'_>) -> Result<Tensor<'f>>;
  fn name(&self) -> &str;
  ```
  命令式:从 `frame` 分配输出、用 `ctx.exec` 发核、返回新 hidden。`h` **借而不耗**——子层读入、产出新 tensor,残差由层块把输出加回它读过的 hidden(类型上杜绝子层原地覆写输入)。残差/通信/分支用普通代码写在 body 里,不建模成 op 列表。
- **`Model`** = 有序 `Vec<Box<dyn Module>>`,`forward` 穿过整栈。**没有单独的 `Layer` 类型:层就是一个 `Module`**——典型是家族层块(如 `Qwen3TransformerLayer`),架构差异大时自写。
- **per-forward 批状态**(`batch.rs` / `kv_meta.rs` / `prefill_plan.rs`):`ForwardBatch` = positions + `KvMeta`(ragged 元数据)+ `PrefillPlan`(调度器句柄 + workspace),`with_inputs` 跑一次调度、把 `Inputs` 借给闭包——每 forward 建一次、所有 attention 层共享。`PreparedAttn` 借用 plan 的 pinned host 暂存,自引用结构不可安全表达,故闭包作用域内借出而非持有。

## 3. 块池(`nn::blocks`)

可复用子块的集合,每个是一个 `Module`,body 发真核:

- **通用块**(直接在 `blocks/`):`MlpModule`(pre-RMSNorm → 稠密 FP8 投影,暂为 stub)、`QkvPrepare`(SGLang `forward_prepare_native`:融合 QKV 投影 → split(含可选 output gate)→ per-head QK-norm → RoPE)。
- **共享助手/词汇**:`linear`(`Weight::Float` → `gemm`;`Weight::Fp8` → 动态量化 + `quant_gemm`,scale 布局读 `capabilities`)、`rms_norm`、`residual_add`、`all_reduce`(行并行 epilogue)、`contiguous`(strided view 打包);`DecoderConfig`(各 decoder 子层共享的 knob 子集)、`Weight`、`AttentionWeights` / `MlpWeights`(权重 bundle)。
- **家族命名空间**:架构专属块住 `blocks::qwen3`——`Qwen3Attention`(门控全注意力子层)、`Qwen3TransformerLayer`(pre-norm 层,残差在层内)。新架构加自己的 `blocks::<family>`,不堆"看着通用、其实单模型可用"的块。

加新算子块 = 在 `blocks/`(或家族命名空间)加一个 `Module` impl。**复用**靠 struct 字段(weights bundle + cfg),不为并行度造变体。

## 4. 模型工厂(`models`)

- **`ModelConfig`**:架构形状(`n_layers` + `decoder: DecoderConfig`),纯形状无数据。公共 knob 子集在 `DecoderConfig`,工厂传 `cfg.decoder` 而不重列。
- **`Weights<'w>`**:按 sub-layer 具名——`layers: Vec<LayerWeights>`,`LayerWeights { attention: Option<AttentionWeights>, mlp: MlpWeights }`。loader 填 bundle、工厂透传;错位是类型错误,不会静默滑位。checkpoint 加载是模型专属,藏在其后(真实 loader 未落地,测试用 placeholder)。
- **`ModelFactory` trait**:`build(cfg, weights) -> Model`,**一个架构一个 impl**。
- **`factory_for(model_type)`**:模型选择缝,checkpoint 的 `model_type`(或 `architectures[0]` 别名)→ 工厂。新架构 = 家族命名空间 + 工厂 + 此处一个 arm;当前 `"tiny"` 已接,`qwen3_5_moe` 预留。
- 样例 `models/tiny.rs`:Qwen3.5 全注意力层按 checkpoint 自己的形状跑(2048 hidden、16q/2kv × 256、gated);`attention: None` 给 MLP-only 层,演示"每层可不同"。

## 5. 生命周期

- 权重/激活都是 arena `Tensor<'w>`;module 经 bundle 持 `TensorRef<'w>`,`Model<'w>` 随之。
- `forward<'f,'a>` 对"激活 frame"生命周期泛型;`frame.tensor(...)` 让 tensor 绑到 `&frame` 借用,同帧多分配共存。
- trait 只对生命周期泛型 → `Box<dyn Module>` 合法。
- `PreparedAttn` 借 plan 的 pinned host 暂存 → `ForwardBatch::with_inputs` 在闭包作用域内借出 `Inputs`,借用不逃逸。

## 6. 后端中立(硬规则)

engine 代码与单测**都不区分 backend**,以便有 GPU 后同一套测试直接跑过(规则已入项目 memory):

- 绝不在 host 解引用 `Device` 的 `DevicePtr`;host↔device 走 `Stream::copy_h2d/d2h` + HostPinned 暂存(测试用 `crate::testutil::{upload,download}`)。
- 选后端只经 `register()` + `select_best()`;除注册外不出现具体后端名。
- 无设备 / 缺 `capabilities().op_groups` → 优雅跳过。

## 7. 当前限制 / 待落地

- **已落地**(原待办):残差(`residual_add` 算子 + 层块内接线);sizing dry run——不是 SizingBackend,而是 `Executor::set_sizing` 开关 + counting arena 定激活上界(`src/sizing.rs`;权重住 persistent arena,不参与测量)。
- **MLP 仍是 stub**:真算子、mock 操作数(descriptor 真实,内容 throwaway);attention 链路(rms_norm / RoPE / QK-norm / split / paged_prefill / 动态 FP8 量化 / o_proj / gate)真算。
- **单 frame 简化**:一个 frame 装整次 forward 的激活,run 内不 per-layer rewind。生产要按 `tensor-memory.md` 拆 `io`(ping-pong)/ 每层 `scratch`(+ ScratchRing),那是改 `run`、不动 `Module` 契约。
- **KV cache 接口骨架**评审中(`docs/kv-cache-design.md`):CacheSpec / KvCachePool / KvCacheManager 已定面,body `todo!()`。
- 真实 checkpoint loader 未落地(测试用 placeholder 权重);M-RoPE 未建模。

## 8. 文件布局

```
src/nn/{mod.rs, module.rs, model.rs, batch.rs, kv_meta.rs, parallel.rs, prefill_plan.rs}
src/nn/blocks/{mod.rs, mlp.rs, qkv_prepare.rs, qwen3/{mod.rs, attention.rs, layer.rs}}
src/models/{mod.rs, tiny.rs}
src/tensor_mem/{mod.rs, arena.rs, ring.rs, dtype.rs}
src/kv_cache/{mod.rs, cache_spec.rs, kv_cache_pool.rs, kv_cache_manager.rs}
src/sizing.rs
src/testutil.rs   (#[cfg(test)])
```

## 9. 扩展步骤

- **加模型**:`nn::blocks` 加家族命名空间、`models/` 加文件实现 `ModelFactory`、`factory_for` 加一个 arm。`nn` 核心 / `tensor_mem` 不动。
- **加算子块**:`nn::blocks` 加 `Module` impl,body 调对应 `Executor` 方法。
- **接真算子**:后端实现该 op 组并在 `capabilities` 上报后,块自动走真核,无需改 engine。
