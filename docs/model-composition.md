# VelosInfer 层/模型组合设计纪要

> 记录 engine 侧"算子块 → 层 → 模型"的组合与装配设计,作为推进锚点。
> 配套:`docs/tensor-memory.md`(内存)、`docs/kv-cache-design.md`(KV 缓存)、`docs/architecture.md`(总体)。

## 1. 目标与分层

引擎侧**只加一层抽象** `Module`;算子发射直接打 `hal_api::Executor`(它已是统一算子面),不再逐算子包 wrapper。分层:

```
config/  config.json 解析:公共 ModelConfig / DecoderConfig + 各家族专属 config
models/  每家族一个 ModelFamily:权重元数据 / 加载 / 校验 + 从块池装出 Model(family_for 按 model_type 选)
weights/ checkpoint(mmap safetensors)、WeightStore / WeightLookup、权重组件(各自负责命名与 TP/EP 切分)
nn/      组合核心 + 块池
  Module (trait)      唯一抽象,层即 Module;body 直接调 Executor
  Model  = Vec<Box<dyn Module>>   层栈;层内 norm/残差/子层顺序写在层块里
  blocks/  池子:按计算命名、可跨模型复用的块(不以模型命名)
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
- **`Model`** = 有序 `Vec<Box<dyn Module>>`,`forward` 穿过整栈。**没有单独的 `Layer` 类型:层就是一个 `Module`**——典型是池子里的层块(如 `TransformerLayer`)。
- **per-forward 批状态**(`batch.rs` / `kv_meta.rs` / `prefill_plan.rs`):`ForwardBatch` = positions + `KvMeta`(ragged 元数据)+ `PrefillPlan`(调度器句柄 + workspace),`inputs` 跑一次调度并返回借用 batch 的 `Inputs`——每 forward 建一次、所有 attention 层共享。`PreparedAttn` 借用 plan 的 pinned host 暂存,batch 自己同时持有 plan 和句柄会自引用、无法安全表达,故句柄放进借用 batch 的 `Inputs` 里。

## 3. 块池(`nn::blocks`)

可复用子块的集合,每个是一个 `Module`,body 发真核:

- **通用块**(直接在 `blocks/`):`MlpModule`(pre-RMSNorm → 稠密 FP8 投影,暂为 stub)、`QkvPrepare`(SGLang `forward_prepare_native`:融合 QKV 投影 → split(含可选 output gate)→ per-head QK-norm → RoPE)。
- **共享助手/词汇**:`linear`(`Weight::Float` → `gemm`;`Weight::Fp8` → 动态量化 + `quant_gemm`,scale 布局读 `capabilities`)、`rms_norm`、`residual_add`、`all_reduce`(行并行 epilogue)、`contiguous`(strided view 打包);`Weight`、`AttentionWeights` / `MlpWeights`(权重 bundle)。块的形状 knob 取 `crate::config::DecoderConfig`(各 decoder 子层共享的子集)。
- **模型相关的块也在池子里,但按计算命名**:`GatedAttention`(门控全注意力子层,`atten_module.rs`)、`TransformerLayer`(pre-norm 层,残差在层内,`layer_module.rs`)。不以模型命名,不同模型可直接复用;家族在 `models/<family>/` 只做组装。

加新算子块 = 在 `blocks/`(或家族命名空间)加一个 `Module` impl。**复用**靠 struct 字段(weights bundle + cfg),不为并行度造变体。

## 4. 模型家族(`models`)

- **`ModelConfig`**(`crate::config`):层类型序列 `layers` + `decoder: DecoderConfig` + vocab / quant 等,纯形状无数据。家族专属部分(如 Qwen3.5 的 MoE / linear attention)由家族自己持有,不进公共 config。
- **`ModelFamily` trait**:家族无关代码只见 `Box<dyn ModelFamily>`,一个家族一个 impl:
  ```rust
  fn get_weights_meta(&self, at: &Placement) -> WeightResult<Vec<TensorMeta>>;       // daemon 定 slab 大小
  fn load_weights(&self, ckpt: &Checkpoint, at: &Placement, out: &mut dyn WeightStore) -> WeightResult<()>;
  fn check_weight_meta(&self, at: &Placement, w: &dyn WeightLookup) -> WeightResult<()>; // engine 启动校验
  fn build_model<'w>(&self, w: &'w dyn WeightLookup) -> WeightResult<Model<'w>>;      // 查权重 → 装块
  ```
  四者走同一棵权重组件树(如 `Qwen35Weights = DecoderModel<Mixer, SparseMoe>`),名字只定义一次:`lookup_weights` 得到按层具名的 refs,`build_model` 把它们转成块的 bundle,错位是类型错误。
- **`family_for(config_json)`**:模型选择缝,唯一点名具体家族的地方;`model_type` → 家族对象(当前 `qwen3_5_moe`)。
- **Qwen3.5 组装(`models/qwen3_5/model.rs`,临时)**:目前只有 `TransformerLayer` 这一种层块,故全注意力层跑真 attention,linear attention(GDN)层暂无 mixer,FFN 一律用 norm-only 的 `MlpModule` 顶替 MoE;embedding / final norm / lm_head 已查找但不参与运行。GDN / MoE 块落地后补全。
- 端到端测试 `tests/forward.rs`(只用公开 API):config → `get_weights_meta` → slab → 加载 → `check_weight_meta` → `build_model` → sizing dry run + 真跑,tp=1 / tp=2 各一遍(每 rank 一线程,真 collective)。有 `.weight/qwen3.6-4layers` 用真权重并比对 tp=1 与 tp=2 输出;没有则用 `tests/fixtures/qwen3.5-tiny` 的缩小 config,按元数据直接灌随机权重,流水线无需下载。`ForwardBatch` 的单请求 stub 经 `test-stubs` feature(self dev-dependency 打开)给集成测试用。

## 5. 生命周期

- 权重是常驻 slab 上的 `TensorRef<'w>`(经 `WeightLookup` 借出,`'w` 即 lookup 的借用;测试里也可是 arena `Tensor`);module 经 bundle 持有,`Model<'w>` 随之,不能活过 slab。
- `forward<'f,'a>` 对"激活 frame"生命周期泛型;`frame.tensor(...)` 让 tensor 绑到 `&frame` 借用,同帧多分配共存。
- trait 只对生命周期泛型 → `Box<dyn Module>` 合法。
- `PreparedAttn` 借 plan 的 pinned host 暂存 → `ForwardBatch::inputs` 返回借用 batch 的 `Inputs`(句柄在其中),借用不逃逸。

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
- 权重加载已落地(组件化,真实前四层 FP8 权重逐字节校验);GDN / MoE 块未落地,`build_model` 组装为临时形态(见 §4),真实权重的 forward 尚未跑;daemon(跨进程 slab / manifest)待设计;M-RoPE 未建模。

## 8. 文件布局

```
src/nn/{mod.rs, module.rs, model.rs, batch.rs, kv_meta.rs, parallel.rs, prefill_plan.rs}
src/nn/blocks/{mod.rs, atten_module.rs, layer_module.rs, mlp_module.rs, qkv_prepare.rs}
tests/load_weights.rs   (集成测试:真实权重逐 rank 加载 → 校验 → build_model)
tests/forward.rs        (集成测试:加载 → forward 全流程,无权重时随机 mock)
tests/common/mod.rs     (Slab / 随机权重 / host↔device 助手)
src/config/{mod.rs, qwen3_5.rs}
src/models/{mod.rs, family.rs, qwen3_5/{mod.rs, weights.rs, model.rs}}
src/weights/{mod.rs, checkpoint.rs, store.rs, components/{mod.rs, linear.rs, atten_weight.rs, gdn_weight.rs, mlp_weight.rs, decoder_weight.rs, testkit.rs}}
src/tensor_mem/{mod.rs, arena.rs, ring.rs, dtype.rs}
src/kv_cache/{mod.rs, cache_spec.rs, kv_cache_pool.rs, kv_cache_manager.rs}
src/sizing.rs
src/testutil.rs   (#[cfg(test)])
```

## 9. 扩展步骤

- **加模型**:`config/<family>.rs` 加 config 解析;`models/<family>/` 用权重组件拼出权重树并实现 `ModelFamily`(含 `build_model`);缺的块按计算命名加到 `nn::blocks`;`family_for` 加一个 arm。`nn` 核心 / `tensor_mem` 不动。
- **加算子块**:`nn::blocks` 加 `<name>_module.rs`(对应权重组件为 `weights/components/<name>_weight.rs`),实现 `Module`,body 调对应 `Executor` 方法。
- **接真算子**:后端实现该 op 组并在 `capabilities` 上报后,块自动走真核,无需改 engine。
