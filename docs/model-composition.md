# VelosInfer 层/模型组合设计纪要

> 记录 engine 侧"算子块 → 层 → 模型"的组合与装配设计,作为推进锚点。
> 配套:`docs/tensor-memory.md`(内存)、`docs/kv-cache-design.md`(KV 缓存)、`docs/architecture.md`(总体)。
>
> **2026-10-21 已按当前实现更新。** Runner 的单步执行、权重加载与 TP/EP 切分详见
> [ModelRunner 实现与权重加载、切分](model-runner-implementation.md)；GPU 实测见
> [前四层运行记录](model-runner-four-layer-run.md)。

## 1. 目标与分层

引擎侧**只加一层抽象** `Module`;算子发射直接打 `hal_api::Executor`(它已是统一算子面),不再逐算子包 wrapper。分层:

```
config/  config.json 解析:公共 ModelConfig / DecoderConfig + 各家族专属 config
models/  每家族一个 ModelFamily:权重元数据 / 加载 / 校验 + 从块池装出 Model(family_for 按 model_type 选)
weights/ checkpoint(mmap safetensors)、WeightStore / WeightLookup、权重组件(各自负责命名与 TP/EP 切分)
weight_daemon/ 每 rank 的设备 slab、manifest、IPC export/import、daemon 生命周期
runner/  StepBatch → metadata / sizing / arena / cache binding → forward / 同步
nn/      组合核心 + 块池
  Module (trait)      唯一抽象,层即 Module;body 直接调 Executor
  Model  = Vec<Box<dyn Module>>   层栈;层内 norm/残差/子层顺序写在层块里
  blocks/  池子:按计算命名、可跨模型复用的块(不以模型命名)
  batch / kv_meta / prefill_plan  per-forward 批状态(引擎的 begin_forward)
tensor_mem/  arena / ScratchRing(激活/临时内存)
kv_cache/  cache_spec / pool / manager / VMM,分配 append KV pages 与 rolling state slots
sizing.rs  init 期 sizing dry run
hal_api(外部)Executor → Kernels → 后端 kernel
```

## 2. 组合核心(`nn`)

- **`Ctx`**(ambient:进程/rank 常量,建一次、所有 module 共享):`exec` + `spec: ParallelSpec`(tp/ep 度,SPMD,各 rank 一致)+ `comm`(TP communicator,`tp > 1` 时存在)+ `capabilities`(后端能力报告,如 FP8 block-scale 布局)。
- **`Inputs`**(per-forward,每次前向都变):`positions`、paged-attention ragged 元数据(`PagedRagged`)、per-rank attention 形状(`PagedPrefillShape`)、prefill plan 句柄(`PreparedAttn`),以及可选的 `KvCacheInputs` / `LinearAttnInputs`(每层 KV/state pool views 与本步 slots)。缓冲住 per-forward frame,持久化 cache 属于外部 manager。
- **`Module` trait**(对象安全,仅对生命周期泛型 → 可 `Box<dyn Module>`):
  ```rust
  fn forward<'f,'a>(&self, h: &Tensor<'f>, frame: &'f Frame<'a>, ctx: &Ctx<'_>, inputs: &Inputs<'_>) -> Result<Tensor<'f>>;
  fn name(&self) -> &str;
  ```
  命令式:从 `frame` 分配输出、用 `ctx.exec` 发核、返回新 hidden。`h` **借而不耗**——子层读入、产出新 tensor,残差由层块把输出加回它读过的 hidden(类型上杜绝子层原地覆写输入)。残差/通信/分支用普通代码写在 body 里,不建模成 op 列表。
- **`Model`** = 有序 `Vec<Box<dyn Module>>`,`forward` 穿过整栈。**没有单独的 `Layer` 类型:层就是一个 `Module`**——典型是池子里的层块(如 `TransformerLayer`)。
- **per-forward 批状态**(`batch.rs` / `kv_meta.rs` / `prefill_plan.rs`):`ForwardBatch` = positions + `KvMeta`(ragged 元数据)+ `PrefillPlan`(attention kernel 的工作划分句柄 + workspace),可通过 `with_kv` / `with_linear` 绑定持久化存储。`with_inputs` 准备一次 attention plan,把 `Inputs` 借给闭包——每 forward 建一次、所有相同形状的 attention 层共享。这里的 plan 不是请求调度器。`PreparedAttn` 借用 plan 的 pinned host 暂存,故在闭包作用域内借出。

## 3. 块池(`nn::blocks`)

可复用子块的集合,每个是一个 `Module`,body 发真核:

- **通用块**(直接在 `blocks/`):`MlpModule`(post-attention 稀疏 MoE 子层:Gemma RMSNorm → host 端路由 → 逐专家 GEMM + `silu_and_mul` → 按槽位 scatter 求和,带可选的 sigmoid 门控 shared expert;暂不支持 EP)、`QkvPrepare`(融合 QKV 投影 → split(含可选 output gate)→ per-head QK-norm → RoPE)。
- **共享助手/词汇**:`linear`(`Weight::Float` → `gemm`;`Weight::Fp8` → 动态量化 + `quant_gemm`,activation scale 布局读 `capabilities`)、`gemma_rms_norm`、`residual_add`、`all_reduce`(行并行 epilogue)、`contiguous`(strided view 打包);`Weight`、`AttentionWeights` / `MlpWeights` / `LinearAttentionWeights`(权重 bundle)。公共形状 knob 取 `crate::config::DecoderConfig`,GDN 自己持有专属配置。
- **Mixer 与层块**:`GatedAttention`(门控全注意力,`atten_module.rs`)、`Qwen3GatedDeltaNet`(线性 attention,`linear_attention.rs`)、`TokenMixer::{Full, Linear}`、`TransformerLayer`(残差在层内,`layer_module.rs`)。家族在 `models/<family>/` 组装。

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
  四者走同一棵权重组件树(如 `Qwen35Weights = DecoderModel<Mixer, SparseMoe>`),名字由同一组件定义:`lookup_weights` 得到按层具名的 refs,`build_model` 把它们转成块的 bundle;驻留 tensor 的 shape/dtype 由启动校验检查。
- **`family_for(config_json)`**:模型选择缝,唯一点名具体家族的地方;`model_type` → 家族对象(当前 `qwen3_5_moe`)。
- **Qwen3.5 组装(`models/qwen3_5/model.rs`)**:按 `layer_types` 依次构建 GDN / full-attention mixer,前四层是 GDN → GDN → GDN → gated full attention。两个类别分别编号 `state_index` / `attn_index`。FFN 为稀疏 MoE 的 `MlpModule`;embedding / final norm / lm_head 由 `ModelRunner`(模型带 `Head` 时)使用:对 token id 做 embedding gather,并对需要采样的序列在最后一行上做 final norm + lm_head 与采样。
- `tests/forward.rs`(公开 API):config → metadata → slab → 加载 → 校验 → build_model → sizing + 直接 forward。读取 `VELOS_TEST_WEIGHTS` 或 `.weight/qwen3.6-4layers`;缺权重时用四层 tiny fixture 的随机驻留权重。后端具备 Collective 时覆盖 TP=1/2,有真实权重且两种 TP 都执行时比较输出。H20 当前实测为真实 BF16、TP=1,TP=2 因缺 Collective 跳过。
- `tests/model_runner.rs`:在同一加载/装配链路上构建 `ModelRunner`,手工 reserve 页表并构造 StepBatch,未接 scheduler 的服务循环。`all_layers_prefill_decode_and_mixed_batch` 覆盖 prefill、decode、跨页 mixed batch 与 arena 复用;有权重时再做 greedy 与采样生成,checkpoint 带 `tokenizer.json` 时用 chat template 渲染 prompt 并解码文本。`tensor_parallel_greedy_matches_across_ranks` 检查 TP 各 rank 的 greedy 输出一致,后端缺 Collective 时跳过。

## 5. 生命周期

- 权重是常驻 slab 上的 `TensorRef<'w>`(经 `WeightLookup` 借出,`'w` 即 lookup 的借用;测试里也可是 arena `Tensor`);module 经 bundle 持有,`Model<'w>` 随之,不能活过 slab。
- `forward<'f,'a>` 对"激活 frame"生命周期泛型;`frame.tensor(...)` 让 tensor 绑到 `&frame` 借用,同帧多分配共存。
- trait 只对生命周期泛型 → `Box<dyn Module>` 合法。
- `PreparedAttn` 借 plan 的 pinned host 暂存 → `ForwardBatch::with_inputs` 在闭包作用域内借出 `Inputs`,借用不逃逸。
- `KvBinding` 保存 pool reservation 的稳定地址 views;实际依赖外部 pool 比 runner 活得更久,重建 cache 存储时需要重建 runner,该约束尚未由 Rust lifetime 完整表达。
- daemon 的 `LoadedRank` 持有常驻 slab,必须活过 engine 的全部 `ImportedSlab` mappings;engine 通过自己进程的 mapping base + manifest offset 寻址。

## 6. 后端中立(硬规则)

engine 代码与单测**都不区分 backend**,以便有 GPU 后同一套测试直接跑过(规则已入项目 memory):

- 绝不在 host 解引用 `Device` 的 `DevicePtr`;host↔device 走 `Stream::copy_h2d/d2h` + HostPinned 暂存(测试用 `crate::testutil::{upload,download}`)。
- 选后端只经 `register()` + `select_best()`;除注册外不出现具体后端名。
- 无设备 / 缺 `capabilities().op_groups` → 优雅跳过。

## 7. 当前限制 / 待落地

- **已落地**:残差、GDN prefill/decode、paged KV append/read、cache/state pools、ModelRunner 与 weight daemon/IPC。sizing 使用 `Executor::set_sizing` + counting arena,测量 metadata/device workspace/activations,不含常驻权重、cache 或 host pinned staging。
- **MoE 与采样的边界**:`MlpModule` 在 host 端做 routing(读回 router logits、按专家分组),因此每个 MoE 层有一次同步点;专家 GEMM 逐专家发射,未融合;暂不支持 EP。模型带 `Head` 时,`execute` 走 embedding → 层栈 → final norm → lm_head → 采样(temperature 为 0 取 host argmax,其余走设备 softmax + 后端 sampling kernel)。`execute_with_hidden` 以调用方准备好的 activations 替换 embedding;不带 `Head` 的裸层栈输入零 hidden,不能采样。
- **单 frame 简化**:一个 frame 装整次 forward 的激活,run 内不 per-layer rewind。生产要按 `tensor-memory.md` 拆 `io`(ping-pong)/ 每层 `scratch`(+ ScratchRing),那是改 `run`、不动 `Module` 契约。
- **Cache binding 限制**:当前按 family 取第一个 append / rolling pool,KV 为 layer-major,状态要求 dense slab stride;多 pool 的逐 layer 映射和存储寿命约束仍需完善。
- **权重格式边界**:loader 接受 BF16 与 FP8 block-scale 组件,按 TP/EP 切分。H20 的源 BF16 checkpoint 使用 packed experts,本次经独立脚本转换为逐专家命名后加载,未改动源权重。跨进程 daemon 有独立测试,本次 H20 runner 直接在进程内使用 slab。
- **M-RoPE**:配置已解析,执行仍使用单个 absolute-position 序列的 RoPE,未接完整多模态位置逻辑。

## 8. 文件布局

```
src/nn/{mod.rs, module.rs, model.rs, batch.rs, kv_meta.rs, parallel.rs, prefill_plan.rs}
src/nn/blocks/{mod.rs, atten_module.rs, linear_attention.rs, layer_module.rs, mlp_module.rs, qkv_prepare.rs}
src/runner/{mod.rs, kv_binding.rs}
src/weight_daemon/{mod.rs, slab.rs, manifest.rs, import.rs}
src/bin/velos-weightd.rs
tests/load_weights.rs   (集成测试:真实权重逐 rank 加载 → 校验 → build_model)
tests/forward.rs        (集成测试:加载 → forward 全流程,无权重时随机 mock)
tests/model_runner.rs   (集成测试:prefill / decode / mixed batch,真实 page table 与状态)
tests/weight_daemon.rs  (集成测试:export / publish / attach)
tests/common/mod.rs     (随机权重 / host↔device / cache pool 助手)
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
