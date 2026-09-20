# VelosInfer 层/模型组合设计纪要

> 记录 engine 侧“算子块 → 层 → 模型”的组合与装配设计,作为推进锚点。
> 配套:`docs/tensor-memory.md`(内存)、`docs/architecture.md`(总体)。

## 1. 目标与分层

引擎侧**只加一层抽象** `Module`;算子发射直接打 `hal_api::Executor`(它已是统一算子面),不再逐算子包 wrapper。分层:

```
models/  每架构一个 ModelFactory：从块池按配方装出 Model
nn/      组合核心 + 块池
  Module (trait)      叶子/子块，body 直接调 Executor
  Layer  = Vec<Box<dyn Module>>
  Model  = Vec<Layer>
  blocks/  池子：可复用子块（attention / mlp / …）
tensor_mem/  arena（激活/临时内存）
hal_api（外部）Executor → Kernels → 后端 kernel
```

## 2. 组合核心（`nn`）

- **`Ctx`**:线程给每个 module 的侧上下文,目前只有 `exec: &Executor`(mask/positions/KV 后续加)。
- **`Module` trait**(唯一引擎抽象,对象安全,仅对生命周期泛型 → 可 `Box<dyn Module>`):
  ```rust
  fn forward<'f,'a>(&self, h: Tensor<'f>, frame: &'f Frame<'a>, ctx: &Ctx<'_>) -> Result<Tensor<'f>>;
  fn name(&self) -> &str;
  ```
  命令式:从 `frame` 分配输出、用 `ctx.exec` 发核、返回新 hidden。残差/通信/分支用普通代码写在 body 里,不建模成 op 列表。
- **`Layer`** = 有序 `Vec<Box<dyn Module>>`,`forward` 顺序穿过各 module。
- **`Model`** = 有序 `Vec<Layer>`,`forward` 穿过整栈。

## 3. 块池（`nn::blocks`）

可复用子块的集合,每个是一个 `Module`,body 发真核:

- `AttentionModule`:pre-RMSNorm → paged-prefill attention。
- `MlpModule`:pre-RMSNorm → grouped GEMM。
- 共享 `rms_norm` 前置助手在 `blocks/mod.rs`。

加新算子块 = 在 `blocks/` 加一个 `Module` impl。**复用**靠 struct 字段(heads/eps/spec…),不为并行度造变体。

## 4. 模型工厂（`models`）

- **`ModelConfig`**:架构形状(n_layers/hidden/heads/head_dim/page_size/eps),纯形状无数据。
- **`Weights<'w>`**:工厂按消费顺序取用的权重句柄(pre-norm 等);checkpoint 加载是模型专属,藏在其后。
- **`ModelFactory` trait**:`build(cfg, weights) -> Model`,**一个架构一个 impl**,从块池按自己配方装配。
- **异构层**:`build` 循环里按层 idx 拼不同 module 集合。样例 `models/tiny.rs` 的 `TinyModel`:偶数层 `[Attention, Mlp]`、奇数层 `[Mlp]`,演示“每层可不同”。
- 运行时按模型名选工厂 → 复刻后端 `Registry` 模式,等第二个架构再加。

## 5. 生命周期

- 权重/激活都是 arena `Tensor<'w>`;module 持 `TensorRef<'w>`,`DecoderLayer<'w>`/`Model<'w>` 随之。
- `forward<'f,'a>` 对“激活 frame”生命周期泛型;`frame.tensor(&self)` 让 tensor 绑到 `&frame` 借用,同帧多分配共存。
- trait 只对生命周期泛型 → `Box<dyn Module>` 合法。

## 6. 后端中立（硬规则）

engine 代码与单测**都不区分 backend**,以便有 GPU 后同一套测试直接跑过(规则已入项目 memory):

- 绝不在 host 解引用 `Device` 的 `DevicePtr`;host↔device 走 `Stream::copy_h2d/d2h` + HostPinned 暂存(测试用 `crate::testutil::{upload,download}`)。
- 选后端只经 `register()` + `select_best()`;除注册外不出现具体后端名。
- 无设备 / 缺 `capabilities().op_groups` → 优雅跳过。

## 7. 当前限制 / 待落地

- CPU 参考后端:`rms_norm` 真算;`grouped_gemm`/`paged_prefill` 是 **mock**(填噪声、不读输入)。故组合能端到端跑通、但数值非真。
- **残差暂缺**(无 elementwise add 算子):pre-norm→core 之间的残差先省,等后端加 elementwise 再作为一步接进 module body。
- **单 frame 简化**:样例用一个 arena frame 装权重+激活、run 内不 per-layer rewind。生产要按 `tensor-memory.md` 拆 `io`(ping-pong)/ 每层 `scratch`(+ ScratchRing),那是改 `run`、不动 `Module` 契约。
- SizingBackend + sizing pass(init 期定 arena 上界)尚未落地。

## 8. 文件布局

```
src/nn/{module.rs, layer.rs, mod.rs, blocks/{mod.rs, attention.rs, mlp.rs}}
src/models/{mod.rs, tiny.rs}
src/tensor_mem/{arena.rs, ring.rs, dtype.rs, mod.rs}
src/testutil.rs   (#[cfg(test)])
```

## 9. 扩展步骤

- **加模型**:`models/` 加文件、实现 `ModelFactory`、从 `nn::blocks` 拼层配方。`nn`/`tensor_mem` 不动。
- **加算子块**:`nn::blocks` 加 `Module` impl,body 调对应 `Executor` 方法。
- **接真算子**:后端实现该 op 组并在 `capabilities` 上报后,块自动走真核,无需改 engine。
