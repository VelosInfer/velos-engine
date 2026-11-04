# VelosInfer 张量内存管理设计纪要（不含 KV Cache）

> 记录已达成一致的设计决策与接口边界，作为实现锚点。
> 范围：中间激活值 + 计算 workspace 的显存管理。KV Cache 走独立池、后续单独处理，不在此文。

## 1. 目标与范围

- **管**：层间激活值、算子临时 workspace。
- **不管**：KV Cache（独立池）、权重（加载期静态准备）。
- **原则**：峰值在 init 期确定、运行期零分配、地址稳定、后端无关（全部建在 `hal_api` 之上）。

## 2. 核心决策

1. **静态预留 + bump 偏移（arena）**：init 期一次性 reserve 大块，运行期只做指针偏移，不再向 `DeviceAllocator` 申请。
2. **两类内存分开**：
   - 激活 arena（transient，随 forward 生灭）。
   - 算子 workspace（per-launch scratch）：走 `hal_api::Workspace` / `LaunchCtx`，大小由算子 `*_workspace_size` 查询给出。
3. **激活 arena 按“生命周期”再拆两块**：
   - `io`：整个 forward 存活的 hidden / 残差 ping-pong 缓冲。
   - `scratch`：每层用完即回收的临时量（QKV、MLP 中间量）。
   - 拆两块是为绕开“开子帧要 `&mut`、长命 tensor 却借着 `&`”的借用冲突。
4. **注意力分数矩阵不进 arena**（flashinfer 风格核内分块，不物化），只需其调度 workspace。

## 3. 上层接口：申请 tensor（`Frame` / `Tensor`）

```rust
pub struct Frame<'a> { arena: &'a mut DeviceArena, mark: usize }
impl<'a> Frame<'a> {
    pub fn tensor(&self, dtype: DType, shape: &[usize]) -> Tensor<'_>;
    pub fn tensor_like(&self, t: &Tensor<'_>) -> Tensor<'_>;
}
// Drop for Frame：arena.cursor = mark;  // rewind == 批量释放

pub struct Tensor<'a> { ptr: DevicePtr, desc: TensorDesc, device: DeviceId, _f: PhantomData<&'a ()> }
impl<'a> Tensor<'a> {
    pub fn as_ref(&self) -> TensorRef<'_>;      // 交给 Executor/Kernels
    pub fn as_mut(&mut self) -> TensorMut<'_>;
    pub fn desc(&self) -> &TensorDesc;
    pub fn device(&self) -> DeviceId;
}
```

- **安全不变量（编译期）**：`frame(&mut self)` 独占 + `tensor(&self)` 共享 + `cursor: Cell` 内部可变 → “reset 时仍有 tensor 存活”**编译不过**（`Tensor` 借着 `&frame`，frame 没结束就 rewind 不了）。
- `as_ref`/`as_mut` 一一对应 `hal_api` 的 `TensorRef`/`TensorMut`；不同 `Tensor` 是不同偏移、bump 保证不重叠，故构造 view 安全。
- **待办**：`dtype_bytes(DType)->usize` 助手（`hal_api::DType` 暂未暴露字节大小）；**in-place 算子**单独入口（同一 `Tensor` 不能同时给出 `as_mut`+`as_ref`）。

## 4. 下层：偏移与释放（`DeviceArena`）

```rust
pub struct DeviceArena {
    alloc: Arc<dyn DeviceAllocator>, slab: Allocation, device: DeviceId,
    cursor: Cell<usize>, high_water: Cell<usize>, mode: Mode, // Real | Counting
}
impl DeviceArena {
    pub fn with_capacity(alloc: Arc<dyn DeviceAllocator>, bytes: usize) -> Result<Self>;
    pub fn counting(device: DeviceId) -> Self;   // 不背真内存，仅计数
    pub fn frame(&mut self) -> Frame<'_>;
    pub fn high_water(&self) -> usize;           // 反馈给 sizing
}
// Drop：Real 模式 unsafe alloc.deallocate(slab)
```

- **偏移**：`off = align_up(cursor, alloc.preferred_alignment())`；`assert!(off+bytes <= slab.size)`；`cursor=off+bytes`；`high_water=max(..)`；`ptr = slab.base + slab.byte_offset + off`。
- **释放两级**：`Frame` drop → rewind（批量）；`DeviceArena` drop → `deallocate`（整块）。**不做单 tensor free**（arena 的取舍）。

当前 runner 使用 `frame_on(stream)` 绑定实际执行 stream，通过 `Frame::pinned_scratch`
统一持有 metadata、采样和 MoE 的 host staging。helper 返回的 `Staging` 只是借用视图，
提前报错不会释放已入队复制使用的内存。`Frame::finish(self)` 消费 frame 并等待完成，
未显式 finish 的退出路径由 Drop 完成等待；同步失败会隔离 staging 和 arena backing，
禁止复用。Engine 同时保留对应 KV 和权重，停止该执行实例。

`ScratchRing` 的 frame 绑定 `begin` 传入的 stream；纯 device scratch 仍沿用事件复用，
不增加逐帧 host 同步。只有该 frame 持有 host staging 时，Drop 才等待实际 stream，
保证释放 staging 前复制已结束。

## 5. init 期定上界（不跑真推理）

- **依据**：激活/workspace 只是 shape 的纯函数（draft 的 `Meta`，只形状无数据）。
- **最大 shape 是策略上界**（`max_num_batched_tokens` 等 / CUDA graph 的 padding 桶），Scheduler 准入保证请求不超过它。
- **方法**：一遍 shape-only dry-run 量激活 high-water + 向后端查各算子 `*_workspace_size(max_shape)` 取 max。二者之和即真峰值（`hal_api` 内存契约：算子从不自申请，scratch 全由 workspace 查询报出，无隐藏分配）。
- **数据无关前提**：变长 seq 用 padding、MoE 用固定 capacity、先同步计数（`global_num_tokens` 那类）；否则按 padding 后最坏情况定。

## 6. plan 模式放在 backend 层（**不加 OpIssue 封装**）

- engine 始终用具体 `Executor`，`exec.op(...)` 一行不改；模式切换 = `register`/`select_best` 换 backend + arena 双模。
- **`SizingBackend` 包住真 backend**：`capabilities()` 与 `*_workspace_size()` 转发给真 backend（数值和将来真跑一致）；compute 核体立即 `Ok(默认 LaunchInfo)`、**不 deref**。
- **为什么必须 no-op backend**：count 遍 arena 是计数模式、`Tensor` 带假 `DevicePtr`；若绑真 backend，kernel 会 deref 假指针 → 崩。no-op 正好实现“算子不执行”。

```text
size pass:  register(SizingBackend(real)); select_best();
            forward(&exec_on_sizing, &counting_arena, max_meta);   // 同一份 forward
build:      DeviceArena::with_capacity(arena_bytes) + workspace slab(workspace_bytes)
real run:   register/select 真 backend;
            forward(&exec_on_real, &real_arena, meta);             // 同一份 forward
```

- **注意**：跨目标 / 无驱动的 init 上，CUDA 侧 `*_workspace_size` 可能需 driver，此时退化为保守上界。同机 / CPU 无此问题。

## 7. 正确性规则 / 坑

- **残差 liveness**：block 输入要活到 `residual_add`；由 `io` 帧 + 借用检查保证，别“每算子后即回收”。
- **地址稳定**：CUDA graph capture 要求 replay 指针固定 → 必须静态 arena，禁止 realloc（详见下节）。
- **多流回收**：做 overlap 时被在途异步算子引用的缓冲，回收要绑 event 或每流一块 arena；初版单计算流 + 按层 reset 是安全的。
- **对齐**：按 `preferred_alignment()`；slab 向 `allocation_granularity()` 取整。
- **后端无关**：全部建在 `DeviceAllocator` + `DevicePtr.byte_offset` 偏移之上，CPU/CUDA 一套代码。

### CUDA graph 适配

这套“预留 slab + 确定性偏移 + rewind + ping-pong”对 graph capture 天然友好——capture 的三条硬要求逐条满足：

- **地址跨 replay 稳定**：graph 把 kernel 的指针实参烤死、replay 重发。bump 是纯偏移算术，只要每次 forward 的**分配序列(哪些 tensor / 大小 / 顺序)一致**，偏移就一致 → 地址逐 step 相同；rewind 退回同一 mark，下一 step 再得同一批地址。**确定性 bump = 稳定地址**。
- **capture 区内零真分配**：slab 在 init 期一次性 reserve，forward 只做偏移；真实 malloc/free（`with_capacity`/`Drop`）都在 capture 之外。
- **capture 中不 host 同步**：rewind 是纯 host cursor 写，不发设备 op、不 sync。

关键：replay 时 host 代码不再跑，只有 graph 用烤死的指针重放；cursor/ping-pong 记账只在 **capture 那一次**发生。所以只要在**桶形状**下 capture，烤进去的就是那组规范地址。

必须守住的条件：

- **分配序列逐 step 一致**：层数 / shape / `frame.tensor()` 顺序固定；变长 seq padding 到桶、MoE 固定 capacity——**与 §5 sizing 的“数据无关”同一套纪律**。换桶就重新 capture。
- **`swap` 无害**：只改“当前指向哪个固定地址”，不搬数据、不改地址。
- **绝不退回“每 tensor malloc/free”**：否则地址漂、graph 失效。

`ScratchRing` 与 capture 的边界：

- 单计算流 decode graph 通常**不用 ring**，arena + ping-pong 直接整段 capture。
- 要用 ring：`record_event`/`wait_event`(流侧)可被 capture 成图内依赖，但**事件须记录在同一段 capture 内**；跨 step 复用交给 **graph 级双缓冲 / replay 间串行**，而非 ring 的 host 侧 begin/end。`Event::synchronize()`(host 等)在 capture 中禁用——ring 用 wait/record、不用 synchronize，这点是对的。

## 8. 与现有代码的关系

- `hal_api`：`DeviceAllocator` / `Workspace` / `TensorRef` / `TensorMut` / `TensorDesc` / `DevicePtr` / `Shape` / `Layout` / `DType`。
- draft：`Meta`（只形状）、`Op::plan`/`Plan`、`Ctx.trace`（这里 trace 的是字节 high-water 而非算子名）。
- 复用 `register` / `select_best` 作为 real / sizing 后端切换。

## 9. 实现计划（按序，每步跑得起单测）

1. `dtype_bytes` + `DeviceArena`（real/counting 双模）：`with_capacity`/`counting`/`frame`/`high_water`/`Drop`。单测：偏移、对齐、rewind、high_water、容量越界。
2. `Frame` / `Tensor` + `as_ref`/`as_mut`。单测：借用不变量（编译期反例）、同帧多 tensor 并存。
3. `SizingBackend`（包真 backend、compute no-op、转发 caps/`*_workspace_size`）+ 注册/select。
4. sizing pass：给定 max `Meta` 跑 forward 骨架 → 得 `arena_bytes` / `workspace_bytes`。
5. 接真 `Executor` 跑同一 forward，端到端验证（延用现有 CPU `rms_norm` 单测）。
6. 后续按需：in-place 算子入口、多流回收策略。

几个会咬人的点(草稿)
多流：如果后面把通信/计算拆到不同 stream 做 overlap，被在途异步算子引用的缓冲不能立刻回收——要么回收绑 event，要么每条 stream 一个 arena。初版单计算流 + 按层 reset 是安全的（同流内算子有序）。
CUDA graph / bucketing：捕获时按 padding 桶定大小，且各 step 布局/地址保持一致，别 reset 成不同布局。
和后续 KV cache 的边界：KV cache 走它自己的池（可能用 VirtualMemory 做可增长预留），和这个激活 arena 是两块，互不复用——你现在的拆分是对的
