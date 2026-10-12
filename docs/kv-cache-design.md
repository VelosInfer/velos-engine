# KV Cache 设计（分步确认稿）

> 一次写一步，尾部列待确认项；确认后固化，再写下一步。
> **当前：第 1 步已固化；第 2–4 步与接口骨架（`src/kv_cache/`，函数体 `todo!()` 待填）同步——接口 review 中。**
> 调研依据见 `kv-cache-options.md`。

**术语**：**MappingUnit（映射单元）** = 物理 commit/unmap 的单位（driver 侧，granularity 倍数）；**Page（页）** = 池的分配与记账单位（`page_tokens` 个 token、`page_bytes` 字节；页住在映射单元**内部**——压缩页是 sub-granularity，做不到页与物理提交 1:1）；**CacheSpec** = 一类缓存的"数据 + 行为接口"（差异屏蔽在接口以下）；**CacheSpecCore** = 共享数据（ratio / page_tokens / layers / parts / layout），组合形式的"父类"；**Family** = 家族判别（无载荷单元枚举）。

## 全局不变量

地址永不移动；物理按需增长；映射单元大小 init 定死；上限可配；失败可恢复（触发驱逐，不崩溃）。

## 第 1 步：物理层（VMM）——已固化

**决策：地址与物理分两步管理——`reserve` 只锁地址，`commit` 才占物理。** 多类型 cache 各自按需增长、增长/回收不动地址（graph 友好）、物理不足是可恢复信号而非崩溃。

> graph 为什么免疫 unmap：kernel 只认 base/strides/索引表 buffer 地址（全是 VA，unmap 不改任何地址）；块的位置编码在索引表**内容**里，是数据不是指针。unmap 的约束是**可读性**而非稳定性——由"live 单元不回收、回收块退出分配"保证索引表里永远不出现无背衬的块。map/unmap 为 host 侧调用，只在调度边界发生、绝不进 capture 区间。

规则：

- **预留区**：每种 cache 类型一段，**尺寸由上层按需定义（提供定义接口）**，init 一次性 reserve；起始地址此后永不改变、生命周期内不释放。
- **超订 = VA 缓冲**：上限可超过物理，目的是给各类型足够的地址余量，**保证范围互不交叉、永不重划**——真正的容量仲裁者是物理。
- **MappingUnit**：大小**由上层按需定义（同一接口）**，向上取整到设备 granularity 的倍数；init 定死、运行期不变；只落在预留区的固定网格上。
- **增长**：后备不足时 commit 新 MappingUnit，失败可恢复（上层驱逐后重试）。
- **回收**：空单元 unmap 归还物理，任何类型可再取（跨类型互换）。物理层只提供"回收全部空单元"原语；**回收频率与防颠簸归调度层**；物理记账（配额/水位）同样归上层。

参考锚点：SGLang `KvVmmArena`（80 GB 卡 reserve 256 GiB VA）、PyTorch `ExpandableSegment`（reserve ≈ 整卡物理的 VA，物理按固定页逐页映射）——与本决策同构。

## 第 2 步：条目语义与地址布局——接口 review 中

**决策：对外统一 token 坐标，page 是内部概念；类型 = 一个 CacheSpec——家族 = 具体类型（无独立生命周期标签），共两个实现。** 上层语言只有三句：类型是什么（一个 CacheSpec）、要多大（容量）、对哪个 token 区间分配/释放。

**CacheSpec 接口面**（五个方法，全部从具体类型派生）：

- **`pages_for(seq_len)`**——换算行为。`seq_len` 是**累计长度（目标状态）而非增量**（尾页算术要求：16 token 页已有 4 个，新增 2 个 → 0 新页）。Append = `ceil(seq_len / page_tokens)`；Rolling = `min(ceil(seq_len / page_tokens), ratio)`（ring 以页计，饱和后覆写零分配）；
- **`parts()` / `layers()`**——构成清单：`parts` 是**一个语义单元**的 `PartSpec { heads, head_dim, dtype }`、跨 `layers` 同构复制（层异构 = 拆成多个 spec/池，与量子分离规则一致）。一层内可多份但**必须同量子**——同分配同释放同寻址，如 K/V、state 的 conv+SSM 两张量、数据+scale 表；**量子不同的如 fine KV 与压缩历史必须拆成两个 spec/两个池**，跨池协作归第 4 步。清单内存无关；存形状而非字节（kernel 的 NHD strides 推导需要 heads/head_dim）；
- **`page_tokens()` / `layout()`**——两个粒度与铺法：**`ratio`（语义粒度）**= 物化边界（压缩 128 token 攒满才压、rolling 的 ring 页数）；**`page_tokens`（分配粒度）**= 一页装多少 token（vLLM 的 block_size、HAL 的 page_size 参数——索引表刻度与最小分配单元），**压缩类必须为 ratio 的整数倍**（一页打包 k 个压缩单元）。铺法 `LayoutKind`：`LayerMajor`（默认；每 (layer,part) 一段连续区，页内 units 连续，NHD 原生）/ `TokenMajor`（一页 = 一段连续 record；页步长 = page_bytes，**非标 stride，待 GPU 验证**）。page 轴是运行期量，住在地址公式里（`base + page × stride`），不进清单；
- **`family()`**——家族判别 `Family { Append, Rolling }`：**无载荷单元枚举**（参数只活在具体字段，零数据重复），manager 账本分派用。

**两个实现（`CacheSpecCore` 组合）**：

- **`AppendCacheSpec { core }`**——增长族：数据即历史，prefix 天然可缓存、无需 checkpoint。`ratio` = 压缩粒度（1 = full、4/128 = csa）；`page_tokens` = k × ratio；
- **`RollingCacheSpec { core }`**——滚动族：ring 覆写，**边界（序列结束/驱逐/agent 下一轮/投机回滚）必须 checkpoint 当前 ring**，否则滚动信息丢失、prefix 复用失效（重算 = re-prefill）；快照 = 同 spec 的额外页。`ratio` = ring 页数（1 = state、W/page_tokens = swa 的 W token 窗口）；
- **`CacheSpecCore { ratio, page_tokens, layers, parts, layout }`**——共享数据，公共访问器只写一次。

**规则：**

- 容量声明：token 派生类型用 token 数（推导页数）；state 型用序列数（与上下文长度无关）；
- 每类型一段预留区（第 1 步），VA 上限 = 页数 × page_bytes（推导）；布局与字节对上不可见；
- 索引表是唯一寻址通道：kernel = base + 页索引 × stride；索引表 buffer 地址 init 固定、内容每步更新；
- **page 的可见范围**：page 是"池—页表—调度记账"的内部货币；对模型/attention 层不可见，它只见 token 区间。

## 第 3 步：KVCachePool 抽象——接口 review 中

**决策：池经 spec 接口纯委托，运行期零类型分支——连换算的 match 都在 spec 实现里，池不感知下面是 full、compressed 还是 state。**

| | 拥有 | 不拥有 |
|---|---|---|
| **池（统一抽象，一份）** | 预留区 + MappingUnit 背衬（第 1 步）；页 free list；Layout（构造期从 spec 的 parts + page_tokens 构建一次，region stride 覆盖一页，运行期查表）；换算（纯委托 spec 接口） | 任何类型知识；何时要多少页（第 4 步的（序列 × 类型）账本矩阵） |

规则：

- **开闭承诺**：新缓存类型 = 新增一个 spec 实现（新文件），池零改动；接口扩方法（五方法装不下的新维度）是显式演化的最后手段；
- **alloc/free 是纯记账**：只动 free list 与 live 计数，热路径零 driver 调用；driver 只出现在增长（commit）与回收（unmap）两个低频入口；
- **背衬联动**：free list 空 → commit 新映射单元（可恢复失败，上层驱逐后重试）；页可用 ⇔ 全部 extent 已映射——半映射页不发放；
- **两级粒度**：page（池的分配/记账单位，page_bytes 物理占用）住在 MappingUnit（driver 提交单位，granularity 倍数）**内部**——压缩页是 sub-granularity，做不到页与物理提交 1:1；
- **OOM 两义**：物理不足（驱逐可解）与页容量用尽（扩容才能解）都返回可恢复错误，调用方以重试区分；
- **回收钉扎**：含活跃页的映射单元永不回收——释放只减 live 计数，归还物理由回收原语按"全空单元"批量执行；
- **spec 是共享句柄**：池持 `Arc<dyn CacheSpec>`，`pool.spec()` 克隆出去给任何需要推导的一方（kernel 参数、预算）——owned 句柄，与 `&mut pool` 操作零借用冲突。

## 第 4 步：KvCacheManager——接口 review 中

**决策：类型表即裸池列表（`Vec<KvCachePool>`）；`KvPageTable` 与 `reserve` 家族盲——增长算术统一为 `delta = pages_for(end) − owned.len()`（家族差异已由 pages_for 携带：ceil 无界增长 / min 饱和后按 `tokens % len` 覆写，零分配）；ring 游标是派生量（`tokens % len`，索引组装时算），不入状态。** manager 对类型（full/csa/state/swa）与家族零感知；`family()` 仅剩一处用途——第 5 步策略**只读**（判断哪些池需要边界 checkpoint），不塑形任何数据结构。

- **KvPageTable**：`(序列 × 类型)` 进度 = **两份真相**——逻辑进度 `tokens`（缓存到的 token 数；rolling 型从页数推不出来，必须自持）+ 物化进度（每池一个**填充序**的 `Vec<Page>`，Append 读作 token 序、Rolling 读作 ring 序，同一形态两种解释）。对外展示 `tokens()`：调度水位、驱逐成本、索引组装的游标（`tokens % len`）都读它；
- **`reserve(state, backing, n)`**：状态自持进度，无 `t` 参数——`end = tokens + n`；统一循环（`pages_for(end) → 与 owned 做差 → 只分配 delta`）；**all-or-nothing**：tokens 只在全部池成功后推进，失败的 reserve 原样重试即覆盖同一区间（已分配的池 delta=0）；幂等；
- 预留扩展点：prefix 命中（ref++ 进 owned 列表，同一位置）；滚动族边界 checkpoint（第 5 步）。

## 待确认

1. （第 3 步）两种 OOM 是否拆成不同错误变体（让调度免重试即可区分"驱逐可解 / 需扩容"）？
2. （第 3 步）free list 发放顺序：LIFO（刚释放优先复用，局部性好）还是顺序填充（地址紧凑）？——倾向 LIFO 并写成接口承诺，供 swap/驱逐策略依赖。
3. （第 2 步）TokenMajor 的非标 token stride——GPU 对照测试（`kv-cache-options.md` 钉子清单）。
