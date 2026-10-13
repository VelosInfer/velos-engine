# KV Cache 设计（分步确认稿）

> 一次写一步，尾部列待确认项；确认后固化，再写下一步。
> **当前：第 1 步已固化（接口：`src/kv_cache/vmm.rs`）；第 2–4 步与接口骨架（`src/kv_cache/`，函数体 `todo!()` 待填）同步——接口 review 中。**
> 调研依据见 `kv-cache-options.md`。

**术语**：**MappingUnit（映射单元）** = 物理 commit/unmap 的单位（driver 侧，granularity 倍数）；**Page（页）** = 池的分配与记账单位（`page_tokens` 个 token、`page_bytes` 字节；页住在映射单元**内部**——压缩页是 sub-granularity，做不到页与物理提交 1:1）；**CacheSpec** = 一类缓存的"数据 + 行为接口"（差异屏蔽在接口以下）；**CacheSpecCore** = 共享数据（ratio / page_tokens / layers / parts / layout），组合形式的"父类"。

## 全局不变量

地址永不移动；物理按需增长；映射单元大小 init 定死；上限可配；失败可恢复（触发驱逐，不崩溃）。

## 第 1 步：物理层（VMM）——已固化

**决策：地址与物理分两步管理——`reserve` 只锁地址，`commit` 才占物理。** 多类型 cache 各自按需增长、增长/回收不动地址（graph 友好）、物理不足是可恢复信号而非崩溃。

> graph 为什么免疫 unmap：kernel 只认 base/strides/索引表 buffer 地址（全是 VA，unmap 不改任何地址）；块的位置编码在索引表**内容**里，是数据不是指针。unmap 的约束是**可读性**而非稳定性——由"live 单元不回收、回收块退出分配"保证索引表里永远不出现无背衬的块。map/unmap 为 host 侧调用，只在调度边界发生、绝不进 capture 区间。

规则：

- **预留区**：每种 cache 类型一段，**尺寸由上层按需定义（提供定义接口）**，init 一次性 reserve；起始地址此后永不改变、生命周期内不释放。
- **超订 = VA 缓冲**：上限可超过物理，目的是给各类型足够的地址余量，**保证范围互不交叉、永不重划**——真正的容量仲裁者是物理。
- **MappingUnit**：大小**由上层按需定义（同一接口）**，以 granularity 的**倍数**表达（构造即对齐，无取整）；init 定死、运行期不变；只落在预留区的固定网格上。
- **增长**：后备不足时映射新 MappingUnit，失败可恢复（上层驱逐后重试）。
- **回收**：空单元 unmap 归还物理，任何类型可再取（跨类型互换）。物理层只提供按 VA 区间回收的原语；**回收频率与防颠簸归调度层**；物理记账（配额/水位）同样归上层。

接口（`src/kv_cache/vmm.rs`，骨架）：**一池一个 `VmmManager`**，全部包住同一个 `DeviceContext` 的 VMM（借出语义，按调用重借；driver 的 unsafe 止于此层）。**调用者只感知虚拟地址**，经由一对**获取/归还协议**：

- `new(ctx, va_bytes, granularity_multiple)`——**定义接口**，两个尺寸：预留的 VA 大小（可超订；池的页容量由此**推导** = va_bytes / page_bytes——VA 是输入，容量是导出）；映射单元 = granularity_multiple × granularity。new 只锁地址、零物理（预暖独立走 premap）；
- `premap(offset, bytes)`——**无持有的预暖**：映射区间相交的未映射单元，refs 全留 0（无配对义务）；落成"从未用过"（heat=MAX，回收排最后——压力不会悄悄撤销预暖）。**预暖位置是调用方的布局知识**：LayerMajor 下早期页是每 region 开头的**条纹**（页是竖切，从 0 连续会全落 layer 0），TokenMajor 是连续前缀——条纹算术在 `pool.prewarm(budget)`（Layout 的唯一主人）。保底物理量是调度层策略（reclaim target = committed − floor）；
- `ensure(offset, bytes)`——**获取**：区间**相交**的每个单元——未映射则分配物理并映射，然后 refs +1（跨单元边界即获取多个）。每次获取必须由同一持有者配对一次 release，否则物理泄漏；
- `release(offset, bytes)`——**归还**：相交单元 refs −1，纯记账零 driver 调用；归零即成为回收候选；
- `reclaim(target_bytes)`——**回收**：扫零引用单元，unmap + free 物理到满足目标量为止（整格是不可分割的释放量子；归还的字节任何池可再取——跨类型互换）。**扫描序 = 按热度戳，最冷的先回收**（Cell 三字段：block / refs / heat——heat = 引用计数归零时刻的时钟戳，越大越热：刚空的单元是 LIFO free 链头、复用概率最高，天然避开；0→1→0 快速循环重盖戳（证明活性）；从未用过的单元 heat = MAX 排最后——那是预提交的增长跑道，回收等于撤销预提交）。频率与防颠簸归调度层；
- 单元引用计数就是回收判据：refs > 0 = 有持有者（序列页表/前缀树节点），永不回收；refs = 0 = 无人能寻址该 VA（kernel 只读索引表中的页，只有持有者放页进表）→ unmap 安全。debug 断言配对纪律（漏 release = 泄漏·安全向；多 release = 提前 unmap·崩溃向）；
- 读数：`base / va_bytes / granularity / unit_bytes / committed_bytes`（水位供第 5 步）。

参考锚点：SGLang `KvVmmArena`（80 GB 卡 reserve 256 GiB VA）、PyTorch `ExpandableSegment`（reserve ≈ 整卡物理的 VA，物理按固定页逐页映射）——与本决策同构。

## 第 2 步：条目语义与地址布局——接口 review 中

**决策：对外统一 token 坐标，page 是内部概念；类型 = 一个 CacheSpec——家族 = 具体类型（无独立生命周期标签），共两个实现。** 上层语言只有三句：类型是什么（一个 CacheSpec）、要多大（容量）、对哪个 token 区间分配/释放。

**CacheSpec 接口面**（五个方法，全部从具体类型派生）：

- **`pages_for(seq_len)`**——换算行为。`seq_len` 是**累计长度（目标状态）而非增量**（尾页算术要求：16 token 页已有 4 个，新增 2 个 → 0 新页）。Append = `ceil(seq_len / page_tokens)`；Rolling = `min(ceil(seq_len / page_tokens), ratio)`（ring 以页计，饱和后覆写零分配）；
- **`parts()` / `layers()`**——构成清单：`parts` 是**一个语义单元**的 `PartSpec { heads, head_dim, dtype }`、跨 `layers` 同构复制（层异构 = 拆成多个 spec/池，与量子分离规则一致）。一层内可多份但**必须同量子**——同分配同释放同寻址，如 K/V、state 的 conv+SSM 两张量、数据+scale 表；**量子不同的如 fine KV 与压缩历史必须拆成两个 spec/两个池**，跨池协作归第 4 步。清单内存无关；存形状而非字节（kernel 的 NHD strides 推导需要 heads/head_dim）；
- **`units_per_page()`**——**打包密度**（一页打包几个语义单元）：layout 构造需要的量，从 `page_tokens`/`ratio` 怎么推导是家族知识，屏蔽在接口以下（Append = page_tokens/ratio；Rolling 按子形态自定：swa 为 token 单位、state 为整格）；
- **`page_tokens()` / `layout()`**——两个粒度与铺法：**`ratio`（语义粒度）**= 物化边界（压缩 128 token 攒满才压、rolling 的 ring 页数）；**`page_tokens`（分配粒度）**= 一页装多少 token（vLLM 的 block_size、HAL 的 page_size 参数——索引表刻度与最小分配单元），**压缩类必须为 ratio 的整数倍**（一页打包 k 个压缩单元）。铺法 `LayoutKind`（**声明**；池构造映射为运行期部署描述符 `Arc<dyn Layout>`，**每铺法一个实现、具体类型即铺法**——CacheSpec 同构原则，池/调用方零分支）：`LayerMajor`（默认；每 (layer,part) 一段连续区，页内 units 连续，NHD 原生）/ `TokenMajor`（一页 = 一段连续 record；页步长 = page_bytes，**非标 stride，待 GPU 验证**）。Layout trait 三面：`slices(page) -> Vec<Range>` = 页的**部署视图**（ensure/prewarm/swap 消费——LayerMajor 每 region 一片散列表、TokenMajor 单元素即单段，单拷贝快路径 = `len() == 1`，无变体可 match）；`operand(l,p)` = **统一寻址事实** `{offset, page_stride}`（`base + offset + page × page_stride`，ModelRunner 组参零分支）；`page_bytes()`。page 轴是运行期量，住在地址公式里，不进清单。

**家族判别不设接口**：家族 = 具体类型（`AppendCacheSpec`/`RollingCacheSpec` 名字即家族），原 `family()` 方法随家族盲重构移除——账本分派已统一（见第 4 步），当前零消费者；第 5 步策略若需判别（哪些池边界 checkpoint、索引组装的 ring 解释），按开闭承诺扩 trait 方法（显式演化的既定路径），参数零重复的原则不变。

**两个实现（`CacheSpecCore` 组合）**：

- **`AppendCacheSpec { core }`**——增长族：数据即历史，prefix 天然可缓存、无需 checkpoint。`ratio` = 压缩粒度（1 = full、4/128 = csa）；`page_tokens` = k × ratio；
- **`RollingCacheSpec { core }`**——滚动族：ring 覆写，**边界（序列结束/驱逐/agent 下一轮/投机回滚）必须 checkpoint 当前 ring**，否则滚动信息丢失、prefix 复用失效（重算 = re-prefill）；快照 = 同 spec 的额外页。`ratio` = ring 页数（1 = state、W/page_tokens = swa 的 W token 窗口）；**state 形态约定 `page_tokens = 1`**（token 轴退化，一页一个整序列格；亦是与单页环 swa 的区分——两者 ratio 都为 1，家族的 units_per_page 由此统一为 `page_tokens`）；
- **`CacheSpecCore { ratio, page_tokens, layers, parts, layout }`**——共享数据，公共访问器只写一次。

**规则：**

- 容量声明：token 派生类型用 token 数（推导页数）；state 型用序列数（与上下文长度无关）；
- 每类型一段预留区（第 1 步，`VmmManager::new` 的 va_bytes 输入），页数上限 = va_bytes / page_bytes（**推导——VA 是输入，容量是导出**）；布局与字节对上不可见；
- 索引表是唯一寻址通道：kernel = base + 页索引 × stride；索引表 buffer 地址 init 固定、内容每步更新；
- **page 的可见范围**：page 是"池—页表—调度记账"的内部货币；对模型/attention 层不可见，它只见 token 区间。

## 第 3 步：KVCachePool 抽象——接口 review 中

**决策：池经 spec 接口纯委托，运行期零类型分支——连换算的 match 都在 spec 实现里，池不感知下面是 full、compressed 还是 state。**

| | 拥有 | 不拥有 |
|---|---|---|
| **池（统一抽象，一份）** | 自己的 `VmmManager`（第 1 步，一池一份）；页状态与 free 链**合一**（侵入式：`Free { next }` 穿过 state 数组，无第二份 free 结构——"Free"与"在链上"是同一事实）；未流通页不设状态——激活游标 `activated` 一个整数（激活按序、从不回归，旧 `Unbacked` 变体恒为数组后缀，一个游标全表达）；部署描述符 `Arc<dyn Layout>`（每铺法一个实现，构造期经 `build_layout` 一次性分派，运行期零分支——页部署视图 + 统一 operand）；换算（纯委托 spec 接口） | 任何类型知识；任何单元知识（网格/对齐/块句柄/单元计数全在 vmm 内——池只说页与 VA 区间）；何时要多少页（第 4 步的（序列 × 类型）账本矩阵） |

规则：

- **开闭承诺**：新缓存类型 = 新增一个 spec 实现（新文件），池零改动；接口扩方法（四方法装不下的新维度）是显式演化的最后手段；
- **alloc/free 是纯记账**：只动 free list 与页 refs，热路径零 driver 调用（free 的 `release` 也是纯计数）；driver 只出现在增长（ensure 内映射）与回收（reclaim）两个低频入口；
- **背衬联动**：获取（alloc 复用与激活、prefix 命中）一律走 `ensure`——vmm 缺映射则映射、已映射则 refs+1；页可用 ⇔ 持有者已 ensure（配对纪律见第 1 步）；
- **两级粒度**：page（池的分配/记账单位，page_bytes 物理占用）住在 MappingUnit（driver 提交单位，granularity 倍数）**内部**——压缩页是 sub-granularity，做不到页与物理提交 1:1；
- **OOM 两义**：物理不足（驱逐可解）与页容量用尽（扩容才能解）都返回可恢复错误，调用方以重试区分；
- **两级引用计数**：页级 `Allocated { refs }`（池）答"这页谁在用"——归零才回 free list；单元级 refs（vmm）答"这格空没空"——归零才可回收。同一持有者事件的两种聚合，持有者（活跃序列 / 前缀树节点）两级都不区分身份只数数；每池独立；
- **spec 是共享句柄**：池持 `Arc<dyn CacheSpec>`，`pool.spec()` 克隆出去给任何需要推导的一方（kernel 参数、预算）——owned 句柄，与 `&mut pool` 操作零借用冲突。

## 第 4 步：KvCacheManager——接口 review 中

**决策：类型表即裸池列表（`Vec<KvCachePool>`）；`KvPageTable` 与 `reserve` 家族盲——增长算术统一为 `delta = pages_for(end) − owned.len()`（家族差异已由 pages_for 携带：ceil 无界增长 / min 饱和后按 `tokens % len` 覆写，零分配）；ring 游标是派生量（`tokens % len`，索引组装时算），不入状态。** manager 对类型（full/csa/state/swa）与家族零感知；家族判别随家族盲重构移除（见第 2 步），第 5 步策略需要时按显式演化扩 trait。

- **KvPageTable**：`(序列 × 类型)` 进度 = **两份真相**——逻辑进度 `tokens`（缓存到的 token 数；rolling 型从页数推不出来，必须自持）+ 物化进度（每池一个**填充序**的 `Vec<Page>`，Append 读作 token 序、Rolling 读作 ring 序，同一形态两种解释）。对外展示 `tokens()`：调度水位、驱逐成本、索引组装的游标（`tokens % len`）都读它；
- **`reserve(state, n)`**：状态自持进度，无 `t` 参数——`end = tokens + n`；统一循环（`pages_for(end) → 与 owned 做差 → 只分配 delta`）；**all-or-nothing**：tokens 只在全部池成功后推进，失败的 reserve 原样重试即覆盖同一区间（已分配的池 delta=0）；幂等；
- **`release(state)`**：reserve 的对偶，同样家族盲——每池 owned → `pool.free`（页 refs−−、单元归还 via vmm.release），归零出账；物理回收是调度层独立的 reclaim 调用；
- 预留扩展点：prefix 命中（页 ref++ + 单元 `ensure` 获取，进 owned 列表同一位置）；滚动族边界 checkpoint（release 前必须跑的第 5 步策略——否则窗口历史丢失）。

## 待确认

1. （第 3 步）两种 OOM 是否拆成不同错误变体（让调度免重试即可区分"驱逐可解 / 需扩容"）？
2. （第 3 步）free list 发放顺序：LIFO（刚释放优先复用，局部性好）还是顺序填充（地址紧凑）？——倾向 LIFO 并写成接口承诺，供 swap/驱逐策略依赖。
3. （第 2 步）TokenMajor 的非标 token stride——GPU 对照测试（`kv-cache-options.md` 钉子清单）。
