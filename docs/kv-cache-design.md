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
- 读数：`base / va_bytes / granularity / map_unit_bytes / committed_bytes`（水位供第 5 步）。

参考锚点：SGLang `KvVmmArena`（80 GB 卡 reserve 256 GiB VA）、PyTorch `ExpandableSegment`（reserve ≈ 整卡物理的 VA，物理按固定页逐页映射）——与本决策同构。

## 第 2 步：条目语义与地址布局——接口 review 中

**决策：对外统一 token 坐标，page 是内部概念；类型 = 一个 CacheSpec——家族 = 具体类型（无独立生命周期标签），共两个实现。** 上层语言只有三句：类型是什么（一个 CacheSpec）、要多大（容量）、对哪个 token 区间分配/释放。

**CacheSpec 接口面**（五个方法，全部从具体类型派生）：

- **`pages_for(seq_len)`**——换算行为。`seq_len` 是**累计长度（目标状态）而非增量**（尾页算术要求：16 token 页已有 4 个，新增 2 个 → 0 新页）。Append = `ceil(seq_len / page_tokens)`；Rolling = `min(ceil(seq_len / page_tokens), ratio)`（ring 以页计，饱和后覆写零分配）；
- **`parts()` / `layers()`**——构成清单：`parts` 是**一个语义单元**的 `PartSpec { shape, dtype }`（`shape` = 一个语义单元的完整形状，外层在前：K/V `[kv_heads, head_dim]`、GDN SSM state `[v_heads, k_dim, v_dim]`、conv state `[conv_dim, kernel−1]`）、跨 `layers` 同构复制（层异构 = 拆成多个 spec/池，与量子分离规则一致）。一层内可多份但**必须同量子**——同分配同释放同寻址，如 K/V、state 的 conv+SSM 两张量、数据+scale 表；**量子不同的如 fine KV 与压缩历史必须拆成两个 spec/两个池**，跨池协作归第 4 步。清单内存无关；存形状而非字节（kernel 的 strides 推导需要完整形状）；
- **`units_per_page()`**——**打包密度**（一页打包几个语义单元）：layout 构造需要的量，从 `page_tokens`/`ratio` 怎么推导是家族知识，屏蔽在接口以下（Append = page_tokens/ratio；Rolling 按子形态自定：swa 为 token 单位、state 为整格）；
- **`page_tokens()` / `layout()`**——两个粒度与铺法：**`ratio`（语义粒度）**= 物化边界（压缩 128 token 攒满才压、rolling 的淘汰窗口 token 数）；**`page_tokens`（分配粒度）**= 一页装多少 token（vLLM 的 block_size、HAL 的 page_size 参数——索引表刻度与最小分配单元），**压缩类必须为 ratio 的整数倍**（一页打包 k 个压缩单元）。铺法 `LayoutKind`（**声明**；池构造映射为运行期部署描述符 `Arc<dyn Layout>`，**每铺法一个实现、具体类型即铺法**——CacheSpec 同构原则，池/调用方零分支）：`LayerMajor`（默认；每 (layer,part) 一段连续区，页内 units 连续，NHD 原生）/ `TokenMajor`（一页 = 一段连续 record；页步长 = page_bytes，**非标 stride，待 GPU 验证**）。Layout trait 三面：`slices(page) -> Vec<Range>` = 页的**部署视图**（ensure/prewarm/swap 消费——LayerMajor 每 region 一片散列表、TokenMajor 单元素即单段，单拷贝快路径 = `len() == 1`，无变体可 match）；`operand(l,p)` = **统一寻址事实** `{offset, page_stride}`（`base + offset + page × page_stride`，ModelRunner 组参零分支）；`page_bytes()`。page 轴是运行期量，住在地址公式里，不进清单。

**家族差异最终形态：`Family { Append, Rolling }` 纯查询 + 池侧 match + 合并动词 `preserve`**：spec 只回答"这族数据 append-only 还是覆写"（纯查询、永不塑形数据）；池的 `preserve(pages, copier)` 是**唯一采纳动词**——按 family 选 **share**（Append：`retain`，页即历史、持有者只读，任意多持有者共享同一组页）或 **copy**（Rolling：持有者推进会**写**自己的 ring，拷贝才能既保源快照干净又保持有者私有）。**checkpoint / restore / prefix 命中三路消费同一个 fork**——restore(rolling)=拷贝快照正是正确性所在（恢复序列要写自己的 ring，绝不能与树共享页）；retain 退为 preserve 的 share 分支（私有）。演进轨迹：枚举→删（零消费者）→回→`preserve()` 吸收→1-bit 查询→**枚举 + 池 match + 合并**（最终：可读性优先，池里唯一一处二值分支——分叉空间本身二值）。纪律不变：spec 出语义事实、机械归机械的主人。

**两个实现（`CacheSpecCore` 组合）**：

- **`AppendCacheSpec { core }`**——增长族：数据即历史，prefix 天然可缓存、无需 checkpoint。`ratio` = 压缩粒度（1 = full、4/128 = csa）；`page_tokens` = k × ratio；
- **`RollingCacheSpec { core }`**——滚动族：ring 覆写，**边界（序列结束/驱逐/agent 下一轮/投机回滚）必须 checkpoint 当前 ring**，否则滚动信息丢失、prefix 复用失效（重算 = re-prefill）；快照 = 同 spec 的额外页。`ratio` = 淘汰窗口 token 数（1 = state、W = swa 的窗口大小），ring 跨 `ceil(ratio / page_tokens)` 页；**state 形态约定 `ratio = page_tokens = 1`**（token 轴退化，一页一个整序列格，家族的 units_per_page 由此统一为 `page_tokens`）；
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

**决策：类型表即裸池列表（`Vec<KvCachePool>`）；`KvPageTable` 与 `allocate_tokens_page` 家族盲——增长算术统一为 `delta = pages_for(end) − owned.len()`（家族差异已由 pages_for 携带：ceil 无界增长 / min 饱和后按 `tokens % len` 覆写，零分配）；ring 游标是派生量（`tokens % len`，索引组装时算），不入状态。** manager 对类型（full/csa/state/swa）与家族零感知；家族判别随家族盲重构移除（见第 2 步），第 5 步策略需要时按显式演化扩 trait。

- **KvPageTable**：`(序列 × 类型)` 进度 = **两份真相**——逻辑进度 `tokens`（缓存到的 token 数；rolling 型从页数推不出来，必须自持）+ 物化进度（每池一个**填充序**的 `Vec<Page>`，Append 读作 token 序、Rolling 读作 ring 序，同一形态两种解释）。对外展示 `tokens()`：调度水位、驱逐成本、索引组装的游标（`tokens % len`）都读它；
- **`allocate_tokens_page(state, n)`**：状态自持进度，无 `t` 参数——`end = tokens + n`；统一循环（`pages_for(end) → 与 owned 做差 → 只分配 delta`）；**all-or-nothing**：tokens 只在全部池成功后推进，失败的 reserve 原样重试即覆盖同一区间（已分配的池 delta=0）；幂等；
- **`release_tokens_page(state)`**：allocate_tokens_page 的对偶，同样家族盲——每池 owned → `pool.free`（页 refs−−、单元归还 via vmm.release），归零出账；物理回收是调度层独立的 reclaim 调用；
- **`checkpoint(state, prev, copier) / restore(cp, state, copier) / drop_checkpoint(cp)`**：边界快照三动词（`Checkpoint` 句柄 = 每池页集 + **每池深度**，前缀树只持最新句柄——每次 checkpoint 消耗前代）。**逐池节奏 + 一致性约束**：manager 读每池的 `checkpoint_gap`（spec 数据：拷贝频率 vs 重放长度的权衡），深度增量达到 gap 才刷新、否则**携带**前代快照（move）；刷新池先 free 被替代的旧集合。**rolling 池的 gap 必须一致**——快照是实况、不可回溯：不等但可约时 LCM 点仍正确（各池快照在 LCM(gaps) 处重合、联合恢复可用），但细池在 LCM 之间的快照是**死重量**（联合点被粗池拖住、细池无法回退）——相等既保正确又免浪费；append 池无此约束（页稳定、任意深度可截断），gap=0 自由漂移。**网格纪律（上层策略，全链对齐）**：`L = LCM(各池 page_tokens)`——pt 为 ratio 倍数 ⟹ L 也是实化边界倍数（csa 的 in-flight 单元页问题随之消失）；**chunk 大小 = L 的倍数**（prefill 每个落盘点在网格上，chunk 边界快照全池整页精确）；rolling 的 gap 刷新只在网格深度触发（decode 扫过每个深度，网格点规律出现）。**唯一残留**：不受控边界（轮末/驱逐）天然离格——rolling 打在实际深度（实况不可回溯），append 跨界尾页**不共享、尾段重算**（≤ page_tokens token，vLLM 同款——尾页拷贝/粒度阶梯均不需要）。两路都走合并动词 `pool.preserve`（family match：share/copy），引擎提供同一 copier。**restore 联合恢复点 r' = min(各池深度)**——网格纪律下快照都在网格上，append 截到 rolling 深度是整页精确截断（无尾页）。引擎随后**重放 [r'..matched]**（rolling 池只需 token id，KV 由 append 池命中提供）。**【第 4 步 checkpoint 定稿】每池打点粒度独立**（机制：per-pool `checkpoint_gap`）；**当前策略**：上层把频率约束到 rolling 公共值（各池 gap 的 LCM），复用取**全池一致 checkpoint 点**（min 直通、重放区间统一 `[r'..matched]`）；**未来演化**：每池**复用深度独立**（r_i per pool，各池各自补算缺口——append = KV 重算、rolling = state 重放，各自的节省独立结算）——其**档 1 已内建**（append 走页命中通道复用到 matched、rolling 走 checkpoint 通道到 r'——**注意复用的准确含义**：只有 **KV 读命中**分池成立（后续 attention 读前缀），forward 计算是全局一份（重放段过全层，顺带重写尾段 KV 幂等——与社区页对齐匹配同款：matched 130 实际落 128，碎片不值得救）；真正分账的是 full 池的风险敞口（前缀不在缓存就得全量重算）与 rolling 池的 `[0..r')` state scan），**档 2**（任意 r_i，树槽部分失效时 append 补算才值得）是第 5 步树组件的自由度；drop_checkpoint 消耗句柄防双删；
- **`pool.retain(pages)`**：获取已分配页（refs+1 + ensure、零分配）——前缀命中与快照恢复的公共入口，预留扩展点的首个兑现；
- **前缀缓存接缝（prefix seam）**：manager 对前缀结构（链式 hash / radix tree）**完全不感知**——只提供四动词 over 不透明句柄 `PrefixSegment`：`save_segment(state, span)`（前缀组件插节点时把**一段 token** 的页存进节点载荷，家族盲——每池问 spec 的 `get_segment_payload(span, tokens) -> (pages, valid)`：append 持有**本段内写满的页**（页归属于写满它的节点，节点边界可任意、永不持半页），`valid` = 终点落在 `page_tokens` 整数倍；rolling 仅在 cadence 点且为实况前沿时存整环快照。载荷与有效性分开记——append 节点可能有页但无效）、`find_reuse_depth(path) -> ReuseFrontier`（manager 沿路径读各节点载荷，算出 `per_pool()`（每池可复用深度 = 路径上该池 `valid` 的最深节点终点，0 = 无；统一规则、不分家族）与 `joint()`（= 所有池都 `valid` 的最深节点终点，即各池 checkpoint 单元的重合点，0 = 冷启动）；确定性读、无策略，故归 manager）、`restore_from_segments(path)`（取 `joint` 作联合点、填新账本 `tokens=r'`：append 拼路径共享、rolling 取终点恰为 r' 的节点快照拷贝）、`release_segment(seg)`（逐节点时消费句柄释放）。**拷贝自闭环、直连 HAL**：rolling 的 d2d 由 `pool.preserve` 内部完成——池在构造时被注入一条 `Arc<dyn Stream>`（调用方选流，今天默认流，将来专用拷贝流 + event 门控只是构造参数），按 `layout.slices` 加 `vmm.base()` 得绝对 VA，直接调 `Stream::copy_d2d`；**vmm 不参与**（拷贝是数据搬运、不是地址空间管理，vmm 只管 reserve/ensure/release/reclaim）；无 copier 闭包跨接缝（kernel 侧 `Stream::copy_d2d` 已提供：CUDA `cuMemcpyDtoDAsync`、CPU memcpy）。**依赖单向**（prefix → manager）：拓扑归前缀组件、页机制 + 复用深度数学归 manager；`PrefixSegment` 对前缀组件不透明（只读 `span()`）。**增量而非全量**：每节点只存本段贡献，连续节点零页重复；SGLang MambaRadixCache / Unified RadixCache = 本接缝的外部同构。**未来分池 adopt**（各池到各自 `per_pool[i]`、缺口分池重放）建在 `ReuseFrontier::per_pool` 上，需先把 `KvPageTable.tokens` 升级为逐池（rolling 深度不可从页恢复；发散是瞬态、重放后各池汇合到 matched，故推迟）。
- **前缀命中判据（当前联合策略）**：各池**按自己的 checkpoint 单元打点**（`checkpoint_unit()`：append 固定 = `page_tokens`，rolling = 可配 `checkpoint_gap`）；**仅当所有池都有可复用覆盖时才算命中**——`r'` = 路径上**所有池都有载荷**的最深节点终点（各池 cadence 的重合点，如 gap 32/48 → 96；上层 capture 没打在公倍数上的节点只有部分池有快照，不算联合点），找不到即 `r'=0` 冷启动。append 永不是瓶颈（页是 token 位置的函数、覆盖连续到 matched），只有 rolling 的稀疏快照限制深度。`ReuseFrontier` 同时给 `per_pool()`（每池数组）与 `joint()`（联合点）——当前用 joint 做联合命中，未来可改 reuse 规则做**分池独立复用**（append 到 matched、各 rolling 到各自快照、缺口分池重放），同一份数据不同边界数学。node 范围动态（radix 裂分 / 不规整 chunk），边界**可任意**（页归属写满它的节点，不切碎页、不重复记账）；对齐只决定能否作联合复用点——上层按各池 checkpoint 单元的公倍数切 chunk，rolling 的 gap 宜取 `L=LCM(append page_tokens)` 的倍数（否则其快照点上 append 永远不满页、快照用不上）。

## 待确认

1. （第 3 步）两种 OOM 是否拆成不同错误变体（让调度免重试即可区分"驱逐可解 / 需扩容"）？
2. （第 3 步）free list 发放顺序：LIFO（刚释放优先复用，局部性好）还是顺序填充（地址紧凑）？——倾向 LIFO 并写成接口承诺，供 swap/驱逐策略依赖。
3. （第 2 步）TokenMajor 的非标 token stride——GPU 对照测试（`kv-cache-options.md` 钉子清单）。
