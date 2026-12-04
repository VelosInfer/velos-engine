# Prefix cache 开关与 OOM 重试

Prefix cache 用于跨请求复用已经计算的前缀，包括 Append KV 页去重和可选的 GDN/Rolling 状态快照。请求自身的 attention KV 和 GDN 当前状态由 KV manager 管理，关闭 prefix cache 后仍保留。

## 启动配置

默认保持开启，可以显式使用以下参数：

```bash
vllm-server <model_dir> --weights-dir <manifest_dir> --mode graph \
  --enable-prefix-caching

vllm-server <model_dir> --weights-dir <manifest_dir> --mode graph \
  --no-enable-prefix-caching
```

对应 API 为 `EngineConfig.enable_prefix_caching`，以及底层 `KvContext::with_prefix_caching(bool)`。这是启动配置，修改服务参数后需要重启。

关闭后：

- 前缀查询直接返回 miss，不创建或遍历 namespace 树。
- 不发布前缀，不做跨请求的 Append 页去重，不创建 Rolling/GDN 快照。
- 不为快照预留容量；`prefix_state_slots` 在关闭模式下不参与容量计算。
- 请求仍正常分配、使用和释放私有 KV/GDN 状态；Graph padding 的持有页不受影响。
- 物理 OOM 时仍允许回收无引用的物理 backing 并重试。

`--prefix-state-slots 0` 只关闭 Rolling 状态快照，仍保留 prefix 查询与 Append 去重，不能代替 `--no-enable-prefix-caching`。

Namespace 用于隔离模型版本、adapter、位置编码等 KV 语义。测试是否禁用前缀复用时直接关闭 prefix cache，无需为每个请求制造新 namespace。

## 为什么修改 OOM 上限计算

旧实现每次 `grow()` 或 prefix restore 都提前计算 `prefixes.num_nodes() + 2`，以限定物理分配失败后的回收重试次数。`num_nodes()` 会遍历全部 namespace 的 prefix 树，还会为存活节点收集临时 Vec。

该上限只对 OOM 有意义。成功分配、包括不需要新增物理页的 decode，不应付出全树扫描成本。

现在先尝试分配或恢复：

1. 成功立即返回，不统计 prefix 节点。
2. 第一次收到物理 `OutOfMemory` 后才计算并保存重试预算。
3. 先 reclaim；仍不足时按现有策略驱逐可释放的 prefix 叶子，再尝试分配。
4. 达到预算或无法回收时返回 `NoCapacity`，避免无限循环。

开启 prefix cache 时预算仍是节点数加 2，包含已经失败的初始尝试；关闭时没有 prefix 叶子，预算为 2 次分配尝试。Prefix restore 继续保护自身依赖的来源节点，不能在回收时驱逐它们。

## 行为验证

测试覆盖默认启用的前缀恢复、禁用后同 namespace 重复请求完整重算、页面释放及容量复用、Graph 持有页、无效 hit、未完成提交、poison 后的存储隔离，以及真实 VMM 部分映射失败后的有限重试和来源快照保护。

用于性能比较时，两边采用相同 prompt、采样参数、Graph 配置和 prefix cache 设置，并核对实际 prefill 计算量；不把 namespace 历史压力混入普通服务吞吐。
