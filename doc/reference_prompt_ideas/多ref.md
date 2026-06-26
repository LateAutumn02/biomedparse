# 多 Reference 聚合

## 核心判断

多 reference 本身不是创新。已有方法已经使用过：

```text
多个 reference prompt token 拼接
多个 task embedding 平均
top-k reference retrieval
multiple support mask propagation
```

真正有价值的问题是：

```text
多个 reference 的质量不同，如何动态决定每个 reference 的贡献。
```

因此创新点不应写成“使用多个 reference”，而应写成：

```text
reliability-aware multi-reference aggregation
```

## 为什么需要多 Reference

单个 reference 容易带来个体偏差：

```text
病灶大小不同
边界形态不同
增强模式不同
扫描设备不同
层面位置不同
```

多个 reference 可以覆盖同一目标的不同外观，尤其适合：

- 小病灶；
- 异质性肿瘤；
- 跨中心数据；
- 低频目标；
- 同一类别但形态变化大的结构。

## 现有多 Ref 的不足

常见做法：

```text
1. concat：多个 ref token 直接拼接
2. average：多个 ref embedding 等权平均
3. top-k：检索多个 ref 后直接输入模型
```

问题：

```text
好 reference 和坏 reference 地位相近。
ref 越多，可能引入越多噪声。
跨设备 / 跨协议 reference 可能拉低结果。
没有机制判断“这些 reference 是否一致支持当前候选”。
```

## 推荐结构

对每个 reference 独立产生：

```text
R_i: reference representation
S_i(x): query 上的相似度图
Q_i: reference reliability score
```

再做加权聚合：

```text
S_multi(x) = Σ_i w_i(x) * S_i(x)
```

其中：

```text
w_i(x) = softmax(Q_i + local_match_i(x))
```

如果目标是提高召回，可以用：

```text
S_recall(x) = max_i S_i(x)
```

如果目标是稳定 Dice，可以用：

```text
S_stable(x) = reliability-weighted sum
```

## Reference Reliability 的来源

`Q_i` 不应只来自全图余弦相似度。

建议组合：

```text
1. query-reference visual similarity
2. reference-text consistency
3. query-text consistency on activated regions
4. foreground-background contrast
5. modality / dataset compatibility
6. multi-reference agreement
7. reference mask area / shape plausibility
```

一个简单版本：

```text
Q_i =
  a * Sim_global(query, ref_i)
+ b * Sim_text(ref_i, text)
+ c * Agreement(S_i, {S_j})
- d * DomainGap(query, ref_i)
```

## 聚合策略

### 1. Mean

```text
S = mean(S_i)
```

作为 baseline。

缺点：

```text
会稀释只被少数 reference 匹配到的小病灶。
```

### 2. Max

```text
S = max_i S_i
```

适合高召回。

缺点：

```text
容易放大坏 reference 的假阳性。
```

### 3. Softmax Weighted

```text
S = Σ softmax(Q_i / τ) * S_i
```

适合作为主方法第一版。

### 4. Local Weighted

```text
S(x) = Σ softmax(Q_i(x) / τ) * S_i(x)
```

最合理，但实现复杂。它允许不同空间区域由不同 reference 主导。

## 失败保护

如果全部 reference 质量都低：

```text
max_i Q_i < threshold
```

则降低 reference 分支权重：

```text
L_final = L_text + γ * S_multi
γ -> 0
```

这比无条件注入 reference 更稳。

## 实验设计

必须比较：

```text
1. single top-1 reference
2. top-k mean
3. top-k max
4. top-k global reliability weighted
5. top-k local reliability weighted
6. oracle best reference
```

还要按 K 做曲线：

```text
K = 1, 3, 5, 10
```

理想情况：

```text
weighted top-k > top-1 > mean top-k
```

如果 top-k mean 下降，说明检索噪声明显；这和当前实验观察一致。

## 指标

```text
Dice
lesion-level recall
lesion-level precision
lesion-level F1
FP/case
correct-wrong gap
reference reliability calibration
```

还要看：

```text
high Q reference 是否真的带来更高 Dice / F1
low Q reference 是否被 gate 抑制
```

## 当前讨论点

1. 多 ref 第一版应该用 top-3 还是 top-5？
2. reliability score 是否需要监督，还是先用规则分数？
3. max 聚合是否只用于候选生成，weighted sum 用于最终融合？
4. 同一个病例多个切片能否同时作为 ref，还是必须病例去重？

## 当前结论

多 reference 值得做，但不要重复已有的 concat / average。

主张应是：

```text
多个 reference 覆盖目标外观变化；
可靠性感知聚合避免低质量 reference 造成负迁移；
当 reference 集合不可靠时退回 text-only。
```

## 2026-06-26 实证补充：10-Reference 可视化

已完成一轮多 reference 检索可视化，用于观察同一个 test prompt 下，整图向量检索出来的
reference 从最相似到最不像时是否仍然保持类别一致。

输出目录：

```text
BiomedParse_runtime/eval_outputs/multi_ref_retrieval_20260626/
```

每个成功数据集包含：

```text
multi_ref_quantile_grid.png
metadata.json
```

本轮成功生成 `25` 个数据集的 10-reference 可视化。检索规则是：

```text
1. 先用 text prompt / class_id 做硬过滤。
2. 只在同一数据集、同一 class_id 的训练 reference bank 内检索。
3. 用 query 整张 2.5D 图像的 BiomedParse FocalNet res5 GAP 向量做 cosine 排序。
4. 从 rank 最高到最低按比例抽 10 张 reference。
```

这个结果说明两点：

```text
1. text/class 过滤是必须的，否则最不像的 reference 可能跨语义类别。
2. 整图 GAP 检索能保证模态和大体结构相似，但不一定保证目标区域外观最相似。
```

因此多 ref 后续不能简单做 mean/top-k concat，而要加入 reference reliability。

## 多 Ref 的正式使用方式

推荐把 top-k reference 分成三层使用：

```text
top-1:
    最强单 ref baseline。

top-k global:
    用整图相似度、text consistency、mask plausibility 计算全局权重。

top-k local:
    每个 reference 生成自己的 query heatmap，再按局部响应和全局可靠性加权。
```

对应公式：

```text
S_i(x) = appearance_similarity(query_patch_x, ref_i_mask_prototype)

w_i(x) = softmax(
    a * global_similarity_i
  + b * text_consistency_i
  + c * local_match_i(x)
  - d * domain_gap_i
)

S_multi(x) = sum_i w_i(x) * S_i(x)
```

第一版不要直接让 `K=10` 全部进入 decoder。建议先做：

```text
K = 1, 3, 5, 10
aggregation = max / mean / global-weighted / local-weighted
```

需要重点观察：

```text
weighted top-k 是否高于 top-1
mean top-k 是否被坏 reference 拉低
max top-k 是否提高 recall 但增加 FP
correct top-k 是否明显优于 random/wrong top-k
```

## 和位置/外观平衡的关系

多 ref 不只是提高样本数量，也可以估计位置稳定性。

如果 top-k reference 的 mask centroid 很集中：

```text
position prior 权重可以提高。
```

如果 top-k reference 的 mask centroid 分散，但外观相似：

```text
appearance prior 权重应提高，position prior 降低。
```

因此多 ref 后续最好同时输出：

```text
1. 每个 ref 的 appearance heatmap
2. top-k mask centroid 分布
3. multi-ref agreement map
4. final weighted heatmap
```
