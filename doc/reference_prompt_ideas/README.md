# Reference Prompt 新想法整理

## 总体判断

这批想法可以收敛成一条主线：

```text
Reference 不应无条件注入 query feature。
Reference 应先转成文本约束下的空间提示 / 相似度热力图 / 候选先验，
再由 BiomedParse 原有文本和 decoder 能力进行验证与细化。
```

当前最值得讨论的主方法方向：

```text
Text-guided Domain-robust Reference Correspondence
```

中文可以叫：

```text
文本引导的跨域参考语义匹配
```

## 文档索引

| 文档 | 核心问题 | 当前结论 |
|---|---|---|
| [ref如何指导分割.md](ref如何指导分割.md) | reference 最终应该变成什么进入模型 | 优先转成 text-conditioned similarity prior / dense prompt，而不是直接改 query res5 |
| [热力图.md](热力图.md) | reference-query 相似度图是否有价值 | 相似度图本身不是创新，创新在文本约束、多尺度、2.5D 和 BiomedParse 接入 |
| [ref提高召回.md](ref提高召回.md) | reference 最先应该改善什么指标 | reference 更适合做高召回候选生成器，再用文本和 3D 约束压假阳性 |
| [提高dice.md](提高dice.md) | reference 如何真正提高 Dice | 必须引入边界、局部结构、前景背景对比或 decoder 级 refinement |
| [wrong ref.md](wrong ref.md) | wrong reference 应如何训练 | wrong ref 不参与主分割监督，只用于 ranking、gate suppression 和消融 |
| [多ref.md](多ref.md) | 多 reference 是否是创新 | 多 ref 本身不是创新，可靠性感知聚合才有价值 |
| [ref位置vs外观平衡.md](ref位置vs外观平衡.md) | 位置先验和外观先验如何平衡 | 用 fixedness/mobility 统计决定位置和外观权重，肿瘤类位置权重要低 |
| [设备差异的影响.md](设备差异的影响.md) | reference matching 是否会匹配设备风格 | 需要文本锚点、特征标准化、域不变投影和跨域 reference 消融 |

## 2026-06-26 新增实证结果

已完成两项与新方案直接相关的分析。

### 多 Reference 检索可视化

输出目录：

```text
BiomedParse_runtime/eval_outputs/multi_ref_retrieval_20260626/
```

结论：

```text
1. 成功生成 25 个数据集的 10-reference 可视化。
2. 检索必须先用 text/class 过滤，否则 reference 语义会跑偏。
3. 整图 GAP 检索可作为正式可用检索方式，但只能保证整体相似，不保证目标区域最相似。
```

### Reference 位置稳定性分析

输出目录：

```text
BiomedParse_runtime/eval_outputs/reference_spatial_stability_20260626/
```

统计结果：

```text
fixed-position: 2
mixed: 18
mobile/variable: 5
```

结论：

```text
BraTS 肿瘤类属于 mobile/variable，不能强用位置热力图。
多数器官类是 mixed，XY 位置有价值，但 Z 和尺寸变化明显。
后续 heatmap 应拆成 appearance prior 和 position prior，并按 fixedness/mobility 动态加权。
```

## 推荐讨论顺序

1. 先讨论 [ref如何指导分割.md](ref如何指导分割.md)：决定 reference 进入 BiomedParse 的主路径。
2. 再讨论 [热力图.md](热力图.md)：决定第一版实现是否走 similarity prior。
3. 再讨论 [ref提高召回.md](ref提高召回.md) 和 [提高dice.md](提高dice.md)：明确优化目标是 F1、Dice，还是分阶段做。
4. 最后讨论 [wrong ref.md](wrong ref.md)、[多ref.md](多ref.md)、[设备差异的影响.md](设备差异的影响.md)：决定训练协议和论文消融。

## 最小可执行实验版本

建议第一版不要再做直接 dense cross-attention，而做：

```text
Reference image + mask
        ↓
foreground / background / boundary prototypes

Text prompt
        ↓
text embedding

Query image
        ↓
multi-scale features

Text-conditioned reference prototypes
        ↓
query-reference appearance heatmap
        ↓
position prior heatmap
        ↓
fixedness / mobility adaptive fusion
        ↓
logit-level fusion / candidate generation
        ↓
BiomedParse output
```

最小实验条件：

```text
1. text-only
2. reference heatmap only
3. text-conditioned reference heatmap
4. fg-bg contrast
5. boundary-aware version
6. full version
```

reference 对照：

```text
correct reference
wrong reference
random reference
no reference
```

指标：

```text
Dice
lesion-level recall
lesion-level precision
lesion-level F1
FP/case
DSC-TP
boundary F1 / HD95
```

## 当前最关键的判断

如果第一版 heatmap / candidate 方法能做到：

```text
correct reference > text-only
wrong/random reference ≈ text-only 或更差
```

说明 reference 语义开始有效。

如果结果仍然是：

```text
correct reference 提升
wrong/random reference 也提升
```

说明 reference 仍主要是 recall trigger，还没有解决语义对齐问题。

如果：

```text
recall 提升但 Dice 下降
```

说明需要优先加候选过滤、前景背景对比和 boundary-aware refinement。
