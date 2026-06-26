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
| [ref位置vs外观平衡.md](ref位置vs外观平衡.md) | 位置先验和外观先验如何平衡 | 用动态 gate 在 position prior 和 appearance prior 之间自适应分配权重 |
| [设备差异的影响.md](设备差异的影响.md) | reference matching 是否会匹配设备风格 | 需要文本锚点、特征标准化、域不变投影和跨域 reference 消融 |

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
query-reference similarity heatmap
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
