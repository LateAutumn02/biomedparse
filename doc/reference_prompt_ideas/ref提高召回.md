# Reference 分支应优先提高召回

## 核心判断

Reference 最自然的价值不是直接画出精细边界，而是：

```text
把原始 BiomedParse 漏掉的疑似目标候选找出来。
```

换句话说：

```text
Text-only BiomedParse：负责语义和较稳定轮廓，但容易漏小病灶。
Reference 分支：负责根据视觉示例触发候选，提高 recall。
```

如果 reference 只提高 recall，同时带来大量 false positives，F1 不一定提高。因此 reference 分支后面必须有候选验证和过滤。

## 当前实验现象的解释

此前结果里出现过：

```text
F1 上升
Dice 不稳定或下降
wrong reference 也能提升
```

这说明 reference 可能学到的是：

```text
看到 reference 后，输出更积极，召回更多疑似区域。
```

但它还没有稳定学到：

```text
只根据正确 reference 找对应目标，并压制错误 reference。
```

因此，下一版不应把 reference 描述为“直接提升分割精度”，而应先定位为：

```text
高召回候选生成器。
```

## Reference 如何提高 Recall

### 1. 生成相似度热力图

从 reference mask 内提取目标 prototypes：

```text
Ref image + Ref mask
        ↓
foreground / local / boundary prototypes
```

与 query feature 逐位置匹配：

```text
P_ref × F_q(x)
        ↓
S_ref(x)
```

`S_ref(x)` 不直接作为最终 mask，而是作为候选热力图。

### 2. 多 Reference 取 max / softmax 聚合

多个 reference 可能覆盖不同外观：

```text
Ref1: 小病灶
Ref2: 边缘强化
Ref3: 低对比度病灶
```

如果简单平均：

```text
S = mean(S1, S2, S3)
```

局部只被一个 reference 强匹配时，响应会被稀释。

更适合召回的是：

```text
S_recall(x) = max_i S_i(x)
```

或者：

```text
S_recall(x) = softmax_weighted_sum(S_i)
```

含义：

```text
只要有一个可靠 reference 认为这里像目标，就先保留为候选。
```

### 3. 生成候选点或候选 query

从相似度热力图中提取局部峰值：

```text
S_recall(x)
        ↓
local maxima
        ↓
candidate centers
```

这些候选可以转成：

- decoder extra queries；
- dense prompts；
- ROI crops；
- 候选中心点；
- 3D connected components 的种子。

这样 reference 分支能主动提出：

```text
这里可能有目标，请 BiomedParse 再检查。
```

## 如何避免 F1 被假阳性拖垮

### 1. 文本语义验证

候选需要同时满足：

```text
像 reference 目标
也像 text prompt 描述的目标
```

候选分数：

```text
Score(x) = S_ref_query(x) * S_query_text(x) * Q_ref_text
```

### 2. 前景背景对比

从 reference 中提取：

```text
P_fg = mask 内目标 prototype
P_bg = mask 外邻近背景 prototype
```

候选分数：

```text
S(x) = sim(F_q(x), P_fg) - sim(F_q(x), P_bg)
```

这样可以减少正常高信号、血管、伪影等假阳性。

### 3. 3D 连续性验证

病灶通常不是单切片孤立噪声。

候选过滤：

```text
z-1, z, z+1 是否有空间邻近响应
3D 连通域体积是否合理
跨切片持续长度是否合理
```

这直接对应 lesion-level precision / F1。

### 4. 候选级分类头

对每个 3D 候选提取特征：

```text
image local feature
text similarity
reference similarity
candidate volume / shape
slice continuity
multi-reference agreement
```

输出：

```text
lesion confidence
```

最终按候选级置信度保留或删除，而不是只调像素阈值。

## 推荐框架

```text
Query image + text
        ↓
Text-only BiomedParse logits
        ↓
候选基础分割

Top-K reference image-mask
        ↓
multi-prototype matching
        ↓
high-recall reference heatmap

Text logits + reference heatmap
        ↓
text verification
foreground-background contrast
3D continuity
candidate classifier
        ↓
final mask
```

## 训练目标

不能只用 BCE + Dice。

建议包含：

```text
L = L_seg
  + λ1 L_recall
  + λ2 L_candidate_exist
  + λ3 L_ref_text_alignment
```

其中：

- `L_seg`：BCE + Dice，保证像素分割。
- `L_recall`：Tversky / FN-weighted loss，减少漏检。
- `L_candidate_exist`：候选或切片级存在性监督。
- `L_ref_text_alignment`：correct reference 高于 wrong reference。

## 必须报告的指标

除 Dice 外，必须报告：

```text
lesion-level recall
lesion-level precision
lesion-level F1
FP/case
DSC-TP
small-lesion recall
```

否则无法证明 reference 的真实价值。

## 消融实验

```text
1. Text-only BiomedParse
2. Text-only + lower threshold
3. Single reference similarity map
4. Multi-reference mean
5. Multi-reference max / softmax
6. + text semantic verification
7. + 3D continuity
8. + candidate classifier
9. Full method
```

还要比较：

```text
correct reference
wrong reference
random reference
no reference
```

## 讨论点

1. Reference 分支是否应该先以 recall 为唯一目标，而不是追求 Dice？
2. 候选级分类头是否需要训练，还是规则过滤先够用？
3. 多 reference 聚合用 max 是否会放大噪声？
4. F1 提升是否来自 reference，而不是阈值下降？

## 当前结论

Reference 的论文故事应改成：

```text
利用视觉示例生成高召回候选，
补偿 text-only BiomedParse 对低频和小病灶的漏检；
再用文本语义、前景背景对比和 3D 一致性抑制假阳性。
```

这比“reference 直接提升分割特征”更符合当前实验现象。
