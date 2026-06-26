# Reference 中位置先验与外观先验的动态平衡

## 核心判断

Reference 不能只被理解成“目标长什么样”。在医学图像里，它至少包含两类信息：

```text
1. 位置先验：目标通常出现在图像的什么区域。
2. 外观先验：目标在局部纹理、形态、边界上长什么样。
```

不同目标对这两类先验的依赖不同：

- 器官、固定解剖结构：位置先验更可靠。
- 小病灶、肿瘤、异常灶：外观先验更重要。
- 部分目标：位置和外观都重要，但权重应随 query 和局部区域变化。

因此更合理的设计不是固定使用 reference，而是学习一个动态权重：

```text
Reference guidance = α(x) * appearance prior + (1 - α(x)) * position prior
```

其中 `α(x)` 是每个空间位置的可学习权重。

## 问题定义

当前 reference 融合容易出现两个问题：

```text
只用全图相似度：
    容易匹配解剖层面、扫描风格，而不是目标。

只用 dense appearance attention：
    容易忽略目标在医学图像中的空间规律，产生假阳性。
```

真正需要的是：

```text
当目标位置稳定时，更多依赖位置；
当目标位置不稳定或病灶形态多样时，更多依赖外观；
当模型不确定时，允许 reference 提供更强引导；
当 reference 质量低时，降低 reference 影响。
```

## 模块 1：Appearance Prior

从 reference image + reference mask 中提取目标外观。

建议不要只做一个全局平均 prototype，而是至少提取三类特征：

```text
1. foreground global prototype
2. foreground local prototypes
3. boundary prototype
```

实现：

```text
F_ref = BiomedParseImageEncoder(reference image)
M_ref = downsample(reference mask)

P_fg = AvgPool(F_ref inside M_ref)
P_local = grid / masked pooling inside M_ref
P_bd = AvgPool(F_ref inside boundary(M_ref))
```

输出：

```text
Appearance prior = {P_fg, P_local, P_bd}
```

含义：

- `P_fg`：目标整体外观。
- `P_local`：目标内部异质性。
- `P_bd`：边界和轮廓信息，对 Dice 更关键。

## 模块 2：Position Prior

从 reference mask 或多 reference mask 中估计目标空间分布。

最小版本：

```text
center = centroid(reference mask)
H_pos(x, y) = Gaussian(center)
```

多 reference 版本：

```text
H_pos(x, y) = Σ_i w_i * Gaussian(centroid(M_ref_i))
```

其中 `w_i` 可以先取等权，后续改为 reference reliability。

注意：

```text
position prior 不应该直接决定最终 mask。
它只应该作为 attention bias 或 logit bias，帮助模型降低不合理区域的响应。
```

## 模块 3：Dynamic Gate

动态门控是这个想法的关键。

输入可以包含：

```text
F_q(x): query feature
S_ref(x): reference-query appearance similarity
H_pos(x): position prior
U_text(x): text-only uncertainty
Q_ref: reference reliability score
```

输出：

```text
α(x) ∈ [0, 1]
```

推荐从简单到复杂做三版。

### 版本 A：不确定性门控

```text
α(x) = sigmoid(MLP(U_text(x)))
```

含义：

```text
BiomedParse 越不确定，越允许 appearance reference 介入。
BiomedParse 越确定，越保护原始 text-only 输出。
```

### 版本 B：相似度门控

```text
α(x) = sigmoid(MLP([S_ref(x), H_pos(x), U_text(x)]))
```

这是首个推荐主实验。

### 版本 C：reference reliability 门控

```text
α(x) = sigmoid(MLP([S_ref(x), H_pos(x), U_text(x), Q_ref]))
```

其中 `Q_ref` 来自：

- reference-text consistency；
- query-reference similarity；
- modality / dataset compatibility；
- multi-reference agreement。

## 融合位置

推荐优先在 logit 或 decoder prompt 层融合，而不是直接污染 image encoder feature。

可选实现：

```text
L_final = L_text + β(x) * L_ref
```

其中：

```text
L_text: 原始 BiomedParse text-only logits
L_ref: reference 产生的空间响应
β(x): reference 可信权重，可由 α(x) 和 Q_ref 共同决定
```

这个设计比：

```text
F_q = F_q + CrossAttention(F_q, R_ref)
```

更容易解释，也更容易保护原模型能力。

## 实验设计

必须做四组：

```text
1. Text-only BiomedParse
2. + appearance prior only
3. + position prior only
4. + dynamic appearance-position fusion
```

理想趋势：

```text
dynamic fusion > appearance only
dynamic fusion > position only
dynamic fusion > text-only
```

还要按目标类型分组：

```text
固定器官 / 固定解剖结构
大病灶
小病灶
位置漂移明显的病灶
```

预期：

- 固定结构：position prior 更有效。
- 小病灶：appearance prior 更有效。
- 混合任务：dynamic gate 最稳。

## 可视化

需要输出：

```text
H_pos: 位置热力图
S_ref: 外观相似度图
α(x): 动态权重图
L_text / L_ref / L_final 对比
```

关键验证：

```text
位置固定任务中 α(x) 是否较低。
小病灶任务中 α(x) 是否较高。
reference 错误时 α(x) 是否下降。
```

## 当前讨论点

1. `position prior` 是只来自当前 top-k reference，还是来自整个训练集统计？
2. `α(x)` 是像素级、patch 级，还是 candidate 级更稳？
3. 先做 logit fusion，还是直接做 decoder attention bias？
4. 对小病灶，位置 prior 是否应该弱化成粗区域约束，而不是精确高斯中心？

## 推荐优先级

第一版先做：

```text
top-1 / top-k reference
foreground + boundary prototypes
position Gaussian heatmap
logit-level dynamic gate
Dice + lesion F1 + FP/case
```

不要一开始做复杂 Transformer gate。先证明位置和外观动态权重确实比单一路径更稳。
