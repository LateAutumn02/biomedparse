# Reference 如何真正提高 Dice

## 核心判断

Reference 默认更容易提高：

```text
Recall / 找得到目标
```

但 Dice 需要的是：

```text
目标区域和边界重叠得更准。
```

因此，reference 本身不会天然提高 Dice。它必须提供边界、局部结构或 decoder 级 mask 生成约束，才可能稳定提高 Dice。

## 为什么当前 Dice 不稳定

当前 reference 方法主要做：

```text
reference feature -> query feature attention
```

这更像告诉模型：

```text
哪里可能是目标。
```

但 Dice 还要求：

```text
目标边界在哪里结束。
内部哪些区域属于目标。
哪些相似组织应该排除。
```

如果只提高激活范围，可能出现：

```text
recall 上升
FP 增加
边界变粗
Dice 不升反降
```

## 提高 Dice 的三类 Reference 信息

### 1. Boundary-aware Reference

从 reference mask 提取边界带：

```text
M_boundary = dilation(M_ref) - erosion(M_ref)
```

提取边界 prototype：

```text
P_boundary = AvgPool(F_ref inside M_boundary)
```

用途：

```text
帮助 decoder 判断目标边界和邻近背景的过渡。
```

这比只用 foreground prototype 更贴近 Dice。

### 2. Foreground-background Contrast

同时提取：

```text
P_fg = reference mask 内目标
P_bg = reference mask 外邻近背景
P_bd = reference 边界带
```

query 每个位置的分数：

```text
S(x) = sim(F_q(x), P_fg)
     - sim(F_q(x), P_bg)
     + sim(F_q(x), P_bd) * boundary_weight
```

核心不是“像不像目标”，而是：

```text
更像目标，还是更像邻近背景。
```

### 3. Local Structural Matching

不要只用一个全局 prototype。

把 reference 目标分成多个局部区域：

```text
grid pooling / k-means / superpixel
        ↓
P_1, P_2, ..., P_K
```

与 query 局部特征匹配，形成多张局部响应图：

```text
S_k(x) = sim(F_q(x), P_k)
```

局部结构匹配更适合异质性肿瘤、边缘强化和小目标。

## 融合位置建议

### 不推荐只在 encoder res5 融合

问题：

```text
res5 分辨率低，边界信息弱。
直接改 query feature 容易影响原模型知识。
```

### 推荐在 decoder / logit / mask refinement 融合

三种路径：

```text
1. decoder attention bias
2. mask logits refinement
3. boundary refinement head
```

第一版可做：

```text
L_final = L_text + γ_fg S_fg - γ_bg S_bg + γ_bd S_bd
```

更完整版本：

```text
query decoder feature
+ reference boundary prompt
+ foreground-background contrast map
        ↓
mask refinement head
```

## 训练目标

如果目标是 Dice，需要加入边界相关监督。

建议：

```text
L = L_bce
  + L_dice
  + λ1 L_boundary
  + λ2 L_surface
```

可选：

```text
L_boundary = BCE(predicted boundary, GT boundary)
L_surface = distance transform loss
```

不要只依赖 Dice loss，因为 Dice 对小边界错误不够直接。

## 实验设计

消融：

```text
1. text-only
2. foreground prototype only
3. foreground + background contrast
4. foreground + boundary prototype
5. local prototypes
6. full boundary-aware reference
```

指标：

```text
Dice
DSC-TP
HD95
boundary F1
lesion F1
FP/case
```

重点看：

```text
已检出的病灶 DSC-TP 是否提高。
HD95 / boundary F1 是否改善。
```

如果只看 overall Dice，可能被 recall 变化掩盖。

## 推荐最小实现

第一版：

```text
reference mask -> foreground / background / boundary 三类 prototypes
query feature -> three similarity maps
logit-level refinement
boundary loss
```

这比直接改 decoder 结构风险小，且能直接验证边界信息是否有用。

## 当前讨论点

1. boundary prototype 应该来自 res3/res4 还是 res5？
2. boundary loss 会不会让小病灶过度收缩？
3. Dice 提升是否应该只在已检出病灶上看 DSC-TP？
4. Reference 是负责 mask refinement，还是只提供 boundary prior？

## 当前结论

如果目标是提高 Dice，reference 必须从“目标触发器”升级为：

```text
boundary-aware local structural constraint
```

否则它更可能提高 recall，而不是稳定提高 Dice。
