# Wrong Reference 的作用和训练策略

## 核心判断

Wrong reference 不能作为普通分割样本参与主监督。

不推荐：

```text
query + text + wrong ref -> 仍然监督 query 的正确 mask
```

这会给模型矛盾信号：

```text
reference 指向错误目标，但 loss 要求输出正确目标。
```

最安全的学习策略就是忽略 reference，最终导致：

```text
correct reference ≈ wrong reference
```

这正是当前实验里出现过的问题。

## Wrong Reference 应该做什么

Wrong reference 的价值不是训练分割，而是训练模型判断：

```text
这个 reference 是否与当前 text/query 目标匹配。
```

因此 wrong reference 应只用于：

```text
1. 对比学习
2. reference reliability 监督
3. gate suppression
4. 验证消融
```

## 推荐训练目标

主分割只用 correct reference：

```text
L_seg = SegLoss(query + text + correct_ref, GT)
```

Wrong reference 用于排序或门控：

```text
L_rank = max(0, margin - score_correct + score_wrong)
```

其中：

```text
score_correct = Match(query, text, correct_ref)
score_wrong   = Match(query, text, wrong_ref)
```

还可以加入 wrong consistency：

```text
L_wrong_consistency = || Pred_wrong - Pred_text_only ||
```

含义：

```text
错误 reference 不应该明显改变 text-only 输出。
```

完整损失：

```text
L = L_seg(correct_ref)
  + λ1 L_rank(correct_ref, wrong_ref)
  + λ2 L_wrong_consistency
  + λ3 L_no_ref_preserve
```

## 分阶段训练

### Stage 1：Correct-only warmup

```text
只用 correct reference 做主分割训练。
目标：让 reference 分支先学会提供正向信号。
```

建议：

```text
前 30% - 50% steps
λ_rank = 0
λ_wrong = 0
```

### Stage 2：加入 wrong reference 对比

```text
每个 query 配一个 correct ref 和一个 wrong ref。
wrong ref 不计算 segmentation loss。
```

建议：

```text
λ_rank = 0.05 - 0.2
margin = 0.1 - 0.3
```

### Stage 3：加入 no-reference dropout

```text
20% - 30% 概率不提供 reference。
```

目标：

```text
保证没有 reference 时不破坏原 BiomedParse 能力。
```

## Wrong Reference 的构造

按困难程度分三类。

### Easy wrong

```text
不同模态 / 不同数据集 / 明显不同类别
```

用于早期训练，帮助模型学会基本区分。

### Hard wrong

```text
同模态
同解剖区域
不同类别
```

例如脑部任务里：

```text
tumor text + cochlea reference
```

这类对审稿更有说服力。

### Same-class poor reference

```text
同类别但外观、位置或域差异很大
```

这不是 wrong class，但可能是 low-quality reference。它适合训练 reference quality gate。

## 验证协议

最终报告必须包含：

```text
text-only
no reference
correct reference
wrong-class reference
random reference
same-class low-quality reference
oracle / best reference
```

理想结果：

```text
oracle >= correct retrieved > random same-class > no ref ≈ text-only > wrong-class
```

如果结果是：

```text
wrong ref 也明显提升
```

说明模型仍然主要学到 recall trigger，而不是 reference 语义。

## 当前讨论点

1. Stage 1 是否只用 correct reference 训练到稳定后再加 wrong？
2. wrong consistency 是约束 logits，还是约束最终 binary mask？
3. wrong reference 应该从同数据集采，还是跨数据集也保留？
4. 对单前景数据集，没有真实 wrong class 时，应如何构造 hard negative？

## 当前结论

Wrong reference 不能删除，但也不能按普通分割样本训练。

最稳策略是：

```text
correct ref：训练主分割
wrong ref：训练语义区分和 gate suppression
no ref：保护原模型能力
```

最终论文必须报告 correct-wrong gap，否则 reference prompt 的语义价值站不住。
