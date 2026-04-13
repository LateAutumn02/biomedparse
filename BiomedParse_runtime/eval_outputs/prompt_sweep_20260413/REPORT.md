# BiomedParse Prompt Sweep 实验报告

## 实验目的

验证一个最直接的直觉：

- 对肿瘤分割来说，文本 prompt 写得更具体、更加临床化，是否就一定能提高 BiomedParse 的准确性？

这个问题必须先验证清楚，否则后续论文不能把主要创新建立在“prompt 写得更好”这个前提上。

## 训练分布观察

先检查了 `dataset/3D_train_npz_all` 和 BiomedParse 的预处理代码，得到两个关键事实：

1. 原始训练 `npz` 本身不带 `text_prompts`
2. 训练时的 prompt 是通过外部 `class_prompts.json` 在预处理阶段注入的

另外，验证集中的肿瘤 prompt 已经明显是医学化表达，而不是简单标签，例如：

- `Abdominal CT depiction of adrenocortical carcinoma`
- `Intra-abdominal hepatic neoplasms assessed with multiphase CT protocols`
- `Segmentation of prostate lesions on pelvic MRI scans`

这说明 BiomedParse 很可能已经学习了某种“训练分布内的医学措辞风格”，而不是一个完全开放、任意改写都稳定的 prompt 语义空间。

## 实验设置

- 脚本：`BiomedParse_runtime/tools/biomedparse_prompt_sweep.py`
- 结果文件：`BiomedParse_runtime/eval_outputs/prompt_sweep_20260413/results.json`
- 测试对象：6 个单类肿瘤 volume
  - 2 个 adrenal tumor
  - 2 个 HCC
  - 2 个 prostate lesion
- 对比 3 类 prompt：
  - `original`：case 自带原始 prompt
  - `short_generic`：更短、更泛化的 prompt
  - `clinical_specific`：手工改写得更具体、更临床化的 prompt

## 汇总结果

| Prompt 类型 | n_cases | mean_F1 | mean_DSC_TP |
|---|---:|---:|---:|
| original | 6 | 0.44445 | 0.60433 |
| clinical_specific | 6 | 0.37500 | 0.59418 |
| short_generic | 6 | 0.13888 | 0.28273 |

说明：

- 单实例肿瘤 case 在官方评测中 `DSC` 常为 `NaN`，因此更适合看 `F1` 和 `DSC_TP`
- `DSC_TP` 反映命中阳性目标时的分割质量

## 关键现象

### 1. 短泛化 prompt 明显更差

这点非常稳定。

例如 adrenal tumor case：

- `Abdominal CT depiction of adrenocortical carcinoma` -> `F1 = 1.0`
- `adrenal tumor` -> `F1 = 0`

说明 BiomedParse 对肿瘤场景的 prompt 语义并不宽松，简单退回到短标签会明显退化。

### 2. 更具体的临床 prompt 也没有整体超过原始 prompt

这点比预期更重要。

例如 HCC case：

- `original`：`Intra-abdominal hepatic neoplasms assessed with multiphase CT protocols` -> `F1 = 0.5`
- `short_generic`：`liver tumor` -> `F1 = 0.3333`
- `clinical_specific`：`hepatocellular carcinoma in multiphase abdominal CT` -> `F1 = 0.25`

也就是说，手工写得“更专业”不代表更接近模型真正有效的语义分布。

### 3. 原始 prompt 目前仍然是最稳的 baseline

从平均结果看：

- `original` 最好
- `clinical_specific` 略差
- `short_generic` 明显最差

这说明当前最可靠的 prompt 不是最短的，也不是我们主观觉得最专业的，而是验证集自带的那种 prompt 风格。

## 当前结论

结论很明确：

- 单纯做 prompt wording 优化，不是一个足够稳的主创新方向
- BiomedParse 在肿瘤任务上，确实依赖 prompt
- 但它更像依赖“训练分布里的医学化措辞”，而不是任意更具体、更临床化的自由表达

因此，第 1 项创新点目前可以下一个阶段性判断：

- 不值得继续只做“把 prompt 写得更长 / 更具体 / 更专业”
- 更值得继续探索的 prompt 方向应该是：
  - prompt ensemble
  - 训练分布内改写
  - 层级 prompt
  - hard negative prompt

## 对后续研究的启示

这轮实验帮我们排除了一个很容易陷进去的方向：

- 不能把“更好的 prompt”简单理解成“更具体的 prompt”

所以如果要继续做论文，更值得优先推进的是：

1. Existence detection 校准
2. Hard negative suppression
3. 2.5D consistency
4. 肿瘤专项微调

相比之下，prompt 优化更适合作为辅助模块，而不适合当前直接做主线创新。
