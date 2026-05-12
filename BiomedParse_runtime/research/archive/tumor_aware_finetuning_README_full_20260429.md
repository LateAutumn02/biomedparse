# Tumor-aware Fine-tuning Research Notes

这个目录用于放置不直接改动原始 `BiomedParse` 主工程代码的研究脚本与记录。

## 2026-04-21

### Weight Interpolation

动机：

- 当前最优微调 checkpoint 呈现出稳定模式：
  - `DSC_TP` 往往高于原模型
  - `F1` 往往低于原模型
- 简单 `threshold / NMS` 后处理 sweep 在前 10 个 25-case 样本上没有区分度，说明问题不太像纯后处理失配。

当前决定：

- 尝试在 `base pretrained model` 和 `best tumor-aware finetuned checkpoint` 之间做保守权重插值。
- 目标不是追求更激进的肿瘤特化，而是寻找 `F1` 与 `DSC_TP` 之间更平衡的点。

待记录实验：

- `alpha = 0.5` 10-case quick check
- `alpha = 0.25 / 0.75` 10-case quick check
- 若出现候选，再扩展到 50-case

### 已完成：`alpha = 0.5` 10-case quick check

设置：

- 对比对象：
  - 原模型
  - 最优 tumor-aware 微调 checkpoint
  - `alpha = 0.5` 插值 checkpoint
- 后处理：
  - `threshold = 0.3`
  - `non-NMS`

结果：

- 第一轮对比（含原始 boltzmann sampling）显示：
  - 原模型 `F1 = 0.47486`, `DSC_TP = 0.69210`
  - 微调模型 `F1 = 0.33579`, `DSC_TP = 0.77101`
  - 插值模型 `F1 = 0.41525`, `DSC_TP = 0.69974`

结论：

- `alpha = 0.5` 插值没有超过原模型的 `F1`
- 也没有超过微调模型的 `DSC_TP`
- 但它确实形成了一个中间折中点，说明当前最优微调主要是在“更保守检测 / 更强重叠”方向上偏移

### 已完成：Deterministic Eval Control

关键发现：

- 原始推理配置里启用了 `boltzmann sampling`
- 该采样发生在 decoder attention mask 构造阶段，直接使用 `torch.rand_like(...)`
- 这解释了相同 checkpoint 在重复评估时均值会漂移的问题

已完成动作：

- 在评估脚本中加入 `--disable-boltzmann`
- 该开关仅影响评估 / 推理，不改训练逻辑

10-case deterministic 结果：

- 原模型：
  - `F1 = 0.42135`
  - `DSC_TP = 0.69610`
- 最优微调模型：
  - `F1 = 0.31722`
  - `DSC_TP = 0.70146`

阶段性结论：

- `disable_boltzmann` 解决了“结果不稳”的问题，必须保留
- 但它没有改变核心矛盾：
  - 原模型仍更擅长 `F1`
  - 微调模型仍只在 `DSC_TP` 上略占优

当前进行中：

- `best.pt + deterministic postprocess sweep`
- 目标是先找出在可复现设置下，当前最优微调 checkpoint 自己的最佳阈值 / NMS 组合

### 已完成：Deterministic Postprocess Sweep

设置：

- checkpoint：
  - `predictoronly_w4_bce_lr5e5_e1_s50/best.pt`
- 10-case quick check
- `disable_boltzmann = True`
- 搜索网格：
  - `threshold = 0.2 / 0.3 / 0.4 / 0.5 / 0.6`
  - `NMS / non-NMS`

结果：

- 10 组设置全部完全一致：
  - `F1 = 0.31722`
  - `DSC_TP = 0.70146`

结论：

- 当前最优微调 checkpoint 对简单后处理超参数几乎不敏感
- 这说明问题已经不在阈值 / NMS，而在模型输出分布本身
- 因此：
  - `simple postprocess tuning` 这条线基本可以结束
  - 下一步更值得做的是双模型推理融合或更强的结构性方法

### 已完成：Dual-model Logit Ensemble

设置：

- 原模型 logits 与最优微调模型 logits 直接线性融合
- 10-case quick check
- `disable_boltzmann = True`
- `threshold = 0.3`
- `non-NMS`
- 融合系数：
  - `alpha = 0.0 / 0.25 / 0.5 / 0.75 / 1.0`
  - 其中 `alpha` 表示 finetuned 分支权重

结果：

- `alpha = 0.0`，即原模型：
  - `F1 = 0.42135`
  - `DSC_TP = 0.69610`
- `alpha = 0.25`：
  - `F1 = 0.41055`
  - `DSC_TP = 0.69886`
- `alpha = 0.5`：
  - `F1 = 0.43486`
  - `DSC_TP = 0.76885`
- `alpha = 0.75`：
  - `F1 = 0.42174`
  - `DSC_TP = 0.77198`
- `alpha = 1.0`，即最优微调：
  - `F1 = 0.31722`
  - `DSC_TP = 0.70146`

当前最关键结论：

- 这是目前第一条在 deterministic quick check 上同时超过原模型两项核心指标的路线
- 其中最稳的首选候选是：
  - `dual-model logit ensemble, alpha = 0.5`
- 下一步必须立刻扩展到更大 case 数验证稳定性

### 扩展验证现状

25-case 扩展验证目前遇到的主要问题不是方法失效，而是共享机器显存竞争：

- 双模型同时驻留 GPU：OOM
- sequential offload：
  - 在较空闲时可以启动并跑过前几例
  - 但中途会因其他任务继续占卡而再次 OOM

已完成的工程化补救：

- `sweep_dual_model_ensemble.py` 现在支持：
  - `--start-index`
  - `--save-every`
  - `--sequential-offload`
- 新增：
  - `merge_dual_model_chunks.py`

这意味着后续可以按 `10 + 10 + 5` 或更细粒度分块跑，再合并成 25-case / 50-case 总结果，不会再因为中途 OOM 丢掉整轮实验。

## 2026-04-27

### 已完成：Dual-model Logit Ensemble 25-case deterministic 扩展

目的：

- 复查 10-case quick check 中 `dual-model logit ensemble` 的正信号是否能扩展到 25 个 tumor-like validation cases
- 保持 deterministic 设置，避免 `boltzmann sampling` 随机性影响判断

设置：

- `threshold = 0.3`
- `disable_nms = True`
- `disable_boltzmann = True`
- `slice_batch_size = 1`
- `sequential_offload = True`
- 融合系数：
  - `alpha = 0.0 / 0.25 / 0.5 / 0.75 / 1.0`
  - `alpha` 表示 finetuned 分支权重

运行说明：

- 前 17 例在 `cuda:1` 上完成：
  - [dual_model_ensemble_25_deterministic_cuda1.json](/media/data2/wujingming/biomedsegfm_challenge/BiomedParse_runtime/train_outputs/tumor_aware_finetuning_preview/dual_model_ensemble_25_deterministic_cuda1.json)
- 第 18 例开始时，GPU 1 被外部新进程占用，发生 OOM
- 剩余 8 例改在 `cuda:0` 上分块完成：
  - [dual_model_ensemble_25_deterministic_chunk17_8_cuda0.json](/media/data2/wujingming/biomedsegfm_challenge/BiomedParse_runtime/train_outputs/tumor_aware_finetuning_preview/dual_model_ensemble_25_deterministic_chunk17_8_cuda0.json)
- 合并结果：
  - [dual_model_ensemble_25_deterministic_merged.json](/media/data2/wujingming/biomedsegfm_challenge/BiomedParse_runtime/train_outputs/tumor_aware_finetuning_preview/dual_model_ensemble_25_deterministic_merged.json)

整体结果：

| alpha | F1 | DSC_TP |
| ---: | ---: | ---: |
| 0.0 | 0.190736 | 0.517344 |
| 0.25 | 0.186812 | 0.519900 |
| 0.5 | 0.195372 | 0.549372 |
| 0.75 | 0.189804 | 0.524748 |
| 1.0 | 0.153084 | 0.523140 |

分组观察：

- `alpha = 0.5` 是当前最优折中点：
  - 相对原模型，`F1: 0.190736 -> 0.195372`
  - 相对原模型，`DSC_TP: 0.517344 -> 0.549372`
- 主要增益来自 `liver_related`：
  - 原模型 `DSC_TP = 0.68342`
  - `alpha = 0.5` `DSC_TP = 0.82402`
- `PETCT` 仍然是困难子域：
  - 原模型 `F1 = 0.03468`, `DSC_TP = 0.37329`
  - `alpha = 0.5` `F1 = 0.03348`, `DSC_TP = 0.37786`
  - 即 `DSC_TP` 微升，但 `F1` 没有改善
- 过高 finetuned 权重不稳：
  - `alpha = 0.75` 在 `PETCT` 上 `DSC_TP` 明显下降到 `0.33743`
  - `alpha = 1.0` 整体 `F1` 明显低于原模型

阶段性结论：

- `dual-model logit ensemble` 是当前唯一在 25-case deterministic 扩展中仍同时超过原模型 `F1` 和 `DSC_TP` 的路线
- 最值得继续验证的候选仍是：
  - `alpha = 0.5`
- 这条线的本质不是“微调模型单独更好”，而是：
  - 原模型保留较好的检出倾向
  - 微调模型提供部分肿瘤子域上更好的 mask overlap
  - logits 融合能在二者之间形成更好的折中
- 下一步优先级：
  1. 扩展到 50-case deterministic
  2. 如果 50-case 仍保留双指标正收益，再扩展到 213-case
  3. 同时单独追踪 `PETCT`，避免平均指标被 CT/liver 子域掩盖

### 已完成：Dual-model Logit Ensemble 50-case deterministic 扩展

目的：

- 继续验证 25-case 中 `alpha = 0.5` 的固定融合正信号
- 覆盖更多 `PETCT` 病例，检查平均收益是否能在困难子域上保持

运行：

- 前 25 例使用已有合并结果：
  - [dual_model_ensemble_25_deterministic_merged.json](/media/data2/wujingming/biomedsegfm_challenge/BiomedParse_runtime/train_outputs/tumor_aware_finetuning_preview/dual_model_ensemble_25_deterministic_merged.json)
- 后 25 例在 `cuda:0` 上完成：
  - [dual_model_ensemble_50_deterministic_chunk25_25_cuda0.json](/media/data2/wujingming/biomedsegfm_challenge/BiomedParse_runtime/train_outputs/tumor_aware_finetuning_preview/dual_model_ensemble_50_deterministic_chunk25_25_cuda0.json)
- 50-case 合并结果：
  - [dual_model_ensemble_50_deterministic_merged.json](/media/data2/wujingming/biomedsegfm_challenge/BiomedParse_runtime/train_outputs/tumor_aware_finetuning_preview/dual_model_ensemble_50_deterministic_merged.json)

设置：

- `threshold = 0.3`
- `disable_nms = True`
- `disable_boltzmann = True`
- `slice_batch_size = 1`
- `sequential_offload = True`

整体结果：

| alpha | F1 | DSC_TP |
| ---: | ---: | ---: |
| 0.0 | 0.131262 | 0.498360 |
| 0.25 | 0.127662 | 0.499844 |
| 0.5 | 0.133300 | 0.513930 |
| 0.75 | 0.129838 | 0.501704 |
| 1.0 | 0.107736 | 0.487058 |

关键观察：

- `alpha = 0.5` 仍是最佳固定融合：
  - `F1: 0.131262 -> 0.133300`
  - `DSC_TP: 0.498360 -> 0.513930`
- 但 50-case 的提升幅度比 25-case 明显缩小
- 主要增益仍来自 `liver_related`：
  - 原模型 `DSC_TP = 0.68342`
  - `alpha = 0.5` `DSC_TP = 0.82402`
- `PETCT` 基本没有被 fixed-alpha ensemble 解决：
  - 原模型 `F1 = 0.05731`, `DSC_TP = 0.43798`
  - `alpha = 0.5` `F1 = 0.05650`, `DSC_TP = 0.43922`
- 微调模型单独使用明显不可取：
  - `alpha = 1.0` 整体 `F1 = 0.107736`
  - 低于原模型和所有较低 alpha 融合

结论更新：

- 固定 `alpha = 0.5` 的 dual-model ensemble 仍是当前最好固定融合 baseline
- 但它不是足够强的最终方法：
  - 总体收益存在
  - 但主要来自 CT/liver 子域
  - 对 PETCT 几乎没有解决作用
- 这直接支持下一步从 fixed alpha 转向：
  - `agreement-gated ensemble`
  - 或 `subdomain-aware / uncertainty-aware gating`
- 数学上应避免一个全局 alpha 同时处理 CT/liver 和 PETCT

## 2026-04-29

### 已完成：Agreement-gated Dual-model Logit Refinement 50-case deterministic

目的：

- 检查“数学门控”是否能比固定 `alpha = 0.5` 更好地使用微调分支
- 门控只使用双模型输出之间的可观测量：
  - mask soft Dice agreement
  - object existence agreement
  - confidence gap

输出：

- [gated_dual_model_ensemble_50_deterministic_cuda1.json](/media/data2/wujingming/biomedsegfm_challenge/BiomedParse_runtime/train_outputs/tumor_aware_finetuning_preview/gated_dual_model_ensemble_50_deterministic_cuda1.json)

结果：

| Method | F1 | DSC_TP |
| --- | ---: | ---: |
| `fixed_0.0` | 0.131262 | 0.498360 |
| `fixed_0.5` | 0.133300 | 0.513930 |
| `gate_linear` | 0.130888 | 0.514442 |
| `gate_quadratic` | 0.130722 | 0.514188 |
| `gate_conservative` | 0.130722 | 0.514188 |
| `gate_hard_0.85` | 0.133446 | 0.513270 |
| `gate_hard_0.90` | 0.128440 | 0.499270 |

批判性结论：

- agreement gate 没有形成有意义的总体提升
- `gate_hard_0.85` 的 `F1` 只比 `fixed_0.5` 高 `0.000146`，但 `DSC_TP` 下降
- `gate_linear / quadratic` 略抬 `DSC_TP`，但牺牲 `F1`
- 关键失败原因是：`PETCT` 上双模型 agreement 仍然很高，所以 agreement 本身不能识别“应该保护原模型”的风险病例

### 已完成：Risk-aware / Subdomain-aware Alpha Policy 离线分析

目的：

- 从固定 alpha 的逐例结果中验证一个更明确的数学假设：
  - `PETCT` 应尽量保留原模型
  - `liver_related` 使用中等融合
  - `adrenal` 可能需要更高 finetuned 权重改善 F1

输出：

- [risk_aware_alpha_policy_50_offline.json](/media/data2/wujingming/biomedsegfm_challenge/BiomedParse_runtime/train_outputs/tumor_aware_finetuning_preview/risk_aware_alpha_policy_50_offline.json)

结果：

| Policy | F1 | DSC_TP | Mean alpha |
| --- | ---: | ---: | ---: |
| `fixed_0.0` | 0.131262 | 0.498360 | 0.00 |
| `fixed_0.5` | 0.133300 | 0.513930 | 0.50 |
| `risk_safe_liver05_petct00` | 0.133964 | 0.512910 | 0.09 |
| `group_oracle_balanced` | 0.136568 | 0.513844 | 0.52 |
| `group_oracle_f1` | 0.137232 | 0.512824 | 0.11 |
| `group_oracle_dsc_tp` | 0.115964 | 0.515272 | 0.55 |

批判性结论：

- 子域风险先验比纯 agreement gate 更有信号
- `risk_safe_liver05_petct00` 是一个保守可解释策略：相比 `fixed_0.5`，`F1` 略升，`DSC_TP` 略降
- `group_oracle_f1` 是同集上限，不可当作最终结果；它的价值是提示：
  - `adrenal: alpha = 0.75`
  - `liver_related: alpha = 0.5`
  - `PETCT: alpha = 0.0`
- 追求 `DSC_TP` 的 group oracle 会严重伤 `F1`，说明当前方向不能只看 mask overlap

### 已完成：Observable Alpha Policy 离线分析

目的：

- 检查不用文件名子域、只用推理时可观测 gate 特征，是否能学出可靠 alpha 选择策略
- 使用 leave-one-out stump，阈值在其余 49 例上拟合，当前例只做 held-out 评估

输出：

- [observable_alpha_policy_50_offline.json](/media/data2/wujingming/biomedsegfm_challenge/BiomedParse_runtime/train_outputs/tumor_aware_finetuning_preview/observable_alpha_policy_50_offline.json)

关键结果：

| Policy | F1 | DSC_TP |
| --- | ---: | ---: |
| `fixed_0.0` | 0.131262 | 0.498360 |
| `fixed_0.5` | 0.133300 | 0.513930 |
| `agreement_hard_085` | 0.133446 | 0.513270 |
| `agreement_hard_090` | 0.128440 | 0.499270 |
| `loo_stump_f1` | 0.124726 | 0.501536 |
| `loo_stump_balanced` | 0.116778 | 0.486134 |
| `loo_stump_dsc_tp` | 0.133616 | 0.501142 |

批判性结论：

- 当前可观测 agreement/confidence 特征没有足够 alpha-selection 信号
- LOO 自动阈值多数退化，说明在 50-case 上它更像过拟合噪声，而不是可迁移规则
- 这条子线暂时不值得继续调阈值；后续若要恢复，必须引入更强的可观测风险特征，例如预测体积、连通域数、跨 slice 连续性、prompt/object existence 校准等

### 当前判断

- 固定 `alpha = 0.5` 仍是最强简单 baseline
- agreement-only 门控基本可以停止
- 更值得继续的是：
  1. 子域风险先验是否能扩展到更大 case 数
  2. 引入拓扑/体积/连通域风险特征，而不是只看双模型 agreement
  3. 训练侧的 base-anchored / Pareto-aware objective，但这需要重新训练，成本高于当前离线分析

### 已完成：119-case deterministic 中期扩展

目的：

- 不直接跑满 213 个 tumor-like validation cases，而是在超过 25 个新增样本后先做止损判断
- 合并：
  - 已有 50-case deterministic 结果
  - 新增 chunk 的前 69 例有效保存结果

输出：

- [dual_model_ensemble_116_deterministic_merged.json](/media/data2/wujingming/biomedsegfm_challenge/BiomedParse_runtime/train_outputs/tumor_aware_finetuning_preview/dual_model_ensemble_116_deterministic_merged.json)
- [risk_aware_alpha_policy_119_offline.json](/media/data2/wujingming/biomedsegfm_challenge/BiomedParse_runtime/train_outputs/tumor_aware_finetuning_preview/risk_aware_alpha_policy_119_offline.json)

说明：

- 文件名里保留了 `116`，但实际合并时后台任务已额外保存到 `119` 例；以后引用应以 JSON 内部 `n = 119` 为准

固定 alpha 结果：

| alpha | F1 | DSC_TP |
| ---: | ---: | ---: |
| 0.0 | 0.388434 | 0.665965 |
| 0.25 | 0.386692 | 0.667477 |
| 0.5 | 0.392935 | 0.673108 |
| 0.75 | 0.378243 | 0.667281 |
| 1.0 | 0.337679 | 0.656945 |

risk / oracle policy 结果：

| Policy | F1 | DSC_TP |
| --- | ---: | ---: |
| `fixed_0.5` | 0.392935 | 0.673108 |
| `risk_safe_liver05_petct00` | 0.388670 | 0.672223 |
| `group_oracle_balanced` | 0.394308 | 0.673071 |
| `group_oracle_f1` | 0.394794 | 0.666569 |
| `group_oracle_dsc_tp` | 0.383681 | 0.673892 |

批判性结论：

- `alpha = 0.5` 仍是最稳固定策略：
  - 相对原模型，`F1: 0.388434 -> 0.392935`
  - 相对原模型，`DSC_TP: 0.665965 -> 0.673108`
- 增益真实但小，不足以支撑强方法主张
- `risk_safe_liver05_petct00` 在 119 例上没有超过固定 `alpha = 0.5`
- `group_oracle_balanced` 只比固定 `alpha = 0.5` 多 `+0.00137 F1`，`DSC_TP` 基本相同，说明“按当前粗子域选 alpha”的可挖空间很有限
- 微调模型单独使用仍明显失败，`alpha = 1.0` 同时低于原模型和融合模型

止损判断：

- 没有必要继续跑满 213 例来证明这个粗粒度 alpha policy
- 当前方向如果继续，应该转向新的数学机制，而不是继续扩大 fixed-alpha / group-alpha sweep
