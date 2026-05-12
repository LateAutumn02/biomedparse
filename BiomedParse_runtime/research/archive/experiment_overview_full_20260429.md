# BiomedParse 肿瘤研究实验总览（截至 2026-04-20）

这个文档只记录已经真实完成或已经明确失败的实验，不记录空计划。

## 一句话总结

截至目前：

- 最稳定的正信号来自 `4-slice` 短窗口
- `small-lesion weighting`、`robust loss`、`当前 adapter` 都没有在更大训练子集上形成稳定总体增益
- `tumor-aware fine-tuning` 方向已经找到一个相对最稳的 stage-1 baseline
- 但该 baseline 目前仍未证明在更大验证子集上有明确总体提升

## 方向 2：Small Lesion / Sparse Slice

### 2026-04-27 deterministic 复查结论

由于后续确认默认评估链路包含 `boltzmann sampling` 随机性，方向 2 的核心候选已补做 50-case deterministic 复查。

设置：

- `disable_boltzmann = True`
- `device = cuda:1`
- `threshold = 0.5`
- `NMS = True`
- `max_cases = 50`

输出：

- [tumor_subset_compare_50_w4_baseline_deterministic.json](/media/data2/wujingming/biomedsegfm_challenge/BiomedParse_runtime/train_outputs/small_lesion_reweighting/tumor_subset_compare_50_w4_baseline_deterministic.json)
- [tumor_subset_compare_50_w4_smallalpha05_deterministic.json](/media/data2/wujingming/biomedsegfm_challenge/BiomedParse_runtime/train_outputs/small_lesion_reweighting/tumor_subset_compare_50_w4_smallalpha05_deterministic.json)

结果：

| Model | F1 | DSC_TP |
| --- | ---: | ---: |
| Original | 0.131262 | 0.498360 |
| `boundarysparse_w4_baseline_e1_s50` | 0.129050 | 0.484114 |
| `boundarysparse_w4_smallalpha05_e1_s50` | 0.141978 | 0.484268 |

关键修正：

- 早期 6-case 上的 `4-slice` 强信号不能直接外推为总体稳定增益
- `w4 baseline` 在 50-case deterministic 复查中整体低于原模型
- `w4 + smallalpha05` 只带来有限 `F1` 回升，但 `DSC_TP` 仍低于原模型
- 该方向存在明显子域 trade-off：
  - `liver_related` 的 `DSC_TP` 有局部提升
  - `petct_tumor` 明显下降，并主导了整体负结果

更新判断：

- 方向 2 不适合作为主方法继续推进
- 它的价值应收敛为：
  - negative but informative ablation
  - lesion-aware 微调的子域泛化风险分析
  - PETCT failure analysis

### 已完成的主实验

1. `baseline_e1_s50`
- 结果：
  - `F1 = 0.38097`
  - `DSC_TP = 0.60670`

2. `posslice2_e1_s50`
- 结果：
  - `F1 = 0.38097`
  - `DSC_TP = 0.60667`
- 结论：
  - `positive-slice boost` 基本没起作用

3. `posslice2_smallalpha05_e1_s50`
- 结果：
  - `F1 = 0.37502`
  - `DSC_TP = 0.60665`
- 结论：
  - weighting 生效了，但没有带来增益

4. `boundarysample_baseline_e1_s50`
- 结果：
  - `F1 = 0.38890`
  - `DSC_TP = 0.60642`

5. `boundarysparse_baseline_e1_s50`
- 结果：
  - `F1 = 0.38890`
  - `DSC_TP = 0.60638`

6. `boundarysparse_w4_baseline_e1_s50`
- 结果：
  - `F1 = 0.45557`
  - `DSC_TP = 0.60465`
- 结论：
  - 当前方向中第一个稳定正信号来自 `4-slice`

7. `boundarysparse_w4_smallalpha05_e1_s50`
- 结果：
  - `F1 = 0.45557`
  - `DSC_TP = 0.60493`
- 结论：
  - `4-slice` 仍是主驱动
  - weighting 只能算很弱的辅助项

8. `boundarycontext_w4_baseline_e1_s50`
- 结果：
  - `F1 = 0.45557`
  - `DSC_TP = 0.60467`
- 结论：
  - 连续窗口边界采样再复杂化，没有进一步收益

### 公开方法驱动补充实验

9. `tlosspilotnorm_w4_smallalpha05_e1_s10`
- 结果：
  - `F1 = 0.35318`
  - `DSC_TP = 0.60590`
- 结论：
  - `T-loss hybrid` 没有解决核心矛盾

10. `adapterpilot_w4_bce_e1_s10`
- 结果：
  - `F1 = 0.45557`
  - `DSC_TP = 0.60298`
- 结论：
  - 超小样本 pilot 上有亮点

11. `predictoronlypilot_w4_bce_e1_s10`
- 结果：
  - `F1 = 0.44445`
  - `DSC_TP = 0.60185`
- 结论：
  - adapter-only 在 10-volume pilot 上优于 matched predictor-only

12. `adapter_w4_bce_e1_s50`
- 结果：
  - `F1 = 0.36363`
  - `DSC_TP = 0.60342`

13. `adapter_w4_bce_lr5e5_e1_s50`
- 结果：
  - `F1 = 0.34295`
  - `DSC_TP = 0.60312`
- 结论：
  - adapter 的 pilot 信号放大到 50-volume 后没有稳住

### 更大验证子集结论

14. `tumor_subset_compare_50_finetuned.json`
- 相对原始模型：
  - `F1: 0.17004 -> 0.14965`
  - `DSC_TP: 0.48369 -> 0.50398`

15. `tumor_subset_compare_finetuned.json`
- 相对原始模型：
  - `F1: 0.48930 -> 0.45859`
  - `DSC_TP: 0.64753 -> 0.64873`

### 当前方向 2 结论

- `4-slice` 是最强 pilot-level 信号，但不是稳定总体增益
- `small-lesion weighting` 不是主驱动，只提供有限且不稳定的局部辅助
- `robust loss` 没解决问题
- `decoder-adapter` 在 pilot 上有亮点，但放大后不稳
- 当前最可信结论是：
  - naive lesion reweighting 不能解决检出问题
  - short-window / lesion-aware 微调会产生明显跨子域 trade-off
  - PETCT 是当前方向最明显的失败子域

## 方向 1：Tumor-aware Fine-tuning

### 已完成的主实验

1. `predictoronly_w4_bce_e1_s50`
- 结果：
  - `F1 = 0.34445`
  - `DSC_TP = 0.59997`

2. `predictoronly_w4_bce_lr5e5_e1_s50`
- 结果：
  - `F1 = 0.37223`
  - `DSC_TP = 0.60530`
- 结论：
  - 当前方向 1 最稳的 stage-1 baseline

3. `predictoronly_w4_bce_lr1e5_e1_s50`
- 结果：
  - `F1 = 0.35873`
  - `DSC_TP = 0.60435`
- 结论：
  - `1e-5` 没有比 `5e-5` 更好

4. `predictoronly_w4_smallalpha05_lr5e5_e1_s50`
- 结果：
  - `F1 = 0.16665`
  - `DSC_TP = 0.60513`
- 结论：
  - small-lesion weighting 不适合作为方向 1 默认增强项

5. `predictoronly_w4_consistency005_lr5e5_e1_s50`
- 结果：
  - `F1 = 0.29762`
  - `DSC_TP = 0.60542`
- 结论：
  - weak consistency 比 weighting 温和，但仍伤 `F1`

6. `stage2_predictoronly_w4_bce_lr2e5_e1_s50`
- 结果：
  - `epoch0 F1 = 0.36112`
  - `epoch1 F1 = 0.30555`
  - `epoch1 DSC_TP = 0.60488`
- 结论：
  - 简单 mechanical stage-2 续训无效

7. `fullhead_w4_bce_lr5e5_e1_s50`
- 结果：
  - `F1 = 0.30000`
  - `DSC_TP = 0.59875`
- 结论：
  - 让 pixel decoder 一起训练更差

### 当前方向 1 结论

- 当前最稳的 stage-1 baseline 是：
  - `predictor_only + 4-slice + boundary_sparse + BCE + lr=5e-5`
- 下列增强项都未形成正收益：
  - `small-lesion weighting`
  - `weak consistency`
  - `simple stage-2`
  - `train pixel decoder`

### 方向 1 中规模验证

8. `tumor_subset_compare_50_finetuned.json`
- 当前方向 1 best stage-1 baseline：
  - `F1 = 0.11681`
  - `DSC_TP = 0.48953`
- 相对原始模型 50 例基准：
  - `F1: 0.17004 -> 0.11681`
  - `DSC_TP: 0.48369 -> 0.48953`
- 结论：
  - 方向 1 目前仍然没有在更大验证子集上形成总体性能提升

## 当前整体判断

如果只看“有没有稳定性能提升”，当前答案是：

- `还没有拿到可以放心宣称总体性能提升的结果`

如果看“有没有明确研究结论”，当前答案是：

- `有，而且已经比较清楚`

这些结论包括：

1. `4-slice` 是最强 pilot-level 设计选择，但 deterministic 50-case 复查后不能作为稳定总体增益主张
2. 方向 2 适合写成：
   - analysis / ablation / failure study
3. 方向 1 更像主线，但必须使用非常保守的微调 recipe
4. 现在最值得继续深挖的是：
   - 方向 1 的更大验证

## 2026-04-29 更新：数学创新阶段结果

### Dual-model logit ensemble

50-case deterministic 结果确认：

| Method | F1 | DSC_TP |
| --- | ---: | ---: |
| 原模型 / `alpha=0.0` | 0.131262 | 0.498360 |
| `alpha=0.25` | 0.127662 | 0.499844 |
| `alpha=0.5` | 0.133300 | 0.513930 |
| `alpha=0.75` | 0.129838 | 0.501704 |
| 微调模型 / `alpha=1.0` | 0.107736 | 0.487058 |

结论：

- `alpha=0.5` 是当前最稳的固定融合 baseline
- 增益很小，不能夸大
- PETCT 没有被解决，主要收益仍来自 CT/liver 相关子域

### Agreement gate

50-case deterministic 结果：

| Method | F1 | DSC_TP |
| --- | ---: | ---: |
| `fixed_0.5` | 0.133300 | 0.513930 |
| `gate_linear` | 0.130888 | 0.514442 |
| `gate_hard_0.85` | 0.133446 | 0.513270 |

结论：

- agreement-only gate 没有形成可靠增益
- PETCT 上 agreement 仍高，说明“两个模型一致”不等于“当前病例安全”

### Risk-aware alpha policy

离线策略分析：

| Policy | F1 | DSC_TP |
| --- | ---: | ---: |
| `fixed_0.5` | 0.133300 | 0.513930 |
| `risk_safe_liver05_petct00` | 0.133964 | 0.512910 |
| `group_oracle_f1` | 0.137232 | 0.512824 |

结论：

- 子域风险先验比 agreement-only gate 更有希望
- 但 `group_oracle_f1` 是同集上限，只能作为假设生成，不能作为最终方法
- 更严谨的下一步是扩展到更大验证集，或用不依赖真值的风险特征替代文件名子域

### Observable alpha policy

只用推理时可观测特征做 LOO 阈值策略：

| Policy | F1 | DSC_TP |
| --- | ---: | ---: |
| `fixed_0.5` | 0.133300 | 0.513930 |
| `agreement_hard_085` | 0.133446 | 0.513270 |
| `loo_stump_f1` | 0.124726 | 0.501536 |
| `loo_stump_balanced` | 0.116778 | 0.486134 |

结论：

- 当前 agreement/confidence 特征不够，LOO 后明显不稳
- 这条子线不能继续靠调阈值硬挖
- 若继续做门控，必须加入更强的数学风险特征：预测体积、连通域数量、跨 slice 面积变化、概率熵、存在性校准等

### 更新后的研究判断

- 方向 1 仍有研究价值，但价值集中在“保守融合 / 风险控制”，不是单模型微调
- 方向 2 small-lesion reweighting 已基本可以作为负结果与失败分析
- 当前最值得后台扩展验证的是：
  - `fixed alpha=0.5`
  - `risk_safe_liver05_petct00`
  - `group_oracle_f1` 作为上限参考

### 119-case 中期止损结果

已停止继续跑满 213 例。当前合并 119 例 deterministic 结果如下：

| Method | F1 | DSC_TP |
| --- | ---: | ---: |
| 原模型 / `alpha=0.0` | 0.388434 | 0.665965 |
| `alpha=0.5` | 0.392935 | 0.673108 |
| 微调模型 / `alpha=1.0` | 0.337679 | 0.656945 |
| `risk_safe_liver05_petct00` | 0.388670 | 0.672223 |
| `group_oracle_balanced` | 0.394308 | 0.673071 |

判断：

- 固定 `alpha=0.5` 仍保留小幅双指标提升
- 但收益幅度很小，且 group oracle 的上限也只比固定 `alpha=0.5` 略高
- 因此继续全跑 213 例的研究收益不高
- 当前 fixed-alpha / 粗子域 alpha policy 可以止损；后续应转向新的数学机制，而不是继续扩大这条 sweep
   - 以及更像 recipe 的系统优化

## 2026-04-21 补充：评估随机性与插值尝试

### 新发现：当前评估链路默认带随机性

- 在 `boltzformer decoder` 配置里，推理默认 `do_boltzmann = True`
- 该过程在 attention mask 上使用随机采样
- 因而相同 checkpoint 的重复评估并不完全可复现

### 已完成修复

- 已为评估脚本补充 `disable_boltzmann` 开关
- 该改动只影响实验评估，不改训练逻辑

### 已完成：`alpha = 0.5` 权重插值

10-case quick check，`threshold = 0.3`, `non-NMS`：

- 原模型：
  - `F1 = 0.47486`
  - `DSC_TP = 0.69210`
- 最优微调模型：
  - `F1 = 0.33579`
  - `DSC_TP = 0.77101`
- `alpha = 0.5` 插值模型：
  - `F1 = 0.41525`
  - `DSC_TP = 0.69974`

结论：

- 插值能够缓和 trade-off
- 但还没有达到“同时超过原模型与微调模型”的程度

### 已完成：10-case deterministic 对比

- 原模型：
  - `F1 = 0.42135`
  - `DSC_TP = 0.69610`
- 最优微调模型：
  - `F1 = 0.31722`
  - `DSC_TP = 0.70146`

结论：

- 关闭 boltzmann 后，核心矛盾依旧存在
- 说明问题不是单纯由评估随机性造成的
- 但后续所有比较必须在 deterministic 模式下进行，否则小幅提升没有统计意义

### 已完成：Deterministic Postprocess Sweep

对象：

- 当前最佳 tumor-aware 微调 checkpoint
- 10-case quick check
- `disable_boltzmann = True`

搜索：

- `threshold = 0.2 / 0.3 / 0.4 / 0.5 / 0.6`
- `NMS / non-NMS`

结果：

- 所有设置完全一致：
  - `F1 = 0.31722`
  - `DSC_TP = 0.70146`

结论：

- 当前主线问题不是简单后处理错位
- `postprocess tuning` 不能解决“F1 低、DSC_TP 高”的 trade-off
- 下一阶段更值得做的是：
  - 双模型推理融合
  - 或更明显改变输出分布的训练/推理策略

### 新正信号：Dual-model Logit Ensemble

10-case deterministic quick check，`threshold = 0.3`, `non-NMS`：

- 原模型，`alpha = 0.0`
  - `F1 = 0.42135`
  - `DSC_TP = 0.69610`
- `alpha = 0.25`
  - `F1 = 0.41055`
  - `DSC_TP = 0.69886`
- `alpha = 0.5`
  - `F1 = 0.43486`
  - `DSC_TP = 0.76885`
- `alpha = 0.75`
  - `F1 = 0.42174`
  - `DSC_TP = 0.77198`
- 最优微调，`alpha = 1.0`
  - `F1 = 0.31722`
  - `DSC_TP = 0.70146`

结论：

- 这是目前第一条在 deterministic quick check 上同时超过原模型的明确正信号
- 说明：
  - 原模型与微调模型之间确实存在互补信息
  - 问题不一定非要靠继续训练解决
- 当前最值得优先扩展验证的候选方法：
  - `dual-model logit ensemble (alpha = 0.5)`

### 2026-04-27 补充：25-case deterministic dual-model ensemble

输出：

- [dual_model_ensemble_25_deterministic_merged.json](/media/data2/wujingming/biomedsegfm_challenge/BiomedParse_runtime/train_outputs/tumor_aware_finetuning_preview/dual_model_ensemble_25_deterministic_merged.json)

设置：

- `threshold = 0.3`
- `disable_nms = True`
- `disable_boltzmann = True`
- `slice_batch_size = 1`
- `sequential_offload = True`

结果：

| alpha | F1 | DSC_TP |
| ---: | ---: | ---: |
| 0.0 | 0.190736 | 0.517344 |
| 0.25 | 0.186812 | 0.519900 |
| 0.5 | 0.195372 | 0.549372 |
| 0.75 | 0.189804 | 0.524748 |
| 1.0 | 0.153084 | 0.523140 |

结论更新：

- `alpha = 0.5` 在 25-case deterministic 扩展中仍同时超过原模型：
  - `F1: +0.004636`
  - `DSC_TP: +0.032028`
- 这是当前三个研究方向里最值得继续推进的正信号
- 但增益有明显子域结构：
  - `liver_related` 增益明显
  - `PETCT` 仍然很弱，且高 alpha 会伤害 PETCT
- 下一步应扩展到 50-case deterministic，并继续使用分块/合并机制规避共享 GPU OOM

### 2026-04-28 补充：50-case deterministic dual-model ensemble

输出：

- [dual_model_ensemble_50_deterministic_merged.json](/media/data2/wujingming/biomedsegfm_challenge/BiomedParse_runtime/train_outputs/tumor_aware_finetuning_preview/dual_model_ensemble_50_deterministic_merged.json)

设置：

- `threshold = 0.3`
- `disable_nms = True`
- `disable_boltzmann = True`
- `slice_batch_size = 1`
- `sequential_offload = True`

结果：

| alpha | F1 | DSC_TP |
| ---: | ---: | ---: |
| 0.0 | 0.131262 | 0.498360 |
| 0.25 | 0.127662 | 0.499844 |
| 0.5 | 0.133300 | 0.513930 |
| 0.75 | 0.129838 | 0.501704 |
| 1.0 | 0.107736 | 0.487058 |

结论更新：

- `alpha = 0.5` 仍是最佳固定融合：
  - `F1: +0.002038`
  - `DSC_TP: +0.015570`
- 但 50-case 增益比 25-case 明显缩小
- 增益主要来自 `liver_related`，而不是 `PETCT`
- `PETCT` 上 fixed-alpha ensemble 基本没有解决问题：
  - 原模型 `F1 = 0.05731`, `DSC_TP = 0.43798`
  - `alpha = 0.5` `F1 = 0.05650`, `DSC_TP = 0.43922`
- 因此下一步不应继续盲目扩大固定 alpha，而应转向：
  - `agreement-gated ensemble`
  - `subdomain-aware gating`
  - 或以 PETCT 为核心的失败子域策略
