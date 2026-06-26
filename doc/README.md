# 问题导向研究文档

以后研究文档统一放在 `doc/`，按问题编号维护。每个问题文档采用同一套格式：

```text
结论先行
本项目证据
工程方向 A/B
数学方向 A/B
论文/工具依据
项目内实验设计
推荐优先级
可交付结果
参考资料
```

## 当前问题列表

| 编号 | 问题 | 文档 |
|---:|---|---|
| 1 | 模型推理显存占用过大 | [problem_01_inference_memory.md](problem_01_inference_memory.md) |
| 2 | 肿瘤 F1 低，总是检测不到 | [problem_02_tumor_f1_low.md](problem_02_tumor_f1_low.md) |
| 3 | 项目书要求 CT/MRI 结合，当前融合不足 | [problem_03_ct_mri_fusion.md](problem_03_ct_mri_fusion.md) |
| 4 | 文本 prompt 和真实分割目标不对齐 | [problem_04_prompt_target_alignment.md](problem_04_prompt_target_alignment.md) |
| 5 | 3D 连续性差和跨切片抖动 | [problem_05_3d_continuity.md](problem_05_3d_continuity.md) |
| 6 | CT/MRI 融合不是简单拼接，而是文本门控 | [problem_06_text_gated_ct_mri_fusion.md](problem_06_text_gated_ct_mri_fusion.md) |
| 7 | 验收指标驱动的器官选择和模型组合 | [problem_07_metric_driven_model_routing.md](problem_07_metric_driven_model_routing.md) |
| 8 | 补充外部数据集如何接入训练 | [problem_08_external_dataset_integration.md](problem_08_external_dataset_integration.md) |
| 9 | 图像示例提示如何进入 BiomedParse | [problem_09_image_reference_prompt.md](problem_09_image_reference_prompt.md) |

## 实验记录

| 日期 | 主题 | 文档 |
|---|---|---|
| 2026-06-13 | Reference Attention 多数据集联合实验 | [reference_attention_multidataset_experiment_2026-06-13.md](reference_attention_multidataset_experiment_2026-06-13.md) |
| 2026-06-18 | Reference Prompt 低 Dice 数据集实验记录 | [reference_prompt_low_dice_experiment_2026-06-18.md](reference_prompt_low_dice_experiment_2026-06-18.md) |
| 2026-06-26 | Reference Prompt 两条方法线组会汇报 | [group_meeting_report_2026-06-26_reference_prompt.md](group_meeting_report_2026-06-26_reference_prompt.md) |

## 想法整理

| 主题 | 文档 |
|---|---|
| Reference Prompt 后续方法主线 | [reference_prompt_ideas/README.md](reference_prompt_ideas/README.md) |

## 优先级建议

短期最值得做：

1. 文本粗分割到 SAM3 精分割的自动提示生成，归入问题 4 和问题 5 的交叉方向。
2. 肿瘤漏检召回优先，归入问题 2。
3. 显存预算感知推理，归入问题 1。

中期值得做：

1. 文本门控 CT/MRI 融合，归入问题 3 和问题 6。
2. 验收指标驱动的模型路由，归入问题 7。
3. 外部数据集接入和 adapter 微调，归入问题 8。

不建议优先做：

- 没有实验抓手的纯公式 loss。
- 没有配对数据的强 CT/MRI 像素级融合。
- 只改 prompt、但不统计 prompt 方差和失败案例的实验。
