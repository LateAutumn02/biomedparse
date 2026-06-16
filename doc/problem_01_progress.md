# 问题 1 研究进度：低显存推理

## 当前结论

当前 OOM 的主要风险不只是 3D slice 数量大，还和多标签病例的 prompt 数有关。BiomedParse 3D 在模型内部会按 prompt 数复制图像特征，因此 `CT_TotalSeg`、`MR_totalseg` 这类多器官病例更容易 OOM。

本轮实验验证：

- 原始多 prompt 推理在 GPU0 空闲约 20GB 时，能补跑部分 13-15 prompt 的病例。
- 原始多 prompt 推理仍然无法跑通 `CT_TotalSeg` 和 `MR_totalseg` 的大部分剩余病例。
- `prompt-chunk=2` 可以跑通原始 OOM 病例，最终将剩余 30 个 OOM 多标签病例全部补跑完成。
- 在两个对照病例上，`prompt-chunk=2` 的整体 Dice 损耗小于 0.001。
- 代价是推理明显变慢。

## 实验环境

- GPU：NVIDIA GeForce RTX 5090，单卡 32GB。
- CUDA 设备：GPU0。
- 模型：`BiomedParse_runtime/biomedparse_v2.ckpt`。
- 脚本：`BiomedParse_runtime/tools/per_label_full_survey.py`。
- 正常补跑日志：`BiomedParse_runtime/eval_outputs/per_label_survey/remaining_gpu0_normal_retry.log`。
- prompt-chunk 日志：`BiomedParse_runtime/eval_outputs/per_label_survey/prompt_chunked_gpu0.log`。

## 实验 1：原始多 prompt 补跑

命令：

```bash
CUDA_VISIBLE_DEVICES=0 \
/media/data2/wujingming/conda/envs/biomedparse_repro/bin/python \
BiomedParse_runtime/tools/per_label_full_survey.py \
--slice-batch-size 1
```

结果：

| 病例 | 数据集 | 结果 | DSC |
|---|---|---:|---:|
| `CT_AMOS_amos_0287.npz` | CT_AMOS | 成功 | 0.8150 |
| `CT_AbdomenAtlas_BDMAP_00006548.npz` | CT_AbdomenAtlas | 成功 | 0.9133 |

失败：

- `CT_TotalSeg` 剩余病例均 OOM。
- `CT_totalseg-vertebrae` 剩余病例均 OOM。
- `MR_totalseg` 剩余病例均 OOM。
- `US_Low-limb` 剩余病例均 OOM。

最终剩余未完成病例数：

```text
30
```

结论：

原始多 prompt 模式在 GPU0 空闲约 20GB 时可以补掉一部分非 TotalSeg 大病例，但不足以解决主要 OOM 残留。

## 实验 2：prompt-chunk 补跑

命令：

```bash
CUDA_VISIBLE_DEVICES=0 \
/media/data2/wujingming/conda/envs/biomedparse_repro/bin/python \
BiomedParse_runtime/tools/per_label_full_survey.py \
--slice-batch-size 1 \
--prompt-chunk-size 2
```

先期可行性样本：

| 病例 | 数据集 | 结果 | DSC |
|---|---|---:|---:|
| `CT_AMOS_amos_0214.npz` | CT_AMOS | 成功 | 0.9279 |

该病例此前在原始补跑中 OOM，说明 prompt 分组对显存确实有效。

剩余 OOM 全量补跑结果：

| 数据集/类别 | 成功补跑病例数 |
|---|---:|
| `CT_TotalSeg_cardiac` | 9 |
| `CT_TotalSeg_muscles` | 6 |
| `CT_TotalSeg_organs` | 4 |
| `CT_totalseg-vertebrae` | 3 |
| `MR_totalseg` | 4 |
| `US_Low-limb` | 4 |
| 合计 | 30 |

最终汇总：

```text
label_rows: 6174
tumor_rows: 686
organ_summary: 238
tumor_summary: 47
missing_multi: 0
rerun_count: 30
elapsed_sec: 6001.14
```

补跑后逐标签报告变化：

| 指标 | 补跑前 | 补跑后 |
|---|---:|---:|
| 去重后 Dice > 0.85 的器官/结构 | 28 | 35 |
| 去重后 Dice >= 0.75 的器官/结构 | 59 | 74 |
| Dice > 0.85 的数据集-器官组合 | 49 | 62 |
| Dice >= 0.75 的数据集-器官组合 | 104 | 129 |
| 尚未完成逐标签补跑的多标签病例 | 30 | 0 |
| 准确度未知的器官/结构名称 | 85 | 0 |

## 实验 3：prompt-chunk 精度损耗对比

对两个原始多 prompt 已成功病例，重新使用 `prompt-chunk=2` 推理，并与原始多 prompt 预测比较。

### 结果

| 病例 | 标签数 | 原始多 prompt DSC | prompt-chunk DSC | 差值 | 逐标签平均差值 | 最差单标签差值 | chunk 耗时 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `CT_AMOS_amos_0287.npz` | 15 | 0.8150 | 0.8143 | -0.0007 | -0.000673 | -0.022969 | 230.8 秒 |
| `CT_AbdomenAtlas_BDMAP_00006548.npz` | 13 | 0.9133 | 0.9130 | -0.0003 | -0.000281 | -0.004684 | 181.7 秒 |

### 结论

在这两个病例上，`prompt-chunk=2` 的整体 DSC 下降均小于 0.001，初步可以认为近似无损。

但需要注意：

- `prompt-chunk=2` 明显更慢。
- 单标签最差差值在 `CT_AMOS_amos_0287.npz` 上达到 -0.022969，说明个别小结构或相邻结构仍可能受影响。
- 当前只验证了 2 个病例，不足以作为最终结论。

## 技术解释

BiomedParse 3D 的推理过程中，prompt 数越多，图像特征复制越多：

```text
feature memory roughly scales with number_of_prompts
```

因此：

- 少量 prompt 病例主要受 slice 数、图像尺寸影响。
- TotalSeg/MR_totalseg 这类多标签病例同时受 prompt 数和 3D 体积影响。

`prompt-chunk` 的核心策略是：

```text
把 P 个 prompt 拆成多个小组，每组单独 forward；
每组输出搬到 CPU；
最后在 CPU 上合并多标签 mask。
```

这样降低 GPU 峰值显存，但增加推理次数。

## 当前判断

可以把 `prompt-chunk` 作为 OOM fallback，而不是默认推理方式。原因是它能解决 OOM，但速度慢，且个别标签仍可能有小幅 Dice 波动。

推荐策略：

```text
1. 默认使用原始多 prompt 推理。
2. 如果 OOM，自动切换 prompt-chunk=4。
3. 如果仍 OOM，切换 prompt-chunk=2。
4. 如果仍 OOM，再考虑 slice/space sliding window。
```

## 下一步实验

### 实验 A：扩大精度对照

选择 20 个原始多 prompt 能跑通的病例：

- CT_AMOS 5 例
- CT_AbdomenAtlas 5 例
- CT_TotalSeg 小体积 5 例
- MR_totalseg 小体积 5 例

比较：

```text
原始多 prompt
prompt-chunk=4
prompt-chunk=2
```

记录：

```text
DSC, per-label Dice, peak memory, seconds
```

### 实验 B：剩余 30 个 OOM 病例补跑

状态：已完成。

优先顺序：

```text
CT_TotalSeg -> MR_totalseg -> CT_totalseg-vertebrae -> US_Low-limb
```

实际策略：

```text
直接使用 prompt-chunk=2；
30 个剩余 OOM 病例全部完成；
没有继续进入空间 sliding window。
```

### 实验 C：显存曲线

选 3 个病例，分别测试：

```text
prompt_chunk_size = all, 8, 4, 2, 1
```

输出：

```text
prompt_chunk_size, peak_memory_mb, seconds, DSC
```

用于画显存-速度-精度曲线。

## 目前不应夸大的点

不能写：

```text
已经提出成熟低显存推理算法。
```

可以写：

```text
验证 prompt 分组推理能够降低多标签 3D 病例的显存压力，已完成 30 个原始 OOM 病例补跑，并在两个对照病例上保持整体 Dice 近似无损。
```

## 2026-06-16 Reference Attention 进度

### 已完成

- `ratio_025`、`ratio_050` 两组 reference dense attention full finetune 均已训练完成。
- 训练使用 56 个 indexed train datasets，每组 5 epochs。
- 完成低 Dice 任务 manifest：
  `BiomedParse_runtime/eval_outputs/reference_full_finetune_20260614/eval_manifest_low_dice.json`
- Manifest 覆盖 17 个验证数据集、170 个 `dataset x label` 任务。
- 评估改为 sample5：每个验证数据集最多 5 个病例，batch size 16。
- `ratio_025_sample5_bs16` 已完成 162 个覆盖任务。

### 阶段性结果

`ratio_025_sample5_bs16`：

```text
Dice mean gain: -0.0063
lesion F1 mean gain: -0.0127
Dice positive/negative tasks: 66 / 95
correct > wrong Dice tasks: 89
```

`ratio_050_sample5_bs16`：

```text
截至 2026-06-16 10:30 完成 84 个任务，续跑中。
Dice mean gain: -0.0041
lesion F1 mean gain: -0.0179
```

### 当前判断

当前 reference attention 实验没有证明该方法有效。correct reference 的优势不稳定，wrong reference 仍经常接近或超过 correct reference。该方向目前应记录为负结果和失败分析，后续若继续，需要新增 reference quality gate、top-k support set、wrong-reference suppression 以及 decoder-adapter-only baseline。
