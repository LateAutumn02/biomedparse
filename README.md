# BiomedParse Reference Prompt Workspace

这个仓库是 BiomedParse 医学分割复现实验和 reference image prompt 研究的工作区。

当前主线不是继续做 Flask demo，也不是依赖小规模微调硬追 BiomedParse 基础模型，而是验证：

```text
reference image + reference mask
能否作为非微调或轻微调的视觉提示，
弥补 text prompt 缺少空间约束的问题。
```

## 当前进度

已完成：

1. BiomedParse 多数据集摸底评估。
2. 输入级 reference 融合实验。
3. Dense reference attention 微调实验。
4. 多 reference 检索可视化。
5. reference mask 位置稳定性分析。
6. 组会汇报 PPT。

当前判断：

```text
直接把 reference 塞进输入通道不稳定。
Dense attention 在 BraTS 低 Dice 任务上有信号，但 correct/wrong reference 差距仍弱。
下一步应做 reference heatmap / spatial prompt：
    appearance heatmap
    position prior
    fixedness / mobility adaptive fusion
    reliability-aware multi-reference aggregation
```

核心文档：

| 文件 | 内容 |
|---|---|
| `doc/group_meeting_report_2026-06-26_reference_prompt.md` | reference prompt 阶段性组会报告 |
| `doc/reference_prompt_low_dice_experiment_2026-06-18.md` | 低 Dice 数据集 reference 实验记录 |
| `doc/reference_prompt_ideas/` | 多 ref、热力图、位置/外观平衡等方法整理 |
| `projects/reference_prompt_progress_20260626_ppt169_20260626/exports/reference_prompt_progress_20260626_20260626_102303.pptx` | 最新汇报 PPT |

## 仓库结构

| 路径 | 是否进 Git | 说明 |
|---|---:|---|
| `BiomedParse/` | 是 | BiomedParse 模型代码 |
| `BiomedParse_runtime/tools/` | 是 | 训练、评估、检索、可视化脚本 |
| `BiomedParse_runtime/eval_outputs/**/{REPORT.md,summary.json,metadata.json,csv}` | 是 | 轻量实验结果 |
| `doc/` | 是 | 研究文档和进度记录 |
| `projects/` | 部分 | 只保留 PPT source/spec/exported pptx，忽略中间 SVG 和图片缓存 |
| `dataset/` | 否 | 医学数据，本地放置 |
| `BiomedParse_runtime/biomedparse_v2.ckpt` | 否 | BiomedParse 权重，约 4.2G |
| `BiomedParse_runtime/local_hf/` | 否 | HuggingFace 本地缓存，约 1.7G |
| `BiomedParse_runtime/reference_indices_compact/` | 否 | reference 向量索引，约 11G |
| `BiomedParse_runtime/train_outputs/` | 否 | 训练 checkpoint 和日志，本机已清理到约 169M |
| `reference/` | 否 | 第三方论文/代码参考仓库 |

## 换机器恢复步骤

### 1. 克隆仓库

```bash
git clone https://github.com/LateAutumn02/biomedparse.git
cd biomedparse
git checkout dev
```

如果使用 SSH：

```bash
git clone git@github.com:LateAutumn02/biomedparse.git
cd biomedparse
git checkout dev
```

### 2. 准备 Python 环境

当前实验使用的本地环境名：

```text
biomedparse_repro
```

建议新机器上也创建同名 conda 环境，避免脚本里的默认路径需要改太多。

已有脚本里部分路径写死为：

```text
/media/data2/wujingming/conda/envs/biomedparse_repro/bin/python
```

如果新机器路径不同，优先通过环境变量覆盖：

```bash
export PY=/path/to/conda/envs/biomedparse_repro/bin/python
```

或者直接调用当前环境的 python：

```bash
conda activate biomedparse_repro
python BiomedParse_runtime/tools/...
```

### 3. 放置 BiomedParse 权重

必须放在：

```text
BiomedParse_runtime/biomedparse_v2.ckpt
```

当前本机大小约：

```text
4.2G
```

这个文件不进 GitHub，需要从本机、服务器或网盘同步。

### 4. 放置 HuggingFace 本地缓存

当前使用：

```text
BiomedParse_runtime/local_hf/openai_clip_vit_base_patch32/
```

当前大小约：

```text
1.7G
```

如果不复制 `local_hf`，第一次运行可能会尝试联网下载 CLIP 相关文件。为了离线稳定复现，建议直接同步整个目录：

```text
BiomedParse_runtime/local_hf/
```

### 5. 放置数据集

项目默认使用以下目录：

```text
dataset/3D_train_npz
dataset/3D_train_npz_all
dataset/3D_val_npz
dataset/3D_val_gt/3D_val_gt_text
```

说明：

```text
3D_val_npz 和 3D_val_gt 在本项目里按 held-out test set 使用。
不要把测试 GT 用于正式 reference 检索。
```

这些数据不进 GitHub，需要单独同步。

### 6. 放置或重建 reference 索引

当前 compact reference index 默认路径：

```text
BiomedParse_runtime/reference_indices_compact/
```

当前本机大小约：

```text
11G
```

如果已经有索引，直接同步这个目录最快。

如果要重建，使用：

```bash
python BiomedParse_runtime/tools/build_reference_vector_index.py \
  --all-root dataset/3D_train_npz \
  --output-root BiomedParse_runtime/reference_indices_compact \
  --device cuda
```

也可以使用已有分片脚本：

```bash
bash BiomedParse_runtime/tools/run_reference_index_shards.sh
```

### 7. 训练输出和 checkpoint

历史训练输出默认在：

```text
BiomedParse_runtime/train_outputs/
```

本机已清理废弃实验，只保留当前 reference attention 方向里最有价值的 positive-only top-1 dense reference 两组结果。当前大小约：

```text
169M
```

这些不进 GitHub。需要继续旧实验时再同步对应子目录，不建议整目录无脑复制。

当前保留：

```text
BiomedParse_runtime/train_outputs/reference_retrain_5profiles_dense_20260617_positive_top1_long
BiomedParse_runtime/train_outputs/reference_retrain_nonbrats_dense_20260618_positive_top1_long
```

每个子任务只保留：

```text
best_reference_gain.pt
config.json
metrics.jsonl
val_epoch_*.jsonl
train.log
```

已删除：

```text
epoch_*.pt
last.pt
full finetune / input fusion / top3 / smoke / head-only / strong / consistency 等废弃训练目录
```

## 常用命令

### 多 reference 检索可视化

```bash
python BiomedParse_runtime/tools/visualize_multi_ref_retrieval.py \
  --output-dir BiomedParse_runtime/eval_outputs/multi_ref_retrieval_20260626 \
  --device cuda
```

输出：

```text
BiomedParse_runtime/eval_outputs/multi_ref_retrieval_20260626/
```

该目录下 Git 只保留轻量 `metadata.json`、`summary.json`、`REPORT.md`，PNG 图默认忽略。

### Reference 位置稳定性分析

```bash
python BiomedParse_runtime/tools/analyze_reference_spatial_stability.py \
  --multi-ref-dir BiomedParse_runtime/eval_outputs/multi_ref_retrieval_20260626 \
  --output-dir BiomedParse_runtime/eval_outputs/reference_spatial_stability_20260626
```

输出：

```text
BiomedParse_runtime/eval_outputs/reference_spatial_stability_20260626/
```

核心指标：

```text
fixedness = 1 - mobility
mobility = 0.65 * XY spread + 0.25 * Z spread + 0.10 * size variation
```

### Target-aware oracle 可视化

脚本：

```text
BiomedParse_runtime/tools/visualize_target_aware_ref_retrieval.py
```

注意：

```text
这个脚本使用 query GT mask 做目标区域分析，只能作为 oracle 上限诊断。
不能作为正式推理方法。
```

相关输出默认忽略，不提交 GitHub。

## 下一步建议

优先实现：

```text
Text-constrained full-image retrieval
        ↓
Reference foreground/background/boundary prototype
        ↓
Query全图patch appearance heatmap
        ↓
Position prior heatmap
        ↓
fixedness/mobility adaptive fusion
        ↓
logit-level fusion
```

第一版实验对照：

```text
text-only
appearance only
position only
fixed alpha/beta
spatial-stability adaptive alpha/beta
top-1 vs top-k weighted
wrong/random reference
```

必须同时报告：

```text
Dice
lesion-level F1 / recall / precision
FP/case
correct-wrong gap
heatmap GT-in vs GT-out score gap
```

## GitHub 推送说明

本仓库不提交：

```text
dataset/
BiomedParse_runtime/biomedparse_v2.ckpt
BiomedParse_runtime/local_hf/
BiomedParse_runtime/reference_indices*/
BiomedParse_runtime/train_outputs/
reference/
```

推送前检查：

```bash
git status --short
git diff --cached --name-only | rg '\\.(ckpt|pt|pth|npy|npz|nii|png|jpg)$|dataset/|train_outputs|reference_indices' || true
```

配置远端：

```bash
git remote add origin https://github.com/LateAutumn02/biomedparse.git
```

推送：

```bash
git push -u origin dev
```

GitHub 不支持账号密码推送。需要使用：

```text
1. GitHub Personal Access Token
2. SSH key
3. gh auth login 浏览器授权
```
