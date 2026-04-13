# BiomedParse 无重训连续性 Baseline

## 保留结果

本目录保留的是最终这组肿瘤样本测试结果：

- 目录：[consistency_baseline_20260413_tumor6_aggressive](/media/data2/wujingming/biomedsegfm_challenge/BiomedParse_runtime/eval_outputs/consistency_baseline_20260413_tumor6_aggressive)
- 指标文件：[metrics.json](/media/data2/wujingming/biomedsegfm_challenge/BiomedParse_runtime/eval_outputs/consistency_baseline_20260413_tumor6_aggressive/metrics.json)

## 方法

这是一个“不重训”的体级后处理 baseline，在原始 `postprocess` 之后加入两步：

1. `3D connected component filtering`
2. `slice area smoothing`

对应代码：

- [eval_cvpr25_consistency_baseline.py](/media/data2/wujingming/biomedsegfm_challenge/BiomedParse_runtime/tools/eval_cvpr25_consistency_baseline.py)
- [volume_postprocess.py](/media/data2/wujingming/biomedsegfm_challenge/BiomedParse_runtime/tools/volume_postprocess.py)

## 测试样本

- `CT_AbdTumor_Adrenal_Ki67_Seg_004.npz`
- `CT_AbdTumor_Adrenal_Ki67_Seg_025.npz`
- `CT_AbdTumor_HCC_009.npz`
- `CT_AbdTumor_HCC_064.npz`
- `MR_QIN-PROSTATE-Lesion_PCAMPMRI-00003_0_1_MR.npz`
- `MR_QIN-PROSTATE-Lesion_PCAMPMRI-00010_0_0_MR.npz`

## 参数

- `min_component_voxels = 512`
- `max_area_ratio = 2.0`

## 结论

- `mean F1 = 0.4278 -> 0.5556`
- `mean DSC_TP = 0.60437 -> 0.60437`

说明这种无重训连续性后处理，能减少一部分实例级碎片/误检，提升 `F1`，但对真正更关键的病灶重叠质量 `DSC_TP` 基本没有帮助。

当前判断：

- 这条路线可以保留成轻量 baseline
- 但不适合作为主线创新
- 如果继续做连续性，下一步应转向需要训练的 `cross-slice consistency loss` 或 `cross-slice attention`
