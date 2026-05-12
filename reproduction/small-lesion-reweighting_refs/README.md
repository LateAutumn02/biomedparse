# Small Lesion Reweighting Reference Repos

当前分支：`research-small-lesion-reweighting`

这个目录用于集中存放当前 `small-lesion-reweighting` 方向会参考的公开代码仓库。目标不是把它们都立刻跑通，而是先把高价值参考代码固定到本地，后续做方法设计、loss 对比、训练配方对照时可以直接查。

## 已拉取仓库

### 1. 肿瘤专项微调 / foundation model adaptation

- `fewshot-finetuning`
  - 仓库：`https://github.com/jusiro/fewshot-finetuning`
  - 价值：参数高效微调、volumetric adaptation、foundation model 迁移配方

- `MoME`
  - 仓库：`https://github.com/ZhangxinruBIT/MoME`
  - 价值：多模态病灶 foundation model，适合参考 lesion-specific adaptation

- `DeSAM`
  - 仓库：`https://github.com/yifangao112/DeSAM`
  - 价值：SAM 医学适配思路，适合参考轻量适配模块

- `SAM-Med2D`
  - 仓库：`https://github.com/OpenGVLab/SAM-Med2D`
  - 价值：医学 SAM 适配基础强基线，适合参考 prompt / encoder / decoder 改造方式

- `SegVol`
  - 仓库：`https://github.com/BAAI-DCAI/SegVol`
  - 价值：体数据 foundation-style segmentation，对 volumetric medical segmentation 很有参考意义

### 2. 小病灶 / reweighting / loss 设计

- `t-loss`
  - 仓库：`https://github.com/Digital-Dermatology/t-loss`
  - 价值：鲁棒 segmentation loss，适合参考难例与噪声条件下的 loss 设计

- `M-SAM`
  - 仓库：`https://github.com/nanase1025/M-SAM`
  - 价值：医学场景下的小目标与病灶分割思路，适合参考 lesion-oriented adaptation

### 3. 3D / 2.5D / cross-slice consistency

- `3DSAM-adapter`
  - 仓库：`https://github.com/med-air/3DSAM-adapter`
  - 价值：3D 医学数据上的 SAM 适配，适合参考 3D/2.5D bridging

- `segment-anything-medical-evaluation`
  - 仓库：`https://github.com/mazurowski-lab/segment-anything-medical-evaluation`
  - 价值：医学分割基础实证比较，适合作为实验设计参考

- `segment-anything2-medical-evaluation`
  - 仓库：`https://github.com/mazurowski-lab/segment-anything2-medical-evaluation`
  - 价值：更新版 medical evaluation，对比 SAM2 / newer foundation setup 有帮助

## 当前建议的使用顺序

按你现在这条主线，优先看这些：

1. `fewshot-finetuning`
2. `t-loss`
3. `MoME`
4. `3DSAM-adapter`
5. `segment-anything-medical-evaluation`

一句话理解：

- `fewshot-finetuning` 看微调配方
- `t-loss` 看 loss / reweighting 思路
- `MoME` 看病灶专项 foundation model 叙事
- `3DSAM-adapter` 看 3D 适配方式
- `segment-anything-medical-evaluation` 看实验设计和 baseline 组织
