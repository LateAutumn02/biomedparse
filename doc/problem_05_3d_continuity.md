# 问题 5：3D 连续性差和跨切片抖动

## 结论先行

3D 医学分割不能只看逐切片效果。SAM/文本分割如果按切片或局部独立推理，容易出现断裂、孔洞和跨切片抖动。这个问题适合做论文，尤其适合连接 SAM3 的记忆机制。

推荐路线：

1. 工程上做 SAM3/SAM-Med3D 的跨切片传播和 3D 后处理。
2. 数学上做拓扑/连续性约束。
3. 实验上报告 slice-to-slice consistency、连通域数量和 clDice。

## 本项目证据

- 当前全面测试主要看 Dice，没有系统统计 3D 连续性。
- 未达标器官里包含细长结构和小结构，如血管、脊髓、椎骨、腺体。
- SAM3 记忆机制如果用于 3D volume，正好可解决跨切片一致性。

## 工程方向 A：SAM3 记忆传播式 3D 分割

### 方案

把 3D volume 当作视频序列：

```text
key slice prompt
-> forward propagation
-> backward propagation
-> merge masks
-> 3D connected component cleanup
```

关键帧来自：

- BiomedParse 粗 mask 最大切片。
- 粗 mask 中心切片。
- 多个高置信切片。

### 论文和工具依据

1. **SAM-Med3D**

SAM-Med3D 是 fully learnable 3D promptable segmentation 模型，证明 3D promptable 分割是成立方向。

依据链接：

- https://arxiv.org/abs/2310.15161

2. **3DSAM-adapter**

3DSAM-adapter 从 2D SAM 迁移到 3D 医学分割，尤其关注 3D 空间信息。

依据链接：

- https://arxiv.org/abs/2306.13465

3. **ProMISe**

ProMISe 使用 prompt-driven 3D medical image segmentation，说明单点/少量 prompt 驱动 3D 分割有论文依据。

依据链接：

- https://arxiv.org/abs/2310.19721

### 项目内实验设计

选择结构：

- aorta
- spinal cord
- trachea
- lung
- kidney
- vertebrae

对比：

```text
BiomedParse direct
BiomedParse -> box -> independent SAM3 slices
BiomedParse -> key slices -> SAM3 memory propagation
```

指标：

```text
3D Dice, slice-to-slice Dice, connected components, hole count, clDice
```

## 工程方向 B：3D 后处理和连通域修复

### 方案

不改模型，先做后处理：

- 保留最大连通域。
- 填孔。
- 按 Z 轴插值修复断裂。
- 对血管/脊髓类结构用 skeleton pruning。

### 论文依据

- 医学分割中连通域后处理是常规工程实践。
- clDice 对 tubular structure 的连通性评价和优化提供依据。

## 数学方向 A：clDice / 拓扑保持约束

### 方案

对血管、气管、脊髓等细长结构，Dice 高但断裂仍然不可接受。引入 clDice：

```text
clDice = 2 * Tprec * Tsens / (Tprec + Tsens)
```

其中 `Tprec` 和 `Tsens` 基于 skeleton overlap。

### 论文依据

clDice 在 CVPR 2021 提出，面向 tubular structure segmentation，并给出拓扑保持性质。

依据链接：

- https://arxiv.org/abs/2003.07311
- https://openaccess.thecvf.com/content/CVPR2021/html/Shit_clDice_-_A_Novel_Topology-Preserving_Loss_Function_for_Tubular_Structure_CVPR_2021_paper.html

## 数学方向 B：Persistent Homology 拓扑损失

### 方案

用 Betti number 或 persistent homology 约束 segmentation topology。

```text
L_topo = distance(PH(pred), PH(target_topology))
```

适用：

- 血管连通。
- 管状结构不断裂。
- 器官没有不合理孔洞。

### 论文依据

Persistent homology topological loss 已用于深度图像/体积分割。

依据链接：

- https://pmc.ncbi.nlm.nih.gov/articles/PMC9721526/
- https://papers.nips.cc/paper/8803-topology-preserving-deep-image-segmentation

## 推荐优先级

1. 先做指标统计：slice consistency、component count、clDice。
2. 再做 3D 后处理 baseline。
3. 最后做 SAM3 memory propagation。
4. 拓扑 loss 只有在训练阶段可控时再做。

## 可交付结果

- `topology_metrics.tsv`
- `sam3_memory_propagation_eval.tsv`
- `postprocess_ablation.tsv`
- 论文题目：

```text
Memory-Guided Slice Propagation for Text-Prompted 3D Medical Segmentation
```

## 参考资料

- SAM-Med3D: https://arxiv.org/abs/2310.15161
- 3DSAM-adapter: https://arxiv.org/abs/2306.13465
- ProMISe: https://arxiv.org/abs/2310.19721
- clDice: https://arxiv.org/abs/2003.07311
- Topological loss with persistent homology: https://pmc.ncbi.nlm.nih.gov/articles/PMC9721526/
- Topology-Preserving Deep Image Segmentation: https://papers.nips.cc/paper/8803-topology-preserving-deep-image-segmentation

