# BiomedParse 创新方向待办

目标：围绕 `BiomedParse` 这条线，逐项验证哪些方向既有论文价值，又能真正提高最终肿瘤分割准确率。

## 当前总判断

目前主线目标应该明确收敛为：

- 优先做能够提高最终分割准确率的方向
- 不再把“prompt 写得更好”当成主要创新预期
- 研究设计要贴合真实应用场景：术前与放疗默认患者已确认存在肿瘤

基于目前实验，prompt 方向的结论是：

- prompt 仍然重要
- 但它的重要性主要体现在“不要把 prompt 写坏”
- 而不是“通过自由改写 prompt 来稳定提高最终准确率”

换句话说：

- prompt 更适合作为辅助优化方向
- 不适合作为当前论文主线

基于当前应用场景，`existence detection` 的定位也需要调整：

- 如果目标场景是筛查或开放场景，existence detection 很重要
- 但如果目标场景是术前和放疗，患者通常已经确认存在肿瘤
- 此时核心问题不是“有没有肿瘤”，而是“肿瘤边界准不准、层间稳不稳、是否误分相似结构”

因此：

- existence detection 不是完全没价值
- 但不应该作为当前最优先主线
- 为了专门做它去构建大量无肿瘤负样本，当前性价比不高

## 按“提高最终准确率”重新排序后的优先级

### 主线方向

1. 肿瘤专项微调
2. 2.5D Prompt-aware Consistency
3. Text-guided Hard Negative Suppression
4. 器官先验 + 病灶二阶段分割
5. Existence Detection 校准

### 辅助方向

6. Prompt Ensemble / Prompt Template Retrieval
7. 器官-肿瘤层级文本建模
8. Prompt Robustness 分析
9. 训练分布内 Prompt Augmentation
10. 不确定性建模与拒识机制

## 优先级列表

1. Prompt 优化与 Prompt Ensemble
   - 核心问题：prompt 能否作为辅助模块提升结果，而不是作为主线涨点手段？
   - 当前判断：单纯改 prompt wording 不能作为主线，最多作为辅助方向。
   - 当前状态：进行中

2. Existence Detection 校准
   - 核心问题：在需要时，BiomedParse 自带的 object existence detection，能否通过阈值和校准减少肿瘤假阳性？
   - 当前状态：待做

3. 肿瘤专项微调
   - 核心问题：通用 foundation model 微调成 tumor-specialized 版本，能否稳定提升 BraTS / HCC / 前列腺病灶等任务？
   - 当前状态：待做

4. 小病灶重加权
   - 核心问题：针对 small tumor / sparse slices，是否需要额外的 loss weighting 或 slice reweighting？
   - 当前状态：待做

5. 2.5D Prompt-aware Consistency
   - 核心问题：利用 BiomedParse 的 slice-based 3D 推理机制，是否能加相邻切片一致性约束，减少层间跳变？
   - 当前状态：待做

6. Text-guided Hard Negative Suppression
   - 核心问题：能否显式抑制血管、囊肿、术后腔隙等与肿瘤相似的 hard negative？
   - 当前状态：待做

7. 器官-肿瘤层级文本建模
   - 核心问题：先器官、再病灶、再亚型的层级 prompt，是否优于平铺式 prompt？
   - 当前状态：待做

8. 二阶段分割 + verifier 重判
   - 核心问题：先分割，再判定预测是否可信，能否减少假阳性并改善 fail cases？
   - 当前状态：待做

9. Prompt Robustness 分析
   - 核心问题：BiomedParse 对 prompt wording、术语风格、长度变化是否敏感？
   - 当前状态：待做

10. 不确定性建模与拒识机制
    - 核心问题：在模糊病灶或文本歧义场景下，模型能否拒绝不可靠预测？
    - 当前状态：待做

## 第 1 项实验备注

### 为什么先做这个

- 实现门槛最低
- 能快速判断一条常见直觉是否成立：
  - “prompt 更具体就会更好”
- 如果这个直觉都不成立，后续论文就不能把重点放在单纯 prompt wording 上

### 当前已知信息

- `3D_train_npz_all` 原始训练 `npz` 本身不带 `text_prompts`
- BiomedParse 在预处理时通过外部 `class_prompts.json` 注入 prompt
- 验证集 `3D_val_npz` 中的肿瘤 prompt 已经比较医学化，例如：
  - `Liver tumors detected in abdominal CT imaging`
  - `Abdominal CT depiction of adrenocortical carcinoma`
  - `Segmentation of prostate lesions on pelvic MRI scans`
  - `Visualization of non-enhancing tumor core in head post-contrast T1-weighted MR`

### 初步假设

- 短 prompt（如 `liver tumor`）可能会退化
- 更具体的临床 prompt 不一定比原始 prompt 更好
- 原始 prompt 可能已经接近训练分布

### 当前执行计划

1. 选取单类肿瘤验证 case
2. 比较三类 prompt：
   - 原始 prompt
   - 短泛化 prompt
   - 更具体临床 prompt
3. 观察单例与平均指标变化
4. 再决定后续是否值得做 prompt ensemble

### 第 1 轮实验结果

- 实验脚本：`tools/biomedparse_prompt_sweep.py`
- 输出结果：`results/biomedparse_prompt_sweep_20260413.json`
- 测试 case：6 个单类肿瘤 volume
  - 2 个 adrenal tumor
  - 2 个 HCC
  - 2 个 prostate lesion

平均结果如下：

- `original`
  - `mean_F1 = 0.44445`
  - `mean_DSC_TP = 0.60433`
- `clinical_specific`
  - `mean_F1 = 0.37500`
  - `mean_DSC_TP = 0.59418`
- `short_generic`
  - `mean_F1 = 0.13888`
  - `mean_DSC_TP = 0.28273`

### 当前结论

- 短泛化 prompt 明显退化，说明 BiomedParse 对肿瘤任务的 prompt 语义并不宽松。
- 手工写得“更具体”的临床 prompt，并没有整体超过原始 prompt。
- 目前最好的基线仍然是 case 自带的原始 prompt。
- 这支持一个更谨慎的判断：
  - BiomedParse 更像是学习了“训练分布里的医学化措辞”
  - 而不是简单学会了一个可以任意改写的开放语义空间
- 因此 prompt 方向不适合继续作为当前主线创新
- 后续 prompt 相关工作只保留为辅助研究：
  - 用来建立合理 baseline
  - 用来避免因 prompt 写坏而低估模型
  - 不再把它当成主要提准确率工具

### 对后续的启示

- 第 1 项不值得继续只做“prompt 写得更长/更专业”
- prompt 方向当前降级为辅助方向，不再作为主要涨点路线
- 后续更应该优先投入的是：
  - 肿瘤专项微调
  - 2.5D consistency
  - hard negative suppression
  - 器官先验约束
- existence detection 暂时降级：
  - 原因不是它没意义
  - 而是它与当前术前/放疗场景不完全匹配
  - 且需要额外构建负样本，当前成本偏高
- 如果以后还回到 prompt，优先考虑：
  - prompt ensemble
  - template retrieval
  - 层级 prompt
