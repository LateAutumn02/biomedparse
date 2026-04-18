# BiomedSegFM 挑战工作区说明

## 1. 当前状态

这是一个围绕 `BiomedParse v2` 做本地推理、可视化和挑战数据适配的工作区。

当前已经确认的状态：

- 挑战数据集已经就位，主数据目录是 [dataset](/media/data2/wujingming/biomedsegfm_challenge/dataset)
- 主代码目录是 [BiomedParse](/media/data2/wujingming/biomedsegfm_challenge/BiomedParse)
- 模型权重和本地运行依赖在 [BiomedParse_runtime](/media/data2/wujingming/biomedsegfm_challenge/BiomedParse_runtime)
- 本地 3D 单样本 GPU 推理已经跑通
- 单样本可视化已经生成
- 根目录中已经清理掉超大日志和不再使用的 `.hf`

## 2. 目录说明

- [dataset](/media/data2/wujingming/biomedsegfm_challenge/dataset)
  挑战数据集本体，体量最大，不建议随意移动。

- [BiomedParse](/media/data2/wujingming/biomedsegfm_challenge/BiomedParse)
  当前用于推理、评估和可视化的主代码目录。已经删掉了论文作图、示例数据等明显无关的大文件，只保留运行相关内容。

- [reproduction](/media/data2/wujingming/biomedsegfm_challenge/reproduction)
  预留给后续研究中需要复现、对比或临时接入的外部代码。

- [BiomedParse_runtime](/media/data2/wujingming/biomedsegfm_challenge/BiomedParse_runtime)
  运行时目录，包含：
  - 模型权重 [biomedparse_v2.ckpt](/media/data2/wujingming/biomedsegfm_challenge/BiomedParse_runtime/biomedparse_v2.ckpt)
  - 本地 tokenizer 依赖 [local_hf/openai_clip_vit_base_patch32](/media/data2/wujingming/biomedsegfm_challenge/BiomedParse_runtime/local_hf/openai_clip_vit_base_patch32)
  - 后续评估输出建议也放在这里

- [outputs](/media/data2/wujingming/biomedsegfm_challenge/outputs)
  现在只保留小体积结果文件，不再存放原始大日志。

## 2.1 Git 跟踪说明

当前 `.gitignore` 的原则是：

- `BiomedParse/` 与 `reproduction/` 不再整目录忽略，主代码和后续复现代码都会被 git 看到
- `dataset/`、`BiomedParse_runtime/`、`outputs/` 默认忽略
- `reproduction/cache/` 继续忽略

因此现在 git 视角下大致分为两类：

- 会进入 git 视野：`README.md`、`.gitignore`、`BiomedParse/` 下的代码改动，以及 `reproduction/` 中后续新增的复现代码
- 默认不会进入 git 视野：数据集、运行时权重/缓存、评测输出、可视化产物

如果 IDE 里 Source Control 还只显示 `README.md`，通常不是要重启 IDE，而是下面几种原因之一：

- 文件树或 Source Control 视图还没刷新
- `BiomedParse/` 被折叠成目录变化，没有展开显示
- IDE 仍在使用旧的 git ignore 缓存

命令行里当前 git 实际已经能看到这些未跟踪项：

- `.gitignore`
- `README.md`
- `BiomedParse/`

## 3. 数据格式

当前代码已经可以直接识别挑战验证集的 3D `.npz` 结构。

图像样本字段示例：

- `imgs`
- `boxes`
- `spacing`
- `text_prompts`

GT 样本字段示例：

- `gts`
- `spacing`

当前已确认兼容的目录：

- [dataset/3D_val_npz](/media/data2/wujingming/biomedsegfm_challenge/dataset/3D_val_npz)
- [dataset/3D_val_gt/3D_val_gt_text](/media/data2/wujingming/biomedsegfm_challenge/dataset/3D_val_gt/3D_val_gt_text)

## 4. 已完成的修改

### 4.1 推理链路修复

已修复 [inference.py](/media/data2/wujingming/biomedsegfm_challenge/BiomedParse/inference.py)：

- 修正 Hydra 配置路径
- 默认使用 [BiomedParse_runtime/biomedparse_v2.ckpt](/media/data2/wujingming/biomedsegfm_challenge/BiomedParse_runtime/biomedparse_v2.ckpt)
- 使其能够在当前工作区直接执行单样本推理

### 4.2 离线 tokenizer 适配

已修改 [seem_language_encoder.yaml](/media/data2/wujingming/biomedsegfm_challenge/BiomedParse/configs/model/sem_seg_head/predictor/language_encoder/seem_language_encoder.yaml)：

- 不再依赖根目录 `.hf`
- 改为使用 [BiomedParse_runtime/local_hf/openai_clip_vit_base_patch32](/media/data2/wujingming/biomedsegfm_challenge/BiomedParse_runtime/local_hf/openai_clip_vit_base_patch32)
- 避免离线环境下访问 Hugging Face 失败

### 4.3 直接评估脚本

已新增 [eval_cvpr25_direct.py](/media/data2/wujingming/biomedsegfm_challenge/BiomedParse/eval_cvpr25_direct.py)：

- 用现有模型直接对挑战 3D `.npz` 数据做推理和指标汇总
- 默认把输出写到 `BiomedParse_runtime/eval_outputs/`
- 不再默认把评估产物写到根目录 `logs/`

### 4.4 单样本指标脚本

已新增 [calc_metric_onecase.py](/media/data2/wujingming/biomedsegfm_challenge/BiomedParse/calc_metric_onecase.py)：

- 用于对单个样本的预测结果计算指标

### 4.5 可视化脚本

已新增 [visualize_cvpr25_case.py](/media/data2/wujingming/biomedsegfm_challenge/BiomedParse/visualize_cvpr25_case.py)：

- 生成代表性切片拼图
- 生成 overlay GIF

## 5. 已验证结果

已成功在 GPU 上跑通单样本：

- 样本：`CT_AMOS_amos_0018.npz`
- 预测输出：[CT_AMOS_amos_0018.npz](/tmp/biomedparse_gpu_out/CT_AMOS_amos_0018.npz)
- 快速 Dice 准确率：`0.8859`

可视化结果：

- [CT_AMOS_amos_0018_montage.png](/media/data2/wujingming/biomedsegfm_challenge/outputs/visualizations/CT_AMOS_amos_0018_montage.png)
- [CT_AMOS_amos_0018_overlay.gif](/media/data2/wujingming/biomedsegfm_challenge/outputs/visualizations/CT_AMOS_amos_0018_overlay.gif)

## 6. 为什么之前会出现超大日志

之前根目录 `logs/` 一度膨胀到数百 GB，原因不是正常训练日志，而是一次失败的全量评估把同一类错误反复写进了日志文件。

核心原因是：

- 某次旧评估流程不断重复输出同一条 `Image loading error`
- 每条日志都带完整绝对路径，单行很长
- 评估样本数量又多，错误被重复刷屏
- 同时 stdout/stderr 被直接重定向到根目录 `.log`

最终结果就是：

- `logs/biomedparse_fullval_eval.log`
- `logs/biomedparse_fullval_runner.log`

这两个文件都被撑到了极不合理的体积。

## 7. 现在如何避免再出现这种日志

当前约束如下：

- 根目录 `outputs/` 不用于保存大体积原始 stdout/stderr
- 评估默认输出改到 [BiomedParse_runtime/eval_outputs](/media/data2/wujingming/biomedsegfm_challenge/BiomedParse_runtime/eval_outputs)
- 只保留必要的小结果文件，例如：
  - `metrics.json`
  - 可视化图片
  - 小型调试输出

建议后续也遵守这几条：

- 不要把长时间评估的全部 stdout 直接重定向到根目录 `.log`
- 如果必须留日志，只保留摘要、错误计数和最终指标
- 遇到重复报错时，优先修复错误来源，不要让同类错误无限刷屏

## 8. 根目录当前建议保留项

建议保留：

- [dataset](/media/data2/wujingming/biomedsegfm_challenge/dataset)
- [reproduction](/media/data2/wujingming/biomedsegfm_challenge/reproduction)
- [BiomedParse_runtime](/media/data2/wujingming/biomedsegfm_challenge/BiomedParse_runtime)
- [outputs/visualizations](/media/data2/wujingming/biomedsegfm_challenge/outputs/visualizations)

已经清理掉：

- 根目录 `.hf`
- 巨型 `.log`
- 复现目录中的 `examples/`
- 复现目录中的 `figures/`
- 演示 GIF 和 `__pycache__`

## 9. 后续推荐

如果继续做评估，推荐顺序是：

1. 先在 GPU 空闲时跑一个小测试集
2. 确认 `metrics.json` 正常生成
3. 再跑更大子集或全量
4. 所有评估产物统一放到 [BiomedParse_runtime/eval_outputs](/media/data2/wujingming/biomedsegfm_challenge/BiomedParse_runtime/eval_outputs)
