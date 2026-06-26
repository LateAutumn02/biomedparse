# reference_prompt_progress_20260626 - Design Spec

## I. Project Information

| Item | Value |
| ---- | ----- |
| Project Name | reference_prompt_progress_20260626 |
| Canvas Format | PPT 16:9, 1280 x 720 |
| Page Count | 47 |
| Design Style | Light scientific briefing, Swiss-minimal structure |
| Target Audience | 导师和组会成员 |
| Use Case | Reference prompt 阶段性进展汇报 |
| Delivery Purpose | presentation |
| Content Strategy | 按问题和实验逻辑重构，不逐字照搬文档；图册页完整保留 25 个多 reference 可视化 |
| Created Date | 2026-06-26 |

## II. Canvas Specification

| Property | Value |
| -------- | ----- |
| Format | PPT 16:9 |
| Dimensions | 1280 x 720 |
| viewBox | 0 0 1280 720 |
| Margins | 56 px left/right, 42 px top/bottom |
| Content Area | 1168 x 636 |

## III. Visual Theme

- Mode: briefing
- Visual style: swiss-minimal, softened for medical-image readability
- Theme: light
- Tone: direct, research-focused, high legibility

| Role | HEX | Purpose |
| ---- | --- | ------- |
| Background | #F8FAFC | page background |
| Secondary bg | #FFFFFF | cards and image panels |
| Primary | #0F4C81 | titles and structural rules |
| Accent | #00A6A6 | reference-prompt emphasis |
| Secondary accent | #F59E0B | warning / caveat |
| Body text | #172033 | main text |
| Secondary text | #526174 | captions |
| Border/divider | #D8E1EA | rules and cards |
| Success | #0F9F6E | positive results |
| Warning | #D97706 | risk and caveat |

## IV. Typography System

- Typography direction: large CJK sans, readable from projector
- Title: Microsoft YaHei, Arial, sans-serif
- Body: Microsoft YaHei, Arial, sans-serif
- Emphasis: Microsoft YaHei, Arial, sans-serif
- Code: Consolas, Courier New, monospace

Sizes are unitless px:

| Role | Size |
| ---- | ---- |
| cover_title | 54 |
| title | 38 |
| subtitle | 30 |
| lead | 28 |
| body | 26 |
| annotation | 18 |
| footnote | 15 |
| page_number | 14 |

## V. Layout Principles

- Shallow color, high contrast, no dense decoration.
- Content pages use large titles and 2-column explanation blocks.
- Gallery pages maximize the multi-reference image; right side keeps metrics and interpretation.
- Page footer consistently shows section and page number.

## VI. Images

The deck uses provided experiment images only. No AI-generated images are used.

Main image resource:

```text
projects/reference_prompt_progress_20260626_ppt169_20260626/images/*_multi_ref.png
```

## VII. Visualization Reference List

- Slide 11: BraTS result table.
- Slide 16-18: fixedness/mobility scoring and summary.
- Slide 22-46: one multi-reference grid per dataset.

## VIII. Image Resource List

All 25 multi-reference visualization images are user-provided experiment artifacts and must be embedded without cropping.

## IX. Content Outline

P01 Cover: BiomedParse Reference Prompt 进展汇报.
P02 上次汇报回顾.
P03 SAM3 demo 的价值边界.
P04 BiomedParse 小微调的反思.
P05 为什么需要非微调捷径.
P06 新方向: Reference 图像提示.
P07 Text prompt 与 box prompt 的差异.
P08 few-shot 命名与 reference bank 控制.
P09 方法文档如何对应问题.
P10 已尝试方法: 输入级融合与 attention 融合.
P11 Dense attention 的代表结果.
P12 当前实验暴露的问题.
P13 新方案: 多 ref + heatmap + 动态平衡.
P14 不能使用 query GT 的修正.
P15 多 reference 检索可视化设置.
P16 Spatial stability 评分定义.
P17 位置稳定性统计结果.
P18 位置/外观权重规则.
P19 下一步实验设计.
P20 当前判断.
P21 多 reference 图册说明.
P22-P46 25 个数据集的多 reference 检索可视化.
P47 结论与下一步.

## X. Speaker Notes Policy

Speaker notes use short Chinese paragraphs. They explain page intent and caveats without adding unsupported claims.

## XI. Export

Export to editable PPTX through the ppt-master SVG pipeline.
