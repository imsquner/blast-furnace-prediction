# 图示与可编辑分图

[项目首页](../../README.md) · [技术说明](../技术说明.md) · [竞赛源码](../../archive/s002/README.md)

图 1、图 2 依据 S002 归档源码绘制。图 3 展示早期基线在 2024 年 11 月开发集上的汇总指标，未包含单条铁次数据。

## 主图

[![S002 论文主图：总体架构、R146 时长校准、幂条件耦合与 COMPACT_REG128](figure1-s002.png)](figure1-s002.pdf)

| 文件 | 规格 | 用途 |
| --- | --- | --- |
| [PNG](figure1-s002.png) | 3000 × 2370 像素 | 固定字体和布局的预览 |
| [PDF](figure1-s002.pdf) | 单页约 180 × 142 mm | 打印与排版 |
| [整图 SVG](figure1-s002.svg) | 180 × 142.2 mm | 编辑文本、公式和图形 |

蓝色标识预测时长及其在条件分支中的用法。图 (b) 的点表示扰动输入，图 (d) 的曲线表示特征编码的余弦基函数，均不是实际炉况观测。

## 可编辑组件

下载整图或任一分图的 SVG，在 Inkscape 等矢量编辑器中打开。通过“图层与对象”面板展开 `panel-` 分组，可分别选择支路、公式和连线。

| 分图 | 内容 | 可编辑矢量 | 预览 |
| --- | --- | --- | --- |
| (a) | S002 总体架构：R146 预测时长，幂条件、对数条件及链式分支按 70%、10%、20% 融合为铁量 | [a-architecture.svg](editable/a-architecture.svg) | [PNG](previews/a-architecture.png) |
| (b) | R146：24 个邻近工况、分位数校准与五路分钟融合 | [b-duration-calibration.svg](editable/b-duration-calibration.svg) | [PNG](previews/b-duration-calibration.png) |
| (c) | 幂条件分支：折外误差估计耦合系数、潜变量目标与预测还原 | [c-conditional-coupling.svg](editable/c-conditional-coupling.svg) | [PNG](previews/c-conditional-coupling.png) |
| (d) | COMPACT_REG128：21 维输入、逐列余弦编码、84 维拼接、三层网络与三成员潜变量平均 | [d-compact-encoder.svg](editable/d-compact-encoder.svg) | [PNG](previews/d-compact-encoder.png) |

## 补图

| 图号 | 内容与依据 | 文件 |
| --- | --- | --- |
| 图 2 | [链式分支](../../archive/s002/v3_chain.py#L93-L218)的三级加权。权重表示预测值的混合比例，无法据此推算各模型带来的精度提升。 | [SVG](editable/chain-fusion.svg) · [PDF](chain-fusion.pdf) · [PNG](previews/chain-fusion.png) |
| 图 3 | 早期 `history_variant_ablation.csv` 的全部四条汇总记录。A 组加入历史目标，C 组不加入。原始比例先相减，再乘 100 得到百分点变化，最后保留四位小数。 | [SVG](editable/history-wmape.svg) · [PDF](history-wmape.pdf) · [PNG](previews/history-wmape.png) |

## 编辑说明

- 所有 SVG 的文字与公式均为原生 `<text>` / `<tspan>`，上下标由相对位移实现，没有转曲，也没有嵌入位图。可用支持 SVG 文本的矢量编辑器直接改字、移动组件、调整线条或更换字体。
- 中文使用 Noto Serif SC 或宋体，数学符号使用 STIX Two Text 或 Cambria Math。若编辑电脑缺少字体，可整体替换为同风格的中文衬线体与数学字体，再核对上下标位置和公式宽度。
- 主图和四张分图是各自完整的独立矢量稿。修改其中一份不会自动同步到其他文件，请按需要分别修改并导出。
- 原创图示沿用仓库的 [MITNC-1.0](../../LICENSE)。图中算法名称、第三方方法及赛事数据仍受各自权利与条款约束。
