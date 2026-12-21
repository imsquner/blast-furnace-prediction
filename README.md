<div align="center">

# AIC 2026 · 高炉铁次预测

**出铁时长与铁量双目标回归 · 五路时长融合 · 折外误差耦合 · 傅里叶特征网络**

## 作者

| 作者 | 高子明 | 杨子骞 | 朱宣羽 |
| :---: | :---: | :---: | :---: |
| 队内角色 | 队员 | **队长** | 队员 |

三位队员对本项目同等贡献。作者按姓氏首字母排序，排名不分先后。

[![S002 双目标回归。R146 输出时长，两个条件分支共用预测时长，链式分支独立估时。](docs/figures/figure1-s002.png)](docs/figures/figure1-s002.png)

![竞赛](docs/images/badges/aic.svg)
![奖项](docs/images/badges/award.svg)
![模型](docs/images/badges/model.svg)
![指标](docs/images/badges/metric.svg)

[![Stars](https://img.shields.io/github/stars/imsquner/blast-furnace-prediction?style=flat)](https://github.com/imsquner/blast-furnace-prediction/stargazers)
[![Forks](https://img.shields.io/github/forks/imsquner/blast-furnace-prediction?style=flat)](https://github.com/imsquner/blast-furnace-prediction/forks)
[![Issues](https://img.shields.io/github/issues/imsquner/blast-furnace-prediction?style=flat)](https://github.com/imsquner/blast-furnace-prediction/issues)

**图 1　S002 双目标预测模型** · [矢量 PDF](docs/figures/figure1-s002.pdf) · [整图 SVG](docs/figures/figure1-s002.svg) · [编辑说明](docs/figures/README.md)

[（a）总体架构](docs/figures/editable/a-architecture.svg) · [（b）时长校准](docs/figures/editable/b-duration-calibration.svg) · [（c）条件耦合](docs/figures/editable/c-conditional-coupling.svg) · [（d）幂网络](docs/figures/editable/d-compact-encoder.svg)

</div>

高炉开铁时，调度人员需要估计这次能出多少吨铁水、持续多少分钟。即便两次出铁时长相同，炉况不同也会改变平均出铁速率。S002 先估计时长，再结合工况预测铁量。训练时，模型根据两个目标的折外预测误差，估计时长变化对铁量的影响。

2026 年第八届全球校园人工智能算法精英大赛 · 产业命题赛道「AI＋钢铁」· 高炉铁次预测 · **全国总决赛二等奖**。[竞赛与评测记录](docs/pdf/competition-evidence.pdf)

## 竞赛与评测

半决赛 V2 有 2,754 条训练样本和 548 条测试样本。铁量和时长分别计算加权平均绝对百分比误差（WMAPE），各占机器分的 50%。

| 阶段 | 成绩 | 记录 |
| --- | ---: | --- |
| 半决赛 · S002 | **96.46060** | 本仓库的技术定稿，两项目标的平均 WMAPE 为 3.53940% |
| 半决赛 · 后续提交 | 96.5512 | 团队后续成绩，尚未核对逐项配置差异 |
| 全国总决赛 | **二等奖** | 团队奖项，依据组委会公布的获奖名单 |

## 功能

| 功能 | 实现 |
| --- | --- |
| 工况输入 | 按 `sample_id` 对齐铁次与工况，结合铁口号、综合品位、喷煤量和矿耗构造分支特征 |
| 时长估计 | 平滑 CatBoost 在邻近工况下的预测，用折外预测校准分布，再与四路辅助模型按分钟融合 |
| 幂条件回归 | 三个紧凑网络分别预测潜变量，先平均、再加回时长项，最后还原为吨数 |
| 对数条件回归 | RealMLP 学习扣除时长项的对数铁量，预测时加回时长项并取指数 |
| 链式回归 | CatBoost 成员自行估时，逐级混合表格 Transformer 与 RealMLP 的铁量预测 |
| 结果装配 | 核对样本编号、行序和上游文件摘要，检查两列输出并写入 `result.csv` |

## 模型架构

<p align="center">
  <a href="docs/figures/previews/chain-fusion.png"><img src="docs/figures/previews/chain-fusion.png" alt="两组 CatBoost 预测加权后，分两级混合 Transformer 和 RealMLP 的预测" width="850"></a>
</p>

**图 2　链式分支的逐级融合** · [查看 PDF](docs/figures/chain-fusion.pdf) · [可编辑 SVG](docs/figures/editable/chain-fusion.svg) · [链式模型源码](archive/s002/v3_chain.py#L93-L218)

图 1 的蓝线表示共用的时长预测。图 2 的蓝色数字表示各级混合权重，最右侧的 20% 是整个链式分支在最终铁量中的权重。单个模型对精度的影响仍需消融实验验证。

```mermaid
flowchart LR
    X["工况与铁口号"] --> R["R146 五路融合"]
    R --> T["出铁时长 / min"]
    X --> F["条件特征"]
    T -->|"时长对数"| F
    F --> P["幂条件网络"]
    F --> L["对数条件 RealMLP"]
    P --> A["幂逆变换"]
    L --> B["对数逆变换"]
    T -.-> A
    T -.-> B
    X --> C["链式分支独立估时"]
    A -->|"70%"| I["出铁量 / t"]
    B -->|"10%"| I
    C -->|"20%"| I
    classDef plain fill:#fff,stroke:#69747c,color:#171b1f
    class X,R,T,F,P,L,A,B,C,I plain
```

虚线表示还原吨数时再次使用预测时长。训练时，条件特征使用折外预测时长，真实时长用于构造监督目标。[条件回归推导与误差传递](docs/技术说明.md)

## 模型与源码

| 模块 | 输入或输出 | 文件 |
| --- | --- | --- |
| R146 | 五路分钟值按 32%、16%、16%、16%、20% 加权 | [校准](archive/s002/r146_time.py#L101-L128) · [融合](archive/s002/r146_time.py#L190-L206) |
| COMPACT_REG128 | 21 维条件输入扩展为 84 维，三层隐藏层各 128 个单元 | [输入与还原](archive/s002/neural_recipe_head.py#L70-L108) · [网络](archive/s002/source_neural.py#L45-L57) |
| 两种条件目标 | 用折外误差估计修正幅度，按铁口中心化 | [幂变换](archive/s002/power_core.py#L14-L20) · [对数变换](archive/s002/experiment.py#L62-L86) |
| 链式分支 | v2.6、v2.7、v3.2 逐级产生铁量预测 | [CatBoost](archive/s002/v3_chain.py#L93-L132) · [Transformer](archive/s002/v3_chain.py#L135-L194) · [RealMLP](archive/s002/v3_chain.py#L197-L218) |
| 最终输出 | 按编号输出 `pred_tap_iron` 与 `pred_tap_time_len` | [铁量融合](archive/s002/experiment.py#L42-L48) · [提交检查](archive/s002/submission.py#L5-L23) |

### 时长校准与铁量耦合

| R146 如何校准时长 | 幂条件分支如何还原铁量 |
| --- | --- |
| [![局部平均与分位数校准](docs/figures/previews/b-duration-calibration.png)](docs/figures/previews/b-duration-calibration.png) | [![折外误差、耦合系数与吨数还原](docs/figures/previews/c-conditional-coupling.png)](docs/figures/previews/c-conditional-coupling.png) |

[总体架构](docs/figures/previews/a-architecture.png) · [逐列编码与三成员融合](docs/figures/previews/d-compact-encoder.png) · [全部可编辑图件](docs/figures/README.md)

## 技术演进

| 阶段 | 时长信息的用法 |
| --- | --- |
| 早期基线 | 按开铁时间对齐炉况、变料和历史铁次，分别回归两个目标，逐月向前验证 |
| 校赛 | 根据预测时长在 120、150 分钟处切换铁量专家，限制修正幅度。部分工况窗口延伸到开铁后，仅用于离线回放 |
| 半决赛 S002 | 将分段选择改为连续的时长修正，同时保留独立估时的链式分支 |

<p align="center">
  <a href="docs/figures/previews/history-wmape.png"><img src="docs/figures/previews/history-wmape.png" alt="加入历史实绩后，KNN 的时长误差降低、铁量误差略升，ExtraTrees 两项误差均上升" width="850"></a>
</p>

**图 3　历史铁次实绩对早期基线的影响** · [查看 PDF](docs/figures/history-wmape.pdf) · [可编辑 SVG](docs/figures/editable/history-wmape.svg)

在 2024 年 11 月开发集上，KNN 的平均 WMAPE 下降了 0.1342 个百分点，改善来自时长预测。该月参与了早期选型，图中未使用 S002 半决赛成绩。

## 源码与复现

从 [最终装配入口](archive/s002/finalize.py#L13-L32) 可追踪上游文件读取、两个条件分支拟合及提交过程。源码版本为 `S002_COMPACT_BASELINE_2026-10-25`。[环境与复现说明](docs/BUILD.md) · [源码归档与 SHA-256](archive/s002/README.md)

10 份 Python 原件均已静态核对。仓库未收录比赛数据、完整训练入口、模型权重及参考提交。半决赛成绩来自历史记录，尚未重放验证。V2 工艺字段在开铁时的可用性仍需核实。

## PDF 资料

阅读版逐页带半透明水印「老夫不懂爱」。独立论文插图保留无水印矢量稿，方便排版。

| 文档 | 内容 |
| --- | --- |
| [S002 算法图解](docs/pdf/s002-method.pdf) · [技术说明全文](docs/技术说明.md) | 双目标架构、链式模型与早期开发集结果 |
| [竞赛结果与评测记录](docs/pdf/competition-evidence.pdf) | 赛题、评分规则、成绩来源和核验范围 |
| [源码阅读版](docs/pdf/s002-code.pdf) | 10 份 Python 源码，保留文件名、原始行号和书签 |
| [双目标主图](docs/figures/figure1-s002.pdf) · [链式融合](docs/figures/chain-fusion.pdf) · [开发集对比](docs/figures/history-wmape.pdf) | 三张独立插图，可在[图件目录](docs/figures/README.md)获取 SVG |

## 资料来源与许可

比赛与赛题见[组委会高炉铁次预测赛题页面](https://www.aicomp.cn/tracks/tracks-6/4177.html)。算法说明依据团队参赛源码及实验记录整理，奖项依据组委会公布的全国总决赛获奖名单。

本仓库用于展示 2026 年 AIC 高炉铁次预测参赛成果。引用时建议注明作者高子明、杨子骞、朱宣羽，并附[原仓库链接](https://github.com/imsquner/blast-furnace-prediction)。

- 团队有权授权的原创代码、文档和图示采用 [MIT + NO CLAUDE License（MITNC-1.0）](LICENSE)。该许可排除 Anthropic, PBC 及第 2 节定义的其他主体。
- 其他使用者可按条款使用、修改、分发和商用，须保留规定的声明并遵守后续分发条件。参见[源码署名说明](archive/s002/NOTICE)。
- 第三方代码与素材沿用各自原许可，见[第三方说明](docs/THIRD_PARTY.md)。赛事数据不在本仓库的授权范围内。

具体授权范围与义务以[许可原文](LICENSE)为准。
