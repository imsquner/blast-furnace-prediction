# S002 源码快照

[项目首页](../../README.md) · [论文主图](../../docs/figures/figure1-s002.pdf) · [技术说明](../../docs/技术说明.md) · [源码阅读版](../../docs/pdf/s002-code.pdf) · [复现说明](../../docs/BUILD.md) · [署名说明](NOTICE)

这里保存了 `S002_COMPACT_BASELINE_2026-10-25` 的 10 份原始 Python 文件，2026 年 12 月 21 日按 SHA-256 核对归档。团队有权授权的原创部分适用 [MITNC-1.0](../../LICENSE)。第三方内容沿用原许可，参见 [source_neural.py 的来源说明](source_neural.py#L1-L7)。本仓库未收录第三方源码包、预训练权重或赛事数据。

从 [finalize.py](finalize.py#L13-L32) 可查看上游结果的读取与校验、两个条件分支的拟合及最终装配。时长与链式铁量的生成分别见 [r146_time.py](r146_time.py#L190-L215) 和 [v3_chain.py](v3_chain.py#L93-L218)。

| 模块 | SHA-256 |
| --- | --- |
| `experiment.py` | `fb65cddccb7a79f7441b4a5501963ca66c8e3b34f09cec5da9ffd456ddd6ede5` |
| `finalize.py` | `16fb2db44804775dc39d592408b3476ab48591217e8924eaba06775dcaf22e46` |
| `local_environment_check.py` | `67a655e8421354ae47fb4b2ab5614e879ffce260ff42b6c2f172d8e5140b9fd3` |
| `native_heads.py` | `e7479f0f5d911bb92da77b04b24596ee2893a4f06b032d48b05a45ec2c35776b` |
| `neural_recipe_head.py` | `5bd11012a8fc2a4cf148f8265891720ba60fae65e6bfd7ae1409b220890fc795` |
| `power_core.py` | `a8049646ab93b3fc1de6cb43bc6f191808ef352c4ecac8b62f8e70b7c05e8b60` |
| `r146_time.py` | `14e05079e09be3a93528fae0cdc0a58cb15c4832da1f534e252de41ad18e930c` |
| `source_neural.py` | `16805ae42f73eadcd4ee872aae97a432af40e924402cea2d9ea0549f1fd39d6a` |
| `submission.py` | `abcafcb4c3163987dd7dfb9122fbf2a212067227d44e7a80ab60d4763c2b872b` |
| `v3_chain.py` | `e67bdac0e63bec05dd2820dfcf458988d03f4996a8a21ec60f8f0cb2e4817b50` |

## 复现边界

这些是静态阅读材料。不要直接导入运行，`finalize.py` 在导入时执行环境检查。缺少 `dataio.py`、`conditional_head.py`、`run_full.py`、环境快照、配置、各阶段模型及参考结果。需复核 `time_only.json` 的生成与折外隔离。未经完整验证，不据此声称可复现实赛成绩或用于现场调度。
