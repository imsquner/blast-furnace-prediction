# S002 环境与复现说明

[项目首页](../README.md) · [源码清单](../archive/s002/README.md) · [源码阅读版](pdf/s002-code.pdf) · [第三方说明](THIRD_PARTY.md)

这份快照可用于核对源码、推导和结果装配。原环境清单、部分模块和参考结果尚未归档，无法从这 10 份文件独立重放比赛提交。

## 静态核验

在仓库根目录启动 Python 3.10 或更高版本，运行以下代码。仅用标准库读取文件、解析语法和比对字节摘要，不导入比赛模块。

```python
import ast
import hashlib
import re
from pathlib import Path

root = Path("archive/s002")
index = (root / "README.md").read_text(encoding="utf-8")
hashes = dict(re.findall(r"`(\w+\.py)` \| `([0-9a-f]{64})`", index))
files = sorted(root.glob("*.py"))
if len(hashes) != 10 or set(hashes) != {path.name for path in files}:
    raise ValueError("源码文件与清单不一致")

for path in files:
    content = path.read_bytes()
    ast.parse(content, filename=path.name)
    if hashlib.sha256(content).hexdigest() != hashes[path.name]:
        raise ValueError(path.name)

print("Verified 10 of 10")
```

预期输出为 `Verified 10 of 10`。若摘要不匹配，先核对文件版本、换行符和编码。源码归档按原始字节保存。

## 原工程的运行依赖

| 环节 | 源码可确认的依赖 | 所需材料 |
| --- | --- | --- |
| 环境检查 | [环境校验](../archive/s002/local_environment_check.py#L32-L44)读取解释器路径和锁定文件摘要 | `environment/accepted_snapshot/` 下的清单、包版本和数值后端记录 |
| 数据与上游 | [R146](../archive/s002/r146_time.py#L43) 和[链式模型](../archive/s002/v3_chain.py#L42)调用 `dataio` | `dataio.py`、获授权的 V2 表和原始配置 |
| 训练与条件回归 | [装配函数](../archive/s002/finalize.py#L13-L25)读取 `config.json`，调用 `conditional_head` | `conditional_head.py`、`run_full.py`、折外预测生成和核验逻辑 |
| 提交与复核 | [写出函数](../archive/s002/submission.py#L5-L23)核对编号、列和数值，压缩后回读 | 上游输出、参考提交及对应平台回执 |

`finalize.py` 在导入时会执行环境检查。上表的 Python 版本建议仅适用于静态核验，完整比赛环境的版本以原始清单为准。

## 重放时的核对顺序

1. 核实特征生成时间和训练样本划分，在各训练子集内重建统计量和折外预测。现存代码只保留了部分调用关系。
2. 分别核对 `retrained_time/time_only.csv` 与 `retrained_v3/v32/iron_only.csv`。时长脚本写出 `audit.json`，装配阶段读取 `time_only.json`，中间转换步骤待核实。
3. 核对编号顺序和时长文件摘要，拟合对数与幂条件分支，再按吨数融合。检查输出包含 548 个唯一编号，并同参考结果逐行比对。

历史成绩、开发集对比和当前可验证范围见[评测记录](pdf/competition-evidence.pdf)。
