# Shared Coordinates｜共享预测坐标

[![Python](https://img.shields.io/badge/8B%20Python-3.10-3776AB?style=flat)](#快速上手)
[![License](https://img.shields.io/badge/license-CC%20BY%204.0-22863a?style=flat)](LICENSE)
[![Repository size](https://img.shields.io/github/repo-size/M0M0KO/shared-coordinates?style=flat)](https://github.com/M0M0KO/shared-coordinates)
[![Stars](https://img.shields.io/github/stars/M0M0KO/shared-coordinates?style=flat)](https://github.com/M0M0KO/shared-coordinates/stargazers)
[![Forks](https://img.shields.io/github/forks/M0M0KO/shared-coordinates?style=flat)](https://github.com/M0M0KO/shared-coordinates/forks)

[English](README.md) · [方法与复现](docs/reproduction.md) · [分析源表](source_data/README.md) · [图表映射](docs/results-map.md)

本仓库提供以下文稿的配套代码和材料。

**Shared representations across cognitive tasks influence language model decisions**

## 研究概述

我们检验语言模型是否在不同认知任务间共享预测方向，以及干预这些方向能否改变选择。8B 模型的三项主要读出对比均未通过 Holm 校正，干预分析单独报告。

我们在冻结模型状态上拟合任务条件化的选择读出器，比较共享子空间、完整空间、任务专属空间和随机子空间。随后通过有限幅度的激活编辑和雅可比敏感性分析，检验这些方向的下游作用。扩展分析在 NF4 量化的 70B 模型上重复行为读出比较。

## 主要发现

| 分析 | 已归档证据 |
| --- | --- |
| 8B 共享读出与对照 | 共享子空间、对照及信息保留源表。三个冻结主要比较均未通过 Holm 校正；效应与区间见[主要统计结果](source_data/analysis_tables/8b_primary_statistics.json)。 |
| 模型原生选择干预 | 坐标替换和投影减弱相对匹配随机子空间对照的汇总检验，单列于[干预统计](source_data/analysis_tables/8b_causal_statistics.json)。 |
| 下游信息可访问性 | 不同模型、层和反应乱序对照的雅可比可访问性源表及[汇总比较](source_data/analysis_tables/8b_jlens_statistics.json)。 |
| 70B NF4 行为扩展 | 基础模型和 Centaur 模型的共享读出及对照源表。两个模型的已归档主要比较均未通过 Holm 校正；见[基础模型](source_data/analysis_tables/70b_base_primary_statistics.json)和[Centaur](source_data/analysis_tables/70b_centaur_primary_statistics.json)统计。 |

读出性能、有限编辑效应和雅可比敏感性分别回答不同问题。70B 结果覆盖 NF4 量化下的行为读出。受资源限制，exact-BF16 70B 分析尚未完成；本版不包含 70B 原生干预或雅可比分析。

## 快速上手

### 环境与命令

冻结的 8B 环境使用 Linux 和 Python 3.10。在仓库根目录运行：

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
python -m pip install --no-deps -e .
python scripts/check_release.py
python -m pytest -q extensions/nf4_behavioral/test_stage_shared.py extensions/nf4_behavioral/test_setup_views.py tests/test_original_falsification.py tests/test_original_inference.py tests/test_original_shared_controls_cache.py tests/test_shared_speedups.py tests/test_redaction.py
```

### 预期输出

发布检查与上述测试核对代码和接口约定，不下载数据，也不加载模型。完整测试集需要固定的 Linux 环境，部分集成测试还依赖公开 SRO 副本。完整状态提取需要 NVIDIA GPU、另行获取的权重和已核对输入。执行分析前，请先阅读[复现流程](docs/reproduction.md)。

## 图表与分析

[分析指南](docs/results-map.md) · 现有汇总表可供核对数值，重绘最终面板仍需绘图代码。

| 图号或分析 | 图件、代码或方法 | 来源 |
| --- | --- | --- |
| 2 | [04_fit_shared_manifold.py](scripts/original/04_fit_shared_manifold.py) | [8b_primary_statistics.json](source_data/analysis_tables/8b_primary_statistics.json) |
| 3 | [10_run_interventions.py](scripts/original/10_run_interventions.py) | [8b_causal_statistics.json](source_data/analysis_tables/8b_causal_statistics.json) |
| 4 | [09_fit_jlens.py](scripts/original/09_fit_jlens.py) | [8b_jlens_statistics.json](source_data/analysis_tables/8b_jlens_statistics.json) |
| 5 | [stage_shared.py](extensions/nf4_behavioral/stage_shared.py) | [README.md](source_data/README.md) |

## 复现范围

| 内容 | 仓库提供 | 另需输入 |
| --- | --- | --- |
| 8B 分析 | 冻结设置、状态提取、读出、对照、干预和雅可比分析代码 | 原始数据、模型权重、生成的参与者划分及状态缓存 |
| 70B NF4 行为分析 | 提取源码、模型身份记录、独立模型视图适配器及读出流程 | 兼容量化环境、模型文件和已核对的第 60 层状态数组 |
| 数值结果核查 | 部分群体级 Parquet 表、汇总统计与校验值 | 参与者级记录、提取状态和拟合权重另行保存 |
| 论文图表 | 分析与图表的对应清单、部分数值输入 | 当前稿件绘图脚本、逐面板选择规则和导出命令 |

图 1 为概念示意；图 2–4 对应 8B 分析，图 5 对应 70B NF4 扩展。当前稿件绘图脚本和完整逐面板输入尚未加入。`scripts/original/12_make_results.py` 生成的是较早的一组图。[图表映射](docs/results-map.md)列出了各图仍需补齐的输入。

## 仓库结构

| 位置 | 内容 |
| --- | --- |
| [`configs/`](configs/) | 冻结分析设置和任务审计 |
| [`src/cognitive_manifold/`](src/cognitive_manifold/) | 数据解析、状态提取、几何、读出与推断 |
| [`scripts/original/`](scripts/original/) | 8B 分析阶段及原分析配置工具 |
| [`extensions/nf4_extraction/`](extensions/nf4_extraction/) | 70B NF4 状态提取 |
| [`extensions/nf4_behavioral/`](extensions/nf4_behavioral/) | 70B 行为读出适配器和测试 |
| [`tests/`](tests/) | 单元与接口约定测试 |
| [`manifests/public/`](manifests/public/) | 来源版本和模型文件清单 |
| [`docs/`](docs/) | 数据获取、复现、图表映射和来源说明 |
| [`source_data/`](source_data/README.md) | 部分群体级分析源表 |

生成的数据、模型、缓存和输出目录由 Git 忽略。[来源记录](docs/provenance.md)说明了本公开版与原生产仓库的关系。

## 数据获取

行为输入来自 [Self-Regulation Ontology](https://github.com/IanEisenberg/Self_Regulation_Ontology) 的 Complete 和 Retest 数据，固定提交为 `4e6e837fb5aaca87ed5914fd9be251156f43eec9`。[Psych-101](https://huggingface.co/datasets/marcelbinz/Psych-101) 提供任务材料与情境，固定版本为 `611565c66395e2787cd7e3305149bb75dc138024`。

模型权重需从发布方获取并遵循相应条款。本仓库不再分发源数据和权重，也不包含参与者级记录、隐藏状态或服务器日志。`scripts/original/02_build_sro_sessions.py` 根据冻结的 SRO 输入和种子生成开发／确认划分；参与者级划分不进入 Git。模型获取方式和文件身份见[数据与模型说明](docs/data.md)。

## 引用

引用研究时，请使用本页开头的英文论文题目。引用代码时，请注明[仓库地址](https://github.com/M0M0KO/shared-coordinates)及所用提交。图表映射中列出了论文对应的分析来源。

## 许可

除另有说明外，本仓库原创内容采用 [Creative Commons Attribution 4.0 International（CC BY 4.0）](https://creativecommons.org/licenses/by/4.0/)，详见 [LICENSE](LICENSE)。第三方数据、模型权重和依赖保留各自的使用条款。

## 联系与反馈

如有代码或复现问题，请在 [Issues](https://github.com/M0M0KO/shared-coordinates/issues) 中附上所用版本和运行命令。
