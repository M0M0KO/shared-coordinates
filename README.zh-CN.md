# Shared representations across cognitive tasks influence language model decisions

[English](README.md) · [方法与复现](docs/reproduction.md) · [分析源表](source_data/README.md) · [图表映射](docs/results-map.md)

《跨认知任务的共享表征影响语言模型决策》的配套代码与部分群体级结果。

## 研究问题

认知语言模型是否通过共享方向组织不同任务中的预测信息？这些方向是否参与模型自身的决策？

我们在冻结模型状态上拟合任务条件化的选择读出器，比较共享子空间、完整空间、任务专属空间和随机子空间。随后通过有限幅度的激活编辑和雅可比敏感性分析，检验这些方向的下游作用。扩展分析在 NF4 量化的 70B 模型上重复行为读出比较。

## 研究结果与分析范围

| 分析 | 已归档证据 |
| --- | --- |
| 8B 共享读出与对照 | 共享子空间、对照及信息保留源表。三个冻结主要比较均未通过 Holm 校正；效应与区间见[主要统计结果](source_data/analysis_tables/8b_primary_statistics.json)。 |
| 模型原生选择干预 | 坐标替换和投影减弱相对匹配随机子空间对照的汇总检验，单列于[干预统计](source_data/analysis_tables/8b_causal_statistics.json)。 |
| 下游信息可访问性 | 不同模型、层和反应乱序对照的雅可比可访问性源表及[汇总比较](source_data/analysis_tables/8b_jlens_statistics.json)。 |
| 70B NF4 行为扩展 | 基础模型和 Centaur 模型的共享读出及对照源表。两个模型的已归档主要比较均未通过 Holm 校正；见[基础模型](source_data/analysis_tables/70b_base_primary_statistics.json)和[Centaur](source_data/analysis_tables/70b_centaur_primary_statistics.json)统计。 |

读出性能、有限编辑效应和雅可比敏感性分别回答不同问题。70B 结果覆盖 NF4 量化下的行为读出。受资源限制，exact-BF16 70B 分析尚未完成；本版不包含 70B 原生干预或雅可比分析。

## 快速上手

冻结的 8B 环境使用 Linux 和 Python 3.10。在仓库根目录运行：

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
python -m pip install --no-deps -e .
python scripts/check_release.py
python -m pytest -q extensions/nf4_behavioral/test_stage_shared.py extensions/nf4_behavioral/test_setup_views.py tests/test_original_falsification.py tests/test_original_inference.py tests/test_original_shared_controls_cache.py tests/test_shared_speedups.py tests/test_redaction.py
```

发布检查与上述测试核对代码和接口约定，不下载数据，也不加载模型。完整测试集需要固定的 Linux 环境，部分集成测试还依赖公开 SRO 副本。完整状态提取需要 NVIDIA GPU、另行获取的权重和已核对输入。执行分析前，请先阅读[复现流程](docs/reproduction.md)。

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

## 数据与模型获取

行为输入来自 [Self-Regulation Ontology](https://github.com/IanEisenberg/Self_Regulation_Ontology) 的 Complete 和 Retest 数据，固定提交为 `4e6e837fb5aaca87ed5914fd9be251156f43eec9`。[Psych-101](https://huggingface.co/datasets/marcelbinz/Psych-101) 提供任务材料与情境，固定版本为 `611565c66395e2787cd7e3305149bb75dc138024`。

模型权重需从发布方获取并遵循相应条款。本仓库不再分发源数据和权重，也不包含参与者级记录、隐藏状态或服务器日志。`scripts/original/02_build_sro_sessions.py` 根据冻结的 SRO 输入和种子生成开发／确认划分；参与者级划分不进入 Git。模型获取方式和文件身份见[数据与模型说明](docs/data.md)。

## 引用

引用研究时，请使用本页开头的英文论文题目。引用代码时，请注明[仓库地址](https://github.com/M0M0KO/shared-coordinates)及所用提交。图表映射中列出了论文对应的分析来源。

## 许可

除另有说明外，本仓库原创内容采用 [Creative Commons Attribution 4.0 International（CC BY 4.0）](https://creativecommons.org/licenses/by/4.0/)，详见 [LICENSE](LICENSE)。第三方数据、模型权重和依赖保留各自的使用条款。
