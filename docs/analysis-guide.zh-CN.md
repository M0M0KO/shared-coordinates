# 研究详情与补充结果

[README](../README.zh-CN.md) · [面板数据](panel-guide.zh-CN.md) · [运行命令](native-commands.zh-CN.md)

主图 1–5 和补图 S1–S3 均链接原图。绘图代码重现有公开输入的部分，具体范围见面板说明。

用原绘图程序的维度汇总函数和公开的 8B、70B 表格[重绘验证曲线](../docs/reproduction.md#archived-curves)。

70B 扩展仅涵盖 NF4 量化下的行为读出。受算力限制，完整的 BF16 分析尚未完成。模型自身选择干预和雅可比分析仅覆盖 8B 模型。

## 分析细节

图 1 展示研究设计。[面板说明](panel-guide.zh-CN.md)逐项列出独立重绘、数值核查和仅有原图的范围。

| 图表或分析 | 怎样比较 | 代码与依据 |
| --- | --- | --- |
| 图 2 | 比较 8B 读出 | [04_fit_shared_manifold.py](../src/original/04_fit_shared_manifold.py) · [8b_primary_statistics.json](../data/aggregates/8b_primary_statistics.json) |
| 图 3 | 编辑模型状态并比较选择 | [10_run_interventions.py](../src/original/10_run_interventions.py) · [8b_causal_statistics.json](../data/aggregates/8b_causal_statistics.json) |
| 图 4 | 比较各层的局部敏感性 | [09_fit_jlens.py](../src/original/09_fit_jlens.py) · [8b_jlens_statistics.json](../data/aggregates/8b_jlens_statistics.json) |
| 图 5 | 比较 70B NF4 读出 | [stage_shared.py](../src/extensions/nf4_behavioral/stage_shared.py) · [source_data/README.md](../data/aggregates/README.md) |

主图 1–5 和补图 S1–S3 均链接原图。绘图代码重现有公开输入的部分，具体范围见面板说明。

## 依据与限制

| 分析 | 仓库提供 | 另需输入 |
| --- | --- | --- |
| 8B 分析 | 冻结设置、状态提取、读出、对照、干预和雅可比分析代码 | 原始数据、模型权重、生成的参与者划分及状态缓存 |
| 70B NF4 行为分析 | 提取源码、模型身份记录、独立模型视图适配器及读出流程 | 兼容量化环境、模型文件和已核对的第 60 层状态数组 |
| 数值结果核查 | 群体级表、统计摘要及[复核脚本](../src/statistics_impl/recheck_tables.py) | 参与者级记录、提取状态和拟合权重另行保存 |
| 论文图表 | 分析与图表的对应清单、部分数值输入 | 当前稿件绘图脚本、逐面板选择规则和导出命令 |

图 1 为概念示意。图 2–4 对应 8B 分析，图 5 对应 70B NF4 扩展。本版本不含稿件绘图脚本和完整逐面板输入。[scripts/original/12_make_results.py](../src/visualization/12_make_results.py) 生成的是较早的一组图。[图表映射](../docs/results-map.md)列出了各图仍需补齐的输入。

[研究方法](../docs/reproduction.md#3-extract-8b-states-and-fit-readouts) · [图表与分析](../docs/results-map.md) · [复现说明](../docs/reproduction.md) · [数据来源](../docs/data.md) · [下载](../DOWNLOADS.md)

## 来源、引用与许可

模型权重需从发布方获取并遵循相应条款。本仓库不再分发源数据和权重，也不包含参与者级记录、隐藏状态或服务器日志。[scripts/original/02_build_sro_sessions.py](../src/original/02_build_sro_sessions.py) 根据冻结的 SRO 输入和种子生成开发／确认划分。参与者级划分不进入 Git。模型获取方式和文件身份见[数据与模型说明](../docs/data.md)。

[衍生数据与第三方材料的适用条款](../data/LICENSE.md)

除另有说明外，本仓库原创内容采用 [Creative Commons Attribution 4.0 International（CC BY 4.0）](https://creativecommons.org/licenses/by/4.0/)，详见 [LICENSE](../LICENSE)。第三方数据、模型权重和依赖保留各自的使用条款。

引用研究时，请使用[首页](../README.zh-CN.md)的英文论文题目。

图 1 和 3 的独立预览见[设计](../figures/previews/overview.svg)和[干预](../figures/previews/edits.svg)。[绘图脚本](../src/visualization/plot_access_controls.py)读取 [J-Lens 结果](../data/aggregates/8b_jlens_access.parquet)，重绘图 4b–e 的逐层读出、随机参照及两组差值。

<a id="figure-s1"></a>

### [图 S1](../figures/supplementary/Figure_S1.png)

深度、PCA 预算、主成分移除和归一化需要 representation_sensitivities.parquet。 [`04_characterize_geometry.py`](../src/original/04_characterize_geometry.py)

<a id="figure-s2"></a>

### [图 S2](../figures/supplementary/Figure_S2.png)

[公开对照](../data/aggregates/8b_shared_controls.parquet)含秩 128 的三组结果。S2b 按折分别对 16 个任务等权平均。S2a 的其他秩未完整提供。 [`04_fit_shared_controls.py`](../src/original/04_fit_shared_controls.py)

<a id="figure-s3"></a>

### [图 S3](../figures/supplementary/Figure_S3.png)

子空间夹角、内在维度与轨迹需要 task_subspace_angles.parquet、intrinsic_dimension.parquet 和 shared_trajectories.parquet。 [`04_characterize_geometry.py`](../src/original/04_characterize_geometry.py)
