# 图表与分析

[README](../README.zh-CN.md)

主图 1–5 和补图 S1–S3 均链接原图。绘图代码重现有公开输入的部分，具体范围见面板说明。


<a id="figure-1"></a>

## 图 1

[图 1](../figures/main/Figure_1.png) · [绘图脚本](../src/visualization/overview.py)

**研究设计**

脚本另绘设计示意图。原图的可编辑源文件未收录。

| 面板 | 指标与筛选 | 输入 | 绘图或核验入口 |
| --- | --- | --- | --- |
| 1 | 独立绘制的流程图 · Independent workflow diagram | — | [draw()](../src/visualization/overview.py#L10) |

<a id="figure-2"></a>

## 图 2

[图 2](../figures/main/Figure_2.png) · [绘图脚本](../src/visualization/plot_checks.py)

**8B 验证曲线**

render() 左图为 Minitaur。按验证折使用单标准误规则选秩。

[8b_shared_manifold.parquet](../data/aggregates/8b_shared_manifold.parquet) · [8b_shared_controls.parquet](../data/aggregates/8b_shared_controls.parquet) · [8b_primary_statistics.json](../data/aggregates/8b_primary_statistics.json)

[plot_checks.py](../src/visualization/plot_checks.py)

| 面板 | 指标与筛选 | 输入 | 绘图或核验入口 |
| --- | --- | --- | --- |
| 2a | 五折验证选秩 · Minitaur layer 24, five folds, one-SE rule | [8b_shared_manifold.parquet](../data/aggregates/8b_shared_manifold.parquet) · [8b_shared_controls.parquet](../data/aggregates/8b_shared_controls.parquet) · [8b_primary_statistics.json](../data/aggregates/8b_primary_statistics.json) | [render()](../src/visualization/plot_checks.py#L14) |
| 2b | 缺基座曲线 · Matched 8B base curve unavailable | — | — |
| 2c | 读出对照核验 · Minitaur readout controls, summary checks | [8b_shared_manifold.parquet](../data/aggregates/8b_shared_manifold.parquet) · [8b_shared_controls.parquet](../data/aggregates/8b_shared_controls.parquet) · [8b_primary_statistics.json](../data/aggregates/8b_primary_statistics.json) | [readout()](../src/statistics_impl/recheck_tables.py#L63) |
| 2d | 各任务信息保留 · 16 tasks, null-normalised retention | [8b_shared_manifold.parquet](../data/aggregates/8b_shared_manifold.parquet) · [8b_retained_information.parquet](../data/aggregates/8b_retained_information.parquet) | [retained()](../src/statistics_impl/recheck_tables.py#L143) |

<a id="figure-3"></a>

## 图 3

[图 3](../figures/main/Figure_3.png) · [绘图脚本](../src/visualization/plot_edits.py)

**原生选择干预**

[独立重绘](../figures/previews/edits.svg)读取原分析中四个已存估计值。三档衰减各含 268 个参与者簇和 16 个任务，供体替换含 266 个参与者簇、16 个任务及 16,000 对记录。脚本核对计数并保留原估计。重新估计效应或重做 10,000 次置换还需逐次干预记录及分簇信息。

[8b_causal_statistics.json](../data/aggregates/8b_causal_statistics.json)

[plot_edits.py](../src/visualization/plot_edits.py)

| 面板 | 指标与筛选 | 输入 | 绘图或核验入口 |
| --- | --- | --- | --- |
| 3a | 编辑流程仅见原图 · Layer 24 workflow, original image only | — | — |
| 3b | 三档衰减，仅汇总 · Attenuation 25%, 50%, 100%, aggregate only | [8b_causal_statistics.json](../data/aggregates/8b_causal_statistics.json) | [estimates()](../src/visualization/plot_edits.py#L14) |
| 3c | 三档衰减，仅汇总 · Attenuation 25%, 50%, 100%, aggregate only | [8b_causal_statistics.json](../data/aggregates/8b_causal_statistics.json) | [estimates()](../src/visualization/plot_edits.py#L14) |
| 3d | 同任务替换，仅汇总 · Same-task donor, 16,000 pairs, aggregate only | [8b_causal_statistics.json](../data/aggregates/8b_causal_statistics.json) | [estimates()](../src/visualization/plot_edits.py#L14) |
| 3e | 缺分任务结果 · Task distributions unavailable | — | — |

<a id="figure-4"></a>

## 图 4

[图 4](../figures/main/Figure_4.png) · [统计核验](../src/statistics_impl/recheck_tables.py#L162)

**局部敏感性**

以 scripts/recheck_tables.py 复核 J-Lens 汇总。第 8、16、24 层可用下方脚本重绘，原排版需另取。

[8b_jlens_access.parquet](../data/aggregates/8b_jlens_access.parquet) · [8b_jlens_statistics.json](../data/aggregates/8b_jlens_statistics.json)

| 面板 | 指标与筛选 | 输入 | 绘图或核验入口 |
| --- | --- | --- | --- |
| 4a | 算子示意 · Layers 8, 16, 24 to 32, workflow only | — | — |
| 4b | 三组可及性 · Trained, base and shuffled access | [8b_jlens_access.parquet](../data/aggregates/8b_jlens_access.parquet) · [8b_jlens_statistics.json](../data/aggregates/8b_jlens_statistics.json) | [jlens()](../src/statistics_impl/recheck_tables.py#L162) |
| 4c | 第 24 层随机参照，每个模型 1,000 组基底 | [8b_jlens_access.parquet](../data/aggregates/8b_jlens_access.parquet) · [8b_jlens_statistics.json](../data/aggregates/8b_jlens_statistics.json) | [jlens()](../src/statistics_impl/recheck_tables.py#L162) |
| 4d | 训练减基座 · Trained minus base | [8b_jlens_access.parquet](../data/aggregates/8b_jlens_access.parquet) · [8b_jlens_statistics.json](../data/aggregates/8b_jlens_statistics.json) | [jlens()](../src/statistics_impl/recheck_tables.py#L162) |
| 4e | 训练减打乱 · Trained minus shuffled | [8b_jlens_access.parquet](../data/aggregates/8b_jlens_access.parquet) · [8b_jlens_statistics.json](../data/aggregates/8b_jlens_statistics.json) | [jlens()](../src/statistics_impl/recheck_tables.py#L162) |

<a id="figure-5"></a>

## 图 5

[图 5](../figures/main/Figure_5.png) · [绘图脚本](../src/visualization/plot_checks.py)

**70B NF4 验证曲线**

render() 中图和右图为 Base 与 Centaur。4 位曲线不能代表 BF16 性能。

[70b_base_shared_manifold.parquet](../data/aggregates/70b_base_shared_manifold.parquet) · [70b_base_shared_controls.parquet](../data/aggregates/70b_base_shared_controls.parquet) · [70b_base_primary_statistics.json](../data/aggregates/70b_base_primary_statistics.json) · [70b_centaur_shared_manifold.parquet](../data/aggregates/70b_centaur_shared_manifold.parquet) · [70b_centaur_shared_controls.parquet](../data/aggregates/70b_centaur_shared_controls.parquet) · [70b_centaur_primary_statistics.json](../data/aggregates/70b_centaur_primary_statistics.json)

[plot_checks.py](../src/visualization/plot_checks.py)

| 面板 | 指标与筛选 | 输入 | 绘图或核验入口 |
| --- | --- | --- | --- |
| 5a | 右图 · Centaur NF4 layer 60, right plot | [70b_centaur_shared_manifold.parquet](../data/aggregates/70b_centaur_shared_manifold.parquet) · [70b_centaur_shared_controls.parquet](../data/aggregates/70b_centaur_shared_controls.parquet) · [70b_centaur_primary_statistics.json](../data/aggregates/70b_centaur_primary_statistics.json) | [render()](../src/visualization/plot_checks.py#L14) |
| 5b | 中图 · Base NF4 layer 60, middle plot | [70b_base_shared_manifold.parquet](../data/aggregates/70b_base_shared_manifold.parquet) · [70b_base_shared_controls.parquet](../data/aggregates/70b_base_shared_controls.parquet) · [70b_base_primary_statistics.json](../data/aggregates/70b_base_primary_statistics.json) | [render()](../src/visualization/plot_checks.py#L14) |
| 5c | 读出对照汇总 · Readout control summaries | [70b_base_shared_manifold.parquet](../data/aggregates/70b_base_shared_manifold.parquet) · [70b_base_shared_controls.parquet](../data/aggregates/70b_base_shared_controls.parquet) · [70b_base_primary_statistics.json](../data/aggregates/70b_base_primary_statistics.json) · [70b_centaur_shared_manifold.parquet](../data/aggregates/70b_centaur_shared_manifold.parquet) · [70b_centaur_shared_controls.parquet](../data/aggregates/70b_centaur_shared_controls.parquet) · [70b_centaur_primary_statistics.json](../data/aggregates/70b_centaur_primary_statistics.json) | [readout()](../src/statistics_impl/recheck_tables.py#L63) |
| 5d | 留出任务族需另备输入 · Family omission requires other inputs | — | — |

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
