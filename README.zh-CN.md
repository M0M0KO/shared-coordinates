# Shared Coordinates｜共享预测坐标

[![Python](https://img.shields.io/badge/8B%20Python-3.10-3776AB?style=flat)](#快速上手)
[![Release](https://img.shields.io/badge/release-v0.1.0-286090?style=flat)](https://github.com/M0M0KO/shared-coordinates/releases/tag/v0.1.0)
[![Code license](https://img.shields.io/badge/code-CC%20BY%204.0-22863a?style=flat)](LICENSE)
[![Data license](https://img.shields.io/badge/data-CC%20BY%204.0-007973?style=flat)](data/LICENSE.md)
[![Repository size](https://img.shields.io/github/repo-size/M0M0KO/shared-coordinates?style=flat)](https://github.com/M0M0KO/shared-coordinates)
[![Stars](https://img.shields.io/github/stars/M0M0KO/shared-coordinates?style=flat)](https://github.com/M0M0KO/shared-coordinates/stargazers)
[![Forks](https://img.shields.io/github/forks/M0M0KO/shared-coordinates?style=flat)](https://github.com/M0M0KO/shared-coordinates/forks)

[English](README.md) · [主要发现](#主要发现) · [快速上手](#快速上手) · [图表与分析](#图表与分析) · [复现范围](#复现范围) · [数据获取](#数据获取)

**论文** · *Shared representations across cognitive tasks influence language model decisions*

## 研究概述

语言模型能否沿着内部表征中的同一组方向预测不同任务中的选择？直接改变这些方向，模型的选择会怎样变化？

我们根据任务从冻结的模型状态中预测选择。在 8B 模型中，**三项主要读出比较均未通过 Holm 校正**。我们还直接改变激活值，观察模型自身的选择如何变化，并用雅可比矩阵测量局部敏感性。

我们比较了共享、完整、任务专属和随机子空间，并在 NF4 量化的 70B 模型上重复了行为读出比较。

## 主要发现

**怎样读图 2** · 读出检验哪些选择可以预测，干预检验直接编辑模型会怎样改变选择，雅可比矩阵则描述模型对微小变化的敏感性。

![怎样读图 2](figures/main/Figure_2.png)

**源数据** · [8B 读出](data/aggregates/8b_primary_statistics.json) · [干预](data/aggregates/8b_causal_statistics.json) · [四项群体估计与重绘](docs/results-map.md#group-edits) · [分析表](data/aggregates/README.md)

| 研究问题 | 比较方法 | 主要发现与适用范围 |
| --- | --- | --- |
| 共享方向能跨任务预测选择吗？ | 比较共享、完整、任务专属和随机子空间。 | 8B 模型的三个主要比较均未通过 Holm 校正。详见[估计值与区间](data/aggregates/8b_primary_statistics.json)及[信息保留表](data/aggregates/README.md)。 |
| 直接编辑模型状态会怎样？ | 将坐标替换和投影减弱分别与匹配的随机干预比较。 | [干预统计](data/aggregates/8b_causal_statistics.json)单独报告模型自身选择的变化，便于与读出结果比较。 |
| 模型输出对哪些方向的微小变化敏感？ | 按模型和层计算雅可比矩阵，以打乱反应的结果为对照。 | [汇总比较](data/aggregates/8b_jlens_statistics.json)列出了不同层及对照条件下的局部敏感性。 |
| 更大的模型是否得到相似的读出结果？ | 在 NF4 量化模型上重复行为读出分析。 | [70B 基础模型](data/aggregates/70b_base_primary_statistics.json)和 [Centaur](data/aggregates/70b_centaur_primary_statistics.json) 的主要比较均未通过 Holm 校正。 |

[研究详情与补充结果](docs/analysis-guide.zh-CN.md)

## 快速上手

### 环境与命令

在仓库根目录使用独立的 Python 环境安装依赖，校验文件并复算公开统计结果。

```bash
python -m pip install -r configs/requirements-replay.txt
python -B run.py verify
python -B run.py statistics
```

### 预期输出

复算选秩、480 行保留量和 15 项 J-Lens 检验。编辑预览展示 4 个存档估计。统计和绘图命令会显示输出目录。

### 重绘论文图表

主图 1–5 和补图 S1–S3 均链接原图。绘图代码重现有公开输入的部分，具体范围见面板说明。

```bash
python -B run.py figures
```

运行 `python -B run.py reproduce` 可依次完成以上三步。原始工作流程见[命令指南](docs/native-commands.zh-CN.md)。

## 图表与分析

| 图号 | 分析 | 源数据 | 代码 |
| --- | --- | --- | --- |
| [图 1](figures/main/Figure_1.png) | 研究设计 | [面板数据](docs/panel-guide.zh-CN.md#figure-1) | [绘图脚本](src/visualization/overview.py) |
| [图 2](figures/main/Figure_2.png) | 8B 验证曲线 | [面板数据](docs/panel-guide.zh-CN.md#figure-2) | [绘图脚本](src/visualization/plot_checks.py) |
| [图 3](figures/main/Figure_3.png) | 原生选择干预 | [面板数据](docs/panel-guide.zh-CN.md#figure-3) | [绘图脚本](src/visualization/plot_edits.py) |
| [图 4](figures/main/Figure_4.png) | 局部敏感性 | [面板数据](docs/panel-guide.zh-CN.md#figure-4) | [统计核验](src/statistics_impl/recheck_tables.py#L162) · [4b–e](src/visualization/plot_access_controls.py) |
| [图 5](figures/main/Figure_5.png) | 70B NF4 验证曲线 | [面板数据](docs/panel-guide.zh-CN.md#figure-5) | [绘图脚本](src/visualization/plot_checks.py) |
| [图 S1](figures/supplementary/Figure_S1.png) | 表征敏感性 | [输入范围](docs/panel-guide.zh-CN.md#figure-s1) | 仅原图 |
| [图 S2](figures/supplementary/Figure_S2.png) | 训练条件对照 | [面板数据](docs/panel-guide.zh-CN.md#figure-s2) | [S2b](src/visualization/plot_access_controls.py) |
| [图 S3](figures/supplementary/Figure_S3.png) | 共享表征几何结构 | [输入范围](docs/panel-guide.zh-CN.md#figure-s3) | 仅原图 |

在仓库根目录重绘图 4b–e 和 S2b，输出目录须为新目录。

```bash
python -B src/visualization/plot_access_controls.py --out outputs/access-controls
```

## 复现范围

| 复现任务 | 已提供材料 | 额外条件 |
| --- | --- | --- |
| L1 · 重绘图表 | [面板表](data/aggregates) · [绘图代码](src/visualization) | 原始图版 |
| L2 · 核对统计 | [读出与 J-Lens 复核](docs/analysis-guide.zh-CN.md) | 干预检验需逐项记录 |
| L3 · 重跑实验 | [方法与输入要求](docs/reproduction.md) | 获准权重和任务数据 |

[详细方法、结果与局限](docs/analysis-guide.zh-CN.md)

[统计复算与输入要求](docs/replay.md)

## 仓库结构

| 路径 | 内容 |
| --- | --- |
| [run.py](run.py) | 校验、复算、绘图和还原原目录 |
| [configs](configs) | 配置、环境和路径对照 |
| [src](src) | 研究方法、统计与绘图实现 |
| [scripts](scripts) | 辅助工具与原生入口 |
| [data](data) | 已有公开输入与参考值 |
| [figures](figures) | 已提供的图件或独立重绘预览 |
| [tests](tests) | 目录校验和原始测试 |
| [docs](docs) | 面板索引、方法与获取条件 |

[路径对照](configs/paths.csv) · [原命令运行说明](docs/layout.md)

## 数据获取

行为输入来自 [Self-Regulation Ontology](https://github.com/IanEisenberg/Self_Regulation_Ontology) 的 Complete 和 Retest 数据，固定提交为 [4e6e837fb5aaca87ed5914fd9be251156f43eec9](https://github.com/IanEisenberg/Self_Regulation_Ontology/tree/4e6e837fb5aaca87ed5914fd9be251156f43eec9)。[Psych-101](https://huggingface.co/datasets/marcelbinz/Psych-101) 提供任务材料与情境，固定版本为 [611565c66395e2787cd7e3305149bb75dc138024](https://huggingface.co/datasets/marcelbinz/Psych-101/tree/611565c66395e2787cd7e3305149bb75dc138024)。

[最新发布版 · v0.1.0](https://github.com/M0M0KO/shared-coordinates/releases/tag/v0.1.0) · [数据来源与条款](data/LICENSE.md) · [全部下载](DOWNLOADS.md)

## 引用

引用软件时，请按 [CITATION.cff](CITATION.cff) 注明作者（Jiatao Yan）和版本 [v0.1.0](https://github.com/M0M0KO/shared-coordinates/releases/tag/v0.1.0)。如使用其他版本，请注明实际使用的[标签或提交号](docs/replay.md#version-history)。

首次发布 · 2026-12-28 UTC

## 许可

除另有说明外，作者代码和原创材料采用 [CC BY 4.0](LICENSE)。数据和图表详见[使用条款](data/LICENSE.md)。第三方材料保留原许可。

## 联系与反馈

如有复现问题，请在 [Issue](https://github.com/M0M0KO/shared-coordinates/issues) 中注明软件版本、运行命令、相关图号或分析及实际输出。请勿附上个人数据或受限材料。
