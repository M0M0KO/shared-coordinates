# Downloads

[English](README.md) · [中文](README.zh-CN.md) · [Methods](docs/reproduction.md#3-extract-8b-states-and-fit-readouts) · [Figures and analyses](docs/results-map.md) · [Reproduction guide](docs/reproduction.md) · [Data sources](docs/data.md) · **Downloads**

## Releases · 发布版本

| Version · 版本 | Download · 下载 |
| --- | --- |
| [Latest release · 最新发布版 · v0.1.0](https://github.com/M0M0KO/shared-coordinates/releases/tag/v0.1.0) | [Complete ZIP · 完整包](https://github.com/M0M0KO/shared-coordinates/releases/download/v0.1.0/shared-coordinates-v0.1.0.zip) · [SHA-256](https://github.com/M0M0KO/shared-coordinates/releases/download/v0.1.0/SHA256SUMS.txt) |

For the latest updates, download [main](https://github.com/M0M0KO/shared-coordinates/archive/refs/heads/main.zip). Follow the README in your download. To verify the v0.1.0 package, extract it and run `python -B run.py verify` from the repository root.

最新改动见 [main](https://github.com/M0M0KO/shared-coordinates/archive/refs/heads/main.zip)。请按下载包内的 README 操作。校验 v0.1.0 完整包时，解压后在仓库根目录运行 `python -B run.py verify`。

[Data terms · 数据条款](data/LICENSE.md) · [Release history · 发布历史](https://github.com/M0M0KO/shared-coordinates/releases)

## Resources · 相关材料

| Resource · 资料 | Contents · 内容 |
| --- | --- |
| [Analysis tables](data/aggregates/README.md) | 分析表 · [source_data/README.md](data/aggregates/README.md) |
| [Code provenance](docs/provenance.md) | 代码来源 · [docs/provenance.md](docs/provenance.md) |
| [Task inventory](docs/reports/original/task_audit_inventory.md) | 任务清单 · [reports/original/task_audit_inventory.md](docs/reports/original/task_audit_inventory.md) |
| [Source inventory](configs/provenance/source_inventory.json) | 源码清单 · [source_inventory.json](configs/provenance/source_inventory.json) |

The group-level files have a separate [inventory](data/aggregates/manifest.json). See [data and model access](docs/data.md) for the inputs needed to extract states. Keep the SRO, Psych-101 and model revisions distinct from the code commit.

[Fixed snapshots and offline commands](docs/replay.md#version-history) · [File inventory](MANIFEST.csv)
