# Shared Coordinates

[English](../README.md) · [中文](../README.zh-CN.md) · [Panel guide](panel-guide.md) · [面板索引](panel-guide.zh-CN.md)

## Offline reproduction

Use Python 3.12 in a separate environment at the repository root. Choose a fresh output directory.

```bash
python -m pip install -r configs/requirements-replay.txt
python -B run.py verify
python -B run.py statistics
python -B run.py figures
```

[run.py](../run.py) prints the output directory. Use `python -B run.py reproduce --out outputs/check` for the combined check and `python -B run.py prepare` to prepare the native layout with current documentation corrections in a separate directory. See the [path guide](layout.md). The [manifest](../MANIFEST.csv) records byte counts and SHA-256 for tracked files except itself. Use the original bytes from the commit ZIP. Verification covers listed files. Each standalone analysis checks its own dependencies.

在仓库根目录使用独立环境。verify 校验清单，statistics 核查统计，figures 绘图，reproduce 合并执行，prepare 还原完整原生目录。输出目录须为新目录。单独复算与绘图不要求说明文件保持原样。

## Evidence

Recompute the one-SE ranks (128, 64, 64), 480 retention rows and 15 J-Lens tests. Recalculate one-sided probabilities and Holm corrections from stored estimates. The edit plot reads four archived estimates. No participant-level refit.

复算单标准误规则选秩（128、64、64）、480 行信息保留量和 15 项 J-Lens 检验。从已存模型估计重算单侧概率与 Holm 校正。编辑图读取四项原估计，不重拟合个体模型。

## Data reuse

[CC BY 4.0](../LICENSE) applies to original material unless stated otherwise. [External data and weights](data.md) retain their own terms.

原创材料沿用 CC BY 4.0，另有说明者除外。外部数据、权重各依原条款。

## Version history

[v0.1.0](https://github.com/M0M0KO/shared-coordinates/releases/tag/v0.1.0) · [Downloads](../DOWNLOADS.md)

The release numbers were consolidated. For earlier downloads, identify the exact commit and SHA-256 in the release notes.

版本号已整理。核对早期下载包时，请按发布说明中的提交号和 SHA-256 区分。
