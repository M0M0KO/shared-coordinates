# 原工程命令

[README](../README.zh-CN.md)

先在仓库根目录运行 `python -B run.py prepare --out ../native`，然后进入 `../native`。下文旧命令中的根目录均指还原目录。需要外部输入或训练的命令不属于默认复算。

### 无需模型的数值复核

从 Git 工作树或刚解压的 ZIP 根目录开始。先检查发布边界和清单，再安装依赖。首条命令仅用 Python 标准库，自动区分 Git 与解压目录。删去 `--verify-snapshot` 可只检查文件边界和存在性。清单摘要仅对应原有 57 份代码和配置、13 份汇总文件。

```bash
python3.10 -B scripts/check_release.py --verify-snapshot
```

已有 [requirements.lock](../configs/environment/requirements.lock) 中的 NumPy、pandas、PyArrow、PyYAML 和 SciPy 即可运行下列命令。测试另需 pytest。

```bash
python -B scripts/recheck_tables.py
python -B -m pytest -q tests/test_reproduction.py
```

[复核程序](../src/statistics_impl/recheck_tables.py) 按折和任务从损失曲线重新选择秩。8B Minitaur 应为 128，两个 70B NF4 模型均应为 64。程序还复算 480 行保留信息、15 项雅可比对照，并由模型系数与标准误重新计算三组各三项单侧 P 值和 Holm 校正。图 3 的干预数据仅有汇总。这条流程不重新训练，不重算个体级区间，也不重绘论文图。

### 全量环境与扩展测试

8B 分析使用 Linux 和 Python 3.10。请在仓库根目录运行以下命令。

在 Windows 上单独测试路径和文件映射时，可在独立副本应用[兼容补丁](../docs/reproduction.md#windows-development-checks)。原 NF4 流程仍使用未打补丁的冻结源码。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
python -m pip install --no-deps -e .
python -m pytest -q extensions/nf4_behavioral/test_stage_shared.py extensions/nf4_behavioral/test_setup_views.py tests/test_original_falsification.py tests/test_original_inference.py tests/test_original_shared_controls_cache.py tests/test_shared_speedups.py tests/test_redaction.py
```

### 预期输出

上述扩展测试核对代码和接口约定，不下载数据，也不加载模型。完整测试集需要固定的 Linux 环境，部分集成测试还依赖公开 SRO 副本。完整状态提取需要 NVIDIA GPU、另行获取的权重和已核对输入。按[复现流程](../docs/reproduction.md)先检查上下文长度，仅提取 Minitaur 和 Llama 基础模型的状态。首轮使用 `--model all` 会寻找尚未生成的训练对照。两个 O8 对照均完成提取、核对和第 24 层拟合后，才能汇总对照。70B NF4 使用独立流程。

### 重绘论文图表

图号链接指向汇总数据的独立重绘。覆盖范围见分析索引。请使用新输出路径。

```bash
python scripts/plot_checks.py curves.svg
python scripts/plot_edits.py edits.svg
```

