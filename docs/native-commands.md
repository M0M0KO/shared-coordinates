# Native commands

[README](../README.md)

Run `python -B run.py prepare --out ../native` from the repository root, then change to `../native`. References to the root in the original commands below mean the restored directory. Training and external inputs are outside the default workflow.

### Check aggregate results without a model

From a Git checkout or freshly extracted ZIP, check the release **before** installing packages. This command uses only the Python standard library and detects the checkout type. Omit `--verify-snapshot` for a boundary and presence check only. The archived digests cover 57 source and configuration files and 13 aggregate files.

```bash
python3.10 -B scripts/check_release.py --verify-snapshot
```

With NumPy, pandas, PyArrow, PyYAML and SciPy from [requirements.lock](../configs/environment/requirements.lock), run the following from the repository root. The tests also need pytest.

```bash
python -B scripts/recheck_tables.py
python -B -m pytest -q tests/test_reproduction.py
```

The [replay script](../src/statistics_impl/recheck_tables.py) selects rank 128 for Minitaur 8B and rank 64 for each NF4 model from the loss curves. It recomputes 480 retained-information rows, 15 Jacobian tests and three families of three one-sided P values and Holm adjustments from the fitted coefficients and standard errors. Figure 3 has aggregate summaries only. This workflow does not retrain models, resample participant data or redraw manuscript panels.

### Full environment and additional tests

The 8B analysis used Python 3.10 on Linux. Run these commands from the repository root.

For Windows-only development checks, see the [optional compatibility patch](../docs/reproduction.md#windows-development-checks). Keep the original tree intact for the frozen NF4 workflow.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
python -m pip install --no-deps -e .
python -m pytest -q extensions/nf4_behavioral/test_stage_shared.py extensions/nf4_behavioral/test_setup_views.py tests/test_original_falsification.py tests/test_original_inference.py tests/test_original_shared_controls_cache.py tests/test_shared_speedups.py tests/test_redaction.py
```

### Expected output

These additional tests inspect code and contracts without downloading data or loading a model. The broader suite requires the pinned Linux environment and, for some integration tests, the public SRO checkout. Full extraction requires NVIDIA GPU resources, separately acquired weights and verified inputs. See the [reproduction workflow](../docs/reproduction.md) before running analysis stages.

### Redraw the manuscript figures

Figure links open independent aggregate redraws. See the analysis map for coverage. Use fresh output paths.

```bash
python scripts/plot_checks.py curves.svg
python scripts/plot_edits.py edits.svg
```

