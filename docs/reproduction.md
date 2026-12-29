# Reproduction guide

[Original commands run in the prepared directory · 原工程命令在还原目录执行](layout.md)

[English](../README.md) · [中文](../README.zh-CN.md) · [Methods](#3-extract-8b-states-and-fit-readouts) · [Figures and analyses](results-map.md) · **Reproduction guide** · [Data sources](data.md) · [Downloads](../DOWNLOADS.md)

## Windows development checks

The original analysis ran on Linux. Windows can format the factor-audit paths with backslashes and keep a projection file locked during replacement. The [optional patch](windows-checks.patch) normalizes the reported relative paths and releases the mapped output after flushing. Use a separate, disposable copy with Git installed and the Python dependencies for these tests. Run the snapshot check **before** patching.

```bash
python -B scripts/check_release.py --verify-snapshot
git -c core.autocrlf=false apply --check docs/windows-checks.patch
git -c core.autocrlf=false apply docs/windows-checks.patch
python -B -m pytest -q tests/test_original_baselines_and_recovery.py -k "released_factor_audit or projection_applies_both"
git -c core.autocrlf=false apply -R docs/windows-checks.patch
python -B scripts/check_release.py --verify-snapshot
```

While patched, the two source digests intentionally differ. Never use this copy for frozen NF4 materialization or update the inventory to accept it. No patch is needed for the offline table checks.

## Offline checks with the included files

From a Git checkout or a **freshly extracted ZIP** run the first command before installing packages or generating outputs. It uses Python's standard library. Git mode examines tracked paths. Outside Git it examines the unpacked tree. Add `--archive` to require archive mode. An ordinary check verifies file boundaries and presence. The optional snapshot check compares the 57 historical source and 13 aggregate file digests with the two shipped inventories. This covers only the inventoried files.

```bash
python -B scripts/check_release.py --verify-snapshot
```

With Python 3.10 and the NumPy, pandas, PyArrow, PyYAML and SciPy versions in [requirements.lock](../configs/environment/requirements.lock), replay the aggregate calculations. The script reads local files and writes JSON to standard output. No weights, network access, GPU or full ML environment are needed. Add pytest to run the offline regression checks.

```bash
python -B scripts/recheck_tables.py
python -B -m pytest -q tests/test_reproduction.py
```

| Source | Independent calculation | Reference |
| --- | --- | --- |
| Curves and controls, Figures 2 and 5 | Check task means, apply the original one-standard-error rule, align selected losses by task and fold | Rank 128 for Minitaur 8B, 64 for each 70B NF4 model |
| 8B retained information | Rebuild each fraction from the best loss at each rank, null and full losses | 480 rows |
| 8B Jacobian access, Figure 4 | Replay nine empirical tests and six paired comparisons with the frozen seed and matched draw indices | 15 tests on 9,009 rows |
| Primary model summaries | Use published coefficients and standard errors to recompute one-sided P values, then Holm-adjust three per family | No rejection in any of the three families |

Comparisons use absolute tolerance 1e-12 and relative tolerance 1e-10. The script does not refit the models, regenerate participant-level bootstrap intervals or replay the Figure 3 interventions. For Figure 3, the public input is a [summary](../data/aggregates/8b_causal_statistics.json) only. The [figure map](results-map.md) distinguishes these checks from rendering the original panels.

## 1. Check the code and acquire public inputs

The following is a **separate, compute-intensive workflow**. Use the [Linux/CUDA setup](../README.md#getting-started), a protected working directory and authorised [datasets and checkpoints](data.md). Run each block only when all prior checks for that analysis have passed. Keep private outputs outside public commits. The historical [resume controller](../src/original/00_run_original_pipeline.py) waits for job exit files and uses site-specific environments. Do not start it on a new checkout or invent exit files.

The first three acquisition targets are SRO, Llama 3.1 8B and Minitaur 8B. For example, `python scripts/01_fetch_public_sources.py download --target sro` retrieves the pinned SRO input. After acquiring all three, verify them with the command below. It checks the SRO checkout and model files and records a private manifest. Psych-101, Psych-201, Jacobian Lens and the O8 models are separate dependencies.

```bash
python scripts/01_fetch_public_sources.py verify --target all
```

## 2. Build behavioural sessions and frozen splits

```bash
python scripts/original/01_audit_tasks.py --draft reports/original/recheck_draft.csv --report reports/original/recheck_inventory.md
python scripts/original/02_build_sro_sessions.py --task all
python scripts/original/02_audit_context_lengths.py
```

Compare the audit with the frozen task table. Keep `configs/original/splits.json`, parser evidence and retest IDs private. The expected split is 372 development and 150 confirmation participants out of 522. Only development sessions feed the next step. Check that `reports/original/context_length_audit.json` records full histories within context and single-token response labels.

## 3. Extract 8B states and fit readouts

Start with the two publisher models. In the state extractor, `--model all` also selects the two locally trained O8 controls, which do not exist yet. Reconcile before fitting. The extra Minitaur layers support the layer-specific Jacobian readouts.

```bash
python scripts/original/03_extract_8b_states.py --model minitaur_8b --task all
python scripts/original/03_extract_8b_states.py --model llama_base_8b --task all
python scripts/original/03_reconcile_8b_manifest.py --models minitaur_8b llama_base_8b
python scripts/original/04_fit_shared_manifold.py --model minitaur_8b --layer 24
python scripts/original/04_fit_shared_manifold.py --model minitaur_8b --layer 8
python scripts/original/04_fit_shared_manifold.py --model minitaur_8b --layer 16
python scripts/original/04_fit_shared_manifold.py --model minitaur_8b --layer 32
python scripts/original/04_fit_shared_manifold.py --model llama_base_8b --layer 24
python scripts/original/04_fit_shared_controls.py full
python scripts/original/04_fit_shared_controls.py task-specific
python scripts/original/04_fit_shared_controls.py haar
python scripts/original/04_fit_shared_controls.py held-out
```

This stage produces the selected readout, rank curves and control caches. **Stop here for a development-only run.** For the optional geometry sensitivities see the frozen `shared_runs` in the [original workflow](../src/original/00_run_original_pipeline.py). They include PCA widths 256 and 1,024, removal of 1, 3 or 5 PCs and unit normalisation, each in a separate fit.

### Development, confirmation and external generalisation

The historical O5–O7 sequence below uses additional inputs. O5 fits on development participants. O6 accesses the held-out confirmation cohort and requires the frozen design, model selections and permission for that analysis. Keep this boundary even when running only part of the workflow. O7 requires O6 results and the [Psych-201 discrete revision](../configs/original/main.yaml) under `data/raw/Psych-201-discrete/data`. None of these steps is part of the offline checks.

```bash
python scripts/original/05_fit_individuality.py
python scripts/original/06_confirm_retest.py build
python scripts/original/06_confirm_retest.py extract
python scripts/original/06_confirm_retest.py analyze
python scripts/original/06_confirm_retest.py persona
python scripts/original/07_run_psych201.py extract --model all --shard all
python scripts/original/07_run_psych201.py analyze
```

### Matched Psych-101 controls and O4 finalisation

Use the pinned `data/raw/Psych-101/prompts_training.jsonl`. O8 training requires a separate compatible CUDA environment at `.venv-o8` with the project package, Unsloth, TRL, bitsandbytes, datasets, torch and transformers. The main lock does not pin the entire training stack. Verify the original training environment before training. The O8 preflight loads a local tokenizer and checks CUDA. The two training commands create substantial model artefacts. Reuse existing verified controls for their original run instead of repeating training.

```bash
python scripts/original/08_train_shuffled_control.py prepare
.venv-o8/bin/python scripts/original/08_train_shuffled_control.py preflight
.venv-o8/bin/python scripts/original/08_train_shuffled_control.py train --kind intact
.venv-o8/bin/python scripts/original/08_train_shuffled_control.py train --kind shuffled
```

Return to the main environment. The finaliser reads **both** layer-24 control curves. If either is unavailable, keep the earlier caches and defer finalisation. Never substitute the base model for a missing control.

```bash
python scripts/original/03_extract_8b_states.py --model reproduced_intact_psych101_8b --task all
python scripts/original/03_reconcile_8b_manifest.py --models reproduced_intact_psych101_8b
python scripts/original/04_fit_shared_manifold.py --model reproduced_intact_psych101_8b --layer 24
python scripts/original/03_extract_8b_states.py --model response_shuffled_psych101_8b --task all
python scripts/original/03_reconcile_8b_manifest.py --models response_shuffled_psych101_8b
python scripts/original/04_fit_shared_manifold.py --model response_shuffled_psych101_8b --layer 24
python scripts/original/04_fit_shared_controls.py finalize
python scripts/original/04_characterize_geometry.py retained
```

## 4. Test native-choice effects and Jacobian access

Place the [pinned Jacobian Lens checkout](https://github.com/anthropics/jacobian-lens/tree/581d398613e5602a5af361e1c34d3a92ea82ba8e) at `data/raw/jacobian-lens-code` with its dependencies. O9 requires the shuffled model, the frozen Psych-101 prompts and Minitaur bases for layers 8, 16 and 24. Here `--model all` covers the three J-Lens models. Verify `results/original/jlens_access.parquet` before the O10 interventions.

```bash
python scripts/original/09_fit_jlens.py freeze-prompts
python scripts/original/09_fit_jlens.py fit --model all
python scripts/original/09_fit_jlens.py analyze
python scripts/original/10_run_interventions.py run --task all
python scripts/original/10_run_interventions.py finalize
```

The O9 and O10 summaries are `jlens_statistics.json` and `causal_statistics.json` under `results/original/`. The original O12 primary statistics also require participant-level confirmation outputs. They cannot be regenerated in full from the included group tables.

## 5. Repeat the 70B behavioural readout under NF4

The [extractor](../src/extensions/nf4_extraction/run_full.py) needs a separate Linux/CUDA workspace, frozen plan, prior manifests, input files, base model and adapter. Its output root is the script directory. Keep it in an isolated copy at `$CM_NF4_PROJECT_ROOT/EXTENSIONS/full_nf4_20260914` with the original co-located inputs. Configure `CM_NF4_ORIGINAL_ROOT`, `CM_NF4_INPUTS_ROOT`, `CM_NF4_PILOT_ROOT`, `CM_NF4_BASE_MODEL` and `CM_NF4_ADAPTER_MODEL` per [data access](data.md). Its `--check-only` preflight writes local status and requires sufficient output storage. It cannot run from a bare public checkout.

After extraction, [setup_views.py](../src/extensions/nf4_behavioral/setup_views.py) expects the original snapshot with the 57 recorded source digests and private split file. Point `CM_NF4_SNAPSHOT_ROOT` to that snapshot and provide a writable adapter directory and a separate work root. For each of `llama_base_70b_nf4` and `centaur_70b_nf4`, run [stage_shared.py](../src/extensions/nf4_behavioral/stage_shared.py) with `--snapshot-root "$CM_NF4_SNAPSHOT_ROOT" --view-root "$WORK_ROOT/views/$MODEL" --model "$MODEL" --layer 60` and each `--action` in order: `rank-curve`, `full`, `task-specific`, `haar`, `held-out`, `finalize`. This yields behavioural control tables. The extension does not perform 70B native interventions or Jacobian tests. The NF4 comparisons cannot establish exact BF16 results.

## Figure rendering

Selected aggregate inputs are available in [source_data](../data/aggregates/README.md). The plotting sources and complete panel selections for Figures 1–5 of this manuscript have not been verified for public release. [12_make_results.py](../src/visualization/12_make_results.py) renders an earlier figure set. See the [figure map](results-map.md) for the remaining inputs.

## Archived curves

Run `python scripts/plot_checks.py curves.svg` with the locked dependencies and a fresh output filename. This reruns the table checks, then imports the original [_best_dimension_summary](../src/visualization/12_make_results.py) without running its pipeline. Each point is the mean validation loss at the best learning-rate and weight-decay pair for that dimension. Vertical lines mark the independently checked one-SE selections (128, 64, 64).

This is a new diagnostic layout. The earlier five-figure program also expects the original base curve, selected configuration, private-rank, transfer and intervention tables. Its numbering cannot establish a mapping to the later figures. See [data access](data.md) and the training steps above for restricted inputs.

该命令使用原始汇总函数重绘三条验证曲线。虚线为一个标准误规则选出的秩。图版为独立核验用，缺少的输入不会由其他模型或模拟数据替代。

## Restricted historical figure bundle

Authorized custodians can run `python scripts/archive_figures.py "$ARCHIVE"` against the original read-only archive with manifests/file-manifest.json. The check expects the original 8B result tables, neural status, primary statistics, configuration and plotting script. Rendering uses the verified archive configuration, never a substituted public configuration. It rejects missing, ambiguous or altered files. Obtain access through the study data custodian under the original dataset and model terms. See [data access](data.md).

Only in an approved analysis environment, add `--render /private/new-output` to invoke the original five-figure exporter. This writes sensitive source tables, and the fourth figure fits regressions. Keep the entire output private. The original figure order differs from the [manuscript map](results-map.md). For example, the earlier Figure 1 plots readouts while the manuscript starts with a schematic. This interface does not reproduce the manuscript layout.

受限归档默认只做完整性检查。显式重绘会计算回归并输出受限表格，仅可在授权环境使用。早期图号与论文不同。
