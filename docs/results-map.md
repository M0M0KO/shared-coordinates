# Figures and analyses

[Original commands run in the prepared directory · 原工程命令在还原目录执行](layout.md)

[English](../README.md) · [中文](../README.zh-CN.md) · [Methods](reproduction.md#3-extract-8b-states-and-fit-readouts) · **Figures and analyses** · [Reproduction guide](reproduction.md) · [Data sources](data.md) · [Downloads](../DOWNLOADS.md)

The table identifies the analysis behind each manuscript figure. The selected group-level outputs available in this repository are listed separately from the outputs still needed for panel-level reproduction.

| Manuscript item | Analysis source | Available numerical outputs | Materials outside this release |
| --- | --- | --- | --- |
| Figure 1 | Conceptual schematic | No model output | Editable schematic source and export command |
| Figure 2: 8B shared readouts | [scripts/original/03_extract_8b_states.py](../src/original/03_extract_8b_states.py), [04_fit_shared_manifold.py](../src/original/04_fit_shared_manifold.py), [04_fit_shared_controls.py](../src/original/04_fit_shared_controls.py); [src/cognitive_manifold/geometry](../src/cognitive_manifold/geometry) | Selected 8B shared-readout, control and retained-information tables in [source_data](../data/aggregates/README.md) | Figure 2 script, chosen model/rank, panel inputs and output filenames |
| Figure 3: native-choice edits | [scripts/original/10_run_interventions.py](../src/original/10_run_interventions.py); [src/cognitive_manifold/models/residual_intervention.py](../src/cognitive_manifold/models/residual_intervention.py) | [Group contrast redraw](#group-edits) from [four estimates](../data/aggregates/8b_causal_statistics.json). Trial-level intervention records remain outside Git. | Original layout, individual distributions and task-level contrasts |
| Figure 4: downstream accessibility | [scripts/original/09_fit_jlens.py](../src/original/09_fit_jlens.py); response-shuffled control from [08_train_shuffled_control.py](../src/original/08_train_shuffled_control.py) | Jacobian access table and aggregate statistics in [source_data](../data/aggregates) | Original panel layout and schematic source |
| Figure 5: 70B NF4 readouts | [extensions/nf4_extraction](../src/extensions/nf4_extraction) followed by [extensions/nf4_behavioral/stage_shared.py](../src/extensions/nf4_behavioral/stage_shared.py) | Layer-60 shared-readout, control and aggregate endpoint tables for both 70B models in [source_data](../data/aggregates) | Figure 5 script, chosen ranks, panel inputs and output filenames |

Run `python -B scripts/recheck_tables.py` in the restored directory to check rank selection for Figures 2 and 5, the retained-information calculation and the Figure 4 comparisons. See [offline checks](reproduction.md#offline-checks-with-the-included-files) for expected outputs. Figure 3 provides summaries only. The tables do not reproduce the manuscript figures directly. [scripts/original/12_make_results.py](../src/visualization/12_make_results.py) renders an earlier figure set; the independent redraws below cover selected panels.

## Group edits

Run `python scripts/plot_edits.py edits.svg` in the restored directory with Matplotlib 3.6 or later and a new output filename. This independent chart separates two outcomes with different units of interpretation.

- At 25%, 50% and 100% attenuation, excess observed-choice negative log likelihood relative to matched random edits was 0.0034, 0.0072 and 0.0165 (268 participant clusters).
- Across 16,000 donor pairs, donor-matched log probability increased by 0.0741 relative to random replacement (266 participant clusters).

The script reads the archived estimates for 16 tasks. It checks the cluster counts and design metadata without recomputing permutation tests. Group means do not establish consistent effects across tasks. No point distributions, confidence intervals or task-specific values are inferred.

## Additional panel checks

[Access and training controls](../src/visualization/plot_access_controls.py) redraws 4b–e and S2b from the checkout. It exports the layer scores and fold means. See [S1](panel-guide.md#figure-s1), [S2](panel-guide.md#figure-s2) and [S3](panel-guide.md#figure-s3) for the available inputs.
