# Study details and supplementary results

[README](../README.md) · [Panel data](panel-guide.md) · [Commands](native-commands.md)

Figures 1–5 and S1–S3 link to original artwork. The panel guide identifies which results can be redrawn from public inputs.

[Replot the validation curves](../docs/reproduction.md#archived-curves) with the original dimension summary and the released 8B and 70B tables.

The 70B extension covers behavioural readouts with NF4 quantisation. The full BF16 analysis remains incomplete. The native interventions and Jacobian analyses cover the 8B models only.

## Analysis details

Figure 1 outlines the design. The [panel guide](panel-guide.md) separates independent redraws, numerical checks and panels available only as artwork.

| Figure or analysis | Comparison | Code and sources |
| --- | --- | --- |
| Figure 2 | Compare 8B readouts | [04_fit_shared_manifold.py](../src/original/04_fit_shared_manifold.py) · [8b_primary_statistics.json](../data/aggregates/8b_primary_statistics.json) |
| Figure 3 | Edit model states and compare choices | [10_run_interventions.py](../src/original/10_run_interventions.py) · [8b_causal_statistics.json](../data/aggregates/8b_causal_statistics.json) |
| Figure 4 | Compare local sensitivity across layers | [09_fit_jlens.py](../src/original/09_fit_jlens.py) · [8b_jlens_statistics.json](../data/aggregates/8b_jlens_statistics.json) |
| Figure 5 | Compare 70B NF4 readouts | [stage_shared.py](../src/extensions/nf4_behavioral/stage_shared.py) · [source_data/README.md](../data/aggregates/README.md) |

Figures 1–5 and S1–S3 link to original artwork. The panel guide identifies which results can be redrawn from public inputs.

## Evidence and limits

| Analysis | Included here | Additional inputs |
| --- | --- | --- |
| 8B analysis | Frozen settings, state-extraction and readout code, controls, intervention and Jacobian analyses | Source datasets, model weights, generated participant splits and cached states |
| 70B NF4 behavioural analysis | Extraction source, model identity records, isolated model-view adapter and readout workflow | Compatible quantisation runtime, model files and verified layer-60 state arrays |
| Numerical result inspection | Group tables, model summaries and [replay code](../src/statistics_impl/recheck_tables.py) | Participant-level records, extracted states and fitted weights are stored separately |
| Manuscript figures | Analysis-to-figure mapping and selected numerical inputs | Current plotting scripts, panel selections and export commands |

Figure 1 is conceptual. Figures 2–4 use the 8B analysis. Figure 5 uses the 70B NF4 extension. This release omits the manuscript plotting scripts and full panel inputs. [scripts/original/12_make_results.py](../src/visualization/12_make_results.py) renders an earlier figure set. The [figure map](../docs/results-map.md) records the remaining inputs for each figure.

[Methods](../docs/reproduction.md#3-extract-8b-states-and-fit-readouts) · [Figures and analyses](../docs/results-map.md) · [Reproduction guide](../docs/reproduction.md) · [Data sources](../docs/data.md) · [Downloads](../DOWNLOADS.md)

## Sources, citation and terms

Obtain model weights from their publishers under the applicable terms. The repository distributes neither source datasets nor weights. It also excludes participant-level records, hidden states and server logs. [scripts/original/02_build_sro_sessions.py](../src/original/02_build_sro_sessions.py) generates the development/confirmation split from the frozen SRO input and seed. Participant-level split records remain outside Git. Model access and file identities are documented in [data and model inputs](../docs/data.md).

[Terms for derived data and third-party materials](../data/LICENSE.md)

Original material in this repository is licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/), unless otherwise noted. See [LICENSE](../LICENSE). Third-party datasets, model weights and dependencies retain their own terms.

For the study, cite the manuscript title at the top of the [README](../README.md).

Independent previews cover the [design](../figures/previews/overview.svg) and [edits](../figures/previews/edits.svg). The [plotter](../src/visualization/plot_access_controls.py) uses [J-Lens scores](../data/aggregates/8b_jlens_access.parquet) to redraw 4b–e, including layer contrasts and random references.

<a id="figure-s1"></a>

### [Figure S1](../figures/supplementary/Figure_S1.png)

Layer depth, PCA budget, component removal and normalization require representation_sensitivities.parquet. [`04_characterize_geometry.py`](../src/original/04_characterize_geometry.py)

<a id="figure-s2"></a>

### [Figure S2](../figures/supplementary/Figure_S2.png)

[Released controls](../data/aggregates/8b_shared_controls.parquet) cover three conditions at rank 128. S2b gives each of the 16 tasks equal weight within each fold. The other ranks in S2a are incomplete. [`04_fit_shared_controls.py`](../src/original/04_fit_shared_controls.py)

<a id="figure-s3"></a>

### [Figure S3](../figures/supplementary/Figure_S3.png)

Angles, intrinsic dimensions and trajectories require task_subspace_angles.parquet, intrinsic_dimension.parquet and shared_trajectories.parquet. [`04_characterize_geometry.py`](../src/original/04_characterize_geometry.py)
