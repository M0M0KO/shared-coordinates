# Figures and analyses

[README](../README.md)

Figures 1–5 and S1–S3 link to original artwork. The panel guide identifies which results can be redrawn from public inputs.


## Figure 1

[Figure 1](../figures/main/Figure_1.png) · [Plot script](../src/visualization/overview.py)

**Study design**

The script draws an independent overview. The original editable diagram is unavailable.

| Panel | Measure and selection | Inputs | Plot or check |
| --- | --- | --- | --- |
| 1 | Independent workflow diagram | — | [draw()](../src/visualization/overview.py#L10) |

## Figure 2

[Figure 2](../figures/main/Figure_2.png) · [Plot script](../src/visualization/plot_checks.py)

**8B validation curves**

render() left: Minitaur. Select rank by the one-SE rule on validation folds.

[8b_shared_manifold.parquet](../data/aggregates/8b_shared_manifold.parquet) · [8b_shared_controls.parquet](../data/aggregates/8b_shared_controls.parquet) · [8b_primary_statistics.json](../data/aggregates/8b_primary_statistics.json)

[plot_checks.py](../src/visualization/plot_checks.py)

| Panel | Measure and selection | Inputs | Plot or check |
| --- | --- | --- | --- |
| 2a | Minitaur layer 24, five folds, one-SE rule | [8b_shared_manifold.parquet](../data/aggregates/8b_shared_manifold.parquet) · [8b_shared_controls.parquet](../data/aggregates/8b_shared_controls.parquet) · [8b_primary_statistics.json](../data/aggregates/8b_primary_statistics.json) | [render()](../src/visualization/plot_checks.py#L14) |
| 2b | Matched 8B base curve unavailable | — | — |
| 2c | Minitaur readout controls, summary checks | [8b_shared_manifold.parquet](../data/aggregates/8b_shared_manifold.parquet) · [8b_shared_controls.parquet](../data/aggregates/8b_shared_controls.parquet) · [8b_primary_statistics.json](../data/aggregates/8b_primary_statistics.json) | [readout()](../src/statistics_impl/recheck_tables.py#L63) |
| 2d | 16 tasks, null-normalised retention | [8b_shared_manifold.parquet](../data/aggregates/8b_shared_manifold.parquet) · [8b_retained_information.parquet](../data/aggregates/8b_retained_information.parquet) | [retained()](../src/statistics_impl/recheck_tables.py#L143) |

## Figure 3

[Figure 3](../figures/main/Figure_3.png) · [Plot script](../src/visualization/plot_edits.py)

**Native-choice edits**

The [independent redraw](../figures/previews/edits.svg) reads four archived estimates from the original profile. Each attenuation contrast covers 268 participant clusters and 16 tasks. The donor swap covers 266 participant clusters, 16 tasks and 16,000 pairs. The script checks the counts and retains the stored estimates. Re-estimating the effects or rerunning the 10,000 permutations would require the intervention records and cluster assignments.

[8b_causal_statistics.json](../data/aggregates/8b_causal_statistics.json)

[plot_edits.py](../src/visualization/plot_edits.py)

| Panel | Measure and selection | Inputs | Plot or check |
| --- | --- | --- | --- |
| 3a | Layer 24 workflow, original image only | — | — |
| 3b | Attenuation 25%, 50%, 100%, aggregate only | [8b_causal_statistics.json](../data/aggregates/8b_causal_statistics.json) | [estimates()](../src/visualization/plot_edits.py#L14) |
| 3c | Attenuation 25%, 50%, 100%, aggregate only | [8b_causal_statistics.json](../data/aggregates/8b_causal_statistics.json) | [estimates()](../src/visualization/plot_edits.py#L14) |
| 3d | Same-task donor, 16,000 pairs, aggregate only | [8b_causal_statistics.json](../data/aggregates/8b_causal_statistics.json) | [estimates()](../src/visualization/plot_edits.py#L14) |
| 3e | Task distributions unavailable | — | — |

## Figure 4

[Figure 4](../figures/main/Figure_4.png) · [Statistical check](../src/statistics_impl/recheck_tables.py#L162)

**Local sensitivity**

In the restored directory run scripts/recheck_tables.py on J-Lens summaries. See the independent redraw below for layers 8, 16 and 24. The original layout requires separate inputs.

[8b_jlens_access.parquet](../data/aggregates/8b_jlens_access.parquet) · [8b_jlens_statistics.json](../data/aggregates/8b_jlens_statistics.json)

| Panel | Measure and selection | Inputs | Plot or check |
| --- | --- | --- | --- |
| 4a | Layers 8, 16, 24 to 32, workflow only | — | — |
| 4b | Trained, base and shuffled access | [8b_jlens_access.parquet](../data/aggregates/8b_jlens_access.parquet) · [8b_jlens_statistics.json](../data/aggregates/8b_jlens_statistics.json) | [jlens()](../src/statistics_impl/recheck_tables.py#L162) |
| 4c | Layer 24 random reference, 1,000 bases per model | [8b_jlens_access.parquet](../data/aggregates/8b_jlens_access.parquet) · [8b_jlens_statistics.json](../data/aggregates/8b_jlens_statistics.json) | [jlens()](../src/statistics_impl/recheck_tables.py#L162) |
| 4d | Trained minus base | [8b_jlens_access.parquet](../data/aggregates/8b_jlens_access.parquet) · [8b_jlens_statistics.json](../data/aggregates/8b_jlens_statistics.json) | [jlens()](../src/statistics_impl/recheck_tables.py#L162) |
| 4e | Trained minus shuffled | [8b_jlens_access.parquet](../data/aggregates/8b_jlens_access.parquet) · [8b_jlens_statistics.json](../data/aggregates/8b_jlens_statistics.json) | [jlens()](../src/statistics_impl/recheck_tables.py#L162) |

## Figure 5

[Figure 5](../figures/main/Figure_5.png) · [Plot script](../src/visualization/plot_checks.py)

**70B NF4 validation curves**

render() middle and right: Base and Centaur. The 4-bit curves do not establish BF16 performance.

[70b_base_shared_manifold.parquet](../data/aggregates/70b_base_shared_manifold.parquet) · [70b_base_shared_controls.parquet](../data/aggregates/70b_base_shared_controls.parquet) · [70b_base_primary_statistics.json](../data/aggregates/70b_base_primary_statistics.json) · [70b_centaur_shared_manifold.parquet](../data/aggregates/70b_centaur_shared_manifold.parquet) · [70b_centaur_shared_controls.parquet](../data/aggregates/70b_centaur_shared_controls.parquet) · [70b_centaur_primary_statistics.json](../data/aggregates/70b_centaur_primary_statistics.json)

[plot_checks.py](../src/visualization/plot_checks.py)

| Panel | Measure and selection | Inputs | Plot or check |
| --- | --- | --- | --- |
| 5a | Centaur NF4 layer 60, right plot | [70b_centaur_shared_manifold.parquet](../data/aggregates/70b_centaur_shared_manifold.parquet) · [70b_centaur_shared_controls.parquet](../data/aggregates/70b_centaur_shared_controls.parquet) · [70b_centaur_primary_statistics.json](../data/aggregates/70b_centaur_primary_statistics.json) | [render()](../src/visualization/plot_checks.py#L14) |
| 5b | Base NF4 layer 60, middle plot | [70b_base_shared_manifold.parquet](../data/aggregates/70b_base_shared_manifold.parquet) · [70b_base_shared_controls.parquet](../data/aggregates/70b_base_shared_controls.parquet) · [70b_base_primary_statistics.json](../data/aggregates/70b_base_primary_statistics.json) | [render()](../src/visualization/plot_checks.py#L14) |
| 5c | Readout control summaries | [70b_base_shared_manifold.parquet](../data/aggregates/70b_base_shared_manifold.parquet) · [70b_base_shared_controls.parquet](../data/aggregates/70b_base_shared_controls.parquet) · [70b_base_primary_statistics.json](../data/aggregates/70b_base_primary_statistics.json) · [70b_centaur_shared_manifold.parquet](../data/aggregates/70b_centaur_shared_manifold.parquet) · [70b_centaur_shared_controls.parquet](../data/aggregates/70b_centaur_shared_controls.parquet) · [70b_centaur_primary_statistics.json](../data/aggregates/70b_centaur_primary_statistics.json) | [readout()](../src/statistics_impl/recheck_tables.py#L63) |
| 5d | Family omission requires other inputs | — | — |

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
