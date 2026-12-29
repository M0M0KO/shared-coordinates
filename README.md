# Shared Coordinates

[![Python](https://img.shields.io/badge/8B%20Python-3.10-3776AB?style=flat)](#getting-started)
[![Release](https://img.shields.io/badge/release-v0.1.0-286090?style=flat)](https://github.com/M0M0KO/shared-coordinates/releases/tag/v0.1.0)
[![Code license](https://img.shields.io/badge/code-CC%20BY%204.0-22863a?style=flat)](LICENSE)
[![Data license](https://img.shields.io/badge/data-CC%20BY%204.0-007973?style=flat)](data/LICENSE.md)
[![Repository size](https://img.shields.io/github/repo-size/M0M0KO/shared-coordinates?style=flat)](https://github.com/M0M0KO/shared-coordinates)
[![Stars](https://img.shields.io/github/stars/M0M0KO/shared-coordinates?style=flat)](https://github.com/M0M0KO/shared-coordinates/stargazers)
[![Forks](https://img.shields.io/github/forks/M0M0KO/shared-coordinates?style=flat)](https://github.com/M0M0KO/shared-coordinates/forks)

[中文](README.zh-CN.md) · [Main findings](#main-findings) · [Getting started](#getting-started) · [Figures and analyses](#figures-and-analyses) · [Reproduction scope](#reproduction-scope) · [Data availability](#data-availability)

**Manuscript** · *Shared representations across cognitive tasks influence language model decisions*

## Overview

Do language models use the same directions in their internal representations to predict choices across tasks? What happens to a choice when we change those directions?

We fitted task-conditioned choice readouts to frozen model states. In the 8B models, **none of the three primary readout comparisons passed Holm correction**. We then tested how the models’ own choices responded to activation edits and measured local sensitivity with Jacobians.

We compared shared, full, task-specific and random subspaces. A separate analysis repeated the behavioural comparisons with NF4-quantised 70B models.

## Main findings

**Reading Figure 2** · Readout tests ask which choices we can predict. Interventions measure how editing the model changes its choices. Jacobians describe sensitivity to small changes.

![Reading Figure 2](figures/main/Figure_2.png)

**Source data** · [8B readouts](data/aggregates/8b_primary_statistics.json) · [Interventions](data/aggregates/8b_causal_statistics.json) · [Four group estimates and redraw](docs/results-map.md#group-edits) · [Analysis tables](data/aggregates/README.md)

| Question | Comparison | Findings and scope |
| --- | --- | --- |
| Do shared directions predict choices across tasks? | We compared shared, full, task-specific and random subspaces. | None of the three primary 8B comparisons passed Holm correction. See the [estimates and intervals](data/aggregates/8b_primary_statistics.json) and [retained-information tables](data/aggregates/README.md). |
| What changes when we edit the model state? | We compared coordinate swaps and projection ablations with matched random edits. | The [intervention statistics](data/aggregates/8b_causal_statistics.json) report the effects on the models’ own choices separately from the readout comparisons. |
| Which directions affect the output locally? | We evaluated Jacobians by model and layer with shuffled responses as controls. | The [aggregate comparisons](data/aggregates/8b_jlens_statistics.json) summarise local sensitivity across layers and controls. |
| Do the readout results extend to larger models? | We repeated the behavioural analysis in NF4-quantised models. | Neither the [70B base model](data/aggregates/70b_base_primary_statistics.json) nor [Centaur](data/aggregates/70b_centaur_primary_statistics.json) passed the adjusted primary comparisons. |

[Study details and supplementary results](docs/analysis-guide.md)

## Getting started

### Environment and commands

From the repository root, install the dependencies in a clean Python environment. Check the files and recalculate the public statistics.

```bash
python -m pip install -r configs/requirements-replay.txt
python -B run.py verify
python -B run.py statistics
```

### Expected output

Recalculate ranks, 480 retention rows and 15 J-Lens tests. The edit preview displays four archived estimates. The statistics and figure commands print their output directories.

### Redraw the manuscript figures

Figures 1–5 and S1–S3 link to original artwork. The panel guide identifies which results can be redrawn from public inputs.

```bash
python -B run.py figures
```

To run all three steps together, use `python -B run.py reproduce`. See the [command guide](docs/native-commands.md) for the original workflows.

## Figures and analyses

| Figure | Analysis | Source data | Code |
| --- | --- | --- | --- |
| [Figure 1](figures/main/Figure_1.png) | Study design | [Panel data](docs/panel-guide.md#figure-1) | [Plot script](src/visualization/overview.py) |
| [Figure 2](figures/main/Figure_2.png) | 8B validation curves | [Panel data](docs/panel-guide.md#figure-2) | [Plot script](src/visualization/plot_checks.py) |
| [Figure 3](figures/main/Figure_3.png) | Native-choice edits | [Panel data](docs/panel-guide.md#figure-3) | [Plot script](src/visualization/plot_edits.py) |
| [Figure 4](figures/main/Figure_4.png) | Local sensitivity | [Panel data](docs/panel-guide.md#figure-4) | [Statistical check](src/statistics_impl/recheck_tables.py#L162) · [4b–e](src/visualization/plot_access_controls.py) |
| [Figure 5](figures/main/Figure_5.png) | 70B NF4 validation curves | [Panel data](docs/panel-guide.md#figure-5) | [Plot script](src/visualization/plot_checks.py) |
| [Figure S1](figures/supplementary/Figure_S1.png) | Sensitivity to representation choices | [Input scope](docs/panel-guide.md#figure-s1) | Artwork only |
| [Figure S2](figures/supplementary/Figure_S2.png) | Training controls | [Panel data](docs/panel-guide.md#figure-s2) | [S2b](src/visualization/plot_access_controls.py) |
| [Figure S3](figures/supplementary/Figure_S3.png) | Geometry of shared representations | [Input scope](docs/panel-guide.md#figure-s3) | Artwork only |

From the checkout root, redraw panels 4b–e and S2b into a new directory.

```bash
python -B src/visualization/plot_access_controls.py --out outputs/access-controls
```

## Reproduction scope

| Reproduction task | Included materials | Additional requirements |
| --- | --- | --- |
| L1 · Redraw figures | [Panel tables](data/aggregates) · [Plotting code](src/visualization) | Original panel layouts |
| L2 · Check statistics | [Readout and J-Lens checks](docs/analysis-guide.md) | Per-intervention records for tests |
| L3 · Rerun experiments | [Methods and input requirements](docs/reproduction.md) | Authorized weights and task data |

[Detailed methods, results and limitations](docs/analysis-guide.md)

[Statistical replay and input requirements](docs/replay.md)

## Repository structure

| Path | Contents |
| --- | --- |
| [run.py](run.py) | Check, compute, draw or restore the original layout |
| [configs](configs) | Settings, environment and path map |
| [src](src) | Methods, statistics and plotting code |
| [scripts](scripts) | Workflow tools and original entry points |
| [data](data) | Released inputs and reference values |
| [figures](figures) | Available figures or independent previews |
| [tests](tests) | Layout checks and original test suite |
| [docs](docs) | Panel guide, methods and access conditions |

[Path map](configs/paths.csv) · [Running original commands](docs/layout.md)

## Data availability

Behavioural inputs come from the [Self-Regulation Ontology](https://github.com/IanEisenberg/Self_Regulation_Ontology) Complete and Retest datasets at commit [4e6e837fb5aaca87ed5914fd9be251156f43eec9](https://github.com/IanEisenberg/Self_Regulation_Ontology/tree/4e6e837fb5aaca87ed5914fd9be251156f43eec9). [Psych-101](https://huggingface.co/datasets/marcelbinz/Psych-101), revision [611565c66395e2787cd7e3305149bb75dc138024](https://huggingface.co/datasets/marcelbinz/Psych-101/tree/611565c66395e2787cd7e3305149bb75dc138024), supplies task materials and context.

[Latest release · v0.1.0](https://github.com/M0M0KO/shared-coordinates/releases/tag/v0.1.0) · [Data sources and terms](data/LICENSE.md) · [All downloads](DOWNLOADS.md)

## Citation

For the software, cite Jiatao Yan, [v0.1.0](https://github.com/M0M0KO/shared-coordinates/releases/tag/v0.1.0), using [CITATION.cff](CITATION.cff). If you use a different [tag or commit](docs/replay.md#version-history), cite that revision.

First release · 2026-12-28 UTC

## License

The authors’ code and original materials are available under [CC BY 4.0](LICENSE) unless otherwise stated. See the [terms for data and figures](data/LICENSE.md). Third-party materials retain their original terms.

## Contact

For questions about reproduction, please open an [issue](https://github.com/M0M0KO/shared-coordinates/issues) with the software version, command, relevant figure or analysis and observed output. Please omit personal data and restricted materials.
