# Shared Coordinates

[![Python](https://img.shields.io/badge/8B%20Python-3.10-3776AB?style=flat)](#getting-started)
[![License](https://img.shields.io/badge/license-CC%20BY%204.0-22863a?style=flat)](LICENSE)
[![Repository size](https://img.shields.io/github/repo-size/M0M0KO/shared-coordinates?style=flat)](https://github.com/M0M0KO/shared-coordinates)
[![Stars](https://img.shields.io/github/stars/M0M0KO/shared-coordinates?style=flat)](https://github.com/M0M0KO/shared-coordinates/stargazers)
[![Forks](https://img.shields.io/github/forks/M0M0KO/shared-coordinates?style=flat)](https://github.com/M0M0KO/shared-coordinates/forks)

[中文](README.zh-CN.md) · [Methods and reproduction](docs/reproduction.md) · [Analysis tables](source_data/README.md) · [Figure mapping](docs/results-map.md)

This repository contains code and supporting materials for the following manuscript.

**Shared representations across cognitive tasks influence language model decisions**

## Overview

We tested whether language models share predictive directions across cognitive tasks and whether editing those directions changes choices. The three primary 8B readout contrasts did not survive Holm correction. We report the intervention analyses separately.

We fit task-conditioned choice readers to frozen model states and compare shared, full, task-specific and random subspaces. Finite activation edits and Jacobian-based sensitivity test the downstream role of these directions. An extension repeats the behavioral readout analysis with NF4-quantized 70B models.

## Main findings

| Analysis | Archived evidence |
| --- | --- |
| 8B shared readouts and controls | Shared-subspace, control and retained-information tables. The three frozen primary contrasts did not pass Holm correction; estimates and intervals are in the [primary statistics](source_data/analysis_tables/8b_primary_statistics.json). |
| Native-choice interventions | Aggregate tests of coordinate swaps and projection ablations against matched random-subspace controls, reported separately in [intervention statistics](source_data/analysis_tables/8b_causal_statistics.json). |
| Downstream accessibility | Jacobian-access tables and [aggregate comparisons](source_data/analysis_tables/8b_jlens_statistics.json) across models, layers and response-shuffled controls. |
| 70B NF4 behavioral extension | Shared-readout and control tables for base and Centaur models. The archived primary contrasts did not pass Holm correction in either model; see the [base](source_data/analysis_tables/70b_base_primary_statistics.json) and [Centaur](source_data/analysis_tables/70b_centaur_primary_statistics.json) statistics. |

Readout performance, finite-edit effects and Jacobian sensitivity answer different questions. The 70B results cover behavioral readouts under NF4 quantization. Exact-BF16 70B analysis remains resource-incomplete; 70B native interventions and Jacobian analyses are outside this release.

## Getting started

### Environment and commands

The frozen 8B environment uses Python 3.10 on Linux. From the repository root:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
python -m pip install --no-deps -e .
python scripts/check_release.py
python -m pytest -q extensions/nf4_behavioral/test_stage_shared.py extensions/nf4_behavioral/test_setup_views.py tests/test_original_falsification.py tests/test_original_inference.py tests/test_original_shared_controls_cache.py tests/test_shared_speedups.py tests/test_redaction.py
```

### Expected outputs

The release check and listed tests inspect code and contracts without downloading data or loading a model. The broader suite requires the pinned Linux environment and, for some integration tests, the public SRO checkout. Full extraction requires NVIDIA GPU resources, separately acquired weights and verified inputs. See the [reproduction workflow](docs/reproduction.md) before running analysis stages.

## Figures and analyses

[Analysis guide](docs/results-map.md) · The tables support numerical inspection. Rendering the final panels requires additional plotting code.

| Figure or analysis | Figure, code or method | Source |
| --- | --- | --- |
| 2 | [04_fit_shared_manifold.py](scripts/original/04_fit_shared_manifold.py) | [8b_primary_statistics.json](source_data/analysis_tables/8b_primary_statistics.json) |
| 3 | [10_run_interventions.py](scripts/original/10_run_interventions.py) | [8b_causal_statistics.json](source_data/analysis_tables/8b_causal_statistics.json) |
| 4 | [09_fit_jlens.py](scripts/original/09_fit_jlens.py) | [8b_jlens_statistics.json](source_data/analysis_tables/8b_jlens_statistics.json) |
| 5 | [stage_shared.py](extensions/nf4_behavioral/stage_shared.py) | [README.md](source_data/README.md) |

## Reproduction scope

| Component | Included here | Additional inputs |
| --- | --- | --- |
| 8B analysis | Frozen settings, state-extraction and readout code, controls, intervention and Jacobian analyses | Source datasets, model weights, generated participant splits and cached states |
| 70B NF4 behavioral analysis | Extraction source, model identity records, isolated model-view adapter and readout workflow | Compatible quantization runtime, model files and verified layer-60 state arrays |
| Numerical result inspection | Selected group-level Parquet tables, aggregate statistics and file inventories | Participant-level records, extracted states and fitted weights are stored separately |
| Manuscript figures | Analysis-to-figure mapping and selected numerical inputs | Current plotting scripts, panel selections and export commands |

Figure 1 is conceptual. Figures 2–4 use the 8B analysis; Figure 5 uses the 70B NF4 extension. The current manuscript plotting scripts and complete panel-level inputs have not yet been added. `scripts/original/12_make_results.py` renders an earlier figure set. The [figure map](docs/results-map.md) records the remaining inputs for each figure.

## Repository structure

| Location | Contents |
| --- | --- |
| [`configs/`](configs/) | Frozen analysis settings and task audit |
| [`src/cognitive_manifold/`](src/cognitive_manifold/) | Data parsing, state extraction, geometry, readouts and inference |
| [`scripts/original/`](scripts/original/) | 8B analysis stages and original-profile utilities |
| [`extensions/nf4_extraction/`](extensions/nf4_extraction/) | 70B NF4 state extraction |
| [`extensions/nf4_behavioral/`](extensions/nf4_behavioral/) | 70B behavioral readout adapter and tests |
| [`tests/`](tests/) | Unit and contract tests |
| [`manifests/public/`](manifests/public/) | Source revisions and model file inventory |
| [`docs/`](docs/) | Data access, reproduction, figure mapping and provenance |
| [`source_data/`](source_data/README.md) | Selected group-level analysis tables |

Generated data, model, cache and output directories are Git-ignored. The [provenance record](docs/provenance.md) distinguishes this public release from the original production repository.

## Data availability

Behavioral inputs come from the [Self-Regulation Ontology](https://github.com/IanEisenberg/Self_Regulation_Ontology) Complete and Retest datasets at commit `4e6e837fb5aaca87ed5914fd9be251156f43eec9`. [Psych-101](https://huggingface.co/datasets/marcelbinz/Psych-101), revision `611565c66395e2787cd7e3305149bb75dc138024`, supplies task materials and context.

Obtain model weights from their publishers under the applicable terms. The repository distributes neither source datasets nor weights. It also excludes participant-level records, hidden states and server logs. `scripts/original/02_build_sro_sessions.py` generates the development/confirmation split from the frozen SRO input and seed; participant-level split records remain outside Git. Model access and file identities are documented in [data and model inputs](docs/data.md).

## Citation

Cite the study using the manuscript title above. When citing this code, include the [repository URL](https://github.com/M0M0KO/shared-coordinates) and the commit used. The figure map identifies the analysis sources associated with the manuscript.

## License

Original material in this repository is licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/), unless otherwise noted. See [LICENSE](LICENSE). Third-party datasets, model weights and dependencies retain their own terms.

## Contact

For questions about the code or results, [open an issue](https://github.com/M0M0KO/shared-coordinates/issues). Include the version and the command you ran.
