# Code provenance

[English](../README.md) · [中文](../README.zh-CN.md) · [Methods](reproduction.md#3-extract-8b-states-and-fit-readouts) · [Figures and analyses](results-map.md) · [Reproduction guide](reproduction.md) · [Data sources](data.md) · [Downloads](../DOWNLOADS.md)

The 8B analysis code comes from `cognitive-manifold` at commit `32cb897`. The 70B NF4 extractor and behavioural readout code were developed later using a checked copy of the same analysis code. The shared algorithms in this repository were checked against that source before preparation for release.

The original public snapshot adapted paths and a test prerequisite.

- [configs/original/main.yaml](../configs/original/main.yaml) no longer contains two paths to private source documents. Its numerical settings are unchanged.
- The NF4 extractor accepts paths to the data and model files through environment variables. Its extraction method, selected layers and quantization settings are unchanged.
- The 70B behavioural readout locates the original code through `CM_NF4_SNAPSHOT_ROOT`. Its checks on the input files are unchanged.
- The raw-SRO integration test runs when the SRO data have been downloaded. It is skipped otherwise.

The reader-facing [aggregate replay](../src/statistics_impl/recheck_tables.py), [release checks](../scripts/check_release.py) and [regression tests](../tests/native/test_reproduction.py) are separate from the frozen production scripts. These additions leave the original inventories, model settings and aggregate files unchanged.

The repository excludes model weights, hidden states, participant-level records, machine-specific run state and logs. It includes selected group-level analysis tables in [source_data](../data/aggregates/README.md). See [reproduction.md](reproduction.md) for the inputs and environment needed to rerun the analysis.

See the [task inventory](reports/original/task_audit_inventory.md) for the initial header check and the [source inventory](../configs/provenance/source_inventory.json) for the analysis files.
