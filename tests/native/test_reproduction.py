"""Read-only checks of the release and the published aggregate calculations."""

import json
import shlex

import pandas as pd
import pytest
import yaml

from scripts import check_release as boundary
from scripts import recheck_tables as replay


def test_public_tables():
    report = replay.recheck()
    assert report["retained_rows"] == 480
    assert len(report["jlens_tests"]) == 15
    for name, rank in (("8b", 128), ("70b_base", 64), ("70b_centaur", 64)):
        assert report[name]["selected_rank"] == rank
        assert not any(value["reject"] for value in report[name]["from_model_summaries"].values())


def test_misaligned_nulls():
    frame = pd.read_parquet(replay.TABLES / "8b_jlens_access.parquet")
    config = yaml.safe_load(
        (replay.ROOT / "configs/original/main.yaml").read_text(encoding="utf-8")
    )
    frame.loc[frame["replicate"] == 0, "replicate"] = 1000
    with pytest.raises(ValueError, match="Haar replicates"):
        replay.jlens(frame, config)


@pytest.mark.parametrize("error", ["duplicate-fold", "wrong-layer", "wrong-task"])
def test_readout_rejects_wrong_input(error):
    curve = pd.read_parquet(replay.TABLES / "8b_shared_manifold.parquet")
    controls = pd.read_parquet(replay.TABLES / "8b_shared_controls.parquet")
    config = yaml.safe_load(
        (replay.ROOT / "configs/original/main.yaml").read_text(encoding="utf-8")
    )
    if error == "duplicate-fold":
        curve.loc[curve.fold == 1, "fold"] = 0
    elif error == "wrong-layer":
        controls.loc[0, "layer"] = 60
    else:
        curve.at[0, "task_nll"] = {"unknown": 0.1}
    with pytest.raises(ValueError):
        replay.readout(curve, controls, config, "minitaur_8b", 24)


def test_archive_check_is_independent_of_documentation(tmp_path):
    # No .git and no staging. Use actual inventoried scientific and source-data bytes.
    for path in ("source_data/manifest.json", "source_inventory.json"):
        target = tmp_path / path
        target.parent.mkdir(exist_ok=True)
        target.write_bytes((replay.ROOT / path).read_bytes())
        records = json.loads(target.read_text(encoding="utf-8"))
        for name in records.get("files", records):
            item = target.parent / name
            item.parent.mkdir(parents=True, exist_ok=True)
            item.write_bytes((replay.ROOT / item.relative_to(tmp_path)).read_bytes())
    (tmp_path / "README.md").write_text("Edited prose", encoding="utf-8")
    files = boundary.archive_files(tmp_path)
    assert boundary.check(tmp_path, files, verify_snapshot=True) == (57, 13)
    assert replay.recheck(tmp_path / "source_data/analysis_tables")["retained_rows"] == 480
    changed = tmp_path / "source_data/analysis_tables/8b_primary_statistics.json"
    changed.write_bytes(changed.read_bytes() + b" ")
    assert boundary.check(tmp_path, files, verify_snapshot=False) == (57, 13)
    with pytest.raises(ValueError, match="Snapshot digest mismatch"):
        boundary.check(tmp_path, files, verify_snapshot=True)
    (tmp_path / "configs/original/splits.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Excluded entry"):
        boundary.check(tmp_path, boundary.archive_files(tmp_path), verify_snapshot=False)


def test_first_run_dependency_order():
    """Dry check the documented commands. Never execute a training or evaluation step."""
    guide = (replay.ROOT / "docs/reproduction.md").read_text(encoding="utf-8")
    commands = [
        shlex.split(line)[1:]
        for line in guide.splitlines()
        if line.startswith(("python scripts/", ".venv-o8/bin/python scripts/"))
    ]
    assert all((replay.ROOT / cmd[0]).is_file() for cmd in commands)

    def step(command):
        return commands.index(shlex.split("scripts/original/" + command))

    audit = step("02_audit_context_lengths.py")
    assert step("02_build_sro_sessions.py --task all") < audit
    finalize = step("04_fit_shared_controls.py finalize")
    assert not any("03_extract_8b_states.py --model all" in " ".join(cmd) for cmd in commands)
    prepare = step("08_train_shuffled_control.py prepare")
    preflight = step("08_train_shuffled_control.py preflight")
    assert prepare < preflight
    base = step("03_reconcile_8b_manifest.py --models minitaur_8b llama_base_8b")
    for model in ("minitaur_8b", "llama_base_8b"):
        assert audit < step(f"03_extract_8b_states.py --model {model} --task all") < base
        assert base < step(f"04_fit_shared_manifold.py --model {model} --layer 24") < prepare
    for action in ("full", "task-specific", "haar", "held-out"):
        assert base < step(f"04_fit_shared_controls.py {action}") < finalize
    for kind, model in (
        ("intact", "reproduced_intact_psych101_8b"),
        ("shuffled", "response_shuffled_psych101_8b"),
    ):
        train = step(f"08_train_shuffled_control.py train --kind {kind}")
        extract = step(f"03_extract_8b_states.py --model {model} --task all")
        reconcile = step(f"03_reconcile_8b_manifest.py --models {model}")
        fit = step(f"04_fit_shared_manifold.py --model {model} --layer 24")
        assert preflight < train < extract < reconcile < fit < finalize
    assert finalize < step("09_fit_jlens.py fit --model all") < step("09_fit_jlens.py analyze")
    assert step("09_fit_jlens.py analyze") < step("10_run_interventions.py run --task all")
