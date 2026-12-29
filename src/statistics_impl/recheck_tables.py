"""Recalculate checks supported by the public aggregates, without weights or raw data."""

from __future__ import annotations

import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cognitive_manifold.statistics.inference import holm_adjust  # noqa: E402

TABLES = ROOT / "source_data/analysis_tables"
MODELS = {
    "8b": ("minitaur_8b", 24),
    "70b_base": ("llama_base_70b_nf4", 60),
    "70b_centaur": ("centaur_70b_nf4", 60),
}


def require(condition, description):
    if not condition:
        raise ValueError(description)


def compare(actual, expected, label):
    np.testing.assert_allclose(
        actual, expected, rtol=1e-10, atol=1e-12, equal_nan=False, err_msg=label
    )


def endpoints(stats, alpha):
    """Recompute z, one-sided P and Holm adjustments from published model summaries."""
    family = stats["endpoints"]
    require(
        set(family) == {"cross_domain", "cross_time", "manifold_minus_factor"},
        "Unexpected primary endpoints",
    )
    require(stats["holm_alpha"] == alpha, "Incorrect alpha")
    raw = {}
    for name, row in family.items():
        fit = row["mixed_effects"]
        require(np.isfinite(fit["standard_error"]) and fit["standard_error"] > 0, name)
        compare(fit["estimate"], row["estimate"], name)
        z = fit["estimate"] / fit["standard_error"]
        compare(z, fit["z_value"], name)
        raw[name] = float(norm.sf(z))
        compare(raw[name], fit["one_sided_mixed_effects_p"], name)
        compare(raw[name], row["p_value"], name)
    results = holm_adjust(raw, alpha)
    for name, row in results.items():
        compare(row["holm_adjusted_p"], family[name]["holm_adjusted_p"], name)
        require(row["reject"] == family[name]["reject"], f"{name}: inconsistent decision")
    return results


def readout(curve, controls, config, model, layer):
    """Check the full grid, reselect its rank and align task-level losses by key."""
    spec = config["shared_manifold"]
    opt = spec["optimization"]
    folds = range(spec["participant_stratified_folds"])
    families = {
        task: family
        for family, tasks in config["task_audit"]["task_families"].items()
        for task in tasks
    }
    group = ["dimension", "learning_rate", "weight_decay"]
    grid = product(spec["dimensions"], opt["learning_rates"], opt["weight_decays"], folds)
    keys = curve.set_index([*group, "fold"], verify_integrity=True).index
    require(set(keys) == set(grid), f"{model}: incomplete rank grid")
    require(
        set(curve.model) == {model} and set(curve.layer) == set(controls.layer) == {layer},
        f"{model}: wrong model or layer",
    )
    require(
        curve.config_hash.nunique() == 1 and set(curve.config_hash) == set(controls.config_hash),
        f"{model}: mixed analysis profiles",
    )
    for frame in (curve, controls):
        require(np.isfinite(frame.validation_nll).all(), f"{model}: nonfinite NLL")
    for losses, nll in zip(curve.task_nll, curve.validation_nll, strict=True):
        require(set(losses) == set(families), f"{model}: wrong tasks")
        compare(np.mean(list(losses.values())), nll, f"{model}: task weighting")

    means = curve.groupby(group).validation_nll.agg(["mean", "sem"]).reset_index()
    by_rank = means.loc[means.groupby("dimension")["mean"].idxmin()]
    best = by_rank.loc[by_rank["mean"].idxmin()]
    selected = int(by_rank.loc[by_rank["mean"] <= best["mean"] + best["sem"], "dimension"].min())
    losses = curve.merge(by_rank[group], on=group, validate="many_to_one")
    expanded = pd.DataFrame(
        [
            (int(r.dimension), r.fold, task, loss, r.learning_rate, r.weight_decay)
            for r in losses.itertuples()
            for task, loss in r.task_nll.items()
        ],
        columns=["dimension", "fold", "task", "shared_nll", "learning_rate", "weight_decay"],
    )

    expected = {
        name: model
        for name in (
            "null_intercept",
            "shared_behavioral",
            "full_representation",
            "held_out_family_transfer",
            "task_specific",
            "haar_random",
        )
    }
    if model == "minitaur_8b":
        expected.update(
            shared_reproduced_intact="reproduced_intact_psych101_8b",
            shared_response_shuffled="response_shuffled_psych101_8b",
        )
    require(set(controls.control) == set(expected), f"{model}: missing control")
    full = spec["controls"]["full_representation_dim"]
    for name, frame in controls.groupby("control"):
        dim = {"full_representation": full, "null_intercept": 0}.get(name, selected)
        require(
            set(frame.model) == {expected[name]} and set(frame.dimension) == {dim},
            f"{model}: {name} rank or identity",
        )
        reps = range(spec["controls"]["haar_random_subspaces"]) if name == "haar_random" else [-1]
        keys = frame.set_index(["fold", "task", "replicate"], verify_integrity=True).index
        require(set(keys) == set(product(folds, families, reps)), f"{model}: {name} coverage")
        if name == "held_out_family_transfer":
            require((frame.held_out_family == frame.task.map(families)).all(), "Family mismatch")

    wide = controls[controls.replicate == -1].pivot(
        index=["fold", "task"], columns="control", values="validation_nll"
    )
    chosen = expanded[expanded.dimension == selected].set_index(["fold", "task"])
    compare(chosen.shared_nll.loc[wide.index], wide.shared_behavioral, f"{model}: selected NLL")
    return selected, expanded, wide


def retained(expanded, wide, selected, reference):
    keys = ["dimension", "fold", "task"]
    out = expanded.join(wide[["null_intercept", "full_representation"]], on=["fold", "task"])
    out = out.rename(columns={"null_intercept": "null_nll", "full_representation": "full_nll"})
    denominator = out.null_nll - out.full_nll
    require((denominator > 0).all(), "Full representation does not improve over null")
    out["retained_information_fraction"] = (out.null_nll - out.shared_nll) / denominator
    out["selected_dimension"] = out.dimension == selected
    pd.testing.assert_frame_equal(
        out.set_index(keys).sort_index(),
        reference.set_index(keys).sort_index(),
        check_like=True,
        check_dtype=False,
        rtol=1e-10,
        atol=1e-12,
    )
    return len(out)


def jlens(frame, config):
    """Replay the public O9 null sampling, keeping the original order of random draws."""
    spec = config["jlens"]
    n = spec["random_subspaces_for_null"]
    draws = config["statistics"]["permutation_replicates"]
    rng = np.random.default_rng(config["execution"]["seed"] + 1901)
    require(np.isfinite(frame.causal_access).all(), "Invalid causal access")
    require(
        set(frame.model) == set(spec["models"]) and set(frame.layer) == set(spec["source_layers"]),
        "Unexpected model or layer",
    )
    groups = frame.groupby(["model", "layer"])
    results = {}
    for layer in spec["source_layers"]:
        values = {}
        for model in spec["models"]:
            sample = groups.get_group((model, layer)).set_index("replicate", verify_integrity=True)
            require(
                set(sample.index) == set(range(-1, n))
                and sample.loc[-1, "subspace"] == "behavioral"
                and (sample.loc[range(n), "subspace"] == "haar_random").all(),
                f"{model} layer {layer}: invalid Haar replicates",
            )
            observed = float(sample.loc[-1, "causal_access"])
            null = sample.loc[range(n), "causal_access"].to_numpy(np.float64)
            values[model] = observed, null
            results[f"{model}_layer_{layer}_behavioral_vs_haar"] = {
                "estimate": observed - float(null.mean()),
                "observed_causal_access": observed,
                "haar_mean": float(null.mean()),
                "unique_haar_subspaces": n,
                "empirical_one_sided_p": (1 + int((null >= observed).sum())) / (n + 1),
            }
        ref, ref_null = values["minitaur_8b"]
        for other in ("llama_base_8b", "response_shuffled_psych101_8b"):
            observed, null = values[other]
            delta = ref - observed
            sampled = (ref_null - null)[rng.integers(0, n, size=draws)]
            results[f"minitaur_minus_{other}_layer_{layer}"] = {
                "estimate": delta,
                "permutations": draws,
                "unique_matched_haar_differences": n,
                "one_sided_random_subspace_permutation_p": (1 + int((sampled >= delta).sum()))
                / (draws + 1),
            }
    return results


def recheck(tables=TABLES):
    config = yaml.safe_load((ROOT / "configs/original/main.yaml").read_text(encoding="utf-8"))
    report = {}
    for prefix, (model, layer) in MODELS.items():
        curve = pd.read_parquet(tables / f"{prefix}_shared_manifold.parquet")
        controls = pd.read_parquet(tables / f"{prefix}_shared_controls.parquet")
        selected, expanded, wide = readout(curve, controls, config, model, layer)
        primary = json.loads((tables / f"{prefix}_primary_statistics.json").read_text())
        if prefix == "8b":
            saved = pd.read_parquet(tables / "8b_retained_information.parquet")
            report["retained_rows"] = retained(expanded, wide, selected, saved)
        else:
            require(
                primary["model"] == model
                and primary["precision"] == "4bit_nf4"
                and primary["exact_bf16"] is False,
                "NF4 identity mismatch",
            )
        report[prefix] = {
            "selected_rank": selected,
            "from_model_summaries": endpoints(primary, config["statistics"]["alpha"]),
        }
    tests = jlens(pd.read_parquet(tables / "8b_jlens_access.parquet"), config)
    saved = json.loads((tables / "8b_jlens_statistics.json").read_text())["tests"]
    require(tests.keys() == saved.keys(), "J-Lens comparisons differ")
    for key, row in tests.items():
        require(row.keys() == saved[key].keys(), f"{key}: J-Lens fields differ")
        for field, value in row.items():
            compare(value, saved[key][field], f"{key}: {field}")
    report["jlens_tests"] = tests
    return report


if __name__ == "__main__":
    print(json.dumps(recheck(), indent=2, sort_keys=True))
