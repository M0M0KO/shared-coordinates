"""Redraw sensitivity panels and training controls from released aggregates."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[2] / "data" / "aggregates"
LABELS = ["Trained", "Base", "Shuffled"]
COLORS = ["#ac3f35", "#235797", "#58636f"]


def inputs():
    raw = pd.read_parquet(DATA / "8b_jlens_access.parquet")
    models = ["minitaur_8b", "llama_base_8b", "response_shuffled_psych101_8b"]
    layers = [8, 16, 24]
    if len(raw) != 9009 or set(raw.dimension) != {128} or not np.isfinite(raw.causal_access).all():
        raise ValueError("Expected 9,009 finite rank-128 measurements")
    obs = raw[raw.subspace == "behavioral"].pivot(index="layer", columns="model", values="causal_access")
    obs = obs.loc[layers, models].copy()
    obs.columns = LABELS
    if obs.isna().any().any():
        raise ValueError("Incomplete behavioral grid")
    null = raw[raw.subspace == "haar_random"]
    counts = null.groupby(["model", "layer"]).replicate.nunique()
    if len(counts) != 9 or not counts.eq(1000).all():
        raise ValueError("Expected 1,000 distinct random bases per model and layer")
    dist = [null.loc[(null.model == m) & (null.layer == 24), "causal_access"].to_numpy()
            for m in models]
    controls = pd.read_parquet(DATA / "8b_shared_controls.parquet")
    keys = ["shared_behavioral", "shared_reproduced_intact", "shared_response_shuffled"]
    selected = controls[controls.control.isin(keys) & (controls.dimension == 128)]
    grid = selected.pivot(index=["fold", "task"], columns="control", values="validation_nll")[keys]
    if (grid.shape != (80, 3) or grid.index.get_level_values("fold").nunique() != 5
            or grid.index.get_level_values("task").nunique() != 16 or not np.isfinite(grid.values).all()):
        raise ValueError("Expected five complete folds with sixteen tasks per training condition")
    folds = grid.groupby(level="fold").mean()
    folds.columns = ["Trained", "Reproduced intact", "Shuffled"]
    return obs, dist, folds


def render(out):
    obs, dist, folds = inputs()
    out.mkdir(parents=True, exist_ok=False)
    obs["Trained minus base"] = obs.Trained - obs.Base
    obs["Trained minus shuffled"] = obs.Trained - obs.Shuffled
    obs.to_csv(out / "Figure_4_access.csv")
    folds.to_csv(out / "Figure_S2b_fold_means.csv")
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    b, c, d, e = axes.flat
    for k, label in enumerate(LABELS):
        b.plot(obs.index, obs[label], "o-", color=COLORS[k], label=label)
        c.scatter(np.full(1000, k), dist[k], s=6, color="#697e94", alpha=.09)
        c.scatter(k, obs.loc[24, label], color=COLORS[k], zorder=3)
    b.legend(frameon=False)
    b.set(title="b   Downstream access", ylabel="Normalized accessibility")
    b.axhline(1, color="grey", ls=":")
    c.set(title="c   Layer 24 vs 1,000 random bases", xticks=range(3), xticklabels=LABELS)
    for ax, col, letter in [(d, "Trained minus base", "d"), (e, "Trained minus shuffled", "e")]:
        ax.plot(obs.index, obs[col], "o-", color=COLORS[0])
        ax.set_title(letter + "   " + col)
        ax.axhline(0, color="grey", ls=":")
    for ax in (b, d, e):
        ax.set(xticks=obs.index, xlabel="Source layer")
    fig.savefig(out / "Figure_4b-e.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    for j, name in enumerate(folds):
        ax.scatter(j + np.linspace(-.08, .08, 5), folds[name], color=COLORS[j])
        ax.hlines(folds[name].mean(), j-.2, j+.2, color=COLORS[j])
    ax.set(xticks=range(3), xticklabels=folds.columns, ylabel="Validation NLL",
           title="S2b   Rank 128 · equal weight per task")
    fig.savefig(out / "Figure_S2b.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="New output directory")
    render(parser.parse_args().out)
