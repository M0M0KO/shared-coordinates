"""Replot archived validation curves with the original dimension summary."""
import argparse
import importlib.util
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from recheck_tables import ROOT, TABLES, recheck


def render(output):
    checks = recheck()
    spec = importlib.util.spec_from_file_location(
        "original_plots", ROOT / "scripts/original/12_make_results.py"
    )
    plots = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plots)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), constrained_layout=True)
    fig.suptitle("Validation curves • selected ranks from the one-SE rule")
    for ax, key, title in zip(axes, ("8b", "70b_base", "70b_centaur"),
                              ("Minitaur 8B", "Base 70B · NF4", "Centaur 70B · NF4")):
        frame = pd.read_parquet(TABLES / f"{key}_shared_manifold.parquet")
        summary = plots._best_dimension_summary(frame)
        rank = checks[key]["selected_rank"]
        if rank not in set(summary.dimension):
            raise ValueError(f"Selected rank missing: {key}")
        ax.plot(summary.dimension, summary["mean"], "o-", color="#246880", ms=4)
        ax.axvline(rank, ls="--", color="#a14922", label=f"Rank {rank}")
        ax.set_xscale("log", base=2)
        ax.set_xticks(summary.dimension, summary.dimension.astype(str), rotation=55)
        ax.set(title=title, xlabel="Dimension")
        ax.legend(frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Mean validation NLL")
    with output.open("xb") as stream:
        fig.savefig(stream, format="svg")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    render(parser.parse_args().output)
