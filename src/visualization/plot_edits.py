"""Draw the four reported group estimates from the archived edit summaries."""
import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TABLE = Path(__file__).resolve().parents[1] / "source_data/analysis_tables/8b_causal_statistics.json"


def estimates(path=TABLE):
    data = json.loads(path.read_text(encoding="utf-8"))
    tests = data["tests"]
    if data["profile"] != "original" or data["permutation_replicates"] != 10000:
        raise ValueError("Unexpected profile or permutation count")
    rows = [tests[f"projection_ablation_strength_{x:.2f}"] for x in (.25, .5, 1)]
    rows.append(tests["coordinate_swap"])
    if len(tests) != 4 or rows[-1]["pairs"] != 16000:
        raise ValueError("Unexpected contrasts or donor pair count")
    for row, count in zip(rows, (268, 268, 268, 266)):
        if (row["participant_clusters"] != count or row["task_clusters"] != 16
                or not math.isfinite(row["estimate"])):
            raise ValueError("Unexpected cluster count or nonfinite estimate")
    return [row["estimate"] for row in rows]


def draw(output):
    values = estimates()
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5), layout="constrained")
    for ax, labels, heights, title, metric in [
        (axes[0], ["25%", "50%", "100%"], values[:3], "Attenuation", "Excess choice NLL"),
        (axes[1], ["Donor swap"], values[3:], "Replacement", "Donor log probability gain"),
    ]:
        bars = ax.bar(labels, heights, color="#176D74", width=0.54)
        ax.bar_label(bars, fmt="%.4f", padding=4)
        ax.margins(y=0.24, x=0.4)
        ax.set_ylabel(metric)
        ax.set_title(title, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
    fig.supxlabel("Group estimates relative to matched random edits", fontsize=10)
    with Path(output).open("xb") as stream:
        fig.savefig(stream, format="svg")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    draw(parser.parse_args().output)
