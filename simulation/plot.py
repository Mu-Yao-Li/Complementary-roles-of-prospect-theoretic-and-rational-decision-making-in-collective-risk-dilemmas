"""Plot mean finite-population trajectories with replicate standard deviations."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, default=Path("figures/simulation/trajectories.png"))
    args = parser.parse_args()

    data = pd.read_csv(args.input)
    summary = (
        data.groupby(["frame", "switch_rule", "initial_cooperation", "generation"])
        .agg(mean=("cooperation", "mean"), sd=("cooperation", "std"))
        .reset_index()
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharex=True, sharey=True)
    for row_index, frame in enumerate(("gain", "loss")):
        for column_index, rule in enumerate(("none", "far", "sar")):
            axis = axes[row_index, column_index]
            subset = summary[
                (summary["frame"] == frame) & (summary["switch_rule"] == rule)
            ]
            for initial, colour in zip((0.05, 0.5, 0.95), ("#4472C4", "#ED7D31", "#70AD47")):
                curve = subset[subset["initial_cooperation"] == initial]
                axis.plot(curve["generation"], curve["mean"], color=colour, label=f"x0={initial:g}")
                axis.fill_between(
                    curve["generation"],
                    curve["mean"] - curve["sd"].fillna(0),
                    curve["mean"] + curve["sd"].fillna(0),
                    color=colour,
                    alpha=0.15,
                )
            axis.set_title(f"{frame}, {rule}")
            axis.set_ylim(0, 1)
    axes[0, 0].legend(frameon=False, fontsize=8)
    axes[1, 1].set_xlabel("generation")
    axes[0, 0].set_ylabel("cooperation")
    axes[1, 0].set_ylabel("cooperation")
    fig.tight_layout()
    fig.savefig(args.output, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()

