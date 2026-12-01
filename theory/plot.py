"""Plot deterministic equilibrium branches."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, default=Path("figures/figure2/equilibria.png"))
    args = parser.parse_args()

    data = pd.read_csv(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
    for axis, frame in zip(axes, ("eut", "gain", "loss")):
        subset = data[data["frame"] == frame]
        for stability, style in (("stable", "-"), ("unstable", "--")):
            branch = subset[subset["stability"] == stability]
            axis.scatter(
                branch["risk"],
                branch["cooperation"],
                s=8,
                label=stability if frame == "eut" else None,
                alpha=0.8,
                marker="o" if style == "-" else "x",
            )
        axis.set_title(frame.upper())
        axis.set_xlabel("risk r")
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
    axes[0].set_ylabel("cooperation")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(args.output, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()

