"""Command-line entry point for deterministic equilibrium calculations."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from common.parameters import CPTParameters, GameParameters
from theory.dynamics import equilibrium_roots


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/figure2/equilibria.csv"))
    parser.add_argument("--risk-points", type=int, default=21)
    parser.add_argument("--grid-size", type=int, default=1001)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    game = GameParameters()
    cpt = CPTParameters()
    denominator = max(args.risk_points - 1, 1)
    risks = [float(value / denominator) for value in range(args.risk_points)]
    costs = [risk / 2.0 for risk in risks]
    rows = []
    for risk, cost in zip(risks, costs):
        for frame in ("eut", "gain", "loss"):
            rows.extend(
                equilibrium_roots(
                    risk,
                    cost,
                    frame,
                    game=game,
                    cpt=cpt,
                    grid_size=args.grid_size,
                )
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)
    print(f"Wrote {len(rows)} equilibrium rows to {args.output}")


if __name__ == "__main__":
    main()

