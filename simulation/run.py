"""Command-line entry point for finite-population simulations."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from common.parameters import CPTParameters, GameParameters
from simulation.finite_population import cooperation_table, simulate_run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--population-size", type=int, default=100)
    parser.add_argument("--generations", type=int, default=200)
    parser.add_argument("--replicates", type=int, default=8)
    parser.add_argument("--strategy-mutation", type=float, default=0.0)
    parser.add_argument("--output", type=Path, default=Path("results/simulation/trajectories.csv"))
    args = parser.parse_args()

    game = GameParameters(
        population_size=args.population_size,
        strategy_mutation=args.strategy_mutation,
    )
    cpt = CPTParameters()
    conditions = []
    for frame in ("gain", "loss"):
        for rule in ("none", "far", "sar"):
            for initial in (0.05, 0.5, 0.95):
                conditions.append((frame, rule, initial))

    rows = []
    for condition_id, (frame, rule, initial) in enumerate(conditions):
        table = cooperation_table(game, cpt, frame, risk=0.5, cost=0.25)
        for replicate in range(args.replicates):
            trajectory = simulate_run(
                table,
                game,
                initial_cooperation=initial,
                initial_cpt_fraction=0.5,
                generations=args.generations,
                frame=frame,
                switch_rule=rule,
                seed=20261202 + condition_id * 1000 + replicate,
            )
            for row in trajectory:
                row["condition_id"] = condition_id
                row["replicate"] = replicate
            rows.extend(trajectory)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)
    print(f"Wrote {len(rows)} trajectory rows to {args.output}")


if __name__ == "__main__":
    main()

