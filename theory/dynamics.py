"""Deterministic selection responses and equilibrium branches."""

from __future__ import annotations

from dataclasses import asdict
from typing import Iterable

import numpy as np
from scipy.optimize import brentq

from common.parameters import CPTParameters, GameParameters
from common.prospect_theory import (
    Frame,
    eut_utility_difference,
    utility_difference,
)


def pairwise_response(
    cooperation: float,
    delta_utility: float,
    selection_strength: float,
) -> float:
    """Return the pairwise-comparison response used by the theory.

    This is the exact two-strategy response for a focal population with
    cooperation fraction ``cooperation``. It preserves the finite-population
    comparison rule used in the manuscript rather than replacing it with a
    weak-selection expansion.
    """

    x = float(np.clip(cooperation, 1e-12, 1.0 - 1e-12))
    value = selection_strength * delta_utility
    if value >= 0:
        decay = np.exp(-value)
        numerator = 1.0 - decay
        denominator = x + (1.0 - x) * decay
    else:
        growth = np.exp(value)
        numerator = growth - 1.0
        denominator = 1.0 - x + x * growth
    return numerator / denominator


def selection_drift(
    cooperation: float,
    risk: float,
    cost: float,
    frame: str,
    game: GameParameters,
    cpt: CPTParameters,
) -> float:
    """Return the deterministic drift at a cooperation fraction."""

    if frame == "eut":
        delta = eut_utility_difference(cooperation, risk, cost, game)
    elif frame in {"gain", "loss"}:
        delta = utility_difference(cooperation, risk, cost, frame, game, cpt)
    else:
        raise ValueError("frame must be 'eut', 'gain', or 'loss'")
    x = float(np.clip(cooperation, 0.0, 1.0))
    return x * (1.0 - x) * pairwise_response(
        x,
        delta,
        game.selection_strength,
    )


def equilibrium_roots(
    risk: float,
    cost: float,
    frame: str,
    game: GameParameters | None = None,
    cpt: CPTParameters | None = None,
    grid_size: int = 2001,
) -> list[dict[str, float | str]]:
    """Find interior equilibrium roots and classify their local stability."""

    game = game or GameParameters()
    cpt = cpt or CPTParameters()
    game.validate()
    cpt.validate()
    if grid_size < 3:
        raise ValueError("grid_size must be at least 3")

    grid = np.linspace(1e-8, 1.0 - 1e-8, grid_size)
    drift = np.array(
        [selection_drift(x, risk, cost, frame, game, cpt) for x in grid]
    )
    roots: list[float] = []
    for left, right, f_left, f_right in zip(
        grid[:-1], grid[1:], drift[:-1], drift[1:]
    ):
        if f_left == 0.0:
            roots.append(float(left))
        elif f_left * f_right < 0:
            roots.append(
                float(
                    brentq(
                        lambda x: selection_drift(x, risk, cost, frame, game, cpt),
                        left,
                        right,
                    )
                )
            )
    if abs(drift[-1]) < 1e-12:
        roots.append(float(grid[-1]))

    unique_roots = []
    for root in roots:
        if not unique_roots or abs(root - unique_roots[-1]) > 1e-6:
            unique_roots.append(root)

    output = []
    for root in unique_roots:
        step = min(1e-5, root / 2.0, (1.0 - root) / 2.0)
        derivative = (
            selection_drift(root + step, risk, cost, frame, game, cpt)
            - selection_drift(root - step, risk, cost, frame, game, cpt)
        ) / (2.0 * step)
        output.append(
            {
                "risk": risk,
                "cost": cost,
                "frame": frame,
                "cooperation": root,
                "drift_derivative": derivative,
                "stability": "stable" if derivative < 0 else "unstable",
            }
        )
    return output


def equilibrium_table(
    risks: Iterable[float],
    costs: Iterable[float],
    frames: Iterable[str],
    game: GameParameters | None = None,
    cpt: CPTParameters | None = None,
    grid_size: int = 1001,
) -> list[dict[str, float | str]]:
    """Build a flat table of equilibrium roots for plotting or export."""

    rows = []
    for frame in frames:
        for risk in risks:
            for cost in costs:
                rows.extend(
                    equilibrium_roots(
                        float(risk),
                        float(cost),
                        frame,
                        game=game,
                        cpt=cpt,
                        grid_size=grid_size,
                    )
                )
    return rows

