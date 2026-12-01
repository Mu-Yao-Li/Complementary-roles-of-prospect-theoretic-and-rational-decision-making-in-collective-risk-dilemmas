"""Finite-population Fermi updates with optional cognitive switching."""

from __future__ import annotations

from typing import Literal

import numpy as np
from scipy.special import expit
from scipy.stats import hypergeom

from common.parameters import CPTParameters, GameParameters

Frame = Literal["gain", "loss"]
SwitchRule = Literal["none", "far", "sar"]


def _failure_probabilities(
    population_size: int,
    cooperators: int,
    game: GameParameters,
) -> tuple[float, float]:
    """Return exact hypergeometric failure probabilities for one focal type."""

    sample_size = game.group_size - 1
    cooperator_pool = max(cooperators - 1, 0)
    defector_pool = cooperators
    cooperator_failure = float(
        hypergeom.cdf(game.threshold - 2, population_size - 1, cooperator_pool, sample_size)
    )
    defector_failure = float(
        hypergeom.cdf(game.threshold - 1, population_size - 1, defector_pool, sample_size)
    )
    return cooperator_failure, defector_failure


def _weight(probability: float, theta: float, gamma: float) -> float:
    probability = min(1.0, max(0.0, probability))
    numerator = theta * probability**gamma
    denominator = numerator + (1.0 - probability) ** gamma
    return numerator / denominator if denominator else 0.0


def _utility_difference_from_failure(
    failure_c: float,
    failure_d: float,
    risk: float,
    cost: float,
    frame: Frame,
    game: GameParameters,
    cpt: CPTParameters,
) -> float:
    b = game.endowment
    if frame == "gain":
        return (
            (b * (1.0 - cost)) ** cpt.alpha
            * _weight(1.0 - risk * failure_c, cpt.theta_gain, cpt.gamma_gain)
            - b**cpt.alpha
            * _weight(1.0 - risk * failure_d, cpt.theta_gain, cpt.gamma_gain)
        )
    return cpt.loss_aversion * (
        -(b * cost) ** cpt.beta
        * (1.0 - _weight(risk * failure_c, cpt.theta_loss, cpt.gamma_loss))
        + b**cpt.beta
        * (
            _weight(risk * failure_d, cpt.theta_loss, cpt.gamma_loss)
            - _weight(risk * failure_c, cpt.theta_loss, cpt.gamma_loss)
        )
    )


def cooperation_table(
    game: GameParameters,
    cpt: CPTParameters,
    frame: Frame,
    risk: float,
    cost: float,
) -> np.ndarray:
    """Return P(C) for EUT and CPT learners at every total K.

    Column zero is the EUT learner and column one is the CPT learner. The
    table is indexed by the current total number of cooperators K.
    """

    game.validate()
    table = np.zeros((game.population_size + 1, 2), dtype=float)
    table[-1, :] = 1.0
    for cooperators in range(1, game.population_size):
        failure_c, failure_d = _failure_probabilities(
            game.population_size,
            cooperators,
            game,
        )
        eut_delta = game.endowment * (
            (1.0 - cost) * (1.0 - risk * failure_c)
            - (1.0 - risk * failure_d)
        )
        cpt_delta = _utility_difference_from_failure(
            failure_c,
            failure_d,
            risk,
            cost,
            frame,
            game,
            cpt,
        )
        logit = np.log(cooperators / (game.population_size - cooperators))
        table[cooperators, 0] = expit(logit + game.selection_strength * eut_delta)
        table[cooperators, 1] = expit(logit + game.selection_strength * cpt_delta)
    return table


def _sample_category(counts: np.ndarray, rng: np.random.Generator) -> int:
    return int(rng.choice(4, p=counts / counts.sum()))


def _switch_target(success: bool, rule: SwitchRule) -> int | None:
    if rule == "none":
        return None
    if rule == "far":
        return int(success)
    if rule == "sar":
        return int(not success)
    raise ValueError("rule must be 'none', 'far', or 'sar'")


def simulate_run(
    table: np.ndarray,
    game: GameParameters,
    initial_cooperation: float,
    initial_cpt_fraction: float,
    generations: int,
    frame: Frame,
    switch_rule: SwitchRule = "none",
    seed: int = 0,
) -> list[dict[str, float | int | str]]:
    """Simulate one finite-population trajectory."""

    if not 0 <= initial_cooperation <= 1:
        raise ValueError("initial_cooperation must lie in [0, 1]")
    if not 0 <= initial_cpt_fraction <= 1:
        raise ValueError("initial_cpt_fraction must lie in [0, 1]")

    rng = np.random.default_rng(seed)
    cpt_count = int(round(initial_cpt_fraction * game.population_size))
    eut_count = game.population_size - cpt_count
    eut_cooperators = int(round(initial_cooperation * eut_count))
    cpt_cooperators = int(round(initial_cooperation * cpt_count))
    counts = np.array(
        [
            eut_count - eut_cooperators,
            eut_cooperators,
            cpt_count - cpt_cooperators,
            cpt_cooperators,
        ],
        dtype=int,
    )

    rows = []
    total_cooperators = eut_cooperators + cpt_cooperators
    rows.append(
        _record(0, frame, switch_rule, initial_cooperation, total_cooperators, counts, game)
    )

    for generation in range(1, generations + 1):
        for _ in range(game.population_size):
            old_category = _sample_category(counts, rng)
            learner_type, learner_strategy = divmod(old_category, 2)
            old_total = total_cooperators

            switch_type = (
                switch_rule != "none"
                and rng.random() < game.cognitive_switching
            )
            group: list[int] = []
            learner_index: int | None = None
            target_type: int | None = None
            if switch_type:
                group = [old_category]
                remaining = counts.copy()
                remaining[old_category] -= 1
                for _ in range(game.group_size - 1):
                    selected = _sample_category(remaining, rng)
                    remaining[selected] -= 1
                    group.append(selected)
                group_cooperators = sum(category % 2 for category in group)
                target_type = _switch_target(
                    group_cooperators >= game.threshold,
                    switch_rule,
                )
                learner_index = int(rng.integers(game.group_size))

            if rng.random() < game.strategy_mutation:
                new_strategy = 1 - learner_strategy
            else:
                probability = table[old_total, learner_type]
                new_strategy = int(rng.random() < probability)
            new_category = 2 * learner_type + new_strategy
            counts[old_category] -= 1
            counts[new_category] += 1
            total_cooperators += new_strategy - learner_strategy

            if not switch_type or learner_index is None or target_type is None:
                continue

            # The group is sampled before the strategy update. If the focal
            # individual is selected for type switching, use its updated
            # strategy. Other group members keep their sampled categories.
            learner_category = (
                new_category if learner_index == 0 else group[learner_index]
            )
            target_category = 2 * target_type + (learner_category % 2)
            counts[learner_category] -= 1
            counts[target_category] += 1

        rows.append(
            _record(
                generation,
                frame,
                switch_rule,
                initial_cooperation,
                total_cooperators,
                counts,
                game,
            )
        )
    return rows


def _record(
    generation: int,
    frame: Frame,
    switch_rule: SwitchRule,
    initial_cooperation: float,
    total_cooperators: int,
    counts: np.ndarray,
    game: GameParameters,
) -> dict[str, float | int | str]:
    return {
        "generation": generation,
        "frame": frame,
        "switch_rule": switch_rule,
        "initial_cooperation": initial_cooperation,
        "cooperation": total_cooperators / game.population_size,
        "cpt_fraction": (counts[2] + counts[3]) / game.population_size,
    }

