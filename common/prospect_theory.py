"""Outcome and utility functions shared by theory and simulation."""

from __future__ import annotations

from typing import Literal, Tuple

import numpy as np
from scipy.special import expit
from scipy.stats import binom

from .parameters import CPTParameters, GameParameters

Frame = Literal["gain", "loss"]


def probability_weight(
    probability: float | np.ndarray,
    theta: float,
    gamma: float,
) -> float | np.ndarray:
    """Return the two-parameter BFE2010 probability weight."""

    p = np.clip(np.asarray(probability, dtype=float), 0.0, 1.0)
    numerator = theta * p**gamma
    denominator = numerator + (1.0 - p) ** gamma
    weighted = np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator),
        where=denominator != 0,
    )
    if np.ndim(probability) == 0:
        return float(weighted)
    return weighted


def failure_probabilities(
    cooperation: float,
    game: GameParameters,
) -> Tuple[float, float]:
    """Return failure probabilities for a cooperator and a defector.

    The focal individual is excluded from the binomial sample. A cooperator
    fails when fewer than ``threshold - 1`` of the other group members
    cooperate. A defector fails when fewer than ``threshold`` cooperate.
    """

    x = float(np.clip(cooperation, 0.0, 1.0))
    others = game.group_size - 1
    cooperator_cutoff = game.threshold - 2
    defector_cutoff = game.threshold - 1
    cooperator_failure = 0.0 if cooperator_cutoff < 0 else float(
        binom.cdf(cooperator_cutoff, others, x)
    )
    defector_failure = 0.0 if defector_cutoff < 0 else float(
        binom.cdf(defector_cutoff, others, x)
    )
    return cooperator_failure, defector_failure


def utility_difference(
    cooperation: float,
    risk: float,
    cost: float,
    frame: Frame,
    game: GameParameters,
    cpt: CPTParameters,
) -> float:
    """Return the perceived utility of cooperation minus defection."""

    if not 0 <= risk <= 1 or not 0 <= cost <= 1:
        raise ValueError("risk and cost must lie in [0, 1]")

    failure_c, failure_d = failure_probabilities(cooperation, game)
    b = game.endowment

    if frame == "gain":
        success_c = b * (1.0 - cost)
        success_d = b
        weight_c = probability_weight(
            1.0 - risk * failure_c, cpt.theta_gain, cpt.gamma_gain
        )
        weight_d = probability_weight(
            1.0 - risk * failure_d, cpt.theta_gain, cpt.gamma_gain
        )
        return success_c**cpt.alpha * weight_c - success_d**cpt.alpha * weight_d

    loss_cost = (b * cost) ** cpt.beta
    loss_endowment = b**cpt.beta
    weight_c = probability_weight(risk * failure_c, cpt.theta_loss, cpt.gamma_loss)
    weight_d = probability_weight(risk * failure_d, cpt.theta_loss, cpt.gamma_loss)
    return cpt.loss_aversion * (
        -loss_cost * (1.0 - weight_c)
        + loss_endowment * (weight_d - weight_c)
    )


def eut_utility_difference(
    cooperation: float,
    risk: float,
    cost: float,
    game: GameParameters,
) -> float:
    """Return the expected-payoff difference under EUT."""

    failure_c, failure_d = failure_probabilities(cooperation, game)
    b = game.endowment
    return b * (
        (1.0 - cost) * (1.0 - risk * failure_c)
        - (1.0 - risk * failure_d)
    )


def fermi_probability(delta_utility: float, selection_strength: float) -> float:
    """Return the Fermi probability of choosing the cooperative option."""

    return float(expit(selection_strength * delta_utility))

