"""Parameter objects for the collective-risk model."""

from dataclasses import dataclass


@dataclass(frozen=True)
class GameParameters:
    """Parameters that define the threshold public-goods game."""

    population_size: int = 1000
    group_size: int = 6
    threshold: int = 3
    endowment: float = 20.0
    selection_strength: float = 0.1
    strategy_mutation: float = 0.0
    cognitive_switching: float = 0.1

    def validate(self) -> None:
        if self.population_size < self.group_size:
            raise ValueError("population_size must be at least group_size")
        if not 1 <= self.threshold <= self.group_size:
            raise ValueError("threshold must lie between 1 and group_size")
        if self.endowment <= 0:
            raise ValueError("endowment must be positive")
        if self.selection_strength < 0:
            raise ValueError("selection_strength must be non-negative")
        if not 0 <= self.strategy_mutation <= 1:
            raise ValueError("strategy_mutation must lie in [0, 1]")
        if not 0 <= self.cognitive_switching <= 1:
            raise ValueError("cognitive_switching must lie in [0, 1]")


@dataclass(frozen=True)
class CPTParameters:
    """Pooled BFE2010 calibration used in the manuscript."""

    alpha: float = 0.941
    beta: float = 1.139
    theta_gain: float = 0.926
    gamma_gain: float = 0.377
    theta_loss: float = 0.991
    gamma_loss: float = 0.397
    loss_aversion: float = 1.0

    def validate(self) -> None:
        values = (
            self.alpha,
            self.beta,
            self.theta_gain,
            self.gamma_gain,
            self.theta_loss,
            self.gamma_loss,
            self.loss_aversion,
        )
        if any(value <= 0 for value in values):
            raise ValueError("CPT parameters must be positive")

