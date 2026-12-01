from common.parameters import CPTParameters, GameParameters
from common.prospect_theory import probability_weight, utility_difference
from simulation.finite_population import cooperation_table
from theory.dynamics import equilibrium_roots


def test_probability_weight_is_linear_at_unit_parameters():
    assert probability_weight(0.2, 1.0, 1.0) == 0.2
    assert probability_weight(0.8, 1.0, 1.0) == 0.8


def test_failure_probabilities_are_extreme_at_population_boundaries():
    from common.prospect_theory import failure_probabilities

    game = GameParameters()
    assert failure_probabilities(0.0, game) == (1.0, 1.0)
    assert failure_probabilities(1.0, game) == (0.0, 0.0)


def test_theory_returns_finite_equilibrium_rows():
    rows = equilibrium_roots(0.2, 0.1, "loss", grid_size=101)
    assert rows
    assert all(0.0 < row["cooperation"] < 1.0 for row in rows)


def test_simulation_table_has_valid_probabilities():
    game = GameParameters(population_size=30)
    table = cooperation_table(game, CPTParameters(), "gain", 0.2, 0.1)
    assert table.shape == (31, 2)
    assert ((table >= 0.0) & (table <= 1.0)).all()

