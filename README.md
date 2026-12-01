# Complementary roles of prospect-theoretic and rational decision-making

This repository contains a compact, readable implementation of the model used in the paper. The code is organised around the distinction between deterministic theory and individual-based simulation.

## Layout

- `common/` contains the threshold public-goods game, the CPT calibration, and utility calculations shared by both layers.
- `theory/` computes deterministic selection responses and equilibrium branches.
- `simulation/` runs finite-population Fermi updates with optional strategy mutation and cognitive-type switching.
- `results/` is the default destination for generated tables.
- `figures/` is the default destination for generated plots.

The repository contains the current reproducibility core. Historical audit scripts, server launchers, cache files, and intermediate manuscript files remain in the working archive and are not part of the public package.

## Installation

```bash
python -m venv .venv
python -m pip install -r requirements.txt
```

## Reproduce a theory table

```bash
python -m theory.run --output results/theory/equilibria.csv
```

The default calculation scans (c=r/2) for EUT, gain-frame CPT, and loss-frame CPT. Use `--risk-points` and `--grid-size` to make a faster smoke test or a denser scan.

## Run finite-population simulations

```bash
python -m simulation.run \
  --population-size 100 \
  --generations 200 \
  --replicates 8 \
  --strategy-mutation 0.01 \
  --output results/simulation/trajectories.csv
```

The simulation records cooperation and the fraction of CPT individuals after every generation. The default conditions include gain and loss frames, several initial cooperation levels, and fixed, FAR, and SAR cognitive-type rules.

## Plot generated results

```bash
python -m theory.plot results/theory/equilibria.csv --output figures/theory/equilibria.png
python -m simulation.plot results/simulation/trajectories.csv --output figures/simulation/trajectories.png
```

The numerical conventions are explicit in `common/parameters.py`. In particular, the BFE2010 probability-weighting function is used for CPT, while EUT uses objective probabilities. The loss-aversion scale is set to one for the single-domain lotteries used in this model.

