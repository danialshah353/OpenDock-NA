# OpenDock-NA user guide

Install the package from the [repository root](../README.md#quick-start). Keep the source directory for the examples and tests.

1. [Search a binding site](search.md) with a rigid receptor and a prepared ligand. Record the starting conformation, search limits, seed and sampling budget.
2. [Rank supplied poses](paired-ranking.md) with OD-SASA and RL-high. Each input model maps to one row in `scores.csv`.
3. [Evaluate pose recovery](benchmark-checks.md) using reference structures and the ranked ligand RMSDs.

## Tests

From the repository root, run the regression suite and the small CPU example.

```sh
python -m unittest discover -s tests -v
python examples/paired_example.py --out outputs/check-3gca
```

The example verifies both model orders and checks that ranking preserves ligand coordinates. The tests cover receptor and ligand parsing, rotations, restraint gradients, sampling budgets, clustering, ranking and recovery calculations.

The reference test environment uses Python 3.12.3, PyTorch 2.7.0, NumPy 1.26.4, pandas 2.2.2, SciPy 1.15.1 and scikit-learn 1.6.1. See [pyproject.toml](../pyproject.toml) for minimum versions.

## Optional software

The three command-line tools use the bundled scoring functions. The optional zPoseRanker adapter requires the external preparation and inference scripts. Set `DTI_NPY_SCRIPT` and `DTI_SCR_SCRIPT` to their paths. Use `DTI_PY_BIN` to specify a separate Python interpreter if required. The genetic algorithm’s `plot_fitness()` helper uses Matplotlib.
