# Search and paired ranking

Use `opendock-na-search` for docking with paired ranking. To score coordinates you already have, see [Rank saved poses](paired-ranking.md).

## One prepared complex

Run from the repository root after [installation](../README.md#quick-start). This example starts a full search on 3GCA. For a short installation check, use the three-pose quick start.

~~~sh
opendock-na-search --receptor examples/3gca/RNA.pdbqt --ligand examples/3gca/test.pdbqt --center 35 35 23 --size 20 20 20 --start reference --multiplier 16 --seed 0 --processes 1 --out outputs/search
~~~

Use a receptor and a ligand in PDBQT format with a common coordinate frame. The centre and **half-widths** are in Å. The example uses `--size 20 20 20`, which gives a 40 Å cube. For a 20 Å cube, specify `--size 10 10 10`. Choose the centre, half-widths, prepared start, multiplier and seed for your system.

Supply one ligand with a single `ROOT` and `ENDROOT` block and a valid PDBQT torsion tree. The `--start` option selects the sampling budget. For `--start randomized`, supply a ligand that has already been randomized. Details of [benchmark preparation](benchmark-checks.md) are separate from the search settings.

## Sampling and selection

| Prepared start | Multiplier choices | Maximum steps per trajectory | Maximum poses per worker |
| --- | --- | ---: | ---: |
| reference | 16 or 24 | 30 | 100 |
| randomized | 24 or 32 | 40 | 50 |

For H ligand heavy atoms, multiplier M and step cap L, each of the 24 logical workers requests ceil(100 × H × M / (24 × L)) trajectories. Inputs must specify a multiplier. These are documented protocol options. The actual number of steps can be smaller when a trajectory stops early. Changing the number of concurrent processes from 1 to 24 preserves the budget. Group seeds are the base seed plus the zero-based worker index. Pooling follows worker order.

1. Monte Carlo sampling uses VinaSF and local Adam minimization. The sampler requests five Adam updates per local minimization, with a learning rate of 0.1 and weight decay of 0.01.
2. Each worker clusters accepted poses by the sampling score. RL-high scores the representatives before pooling. A second pass selects up to 20 pooled poses by RL-high.
3. Both passes use the OpenDock clustering distance with cutoff 1. The function reshapes coordinates into three rows and averages column distances. Selection retains the first representative above score zero and then stops. Selection also ends when the candidate list is empty or the cap is reached.
4. OD-SASA and RL-high rank identical selected coordinates independently. Recovery uses a separate criterion of ligand heavy-atom RMSD below 2 Å relative to a reference structure.

## Outputs

Look for `complete.json` after the run finishes. The run directory contains `search.json` with hashes, budgets and seeds, `groups/` with per-worker logs and trajectory summaries, `selected.json` with the unrounded selections, `poses.pdb`, `scores.csv`, `OD-SASA.pdb` and `RL-high.pdb`. Scores use the coordinates before export. PDB coordinates are rounded to three decimal places. Coordinate checksums refer to the exported fields. Review the worker logs for early termination or minimizer messages.

## Single-score docking

Use `opendock-na` to apply one score during sampling, minimization and ranking. Specify the search half-widths in Å and an unused output file.

```sh
opendock-na --receptor examples/3gca/RNA.pdbqt --ligand examples/3gca/test.pdbqt --center 35 35 23 --size 20 20 20 --steps 40 --seed 0 --scorer vina --out outputs/3gca-vina.pdb
```

| `--scorer` | Method | Implementation |
| --- | --- | --- |
| `vina` (default) | Intermolecular and intramolecular Vina terms | [VinaSF](../opendock/scorer/vina.py) |
| `rlscore` | Full RLDOCK-derived score | [RLdockSF.scoring](../opendock/scorer/RLdock_score.py) |
| `legacy-vina` | Vina with torsion normalization | [Normalized Vina](../opendock/scorer/vina_origin_type.py) |

The command reports accepted moves. If none are accepted, the output contains only the starting pose. For a quick score check on the starting coordinates, run `python examples/smoke_test.py`.
