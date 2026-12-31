# Comparing scores on the same ligand poses

Install from the source root with `python -m pip install .`. All commands below run on CPU. Choose an unused output directory.

## Rank saved poses

~~~sh
opendock-na-paired rank --receptor examples/3gca/RNA.pdbqt --ligand examples/3gca/test.pdbqt --center 35 35 23 --poses examples/3gca/translated.pdb --out outputs/3gca
~~~

`--receptor` is a fixed PDBQT receptor. `--ligand` is the prepared ligand PDBQT. `--center` gives x, y and z in Å in the same coordinate frame. By default the command scores the supplied ligand. For `--poses FILE`, supply ligand heavy atoms only. Separate models with `MODEL` and `ENDMDL`. Use fixed-column `ATOM` or `HETATM` records with finite coordinates and no alternate locations. Preserve the heavy-atom names and order from the prepared ligand and use the same receptor coordinate frame for all models.

The program keeps entire residues that have an atom within 20 Å of the site center, including the final atom record. `inputs.json` records checksums and charge information. Zero receptor charges give zero direct receptor–ligand electrostatics in RL-high. Preserve the original charges when checking a stored calculation.

`OD-SASA.pdb` and `RL-high.pdb` contain the same ligand models. Each score is sorted in ascending order, preserving input order for ties. `scores.csv` maps input numbers and coordinate hashes to both rankings. OD-SASA uses the sum of inter- and intramolecular Vina terms divided by 1 + 0.05846 × (active torsions + 0.5 × inactive torsions), plus 0.002 times the low-resolution surface term. RL-high uses the full RLDOCK-derived evaluator.

## Recount stored rankings

The [benchmark directory](../paper_data/benchmark/) includes both inputs. See [field definitions](../opendock/paired_recovery.py). The command accepts plain or gzip-compressed CSVs. `--records` supplies ordered heavy-atom RMSDs, model counts, status, reference digest and method for each dataset, PDB ID and start. `--models` supplies the coordinate digest at each rank for both OpenDock lists.

~~~sh
opendock-na-paired recount --records paper_data/benchmark/records.csv.gz --models paper_data/benchmark/models.csv.gz --out outputs/recount
~~~

Use the original order for Tables S1 and S2. The recount checks pose multisets and references, counts strict RMSD < 2 Å hits among the first 1, 5 and 10 available models and computes percentiles of the paired empirical bootstrap distribution. S1 includes valid OpenDock pairs. S2 additionally requires valid XDock RMSDs for the same reference. Inspect `eligibility.csv` before reading `recovery.csv` or `intervals.csv`. `counts.csv` provides hit counts for the prefixes through rank ten.

For the [six-method comparison](../paper_data/README.md), use the figure labels in the [method key](../paper_data/dataset2_series_key.csv). The [benchmark guide](benchmark-checks.md) explains the denominators.

The recount command also accepts `Vina+S` as an input alias for OD-SASA. Supply each record once. Rescoring rounded PDB coordinates may change the rank order. Use the saved ranks when recounting results.
