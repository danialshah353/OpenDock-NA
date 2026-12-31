# Benchmark inputs and evaluation

[Workflows](README.md) · [Figure 1B](../paper_data/README.md) · [Ranking and recovery](paired-ranking.md)

## Case identifiers

The key for the [manifest](../manifest.csv) is the combination of dataset, PDB ID and starting condition. Keep the row order and letter case of each input path. The row numbers below start at zero and exclude the header.

| Dataset | Crystal-derived rows | Randomized rows | Entries per condition |
| --- | --- | --- | ---: |
| 1 | 0–138 | 139–277 | 139 |
| 2 | 278–1076 | 1077–1875 | 799 |

The two datasets share 125 PDB IDs. Together they cover 813 distinct IDs. The Dataset 2 labels include 425 RNA, 360 DNA, 8 DNA–RNA hybrid and 6 RNA–protein entries per condition. Dataset 1 has no polymer classification in this manifest.

## Structure checks

Keep each ligand in its intended initial conformation. Check the PDBQT atom types, ligand torsions, partial charges and box coordinates. A receptor with all charges set to zero contributes no direct receptor–ligand electrostatic term to RL-high. The [receptor reader](../opendock/core/receptor.py) includes the last ATOM or HETATM record when it groups residues for clipping. Check the selected atoms before interpreting scores, particularly if the last record is a heavy atom near the site.

## Ligand preparation

Dataset 2 randomized starts used AutoDock Vina maps for 3DIL in a 20 Å cube centered on each target binding site. Randomization was repeated if scoring failed. Docking used each target’s own receptor. The preparation cube and the [search half-widths](search.md) are separate settings.

## Paired recovery

Use the [recount command](paired-ranking.md#recount-stored-rankings) with per-case RMSDs and ranked coordinate hashes. The public repository includes example structures, the identifier manifest and the six-method aggregate table. Per-case inputs must be supplied separately.

- **Table S1** compares OD-SASA and RL-high on identical pose sets with valid RMSDs.
- **Table S2** also requires a valid XDock result against the same reference.
- **Figure 1B** uses 800 entries per start, including two entries for 5LWJ. Its method key and denominator are documented in [reference data](../paper_data/README.md).
