# Reproduce Tables S1–S3

Download the [source archive](https://github.com/danialshah353/OpenDock-NA/archive/refs/tags/v0.1.4.zip) and extract it. Run this command from the extracted directory with Python 3.10 or later. No packages, GPU or docking run are required.

```sh
python paper_data/benchmark/reproduce.py --out outputs/tables
```

Choose a new output directory. The script verifies the file checksums, recounts recovery in the saved pose order and compares the results with the distributed tables.

| Question | File |
| --- | --- |
| How often does each method recover the reference pose? | [Tables S1 and S2](recovery.csv) |
| How large are the paired differences in S1? | [95% bootstrap intervals](intervals.csv) |
| How many randomized Dataset 2 cases did each method recover by polymer type? | [S2 top-10 counts](s2_subgroups.csv) |
| What are the first-ranked RMSDs for geneticin in 3TD1? | [Table S3](table_s3.csv) |

## Input data

- [records.csv.gz](records.csv.gz) contains 5,628 rows. Each row identifies a dataset, starting condition, PDB identifier and method. `Crystal` means reference-derived and includes NMR structures. `Random` means randomized. Each row gives the output status, RMSD report status, total model count, up to ten ordered heavy-atom RMSDs in ångströms and a reference checksum. Missing or invalid measurements retain their status. A missing output is distinct from an observed miss.
- [models.csv.gz](models.csv.gz) gives the one-based rank and coordinate hash of each retained OpenDock-NA pose in both rankings. Its 45,840 rows describe 22,920 poses ranked twice. Coordinate hashes check whether both rankings contain the same poses. They cannot reconstruct the coordinates.
- [3td1.csv](3td1.csv) gives eight method and starting-condition combinations for [3TD1](https://www.rcsb.org/structure/3TD1). The first value of each RMSD list supplies Table S3. The reference and pose hashes identify the source files. OD-Vina and XDock used separate searches.
- [manifest.csv](../../manifest.csv) supplies the polymer labels for the S2 subgroup counts. [SHA256SUMS](SHA256SUMS) lists the data checksums. For plain CSV files, the script normalizes line endings to LF before hashing.

## Interpretation

A hit requires at least one ligand RMSD below 2 Å within the first 1, 5 or 10 available poses. Table S1 requires the same pose set and valid measurements for both rankings. Table S2 also requires a valid XDock result against the same reference. The output `eligibility.csv` records inclusion for every case. The output `counts.csv` gives cumulative counts before matching.

The [paired analysis](../../opendock/paired_recovery.py) reports differences in percentage points for OD-SASA minus RL-high. In Dataset 2, each start for 336D has one pose above 2 Å. Its second scoring function is uncertain. The stored label is retained because neither single-pose list can change rank or meet the recovery criterion.

These files support recounting the reported outcomes from saved measurements. The [six-method comparison in Figure 1B](../README.md) uses a separate denominator. See [data sources and reuse](../../DATA_NOTICE.md) for licensing.
