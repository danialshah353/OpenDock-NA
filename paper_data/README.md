# Benchmark data

[Download the measurements and reproduce Tables S1–S3](benchmark/README.md). The [paired-ranking guide](../docs/paired-ranking.md) explains the comparisons. Figure 1B summarizes six methods on a separate population.

| File | Contents | Source |
| --- | --- | --- |
| [Dataset 2 recovery](dataset2_top10.csv) | Top-10 success (%) for six methods, with crystal-derived and randomized ligand inputs | Figures 3-3 and 3-6 |

[Figure 1B label key](dataset2_series_key.csv) · [Paired rankings](../docs/paired-ranking.md)

## Source

Qiuyue Hu. *A Scalable and Modular Framework for Biomacromolecular Ligand Docking and Its Application in Conformation Prediction*. Master’s thesis, University of Chinese Academy of Sciences, June 2026. The `Source figure` field refers to the figure numbers in this work.

## Method labels and population

- **Recovery.** The source plot uses a divisor of 800. Its list contains 799 distinct PDB IDs, with 5LWJ listed twice. The [manifest](../manifest.csv) includes 5LWJ once per starting condition in Dataset 2. Keep the reported percentages separate from rates recalculated on the 799 IDs.
- **Method labels.** The CSV preserves the original series names. Use the [label key](dataset2_series_key.csv) for OD-Vina and OD-SASA. OD-Vina comes from a separate search. OD-SASA identifies the final ranking. The [scoring guide](../docs/search.md) defines the commands in this package.
