# OpenDock-NA

**Small-molecule docking and pose ranking for RNA and DNA**

OpenDock-NA extends [OpenDock](https://doi.org/10.1093/bioinformatics/btae628) to nucleic acid receptors. Search a binding site or supply your own ligand poses. OpenDock-NA ranks the same coordinates with two scoring functions, so you can see which poses each score favors.

| Ranking | Scoring function |
| --- | --- |
| **OD-SASA** | Torsion-normalized Vina with a solvent-accessible surface area correction |
| **RL-high** | The full [RLDOCK](https://doi.org/10.1021/acs.jctc.0c00798)-derived score |

[Dock a ligand](docs/search.md) · [Rank saved poses](docs/paired-ranking.md) · [Evaluate recovery](docs/benchmark-checks.md) · [Cite OpenDock-NA](#citation)

## Quick start

Use Python 3.10 or later in a virtual environment. The example runs on CPU.

```sh
git clone --branch v0.1.4 https://github.com/danialshah353/OpenDock-NA.git
cd OpenDock-NA
python -m pip install .
python examples/paired_example.py --out outputs/paired-example
```

The [3GCA example](https://www.rcsb.org/structure/3GCA) checks both rankings using three ligand poses. Model 1 uses the supplied coordinates. Models 2 and 3 shift the ligand by 1 Å along the negative x and y axes, respectively.

| File in `outputs/paired-example/` | Expected result |
| --- | --- |
| `OD-SASA.pdb` | Models 1, 3, 2 in rank order |
| `RL-high.pdb` | Models 1, 2, 3 in rank order |
| `scores.csv` | Both scores, ranks and a coordinate checksum for each pose |
| `inputs.json` | Input checksums, binding-site center and receptor charge information |

Open either PDB alongside [the RNA receptor](examples/3gca/RNA.pdbqt) to inspect the poses. The first model is the highest-ranked pose. Choose a new output directory for each run.

## Choose a workflow

| Input | Command | Guide |
| --- | --- | --- |
| Receptor and ligand in PDBQT format | `opendock-na-search` | [Dock and compare both rankings](docs/search.md) |
| Prepared complex and a ligand-only PDB | `opendock-na-paired rank` | [Rank supplied poses](docs/paired-ranking.md) |
| Ranked RMSDs and coordinate hashes | `opendock-na-paired recount` | [Measure pose recovery](docs/paired-ranking.md#recount-stored-rankings) |
| Prepared complex and one scoring function | `opendock-na` | [Single-score docking](docs/search.md#single-score-docking) |

For the paired search, VinaSF guides Monte Carlo sampling with local Adam minimization. Each worker clusters its poses. RL-high guides selection of up to 20 representatives from the pooled candidates. OD-SASA and RL-high then rank these representatives independently.

## Reproduce the benchmark tables

The [benchmark data](paper_data/benchmark/) include per-complex RMSDs, ranked pose hashes and the 3TD1 case study. From the source directory, run the following command with Python 3.10 or later. It uses the standard library and requires no docking runs.

```sh
python paper_data/benchmark/reproduce.py --out outputs/tables
```

See [recovery.csv](paper_data/benchmark/recovery.csv) for Tables S1 and S2 and [3td1.csv](paper_data/benchmark/3td1.csv) for the measurements behind Table S3.

[Run the tests](docs/README.md#tests) · [Benchmark identifiers](manifest.csv) · [Figure 1B data](paper_data/README.md)

## Citation

Cite the version of OpenDock-NA used in your analysis. The [citation file](CITATION.cff) lists the release creators and the parent framework separately.

The original OpenDock package credits Qiuyue Hu, Zechen Wang and Liangzhen Zheng. Please also cite the methods relevant to your analysis.

- Hu et al. (2024). [OpenDock](https://doi.org/10.1093/bioinformatics/btae628). *Bioinformatics*.
- Sun et al. (2020). [RLDOCK](https://doi.org/10.1021/acs.jctc.0c00798). *Journal of Chemical Theory and Computation*.

## License

The [MIT License](LICENSE) covers the software, documentation and the project's contributions to the prepared examples and benchmark data. The original PDB structures remain available under CC0. See [data sources and reuse](DATA_NOTICE.md) and the [original OpenDock notice](LICENSE-upstream-MIT).
