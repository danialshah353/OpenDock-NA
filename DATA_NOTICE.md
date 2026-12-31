# Data sources and reuse

The MIT software license covers the example scripts. Data files are outside its scope.

## 3GCA example

R. C. Spitale and J. E. Wedekind deposited [PDB entry 3GCA](https://doi.org/10.2210/pdb3GCA/pdb). The [wwPDB archive terms](https://www.rcsb.org/pages/policies) make the original structure data available under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). Please credit the depositors when using the structure.

The files in [examples/3gca](examples/3gca/) are prepared test inputs. The RNA and ligand PDBQT files retain the deposited heavy-atom coordinates and include hydrogens, charges and atom types. The three ligand models in translated.pdb illustrate changes in pose ranking using fixed translations.

## Benchmark files

[manifest.csv](manifest.csv) lists benchmark identifiers. The [reference data guide](paper_data/README.md) documents the source of the aggregate results and the mapping between series labels.

This release grants no additional license for the prepared example files or benchmark data. Existing rights in the underlying data are unchanged. For permission to reuse contributed material beyond those rights, contact the project maintainers through [GitHub](https://github.com/danialshah353/OpenDock-NA/issues).
