# Data sources and reuse

The OpenDock-NA contributors make their contributions to the prepared examples, benchmark measurements and compilations available under the [MIT License](LICENSE). For purposes of that license, the term “Software” includes these contributions to `examples/3gca/`, `manifest.csv` and `paper_data/`. Include the copyright and permission notices with copies or substantial portions of the licensed material.

The grant extends only to rights held by the contributors. It imposes no restrictions on public-domain facts or CC0 structure data. Third-party materials retain their original terms.

## 3GCA example

R. C. Spitale and J. E. Wedekind deposited [PDB entry 3GCA](https://doi.org/10.2210/pdb3GCA/pdb). The [wwPDB archive terms](https://www.rcsb.org/pages/policies) make the original structure data available under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). Please credit the depositors when using the structure.

The files in [examples/3gca](examples/3gca/) are prepared test inputs. The RNA and ligand PDBQT files retain the deposited heavy-atom coordinates and include hydrogens, charges and atom types. The three ligand models in translated.pdb illustrate changes in pose ranking using fixed translations.

## Benchmark files

[manifest.csv](manifest.csv) lists benchmark identifiers. The [data guide](paper_data/README.md) describes the source of the aggregate results and the series labels. [Tables S1–S3](paper_data/benchmark/) use project measurements, including results for comparison methods. The case study uses geneticin in [PDB entry 3TD1](https://doi.org/10.2210/pdb3TD1/pdb).

The license covers the contributors’ work on these data. It grants no rights to third-party software, publications or original benchmark collections. Please cite the source studies when using their results.
