# OpenDock-NA

OpenDock-NA extends the OpenDock framework to nucleic-acid–ligand docking. This release candidate contains receptor and ligand representations, Vina-based and RLDOCK-derived scores, Monte Carlo sampling, and restraint scoring code.

**Release candidate 0.1.0rc2.** Use `--scorer legacy-vina` for the previous CLI implementation. The default now matches the Vina scorer in the current benchmark. See [research workflows and data requirements](WORKFLOWS.md).

## Installation and example

Use Python 3.10 or later in a fresh virtual environment. The distribution is named opendock-na and retains the opendock import namespace.

~~~sh
python -m pip install .
python examples/smoke_test.py
~~~

The test loads the bundled, prepared 3GCA RNA and ligand from examples/3gca, reconstructs the ligand coordinates, and evaluates the included scorers on CPU. [RCSB PDB 3GCA](https://www.rcsb.org/structure/3GCA)

For a prepared PDBQT pair, supply both files and the binding-site center (in ångströms):

~~~sh
python examples/smoke_test.py --receptor receptor.pdbqt --ligand ligand.pdbqt --center 35 35 23
~~~

The example reports the Vina-based and full RLscore for the supplied pose. It does not perform a benchmark or pose search.

For a short local pose search after installation:

~~~sh
opendock-na --receptor examples/3gca/RNA.pdbqt --ligand examples/3gca/test.pdbqt --center 35 35 23 --size 20 20 20 --steps 2 --scorer vina --seed 0 --out outputs/3gca.pdbqt
~~~

The command uses the recovered Monte Carlo sampler with Adam local minimization and a fixed receptor. Set the docking-box center and dimensions in ångströms for your system. Use `--scorer rlscore` for the full RLscore. The output contains sampled poses ranked by the selected scoring function. The interface is an added example runner, and its defaults are for demonstration. See the historical scripts for the manuscript experiments.

## Source and research workflows

- **opendock/core** contains PDBQT parsing and pose representation.
- **opendock/scorer** contains Vina-based, RLDOCK-derived, and restraint scoring code.
- **opendock/sampler** contains pose search and local minimizers.
- **legacy_protocols** contains selected scripts for the benchmark and AlphaFold 3 case studies. See the [workflow notes](legacy_protocols/README.md) for their input and configuration requirements.
- **paper_data** contains historical tables from the previous release. These are not measurements from the rc2 benchmark.

## Attribution

For the parent framework, cite Hu et al. (2024), *Bioinformatics* 40, btae628. For the RLDOCK energy model, cite Sun et al. (2020), *Journal of Chemical Theory and Computation* 16, 7173–7183. [OpenDock](https://doi.org/10.1093/bioinformatics/btae628) · [RLDOCK](https://doi.org/10.1021/acs.jctc.0c00798)

The parent framework's MIT notice is in LICENSE-upstream-MIT. See the [release notes](RELEASE.md) for the extension's licensing and release checklist.
