# Research workflows

The [README](README.md) describes the self-contained 3GCA example. The research workflows below require separate prepared data. Work in a clean copy for each run. Keep the original evidence separate.

## Vina redocking

Use the Linux source tree. The cluster used Python 3.8.13, CPU execution of PyTorch 2.4.1+cu121 and NumPy 1.23.5. See requirements-cluster.txt for the main dependencies. This differs from the installable CLI (Python 3.10+). Install Open Babel with its Python bindings and the obrms executable beside the Python interpreter.

Extract Benchmark_inputs.zip in the repository root. Its SHA-256 is ca7a1192e3e41265b0b13731c0224e50d510f0ddc71405d5cbaace390c9876e9. The manifest indexes 139 and 799 entries with two start types. Each relative source directory contains vina.config, the receptor PDBQT, ligand PDB and ligand PDBQT named after the directory, and ligand_random.pdbqt.

~~~sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python dock.py 0 pilot
python dock.py 0 full
~~~

Pilot uses one start. For the full benchmark run each zero-based index 0 through 1875 once with the full option on allocated compute resources. Seeds depend on dataset, PDB ID and start index. The nominal budget is 100 steps per heavy atom multiplied by 8 for crystal starts or 16 for randomized starts. The driver rounds up to groups of 24 searches of 30 steps. It pools accepted finite poses, applies score-ordered 1 Å clustering and retains at most 20 modes. Both start types use VinaSF without RLscore reranking.

Keep all failures. The retries apply only to the supplied manifest. Index 222 bypasses unused ligand polarization setup and index 325 skips an Adam update if the gradient is missing. Use the retry commands only for the corresponding failed records. For nonfinite RMSDs, evaluate_graph.py uses reference connectivity with exported pose coordinates after atom-order checks. check_two_saved.py checks indices 222 (repair) and 1838 (original). Review errors and agreement with previously finite values before accepting replacements.

~~~sh
python retry_docking.py 222 full
python retry_docking.py 325 full
python evaluate_graph.py
python check_two_saved.py
python compare.py --snapshot
python compare.py
~~~

Comparison requires the archived Benchmark_entries.csv alongside manifest.csv. Review Fresh_entries.csv and Fresh_vs_draft.csv for unresolved records. Failed entries remain in the denominator. Pending entries preclude final reporting. A hit requires RMSD strictly below 2 Å at rank 1 or anywhere in ranks 1–10. XDock uses archived rankings.

## Archived rankings

With Benchmark_entries.csv, Benchmark_summary.csv and Types.csv present, run `python benchmark.py` to regenerate Recovery.csv and Examples.csv. RL-low and RL-high identify archived outputs. These labels alone cannot establish which scorer guided sampling.

## Paired AF3 examples

The separate inputs directory must include Restraint_atoms.csv and prepared 4K1K and 3TD1 structures and config.json files. Adjust the partition in submit.sh and run `bash fresh.sh` from the root on Slurm. Run `python analyze.py` in the new repeat directory after all 12 tasks finish. Each uses 24 workers. Alternatively analyze the saved results directory in a clean copy with the corresponding inputs.

Both cases compare Vina alone with equal weights on Vina and the positional penalty for three matched seeds. The protocol uses prealigned coordinates, atom-name mapping and strict confidence cutoffs. It does not regenerate AF3 predictions or the historical nine-weight series. To render the archived benchmark and paired figure from Recovery.csv and Comparison.csv use Python 3.10+, Pillow and Arial or Liberation Sans, then run `python plot.py --force`. This figure does not represent the fresh benchmark.
