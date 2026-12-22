# Historical benchmark and restraint scripts

The benchmark scripts retain case-specific substitutions and sampling settings. The reranking scripts read intermediate pose lists and prepared receptor and ligand files.

The af3 folder includes experimental restraint and weight variants. Confirm the executed script and settings against the corresponding archived output before assigning any variant to a manuscript result.

Paths that originally pointed to a lab-specific directory now use local_inputs placeholders. Supply the matching input files and configuration for each historical run. The 3GCA smoke test uses its own bundled inputs.
