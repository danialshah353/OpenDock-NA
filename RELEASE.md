# Release candidate 0.1.0rc2

The CLI now selects opendock.scorer.vina.VinaSF for vina. The old CLI implementation remains available through legacy-vina. The RLDOCK-derived scorer remains available through rlscore. The CLI reports accepted moves. A fallback initial pose is not a successful search.

This candidate includes the 3GCA example, benchmark driver, relative-path manifest, analysis scripts and paired restraint protocol. Full datasets and evidence archives are separate. No final recovery rates are claimed for this release.

## Author checks before public release

1. Confirm the extension license and citation authors. The lab setup file declares GPL-3.0, and the parent repository uses MIT. The extension author list in CITATION.cff comes from the lab setup metadata. Add the approved license and update the authors and identifiers for the final version.
2. Confirm the benchmark configuration mapping and the 4K1K and 3TD1 run settings. Deposit the tagged source and approved test and reproducibility data in a persistent archive. The bundled 3GCA test pair and figure source tables support the example and reporting checks.
3. Tag the approved release and add the public repository and archive URLs to the manuscript. Add the versioned software citation once its DOI resolves.

## Historical 0.1.0rc1 preparation and tests

The release uses selected source files from the lab snapshot. Model weights, cluster logs, and scheduler scripts were excluded. Cluster paths in selected historical protocols were replaced with local input paths. The package omits two unused imports and defers the missing experimental vina_origin dependency to the optional RlscoreVinaSF class.

RlscoreVinaSF requires the original opendock.scorer.vina_origin implementation, which was absent from the retrieved tree. DeepRMSD and external rescoring wrappers have separate model or tool dependencies. The included example covers the core scoring path.

The 3GCA smoke test completed on Windows with Python 3.12 and CPU PyTorch 2.6.0, returning finite VinaScore (-6.922727) and RLscore (-33.006821) values. These are installation checks on the bundled coordinates. They are separate from the thesis benchmark measurements.

The new command-line example runner completed two Vina Monte Carlo steps with seed 0 and wrote two ranked ligand poses to PDBQT. It also completed one RLscore Monte Carlo step with seed 0 and wrote one ligand pose. Its demonstration settings are independent of the historical benchmark protocols.

Review the AF3 restraint implementation before claiming fully differentiable restraint optimization. The archived Alphafold3_DistanceConstraintSF constructs a new tensor from selected ligand coordinates, which detaches that contribution from PyTorch's gradient graph. The candidate preserves this behavior for reproducibility. The recovered example scripts also contain differing scoring and weight settings, so the exact historical run still requires confirmation.
