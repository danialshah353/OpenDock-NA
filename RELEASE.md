# Release candidate 0.1.0rc1

## Author checks before public release

1. Confirm the extension license and citation authors. The lab setup file declares GPL-3.0, and the parent repository uses MIT. The extension author list in CITATION.cff comes from the lab setup metadata. Add the approved license and update the authors and identifiers for the final version.
2. Confirm the benchmark configuration mapping and the 4K1K and 3TD1 run settings. Deposit the tagged source and approved test and reproducibility data in a persistent archive. The bundled 3GCA test pair and figure source tables support the example and reporting checks.
3. Publish the approved contents in the OpenDock-NA GitHub repository. Tag the release v0.1.0rc1 or update the version consistently before tagging. Use the public repository and archive URLs in the manuscript abstract and Section 5. Add the versioned software citation once its DOI resolves.

## Preparation changes

The release uses selected source files from the lab snapshot. Model weights, cluster logs, and scheduler scripts were excluded. Cluster paths in selected historical protocols were replaced with local input paths. The package omits two unused imports and defers the missing experimental vina_origin dependency to the optional RlscoreVinaSF class.

RlscoreVinaSF requires the original opendock.scorer.vina_origin implementation, which was absent from the retrieved tree. DeepRMSD and external rescoring wrappers have separate model or tool dependencies. The included example covers the core scoring path.

The 3GCA smoke test completed on Windows with Python 3.12 and CPU PyTorch 2.6.0, returning finite VinaScore (-6.922727) and RLscore (-33.006821) values. These are installation checks on the bundled coordinates. They are separate from the thesis benchmark measurements.

The new command-line example runner completed two Vina Monte Carlo steps with seed 0 and wrote two ranked ligand poses to PDBQT. It also completed one RLscore Monte Carlo step with seed 0 and wrote one ligand pose. Its demonstration settings are independent of the historical benchmark protocols.

Review the AF3 restraint implementation before claiming fully differentiable restraint optimization. The archived Alphafold3_DistanceConstraintSF constructs a new tensor from selected ligand coordinates, which detaches that contribution from PyTorch's gradient graph. The candidate preserves this behavior for reproducibility. The recovered example scripts also contain differing scoring and weight settings, so the exact historical run still requires confirmation.
