"""Score RNA–ligand coordinates on CPU using the bundled example by default."""

import argparse
from pathlib import Path

import torch

from opendock.core.conformation import LigandConformation, ReceptorConformation
from opendock.scorer.RLdock_score import RLdockSF
from opendock.scorer.vina_origin_type import VinaSF


def main():
    inputs = Path(__file__).resolve().parent / "3gca"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receptor", type=Path, default=inputs / "RNA.pdbqt")
    parser.add_argument("--ligand", type=Path, default=inputs / "test.pdbqt")
    parser.add_argument("--center", type=float, nargs=3, default=[35.0, 35.0, 23.0],
                        metavar=("X", "Y", "Z"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    ligand = LigandConformation(str(args.ligand))
    ligand.cnfr2xyz(ligand.cnfrs_)
    receptor = ReceptorConformation(
        str(args.receptor),
        torch.tensor([args.center]),
        init_lig_heavy_atoms_xyz=ligand.init_lig_heavy_atoms_xyz,
    )
    scores = {
        "VinaScore": VinaSF(receptor=receptor, ligand=ligand).scoring(),
        "RLscore": RLdockSF(receptor=receptor, ligand=ligand).scoring(),
    }
    for name, score in scores.items():
        if score.numel() != 1 or not torch.isfinite(score).all():
            raise RuntimeError(f"{name} did not yield one finite score")
        print(f"{name}: {score.detach().item():.6f}")


if __name__ == "__main__":
    main()
