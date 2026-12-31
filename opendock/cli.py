"""Dock a small molecule to an RNA or DNA receptor and write score-ranked poses."""

import argparse
import random
from pathlib import Path

import numpy as np
import torch

from opendock.core.conformation import LigandConformation, ReceptorConformation
from opendock.core.io import write_ligand_traj
from opendock.sampler.minimizer import adam_minimizer
from opendock.sampler.monte_carlo import MonteCarloSampler
from opendock.scorer.RLdock_score import RLdockSF
from opendock.scorer.vina import VinaSF
from opendock.scorer.vina_origin_type import VinaSF as LegacyVina


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receptor", type=Path, required=True, help="Prepared receptor PDBQT file")
    parser.add_argument("--ligand", type=Path, required=True, help="Prepared ligand PDBQT file")
    parser.add_argument("--center", type=float, nargs=3, required=True, metavar=("X", "Y", "Z"))
    parser.add_argument(
        "--size",
        type=float,
        nargs=3,
        default=[20.0, 20.0, 20.0],
        help="Box half-widths in angstroms",
    )
    parser.add_argument("--steps", type=int, default=40, help="Monte Carlo steps")
    parser.add_argument(
        "--scorer",
        choices=("vina", "rlscore", "legacy-vina"),
        default="vina",
        help="Scoring function for sampling and ranking (default: vina). "
        "Use opendock-na-paired rank for OD-SASA and RL-high on saved poses.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True, help="Output pose file")
    args = parser.parse_args()
    if not args.receptor.is_file() or not args.ligand.is_file():
        parser.error("Both input paths must be existing files.")
    if args.steps < 1 or min(args.size) <= 0:
        parser.error("Steps and box dimensions must be positive.")
    if args.out.exists():
        parser.error("The output already exists. Choose a new path.")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    ligand = LigandConformation(str(args.ligand))
    ligand.cnfr2xyz(ligand.cnfrs_)
    receptor = ReceptorConformation(
        str(args.receptor),
        torch.tensor([args.center]),
        init_lig_heavy_atoms_xyz=ligand.init_lig_heavy_atoms_xyz,
    )
    score_type = {"vina": VinaSF, "legacy-vina": LegacyVina, "rlscore": RLdockSF}[args.scorer]
    score = score_type(receptor=receptor, ligand=ligand)
    initial = score.scoring()
    if not torch.isfinite(initial).all():
        raise RuntimeError("The initial pose score is not finite.")
    sampler = MonteCarloSampler(
        ligand,
        receptor,
        score,
        box_center=args.center,
        box_size=args.size,
        minimizer=adam_minimizer,
        ntasks=1,
    )
    if not sampler.sampling(args.steps):
        raise RuntimeError("Sampling reported early termination.")
    print("Scorer", score_type.__module__, "accepted history", len(sampler.ligand_cnfrs_history_))
    poses = sampler.ligand_cnfrs_history_
    if not poses:
        print("WARNING: No moves accepted. Output contains only the initial pose.")
        # The initial configuration remains a valid candidate if all proposals
        # were rejected.
        poses = [ligand.init_cnfrs.detach().clone()]
    pose_scores = []
    for pose in poses:
        ligand.cnfr2xyz([pose])
        value = score.scoring().detach().item()
        if not np.isfinite(value):
            raise RuntimeError("A sampled pose has a non-finite score.")
        pose_scores.append(value)
    ranked = sorted(zip(pose_scores, poses), key=lambda item: item[0])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_ligand_traj(
        [pose for _, pose in ranked],
        ligand,
        str(args.out),
        information={args.scorer: [value for value, _ in ranked]},
    )
    print(f"Saved {len(ranked)} poses to {args.out}")


if __name__ == "__main__":
    main()
