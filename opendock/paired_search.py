"""Search one prepared RNA/DNA complex and rank a shared set of candidate poses.

Use an already prepared ligand for the indicated start. The start and multiplier
select the trajectory budget. The 24 logical groups execute in a fixed order
for pooling, independent of how many processes are available.
"""

import argparse
import hashlib
import json
import math
import multiprocessing
import random
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import torch

from .core.clustering import BaseCluster
from .core.conformation import LigandConformation, ReceptorConformation
from .core.io import write_ligand_traj
from .paired import read_models, receptor_charge_info, write_ranks
from .sampler.minimizer import adam_minimizer
from .sampler.monte_carlo import MonteCarloSampler
from .scorer.RLdock_score import RLdockSF
from .scorer.vina import VinaSF
from .scorer.vina_sasa_low import Vina_sasa_low_SF

GROUPS = 24


def budget(start, multiplier, heavy_atoms):
    steps, cap, allowed = {"reference": (30, 100, (16, 24)), "randomized": (40, 50, (24, 32))}[
        start
    ]
    if multiplier not in allowed:
        raise ValueError(f"{start} requires a multiplier of {allowed[0]} or {allowed[1]}")
    if heavy_atoms < 1:
        raise ValueError("A ligand must have at least one heavy atom")
    per_group = math.ceil(100 * heavy_atoms * multiplier / (GROUPS * steps))
    return dict(
        heavy_atoms=heavy_atoms,
        step_cap=steps,
        worker_cap=cap,
        trajectories_per_group=per_group,
        trajectories=GROUPS * per_group,
    )


def structures(args):
    ligand = LigandConformation(str(args.ligand))
    center = torch.tensor(args.center, dtype=torch.float32)
    ligand.ligand_center[0] = center
    receptor = ReceptorConformation(
        str(args.receptor),
        center[None, :],
        init_lig_heavy_atoms_xyz=ligand.init_lig_heavy_atoms_xyz,
    )
    return ligand, receptor


@torch.no_grad()
def cluster(ligand, poses, scores, cap):
    if not poses or len(poses) != len(scores):
        raise ValueError("Expected a score for each accepted pose and at least one pose")
    if not all(map(math.isfinite, scores)) or not torch.isfinite(torch.cat(poses)).all():
        raise ValueError("Nonfinite score or conformation in clustering input")
    # BaseCluster retains the first positive representative, then stops.
    _, selected, _ = BaseCluster(poses, None, scores, ligand, 1).clustering(
        num_modes=cap, energy_cutoff=0
    )
    if not selected or any(p is None for p in selected):
        raise ValueError("Clustering failed to select a representative")
    return selected


def sample_group(args, plan):
    ligand, receptor = structures(args)
    vina = VinaSF(receptor=receptor, ligand=ligand)
    vina.strict_scoring = True
    options = dict(box_center=args.center, box_size=args.size, minimizer=adam_minimizer, ntasks=1)
    generator = MonteCarloSampler(ligand, receptor, vina, **options)
    initial = [ligand.init_cnfrs.detach().clone()]
    starts = [
        generator._random_move(initial, None)[0][0].detach().clone()
        for _ in range(plan["trajectories_per_group"])
    ]
    poses, scores, steps = [], [], []
    for vector in starts:
        ligand.cnfrs_ = [vector.requires_grad_()]
        sampler = MonteCarloSampler(ligand, receptor, vina, **options)
        completed = sampler.sampling(plan["step_cap"])
        # The sampler can prune a trajectory. Keep its accepted history.
        steps.append(
            dict(
                steps=sampler.index_ + 1,
                stopped_early=not completed,
                accepted=len(sampler.ligand_cnfrs_history_),
            )
        )
        poses.extend(sampler.ligand_cnfrs_history_)
        scores.extend(sampler.ligand_scores_history_)
    selected = cluster(ligand, poses, scores, plan["worker_cap"])
    representatives = []
    with torch.no_grad():
        high = RLdockSF(receptor=receptor, ligand=ligand)
        for pose in selected:
            ligand.cnfrs_ = [pose]
            ligand.cnfr2xyz([pose])
            representatives.append({"vector": pose[0].tolist(), "RL-high": high.scoring().item()})
    return {"trajectories": steps, "representatives": representatives}


def save_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, allow_nan=False, indent=2)
        stream.write("\n")


def worker(task):
    args, plan, index = task
    torch.set_num_threads(1)
    seed = args.seed + index
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    path = args.out / "groups" / f"group_{index:02d}"
    with path.with_suffix(".log").open("x", encoding="utf-8") as log, redirect_stdout(log):
        result = sample_group(args, plan)
    result.update(seed=seed, group=index)
    save_json(path.with_suffix(".json"), result)
    return result["representatives"]


@torch.no_grad()
def finish(args, pooled):
    ligand, receptor = structures(args)
    poses = [torch.tensor([p["vector"]], dtype=torch.float32) for p in pooled]
    selected = cluster(ligand, poses, [p["RL-high"] for p in pooled], 20)
    sasa = Vina_sasa_low_SF(receptor=receptor, ligand=ligand)
    sasa.strict_scoring = True
    high = RLdockSF(receptor=receptor, ligand=ligand)
    full, scores = [], []
    for pose in selected:
        ligand.cnfrs_ = [pose]
        xyz = ligand.cnfr2xyz([pose])[0]
        a, b = sasa.scoring().item(), high.scoring().item()
        if (
            not math.isfinite(a)
            or not math.isfinite(b)
            or math.isclose(sasa.vina_inter_energy.item(), 99.99, abs_tol=1e-5)
        ):
            raise ValueError("Invalid final pose score")
        full.append(dict(vector=pose[0].tolist(), xyz_A=xyz.tolist()))
        scores.append((a, b))
    save_json(args.out / "selected.json", full)
    pdb = args.out / "poses.pdb"
    write_ligand_traj(selected, ligand, str(pdb))
    # Scores use full precision. PDB files and their coordinate hashes use 3 decimals.
    write_ranks(args.out, read_models(pdb.read_text(encoding="utf-8")), scores)
    return len(selected)


def run(args):
    if not 1 <= args.processes <= GROUPS:
        raise ValueError("Choose between 1 and 24 concurrent processes")
    if not 0 <= args.seed <= 2**32 - GROUPS:
        raise ValueError("The seed and all 23 increments must fit in an unsigned 32-bit integer")
    if not all(map(math.isfinite, args.center + args.size)) or min(args.size) <= 0:
        raise ValueError("Provide a finite center and positive, finite box half-widths")
    if args.out.exists() or args.out.is_symlink():
        raise FileExistsError(f"Choose a new output directory: {args.out}")
    torch.set_num_threads(1)
    charges = receptor_charge_info(args.receptor)
    n = LigandConformation(str(args.ligand)).number_of_heavy_atoms
    plan = budget(args.start, args.multiplier, n)
    metadata = {
        **plan,
        "start": args.start,
        "multiplier": args.multiplier,
        "group_seeds": list(range(args.seed, args.seed + GROUPS)),
        "processes": args.processes,
        "center_A": args.center,
        "half_widths_A": args.size,
        "receptor_charge_fields": charges,
        "sampling": "VinaSF",
        "minimizer": "Adam",
        "selection": "RL-high",
        "clustering_cutoff": 1,
        "energy_cutoff": 0,
        "pooled_cap": 20,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "input_sha256": {
            k: hashlib.sha256(getattr(args, k).read_bytes()).hexdigest()
            for k in ("ligand", "receptor")
        },
    }
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "groups").mkdir()
    save_json(args.out / "search.json", metadata)
    tasks = [(args, plan, i) for i in range(GROUPS)]
    if args.processes == 1:
        groups = list(map(worker, tasks))
    else:
        with ProcessPoolExecutor(
            max_workers=args.processes, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            groups = list(pool.map(worker, tasks))
    pooled = [rep for group in groups for rep in group]
    count = finish(args, pooled)
    save_json(args.out / "complete.json", {"pooled": len(pooled), "selected": count})
    print(f"Ranked {count} poses in {args.out}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receptor", type=Path, required=True, help="Rigid receptor PDBQT")
    parser.add_argument(
        "--ligand", type=Path, required=True, help="Prepared ligand PDBQT for this start"
    )
    parser.add_argument(
        "--center", nargs=3, type=float, required=True, help="Binding-site center in Å"
    )
    parser.add_argument("--size", nargs=3, type=float, required=True, help="Box half-widths in Å")
    parser.add_argument("--start", choices=("reference", "randomized"), required=True)
    parser.add_argument(
        "--multiplier", type=int, required=True, help="Reference: 16 or 24. Randomized: 24 or 32."
    )
    parser.add_argument("--seed", type=int, required=True, help="Base seed for 24 logical groups")
    parser.add_argument(
        "--processes", type=int, default=1, help="Concurrent CPU processes (1–24, default 1)"
    )
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    try:
        run(parser.parse_args(argv))
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
