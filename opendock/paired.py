r"""Rank ligand poses with OD-SASA and RL-high, or recount saved rank-ordered RMSDs.

For one prepared pose (from the repository root):
  opendock-na-paired rank --receptor examples/3gca/RNA.pdbqt \
      --ligand examples/3gca/test.pdbqt --center 35 35 23 --out outputs/control
For multiple poses, add --poses path/to/poses.pdb. Use the same prepared
ligand, atom order, receptor and frame as the original saved structures.
Both scores rank from lowest to highest, with file order breaking ties.
Scores on rounded coordinates can change rank order. Use recount for stored
rankings, with one reference per condition and a strict RMSD cutoff of 2 Å.
"""

import argparse
import csv
import hashlib
import json
import math
import time
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory

from . import paired_recovery


def read_models(text):
    """Return a list of heavy-atom blocks. Keep duplicate poses and file order."""
    models, current = [], []
    wrapped = active = False
    for line in text.splitlines():
        kind = line[:6].strip()
        if kind == "MODEL":
            if active or current:
                raise ValueError("Missing ENDMDL or mixed single and multi-model input")
            wrapped = active = True
        elif kind == "ENDMDL":
            if not active or not current:
                raise ValueError("Unmatched or empty model")
            models.append(current)
            active, current = False, []
        elif kind in ("ATOM", "HETATM"):
            if wrapped and not active:
                raise ValueError("Atom outside MODEL block")
            if len(line) < 54 or line[16] != " ":
                raise ValueError("Expected fixed-column PDB atoms without alternate locations")
            current.append(line)
    if active:
        raise ValueError("Missing final ENDMDL")
    if current:
        models.append(current)
    if not models:
        raise ValueError("No ligand models in pose file")
    return models


def coordinates(atoms, names):
    if [line[12:16].strip() for line in atoms] != names:
        raise ValueError("Ligand heavy-atom names, order or count differ from the prepared ligand")
    xyz = [[float(line[j : j + 8]) for j in (30, 38, 46)] for line in atoms]
    if not all(math.isfinite(v) for row in xyz for v in row):
        raise ValueError("Nonfinite pose coordinates")
    return xyz


def receptor_charge_info(path):
    """Report input charges without imputing, rounding or reassigning them."""
    count = nonzero = 0
    with Path(path).open(encoding="utf-8-sig") as stream:
        for index, line in enumerate(stream, 1):
            if not line.startswith(("ATOM", "HETATM")):
                continue
            try:
                q = float(line[70:76])
            except ValueError as exc:
                raise ValueError(f"Invalid PDBQT receptor charge at line {index}") from exc
            if not math.isfinite(q):
                raise ValueError(f"Nonfinite PDBQT receptor charge at line {index}")
            count += 1
            nonzero += q != 0
    if not count:
        raise ValueError("No receptor atoms found")
    return {"atoms": count, "nonzero_charges": nonzero, "all_zero": not bool(nonzero)}


def score_poses(receptor, ligand, center, poses=None):
    """Return original atom blocks and one score pair for each input model."""
    import torch

    from .core.conformation import LigandConformation, ReceptorConformation
    from .scorer.RLdock_score import RLdockSF
    from .scorer.vina_sasa_low import Vina_sasa_low_SF

    if receptor_charge_info(receptor)["all_zero"]:
        warnings.warn(
            "All input receptor charges are zero. The direct electrostatic "
            "interaction in RL-high will be zero. No charges are imputed.",
            UserWarning,
            stacklevel=2,
        )
    with torch.no_grad():
        box = torch.tensor(center, dtype=torch.float32)
        if box.shape != (3,) or not torch.isfinite(box).all():
            raise ValueError("Expected three finite binding-site coordinates")
        lig = LigandConformation(str(ligand))
        lig.ligand_center[0] = box
        names = [str(x).strip() for x in lig.dataframe_ha_["atomname"]]
        if not names:
            raise ValueError("Prepared ligand has no heavy atoms")
        blocks = (
            [lig.origin_heavy_atoms_lines]
            if poses is None
            else read_models(Path(poses).read_text(encoding="utf-8-sig"))
        )
        rec = ReceptorConformation(
            str(receptor), box[None, :], init_lig_heavy_atoms_xyz=lig.init_lig_heavy_atoms_xyz
        )
        plus = Vina_sasa_low_SF(receptor=rec, ligand=lig)
        plus.strict_scoring = True
        high = RLdockSF(receptor=rec, ligand=lig)
        scores = []
        for i, atoms in enumerate(blocks, 1):
            xyz = coordinates(atoms, names)
            lig.pose_heavy_atoms_coords = torch.tensor([xyz], dtype=torch.float32)
            a = plus.scoring().item()
            if math.isclose(plus.vina_inter_energy.item(), 99.99, abs_tol=0.00001):
                raise ValueError(f"Check OD-SASA fallback score on pose {i}")
            b = high.scoring().item()
            if not math.isfinite(a) or not math.isfinite(b):
                raise ValueError(f"Nonfinite score on pose {i}")
            scores.append((a, b))
        return blocks, scores


def write_ranks(folder, blocks, scores):
    """Stable ascending ranks. Preserve the exact saved coordinate fields."""
    if len(blocks) != len(scores) or not scores:
        raise ValueError("Each model needs one pair of scores")
    ranks = []
    methods = paired_recovery.PAIR
    for col, name in enumerate(methods):
        order = sorted(range(len(scores)), key=lambda i: scores[i][col])
        positions = [0] * len(scores)
        with (folder / (name + ".pdb")).open("x", encoding="utf-8", newline="\n") as out:
            for rank, i in enumerate(order, 1):
                positions[i] = rank
                print(f"MODEL     {rank:4d}", file=out)
                print(f"REMARK {name} {scores[i][col]:.10g}", file=out)
                print(f"REMARK input_index {i + 1}", file=out)
                for line in blocks[i]:
                    print(line[:54] + "  1.00  0.00", file=out)
                print("TER\nENDMDL", file=out)
        ranks.append(positions)
    with (folder / "scores.csv").open("x", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(
            ("input_index", "coordinate_sha256", *methods, *(f"rank_{name}" for name in methods))
        )
        for i, (a, b) in enumerate(scores):
            fields = "".join(line[30:54] for line in blocks[i])
            digest = hashlib.sha256(fields.encode("ascii")).hexdigest()
            writer.writerow((i + 1, digest, a, b, ranks[0][i], ranks[1][i]))


def _publish_results(folder, out):
    """Allow brief Windows file locks to clear before publishing complete results."""
    delays = (0.05, 0.1, 0.2, 0.4, 0.8, 1.6)
    for attempt in range(len(delays) + 1):
        if out.exists() or out.is_symlink():
            raise FileExistsError(f"Choose a new output folder. Already exists: {out}")
        try:
            folder.rename(out)
            return
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in (5, 32, 33) or attempt == len(delays):
                raise
            time.sleep(delays[attempt])


def run(args):
    out = args.out
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Choose a new output folder. Already exists: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        folder = Path(temp) / "results"
        folder.mkdir()
        if args.action == "rank":
            import torch

            torch.set_num_threads(1)
            blocks, scores = score_poses(args.receptor, args.ligand, args.center, args.poses)
            write_ranks(folder, blocks, scores)
            info = {"center": args.center, "models": len(scores), "input_sha256": {}}
            info["receptor_charge_fields"] = receptor_charge_info(args.receptor)
            info["selection"] = (
                "whole residues with an atom within 20 A, including the final record"
            )
            info["rank_order"] = "ascending per score, input order breaks ties"
            for field in ("receptor", "ligand", "poses"):
                source = getattr(args, field)
                if source:
                    info["input_sha256"][field] = hashlib.sha256(source.read_bytes()).hexdigest()
            (folder / "inputs.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        else:
            paired_recovery.recount(args.records, args.models, folder)
        _publish_results(folder, out)
    print(f"Saved {args.action} results in {out}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="action", required=True)
    rank = sub.add_parser(
        "rank",
        help="Rank saved heavy-atom poses with OD-SASA and RL-high",
        description="Rank the same poses with surface-adjusted Vina (OD-SASA) and "
        "the RLDOCK-derived RL-high score. Write OD-SASA.pdb, RL-high.pdb, "
        "scores.csv and inputs.json.",
    )
    rank.add_argument("--receptor", type=Path, required=True, help="Fixed receptor PDBQT")
    rank.add_argument("--ligand", type=Path, required=True, help="Prepared ligand PDBQT")
    rank.add_argument(
        "--center", type=float, nargs=3, required=True, help="Site center in angstroms"
    )
    rank.add_argument(
        "--poses",
        type=Path,
        help="OpenDock ligand-only heavy-atom PDB in the original "
        "frame. Omit to score the prepared ligand once.",
    )
    count = sub.add_parser(
        "recount",
        help="Measure recovery in the supplied order",
        description=paired_recovery.__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    count.add_argument(
        "--records", type=Path, required=True, help="Ordered per-case RMSD CSV or CSV.gz"
    )
    count.add_argument("--models", type=Path, required=True, help="Ranked coordinate CSV or CSV.gz")
    for p in (rank, count):
        p.add_argument("--out", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    try:
        run(args)
    except (OSError, ValueError, ArithmeticError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
