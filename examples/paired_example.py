"""Rank three synthetic 3GCA poses and verify both output orders on CPU.

Run from the installed repository with
    python examples/paired_example.py --out outputs/paired-example

Model 1 uses the supplied ligand coordinates. Models 2 and 3 shift the ligand
by -1 angstrom along x and y, respectively. These fixed translations test
ranking and coordinate preservation, without a docking search.
"""

import argparse
import csv
import hashlib
from pathlib import Path

from opendock.paired import read_models, run

INPUTS = Path(__file__).resolve().parent / "3gca"
EXPECTED = {"OD-SASA": [1, 3, 2], "RL-high": [1, 2, 3]}


def pose_hashes(path):
    """Hash the original fixed-width x, y and z fields for each pose."""
    blocks = read_models(path.read_text(encoding="ascii"))
    return [
        hashlib.sha256("".join(line[30:54] for line in atoms).encode("ascii")).hexdigest()
        for atoms in blocks
    ]


def check_ranks(folder, poses):
    with (folder / "scores.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    hashes = pose_hashes(poses)
    if [row["coordinate_sha256"] for row in rows] != hashes or len(set(hashes)) != 3:
        raise ValueError("Expected one score pair per distinct input pose")
    for method, expected in EXPECTED.items():
        order = sorted(rows, key=lambda row: int(row["rank_" + method]))
        actual = [int(row["input_index"]) for row in order]
        if actual != expected:
            raise ValueError(f"{method} ranked {actual}, expected {expected}")
        if pose_hashes(folder / f"{method}.pdb") != [hashes[i - 1] for i in expected]:
            raise ValueError(f"{method} PDB coordinates differ from the expected poses")
        print(f"{method} input order {actual}, best score {float(order[0][method]):.6f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("outputs/paired-example"),
        help="New output directory (default: %(default)s)",
    )
    args = parser.parse_args()
    poses = INPUTS / "translated.pdb"
    try:
        run(
            argparse.Namespace(
                action="rank",
                receptor=INPUTS / "RNA.pdbqt",
                ligand=INPUTS / "test.pdbqt",
                center=[35, 35, 23],
                poses=poses,
                out=args.out,
            )
        )
        check_ranks(args.out, poses)
    except (OSError, ValueError, ArithmeticError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
