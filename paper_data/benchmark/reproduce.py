"""Reproduce Tables S1–S3 from the distributed measurements using Python 3.10+."""

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from opendock import paired_recovery as recovery


def read(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def check_hashes():
    for line in (HERE / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        data = (HERE / name).read_bytes()
        if name.endswith(".csv"):
            data = data.replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {name}")


def case_table(records, models):
    cases = recovery.read_records(records)
    poses = recovery.read_models(models, cases)
    methods = ("OD-Vina", "OD-SASA", "RL-high", "XDock")
    values = {}
    for row in read(HERE / "3td1.csv"):
        condition, method = row["start"], row["method"]
        key = ("2", condition, "3TD1")
        if (row["dataset"], row["pdb"], row["status"], row["report"]) != (
            "2", "3TD1", "ok", "valid"
        ) or method not in methods or condition not in ("Crystal", "Random"):
            raise ValueError("Unexpected 3TD1 record")
        if (condition, method) in values:
            raise ValueError("Duplicate 3TD1 result")
        rmsds = json.loads(row["ordered_rmsds_A"])
        ref = row["reference_sha256"]
        if ref != cases[key]["OD-SASA"][2]:
            raise ValueError("Different 3TD1 reference")
        if method != "OD-Vina" and cases[key][method] != (int(row["models"]), rmsds, ref):
            raise ValueError(f"Inconsistent 3TD1 values for {condition}, {method}")
        values[condition, method] = Decimal(str(rmsds[0])).quantize(
            Decimal("0.01"), rounding=ROUND_HALF_UP
        )
    key = ("2", "Random", "3TD1")
    if poses[key, "RL-high"][1] != poses[key, "OD-SASA"][4]:
        raise ValueError("3TD1 randomized pose order differs from Table S3")
    rows = [
        [label] + [values[start, m] for m in methods]
        for start, label in (("Crystal", "Reference-derived"), ("Random", "Randomized"))
    ]
    return rows


def subgroup_table(records, out):
    def key(row):
        return row["dataset"], row["start"], row.get("pdb", row.get("PDB"))

    polymers = {key(r): r["polymer"] for r in read(ROOT / "manifest.csv")}
    eligible = [
        key(r) for r in read(out / "eligibility.csv")
        if r["dataset"] == "2" and r["start"] == "Random" and r["S2"] == "1"
    ]
    cases = recovery.read_records(records)
    totals = Counter(polymers[k] for k in eligible)
    return [
        [p, n] + [
            sum(recovery.hit(cases[k], m, 10) for k in eligible if polymers[k] == p)
            for m in recovery.TRIPLE
        ]
        for p, n in sorted(totals.items())
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="New results directory")
    out = parser.parse_args().out
    if out.exists() or out.is_symlink():
        parser.error("Choose a new directory to preserve previous results.")
    check_hashes()
    records, models = HERE / "records.csv.gz", HERE / "models.csv.gz"
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        folder = Path(tmp) / "results"
        folder.mkdir()
        recovery.recount(records, models, folder)
        recovery.write(folder, "table_s3.csv", "start OD-Vina OD-SASA RL-high XDock",
                       case_table(records, models))
        recovery.write(folder, "s2_subgroups.csv", "polymer n OD-SASA RL-high XDock",
                       subgroup_table(records, folder))
        for name in ("recovery.csv", "intervals.csv", "table_s3.csv", "s2_subgroups.csv"):
            if read(folder / name) != read(HERE / name):
                raise ValueError(f"Recount differs from {name}")
        folder.rename(out)
    print(f"Tables S1–S3, paired intervals and subgroup counts verified in {out}")


if __name__ == "__main__":
    main()
