"""Recount paired rankings directly from per-case tables, without docking.

The records CSV has one row per dataset, start, pdb and method. Include the two
methods OD-SASA and RL-high, plus optional XDock. Both inputs accept Vina+S
as a legacy name for OD-SASA. Do not supply the same record under both
names. Other methods are ignored.
Columns:
  dataset, start, pdb, method, status, report, models, ordered_rmsds_A,
  reference_sha256
For a usable entry status=ok and report=valid. Supply the total model count,
a JSON list of the first min(10, models) ordered ligand RMSDs in angstroms,
and the SHA-256 of the reference structure. For an absent file use status=absent,
report=missing, a blank count, [] and a blank reference. Failed RMSDs may be
null in records flagged for review (status=check). Preserve these rows so the
output records exclusions. Use a separate start label per input condition.

The models CSV or CSV.gz contains the archived order for BOTH OpenDock-NA
rankings. Columns: dataset, start, pdb, method, model, coordinate_hash.
Each 1-based model number identifies one pose in that ranking. The digest
is SHA-256 over all concatenated PDB xyz fields (columns 31–54 inclusive)
in heavy-atom order, with no separators. Keep the same coordinate precision,
atom order and frame for both lists. Models beyond rank 10 are also checked.

The output table 'recovery.csv' uses S1 for shared poses with valid paired
reports and S2 for the subset with a valid XDock result on the same reference.
'eligibility.csv' reports each decision. 'intervals.csv' reports paired
OD-SASA minus RL-high differences on S1. 'counts.csv' records the cumulative
hit counts for the full input before pairing, with separate counts of records
that have a finite value in each prefix. No unpaired percentages are inferred.
"""

import csv
import gzip
import json
import math
import re
from collections import Counter, defaultdict
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

PAIR = ("OD-SASA", "RL-high")
TRIPLE = PAIR + ("XDock",)


def read(path, required):
    opener = gzip.open if Path(path).suffix.lower() == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not set(required) <= set(reader.fieldnames):
            raise ValueError(f"{path}: expected columns {required}")
        for number, row in enumerate(reader, 2):
            if None in row or any(row[k] is None for k in required):
                raise ValueError(f"{path}: malformed row {number}")
            # Normalize before duplicate checks for both records and model ranks.
            if row["method"] == "Vina+S":
                row["method"] = "OD-SASA"
            if row["method"] not in TRIPLE:
                continue
            key = (row["dataset"], row["start"], row["pdb"])
            if not all(x and x.strip() == x for x in key):
                raise ValueError(f"Invalid record key {key}")
            yield key, row["method"], row


def digest(value):
    if not re.fullmatch("[0-9a-fA-F]{64}", value):
        raise ValueError("Expected a 64-character SHA-256 value")
    return value.lower()


def read_records(path):
    rows = defaultdict(dict)
    for key, method, row in read(
        path,
        "dataset start pdb method status report models ordered_rmsds_A reference_sha256".split(),
    ):
        if method in rows[key]:
            raise ValueError(f"Duplicate record {key} {method}")
        n = int(row["models"] or "0")
        vals = json.loads(row["ordered_rmsds_A"])
        ok = row["status"] == "ok" and row["report"] == "valid"
        if row["status"] not in ("ok", "check", "absent") or row["report"] not in (
            "missing",
            "valid",
            "invalid",
        ):
            raise ValueError(f"Unknown report or status at {key} {method}")
        if n < 0 or (row["status"] == "absent" and n) or (ok and not n):
            raise ValueError(f"Inconsistent model count at {key} {method}")
        if not isinstance(vals, list) or len(vals) != min(n, 10):
            raise ValueError(f"Unexpected number of RMSDs at {key} {method}")
        for x in vals:
            if x is None and not ok:
                continue
            if type(x) not in (int, float) or not math.isfinite(x) or x < 0:
                raise ValueError(f"Invalid RMSD at {key} {method}")
        ref = digest(row["reference_sha256"]) if ok else None
        rows[key][method] = (n, vals, ref)
    if not rows:
        raise ValueError("No recognized records")
    return rows


def read_models(path, records):
    poses = defaultdict(dict)
    for k, m, row in read(path, "dataset start pdb method model coordinate_hash".split()):
        if m not in PAIR:
            continue
        i = int(row["model"])
        if k not in records or m not in records[k] or not 1 <= i <= records[k][m][0]:
            raise ValueError(f"Unmatched model {k} {m} {i}")
        if i in poses[k, m]:
            raise ValueError(f"Duplicate model rank {k} {m} {i}")
        poses[k, m][i] = digest(row["coordinate_hash"])
    return poses


def check_set(key, cases, poses):
    ordered = []
    for m in PAIR:
        n = cases.get(m, (0,))[0]
        hashes = poses.get((key, m), {})
        if len(hashes) != n:
            raise ValueError(f"Missing model hashes at {key} {m}")
        ordered.append([hashes[i] for i in range(1, n + 1)])
    if not all(ordered):
        return "missing OpenDock output"
    if Counter(ordered[0]) != Counter(ordered[1]):
        raise ValueError(f"Different pose sets at {key}")
    a, b = (cases[m][2] for m in PAIR)
    if not a or not b:
        return "invalid OpenDock record"
    if a != b:
        return "different OpenDock references"
    seen = {}
    for m, hashes in zip(PAIR, ordered):
        for h, x in zip(hashes, cases[m][1]):
            if h in seen and not math.isclose(x, seen[h], abs_tol=1e-5):
                raise ValueError(f"Inconsistent RMSD for shared pose at {key}")
            seen[h] = x
    return ""


def hit(case, method, k):
    return int(any(x is not None and x < 2.0 for x in case[method][1][:k]))


def percent(k, n):
    return str((100 * Decimal(k) / n).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def interval(wins, losses, n):
    """Percentiles of the paired bootstrap mean via the three-outcome distribution."""
    p = (losses / n, (n - wins - losses) / n, wins / n)
    mass = [1.0]
    for _ in range(n):
        nxt = [0.0] * (len(mass) + 2)
        for i, x in enumerate(mass):
            nxt[i] += x * p[0]
            nxt[i + 1] += x * p[1]
            nxt[i + 2] += x * p[2]
        mass = nxt
    total, limits = 0.0, []
    for j, x in enumerate(mass):
        total += x
        if total >= 0.025 and not limits:
            limits.append(percent(j - n, n))
        if total >= 0.975:
            return limits + [percent(j - n, n)]
    raise ArithmeticError("Invalid bootstrap distribution")


def write(folder, filename, header, rows):
    with (folder / filename).open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header.split())
        writer.writerows(rows)


def recount(records_path, models_path, folder):
    cases = read_records(records_path)
    poses = read_models(models_path, cases)
    groups, totals = defaultdict(list), defaultdict(list)
    audit, summary, intervals, counts = [], [], [], []
    for key, row in sorted(cases.items()):
        d, start, pdb = key
        for m, (_, vals, _) in row.items():
            totals[d, start, m].append(vals)
        reason = check_set(key, row, poses)
        s1 = not reason
        if s1:
            groups["S1", d, start].append(row)
            if "XDock" not in row or not row["XDock"][2]:
                reason = "no valid XDock record"
            elif row["XDock"][2] != row[PAIR[0]][2]:
                reason = "different XDock reference"
            else:
                groups["S2", d, start].append(row)
        audit.append([d, start, pdb, int(s1), int(not reason), reason or "included"])
    if not groups:
        raise ValueError("No valid paired cases")
    for (d, start, m), measurements in sorted(totals.items()):
        for k in range(1, 11):
            finite = [min((x for x in v[:k] if x is not None), default=None) for v in measurements]
            observed = [x for x in finite if x is not None]
            counts.append(
                [d, start, m, k, len(finite), len(observed), sum(x < 2 for x in observed)]
            )
    for (label, d, start), rows in sorted(groups.items()):
        n = len(rows)
        for m in PAIR if label == "S1" else TRIPLE:
            out = [label, d, start, n, m]
            for k in (1, 5, 10):
                hits = sum(hit(r, m, k) for r in rows)
                out.extend([hits, percent(hits, n)])
            summary.append(out)
        if label == "S1":
            for k in (1, 10):
                diffs = Counter(hit(r, PAIR[0], k) - hit(r, PAIR[1], k) for r in rows)
                w, l = diffs[1], diffs[-1]
                intervals.append([d, start, n, k, w, l, percent(w - l, n), *interval(w, l, n)])
    write(folder, "eligibility.csv", "dataset start pdb S1 S2 disposition", audit)
    write(
        folder,
        "recovery.csv",
        "sample dataset start n ranking hits1 pct1 hits5 pct5 hits10 pct10",
        summary,
    )
    write(
        folder,
        "intervals.csv",
        "dataset start n cutoff A_only B_only A_minus_B_pp low95_pp high95_pp",
        intervals,
    )
    write(folder, "counts.csv", "dataset start method cutoff records observed hits", counts)
