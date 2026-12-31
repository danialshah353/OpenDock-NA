"""Run with python -m unittest discover -s tests from the source root."""

import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from opendock.paired import _publish_results, coordinates, read_models, score_poses, write_ranks
from opendock.paired_recovery import recount


def table(path, keys, rows):
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(keys.split())
        writer.writerows(rows)


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def atom(x):
    return f"ATOM      1  C1  LIG A   1    {x:8.3f}   0.000   0.000  1.00  0.00           C"


class ResultDirectory(unittest.TestCase):
    @patch("opendock.paired.time.sleep")
    def test_transient_windows_lock(self, sleep):
        error = PermissionError("file in use")
        error.winerror = 5
        src = Mock()
        src.rename.side_effect = [error, None]
        with tempfile.TemporaryDirectory() as tmp:
            _publish_results(src, Path(tmp) / "out")
        self.assertEqual(src.rename.call_count, 2)
        sleep.assert_called_once()

    @patch("opendock.paired.time.sleep")
    def test_existing_results_are_preserved(self, sleep):
        src = Mock()
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileExistsError):
                _publish_results(src, Path(tmp))
        src.rename.assert_not_called()
        sleep.assert_not_called()

    @patch("opendock.paired.time.sleep")
    def test_persistent_windows_lock(self, sleep):
        error = PermissionError("file in use")
        error.winerror = 32
        src = Mock()
        src.rename.side_effect = error
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(PermissionError):
                _publish_results(src, Path(tmp) / "out")
        self.assertGreater(sleep.call_count, 0)
        self.assertLess(sleep.call_count, 10)


class Ranking(unittest.TestCase):
    def test_order_and_coordinates(self):
        blocks = [[atom(x)] for x in (1, 2, 3)]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            write_ranks(folder, blocks, [(-1, -4), (-2, -2), (-2, -3)])
            for file, order in [("OD-SASA", (2, 3, 1)), ("RL-high", (1, 3, 2))]:
                pdb = (folder / (file + ".pdb")).read_text()
                self.assertEqual(pdb.count("REMARK " + file + " "), 3)
                result = read_models(pdb)
                self.assertEqual([coordinates(b, ["C1"])[0][0] for b in result], list(order))
            rows = read(folder / "scores.csv")
            self.assertEqual(
                list(rows[0]),
                [
                    "input_index",
                    "coordinate_sha256",
                    "OD-SASA",
                    "RL-high",
                    "rank_OD-SASA",
                    "rank_RL-high",
                ],
            )
            self.assertEqual([x["rank_OD-SASA"] for x in rows], ["3", "1", "2"])
            self.assertEqual([x["rank_RL-high"] for x in rows], ["1", "3", "2"])
            self.assertFalse((folder / "Vina+S.pdb").exists())

    def test_malformed_poses(self):
        for raw in [
            "",
            "MODEL 1\nENDMDL",
            "MODEL 1\n" + atom(1),
            "ATOM  1",
            atom(1) + "\nMODEL 2",
            "ENDMDL",
        ]:
            with self.assertRaises(ValueError):
                read_models(raw)
        for block in [[atom(float("nan"))], [atom(1), atom(2)], [atom(1).replace("C1", "O1")]]:
            with self.assertRaises(ValueError):
                coordinates(block, ["C1"])

    def test_public_example(self):
        # Two test geometries derived in memory from the bundled example.
        # No sampler, optimization or random numbers are used.
        import torch

        torch.set_num_threads(1)
        root = Path(__file__).resolve().parents[1] / "examples" / "3gca"
        ligand = root / "test.pdbqt"
        lines = [
            s
            for s in ligand.read_text().splitlines()
            if s.startswith(("ATOM  ", "HETATM")) and s.split()[-1] not in ("H", "HD")
        ]
        shifted = [s[:30] + f"{float(s[30:38]) + 0.25:8.3f}" + s[38:] for s in lines]
        with tempfile.TemporaryDirectory() as tmp:
            poses = Path(tmp) / "test.pdb"
            poses.write_text(
                "".join(
                    f"MODEL {i}\n" + "\n".join(b) + "\nENDMDL\n"
                    for i, b in enumerate((lines, shifted, lines), 1)
                )
            )
            blocks, scores = score_poses(root / "RNA.pdbqt", ligand, (35, 35, 23), poses)
            self.assertEqual(blocks, [lines, shifted, lines])
            self.assertAlmostEqual(scores[0][0], -6.48183, delta=0.002)
            # The terminal HD is in the selected residue and contributes its charge.
            self.assertAlmostEqual(scores[0][1], -33.01760, delta=0.002)
            self.assertEqual(scores[0], scores[2])
            self.assertNotEqual(scores[0], scores[1])


class Recovery(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.records, self.models = [], []
        for method, vals in [("OD-SASA", [2, 1]), ("RL-high", [1, 2]), ("XDock", [3])]:
            self.records.append(
                [1, "start", "demo", method, "ok", "valid", len(vals), json.dumps(vals), "a" * 64]
            )
            if method != "XDock":
                self.models.extend(
                    [[1, "start", "demo", method, i, str(v) * 64] for i, v in enumerate(vals, 1)]
                )

    def verify(self):
        paths = [self.folder / name for name in ("records.csv", "models.csv")]
        table(
            paths[0],
            "dataset start pdb method status report models ordered_rmsds_A reference_sha256",
            self.records,
        )
        table(paths[1], "dataset start pdb method model coordinate_hash", self.models)
        recount(*paths, self.folder)
        return read(self.folder / "recovery.csv")

    def test_strict_cutoff_and_stored_order(self):
        rows = self.verify()
        self.assertEqual(
            [r["ranking"] for r in rows], ["OD-SASA", "RL-high", "OD-SASA", "RL-high", "XDock"]
        )
        self.assertEqual([r["hits1"] for r in rows], ["0", "1", "0", "1", "0"])
        self.assertEqual([r["hits10"] for r in rows], ["1", "1", "1", "1", "0"])
        self.assertEqual(read(self.folder / "intervals.csv")[0]["low95_pp"], "-100.0")

    def test_legacy_inputs_use_current_names(self):
        for row in self.records + self.models:
            if row[3] == "OD-SASA":
                row[3] = "Vina+S"
        rows = self.verify()
        self.assertEqual(
            [r["ranking"] for r in rows], ["OD-SASA", "RL-high", "OD-SASA", "RL-high", "XDock"]
        )
        self.assertEqual([r["hits1"] for r in rows], ["0", "1", "0", "1", "0"])
        self.assertEqual(
            {r["method"] for r in read(self.folder / "counts.csv")}, {"OD-SASA", "RL-high", "XDock"}
        )

    def test_legacy_and_current_names_across_inputs(self):
        self.records[0][3] = "Vina+S"
        self.assertEqual(self.verify()[0]["ranking"], "OD-SASA")

    def test_alias_duplicate_record(self):
        duplicate = self.records[0].copy()
        duplicate[3] = "Vina+S"
        self.records.append(duplicate)
        with self.assertRaisesRegex(ValueError, "Duplicate record"):
            self.verify()

    def test_alias_duplicate_model(self):
        duplicate = self.models[0].copy()
        duplicate[3] = "Vina+S"
        self.models.append(duplicate)
        with self.assertRaisesRegex(ValueError, "Duplicate model rank"):
            self.verify()

    def test_exclude_wrong_reference(self):
        self.records[-1][-1] = "b" * 64
        self.assertEqual([r["sample"] for r in self.verify()], ["S1", "S1"])

    def test_incomplete_hashes(self):
        self.models.pop()
        with self.assertRaisesRegex(ValueError, "Missing model"):
            self.verify()

    def test_different_poses(self):
        self.models[0][-1] = "f" * 64
        with self.assertRaisesRegex(ValueError, "Different pose sets"):
            self.verify()

    def test_inconsistent_rmsd(self):
        self.records[1][-2] = "[1,1]"
        with self.assertRaisesRegex(ValueError, "Inconsistent RMSD"):
            self.verify()

    def test_duplicate_key(self):
        self.records.append(self.records[0])
        with self.assertRaisesRegex(ValueError, "Duplicate record"):
            self.verify()

    def test_flagged_partial_record(self):
        self.records[-1][4:8] = ["check", "invalid", 1, "[null]"]
        self.assertEqual(len(self.verify()), 2)

    def test_invalid_value(self):
        self.records[0][-2] = "[null,1]"
        with self.assertRaisesRegex(ValueError, "Invalid RMSD"):
            self.verify()


if __name__ == "__main__":
    unittest.main()
