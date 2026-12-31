"""Regression tests for the fixed-site paired-ranking input reader."""

import tempfile
import unittest
from pathlib import Path

import torch

from opendock.core.receptor import ClipReceptor
from opendock.paired import receptor_charge_info


def atom(i, residue, x, charge="0.000", kind="C"):
    label = f"ATOM  {i:5d}  C1    A A{residue:4d}".ljust(30)
    row = label + f"{x:8.3f}{0.0:8.3f}{0.0:8.3f}"
    return row.ljust(70) + f"{charge:>6} {kind}\n"


class ReceptorBoundary(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "site.pdbqt"

    def clip(self, *rows):
        self.path.write_text("".join(rows), encoding="ascii")
        return ClipReceptor(str(self.path), torch.zeros(3)).clip_rec()

    def test_single_atom_and_boundary(self):
        self.assertEqual(self.clip(atom(1, 1, 20)), ([0], [0], [0]))
        self.assertEqual(self.clip(atom(1, 1, 20.01)), ([0], [], []))

    def test_final_atom_brings_in_its_residue(self):
        self.assertEqual(
            self.clip(atom(1, 1, 60), atom(2, 2, 21), atom(3, 2, 19)), ([0, 1, 2], [1, 2], [1, 2])
        )

    def test_final_atom_outside_but_residue_selected(self):
        self.assertEqual(self.clip(atom(1, 1, 19), atom(2, 1, 22)), ([0, 1], [0, 1], [0, 1]))

    def test_terminal_hydrogen_is_not_heavy(self):
        self.assertEqual(self.clip(atom(1, 1, 0), atom(2, 2, 2, kind="HD")), ([0], [0, 1], [0]))

    def test_empty_and_charge_fields(self):
        with self.assertRaises(ValueError):
            self.clip()
        self.clip(atom(1, 1, 0))
        self.assertTrue(receptor_charge_info(self.path)["all_zero"])
        self.clip(atom(1, 1, 0, "-0.042"))
        self.assertEqual(receptor_charge_info(self.path)["nonzero_charges"], 1)
        for invalid in ("", "NaN", "inf"):
            self.clip(atom(1, 1, 0, invalid))
            with self.assertRaises(ValueError):
                receptor_charge_info(self.path)
