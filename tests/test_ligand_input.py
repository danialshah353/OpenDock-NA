"""Validate the root block of an input ligand without launching a search."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from opendock.core.ligand import Ligand

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "3gca" / "test.pdbqt"


class LigandInputTests(unittest.TestCase):
    def load(self, text):
        with TemporaryDirectory() as folder:
            file = Path(folder) / "ligand.pdbqt"
            file.write_text(text, encoding="ascii")
            ligand = Ligand(str(file))
            ligand.parse_ligand()
            return ligand

    def test_blank_lines_and_remarks(self):
        original = EXAMPLE.read_text(encoding="ascii")
        spaced = original.replace("\nROOT\n", "\n\nROOT\nREMARK Start\n\n")
        self.assertNotEqual(original, spaced)
        ref, actual = self.load(original), self.load(spaced)
        self.assertEqual(ref.origin_heavy_atoms_lines, actual.origin_heavy_atoms_lines)
        self.assertEqual(ref.torsion_bond_series, actual.torsion_bond_series)
        torch.testing.assert_close(actual.init_lig_heavy_atoms_xyz, ref.init_lig_heavy_atoms_xyz)

    def test_reject_invalid_root_blocks(self):
        for data in (
            "",
            "ROOT",
            "ENDROOT\nROOT",
            "ROOT\nENDROOT",
            "ROOT\nREMARK empty\nENDROOT",
            "ROOT\nROOT\nENDROOT",
        ):
            with self.subTest(data=data), self.assertRaisesRegex(ValueError, "ROOT"):
                self.load(data)
