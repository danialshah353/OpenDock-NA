"""The wall value and the gradient are separate invariants."""

import unittest
from pathlib import Path

import torch

from opendock.core.conformation import LigandConformation
from opendock.scorer.constraints import Alphafold3_DistanceConstraintSF


class TestRestraint(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1] / "examples" / "3gca"
        self.lig = LigandConformation(str(root / "test.pdbqt"))

    def make(self, ids, rows):
        return Alphafold3_DistanceConstraintSF(
            ligand=self.lig,
            grpB_ha_indices=ids,
            input_matrix=rows,
            constraint="wall",
            bounds=[0, 0],
        )

    def test_wall_squared_mean_and_gradient(self):
        pose = torch.zeros((1, self.lig.number_of_heavy_atoms, 3), requires_grad=True)
        self.lig.pose_heavy_atoms_coords = pose
        sf = self.make([1, 0], [[3.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        # mean(3, 1)^2 = 4, as distinct from mean(9, 1) = 5
        score = sf.scoring()
        self.assertEqual(score.item(), 4.0)
        score.backward()
        self.assertEqual(pose.grad[0, 1, 0].item(), -2.0)
        self.assertEqual(pose.grad[0, 0, 1].item(), -2.0)
        self.assertTrue(torch.isfinite(pose.grad).all())

    def test_check_mapping(self):
        v = [0.0, 0.0, 0.0]
        for ids, rows in [
            ([1, 1], [v, v]),
            ([-1], [v]),
            ([0], []),
            ([0], [[float("nan"), 0.0, 0.0]]),
            ([0, 1], [v]),
        ]:
            with self.assertRaises(ValueError):
                self.make(ids, rows)
