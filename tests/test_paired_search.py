"""Protocol tests consume fixed coordinates or synthetic histories. No Monte Carlo runs."""

import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from opendock import paired_search as search


class FixedLigand:
    def __init__(self):
        self.init_cnfrs = torch.zeros(1, 6)
        self.cnfrs_ = [self.init_cnfrs]

    def cnfr2xyz(self, pose):
        return pose[0][:, :3].reshape(1, 1, 3)


class PairedSearch(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        example = Path(__file__).resolve().parents[1] / "examples" / "3gca"
        self.args = SimpleNamespace(
            receptor=example / "RNA.pdbqt",
            ligand=example / "test.pdbqt",
            center=[35.0, 35.0, 23.0],
            size=[20.0] * 3,
            start="reference",
            multiplier=16,
            seed=100,
            processes=1,
            out=Path(tmp.name) / "result",
        )

    def test_budget_controls(self):
        for start, mult, n, steps, cap in (
            ("reference", 16, 600, 30, 100),
            ("reference", 24, 888, 30, 100),
            ("randomized", 24, 672, 40, 50),
            ("randomized", 32, 888, 40, 50),
        ):
            plan = search.budget(start, mult, 11)
            self.assertEqual(
                (plan["trajectories"], plan["step_cap"], plan["worker_cap"]), (n, steps, cap)
            )
            self.assertEqual(plan["trajectories_per_group"] * 24, n)
        for start, mult in (("reference", 32), ("randomized", 16)):
            with self.assertRaises(ValueError):
                search.budget(start, mult, 11)

    def test_positive_stop_after_selection(self):
        poses = [torch.tensor([[float(i), 0, 0, 0, 0, 0]]) for i in (0, 1, 3, 6, 8)]
        chosen = search.cluster(FixedLigand(), poses, [-4.0, -2.0, 0.0, 1.0, 2.0], 20)
        self.assertEqual([x[0, 0].item() for x in chosen], [0, 3, 6])
        with self.assertRaises(ValueError):
            search.cluster(FixedLigand(), [], [], 100)
        with self.assertRaises(ValueError):
            search.cluster(FixedLigand(), poses[:1], [float("nan")], 20)

    def test_large_finite_scores_still_select_first_positive(self):
        poses = [torch.tensor([[float(i), 0, 0, 0, 0, 0]]) for i in (1, 5)]
        chosen = search.cluster(FixedLigand(), poses, [3000.0, 2000.0], 20)
        self.assertEqual([x[0, 0].item() for x in chosen], [5])

    def test_strict_sampling_rejects_failed_scores(self):
        from opendock.sampler.base import BaseSampler

        def fail():
            raise ArithmeticError("scoring failed")

        scorer = SimpleNamespace(strict_scoring=True, scoring=fail)
        sampler = BaseSampler(None, None, scorer)
        with self.assertRaises(ArithmeticError):
            sampler._score()
        scorer.scoring = lambda: torch.tensor([[float("nan")]])
        with self.assertRaises(ValueError):
            sampler._score()

    def test_worker_uses_accepted_history_including_pruned_runs(self):
        with (
            patch.object(search, "structures", return_value=(FixedLigand(), object())),
            patch.object(search, "VinaSF") as vina,
            patch.object(search, "RLdockSF") as high,
            patch.object(search, "MonteCarloSampler") as sampler,
        ):
            fake = sampler.return_value
            fake._random_move.return_value = ([torch.zeros(1, 6)], None)
            fake.sampling.return_value = False
            fake.index_ = 30
            fake.ligand_cnfrs_history_ = [torch.ones(1, 6)]
            fake.ligand_scores_history_ = [-2.0]
            high.return_value.scoring.return_value = torch.tensor(-5.0)
            plan = search.budget("randomized", 24, 1)
            result = search.sample_group(self.args, plan)
            self.assertEqual(len(result["trajectories"]), plan["trajectories_per_group"])
            self.assertEqual(fake.sampling.call_count, plan["trajectories_per_group"])
            fake.sampling.assert_called_with(40)
            self.assertIs(sampler.call_args.kwargs["minimizer"], search.adam_minimizer)
            self.assertIs(sampler.call_args.args[2], vina.return_value)
            self.assertTrue(all(t["stopped_early"] for t in result["trajectories"]))
            self.assertEqual(result["representatives"], [{"vector": [1.0] * 6, "RL-high": -5.0}])

    def test_group_seeds_and_fixed_pose_outputs(self):
        # Send one identical prepared control pose through every logical group.
        torch.set_num_threads(1)
        ligand = search.LigandConformation(str(self.args.ligand))
        rep = {"vector": ligand.init_cnfrs[0].tolist(), "RL-high": -33.0}

        def control(args, plan):
            return {"trajectories": [], "representatives": [rep]}

        with patch.object(search, "sample_group", side_effect=control) as mock:
            search.run(self.args)
            self.assertEqual(mock.call_count, 24)
        out = self.args.out
        groups = [json.loads(p.read_text()) for p in sorted((out / "groups").glob("*.json"))]
        self.assertEqual([x["seed"] for x in groups], list(range(100, 124)))
        self.assertEqual(
            json.loads((out / "complete.json").read_text()), {"pooled": 24, "selected": 1}
        )
        with (out / "scores.csv").open(newline="") as stream:
            (row,) = csv.DictReader(stream)
        self.assertAlmostEqual(float(row["OD-SASA"]), -6.48183, delta=0.002)
        self.assertAlmostEqual(float(row["RL-high"]), -33.01760, delta=0.002)
        self.assertEqual(row["rank_OD-SASA"], "1")
        self.assertEqual(row["rank_RL-high"], "1")
        with self.assertRaises(FileExistsError):
            search.run(self.args)

    def test_bad_limits_fail_before_output(self):
        for key, val in (
            ("processes", 0),
            ("processes", 25),
            ("size", [0, 5, 5]),
            ("seed", 2**32 - 1),
        ):
            with patch.object(self.args, key, val), self.assertRaises(ValueError):
                search.run(self.args)
            self.assertFalse(self.args.out.exists())


if __name__ == "__main__":
    unittest.main()
