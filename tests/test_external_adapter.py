"""Exercise optional adapter configuration without running external programs."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from opendock.scorer.zPoseRanker import zPoseRankerSF


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.adapter = object.__new__(zPoseRankerSF)
        self.adapter.verbose = False
        self.adapter.version = "v0.0.3"

    @patch.dict(os.environ, {}, clear=True)
    def test_missing_configuration(self):
        with self.assertRaisesRegex(RuntimeError, "DTI_NPY_SCRIPT"):
            self.adapter._score("rna.pdb", "lig.pdb")

    @patch.dict(
        os.environ, DTI_PY_BIN="my python", DTI_NPY_SCRIPT="prep.py", DTI_SCR_SCRIPT="infer.sh"
    )
    @patch("opendock.scorer.zPoseRanker.subprocess.run")
    def test_arguments_with_spaces(self, run):
        with tempfile.TemporaryDirectory() as folder:
            self.adapter.tmp_dpath = folder
            output = Path(folder) / "output"
            output.mkdir()
            (output / "scores_v0.0.3.csv").write_text("l_mean_prmsd\n1.5\n")
            scores = self.adapter._score("example RNA.pdb", "a ligand.pdb")
            self.assertEqual(scores.tolist(), [1.5])
            self.assertEqual(run.call_count, 2)
            self.assertEqual(
                run.call_args_list[0].args[0][:6],
                [
                    "my python",
                    "prep.py",
                    "--ligand",
                    "a ligand.pdb",
                    "--receptor",
                    "example RNA.pdb",
                ],
            )
            self.assertEqual(run.call_args_list[1].args[0][0], "infer.sh")
            self.assertTrue(all(c.kwargs == {"check": True} for c in run.call_args_list))
