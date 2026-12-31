"""Optional adapter for an externally installed zPoseRanker pipeline."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

from opendock.scorer.scoring_function import ExternalScoringFunction


class zPoseRankerSF(ExternalScoringFunction):
    def __init__(self, receptor, ligand, **kwargs):
        super().__init__(receptor=receptor, ligand=ligand)
        self.version = kwargs.pop("version", "v0.0.3")
        self.verbose = kwargs.pop("verbose", False)

    def _score(self, receptor_fpath=None, ligand_fpath=None):
        python = os.environ.get("DTI_PY_BIN") or sys.executable
        prepare = os.environ.get("DTI_NPY_SCRIPT")
        infer = os.environ.get("DTI_SCR_SCRIPT")
        if not prepare or not infer:
            raise RuntimeError(
                "Set DTI_NPY_SCRIPT and DTI_SCR_SCRIPT to the external "
                "zPoseRanker preparation and inference scripts."
            )
        if self.tmp_dpath is None:
            self.tmp_dpath = tempfile.mkdtemp(prefix="zPoseRanker_")
        output = Path(self.tmp_dpath) / "output"
        commands = [
            [
                python,
                prepare,
                "--ligand",
                ligand_fpath,
                "--receptor",
                receptor_fpath,
                "--output",
                str(output),
            ],
            [infer, str(output / "output.npy"), str(output / "scores.csv"), self.version],
        ]
        for command in commands:
            if self.verbose:
                print("Running", command)
            subprocess.run(command, check=True)
        self.output_csv_fpath = str(output / f"scores_{self.version}.csv")
        return pd.read_csv(self.output_csv_fpath)["l_mean_prmsd"].values

    def score_cnfrs(self, ligand_cnfrs=None, receptor_cnfrs_list=None):
        return self.scoring(ligand_cnfrs, receptor_cnfrs_list, remove_temp=True)
