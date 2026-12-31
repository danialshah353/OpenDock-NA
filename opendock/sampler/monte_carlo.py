import random
import time

import numpy as np
import pandas as pd
import torch

from opendock.core.io import write_ligand_traj
from opendock.sampler.base import BaseSampler


class MonteCarloSampler(BaseSampler):
    def __init__(self, ligand, receptor, scoring_function, **kwargs):
        super(MonteCarloSampler, self).__init__(ligand, receptor, scoring_function)

        self.nsteps_ = kwargs.pop("nsteps", (ligand.number_of_frames + 1) * 100)
        self.kt_ = kwargs.pop("kt", 1.0)
        self.minimizer = kwargs.pop("minimizer", None)
        self.output_fpath = kwargs.pop("output_fpath", "output.pdb")
        self.box_center = kwargs.pop("box_center", None)
        self.box_size = kwargs.pop("box_size", None)
        self.random_start = kwargs.pop("random_start", False)
        self.early_stop_tolerance = kwargs.pop("early_stop_tolerance", 300)
        self.ntasks = kwargs.pop("ntasks", 1)
        self.index_ = 0
        self.best_cnfrs_ = [None, None]
        self.history_ = [[] for _ in range(self.ntasks)]
        self.ligand_cnfrs_history_ = []
        self.ligand_scores_history_ = []
        self.initialized_ = False

    def _initialize(self):
        if self.random_start:
            (self.ligand.cnfrs_, self.receptor.cnfrs_) = self._mutate(
                self.ligand.cnfrs_, self.receptor.cnfrs_, 5, np.pi * 0.1
            )

        self.init_score = self._score()
        # score, prob, is_accept
        try:
            self.best_cnfrs_ = [
                [
                    self.ligand.init_cnfrs,
                ],
                self.receptor.init_cnfrs,
            ]
        except AttributeError:
            self.best_cnfrs_ = [
                [
                    self.ligand.init_cnfrs,
                ],
                None,
            ]

        self.initialized_ = True
        return self

    def _step(self, minimize=False):
        t1 = time.time()
        # make mutations
        _lig_cnfrs, _rec_cnfrs = self._mutate(
            self.ligand.cnfrs_, self.receptor.cnfrs_, 5.0, 0.1, minimize=minimize
        )
        t2 = time.time()
        # calculate score
        score = self._score(_lig_cnfrs, _rec_cnfrs).detach().numpy()
        t3 = time.time()
        # delta score
        for i in range(len(score)):
            his = self.history_[i][-1][0]
            delta_score = score[i][0] - his
            print(
                f"[INFO] #{self.index_} {self.__class__.__name__} curr {score[i][0]:.2f} prev {his:.2f} dG {delta_score:.2f}"
            )

            # metropolis
            if delta_score < 0:
                # accept now
                prob = 1.0
            else:
                prob = np.power(np.e, -2.0 * delta_score / self.kt_)

            rnd_num = random.random()
            if prob >= rnd_num:
                if self.ligand_is_flexible_:
                    temp_cnfrs1 = self.ligand.cnfrs_[0].detach().numpy()
                    temp_cnfrs2 = _lig_cnfrs[0].detach().numpy()
                    temp_cnfrs1[i] = temp_cnfrs2[i]
                    self.ligand.cnfrs_ = [torch.Tensor(temp_cnfrs1)]
                if self.receptor_is_flexible_:
                    self.receptor.cnfrs_ = _rec_cnfrs

                self.history_[i].append([score[i][0], prob, 1.0])
                print(
                    f"[INFO] #{self.index_} {self.__class__.__name__} accept prob {prob:.2f} and rnd_num {rnd_num:.2f}"
                )
                if self.ligand.cnfrs_ is not None:
                    self.ligand_cnfrs_history_.append(
                        torch.Tensor(np.array([self.ligand.cnfrs_[0].detach().numpy()[i]]))
                    )
                elif self.receptor.cnfrs_ is not None:
                    self.receptor_cnfrs_history_.append(
                        torch.Tensor(np.array(torch.cat(self.receptor.cnfrs_).detach().numpy()))
                    )
                self.ligand_scores_history_.append(score[i][0])
            else:
                print(
                    f"[INFO] #{self.index_} {self.__class__.__name__} reject prob {prob:.2f} and rnd_num {rnd_num:.2f}"
                )
            if score[i][0] < self.best[0] and self.ligand.cnfrs_ is not None:
                self.best = [score[i][0], 1, prob]
                self.best_cnfrs_ = [
                    torch.Tensor(np.array([self.ligand.cnfrs_[0].detach().numpy()[i]])),
                    _rec_cnfrs,
                ]

        return self, t2 - t1, t3 - t2

    def _save_history(self):
        for i in range(len(self.history_)):
            df = pd.DataFrame(self.history_[i], columns=["score", "is_accept", "probability"])
            df.to_csv(self.results_fpath_, header=True, index=True, float_format="%.3f")

        return self

    def sampling(self, nsteps=None, minimize_stride=1):
        # initialize the parameters
        if not self.initialized_:
            self._initialize()
        if nsteps is not None:
            self.nsteps_ = nsteps

        is_a_success_sampling = True
        # score, prob, is_accept
        _score = self._score(self.ligand.cnfrs_, self.receptor.cnfrs_)
        for i in range(self.ntasks):
            self.history_[i].append([_score.detach().numpy()[i][0], 1.0, 1.0])
        self.best = self.history_[-1][-1]
        self.best_cnfrs_ = [self.ligand.cnfrs_, self.receptor.cnfrs_]

        if self.receptor.cnfrs_ is not None:
            self.receptor_cnfrs_history_.append(
                [torch.Tensor(x.detach().numpy()) for x in self.receptor.cnfrs_]
            )
        else:
            self.receptor_cnfrs_history_.append(None)
        t_m = 0
        t_s = 0
        for step in range(self.nsteps_):
            self.kt_ = (self.nsteps_ - step) / self.nsteps_
            self.index_ = step
            if step % minimize_stride == 0:
                _, t_mutation, t_score = self._step(minimize=True)
                t_m += t_mutation
                t_s += t_score
            else:
                self._step(minimize=False)

            # Stop when nearly all recent scores are zero.
            if (
                len(self.ligand_cnfrs_history_) > 20
                and (np.array(self.ligand_scores_history_[-20:]) == 0).sum() >= 19
            ):
                print(
                    "[WARNING] Stopping after at least 19 zero scores in the last 20 accepted poses."
                )
                is_a_success_sampling = False
                break

            # early stop checking
            if (
                len(self.ligand_cnfrs_history_) > self.early_stop_tolerance
                and np.array(self.ligand_scores_history_[-1 * self.early_stop_tolerance :]).min()
                >= self.ligand_scores_history_[-1 * self.early_stop_tolerance]
            ):
                print(
                    f"[WARNING] Stopping after no improvement across {self.early_stop_tolerance} accepted poses."
                )
                is_a_success_sampling = False
                break
            try:
                if step >= 30 and np.array(self.ligand_scores_history_[0:]).min() > 0:
                    print(
                        "[WARNING] Stopping at step index 30 or later because all accepted scores are positive."
                    )
                    is_a_success_sampling = False
                    break
            except:
                print("[WARNING] Could not evaluate the stopping criterion.")

        print("Mutation time (min)", t_m / 60)
        print("Scoring time (min)", t_s / 60)
        return is_a_success_sampling

    def save_traj(self, output_fpath_ligand=None, output_fpath_receptor=None):
        if output_fpath_ligand is not None:
            write_ligand_traj(
                self.ligand_cnfrs_history_,
                self.ligand,
                output_fpath_ligand,
                {f"{self.scoring_function.__class__.__name__}": self.ligand_scores_history_},
            )

        return self.best_cnfrs_
