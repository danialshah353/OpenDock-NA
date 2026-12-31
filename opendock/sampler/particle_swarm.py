import random

import numpy as np
import torch

from opendock.sampler.base import BaseSampler


class Particle(object):
    """Define a particle object.

    Attributes
    ----------
    position: np.array,
        the variables to be optimized
    velocity: np.array,
        the variables's evolve direction
    best_position: np.array,
        the best position for this particle ever
    fitness: float,
        the fitness of the particle

    Arguments
    ---------
    dim: int,
        the dimension of the particle
    lb: np.array or list,
        the lower bound of the particle's position
    ub: np.array or list,
        the upper bound of the particle's position
    """

    def __init__(self, dim, lb, ub):
        self.position = np.array([random.uniform(lb[i], ub[i]) for i in range(dim)])
        self.velocity = np.zeros(dim)
        self.best_position = np.array([random.uniform(lb[i], ub[i]) for i in range(dim)])
        self.fitness = float("inf")


class ParticleSwarmOptimizer(BaseSampler):
    """Particle Swarm Optimizer for ligand and receptor conformation sampling.

    Attributes
    ----------
    receptor: ReceptorConformation object,
        the receptor object
    ligand: LigandConformation object,
        the ligand object
    scoring_function: scoring function object
    weight: float, optional
        the particle's self-confidence value for movement
    cognitive_param: float, optional
        the particle's understanding of best direction
    social_param:  float, optional
        the community movement confidence

    Methods
    -------
    sampling: the method for cnfrs optimization

    """

    def __init__(
        self,
        ligand,
        receptor,
        scoring_function,
        weight=0.8,
        cognitive_param=0.5,
        social_param=0.4,
        max_iter=100,
        **kwargs,
    ):
        super(ParticleSwarmOptimizer, self).__init__(ligand, receptor, scoring_function)

        self.kt_ = kwargs.pop("kt", 1.0)

        self.minimizer = kwargs.pop("minimizer", None)
        self.output_fpath = kwargs.pop("output_fpath", "output.pdb")
        self.box_center = kwargs.pop("box_center", None)
        self.box_size = kwargs.pop("box_size", None)
        self.early_stop_tolerance = kwargs.pop("early_stop_tolerance", 20)

        self.minimization_ratio = kwargs.pop("minimization_ratio", 1.0 / 3.0)

        # make boundary points
        self.bounds = []
        if self.ligand.cnfrs_ is not None:
            self.bounds += (
                [[self.box_center[x] - 5.0, self.box_center[x] + 5.0] for x in range(3)]
                + [[np.pi * -1.0, np.pi]] * 3
                + [[np.pi * -1.0, np.pi]] * (self.ligand.cnfrs_[0][0].shape[0] - 6)
            )

        if self.receptor.cnfrs_ is not None:
            # receptor number of freedoms
            num_freedoms = np.sum([x.shape()[0] for x in self.receptor.cnfrs_])
            self.bounds += [
                [np.pi * -1.0, np.pi],
            ] * num_freedoms

        self.size = kwargs.pop("population_size", 100)
        self.lb = [x[0] for x in self.bounds]
        self.ub = [x[1] for x in self.bounds]
        self.weight = weight
        self.init_cognitive_param = cognitive_param
        self.init_social_param = social_param
        self.cognitive_param = cognitive_param
        self.social_param = social_param
        self.max_iter = max_iter

        # initialize
        self._initialize_variables()
        self.global_best_position = np.zeros(self.dim)
        self.global_best_fitness = float("inf")

    def _initialize_variables(self):
        # init variable
        init_variables = self._cnfrs2variables(self.ligand.cnfrs_, self.receptor.cnfrs_)
        fitness = self.objective_func(init_variables)
        self.dim = len(init_variables)

        init_particle = Particle(self.dim, self.lb, self.ub)
        init_particle.position = np.array(init_variables)
        init_particle.fitness = fitness
        init_particle.best_position = init_particle.position

        self.swarm = [
            init_particle,
        ] + [Particle(self.dim, self.lb, self.ub) for _ in range(self.size - 1)]

    def _make_periodic_weight(self, total_step=1000, current_step=0, init_w=0.99, rounds=10):
        """Obtain periodic learning rate for a given step.

        Args
        ----
        total_step: int,
            number of total sampling steps
        current_step: int,
            current step index
        init_lr: float, optional, default = 1.0
            initial learning rate for the sampling
        rounds: int, optional, default = 10
            number of rounds for learning rate rising

        Returns
        -------
        lr: float,
            the learning rate for minimization
        """
        chunck = int(total_step / rounds)
        if chunck == 0:
            chunck = 1

        ratio = (current_step % chunck) / chunck

        return init_w * (1 - ratio) + 1e-4

    def sampling(self, nsteps=None) -> tuple:
        # initialize variables
        flag = True
        if nsteps is not None:
            self.max_iter = nsteps

        for _step in range(self.max_iter):
            self.kt_ = (self.max_iter - _step) / self.max_iter

            for i in range(self.size):
                particle = self.swarm[i]
                particle.fitness = self.objective_func(particle.position)

                # minimize if necessary
                _random_num = random.random()
                if self.minimizer is not None and _random_num < self.minimization_ratio:
                    lcnfrs_, rcnfrs_ = self._variables2cnfrs(particle.position)
                    try:
                        lcnfrs_, rcnfrs_ = self._mutate(lcnfrs_, rcnfrs_, 5.0, 0.1, minimize=True)

                        x = self._cnfrs2variables(lcnfrs_, rcnfrs_)
                        _fitness = self.objective_func(x)

                        delta_score = _fitness - particle.fitness

                        if delta_score < 0 or random.random() < np.power(
                            np.e, -2.0 * delta_score / self.kt_
                        ):
                            particle.position = np.array(x)
                            particle.best_position = np.array(x)
                            particle.fitness = _fitness

                            self.ligand_cnfrs_history_.append(
                                torch.Tensor(lcnfrs_[0].detach().numpy()[0]).reshape((1, -1))
                            )
                            self.ligand_scores_history_.append(_fitness)

                            if self.receptor.cnfrs_ is not None:
                                self.receptor_cnfrs_history_.append(
                                    [[torch.Tensor(x.detach().numpy()) for x in rcnfrs_]]
                                )
                            else:
                                self.receptor_cnfrs_history_.append(None)

                    except RuntimeError:
                        _fitness = 999.99
                        print("[WARNING] Running minimization failed, ignore ...")

                if particle.fitness < self.global_best_fitness:
                    self.global_best_fitness = particle.fitness
                    self.global_best_position = particle.position * 1.0

                if particle.fitness < self.objective_func(particle.best_position):
                    particle.best_position = particle.position

                social_velocity = (
                    self.social_param
                    * random.uniform(0, 1)
                    * (self.global_best_position - particle.position)
                )
                #     0*cognitive_velocity + social_velocity
                particle.velocity = social_velocity

                position = particle.position + particle.velocity
                lcnfrs_, rcnfrs_ = self._variables2cnfrs(position)
                if random.random() < 0.2:
                    lcnfrs_, rcnfrs_ = self._minimize(lcnfrs_, rcnfrs_)
                x = self._cnfrs2variables(lcnfrs_, rcnfrs_)
                _fitness = self.objective_func(x)

                delta_score = _fitness - particle.fitness

                if delta_score < 0:
                    print("running pso")
                    particle.position = position

            # save history
            _lig_cnfrs, _rec_cnfrs_ = self._variables2cnfrs(self.global_best_position)
            self.ligand_cnfrs_history_.append(torch.Tensor(_lig_cnfrs[0].detach().numpy()))
            self.ligand_scores_history_.append(self.global_best_fitness)

            if self.receptor.cnfrs_ is not None:
                self.receptor_cnfrs_history_.append(
                    [[torch.Tensor(x.detach().numpy()) for x in _rec_cnfrs_]]
                )
            else:
                self.receptor_cnfrs_history_.append(None)

            print(f"[INFO] #iter={_step}:{self.global_best_fitness}")

            # early stopping checking
            if (
                len(self.ligand_cnfrs_history_) > self.early_stop_tolerance
                and np.array(self.ligand_scores_history_[-1 * self.early_stop_tolerance :]).min()
                >= self.ligand_scores_history_[-1 * self.early_stop_tolerance]
            ):
                print("[WARNING] Stopping because scores have not changed.")
                flag = False
                break

        return self.global_best_position, self.global_best_fitness, flag
