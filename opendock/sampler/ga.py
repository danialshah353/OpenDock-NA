import random

import numpy as np
import torch

from opendock.sampler.base import BaseSampler

# https://machinelearningmastery.com/simple-genetic-algorithm-from-scratch-in-python/
# https://soardeepsci.com/genetic-algorithm-with-python/


# genetic algorithm search for continuous function optimization
class GeneticAlgorithmSampler(BaseSampler):
    """
    Genetic algorithm for ligand pose and receptor sidechain optimizations.
    The variables for optimization are the ligand conformation vectors and
    receptor sidechain conformation vectors.

    Methods:
    --------
    _initialize: Called after initialization.
        This function is responsible for generating the initial chromosomes.
    run: the main program to run the optimization.
    _variables2cnfrs: convert the variables back to the conformation vectors.
    _cnfrs2veriables: convert the conformation vectors to the variables for optimization.
    objective_func: the function for chromosome scoring.

    Attributes:
    -----------
    ligand: opendock.core.conformation.LigandConformation,
        The ligand conformation object.
    receptor: opendock.core.conformation.ReceptorConformation,
        The receptor conformation object.
    score_function: opendock.scorer.scoring_function.BaseScoreFunction,
        The scoring function for optimization objective function.
    """

    def __init__(self, ligand=None, receptor=None, scoring_function=None, **kwargs):
        super(GeneticAlgorithmSampler, self).__init__(ligand, receptor, scoring_function)

        self.scores = {}
        self.best_chrom_history = []
        self.chrom_library = []

        self.minimizer = kwargs.pop("minimizer", None)
        self.output_fpath = kwargs.pop("output_fpath", "output.pdb")
        self.box_center = kwargs.pop("box_center", None)
        self.box_size = kwargs.pop("box_size", None)
        self.n_gen = kwargs.pop("n_gen", 4)
        self.n_pop = kwargs.pop("n_pop", 4)
        self.minimization_ratio = kwargs.pop("minimization_ratio", 1.0 / 5.0)
        self.early_stop_tolerance = kwargs.pop("early_stop_tolerance", 10)
        self.bound_value = kwargs.pop("bound_value", 1.0)
        self.kt_ = kwargs.pop("kt", 1.0)

        print("self.bound_value", self.bound_value)

        self.cnfrs_history = [[] for i in range(self.n_pop)]
        self.score_history = [[] for i in range(self.n_pop)]

        # probability of crossover and mutation.
        self.p_c = kwargs.pop("p_c", 0.5)
        self.p_m = kwargs.pop("p_m", 0.01)
        # The "k" parameter in tournament selection
        self.tournament_k = kwargs.pop("tournament_k", 3)
        # setting the objective function
        self.objective = kwargs.pop("objective", self.objective_func)
        # setting the number of bits
        self._init_variables = self._cnfrs2variables(self.ligand.cnfrs_, self.receptor.cnfrs_)
        self.n_var = int(len(self._init_variables))
        self.n_bit = kwargs.pop(
            "n_bit",
            [
                16,
            ]
            * self.n_var,
        )

        self.initialized_ = False
        self.ligand_is_flexible = False
        self.receptor_is_flexible = False

        # setting the bounds of variables
        if self.ligand.cnfrs_ is not None:
            xyz_ranges = []
            xyz_ranges_init = []
            for i in range(3):
                _range = [self.box_center[i] - 8.0, self.box_center[i] + 8.0]

                _range_init = [self.box_center[i] - 5.0, self.box_center[i] + 5.0]
                xyz_ranges.append(_range)
                xyz_ranges_init.append(_range_init)

            # setup box bound
            self.box_ranges_ = xyz_ranges
            self.bound = xyz_ranges
            self.bound += [[-1 * np.pi, np.pi] for x in range(3)]
            self.bound += [[-1 * np.pi, 1 * np.pi] for x in range(self.n_var - 6)]
            self.bound_init = xyz_ranges_init
            self.bound_init += [[-1 * np.pi, np.pi] for x in range(3)]
            self.bound_init += [[-1 * np.pi, 1 * np.pi] for x in range(self.n_var - 6)]
        else:
            self.bound = kwargs.pop("bound", [[-1.0 * np.pi, np.pi] for x in self.n_var])

        # initial population
        # calculating the size of chromosomes
        self.chrom_size = sum(self.n_bit)

        _init_chrom = list(self.encode2chrom(self._init_variables))
        _decode_variables = self.decode_entire_chrom(np.array(_init_chrom))
        _fitness = self.objective_func(_decode_variables)
        self.ligand_cnfrs_history_.append(torch.Tensor(self.ligand.cnfrs_[0].detach().numpy()))
        self.ligand_scores_history_.append(_fitness * -1.0)
        _pop = [
            _init_chrom,
        ]
        self.cnfrs_history[0].append(torch.Tensor(self.ligand.cnfrs_[0].detach().numpy()))
        self.score_history[0].append(_fitness * -1.0)

        for i in range(self.n_pop - 1):

            def make_chrom():
                cnfrs_, _ = self._variables2cnfrs(
                    np.array(
                        [
                            random.uniform(self.bound_init[i][0], self.bound_init[i][1])
                            for i in range(len(self.bound_init))
                        ]
                    )
                )
                init_variables = self._cnfrs2variables(cnfrs_, self.receptor.cnfrs_)
                init_chrom = list(self.encode2chrom(init_variables))
                _chrom = [x for x in init_chrom]
                # encoding_codes are the variable lists
                _decode_variables = self.decode_entire_chrom(np.array(_chrom))
                return _decode_variables, _chrom

            _decode_variables, _chrom = make_chrom()
            _lcnfrs_, _rcnfrs_ = self._variables2cnfrs(_decode_variables)

            # check out of box
            _ntry = 1
            while self._out_of_box_check(_lcnfrs_) and _ntry <= 10:
                _decode_variables, _chrom = make_chrom()
                _lcnfrs_, _rcnfrs_ = self._variables2cnfrs(_decode_variables)
                _ntry += 1
            print("1 lcnfrs", _lcnfrs_)

            # predict the fitness score
            _fitness = self.objective_func(_decode_variables)
            print("score 1", _fitness)
            _pop.append(_chrom)
            self.cnfrs_history[i + 1].append(
                torch.Tensor(_lcnfrs_[0].detach().numpy()[0]).reshape((1, -1))
            )
            self.score_history[i + 1].append(_fitness * -1.0)

        # make a inital population
        self.chrom_pop = np.array(_pop)

        # initial declaration
        self.fit_vals = np.ones(self.n_pop) * -1e9
        self.fit_max_list = np.array(())
        self.this_iter = 0

        # reproducibility by fixing the random seed
        if kwargs.get("np_random_seed", False):
            np.random.seed(kwargs.pop("np_random_seed"))

        self.num_dec_var = 3
        self.num_dec_fit = 3

        if self.ligand.cnfrs_ is not None:
            self.ligand_is_flexible = True
        if self.receptor.cnfrs_ is not None:
            self.receptor_is_flexible = True

        self.initialized_ = True

    def select_one_parent(self, tournament_k=3):
        """
        selecting one parent chromosome based on "tournament selection"

        Parameters
        ----------
        tournament_k : integer, optional
            k in tournament selection. The default is 3.

        Returns
        -------
        integer
            index of selected parent chromosome from the population.

        """
        ind_sel = np.random.choice(self.n_pop, tournament_k, replace=False)
        ind_best_from_sel = np.argmax(self.fit_vals[ind_sel])
        return ind_sel[ind_best_from_sel]

    def _minimize_chromosome(self, chrom):
        if self.minimizer is not None and self.minimization_ratio < random.random():
            # convert chromosome to conformation
            variables = self.decode_entire_chrom(np.array(chrom))
            _lig_cnfrs, _rec_cnfrs = self._variables2cnfrs(variables)
            try:
                _lig_cnfrs, _rec_cnfrs = self._minimize(
                    _lig_cnfrs,
                    _rec_cnfrs,
                    is_receptor=self.receptor_is_flexible,
                    is_ligand=self.ligand_is_flexible,
                )
                variables = self._cnfrs2variables(_lig_cnfrs, _rec_cnfrs)
                return list(self.encode2chrom(variables))
            except RuntimeError:
                return chrom
        else:
            return chrom

    def sampling(self, n_gen=None, verbose=True, output=None):
        """
        Evolution for a given number of iterations/generations

        Parameters
        ----------
        n_gen : integer, optional
            number of generations. The default is None.
        verbose : Bool, optional
            To display info while running. The default is True.

        Returns
        -------
        None.

        """
        flag = True
        # number of generations is set from object if not given
        if n_gen is None:
            n_gen = self.n_gen

        # Update fitness values
        self.update_fitness()

        # evolving over generations
        for sn_gen in range(n_gen):
            self.kt_ = (n_gen - sn_gen) / n_gen

            # selecting parents
            ind_parents = [
                self.select_one_parent(tournament_k=self.tournament_k) for _ in range(self.n_pop)
            ]

            # copying the population to undergo operations
            self.chrom_pop2 = self.chrom_pop.copy()

            # crossover
            if self.minimization_ratio < random.random():
                for sn_pair in range(0, self.n_pop, 2):
                    p1 = self.chrom_pop[ind_parents[sn_pair]]
                    p2 = self.chrom_pop[ind_parents[sn_pair + 1]]

                    # cnfr to chrom
                    # minimize p1
                    _p1_new, _p2_new = self.crossover(p1, p2, p_c=self.p_c)

                    # decide whether to choose new cnfrs
                    _chrom_decoded1 = self.decode_entire_chrom(p1)
                    _fitness1 = self.objective_func(_chrom_decoded1)

                    _chrom_decoded1_new = self.decode_entire_chrom(_p1_new)
                    _fitness1_new = self.objective_func(_chrom_decoded1_new)

                    delta_score = _fitness1_new - _fitness1
                    cnfrs, _ = self._variables2cnfrs(_chrom_decoded1)

                    self.cnfrs_history[sn_pair].append(
                        torch.Tensor(cnfrs[0].detach().numpy()[0]).reshape((1, -1))
                    )
                    self.score_history[sn_pair].append(_fitness1 * -1.0)
                    if delta_score > 0 or random.random() < np.power(
                        np.e, 2.0 * delta_score / self.kt_
                    ):
                        self.chrom_pop2[sn_pair] = _p1_new
                        if _fitness1_new > 0:
                            _lig_cnfrs, _rec_cnfrs_ = self._variables2cnfrs(_chrom_decoded1_new)
                            self.ligand_cnfrs_history_.append(
                                torch.Tensor(_lig_cnfrs[0].detach().numpy()[0]).reshape((1, -1))
                            )
                            self.ligand_scores_history_.append(_fitness1_new * -1.0)

                    _chrom_decoded2 = self.decode_entire_chrom(p2)
                    _fitness2 = self.objective_func(_chrom_decoded2)

                    _chrom_decoded2_new = self.decode_entire_chrom(_p2_new)
                    _fitness2_new = self.objective_func(_chrom_decoded2_new)

                    delta_score = _fitness2_new - _fitness2

                    cnfrs, _ = self._variables2cnfrs(_chrom_decoded2)
                    self.cnfrs_history[sn_pair + 1].append(
                        torch.Tensor(cnfrs[0].detach().numpy()[0]).reshape((1, -1))
                    )
                    self.score_history[sn_pair + 1].append(_fitness2 * -1.0)
                    if delta_score > 0 or random.random() < np.power(
                        np.e, 2.0 * delta_score / self.kt_
                    ):
                        self.chrom_pop2[sn_pair + 1] = _p2_new
                        if _fitness2_new > 0:
                            _lig_cnfrs, _rec_cnfrs_ = self._variables2cnfrs(_chrom_decoded2_new)
                            self.ligand_cnfrs_history_.append(
                                torch.Tensor(_lig_cnfrs[0].detach().numpy()[0]).reshape((1, -1))
                            )
                            self.ligand_scores_history_.append(_fitness2_new * -1.0)

            # mutation

            # mutation 1
            for sn_chrom, chrom in enumerate(self.chrom_pop2):
                _chrom_decoded = self.decode_entire_chrom(chrom)
                lcnfrs_, rcnfrs_ = self._variables2cnfrs(_chrom_decoded)
                _fitness_origin = self.objective_func(_chrom_decoded)

                lcnfrs_, rcnfrs_ = self._mutate(lcnfrs_, rcnfrs_, 5.0, 0.1, minimize=True)

                _chrom_decoded_new = self._cnfrs2variables(lcnfrs_, rcnfrs_)
                _fitness_new = self.objective_func(_chrom_decoded_new)
                _p_new = list(self.encode2chrom(_chrom_decoded_new))

                delta_score = _fitness_new - _fitness_origin
                if delta_score > 0 or random.random() < np.power(
                    np.e, 2.0 * delta_score / self.kt_
                ):
                    self.chrom_pop2[sn_chrom] = _p_new
                    self.ligand_cnfrs_history_.append(torch.Tensor(lcnfrs_[0].detach().numpy()))
                    self.ligand_scores_history_.append(_fitness_new * -1.0)

                    if self.receptor.cnfrs_ is not None:
                        self.receptor_cnfrs_history_.append(
                            [[torch.Tensor(x.detach().numpy()) for x in rcnfrs_]]
                        )
                    else:
                        self.receptor_cnfrs_history_.append(None)

            # mutate 2

            # replacing the population
            self.chrom_pop = self.chrom_pop2.copy()

            # updating the fitness-related quantities
            self.update_fitness()

            # updating the counter
            self.this_iter += 1

            # verbose
            ind_best_chrom, best_chrom, best_chrom_decoded, best_chrom_fitness = (
                self.get_best_chrom()
            )
            best_chrom_decoded = [
                np.around(this_var, decimals=self.num_dec_var) for this_var in best_chrom_decoded
            ]
            best_chrom_fitness = np.around(best_chrom_fitness, decimals=self.num_dec_fit)
            self.best_chrom_history.append(best_chrom_fitness)

            # save history
            if best_chrom_fitness > 0:
                _lig_cnfrs, _rec_cnfrs_ = self._variables2cnfrs(best_chrom_decoded)
                self.ligand_cnfrs_history_.append(torch.Tensor(_lig_cnfrs[0].detach().numpy()))
                self.ligand_scores_history_.append(best_chrom_fitness * -1.0)
                if self.receptor.cnfrs_ is not None:
                    self.receptor_cnfrs_history_.append(
                        [[torch.Tensor(x.detach().numpy()) for x in _rec_cnfrs_]]
                    )
                else:
                    self.receptor_cnfrs_history_.append(None)

            print(
                f"[INFO] iter#{self.this_iter} {self.__class__.__name__}, fitness {best_chrom_fitness}"
            )

            # save results

            # gradient zero check to aviod no changing score
            if (
                len(self.ligand_cnfrs_history_) > 10
                and (np.array(self.ligand_scores_history_[-10:]) == 0).sum() >= 9
            ):
                print("[WARNING] Stopping because scores have not changed.")
                flag = False
                break

            # early stopping checking                                                              #7
            if (
                len(self.best_chrom_history) > self.early_stop_tolerance
                and np.array(self.best_chrom_history[-1 * self.early_stop_tolerance :]).max()
                <= self.best_chrom_history[-1 * self.early_stop_tolerance]
            ):
                print("[WARNING] Stopping because scores have not changed.")
                flag = False
                break
        return self.cnfrs_history, self.score_history

    def objective_func(self, x, **kwargs):
        """
        This is the default function object for "objective".
        It serves as a guideline when implementing your own objective function.
        Particularly, the data type of x is "list".

        Parameters
        ----------
        x : list
            list of variables of the problem (a potential solution to be
            assessed).
        **kwargs : dict
            any extra parameters that you may need in your objective function.

        Returns
        -------
        float
            fitness value

        """
        self.ligand.cnfrs_, self.receptor.cnfrs_ = self._variables2cnfrs(x)
        if self._out_of_box_check(self.ligand.cnfrs_):
            return -999.99
        else:
            return (
                self._score(self.ligand.cnfrs_, self.receptor.cnfrs_).detach().numpy().ravel()[0]
                * -1.0
            )

    def get_best_chrom(self):
        """
        outputting information on best chrom in population

        Returns
        -------
        ind_best_chrom : integer
            index of best chromosome in the population.
        best_chrom : array
            binary encoding of best chromosome
        best_chrom_decoded : list
            list of variables for the best chrom
        best_chrom_fitness : float
            fitness value of best chrom

        """
        ind_best_chrom = np.argmax(self.fit_vals)
        best_chrom = self.chrom_pop[ind_best_chrom]
        best_chrom_decoded = self.decode_entire_chrom(best_chrom)
        best_chrom_fitness = self.fit_vals[ind_best_chrom]
        return ind_best_chrom, best_chrom, best_chrom_decoded, best_chrom_fitness

    def decode_entire_chrom(self, chrom):
        """
        decoding a given chromosome

        Parameters
        ----------
        chrom : array
            a binary encoded chromosome for one or multiple variables

        Returns
        -------
        x : list
            list of decoded variables of the passed chrom

        """
        x = []
        ind_end = 0
        for sn_var in range(self.n_var):
            ind_start = ind_end
            try:
                ind_end = ind_start + self.n_bit[sn_var]
            except:
                print(
                    "self.n_var, chrom size, sn_var, ind_start, len_n_bit",
                    self.n_var,
                    len(chrom),
                    sn_var,
                    ind_start,
                    len(self.n_bit),
                )
            this_var_decoded = self.decode(
                chrom[ind_start:ind_end], low=self.bound[sn_var][0], high=self.bound[sn_var][1]
            )
            x.append(this_var_decoded)
        return x

    def eval_fit(self, chrom, **kwargs):
        """
        evaluating the fitness of a given chrom

        Parameters
        ----------
        chrom : array
            a chromosome.
        **kwargs : dict
            a dict to pass any needed parameter when evaluating the fitness

        Returns
        -------
        float
            fitness value of the passed chrom

        """
        # decoding the chromosome
        x = self.decode_entire_chrom(chrom)
        # variable to fitness
        _fitness = self.objective_func(x)

        return _fitness

    def plot_fitness(self):
        """
        plotting the max fitness value over generations
        """
        import matplotlib.pyplot as plt

        plt.plot(self.fit_max_list)

    def update_fitness(self, **kwargs):
        """
        updating the fitness values

        Parameters
        ----------
        **kwargs : dict
            a dcit to pass any desired parameter to be used in fitness func

        Returns
        -------
        None.
        """
        for sn_chrom, chrom in enumerate(self.chrom_pop):
            self.fit_vals[sn_chrom] = self.eval_fit(chrom, **kwargs)

        self.fit_max_list = np.append(self.fit_max_list, self.fit_vals.max())

    @staticmethod
    def decode(chrom, low=0, high=1):
        """
        decoding a binary encoded array

        Parameters
        ----------
        chrom : array, or list
            binary encoded array
        low : float, optional
            lower limit of the space for binning. The default is 0.
        high : float, optional
            upper limit of the space for binning. The default is 1.

        Returns
        -------
        x : float
            decoded value of the passed binary-encoded array
        """
        if type(chrom) is not np.ndarray:
            chrom = np.array(chrom)

        decoded_num = np.dot(chrom, 2 ** np.arange(chrom.size)[::-1])
        x = low + decoded_num * (high - low) / (2**chrom.size - 1)

        return x

    @staticmethod
    def binary_code(val, n_bit, low=-1, high=1):
        """
        binary encoding a float value

        Parameters
        ----------
        val : float
            value to be encoded
        n_bit : integer
            number of bits.
        low : float, optional
            lower limit of space for binning. The default is -1.
        high : float, optional
            upper limit of space for binning. The default is 1.

        Returns
        -------
        binary_val : array
            binary representation of the passed float value.
        """
        if high is None:
            high = 2**n_bit
        binary_val = np.zeros(n_bit)
        ind_bin_max = 2**n_bit
        if high != low:
            try:
                ind_bin = int((val - low) / (high - low) * ind_bin_max)
            except:
                ind_bin = ind_bin_max - 1
        else:
            ind_bin = ind_bin_max - 1
        if ind_bin >= ind_bin_max:
            ind_bin = ind_bin_max - 1
        elif ind_bin < 0:
            ind_bin = 0
        str_val = bin(ind_bin).split("b")[1]
        for sn, bit in enumerate(str_val[::-1]):
            binary_val[-1 - sn] = int(bit)
        return binary_val

    def encode2chrom(self, x):
        bits = []
        for i, _var in enumerate(x):
            _code = list(self.binary_code(_var, self.n_bit[i], self.bound[i][0], self.bound[i][1]))
            bits += _code
        return bits

    def crossover_type0(self, p1, p2, p_c=None):
        """
        point cross-over operator

        Parameters
        ----------
        p1 : array
            parent #1.
        p2 : array
            parent #2.
        p_c : float, optional
            probability of cross-over. The default is None.

        Returns
        -------
        chrom1 : array
            child #1.
        chrom2 : array
            child #2.

        """

        def make_chroms(p1=p1, p2=p2, p_c=p_c):
            if p_c is None:
                p_c = self.p_c

            chrom1 = p1.copy()
            chrom2 = p2.copy()
            if np.random.rand() < p_c:
                split_pos = np.random.randint(0, p1.size)
                chrom1[split_pos:] = p2[split_pos:]
                chrom2[split_pos:] = p1[split_pos:]

            return chrom1, chrom2

        chrom1, chrom2 = make_chroms()
        _ec1 = self.decode_entire_chrom(np.array(chrom1))
        _lcnfrs_1, _ = self._variables2cnfrs(_ec1)
        _ec2 = self.decode_entire_chrom(np.array(chrom2))
        _lcnfrs_2, _ = self._variables2cnfrs(_ec2)

        # make out of box check
        while self._out_of_box_check(_lcnfrs_1) or self._out_of_box_check(_lcnfrs_2):
            chrom1, chrom2 = make_chroms()
            _ec1 = self.decode_entire_chrom(np.array(chrom1))
            _lcnfrs_1, _ = self._variables2cnfrs(_ec1)
            _ec2 = self.decode_entire_chrom(np.array(chrom2))
            _lcnfrs_2, _ = self._variables2cnfrs(_ec2)

        return chrom1, chrom2

    def crossover(self, p1, p2, p_c=None):
        """
        point cross-over operator

        Parameters
        ----------
        p1 : array
            parent #1.
        p2 : array
            parent #2.
        p_c : float, optional
            probability of cross-over. The default is None.

        Returns
        -------
        chrom1 : array
            child #1.
        chrom2 : array
            child #2.

        """

        def make_chroms(p1=p1, p2=p2, p_c=p_c):
            if p_c is None:
                p_c = self.p_c

            chrom1 = p1.copy()
            chrom2 = p2.copy()
            if np.random.rand() < p_c:
                split_pos = np.random.randint(0, p1.size)
                chrom1[split_pos:] = p2[split_pos:]
                chrom2[split_pos:] = p1[split_pos:]

            return chrom1, chrom2

        chrom1, chrom2 = make_chroms()
        _ec1 = self.decode_entire_chrom(np.array(chrom1))
        _lcnfrs_1, _ = self._variables2cnfrs(_ec1)
        _ec2 = self.decode_entire_chrom(np.array(chrom2))
        _lcnfrs_2, _ = self._variables2cnfrs(_ec2)

        time = 0

        # make out of box check
        while self._out_of_box_check(_lcnfrs_1) or self._out_of_box_check(_lcnfrs_2):
            chrom1, chrom2 = make_chroms()
            _ec1 = self.decode_entire_chrom(np.array(chrom1))
            _lcnfrs_1, _ = self._variables2cnfrs(_ec1)
            _ec2 = self.decode_entire_chrom(np.array(chrom2))
            _lcnfrs_2, _ = self._variables2cnfrs(_ec2)
            time = time + 1
            if time > 10:
                return p1, p2

        return chrom1, chrom2

    def mutate(self, chrom, p_m=None):
        """
        mutation operator

        Parameters
        ----------
        chrom : array
            chromosome.
        p_m : float, optional
            probability of mutation. The default is None.

        Returns
        -------
        chrom : array
            chrom after applying the operator.
        """

        def make_chrom(chrom=chrom, p_m=p_m):
            if p_m is None:
                p_m = self.p_m
            chrom = chrom.copy()
            for sn, bit in enumerate(chrom):
                if np.random.rand() < p_m:
                    chrom[sn] = 1 - bit
            return chrom

        chrom1 = make_chrom()
        _ec1 = self.decode_entire_chrom(np.array(chrom1))
        _lcnfrs_1, _ = self._variables2cnfrs(_ec1)

        _ntry = 1
        while self._out_of_box_check(_lcnfrs_1) and _ntry < 10:
            chrom1 = make_chrom()
            _ec1 = self.decode_entire_chrom(np.array(chrom1))
            _lcnfrs_1, _ = self._variables2cnfrs(_ec1)
            _ntry += 1

        return chrom1

    def print_pop(self):
        """
        printing the population
        """
        for chrom in self.chrom_pop:
            print(chrom)
