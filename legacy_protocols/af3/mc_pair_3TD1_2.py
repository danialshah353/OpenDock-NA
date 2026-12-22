import time
import os, sys
import argparse
import torch
import math
import numpy as np
# sampler
# from opendock.scorer.xscore import XscoreSF
from opendock.sampler.bayesian import BayesianOptimizationSampler
from opendock.sampler.monte_carlo import MonteCarloSampler
from opendock.sampler.particle_swarm import ParticleSwarmOptimizer
from opendock.sampler.ga import GeneticAlgorithmSampler
from opendock.sampler.minimizer import adam_minimizer, lbfgs_minimizer, sgd_minimizer
# scorer
from opendock.scorer.vina import VinaSF
from opendock.scorer.onionnet_sfct import OnionNetSFCTSF
# from opendock.scorer.rtmscore import RtmscoreExtSF
from opendock.scorer.zPoseRanker import zPoseRankerSF
from opendock.scorer.deeprmsd import DeepRmsdSF, CNN, DRmsdVinaSF

from opendock.core.conformation import ReceptorConformation
from opendock.core.conformation import LigandConformation
from opendock.core.clustering import BaseCluster
from opendock.core.io import write_ligand_traj, generate_new_configs
from opendock.scorer.constraints import DistanceConstraintSF,DistanceMatrixConstraintSF,Alphafold3_DistanceConstraintSF
from opendock.scorer.hybrid import HybridSF
from opendock.core.asl import AtomSelection

samplers = {
    # sampler, number of sampling steps (per heavy atom)
    "ga": [GeneticAlgorithmSampler, 10],
    "bo": [BayesianOptimizationSampler, 20],
    "mc": [MonteCarloSampler, 100],
    "pso": [ParticleSwarmOptimizer, 10],
}

scorers = {
    "vina": VinaSF,
    "deeprmsd": DeepRmsdSF,
    "rmsd-vina": DRmsdVinaSF,
    "sfct": OnionNetSFCTSF,
    #    "rtm": RtmscoreExtSF,
    "zranker": zPoseRankerSF,
    #    "xscore": XscoreSF
}

minimizers = {
    "lbfgs": lbfgs_minimizer,
    "adam": adam_minimizer,
    "sgd": sgd_minimizer,
    "none": None,
}


def argument():
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", dest="config", default="vina.config", type=str,
                        help="Configuration file.")
    parser.add_argument("--scorer", default="vina", type=str,
                        help="The scoring functhon name.")
    parser.add_argument("--sampler", default="mc", type=str,
                        help="The sampler method.")
    parser.add_argument("--minimizer", default="adam", type=str,
                        help="The minimization method.")
    args = parser.parse_args()

    if len(sys.argv) < 2:
        parser.print_help()
        sys.exit(0)

    return args


def main():
    time_begin = time.time()
    args = argument()
    configs = generate_new_configs(args.config, None)
    print('args:', args)
    print('configs:', configs)
    # box information
    xyz_center = float(configs['center_x']), \
        float(configs["center_y"]), float(configs["center_z"])
    box_sizes = float(configs['size_x']), \
        float(configs['size_y']), float(configs['size_z'])

    temp=configs['ligand'].split('/')[-1]
    configs['ligand']=configs['ligand'][:-(len(temp))]+'ligand_random.pdbqt'

    # define a flexible ligand object
    ligand = LigandConformation(configs['ligand'])
    ligand.ligand_center[0][0] = xyz_center[0]
    ligand.ligand_center[0][1] = xyz_center[1]
    ligand.ligand_center[0][2] = xyz_center[2]
    receptor = ReceptorConformation(configs['receptor'],
                                    torch.Tensor(xyz_center).reshape((1, 3)),
                                    init_lig_heavy_atoms_xyz=ligand.init_lig_heavy_atoms_xyz,
                                    )

    # receptor.init_sidechain_cnfrs(box_sizes[0] / 2.0)
    # print("Sidechain cnfrs", receptor.cnfrs_)
    init_lig_cnfrs = [torch.Tensor(ligand.init_cnfrs.detach().numpy())]
    init_recp_cnfrs = receptor.init_cnfrs

    time_init = time.time()
    # define scoring function,m
    sf = VinaSF(receptor=receptor, ligand=ligand)

    collected_cnfrs = []
    collected_scores = []
    sampler = samplers[args.sampler][0](ligand, receptor, sf,
                                        box_center=xyz_center,
                                        box_size=box_sizes,
                                        minimizer=minimizers[args.minimizer],
                                        )
    len_cnfrs = len(init_lig_cnfrs[0][0])
    #configs['tasks'] = 1
    num_samples = samplers[args.sampler][1] * ligand.number_of_heavy_atoms

    #set constraint
    asl = AtomSelection(molecule=ligand)
    indices_l = asl.select_atom(atomnames=
    ['O53','O62','C53','O11','O51','C83','C62','O41','C22','O52','C11','C61','C41','C21','C52'])
    print("indices_l",indices_l)

    indices_l= [29, 22, 28, 9, 15, 27, 5, 18, 1, 8, 10, 19, 13, 11, 4]

    matrix=[[11.067000389099121, 9.345000267028809, 9.654999732971191],
            [10.541000366210938, 7.7220001220703125, 7.9720001220703125],
            [11.564000129699707, 8.361000061035156, 10.583000183105469],
            [6.183000087738037, 5.701000213623047, 8.26200008392334],
            [4.139999866485596, 6.52400016784668, 9.03499984741211],
            [13.508000373840332, 6.956999778747559, 11.3149995803833],
            [9.222999572753906, 7.76800012588501, 7.436999797821045],
            [2.4059998989105225, 3.3429999351501465, 8.404000282287598],
            [7.880000114440918, 7.311999797821045, 5.366000175476074],
            [8.312000274658203, 7.159999847412109, 9.567999839782715],
            [5.438000202178955, 6.046000003814697, 9.413000106811523],
            [2.052000045776367, 6.239999771118164, 7.848999977111816],
            [3.1510000228881836, 4.316999912261963, 9.152000427246094],
            [5.298999786376953, 4.813000202178955, 10.27400016784668],
            [8.357000350952148, 6.7729997634887695, 8.196999549865723]]



    #print(indices_l, ligand.dataframe_ha_.head())
    print(indices_l, ligand.dataframe_ha_.iloc[16])

    # constraints
    cnstr = Alphafold3_DistanceConstraintSF(ligand=ligand,
                                 grpB_ha_indices=indices_l,
                                 input_matrix=matrix,
                                 constraint='wall',
                                 bounds=[0, 0]
                                 )
    print(cnstr.scoring())
    #exit()




    # vina scoring function
    sf1 = VinaSF(receptor, ligand)
    vs = sf1.scoring()
    print("Vina Score ", vs)

    # combined scoring function
    sf = HybridSF(receptor, ligand, scorers=[sf1, cnstr], weights=[0.4, 0.6])
    vs = sf.scoring()
    print("HybridSF Score ", vs)




    print('MC sampling total step：', num_samples)
    ntasks=1
    # Referring to idock, increase the number of MCs and reduce the number of MC steps. The default setting is 1000
    times=configs['tasks']
    times= 8 #default
    num_processes = math.ceil(times * num_samples / 30)
    num_samples = 30  # default MC step

    # num_processes=2
    # num_samples=2
    print('reset MC sample step：', num_samples)
    print('reset MC sample times：', num_processes * ntasks)

    init_cnfrs = []
    for i in range(math.ceil(num_processes / 24)):
        lcnfr, rcnfr = sampler._random_move(init_lig_cnfrs, init_recp_cnfrs)
        init_cnfrs.append([lcnfr, rcnfr])
    print("init_cnfrs", init_cnfrs)

    for i in range(math.ceil(num_processes /24)):
        temp_cnfrs = []
        for _ in range(1):
            ligand_temp = init_cnfrs[i][0]
            receptor.cnfrs_ = init_cnfrs[i][1]
            temp_cnfrs = np.concatenate((temp_cnfrs, ligand_temp[0].detach().numpy()[0]))

        ligand.cnfrs_ = temp_cnfrs
        ligand.cnfrs_ = [torch.Tensor(ligand.cnfrs_.reshape(1, len_cnfrs)).requires_grad_(True)]
        # ligand.cnfrs_, receptor.cnfrs_ = sampler._random_move(init_lig_cnfrs, receptor.init_cnfrs)
        # ligand.cnfrs_, receptor.cnfrs_ = ligand.init_cnfrs, receptor.init_cnfrs
        sampler = samplers[args.sampler][0](ligand, receptor, sf,
                                            box_center=xyz_center,
                                            box_size=box_sizes,
                                            minimizer=minimizers[args.minimizer],
                                            )

        # --------------------------------------------------test
        print("cnstr", cnstr.ligand.cnfrs_)
        print("bound",cnstr.bounds_)
        print(cnstr.scoring())
        # vina scoring function
        #sf1 = VinaSF(receptor, ligand)
        vs = sf1.scoring()
        print("Vina Score ", vs)

        # combined scoring function
        #sf = HybridSF(receptor, ligand, scorers=[sf1, cnstr], weights=[0.5, 0.5])
        vs = sf.scoring()
        print("HybridSF Score ", vs)
        # ------------------------------------------------------
        print(f"[INFO] {args.sampler} Round #{i}")
        # print('samplers[args.sampler][1] * ligand.number_of_heavy_atoms:',samplers[args.sampler][1] * ligand.number_of_heavy_atoms)
        # sampler.sampling(samplers[args.sampler][1] * ligand.number_of_heavy_atoms)
        sampler.sampling(num_samples)
        collected_cnfrs += sampler.ligand_cnfrs_history_
        collected_scores += sampler.ligand_scores_history_
    time_sample = time.time()
    #exit()

    print(' collected_cnfrs:', len(collected_cnfrs))
    print('  collected_scores:', len(collected_scores))
    print("[INFO] Number of collected conformations: ", len(collected_cnfrs))
    # make clustering
    cluster = BaseCluster(collected_cnfrs,
                          None,
                          collected_scores,
                          ligand, 1)
    _scores, _cnfrs_list, _ = cluster.clustering(num_modes=20)
    print("_scores",len(_scores))

    time_cluster = time.time()

    # final scoring and ranking
    _rescores = []
    _data = []
    for _cnfrs in _cnfrs_list:
        _cnfrs = torch.tensor(_cnfrs.detach().numpy() * 1.0)
        ligand.cnfrs_, receptor.cnfrs_ = [_cnfrs, ], None
        ligand.cnfr2xyz([_cnfrs])
        scorer = scorers[args.scorer](receptor=receptor, ligand=ligand)
        _s = scorer.scoring().detach().numpy().ravel()[0] * 1.0
        _rescores.append([_s, _cnfrs])
        _data.append([_s, _cnfrs.detach().numpy().tolist()[0]])
    time_scoring = time.time()

    sorted_scores_cnfrs = list(sorted(_rescores, key=lambda x: x[0]))
    _scores = [x[0] for x in sorted_scores_cnfrs]
    _cnfrs_list = [x[1] for x in sorted_scores_cnfrs]
    time_end = time.time()


    out_path = configs['out']
    print("out_path",out_path)


    file_path = os.path.join(out_path, "8mc_costr_mc_all_lists_2.txt")
    with open(file_path, "a") as file:
        for x in _data:
            file.write(" ".join(map(str, x)) + "\n")

    exit()
    _data = []
    _data.append([configs['receptor'].split('/')[-2], "number_of_heavy_atoms:", ligand.number_of_heavy_atoms,
                  "number_of_activate_bond:", len_cnfrs - 6, "time(min):", (time_end - time_begin) / 60, "time(s):",
                  (time_end - time_begin)])

    out_path = "./local_inputs/redocking_result"
    print("out_path", out_path)

    # 使用 os.path.join 构建文件的完整路径
    file_path = os.path.join(out_path, "costr_4mc_time_16cpu.txt")
    # with open(file_path, "a") as file:
    #     # 将列表转换为字符串并写入文件
    #     for x in _data:
    #         file.write(" ".join(map(str, x)) + "\n")


if __name__ == '__main__':
    main()