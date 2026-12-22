import time
import os, sys
import argparse
import torch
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
from opendock.scorer.RLdock_score import RLdockSF
from opendock.scorer.onionnet_sfct import OnionNetSFCTSF
# from opendock.scorer.rtmscore import RtmscoreExtSF
from opendock.scorer.zPoseRanker import zPoseRankerSF
from opendock.scorer.deeprmsd import DeepRmsdSF, CNN, DRmsdVinaSF

from opendock.core.conformation import ReceptorConformation
from opendock.core.conformation import LigandConformation
from opendock.core.clustering import BaseCluster
from opendock.core.io import write_ligand_traj, generate_new_configs
import ast
samplers = {
    # sampler, number of sampling steps (per heavy atom)
    "ga": [GeneticAlgorithmSampler, 10],
    "bo": [BayesianOptimizationSampler, 20],
    "mc": [MonteCarloSampler, 100],
    "pso": [ParticleSwarmOptimizer, 10],
}

scorers = {
    "vina": VinaSF,
    "rlscore": RLdockSF,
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
    parser.add_argument("--scorer", default="rlscore", type=str,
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
        
    if False:
        ligand=configs['ligand']
        receptor=configs['receptor']
        # 获取文件名（去除扩展名）
        ligand_base, _ = os.path.splitext(ligand)
        ligand_base=ligand_base.split('/')[:-1]
        ligand_base_0="/".join(ligand_base)+'/'
        print("ligand_base",ligand_base_0)
        

        ligand_base =ligand_base_0+"ligand_random"
        receptor_base = ligand_base_0+"rec"
        # ligand_base ="ligand_random"
        # receptor_base ="rec"

        # 构建相应的文件路径
        configs['ligand'] = ligand_base + '_Hq_chimera.pdbqt'
       
        configs['receptor'] = receptor_base + '_Hq_chimera.pdbqt'
        print(" configs['ligand'] ", configs['ligand'])
        print(" configs['receptor'] ", configs['receptor'])
        
        if False:
            ligand=configs['ligand']
            ligand = os.path.join(os.path.dirname(ligand), "ligand_random.pdbqt")
            receptor=configs['receptor']
            ligand_base, _ = os.path.splitext(ligand)
            receptor_base, _ = os.path.splitext(receptor)
            
            # 构建相应的文件路径
            #ligand_q_h_temp = ligand_base + '_q_h.mol2'
            configs['ligand'] = ligand_base + '_random_Hq.pdbqt'
            
            #receptor_q_h_temp = receptor_base + '_q_h.mol2'
            configs['receptor'] = receptor_base + '_Hq.pdbqt'
            print(" configs['ligand'] ", configs['ligand'])
            print(" configs['receptor'] ", configs['receptor'])
        #exit()
        
    if False:
        ligand=configs['ligand']
        receptor=configs['receptor']
         
        ligand_base = os.path.join(os.path.dirname(ligand), "ligand_random.pdbqt")
        configs['ligand'] = ligand_base
        print("ligand_base", ligand_base)
        
        #exit()
        
    if False:
        ligand=configs['ligand']
        receptor=configs['receptor']
        ligand_base, _ = os.path.splitext(ligand)
        receptor_base, _ = os.path.splitext(receptor)
        
        # 构建相应的文件路径
        #ligand_q_h_temp = ligand_base + '_q_h.mol2'
        configs['ligand'] = ligand_base + '_q_h.pdbqt'
        
        #receptor_q_h_temp = receptor_base + '_q_h.mol2'
        configs['receptor'] = receptor_base + '_q_h.pdbqt'

    # define a flexible ligand object
    ligand = LigandConformation(configs['ligand'])
    ligand.ligand_center[0][0] = xyz_center[0]
    ligand.ligand_center[0][1] = xyz_center[1]
    ligand.ligand_center[0][2] = xyz_center[2]
    
    receptor = ReceptorConformation(configs['receptor'],
                                    torch.Tensor(xyz_center).reshape((1, 3)),
                                    init_lig_heavy_atoms_xyz=ligand.init_lig_heavy_atoms_xyz,
                                    )
    #exit()
    # receptor.init_sidechain_cnfrs(box_sizes[0] / 2.0)
    # print("Sidechain cnfrs", receptor.cnfrs_)
    init_lig_cnfrs = [torch.Tensor(ligand.init_cnfrs.detach().numpy())]
    

    time_init = time.time()
    # define scoring function,m
    # sf = VinaSF(receptor=receptor, ligand=ligand)
    sf = RLdockSF(receptor=receptor, ligand=ligand)

    # collected_cnfrs = []
    # collected_scores = []
    # sampler = samplers[args.sampler][0](ligand, receptor, sf,
    #                                     box_center=xyz_center,
    #                                     box_size=box_sizes,
    #                                     minimizer=minimizers[args.minimizer],
    #                                     )
    # len_cnfrs = len(init_lig_cnfrs[0][0])
    # configs['tasks'] = 32
    # for i in range(configs['tasks']):
    #     temp_cnfrs = []
    #     for i in range(1):
    #         ligand_temp, receptor.cnfrs_ = sampler._random_move(init_lig_cnfrs, receptor.init_cnfrs)
    #         temp_cnfrs = np.concatenate((temp_cnfrs, ligand_temp[0].detach().numpy()[0]))
    #
    #     ligand.cnfrs_ = temp_cnfrs
    #     ligand.cnfrs_ = [torch.Tensor(ligand.cnfrs_.reshape(1, len_cnfrs)).requires_grad_(True)]
    #     # ligand.cnfrs_, receptor.cnfrs_ = sampler._random_move(init_lig_cnfrs, receptor.init_cnfrs)
    #     # ligand.cnfrs_, receptor.cnfrs_ = ligand.init_cnfrs, receptor.init_cnfrs
    #     sampler = samplers[args.sampler][0](ligand, receptor, sf,
    #                                         box_center=xyz_center,
    #                                         box_size=box_sizes,
    #                                         minimizer=minimizers[args.minimizer],
    #                                         )
    #     print(f"[INFO] {args.sampler} Round #{i}")
    #     # print('samplers[args.sampler][1] * ligand.number_of_heavy_atoms:',samplers[args.sampler][1] * ligand.number_of_heavy_atoms)
    #     # sampler.sampling(samplers[args.sampler][1] * ligand.number_of_heavy_atoms)
    #     sampler.sampling(20)
    #     collected_cnfrs += sampler.ligand_cnfrs_history_
    #     collected_scores += sampler.ligand_scores_history_
    # time_sample = time.time()

    # 打开文件,读取收集数据
    collected_cnfrs = []
    collected_scores = []
    #input_file_path = "all_lists.txt"
    out_path = configs['out']
    print("out_path", out_path)
    input_file_path = os.path.join(out_path, "16mc_all_lists.txt")
    print("input_file_path", input_file_path)

    with open(input_file_path, "r") as file:
        for line in file:
            #print("line",line)
            split_data = line.split(" ", 1)
            float_value = float(split_data[0])
            list_value = ast.literal_eval(split_data[1])
            collected_scores += [float_value]
            collected_cnfrs += [torch.tensor([list_value])]
            #print(" float_value", float_value)
            #print(" list_value", list_value)
            #print("torch.tensor([list_value])",torch.tensor([list_value]))

            # data = ast.literal_eval(line.strip())
            # data=line
            # data_list.append(data)
            #vectors.append(np.array(vector))
            # 处理读取的数据
    # for data in data_list:
    #         # 示例：输出第一个元素和第二个元素的 tensor 数据
    #         print("First Element:", data[0])
    #         print("Second Element (Tensor):", torch.tensor(data[1]))
    #         collected_scores += data[0]
    #         collected_cnfrs += torch.tensor(data[1])
    #
    #         # 如果需要进一步处理 tensor 数据，可以将其转换为 NumPy 数组
    #         tensor_data = np.array(data[1])
    #         print("Tensor Data (NumPy Array):", tensor_data)


            # 清空文件
    with open(input_file_path, "w") as file:
        pass




    #print(' collected_cnfrs:',len(collected_cnfrs))
    #print('  collected_scores:', len(collected_scores))
    #exit()
    print("[INFO] Number of collected conformations: ", len(collected_cnfrs))
    # make clustering
    cluster = BaseCluster(collected_cnfrs,
                          None,
                          collected_scores,
                          ligand, 1)
    _scores, _cnfrs_list, _ = cluster.clustering(num_modes=20)
    print("_scores:", len(_scores))
    _cnfrs_list_copy = _cnfrs_list.copy()
    _cnfrs_list_copy1 = _cnfrs_list.copy()
    _cnfrs_list_copy2 = _cnfrs_list.copy()
    time_cluster = time.time()

    # final scoring and ranking
    _rescores = []
    # args.scorer = 'deeprmsd'
    # print("Post processing scorer:", args.scorer)
    # post process use vina
    args.scorer = 'rlscore'
    for _cnfrs in _cnfrs_list:
        _cnfrs = torch.tensor(_cnfrs.detach().numpy() * 1.0)
        ligand.cnfrs_, receptor.cnfrs_ = [_cnfrs, ], None
        ligand.cnfr2xyz([_cnfrs])
        # scorer = scorers[args.scorer](receptor=receptor, ligand=ligand)
        # using deeprmsd post processing
        scorer = scorers[args.scorer](receptor=receptor, ligand=ligand)
        # print("Post processing scorer:", args.scorer)
        _s = scorer.scoring().detach().numpy().ravel()[0] * 1.0
        _rescores.append([_s, _cnfrs])
    time_scoring = time.time()

    sorted_scores_cnfrs = list(sorted(_rescores, key=lambda x: x[0]))
    _scores_vina = [x[0] for x in sorted_scores_cnfrs]
    _cnfrs_list_vina = [x[1] for x in sorted_scores_cnfrs]
    print("High_rLscore", _scores_vina)

    # save traj
    try:
        os.makedirs(configs['out'], exist_ok=True)
    except:
        pass

    write_ligand_traj(_cnfrs_list_vina, ligand,
                      os.path.join(configs['out'], 'idock_cystal_24mc_vina-rllow_rlhigh.pdbqt'),
                      information={"High_rLScore": _scores_vina},
                      )
    

    _rescores = []
    # post process use deeprmsd
    args.scorer = 'vina'
    # print("Post processing scorer:", args.scorer)
    for _cnfrs in _cnfrs_list_copy:
        _cnfrs = torch.tensor(_cnfrs.detach().numpy() * 1.0)
        ligand.cnfrs_, receptor.cnfrs_ = [_cnfrs, ], None
        ligand.cnfr2xyz([_cnfrs])
        # scorer = scorers[args.scorer](receptor=receptor, ligand=ligand)
        # using deeprmsd post processing
        scorer = scorers[args.scorer](receptor=receptor, ligand=ligand)
        # print("Post processing scorer:", args.scorer)
        _s = scorer.scoring().detach().numpy().ravel()[0] * 1.0
        _rescores.append([_s, _cnfrs])

    sorted_scores_cnfrs = list(sorted(_rescores, key=lambda x: x[0]))
    _scores_deeprmsd = [x[0] for x in sorted_scores_cnfrs]
    _cnfrs_list_deeprmsd = [x[1] for x in sorted_scores_cnfrs]
    print("vina+low_rlscore:", _scores_deeprmsd)

    # save traj
    try:
        os.makedirs(configs['out'], exist_ok=True)
    except:
        pass

    write_ligand_traj(_cnfrs_list_deeprmsd, ligand,
                      os.path.join(configs['out'], 'idock_cystal_24mc_vina-rllow.pdbqt'),
                      information={"Vina_lowRLScore": _scores_deeprmsd},
                      )
    exit()

    time_end = time.time()
    print("total time:", (time_end - time_begin) / 60)

    _rescores = []
    # post process use deeprmsd+vina
    args.scorer = "rmsd-vina"
    # print("Post processing scorer:", args.scorer)
    for _cnfrs in _cnfrs_list_copy1:
        _cnfrs = torch.tensor(_cnfrs.detach().numpy() * 1.0)
        ligand.cnfrs_, receptor.cnfrs_ = [_cnfrs, ], None
        ligand.cnfr2xyz([_cnfrs])
        # scorer = scorers[args.scorer](receptor=receptor, ligand=ligand)
        # using deeprmsd post processing
        scorer = scorers[args.scorer](receptor=receptor, ligand=ligand)
        # print("Post processing scorer:", args.scorer)
        _s = scorer.scoring().detach().numpy().ravel()[0] * 1.0
        _rescores.append([_s, _cnfrs])

    sorted_scores_cnfrs = list(sorted(_rescores, key=lambda x: x[0]))
    _scores_deeprmsd_vina = [x[0] for x in sorted_scores_cnfrs]
    _cnfrs_list_deeprmsd_vina = [x[1] for x in sorted_scores_cnfrs]
    print("deeprmsd+vina:", _scores_deeprmsd_vina)

    # save traj
    try:
        os.makedirs(configs['out'], exist_ok=True)
    except:
        pass

    write_ligand_traj(_cnfrs_list_deeprmsd_vina, ligand,
                      os.path.join(configs['out'], '16mc_output_clusters_sort=deeprmsd_vina.pdbqt'),
                      information={"DeepRmsd-vinaScore": _scores_deeprmsd_vina},
                      )
    
    
    _rescores = []
    # post process use deeprmsd+vina
    args.scorer = "rmsd-vina"
    # print("Post processing scorer:", args.scorer)
    for _cnfrs in _cnfrs_list_copy2:
        _cnfrs = torch.tensor(_cnfrs.detach().numpy() * 1.0)
        ligand.cnfrs_, receptor.cnfrs_ = [_cnfrs, ], None
        ligand.cnfr2xyz([_cnfrs])
        # scorer = scorers[args.scorer](receptor=receptor, ligand=ligand)
        # using deeprmsd post processing
        scorer = scorers[args.scorer](receptor=receptor, ligand=ligand,weight_alpha=0.5)
        # print("Post processing scorer:", args.scorer)
        _s = scorer.scoring().detach().numpy().ravel()[0] * 1.0
        _rescores.append([_s, _cnfrs])

    sorted_scores_cnfrs = list(sorted(_rescores, key=lambda x: x[0]))
    _scores_deeprmsd_vina = [x[0] for x in sorted_scores_cnfrs]
    _cnfrs_list_deeprmsd_vina = [x[1] for x in sorted_scores_cnfrs]
    print("deeprmsd+vina-0.5:", _scores_deeprmsd_vina)

    # save traj
    try:
        os.makedirs(configs['out'], exist_ok=True)
    except:
        pass

    write_ligand_traj(_cnfrs_list_deeprmsd_vina, ligand,
                      os.path.join(configs['out'], '16mc_output_clusters_sort=deeprmsd_vina-0.5.pdbqt'),
                      information={"DeepRmsd-vinaScore": _scores_deeprmsd_vina},
                      )

    time_end = time.time()
    print("total time:", (time_end - time_begin) / 60)


if __name__ == '__main__':
    main()

