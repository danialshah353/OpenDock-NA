import time
import os, sys
import argparse
import torch
import shutil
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
from opendock.scorer.RLdock_score import RLdockSF
from opendock.scorer.onionnet_sfct import OnionNetSFCTSF
# from opendock.scorer.rtmscore import RtmscoreExtSF
from opendock.scorer.zPoseRanker import zPoseRankerSF
from opendock.scorer.deeprmsd import DeepRmsdSF, CNN, DRmsdVinaSF

from opendock.core.conformation import ReceptorConformation
from opendock.core.conformation import LigandConformation
from opendock.core.clustering import BaseCluster
from opendock.core.io import write_ligand_traj, generate_new_configs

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
    # 'cg': cg_minimizer,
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

    # parser.add_argument("--minimizer", default="adam", type=str,
    #                     help="The minimization method.")
    args = parser.parse_args()

    if len(sys.argv) < 2:
        parser.print_help()
        sys.exit(0)

    return args

def worker(cpu_core_index, args, ligand, receptor, sf,init_lig_cnfrs, init_recp_cnfrs,xyz_center, box_sizes, sampler,
               num_samples, results_cnfrs, results_scores, process_id,ntasks,len_cnfrs):

        total_cpu_cores = os.cpu_count()
        # 构建要绑定的CPU核心列表
        cpu_core_list = list(range(cpu_core_index, cpu_core_index + 5))
        # 确保不超过实际CPU核心总数
        cpu_core_list = [core_index % total_cpu_cores for core_index in cpu_core_list]

        #pid = os.getpid()
        #print('pid',pid)
        #cpu_affinity = os.sched_getaffinity(0)
        #print("CPU Affinity:", cpu_affinity)
        os.sched_setaffinity(0, [cpu_core_index])  # 设置当前进程的CPU亲和性
        #cpu_affinity = os.sched_getaffinity(0)
        #print("CPU Affinity:", cpu_affinity)
        is_a_success_sampling=False
        torlence=0    #set max restart samping times
        while not is_a_success_sampling and torlence<5:
          print("current torlence:",torlence)
          temp_cnfrs = []
          for i in range(ntasks):
            ligand_temp, receptor.cnfrs_ = sampler._random_move(init_lig_cnfrs, init_recp_cnfrs)
            temp_cnfrs = np.concatenate((temp_cnfrs, ligand_temp[0].detach().numpy()[0]))

          ligand.cnfrs_ = temp_cnfrs
          ligand.cnfrs_ = [torch.Tensor(ligand.cnfrs_.reshape(ntasks, len_cnfrs)).requires_grad_(True)]
          #print('初始化ligand向量', ligand.cnfrs_)
          #print('初始化receptor向量', receptor.cnfrs_)
          sampler = samplers[args.sampler][0](ligand, receptor, sf,
                                            box_center=xyz_center,
                                            box_size=box_sizes,
                                            ntasks=ntasks,
                                            minimizer=minimizers[args.minimizer],
                                            early_stop_tolerance=18
                                            )
          print(f"[INFO] {args.sampler} Round #{process_id}")
          is_a_success_sampling=sampler.sampling(num_samples)
          #is_a_success_sampling=True
          torlence+=1
        #sampler.sampling(1000)
        sorted_pairs = sorted(zip(sampler.ligand_scores_history_, sampler.ligand_cnfrs_history_), key=lambda pair: pair[0])
        res = sorted_pairs[:10]
        #res=sorted_pairs
        last_20_elements = [
            (score_element, cnfrs_element)
            for score_element, cnfrs_element in res
        ]
        score = [item[0] for item in last_20_elements]
        cnfrs = [item[1] for item in last_20_elements]
        print("first score:",score[0])
        results_cnfrs += cnfrs
        results_scores += score
        # results_cnfrs += sampler.ligand_cnfrs_history_
        # results_scores += sampler.ligand_scores_history_


def clustering(cpu_core_index,collected_cnfrs,collected_scores,ligand,new_results_cnfrs, new_results_scores):
    os.sched_setaffinity(0, [cpu_core_index])  # Set CPU affinity for the current process
    cluster = BaseCluster(collected_cnfrs,
                          None,
                          collected_scores,
                          ligand, 1)
    _scores, _cnfrs_list, _ = cluster.clustering(num_modes=10)
    new_results_cnfrs += _cnfrs_list
    new_results_scores += _scores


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
  # name = ["4mc_", "8mc_", "16mc_", "32mc_", "pso_", "ga_"]
  #name = ["4mc_", "8mc_", "pso_", "ga_"]
  # name=['pso_']
  name = ['32mc_']
  # define a flexible ligand object
  line = configs['ligand'][:-17]  # redocking
  #line, _ = os.path.splitext(configs['ligand'])
  #line = configs['ligand'][:-22]  # crossdocking
  for ni in range(len(name)):
   _rescores = []
   for i in range(0,10):
    #print(configs['ligand'])
    #print(line)
    configs['ligand']=line+ f"/vina_16mc_out_{i + 1}.pdbqt"
    #configs['ligand'] = line + "t.pdbqt"
    
    if not os.path.exists(configs['ligand']):
        print( configs['ligand'])
        break
    print(configs['ligand'])
    try:
       ligand = LigandConformation(configs['ligand'])
    except:
       continue
    ligand.ligand_center[0][0] = xyz_center[0]
    ligand.ligand_center[0][1] = xyz_center[1]
    ligand.ligand_center[0][2] = xyz_center[2]
    processed_receptor = configs['receptor']
    #processed_receptor = configs['receptor']
    receptor = ReceptorConformation(processed_receptor,
                                    torch.Tensor(xyz_center).reshape((1, 3)),
                                    init_lig_heavy_atoms_xyz=ligand.init_lig_heavy_atoms_xyz,
                                    )

    init_lig_cnfrs = [torch.Tensor(ligand.init_cnfrs.detach().numpy())]
    init_recp_cnfrs = receptor.init_cnfrs

    time_init = time.time()
    # define scoring function,m
    sf = VinaSF(receptor=receptor, ligand=ligand)
    #minimizer_sf=DeepRmsdSF(receptor=receptor, ligand=ligand)

    args.scorer = 'rlscore'
    scorer = scorers[args.scorer](receptor=receptor, ligand=ligand)
    RLdockSF_score = scorer.scoring().detach().numpy().ravel()[0] * 1.0
    print(f"rl_score{i+1}：",RLdockSF_score)
    #print(f"score-{i+1}:",_s)
    
    _rescores.append([RLdockSF_score, f"vina_16mc_out_{i + 1}.pdbqt"])



 
   sorted_scores_cnfrs = list(sorted(_rescores, key=lambda x: x[0]))
   _scores_deeprmsd = [x[0] for x in sorted_scores_cnfrs]
   _cnfrs_list = [x[1] for x in sorted_scores_cnfrs]
   print("rlscore", _scores_deeprmsd)
   #print(_cnfrs_list)
   for i,value in enumerate(_cnfrs_list):
    filename_vina = os.path.join(line,value)
    rl_filename = os.path.join(line,  f"rlscore_resort_vina_16mc_out_{i + 1}.pdbqt")
    shutil.copy(filename_vina, rl_filename)

  


if __name__ == '__main__':
    main()

