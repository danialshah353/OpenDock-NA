import csv
import hashlib
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from opendock.core.conformation import LigandConformation, ReceptorConformation
from opendock.core.io import write_ligand_traj
from opendock.sampler.minimizer import adam_minimizer
from opendock.sampler.monte_carlo import MonteCarloSampler
from opendock.scorer.vina import VinaSF

def main(row, dest, preflight):
    source = Path(row['source'])
    name = source.name
    config = dict(line.split('=', 1) for line in (source/'vina.config').read_text().splitlines() if '=' in line)
    config = {key.strip(): value.strip() for key, value in config.items()}
    center, size = ([float(config[f'{key}_{axis}']) for axis in 'xyz'] for key in ['center', 'size'])
    ligand_file = source / (f'{name}_ligand.pdbqt' if row['start']=='Crystal' else 'ligand_random.pdbqt')
    receptor_file = source / f'{name}_receptor.pdbqt'
    reference = source / f'{name}_ligand.pdb'
    for path in (ligand_file, receptor_file, reference):
        if not path.is_file(): raise FileNotFoundError(path)

    lig = LigandConformation(str(ligand_file))
    lig.ligand_center[0] = torch.tensor(center)
    initial = lig.init_cnfrs.detach().clone()
    # These RL-specific caches are unused by VinaSF.
    ReceptorConformation.get_rb0_and_cal_pol_vector = ReceptorConformation.get_atom_radius
    ReceptorConformation.set_rw_position_vector = lambda self: None
    rec = ReceptorConformation(str(receptor_file),torch.tensor([center]),init_lig_heavy_atoms_xyz=lig.init_lig_heavy_atoms_xyz)
    sf = VinaSF(rec,lig)
    multiplier = 8 if row['start']=='Crystal' else 16
    starts = 24 * math.ceil(multiplier * 100 * lig.number_of_heavy_atoms / (30*24))
    seed = int.from_bytes(hashlib.sha256(f"{row['dataset']}:{row['PDB']}".encode()).digest()[:4], 'little')
    poses, scores = [], []
    for i in range(1 if preflight else starts):
        torch.manual_seed(seed+i)
        np.random.seed((seed+i) % 2**32)
        import random
        random.seed(seed+i)
        mc = MonteCarloSampler(lig,rec,sf,box_center=center,box_size=size,minimizer=adam_minimizer,ntasks=1)
        x, _ = mc._random_move([initial.clone()], None)
        lig.cnfrs_ = [x[0].detach().clone().requires_grad_(True)]
        rec.cnfrs_ = None
        lig.cnfr2xyz(lig.cnfrs_)
        mc.sampling(30)
        for pose, value in zip(mc.ligand_cnfrs_history_, mc.ligand_scores_history_):
            if math.isfinite(float(value)):
                poses.append(pose.detach().clone())
                scores.append(float(value))
    if not poses:
        raise RuntimeError('No finite accepted poses')
    # Greedy score-ordered RMSD clustering of the full candidate pool.
    order = np.argsort(scores, kind='stable')
    coords = np.stack([lig.cnfr2xyz([p]).detach().numpy()[0] for p in poses])
    chosen = []
    while len(order) and len(chosen)<20:
        best = order[0]
        chosen.append(best)
        rest = order[1:]
        order = rest[np.mean(np.sum((coords[rest]-coords[best])**2,axis=2),axis=1)>1.0]
    pred = dest/'poses.pdb'
    write_ligand_traj([poses[i] for i in chosen],lig,str(pred),information={'VinaSF':[scores[i] for i in chosen]})
    rmsd = subprocess.run([str(Path(sys.executable).parent/'obrms'),'-f',str(reference),str(pred)],capture_output=True,text=True,check=True)
    (dest/'obrms.txt').write_text(rmsd.stdout+rmsd.stderr)
    values = [float(line.split()[-1]) for line in rmsd.stdout.splitlines() if line.startswith('RMSD ')]
    if len(values)!=len(chosen) or not all(map(math.isfinite,values)):
        raise RuntimeError('RMSD evaluation returned an unexpected number of finite values')
    return {'status':'valid','starts':1 if preflight else starts,'steps':30,'seed':seed,'accepted':len(poses),'rmsd':values}

if __name__=='__main__':
    torch.set_num_threads(1)
    index = int(sys.argv[1])
    preflight = len(sys.argv)>2 and sys.argv[2]=='pilot'
    with open('manifest.csv') as f:
        row = list(csv.DictReader(f))[index]
    dest = Path('pilot' if preflight else 'fresh')/str(index)
    dest.mkdir(parents=True,exist_ok=True)
    try:
        value = main(row,dest,preflight)
    except Exception as exc:
        value = {'status':'failed','error':repr(exc)}
        raise
    finally:
        tmp = dest/'result.tmp'
        tmp.write_text(json.dumps({**row,**value},allow_nan=False)+'\n')
        tmp.replace(dest/'result.json')
