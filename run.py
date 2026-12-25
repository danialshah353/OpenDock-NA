from pathlib import Path
import csv,sys,random,time,json,os,contextlib,warnings
import torch,numpy as np
from opendock.core.conformation import LigandConformation, ReceptorConformation
from opendock.scorer.vina import VinaSF
from opendock.scorer.hybrid import HybridSF
from opendock.scorer.constraints import Alphafold3_DistanceConstraintSF
from opendock.sampler.monte_carlo import MonteCarloSampler
from opendock.sampler.minimizer import adam_minimizer
torch.set_num_threads(1)
# Vina uses neither the RL polarization nor solvent surface caches.
ReceptorConformation.get_rb0_and_cal_pol_vector=ReceptorConformation.get_atom_radius
ReceptorConformation.set_rw_position_vector=lambda self:None
warnings.filterwarnings("ignore",category=UserWarning)
from opendock.core.clustering import BaseCluster
import math
idx=int(sys.argv[1])
rank=int(sys.argv[2])
nproc=24
case=['4K1K','3TD1'][idx//30]
seed=[1701,3127,5419][idx%30//10]
w=idx%10/10
folder=Path('inputs')/case
tag=f'{case}_{seed}_{int(w*10)}'
dest=Path('results')
dest.mkdir(exist_ok=True)
nsteps=30
nstarts=math.ceil(math.ceil(8*100*(20 if case=='4K1K' else 34)/30)/nproc)
t0=time.time()
cfg=json.loads((folder/'config.json').read_text())
center=cfg['center']
names=cfg['atoms']
a=[r for r in csv.DictReader(open('inputs/Restraint_atoms.csv',encoding='utf-8-sig')) if r['PDB']==case and float(r['pLDDT'])>float(r['Threshold'])]
inds=[names.index(r['Dock_atom']) for r in a]
targets=[[float(r[k+'_A']) for k in 'XYZ'] for r in a]
assert len(set(inds))==len(a)==(16 if case=='4K1K' else 15)
trials=[]
def setseed(s):
 random.seed(s);np.random.seed(s);torch.manual_seed(s)
setseed(seed)
with open(os.devnull,'w') as sink,contextlib.redirect_stdout(sink):
 lig=LigandConformation(str(folder/'ligand_random.pdbqt'))
 lig.ligand_center[0]=torch.tensor(center)
 rec=ReceptorConformation(str(folder/(case+'_receptor.pdbqt')),torch.tensor([center]),init_lig_heavy_atoms_xyz=lig.init_lig_heavy_atoms_xyz)
 vina=VinaSF(rec,lig)
 cn=Alphafold3_DistanceConstraintSF(ligand=lig,grpB_ha_indices=inds,input_matrix=targets,constraint='wall',bounds=[0,0])
 sf=HybridSF(rec,lig,scorers=[vina,cn],weights=[1-w,w])
 initial=lig.init_cnfrs.detach().clone()
 def cluster(cs,ss):
  s,c,_=BaseCluster(cs,None,ss,lig,1).clustering(num_modes=20)
  return c
 def measure(c):
  lig.cnfrs_=[c.detach().reshape(1,-1)]
  rec.cnfrs_=None
  lig.cnfr2xyz(lig.cnfrs_)
  score=float(sf.scoring().item())
  xyz=lig.pose_heavy_atoms_coords[0].detach().numpy()
  v=float(sf.scorings_['VinaSF'])
  d=float(np.mean(np.linalg.norm(xyz[inds]-np.array(targets),axis=1))**2)
  assert abs(score-((1-w)*v+w*d))<0.002 and np.isfinite(score)
  return dict(score=score,vina=v,penalty=d,xyz=xyz.tolist(),cnfr=c.tolist())
 if rank>=0:
  starts=[];cs=[];ss=[]
  initmc=MonteCarloSampler(lig,rec,vina,box_center=center,box_size=cfg['size'],minimizer=adam_minimizer)
  for i in range(nstarts):
   s=seed*100+rank*nstarts+i
   setseed(s)
   l,_=initmc._random_move([initial.clone()],None)
   starts.append(l[0].detach().reshape(1,-1).clone())
  for i,start in enumerate(starts):
   s=seed*100+rank*nstarts+i
   setseed(s+10000000)
   lig.cnfrs_=[start.clone().requires_grad_(True)];rec.cnfrs_=None
   lig.cnfr2xyz(lig.cnfrs_)
   mc=MonteCarloSampler(lig,rec,sf,box_center=center,box_size=cfg['size'],minimizer=adam_minimizer)
   mc.sampling(nsteps)
   assert len(mc.ligand_cnfrs_history_)==len(mc.ligand_scores_history_)
   cs.extend(mc.ligand_cnfrs_history_);ss.extend([float(x) for x in mc.ligand_scores_history_])
   trials.append(dict(seed=s,start=start.tolist()[0],accepted=len(mc.ligand_cnfrs_history_)))
   print(tag,rank,i,len(cs),round(time.time()-t0,2),file=sys.stderr,flush=True)
  assert cs
  modes=sorted([measure(c) for c in cluster(cs,ss)],key=lambda x:x['vina'])
  filename=f'{tag}_{rank:02}.json'
 else:
  pool=[]
  for r in range(nproc):
   a0=json.loads((dest/f'{tag}_{r:02}.json').read_text())
   pool.extend(a0['modes'])
  cs=[torch.tensor(x['cnfr']) for x in pool]
  ss=[x['vina'] for x in pool]
  lig.cnfrs_=[cs[0]];rec.cnfrs_=None
  modes=sorted([measure(c) for c in cluster(cs,ss)],key=lambda x:x['score'])
  filename=f'{tag}_final.json'
 result=dict(case=case,weight=w,seed=seed,rank=rank,torch=torch.__version__,numpy=np.__version__,starts=nstarts,steps=nsteps,trials=trials,modes=modes,seconds=time.time()-t0)
 (dest/filename).write_text(json.dumps(result,allow_nan=False))
 print('DONE',tag,rank,len(modes),round(time.time()-t0,2),file=sys.stderr,flush=True)
