from pathlib import Path
import csv, json, statistics as st, math
import numpy as np
def getpdb(f):
 out=[]
 for l in f.read_text().splitlines():
  if l.startswith('END'):break
  if l.startswith(('ATOM','HETATM')) and not l[12:16].strip().lstrip('123456789').startswith('H'):
   out.append((l[12:16].strip(),[float(l[i:i+8]) for i in [30,38,46]],l[21],l[60:66].strip()))
 return out
def adj(p):
 lines=p.read_text().split('ENDMDL')[0].splitlines()
 ns={int(l[6:11]):l[12:16].strip() for l in lines if l.startswith(('HETATM','ATOM')) and not l[12:16].strip().lstrip('123456789').startswith('H')}
 g={v:set() for v in ns.values()}
 for l in lines:
  if l.startswith('CONECT'):
   k,*others=map(int,l.split()[1:])
   if k not in ns: continue
   for j in others:
    if j in ns:g[ns[k]].add(ns[j]);g[ns[j]].add(ns[k])
 return g
def matches(g,h):
 def label(g,u):return (u[0],tuple(sorted(j[0] for j in g[u])))
 opts={u:[v for v in h if label(g,u)==label(h,v)] for u in g}
 def go(m):
  if len(m)==len(g):
   yield m;return
  u=min((u for u in g if u not in m),key=lambda u:(-len(set(m)&g[u]),len(opts[u])))
  for v in opts[u]:
   if v not in m.values() and all((x in g[u])==(y in h[v]) for x,y in m.items()):
    yield from go({**m,u:v})
 return list(go({}))

def write(name,rows):
 with open(name,'w',newline='',encoding='utf-8-sig') as file:
  writer=csv.DictWriter(file,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

import subprocess,shutil,os
babel=shutil.which("obrms")

Path('poses').mkdir(exist_ok=True)
sm=[];allm=[];runs=[];starts={};errs=[]
for case in ['4K1K','3TD1']:
 sub=Path('inputs')/case
 names=json.loads((sub/'config.json').read_text())['atoms']
 ref=sub/(case+'_ligand.pdb')
 x={n:np.array(a) for n,a,*_ in getpdb(ref)}
 assert list(x)==names
 maps=matches(adj(ref),adj(ref))
 def rms(y):
  return min(np.sqrt(np.mean([np.sum((x[k]-y[m[k]])**2) for k in x])) for m in maps)
 for w in (0,5):
  vals=[]
  for seed in (1701,3127,5419):
   tag=f'{case}_{seed}_{w}'
   path=Path('results')/(tag+'_final.json')
   assert path.is_file(),path
   q=json.loads(path.read_text())
   assert q['weight']==w/10 and q['seed']==seed
   budget=23 if case=='4K1K' else 38
   assert q["case"]==case
   for rank in range(24):
    rp=json.loads((Path('results')/(tag+f'_{rank:02}.json')).read_text())
    assert len(rp['trials'])==budget and rp['steps']==30 and rp['rank']==rank
    assert (rp['case'],rp['weight'],rp['seed'])==(case,w/10,seed)
    for i,t in enumerate(rp['trials']):
     assert t['seed']==100*seed+rank*budget+i
     k=(case,seed,t['seed'])
     assert starts.setdefault(k,t['start'])==t['start']
     runs.append(dict(case=case,seed=seed,weight=w/10,worker=rank,start_seed=t['seed'],accepted=t['accepted']))
   assert q['modes'] and q['modes'][0]['score']==min(r['score'] for r in q['modes'])
   for j,m in enumerate(q['modes']):
    xyz=dict(zip(names,np.array(m['xyz'])))
    val=float(rms(xyz))
    assert abs(m['score']-((1-w/10)*m['vina']+w/10*m['penalty']))<.002
    r=dict(PDB=case,weight=w/10,seed=seed,rank=j+1,score=m['score'],vina=m['vina'],penalty=m['penalty'],RMSD_A=round(val,6),obrms_A='')
    allm.append(r)
    if j:continue
    vals.append(val)
    lines=[]
    for l in ref.read_text().splitlines():
     if l.startswith(('ATOM','HETATM')) and l[12:16].strip() in xyz:
      lines.append(l[:30]+''.join(f'{v:8.3f}' for v in xyz[l[12:16].strip()])+l[54:])
    ids={int(l[6:11]) for l in lines}
    for l in ref.read_text().splitlines():
     if l.startswith('CONECT'):
      nums=[int(a) for a in l.split()[1:]]
      if nums[0] in ids:lines.append('CONECT'+''.join(f'{a:5d}' for a in nums if a in ids))
    target=Path('poses')/(tag+'.pdb')
    target.write_text('\n'.join(lines)+'\nEND\n')
    if babel:
     v=subprocess.run([babel,'-f',str(ref),str(target)],capture_output=True,check=True)
     r['obrms_A']=float(v.stdout.split()[-1])
     errs.append(abs(val-r['obrms_A']))
     assert errs[-1]<.002
   print(tag,round(vals[-1],4),len(q['modes']))
  if len(vals)==3:
   sm.append(dict(PDB=case,weight=w/10,median_A=round(st.median(vals),6),seed_1701_A=round(vals[0],6),seed_3127_A=round(vals[1],6),seed_5419_A=round(vals[2],6),below_2_A=sum(v<2 for v in vals),n=3,starts_per_seed=budget*24))
assert len(sm)==4 and len(runs)==8784 and len(starts)==4392
write('Comparison.csv',sm);write('Final_modes.csv',allm);write('Sampling_log.csv',runs)
print('Matched starts',len(starts),'Open Babel checks',len(errs))
