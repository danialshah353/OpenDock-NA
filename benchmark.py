"""Rebuild the manuscript counts from individual archived RMSDs."""
import csv
from collections import defaultdict
def rows(name):
    with open(name,encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))
types={r['PDB']:r['type'] for r in rows('Types.csv')}
assert len(types)==799
groups=defaultdict(dict)
for r in rows('Benchmark_entries.csv'):
    ds,start,method,pdb=(r[k] for k in ('Dataset','Start','Output','PDB'))
    scores=[float(r[f'Rank_{i}_RMSD_A']) for i in range(1,11) if r[f'Rank_{i}_RMSD_A']] if r['Status']=='valid' else []
    top1=int(bool(scores and r['Rank_1_RMSD_A']) and scores[0]<2)
    hit=int(any(v<2 for v in scores))
    assert (top1,hit)==(int(r['Top1_hit']),int(r['Top10_hit'])),r
    group=groups[ds,start,method]
    assert pdb not in group
    group[pdb]=(top1,hit,r['Status'])
assert len(groups)==18
with open('Recovery.csv','w',newline='') as f,open('Examples.csv','w',newline='') as ex:
    z=csv.writer(f);z.writerow(['dataset','start','output','class','n','top1','top10','percent10','missing','invalid'])
    e=csv.writer(ex);e.writerow(['start','class','PDB','OD_Vina_hit','XDock_hit','OD_status','XDock_status'])
    for row in rows('Benchmark_summary.csv'):
        ds,start,method=(row[k] for k in ('Dataset','Start','Output'))
        a=groups[ds,start,method]
        assert len(a)==int(row['Total']) and (ds=='1' or set(a)==set(types))
        for kind in ['all']+(sorted(set(types.values())) if ds=='2' else []):
            b=[v for p,v in a.items() if kind=='all' or types[p]==kind]
            hits=sum(v[1] for v in b)
            counts=[sum(v[0] for v in b),hits,round(100*hits/len(b),1),sum(v[2]=='missing' for v in b),sum(v[2]=='invalid' for v in b)]
            if kind=='all':
                assert counts==[float(row[k]) for k in ['Top1_hits','Top10_hits','Top10_pct','Missing','Invalid']]
            z.writerow([ds,start,method,kind,len(b)]+counts)
        if ds=='2' and method=='OpenDock-VinaScore':
            for p,v in sorted(a.items()):
                q=groups[ds,start,'XDock'][p]
                e.writerow([start,types[p],p,v[1],q[1],v[2],q[2]])
print('Verified all 18 archived output groups.')
