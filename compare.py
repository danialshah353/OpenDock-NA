"""Compare fresh docking results with archived rankings and retain each failed case."""
import csv
import json
import math
import sys
from pathlib import Path
from collections import defaultdict, Counter

rows = list(csv.DictReader(open('manifest.csv')))
archive = {(r['Dataset'], r['PDB'], r['Start'], r['Output']): r
           for r in csv.DictReader(open('Benchmark_entries.csv', encoding='utf-8-sig'))}
assert len(rows) == 1876
assert len({(r['dataset'], r['PDB'], r['start']) for r in rows}) == len(rows)
partial = '--snapshot' in sys.argv
prefix = 'Snapshot' if partial else 'Fresh'
groups = defaultdict(list)
entries = []
for i, row in enumerate(rows):
    path = Path(f'fresh/{i}/result.json')
    result = json.loads(path.read_text()) if path.exists() else {'status': 'pending'}
    first = result['status']
    source = 'fresh'
    for kind in ('fixed_connectivity', 'repair'):
        alternate = Path(kind) / str(i) / 'result.json'
        if first == 'failed' and alternate.is_file():
            candidate = json.loads(alternate.read_text())
            if candidate['status'] == 'valid':
                result = candidate
                source = kind
    status = result['status']
    values = result.get('rmsd', [])
    if status != 'pending':
        assert all(row[k] == result[k] for k in row)
    if status == 'valid':
        assert 0 < len(values) <= 20 and all(math.isfinite(v) and v >= 0 for v in values)
        assert result.get('starts', 24) % 24 == 0
    else:
        assert not values
    top1 = int(bool(values) and values[0] < 2)
    top10 = int(any(v < 2 for v in values[:10]))
    key = row['dataset'], row['PDB'], row['start']
    old, xd = [int(archive[(*key, m)]['Top10_hit']) for m in ('OpenDock-VinaScore','XDock')]
    entries.append([i,*key,row['polymer'],status,source,first,top1,top10,old,xd,
                    json.dumps(values),result.get('error','')])
    for group in {'all',row['polymer']}:
        groups[key[0],key[2],group].append((status,top1,top10,old,xd))
def write(name, header, records):
    output = Path(f'{prefix}_{name}.csv')
    temp = output.with_suffix('.tmp')
    with temp.open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(header)
        writer.writerows(records)
    temp.replace(output)
write('entries', ['index','dataset','PDB','start','polymer','status','source','original_status',
                  'top1','top10','archived_top10','archived_XDock_top10','rank_RMSDs_A','error'],entries)
summary=[]
for k, v in sorted(groups.items()):
    n=len(v)
    counts=Counter(x[0] for x in v)
    hits=[sum(x[j] for x in v) for j in range(1,5)]
    rate = round(100*hits[1]/n, 2) if not counts['pending'] else ''
    summary.append([*k,n,counts['valid'],counts['failed'],counts['pending'],*hits,rate])
write('vs_draft',['dataset','start','polymer','n','valid','failed','pending','fresh_top1','fresh_top10',
                  'draft_archive_top10','archive_XDock_top10','fresh_top10_pct'],summary)
print('Result status',Counter(row[5] for row in entries))
print('Results by source',Counter(row[6] for row in entries))
if not partial and any(row[5]=='pending' for row in entries):
    raise SystemExit('Missing records require review before using final comparison')
