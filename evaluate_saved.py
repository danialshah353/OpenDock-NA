import csv, json, math, subprocess, sys
from pathlib import Path

def read_atoms(content):
    return [line for line in content.splitlines() if line.startswith(('ATOM','HETATM'))]

def evaluate(index, ref_file, pose_file, folder):
    reference = ref_file.read_text()
    ref_atoms = [l for l in read_atoms(reference) if l[76:78].strip().upper() != 'H']
    ids = {int(a[6:11]) for a in ref_atoms}
    bonds = []
    for line in reference.splitlines():
        if line.startswith('CONECT'):
            serials=[int(line[k:k+5]) for k in range(6,len(line),5) if line[k:k+5].strip()]
            if serials[0] in ids:
                kept = [n for n in serials if n in ids]
                if len(kept)>1:
                    bonds.append('CONECT'+''.join(f'{n:5}' for n in kept))
    assert bonds and len(ids)==len(ref_atoms)
    models=pose_file.read_text().split('ENDMDL')
    values=[]
    for number, model in enumerate(models,1):
        atoms=read_atoms(model)
        if not atoms: continue
        assert len(atoms)==len(ref_atoms)
        lines=[]
        for ref, atom in zip(ref_atoms,atoms):
            assert ref[12:16].strip()==atom[12:16].strip()
            assert all(math.isfinite(float(atom[k:k+8])) for k in (30,38,46))
            lines.append(ref[:30]+atom[30:54]+ref[54:])
        pose=folder/f'pose_{number:02}.pdb'
        pose.write_text('\n'.join(lines+bonds+['END'])+'\n')
        out=subprocess.run([str(Path(sys.executable).parent/'obrms'),'-f',str(ref_file),str(pose)],capture_output=True,text=True,check=True)
        values.append(float(out.stdout.split()[-1]))
    return values

def collect():
    manifest=list(csv.DictReader(open('manifest.csv')))
    for i,row in enumerate(manifest):
        result=Path(f'fresh/{i}/result.json')
        if not result.exists():continue
        record=json.loads(result.read_text())
        if 'RMSD evaluation' not in record.get('error',''):continue
        source=Path(row['source'])
        folder=Path(f'evaluation/{i}')
        folder.mkdir(parents=True,exist_ok=True)
        ref=source/f'{source.name}_ligand.pdb'
        ligand=source/(f'{source.name}_ligand.pdbqt' if row['start']=='Crystal' else 'ligand_random.pdbqt')
        heavy=[l for l in read_atoms(ligand.read_text()) if not l[77:79].strip().startswith('H')]
        ref_atoms=[l for l in read_atoms(ref.read_text()) if l[76:78].strip().upper()!='H']
        assert [(a[6:11],a[12:16]) for a in heavy]==[(a[6:11],a[12:16]) for a in ref_atoms]
        values=evaluate(i,ref,result.parent/'poses.pdb',folder)
        original=[float(l.split()[-1]) for l in (result.parent/'obrms.txt').read_text().splitlines() if l.startswith('RMSD ')]
        assert len(values)==len(original)
        deltas=[abs(v-b) for v,b in zip(values,original) if math.isfinite(b)]
        print(i,row['PDB'],len(values),sum(math.isfinite(v) for v in values),len(deltas),max(deltas,default=0))
        if all(math.isfinite(v) for v in values):
            record.update(status='valid',rmsd=values,evaluation='reconstructed reference atom labels and connectivity')
            (folder/'result.json').write_text(json.dumps(record,allow_nan=False)+'\n')
if __name__=='__main__':collect()
