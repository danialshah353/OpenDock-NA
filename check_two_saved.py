import csv, json, math, subprocess, sys
from pathlib import Path
from openbabel import openbabel as ob
from evaluate_saved import read_atoms

def evaluate(ref_file, pose_file, folder):
    ref_atoms=[l for l in read_atoms(ref_file.read_text()) if l[76:78].strip().upper()!='H']
    converter=ob.OBConversion()
    assert converter.SetInAndOutFormats('pdb','sdf')
    mol=ob.OBMol()
    assert converter.ReadFile(mol,str(ref_file))
    mol.DeleteHydrogens()
    assert mol.NumAtoms()==len(ref_atoms)
    assert [a.GetAtomicNum() for a in ob.OBMolAtomIter(mol)]==[ob.GetAtomicNum(a[76:78].strip()) for a in ref_atoms]
    ref=folder/'reference.sdf'
    assert converter.WriteFile(mol,str(ref))
    converter.CloseOutFile()
    new=folder/'poses.sdf'
    with new.open('w') as out:
        for model in pose_file.read_text().split('ENDMDL'):
            atoms=read_atoms(model)
            if not atoms:continue
            assert len(atoms)==len(ref_atoms)
            for idx,(a,b) in enumerate(zip(ref_atoms,atoms),1):
                assert a[12:16].strip()==b[12:16].strip()
                xyz=[float(b[k:k+8]) for k in (30,38,46)]
                assert all(map(math.isfinite,xyz))
                mol.GetAtom(idx).SetVector(*xyz)
            out.write(converter.WriteString(mol))
    result=subprocess.run([str(Path(sys.executable).parent/'obrms'),'-f',str(ref),str(new)],capture_output=True,text=True,check=True)
    values=[float(l.split()[-1]) for l in result.stdout.splitlines() if l.startswith('RMSD ')]
    return values

def main():
    rows=list(csv.DictReader(open('manifest.csv')))
    for index,row in enumerate(rows):
        if index not in (222,1838): continue
        f=Path(f'fresh/{index}/result.json')
        if index==222: f=Path("repair/222/result.json")
        if not f.exists():continue
        r=json.loads(f.read_text())
        if 'RMSD evaluation' not in r.get('error','') and index not in [0,1,139,278,766,1077,1565]:continue
        source=Path(row['source'])
        folder=Path(f'fixed_connectivity/{index}')
        folder.mkdir(parents=True,exist_ok=True)
        ref=source/f'{source.name}_ligand.pdb'
        ligand=source/(f'{source.name}_ligand.pdbqt' if row['start']=='Crystal' else 'ligand_random.pdbqt')
        heavy=[l for l in read_atoms(ligand.read_text()) if not l[77:79].strip().startswith('H')]
        ref_atoms=[l for l in read_atoms(ref.read_text()) if l[76:78].strip().upper()!='H']
        assert [(a[6:11],a[12:16]) for a in heavy]==[(a[6:11],a[12:16]) for a in ref_atoms]
        try:
            values=evaluate(ref,f.parent/'poses.pdb',folder)
            original=[float(l.split()[-1]) for l in (f.parent/'obrms.txt').read_text().splitlines() if l.startswith('RMSD ')]
            assert len(values)==len(original)
            deltas=[abs(v-b) for v,b in zip(values,original) if math.isfinite(b)]
            print(index,row['PDB'],len(values),sum(math.isfinite(v) for v in values),len(deltas),max(deltas,default=0))
            if values and max(deltas,default=0)==0 and all(math.isfinite(v) for v in values):
                r.update(status='valid',rmsd=values,evaluation='reference heavy atom graph with exported pose coordinates')
                (folder/'result.json').write_text(json.dumps(r,allow_nan=False)+'\n')
        except Exception as exc:print(index,repr(exc))
if __name__=='__main__':main()
