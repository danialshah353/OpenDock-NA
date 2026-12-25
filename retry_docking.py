from pathlib import Path
import sys, csv, json
from opendock.core.conformation import LigandConformation
from opendock.sampler import minimizer
import dock

def prepare(index):
    if index==222:
        # The Vina scorer needs radii but does not use the Born or polarization terms.
        original=LigandConformation.get_rb0_and_cal_pol_vector
        def only_radii(ligand):
            ligand.get_atom_radius()
            ligand.init_lig_heavy_atoms_xyz=ligand.init_lig_heavy_atoms_xyz[0]
        LigandConformation.get_rb0_and_cal_pol_vector=only_radii
    if index==325:
        # PyTorch may leave a parameter gradient unset if no interactions
        # depend on it. Skip that update, preserving the current coordinates.
        import inspect, textwrap
        source=inspect.getsource(minimizer.adam_minimizer)
        target='        if any(torch.isnan(param.grad)'
        assert source.count(target)==1
        source=source.replace(target,'        if any(param.grad is None for param in optimizer.param_groups[0]["params"]):\n            print("No gradient, keeping the current pose")\n            break\n'+target)
        exec(compile(source,'guarded_adam.py','exec'),minimizer.__dict__)
        dock.adam_minimizer=minimizer.adam_minimizer

def main():
    index=int(sys.argv[1])
    prepare(index)
    dock.torch.set_num_threads(1)
    row=list(csv.DictReader(open('manifest.csv')))[index]
    pilot=sys.argv[2]=='pilot'
    folder=Path('repair_pilot' if pilot else 'repair')/str(index)
    folder.mkdir(parents=True,exist_ok=True)
    try:
        result=dock.main(row,folder,pilot)
    except Exception as exc:
        result={'status':'failed','error':repr(exc)}
        raise
    finally:
        (folder/'result.json').write_text(json.dumps({**row,**result},allow_nan=False)+'\n')
if __name__=='__main__':main()
