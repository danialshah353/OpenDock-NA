import os, sys, shutil
import numpy as np
import pandas as pd
import torch,math
from opendock.core.utils import ATOMTYPE_MAPPING, \
    COVALENT_RADII_DICT, SIDECHAIN_TOPOL_DICT,RLDOCK_RADII_DICT
from opendock.core.RL_parameter import PARAMETER
class ClipReceptor():
    def __init__(self, 
                 rec_fpath: str=None, 
                 docking_center: torch.tensor=None,  # shape: [3, ] or [1, 3]
                 cutoff=20.0):

        self.rec_fpath = rec_fpath  # input, the source file of the protein (.pdb)
        self.docking_center = docking_center

        self.cutoff = cutoff  # cutting scale 

    def parse_receptor(self):
        #print('路径',self.rec_fpath)
        with open(self.rec_fpath) as f:
            self.lines = [x.strip() for x in f.readlines() if \
                x.startswith("ATOM") or x.startswith("HETATM")]
        #print('self.lines',self.lines)
        all_resid_xyz_list = []
        all_resid_atom_indices = []

        resid_symbol_pool = []
        temp_xyz_list = []
        temp_indices_list = []
        rec_ha_indices = []
        for num, line in enumerate(self.lines):
            resid_symbol = line[17:27].strip()
            x = float(line[30:38].strip())
            y = float(line[38:46].strip())
            z = float(line[46:54].strip())
            atom_xyz = np.c_[x, y, z]
            if line.split()[-1] not in ["H", "HD"]:
                rec_ha_indices.append(num)
                #print(num)            
            if num == 0:
                resid_symbol_pool.append(resid_symbol)
                temp_xyz_list.append(atom_xyz)
                temp_indices_list.append(num)
            
            elif num == len(self.lines) - 1:
                temp_xyz = np.concatenate(temp_xyz_list, axis=0)
                all_resid_xyz_list.append(temp_xyz)
                all_resid_atom_indices.append(temp_indices_list)
            
            else:
                if resid_symbol != resid_symbol_pool[-1]:
                    resid_symbol_pool.append(resid_symbol)
                    
                    temp_xyz = np.concatenate(temp_xyz_list, axis=0)
                    all_resid_xyz_list.append(temp_xyz)
                    all_resid_atom_indices.append(temp_indices_list)
                    
                    temp_xyz_list = [atom_xyz]
                    temp_indices_list = [num]
                else:
                    temp_xyz_list.append(atom_xyz)
                    temp_indices_list.append(num)

        max_num_atoms = 0
        for xyz in all_resid_xyz_list:
            if xyz.shape[0] > max_num_atoms:
                max_num_atoms = xyz.shape[0]

        final_all_resid_xyz_list = []
        for xyz in all_resid_xyz_list:
            if xyz.shape[0] < max_num_atoms:
                temp_xyz = np.concatenate([xyz, np.ones((max_num_atoms - xyz.shape[0], 3)) * 999.])
            else:
                temp_xyz = xyz

            final_all_resid_xyz_list.append(temp_xyz.reshape(1, -1, 3))

        all_resid_xyz_tensor = torch.from_numpy(np.concatenate(final_all_resid_xyz_list, axis=0))
        #print('docking_center:')
        #print(self.docking_center.shape)
        #print('self.docking_center.reshape(1, 3)',self.docking_center.reshape(1, 3))
        #print('all_resid_xyz_tensor',all_resid_xyz_tensor)
        dist_mtx = torch.sqrt(torch.sum(torch.square(all_resid_xyz_tensor - self.docking_center.reshape(1, 3)), axis=-1))
        min_dist, _ = torch.min(dist_mtx, axis=1)
        #print(' min_dist', min_dist)
        #print('self.cutoff',self.cutoff)
        selec_res_indices = torch.where(min_dist <= self.cutoff)[0]
        selec_atoms_indices = []
        #print('selec_res_indices',selec_res_indices)
        #print('all_resid_atom_indices',all_resid_atom_indices)
        for l in selec_res_indices:
            selec_atoms_indices += all_resid_atom_indices[l]
        selec_atoms_indices = sorted(selec_atoms_indices)

        return selec_atoms_indices, rec_ha_indices

    def clip_rec(self):
   
        selec_all_indices, rec_ha_indices = self.parse_receptor()

        selec_ha_indices = []
        for i in selec_all_indices:
            if self.lines[i].split()[-1] not in ["H", "HD"]:
                selec_ha_indices.append(i)    
        
        return rec_ha_indices, selec_all_indices, selec_ha_indices

       
class Receptor(object):
    """Receptor Parser for receptor structure.

    Args:
        receptor_fpath (str): Input ligand pdbqt file.
    
    Attributes:
        rec_index_to_series_dict: dict, 
        rec_all_atoms_xs_types: list, the xscore atom types of all atoms
        init_rec_all_atoms_xyz: torch.Tensor, receptor all atom coordinates
    """

    def __init__(self, receptor_fpath: str = None,
                 docking_center: torch.tensor=None):
        """The receptor class.
        Args:
            receptor_fpath (str, optional): Input receptor file path. Defaults to None.
        """
        self.receptor_fpath = receptor_fpath  # the pdbqt file of protein

        self.docking_center = docking_center
        self.cnfrs_ = None
        self.init_cnfrs = None

        self.rec_index_to_series_dict = {}
        self.rec_atom_is_hbdonor_dict = {}
        self.rec_heavy_atom_is_hbdonor_dict={}
        self.rec_carbon_is_hydrophobic_dict = {}  # keys are indices which only contains the heavy atoms

        self.rec_all_atoms_element = [] # All atom element type
        self.rec_all_atoms_ad4_types = []  # Atom types defined by AutoDock4 of all atoms.
        self.rec_all_atoms_xs_types = []  # X-Score atom types of all atoms (including H atom).
        self.rec_all_atoms_resid = [] # All atom residue identifier
        self.rec_all_atoms_pdb_types = [] # All atom pdb type names
        self.rec_all_atoms_indices = [] # The original atom index
        # side chain
        self.rec_heavy_atoms_pdb_types = [] # the heavy atoms' atomname
        self.rec_heavy_atoms_xs_types = []  # X-Score atom types of heavy atoms.

        self.residues = []
        self.residues_pool = []

        self.residues_heavy_atoms_pairs = []  # Atom types defined by DeepRMSD
        self.residues_heavy_atoms_indices = [] # Heavy atoms indices of each residue
        self.heavy_atoms_residues_indices = []  # The residue number where the heavy atom is located.
        self.residues_all_atoms_indices = [] 

        self.receptor_original_lines = []

        self.init_rec_all_atoms_xyz = torch.tensor([])  # Coordinates of all atoms (including H atom) in the receptor.
        self.init_rec_heavy_atoms_xyz = torch.tensor([])  # Coordinates of heavy atoms in the receptor.
        self.rec_heavy_atoms_xyz = torch.tensor([])

        self.receptor_parsed_ = False
        self.atomtype_mapping = ATOMTYPE_MAPPING
        self.covalent_radii_dict = COVALENT_RADII_DICT
        self.sidechain_topol_dict = SIDECHAIN_TOPOL_DICT
        self.rldock_radii_dict = RLDOCK_RADII_DICT
        
        self.all_charges=[]
        self.heavy_atom_charges=[]
        
        self.rec_heavy_atom_is_hbdonor = []
        
        self.atom_radius=[]
        self.atom_sb=[]
        self.atom_rb0=[]
        self.pol = 0.0
        self.distance_square=[]
        
        self.radius_rw = [] 
        self.P=PARAMETER()

    def _to_dataframe(self):
        """Generate a dataframe containing the receptor data.

        Returns:
            df: pd.DataFrame, the returned dataframe
        """
        self.dataframe_ = pd.DataFrame([])
        self.dataframe_['ad4_types'] = self.rec_all_atoms_ad4_types
        self.dataframe_['xs_types'] = self.rec_all_atoms_xs_types
        self.dataframe_['atomname'] = self.rec_all_atoms_pdb_types
        self.dataframe_['element'] = self.rec_all_atoms_element
        self.dataframe_['atomIndex'] = self.rec_all_atoms_indices


        #print("self.rec_all_atoms_resid",self.rec_all_atoms_resid)
        #resSeq = [int(x[5:].strip()) for x in self.rec_all_atoms_resid]
        # resid
        try:
            resnames = [x.split()[0] for x in self.rec_all_atoms_resid]
            #print("1 success")
            chain = [x[4] for x in self.rec_all_atoms_resid]
            #print("2 success")
            resSeq = [(x[5:].strip()) for x in self.rec_all_atoms_resid]
            #print("3 success")

        except:
            print("[WARNING] parse receptor resname, chain, resSeq error ...")
            resnames = [""] * self.dataframe_.shape[0]
            chain = [""] * self.dataframe_.shape[0]
            resSeq = [0, ] * self.dataframe_.shape[0]
        #print(len(resnames),len(resSeq))
        # a=[if x=='SER' for x in self.rec_all_atoms_resid]
        # print(a)
        #print(resSeq)
        if resnames=='SER':
           print(resSeq)
        self.dataframe_['resname'] = resnames
        self.dataframe_['chain'] = chain
        self.dataframe_['resSeq'] = resSeq
        self.dataframe_['resid_orig'] = self.rec_all_atoms_resid

        self.dataframe_['x'] = [x.numpy()[0] for x in self.init_rec_all_atoms_xyz]
        self.dataframe_['y'] = [x.numpy()[1] for x in self.init_rec_all_atoms_xyz]
        self.dataframe_['z'] = [x.numpy()[2] for x in self.init_rec_all_atoms_xyz]
        #self.dataframe_['charge'] = self.charges
        self.dataframe_ha_ = self.dataframe_[self.dataframe_['element'] != "dummy"]
        self.dataframe_ha_.index = np.arange(self.dataframe_ha_.shape[0])

        return self.dataframe_

    def _obtain_xyz(self, line: str = None) -> tuple:
        """Obtain XYZ coordinates from a pdb line.
        Args:
            line (str, optional): PDB line. Defaults to None.
        Returns:
            tuple: x, y, z
        """
        x = float(line[30:38].strip())
        y = float(line[38:46].strip())
        z = float(line[46:54].strip())

        return x, y, z

    def parse_receptor(self):
        """Parse the receptor pdbqt file.
        Returns:
            self: the object itself.
        """
        if self.receptor_parsed_:
            return self
        else:
            self._read_pdbqt()
            self.receptor_parsed_ = True

        return self
    
    def clip_rec(self):
        
        cliprec = ClipReceptor(rec_fpath=self.receptor_fpath, docking_center=self.docking_center)
        self.rec_ha_indices, self.clp_all_indices, self.clp_ha_indices = cliprec.clip_rec() 
        
        rec_ha_idx_dict = dict(zip(self.rec_ha_indices, range(len(self.rec_ha_indices))))
        self.clp_ha_idx = [rec_ha_idx_dict[i] for i in self.clp_ha_indices]
        self.clp_ha_idx_to_line_num = dict(zip(self.clp_ha_idx, range(len(self.clp_ha_idx))))

        return self

    def _read_pdbqt(self):

        self.clip_rec()
        with open(self.receptor_fpath) as f:   
            self.rec_lines = [x for x in f.readlines() if x.startswith("ATOM") or
                              x.startswith("HETATM")]

        #print('rec line:',self.rec_lines)
        clp_rec_lines = []
        for num, line in enumerate(self.rec_lines):
            #print(num,line)
            #print(self.rec_ha_indices)
            #print(self.clp_all_indices)
            #exit()
            if num in self.rec_ha_indices:
                self.receptor_original_lines.append(line)
            
            if num in self.clp_all_indices:
                clp_rec_lines.append(line)
        #print('clp_rec_lines',clp_rec_lines)
        #selec_rec_lines = [self.rec_lines[i] for i in self.selec_cut_indices]
       
        rec_heavy_atoms_xyz = []
        rec_all_atoms_xyz = []
        temp_indices = []  # the indices of all atoms in each residue
        temp_heavy_atoms_indices = []  # the indices of heavy atoms in each residue
        temp_heavy_atoms_pdb_types = []
        all_charges = []
        charges=[]

        num = -1 # the index of atoms including H
        heavy_atom_num = -1 # the index of heavy atoms

        for _num_line, line in enumerate(clp_rec_lines):
            atom_ad4_type = line[77:79].strip()
            #print(_num_line)
            #print(line)
            #print(' atom_ad4_type', atom_ad4_type)
            atom_xs_type = self.atomtype_mapping[atom_ad4_type]
            atom_ele = atom_xs_type.split('_')[0]
            atom_indice = int(line.split()[1])

            pdb_type = line[12:16].strip()
            res_name = line[17:20].strip()
            # the residue index, eg. 'ILE A 347', 'ALA A 474'
            resid_symbol = line[17:27].strip()

            """
            # Water or HETATM
            if res_name[:2] == "WA" or res_name == "HEM" or res_name == "NAD" or res_name == "NAP" or res_name == "UMP" \
                    or res_name[:2] == "MG" or res_name.strip() == "MG" or res_name == "SAM" or res_name == "ADP" \
                    or res_name == "FAD" or res_name[:2] == "CA" or res_name.strip() == "ZN" or res_name[:2] == "ZN" \
                    or res_name == "FMN" or res_name.strip() == "CA" or res_name == "NDP":

                if _num_line == len(self.rec_lines) - 1:
                    self.residues_heavy_atoms_indices.append(temp_heavy_atoms_indices)
                else:
                    continue
            """
            num += 1

            if atom_xs_type != "dummy":
                heavy_atom_num += 1
                try:
                    charges.append(float(line[70:76].strip()))
                except:
                    charges.append(0.0)
            try:
                all_charges.append(float(line[70:76].strip()))
            except:
                all_charges.append(0.0)

            self.rec_all_atoms_ad4_types.append(atom_ad4_type)
            self.rec_all_atoms_xs_types.append(atom_xs_type)
            self.rec_all_atoms_element.append(atom_ele)
            self.rec_all_atoms_resid.append(resid_symbol)
            self.rec_all_atoms_pdb_types.append(pdb_type)
            self.rec_all_atoms_indices.append(atom_indice) 
            # self.charges = charges

            # the coordinates of the atom
            x, y, z = self._obtain_xyz(line)

            atom_xyz = np.c_[x, y, z][0]
            rec_all_atoms_xyz.append(atom_xyz)

            if len(self.residues_pool) == 0:
                self.residues_pool.append(resid_symbol)
                self.residues.append(res_name)

            if self.residues_pool[-1] == resid_symbol:
                temp_indices.append(num)

                if atom_xs_type != "dummy":
                    self.rec_index_to_series_dict[heavy_atom_num] = num
                    self.heavy_atoms_residues_indices.append(len(self.residues) - 1)

                    self.rec_heavy_atoms_xs_types.append(atom_xs_type)
                    rec_heavy_atoms_xyz.append(atom_xyz)
                    temp_heavy_atoms_indices.append(heavy_atom_num)
                    self.residues_heavy_atoms_pairs.append(res_name + '-' + atom_ele)
                    self.rec_heavy_atoms_pdb_types.append(pdb_type)

                    #self.receptor_original_lines.append(line)
            else:
                self.residues_all_atoms_indices.append(temp_indices)
                self.residues_heavy_atoms_indices.append(temp_heavy_atoms_indices)

                self.residues_pool.append(resid_symbol)
                self.residues.append(res_name)

                temp_indices = [num]
                if atom_xs_type != "dummy":
                    self.rec_index_to_series_dict[heavy_atom_num] = num
                    self.heavy_atoms_residues_indices.append(len(self.residues) - 1)

                    self.rec_heavy_atoms_xs_types.append(atom_xs_type)
                    rec_heavy_atoms_xyz.append(atom_xyz)
                    temp_heavy_atoms_indices = [heavy_atom_num]
                    self.residues_heavy_atoms_pairs.append(res_name + '-' + atom_ele)
                    self.rec_heavy_atoms_pdb_types.append(pdb_type)

                    #self.receptor_original_lines.append(line)
                else:
                    pass

            if num == len(clp_rec_lines) - 1:
                self.residues_all_atoms_indices.append(temp_indices)
                self.residues_heavy_atoms_indices.append(temp_heavy_atoms_indices)

        self.init_rec_all_atoms_xyz = torch.from_numpy(np.array(rec_all_atoms_xyz)).to(torch.float32)
        self.init_rec_heavy_atoms_xyz = torch.from_numpy(np.array(rec_heavy_atoms_xyz)).to(torch.float32)
        #print('self.init_rec_heavy_atoms_xyz:', self.init_rec_heavy_atoms_xyz)
        self.rec_heavy_atoms_xyz = self.init_rec_heavy_atoms_xyz * 1.0
        #print('self.rec_heavy_atoms_xyz ',self.rec_heavy_atoms_xyz )
        # self.heavy_atom_charges = charges
        # self.all_charges=all_charges
        self.heavy_atom_charges = torch.tensor(charges, dtype=torch.float32)
        self.all_charges = torch.tensor(all_charges, dtype=torch.float32)
        self._to_dataframe()
        

        return self

    def _rec_carbon_is_hydrophobic(self, carbon_index: int, candidate_neighbors_indices: list):
        the_rec_carbon_is_hydrophobic = True
        if carbon_index in self.rec_carbon_is_hydrophobic_dict.keys():
            the_rec_carbon_is_hydrophobic = self.rec_carbon_is_hydrophobic_dict[carbon_index]
        else:
            for candi_neighb_index in candidate_neighbors_indices:
                if carbon_index == candi_neighb_index:
                    continue
                else:
                    candi_d = torch.sqrt(torch.sum(torch.square(
                        self.init_rec_all_atoms_xyz[carbon_index] - self.init_rec_all_atoms_xyz[candi_neighb_index])))
                    if candi_d <= self.covalent_radii_dict[self.rec_all_atoms_ad4_types[carbon_index]] + \
                            self.covalent_radii_dict[
                                self.rec_all_atoms_ad4_types[candi_neighb_index]]:

                        if not self.rec_all_atoms_ad4_types[candi_neighb_index] in ["H", "HD", "C", "A"]:
                            the_rec_carbon_is_hydrophobic = False
                            break

        self.rec_carbon_is_hydrophobic_dict[carbon_index] = the_rec_carbon_is_hydrophobic

        if the_rec_carbon_is_hydrophobic == False:
            atom_xs = "C_P"
        else:
            atom_xs = "C_H"

        return atom_xs

    def _rec_atom_is_hbdonor(self, rec_atom_index, candidate_neighbors_indices):
        the_rec_atom_is_hbdonor = False

        if rec_atom_index in self.rec_atom_is_hbdonor_dict.keys():
            the_rec_atom_is_hbdonor = self.rec_atom_is_hbdonor_dict[rec_atom_index]
        else:
            for candi_neighb_index in candidate_neighbors_indices:
                if rec_atom_index == candi_neighb_index:
                    continue
                else:
                    if self.rec_all_atoms_ad4_types[candi_neighb_index] == "HD":
                        candi_d = torch.sqrt(torch.sum(torch.square(
                            self.init_rec_all_atoms_xyz[rec_atom_index] - self.init_rec_all_atoms_xyz[candi_neighb_index])))
                        if candi_d <= self.covalent_radii_dict[self.rec_all_atoms_ad4_types[rec_atom_index]] + \
                                self.covalent_radii_dict[
                                    self.rec_all_atoms_ad4_types[candi_neighb_index]]:
                            the_rec_atom_is_hbdonor = True

        self.rec_atom_is_hbdonor_dict[rec_atom_index] = the_rec_atom_is_hbdonor

        atom_xs = self.rec_all_atoms_xs_types[rec_atom_index]

        if the_rec_atom_is_hbdonor == True:
            if atom_xs == "N_P":
                atom_xs = "N_D"
            elif atom_xs == "N_A":
                atom_xs = "N_DA"
            elif atom_xs == "O_A":
                atom_xs = "O_DA"
            else:
                print("atom xs Error ...")

        return atom_xs

    def update_rec_xs(self, r_xs: str, rec_atom_index: int,
                      previous_series: int, residue_index: int):
        """
        Upgrade the xs atom types of some atoms in the protein:
        1. "C_H" is kept if the carbon atom is not bonded to the heteto atoms (H, non-carbon heavy atoms),
        otherwise return "C_P".
        2. If a nitrogen or oxygen atom is bonded to a polar hydrogen, it is considered a hydrogen bond donor.
        """
        if r_xs == "C_H":
            if previous_series in self.rec_carbon_is_hydrophobic_dict.keys():
                r_xs = self.rec_carbon_is_hydrophobic_dict[previous_series]

            else:

                if residue_index == 0:
                    # the indices in all atoms system
                    candidate_neighbors_indices = self.residues_all_atoms_indices[residue_index] + \
                                                  self.residues_all_atoms_indices[residue_index + 1]
                elif residue_index == len(self.residues_heavy_atoms_indices) - 1:
                    candidate_neighbors_indices = self.residues_all_atoms_indices[residue_index] + \
                                                  self.residues_all_atoms_indices[residue_index - 1]
                else:
                    candidate_neighbors_indices = self.residues_all_atoms_indices[residue_index] + \
                                                  self.residues_all_atoms_indices[residue_index - 1] + \
                                                  self.residues_all_atoms_indices[residue_index + 1]

                r_xs = self._rec_carbon_is_hydrophobic(previous_series, candidate_neighbors_indices)
                self.rec_carbon_is_hydrophobic_dict[previous_series] = r_xs
                self.rec_heavy_atoms_xs_types[int(rec_atom_index)] = r_xs

        elif r_xs in ["N_P", "N_A", "O_A"]:
            if previous_series in self.rec_atom_is_hbdonor_dict.keys():
                r_xs = self.rec_atom_is_hbdonor_dict[previous_series]

            else:
                r_xs = self._rec_atom_is_hbdonor(previous_series, 
                        self.residues_all_atoms_indices[residue_index])

                self.rec_atom_is_hbdonor_dict[previous_series] = r_xs
                self.rec_heavy_atoms_xs_types[int(rec_atom_index)] = r_xs
        else:
            pass

        return self.rec_heavy_atoms_xs_types
    
    def _rec_neighbor_is_hbdonor(self,heavy_atom_charge_index ,rec_atom_index, candidate_neighbors_indices):
        the_rec_atom_is_hbdonor = False

        for candi_neighb_index in candidate_neighbors_indices:
                if rec_atom_index == candi_neighb_index:
                    continue
                else:
                    if self.rec_all_atoms_ad4_types[candi_neighb_index] == "HD":
                        candi_d = torch.sqrt(torch.sum(torch.square(
                            self.init_rec_all_atoms_xyz[rec_atom_index] - self.init_rec_all_atoms_xyz[candi_neighb_index])))
                        if candi_d <= self.covalent_radii_dict[self.rec_all_atoms_ad4_types[rec_atom_index]] + \
                                self.covalent_radii_dict[
                                    self.rec_all_atoms_ad4_types[candi_neighb_index]]:
                            the_rec_atom_is_hbdonor = True
                            self.heavy_atom_charges[heavy_atom_charge_index]+=self.all_charges[candi_neighb_index]

        self.rec_heavy_atom_is_hbdonor_dict[heavy_atom_charge_index] = the_rec_atom_is_hbdonor

    def update_charges_ishbond(self):
        #print("All atom xs types: ", len(self.rec_all_atoms_xs_types))
        index=[i for i in range(len(self.rec_all_atoms_xs_types))]
        #print("self.lig_all_atoms_indices",index)
        flag=0
        # print("before charge",len(self.charges))
        for atom_index, xs in enumerate(self.rec_all_atoms_xs_types):
            #print("Check atom type: ", atom_index, xs)
            if xs == "dummy":
                flag+=1
                continue
            self._rec_neighbor_is_hbdonor(atom_index-flag,atom_index, index)
        self.rec_heavy_atom_is_hbdonor = torch.tensor(list(self.rec_heavy_atom_is_hbdonor_dict.values()), dtype=torch.bool)
        # print(self.rec_atom_is_hbdonor_dict)
        # print("after charge",self.all_charges[-10:])
        # print(len(self.all_charges))
        # print(self.heavy_atom_charges[-10:])
        # print(len(self.heavy_atom_charges))
        # print(len(self.rec_atom_is_hbdonor_dict))
        # print(i)
    def get_atom_radius(self):
        self.atom_radius=[]
        self.atom_sb=[]
        #print("self.rec_heavy_atoms_xs_types",self.rec_heavy_atoms_xs_types)
        for ir in range(len(self.rec_heavy_atoms_xs_types)):
            try:
                atom_type="radius_"+self.rec_heavy_atoms_xs_types[ir][0]
                self.atom_radius.append(self.rldock_radii_dict[atom_type])
                
                atom_sb="born_scale_"+self.rec_heavy_atoms_xs_types[ir][0]
                self.atom_sb.append(self.rldock_radii_dict[atom_sb])
            except:
                self.atom_radius.append(self.rldock_radii_dict["radius_C"])
                self.atom_sb.append(self.rldock_radii_dict["born_scale_C"])
        self.atom_sb= torch.tensor(self.atom_sb,dtype=torch.float32)
        self.atom_radius= torch.tensor(self.atom_radius,dtype=torch.float32)
        #print("self.atom_radius",self.atom_radius)
        #print("self.atom_sb",self.atom_sb)
    def get_rb0_and_cal_pol_vector(self):
        # 获取原子半径
        self.get_atom_radius()
        
        # 初始化相关变量
        n_atoms = len(self.rec_heavy_atoms_xs_types)
        self.atom_rb0 = torch.zeros(n_atoms)
        
        # 将原子坐标转换为 Tensor
        self.init_rec_heavy_atoms_xyz = self.init_rec_heavy_atoms_xyz
        
        # 计算原子之间的平方距离矩阵
        diff = self.init_rec_heavy_atoms_xyz[:, None, :] - self.init_rec_heavy_atoms_xyz[None, :, :]
        self.distance_square = torch.sum(diff ** 2, dim=2)
        
        # 计算每对原子的intb值并更新atom_rb0
        for ir in range(n_atoms):
            intb = 0.0
            radi = self.atom_radius[ir]
            
            # 获取当前原子与其他所有原子的距离平方
            dis_sq = self.distance_square[ir]
            dis = torch.sqrt(dis_sq)
            
            # 获取原子半径和原子接触半径
            radj = self.atom_radius
            radj_sb = self.atom_sb * radj
            radc = dis + radj_sb
            
            # 计算每对原子的Lij, Uij及intb值
            mask = (dis != 0)  # 避免除以零的情况
            
            Lij = torch.where(radi >= radc, torch.zeros_like(dis), torch.where(radi > (dis - radj_sb), radi, dis - radj_sb))
            Uij = dis + radj_sb
            
            # 计算intb的值
            Lij_nonzero = (Lij != 0) & mask
            Uij_nonzero = (Uij != 0) & mask
            
            if Lij_nonzero.any() and Uij_nonzero.any():
                intb += 0.5 * torch.sum(
                    (1.0 / Lij[Lij_nonzero] - 1.0 / Uij[Uij_nonzero]) +
                    ((radj_sb[Lij_nonzero] ** 2 / (4.0 * dis[Lij_nonzero])) - dis[Lij_nonzero] / 4.0) * (1.0 / (Lij[Lij_nonzero] ** 2) - 1.0 / (Uij[Uij_nonzero] ** 2)) +
                    (1.0 / (2.0 * dis[Lij_nonzero])) * torch.log(Lij[Lij_nonzero] / Uij[Uij_nonzero])
                )
            
            self.atom_rb0[ir] = 1.0 / (1.0 / radi - intb)
       
        self.pol = 0.0
        # 使用 Tensor 计算pol的值
        for il in range(n_atoms):
            for jl in range(il):
                rr_square = self.atom_rb0[il] * self.atom_rb0[jl]
                self.pol += (self.P.pol_par * self.heavy_atom_charges[il] * self.heavy_atom_charges[jl] /
                            torch.sqrt(self.distance_square[il, jl] + rr_square * torch.exp(-self.distance_square[il, jl] / (4.0 * rr_square))))
    def get_rb0_and_cal_pol(self):
        #print("self.lig_heavy_atoms_element",self.lig_heavy_atoms_element)
        self.get_atom_radius()
        self.atom_rb0=[0]*len(self.rec_heavy_atoms_xs_types)
        #n_atoms = len(self.rec_heavy_atoms_xs_types)
        #self.atom_rb0 = torch.zeros(n_atoms)
        #print("self.atom_rb0=",self.atom_rb0)
        self.distance_square = [[0.0 for j in range(len(self.rec_heavy_atoms_xs_types))] for i in range(len(self.rec_heavy_atoms_xs_types))]
        for ir in range(len(self.rec_heavy_atoms_xs_types)):
            intb = 0.0
            radi = self.atom_radius[ir]
            for jr in range(len(self.rec_heavy_atoms_xs_types)):
                if jr != ir:
                    #print("self.init_rec_heavy_atoms_xyz[0]",self.init_rec_heavy_atoms_xyz)
                    dis = math.sqrt(
                        (self.init_rec_heavy_atoms_xyz[ir][0] - self.init_rec_heavy_atoms_xyz[jr][0]) ** 2 +
                        (self.init_rec_heavy_atoms_xyz[ir][1] - self.init_rec_heavy_atoms_xyz[jr][1]) ** 2 +
                        (self.init_rec_heavy_atoms_xyz[ir][2] - self.init_rec_heavy_atoms_xyz[jr][2]) ** 2
                    )
                    self.distance_square[ir][jr] = dis ** 2
                    self.distance_square[jr][ir] = self.distance_square[ir][jr]

                    radj = self.atom_radius[jr]
                    radj_sb = self.atom_sb[jr] * radj
                    radc = dis + radj_sb

                    if radi >= radc:
                        Lij, Uij = 0, 0
                    else:
                        if radi > (dis - radj_sb):
                            Lij = radi
                        else:
                            Lij = dis - radj_sb
                        Uij = dis + radj_sb

                    if Lij != 0 and Uij != 0:  # 确保分母非零
                        intb += 0.5 * (
                            (1.0 / Lij - 1.0 / Uij) +
                            ((radj_sb ** 2 / (4.0 * dis) - dis / 4.0) * (1.0 / (Lij ** 2) - 1.0 / (Uij ** 2))) +
                            (1.0 / (2.0 * dis)) * math.log(Lij / Uij)
                        )

            self.atom_rb0[ir]= 1.0 / (1.0 / radi - intb)
            
        self.pol = 0.0
        self.atom_rb0= torch.tensor(self.atom_rb0,dtype=torch.float32)
        
        for il in range(len(self.rec_heavy_atoms_xs_types)):
            for jl in range(il):
                rr_square = self.atom_rb0[il] * self.atom_rb0[jl]
                self.pol += (self.P.pol_par * self.heavy_atom_charges[il] * self.heavy_atom_charges[jl] /
                             math.sqrt(self.distance_square[il][jl] + rr_square * math.exp(-self.distance_square[il][jl] / (4.0 * rr_square))))

    def set_rw_position(self):
        """
        Set the rw_position for each atom based on the given parameters.

        Args:
            P: Parameter object containing SASA-related constants.
        """
        #print("self.init_rec_heavy_atoms_xyz",len(self.init_rec_heavy_atoms_xyz))
        for ir, atom_xyz in enumerate(self.init_rec_heavy_atoms_xyz):
            rrr_rw = self.atom_radius[ir] + self.P.r_water
            dsita = self.P.step_SASA / rrr_rw
            jmax = int(self.P.pi / dsita)
            # Initialize the j-level slices
            radius_rw_ir = []
            
            for j in range(1, jmax + 1):
                sita = j * dsita
                dphi = dsita * torch.sin(torch.tensor(sita))
                kmax = int(2 * self.P.pi / dphi) + 1
                print("ir:", ir, " jmax:", jmax, " kmax:", kmax)
                
                # Initialize the k-level slices
                radius_rw_ir_j = []
                
                for k in range(1, kmax + 1):
                    phi = k * dphi
                    x = rrr_rw * torch.sin(torch.tensor(sita)) * torch.cos(torch.tensor(phi)) + atom_xyz[0]
                    y = rrr_rw * torch.sin(torch.tensor(sita)) * torch.sin(torch.tensor(phi)) + atom_xyz[1]
                    z = rrr_rw * torch.cos(torch.tensor(sita)) + atom_xyz[2]
                    
                    # Append the point to the k-level slice
                    radius_rw_ir_j.append({'x': x.item(), 'y': y.item(), 'z': z.item()})
                
                # Append the j-level slice
                radius_rw_ir.append(radius_rw_ir_j)
            
            # Append the ir-level slice
            self.radius_rw.append(radius_rw_ir)
            
    def set_rw_position_vector(self):
        """
        Set the rw_position for each atom based on the given parameters.
        """
        # 获取必要的常量
        r_water = self.P.r_water
        step_SASA = self.P.step_SASA
        pi = self.P.pi
        
        # 计算每个原子的球面坐标
        atom_radius = self.atom_radius  # (num_atoms,)
        init_rec_heavy_atoms_xyz = self.init_rec_heavy_atoms_xyz  # (num_atoms, 3)

        # 计算 rw 半径
        rrr_rw = atom_radius + r_water  # (num_atoms,)
        
        # 计算dsita：每个原子都有对应的 dsita
        dsita = step_SASA / rrr_rw  # (num_atoms,)

        # 计算 jmax：最大sita级别
        jmax = (pi / dsita).floor().long()  # (num_atoms,)
        
        # 初始化最终结果
        radius_rw = []
        
        for ir in range(len(init_rec_heavy_atoms_xyz)):
            atom_xyz = init_rec_heavy_atoms_xyz[ir]  # 受体原子的坐标 (3,)
            rrr_rw_ir = rrr_rw[ir]
            dsita_ir = dsita[ir]
            jmax_ir = jmax[ir].item()
            
            # 计算所有sita和phi的值
            sita_values = torch.arange(1, jmax_ir + 1, dtype=torch.float) * dsita_ir  # (jmax_ir,)
            dphi_values = dsita_ir * torch.sin(sita_values)  # (jmax_ir,)
            
            # 对于每个sita值，计算kmax和phi值
            kmax_values = (2 * pi / dphi_values).ceil().long()  # (jmax_ir,)
            
            # 计算每个sita的x，y，z值
            x_values = rrr_rw_ir * torch.sin(sita_values).view(-1, 1) * torch.cos(torch.arange(1, kmax_values.max() + 1).view(1, -1) * dphi_values.view(-1, 1)) + atom_xyz[0]
            y_values = rrr_rw_ir * torch.sin(sita_values).view(-1, 1) * torch.sin(torch.arange(1, kmax_values.max() + 1).view(1, -1) * dphi_values.view(-1, 1)) + atom_xyz[1]
            z_values = rrr_rw_ir * torch.cos(sita_values).view(-1, 1) + atom_xyz[2]
            
            #print("x_values", x_values.shape, "y_values", y_values.shape, "z_values", z_values.shape)
            #print("kmax_values",jmax_ir, kmax_values)
            
            # 构建最终结果
            radius_rw_ir = []
            for j in range(jmax_ir):
                radius_rw_ir_j = []
                for k in range(kmax_values[j].item()):
                    radius_rw_ir_j.append((x_values[j, k].item(),y_values[j, k].item(),z_values[j].item()))
                radius_rw_ir.append(radius_rw_ir_j)
            
            # 将该原子的结果加入总列表
            radius_rw.append(radius_rw_ir)
        
        # 将结果赋值给self.radius_rw
        self.radius_rw = radius_rw



if __name__ == "__main__":
    receptor = Receptor(sys.argv[1])
    receptor.parse_receptor()
    print("receptor coords ", receptor.init_rec_heavy_atoms_xyz, 
          receptor.init_rec_heavy_atoms_xyz.shape)
    #print(receptor.residues_heavy_atoms_pairs)
    #print(receptor.rec_all_atoms_resid)
    #print(receptor.rec_all_atoms_pdb_types)
    print(receptor.dataframe_.head())
    
