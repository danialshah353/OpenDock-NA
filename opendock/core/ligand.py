import itertools
import math

import numpy as np
import pandas as pd
import torch

from opendock.core.RL_parameter import PARAMETER
from opendock.core.utils import (
    ATOMTYPE_MAPPING,
    COVALENT_RADII_DICT,
    RLDOCK_RADII_DICT,
    VDW_RADII_DICT,
)


class Ligand(object):
    def __init__(self, pose_fpath: str = None):
        self.pose_fpath = pose_fpath
        self.ligand_name_ = []
        self.ligand_indices_ = []
        self.cnfrs_ = None

        self.heavy_atoms_previous_series = []  # The indices of heavy atoms in pdbqt file
        self.heavy_atoms_current_index = []  # The indices of heavy atoms when not including H.
        self.lig_heavy_atoms_element = []  # Elements types of heavy atoms.
        self.lig_heavy_atoms_xs_types = []  # X-Score atom types of heavy atoms.
        self.lig_heavy_atoms_ad4_types = []  # Atom types defined by AutoDock4 of heavy atoms.

        self.lig_all_atoms_ad4_types = []  # The AutoDock atom types of all atoms
        self.lig_all_atoms_xs_types = []  # The X-score atom types of all atoms

        self.root_heavy_atom_index = []  # The indices of heavy atoms in the root frame (the first substructure).
        self.frame_heavy_atoms_index_list = []  # The indices of heavy atoms in other substructures (Root is not included).
        self.frame_all_atoms_index_list = []  # The indices of all atoms in other substructures (Root is not included).

        self.origin_heavy_atoms_lines = []  # In the pdbqt file, the content of the lines where heavy atoms are located.

        self.series_to_index_dict = {}
        self.torsion_bond_series = []  # The atomic index of the rotation bond is the index
        self.torsion_bond_index = []  # The indices of atoms at both ends of a rotatable bond.
        self.torsion_bond_index_matrix = torch.tensor([])  # heavy_atoms

        self.init_lig_heavy_atoms_xyz = torch.tensor(
            []
        )  # The initial xyz of heavy atoms in the ligand
        self.lig_all_atoms_xyz = torch.tensor([])  # The initial xyz of all atoms in the ligand
        self.lig_all_atoms_indices = []  # The indices of all atoms (including H) in the ligand.

        self.number_of_H = 0  # The number of Hydrogen atoms.
        self.number_of_frames = 0  # The number of sub-frames (not including Root).
        self.number_of_heavy_atoms = 0  # The number of heavy atoms in the ligand.
        self.number_of_heavy_atoms_in_every_frame = []  # The number of heavy atoms in each frame (not including Root).

        self.ligand_center = torch.tensor([])
        self.inactive_torsion = 0

        self.lig_carbon_is_hydrophobic_dict = {}
        self.lig_atom_is_hbdonor_dict = {}
        self.lig_heavy_atom_is_hbdonor_dict = {}

        self.updated_lig_heavy_atoms_xs_types = []
        self.frame_heavy_atoms_matrix = torch.tensor([])

        # Atom parameters
        self.atomtype_mapping = ATOMTYPE_MAPPING
        self.covalent_radii_dict = COVALENT_RADII_DICT
        self.vdw_radii_dict = VDW_RADII_DICT
        self.rldock_radii_dict = RLDOCK_RADII_DICT
        self.ligand_parsed_ = False

        # Find intra-ligand interacting pairs that are not 1-4
        self.all_root_frame_heavy_atoms_index_list = []
        self.number_of_all_frames = 0
        self.atom_bonds = []
        self.intra_interacting_pairs = []
        self.intra_interacting_matrix = []

        # charge
        self.all_charges = []
        self.heavy_atom_charges = []
        self.lig_heavy_atom_is_hbdonor = []

        self.atom_radius = []
        self.atom_sb = []
        self.atom_rb0 = []
        self.pol = 0.0
        self.distance_square = []

    def parse_ligand(self):
        """Parse Ligand PDBQT File.

        Returns:
            self: the object itself
        """

        if self.ligand_parsed_:
            return self

        self._get_poses_fpath()

        # parse the ligand
        self._parse_frame(self.pose_fpath)
        self.pose_files = [
            self.pose_fpath,
        ]

        self.update_heavy_atoms_xs_types()
        self.update_ligand_bonded_information()
        self.generate_frame_heavy_atoms_matrix()
        self.cal_active_torsion()

        self.init_conformation_tentor()
        self.ligand_parsed_ = True
        self.get_intra_atom_bonds()
        self.get_intra_interacting_pairs()

        return self

    def get_intra_atom_bonds(self):
        self.number_of_heavy_atoms = len(self.init_lig_heavy_atoms_xyz[0])
        coordinates = self.init_lig_heavy_atoms_xyz[0].numpy()

        # caculate distance between atom
        dist_matrix = np.linalg.norm(coordinates[:, np.newaxis] - coordinates, axis=2)

        # Calculate the van der Waals distance matrix
        vdw_distances = np.array(
            [
                [
                    self.covalent_radii_dict[self.lig_heavy_atoms_ad4_types[i]]
                    + self.covalent_radii_dict[self.lig_heavy_atoms_ad4_types[j]]
                    for j in range(len(coordinates))
                ]
                for i in range(len(coordinates))
            ]
        )

        # Compare the distance matrix and the van der Waals distance matrix, and find all index pairs whose distances are less than the van der Waals distance
        mask = (dist_matrix < vdw_distances) & (
            np.arange(len(coordinates))[:, None] != np.arange(len(coordinates))
        )

        self.atom_bonds = {i: np.where(mask[i])[0].tolist() for i in range(len(coordinates))}

    def get_intra_interacting_pairs(self):
        self.all_root_frame_heavy_atoms_index_list = [
            self.root_heavy_atom_index
        ] + self.frame_heavy_atoms_index_list
        self.number_of_all_frames = len(self.all_root_frame_heavy_atoms_index_list)
        for k1 in range(self.number_of_all_frames):
            f1 = self.all_root_frame_heavy_atoms_index_list[k1]
            for i in range(f1[0], f1[-1] + 1):
                neighbors = set()

                i0_bonds = self.atom_bonds[i]
                for b1 in i0_bonds:
                    if b1 not in neighbors:
                        neighbors.add(b1)
                    i1_bonds = self.atom_bonds[b1]
                    for b2 in i1_bonds:
                        if b2 not in neighbors:
                            neighbors.add(b2)
                        i2_bonds = self.atom_bonds[b2]
                        for b3 in i2_bonds:
                            if b3 not in neighbors:
                                neighbors.add(b3)

                for k2 in range(k1 + 1, self.number_of_all_frames):
                    f2 = self.all_root_frame_heavy_atoms_index_list[k2]
                    for j in range(f2[0], f2[-1] + 1):
                        if [i, j] in self.torsion_bond_index or [j, i] in self.torsion_bond_index:
                            continue
                        if j in neighbors:
                            continue

                        self.intra_interacting_pairs.append([i, j])

                neighbors.clear()

    def _get_poses_fpath(self):
        self.number_of_poses = 1

        return self

    def _number_of_heavy_atoms_of_frame(self, ad4_types_list):
        number = sum([1 if not x in ["H", "HD"] else 0 for x in ad4_types_list])
        return number

    def _get_xyz(self, num, pose_fpath):
        with open(pose_fpath) as f:
            lines = [x.strip() for x in f.readlines() if x[:4] == "ATOM" or x[:4] == "HETA"]

        # xyz of each heavy atom
        ha_xyz = []
        all_xyz = []
        for line in lines:
            x, y, z = self._get_xyz_from_line(line)
            _xyz = np.c_[x, y, z][0]
            all_xyz.append(_xyz)

        for k, v in zip(self.lig_all_atoms_xs_types, all_xyz):
            if k != "dummy":
                ha_xyz.append(v)

        ha_xyz = torch.from_numpy(np.array(ha_xyz))
        all_xyz = torch.from_numpy(np.array(all_xyz))

        ligand_center = torch.mean(ha_xyz, dim=0)
        self.ligand_center[num] = ligand_center

        self.init_lig_heavy_atoms_xyz[num] = ha_xyz
        self.lig_all_atoms_xyz[num] = all_xyz

        return self

    def _get_xyz_from_line(self, line):
        # xyz of each heavy atom
        x = float(line[30:38].strip())
        y = float(line[38:46].strip())
        z = float(line[46:54].strip())

        return (x, y, z)

    def _parse_frame(self, pose_fpath):
        self.dataframe_ha_ = pd.DataFrame()

        with open(pose_fpath) as f:
            lines = [line.strip() for line in f if line.strip()]

        init_lig_heavy_atoms_xyz = []
        lig_all_atoms_xyz = []
        atomnames_heavy_atoms = []
        chains_heavy_atoms = []
        residue_names_heavy_atoms = []
        residue_index_heavy_atoms = []
        charges = []
        all_charges = []

        kinds = [line.split(maxsplit=1)[0] for line in lines]
        if kinds.count("ROOT") != 1 or kinds.count("ENDROOT") != 1:
            raise ValueError("Supply one ligand PDBQT with one ROOT and ENDROOT block.")
        root_start_number = kinds.index("ROOT")
        root_end_number = kinds.index("ENDROOT")
        branch_start_numbers = [i for i, kind in enumerate(kinds) if kind == "BRANCH"]
        if root_end_number <= root_start_number + 1 or any(
            i < root_end_number for i in branch_start_numbers
        ):
            raise ValueError("Expected a non-empty ROOT block before any ligand branches.")

        root_lines = [
            line
            for line in lines[root_start_number + 1 : root_end_number]
            if line.startswith(("ATOM  ", "HETATM"))
        ]
        if not root_lines:
            raise ValueError("The ligand ROOT block has no ATOM or HETATM records.")
        for line in root_lines:
            atom_num = int(line.split()[1])

            atom_ad4_type = line[77:79].strip()
            atom_xs_type = self.atomtype_mapping[atom_ad4_type]

            self.lig_all_atoms_ad4_types.append(atom_ad4_type)
            self.lig_all_atoms_xs_types.append(atom_xs_type)

            # xyz of each heavy atom
            x, y, z = self._get_xyz_from_line(line)

            atom_xyz = np.c_[x, y, z][0]
            lig_all_atoms_xyz.append(atom_xyz)

            if atom_xs_type != "dummy":
                self.heavy_atoms_previous_series.append(atom_num)

                index = atom_num - (self.number_of_H + 1)
                self.heavy_atoms_current_index.append(index)
                self.root_heavy_atom_index.append(index)

                init_lig_heavy_atoms_xyz.append(atom_xyz)
                self.lig_heavy_atoms_element.append(atom_xs_type.split("_")[0])
                self.lig_heavy_atoms_ad4_types.append(atom_ad4_type)
                self.lig_heavy_atoms_xs_types.append(atom_xs_type)
                self.origin_heavy_atoms_lines.append(line)

                # atom selection related
                atomnames_heavy_atoms.append(line[12:16].strip())
                chains_heavy_atoms.append(line[21])
                residue_names_heavy_atoms.append(line[17:20].strip())
                residue_index_heavy_atoms.append(line[22:26].strip())
                try:
                    charges.append(float(line[70:76].strip()))
                except:
                    charges.append(0.0)
            else:
                self.number_of_H += 1
            try:
                all_charges.append(float(line[70:76].strip()))
            except:
                all_charges.append(0.0)

        # Other frames
        number_of_branch = len(branch_start_numbers)
        for num, start_num in enumerate(branch_start_numbers):
            branch_line = lines[start_num]

            parent_id = int(branch_line.split()[1])
            son_id = int(branch_line.split()[2])

            each_torsion_bond_series = [parent_id, son_id]
            self.torsion_bond_series.append(each_torsion_bond_series)

            if num == number_of_branch - 1:
                _the_branch_lines = [
                    x.strip()
                    for x in lines[start_num:]
                    if x.startswith("ATOM") or x.startswith("HETATM")
                ]

            else:
                end_num = branch_start_numbers[num + 1]
                _the_branch_lines = [
                    x.strip()
                    for x in lines[start_num:end_num]
                    if x.startswith("ATOM") or x.startswith("HETATM")
                ]

            each_frame_all_atoms_index = []
            each_frame_heavy_atoms_index = []

            for line in _the_branch_lines:
                atom_num = int(line.split()[1])

                atom_ad4_type = line[77:79].strip()
                atom_xs_type = self.atomtype_mapping[atom_ad4_type]

                self.lig_all_atoms_ad4_types.append(atom_ad4_type)
                self.lig_all_atoms_xs_types.append(atom_xs_type)

                # xyz of each atom
                x, y, z = self._get_xyz_from_line(line)

                atom_xyz = np.c_[x, y, z][0]
                lig_all_atoms_xyz.append(atom_xyz)
                each_frame_all_atoms_index.append(atom_num - 1)

                number_of_heavy_atom = 0
                if atom_xs_type != "dummy":
                    number_of_heavy_atom += 1

                    self.heavy_atoms_previous_series.append(atom_num)

                    index = atom_num - (self.number_of_H + 1)
                    self.heavy_atoms_current_index.append(index)
                    each_frame_heavy_atoms_index.append(index)

                    init_lig_heavy_atoms_xyz.append(atom_xyz)
                    self.lig_heavy_atoms_element.append(atom_xs_type.split("_")[0])
                    self.lig_heavy_atoms_ad4_types.append(atom_ad4_type)
                    self.lig_heavy_atoms_xs_types.append(atom_xs_type)
                    self.origin_heavy_atoms_lines.append(line)

                    # atom selection related
                    atomnames_heavy_atoms.append(line[12:16].strip())
                    chains_heavy_atoms.append(line[21])
                    residue_names_heavy_atoms.append(line[17:20].strip())
                    residue_index_heavy_atoms.append(line[22:26].strip())
                    try:
                        charges.append(float(line[70:76].strip()))
                    except:
                        charges.append(0.0)
                else:
                    self.number_of_H += 1
                try:
                    all_charges.append(float(line[70:76].strip()))
                except:
                    all_charges.append(0.0)

            self.number_of_heavy_atoms_in_every_frame.append(number_of_heavy_atom)

            self.frame_all_atoms_index_list.append(each_frame_all_atoms_index)
            self.frame_heavy_atoms_index_list.append(each_frame_heavy_atoms_index)

        init_lig_heavy_atoms_xyz = torch.from_numpy(np.array(init_lig_heavy_atoms_xyz)).to(
            torch.float32
        )
        lig_all_atoms_xyz = torch.from_numpy(np.array(lig_all_atoms_xyz)).to(torch.float32)

        self.init_lig_heavy_atoms_xyz = torch.zeros(
            self.number_of_poses, len(init_lig_heavy_atoms_xyz), 3
        )
        self.lig_all_atoms_xyz = torch.zeros(self.number_of_poses, len(lig_all_atoms_xyz), 3)

        self.init_lig_heavy_atoms_xyz[0] = init_lig_heavy_atoms_xyz
        self.lig_all_atoms_xyz[0] = lig_all_atoms_xyz

        ligand_center = torch.mean(init_lig_heavy_atoms_xyz, dim=0)
        self.ligand_center = torch.zeros(self.number_of_poses, 3)

        self.ligand_center[0] = ligand_center

        self.lig_all_atoms_indices = [x for x in range(len(lig_all_atoms_xyz))]

        # prepare the ligand dataframe
        self.dataframe_ha_["ad4_types"] = self.lig_heavy_atoms_ad4_types
        self.dataframe_ha_["xs_types"] = self.lig_heavy_atoms_xs_types
        self.dataframe_ha_["atomname"] = atomnames_heavy_atoms
        self.dataframe_ha_["element"] = self.lig_heavy_atoms_element
        self.dataframe_ha_["chain"] = chains_heavy_atoms
        self.dataframe_ha_["resname"] = residue_names_heavy_atoms
        self.dataframe_ha_["resSeq"] = residue_index_heavy_atoms
        self.dataframe_ha_["x"] = init_lig_heavy_atoms_xyz[:, 0]
        self.dataframe_ha_["y"] = init_lig_heavy_atoms_xyz[:, 1]
        self.dataframe_ha_["z"] = init_lig_heavy_atoms_xyz[:, 2]
        self.dataframe_ha_["charge"] = charges
        self.heavy_atom_charges = torch.tensor(charges, dtype=torch.float32)
        self.all_charges = torch.tensor(all_charges, dtype=torch.float32)

        return self

    def update_ligand_bonded_information(self):
        self.number_of_frames = len(self.frame_heavy_atoms_index_list)
        self.number_of_heavy_atoms = len(self.init_lig_heavy_atoms_xyz[0])

        self.series_to_index_dict = dict(
            zip(self.heavy_atoms_previous_series, self.heavy_atoms_current_index)
        )
        self.torsion_bond_index_matrix = torch.zeros(
            self.number_of_heavy_atoms, self.number_of_heavy_atoms
        )

        for i in self.torsion_bond_series:
            Y = self.series_to_index_dict[i[0]]
            X = self.series_to_index_dict[i[1]]

            self.torsion_bond_index.append([Y, X])
            self.torsion_bond_index_matrix[Y, X] = 1

            self.torsion_bond_index_matrix[X, Y] = 1

        return self

    def _lig_carbon_is_hydrophobic(self, carbon_index, candidate_neighbors_indices):
        the_lig_carbon_is_hydrophobic = True

        if carbon_index in self.lig_carbon_is_hydrophobic_dict.keys():
            the_lig_carbon_is_hydrophobic = self.lig_carbon_is_hydrophobic_dict[carbon_index]
        else:
            for candi_neighb_index in candidate_neighbors_indices:
                if carbon_index == candi_neighb_index:
                    continue
                else:
                    candi_d = torch.sqrt(
                        torch.sum(
                            torch.square(
                                self.lig_all_atoms_xyz[0][carbon_index]
                                - self.lig_all_atoms_xyz[0][candi_neighb_index]
                            )
                        )
                    )
                    if (
                        candi_d
                        <= self.covalent_radii_dict[self.lig_all_atoms_ad4_types[carbon_index]]
                        + self.covalent_radii_dict[self.lig_all_atoms_ad4_types[candi_neighb_index]]
                    ):
                        if not self.lig_all_atoms_ad4_types[candi_neighb_index] in [
                            "H",
                            "HD",
                            "C",
                            "A",
                        ]:
                            the_lig_carbon_is_hydrophobic = False
                            break

        self.lig_carbon_is_hydrophobic_dict[carbon_index] = the_lig_carbon_is_hydrophobic

        if the_lig_carbon_is_hydrophobic == False:
            the_lig_atom_xs = "C_P"
        else:
            the_lig_atom_xs = "C_H"

        return the_lig_atom_xs

    def _lig_atom_is_hbdonor(self, lig_atom_index, candidate_neighbors_indices):
        the_lig_atom_is_hbdonor = False

        if lig_atom_index in self.lig_atom_is_hbdonor_dict.keys():
            the_lig_atom_is_hbdonor = self.lig_atom_is_hbdonor_dict[lig_atom_index]
        else:
            for candi_neighb_index in candidate_neighbors_indices:
                if lig_atom_index == candi_neighb_index:
                    continue
                else:
                    if self.lig_all_atoms_ad4_types[candi_neighb_index] == "HD":
                        candi_d = torch.sqrt(
                            torch.sum(
                                torch.square(
                                    self.lig_all_atoms_xyz[0][lig_atom_index]
                                    - self.lig_all_atoms_xyz[0][candi_neighb_index]
                                )
                            )
                        )
                        if (
                            candi_d
                            <= self.covalent_radii_dict[
                                self.lig_all_atoms_ad4_types[lig_atom_index]
                            ]
                            + self.covalent_radii_dict[
                                self.lig_all_atoms_ad4_types[candi_neighb_index]
                            ]
                        ):
                            the_lig_atom_is_hbdonor = True

        self.lig_atom_is_hbdonor_dict[lig_atom_index] = the_lig_atom_is_hbdonor

        atom_xs = self.lig_all_atoms_xs_types[lig_atom_index]

        if the_lig_atom_is_hbdonor == True:
            if atom_xs == "N_P":
                atom_xs = "N_D"
            elif atom_xs == "N_A":
                atom_xs = "N_DA"
            elif atom_xs == "O_A":
                atom_xs = "O_DA"
            else:
                print("atom xs Error ...")

        return atom_xs

    def update_heavy_atoms_xs_types(self):
        for atom_index, xs in enumerate(self.lig_all_atoms_xs_types):
            if xs == "dummy":
                continue

            if xs == "C_H":
                xs = self._lig_carbon_is_hydrophobic(atom_index, self.lig_all_atoms_indices)

            if xs in ["N_P", "N_A", "O_A"]:
                xs = self._lig_atom_is_hbdonor(atom_index, self.lig_all_atoms_indices)

            self.updated_lig_heavy_atoms_xs_types.append(xs)

        return self.updated_lig_heavy_atoms_xs_types

    def generate_frame_heavy_atoms_matrix(self):
        """
        Args:
            The indices of atoms in each frame including root.

        Returns:
            Matrix, the value is 1 if the two atoms in same frame, else 0.
            # shape (N, N), N is the number of heavy atoms
        """
        self.frame_heavy_atoms_matrix = torch.zeros(
            len(self.lig_heavy_atoms_ad4_types), len(self.lig_heavy_atoms_ad4_types)
        )
        root_heavy_atoms_pairs = list(
            itertools.product(self.root_heavy_atom_index, self.root_heavy_atom_index)
        )
        for i in root_heavy_atoms_pairs:
            self.frame_heavy_atoms_matrix[i[0], i[1]] = 1

        for heavy_atoms_list in self.frame_heavy_atoms_index_list:
            heavy_atoms_pairs = list(itertools.product(heavy_atoms_list, heavy_atoms_list))
            for i in heavy_atoms_pairs:
                self.frame_heavy_atoms_matrix[i[0], i[1]] = 1

        return self

    def cal_active_torsion(self):
        """Calculate number of active_torsion angles

        Returns:
            [int]: Number of active torsion angles
        """
        all_rotorX_indices = [bond[0] for bond in self.torsion_bond_index]
        for each_list in self.frame_heavy_atoms_index_list:
            if len(each_list) == 1 and each_list[0] not in all_rotorX_indices:
                self.inactive_torsion += 1

        self.active_torsion = self.number_of_frames - self.inactive_torsion

        return self

    def init_conformation_tentor(self, float_: float = 0.001):
        """Initialize the conformation vector (6+k)

        Args:
            float_ (float, optional): A small vector shift. Defaults to 0.001.

        Returns:
            init_cnfrs (tensorflow.Tensor): initial conformation vector.
        """

        xyz = self.init_lig_heavy_atoms_xyz[:, 0]
        number_of_frames = self.number_of_frames

        _other_vector = torch.zeros(self.number_of_poses, number_of_frames + 3)
        self.init_cnfrs = torch.cat((xyz, _other_vector), axis=1)

        self.cnfrs_ = [
            torch.cat((xyz, _other_vector), axis=1).clone().requires_grad_(),
        ]

        return self.init_cnfrs.requires_grad_()

    def _lig_neighbor_is_hbdonor(
        self, heavv_atom_charge_index, lig_atom_index, candidate_neighbors_indices
    ):
        the_lig_atom_is_hbdonor = False

        for candi_neighb_index in candidate_neighbors_indices:
            if lig_atom_index == candi_neighb_index:
                continue
            else:
                if self.lig_all_atoms_ad4_types[candi_neighb_index] == "HD":
                    candi_d = torch.sqrt(
                        torch.sum(
                            torch.square(
                                self.lig_all_atoms_xyz[0][lig_atom_index]
                                - self.lig_all_atoms_xyz[0][candi_neighb_index]
                            )
                        )
                    )
                    if (
                        candi_d
                        <= self.covalent_radii_dict[self.lig_all_atoms_ad4_types[lig_atom_index]]
                        + self.covalent_radii_dict[self.lig_all_atoms_ad4_types[candi_neighb_index]]
                    ):
                        the_lig_atom_is_hbdonor = True
                        self.heavy_atom_charges[heavv_atom_charge_index] += self.all_charges[
                            candi_neighb_index
                        ]

        self.lig_heavy_atom_is_hbdonor_dict[heavv_atom_charge_index] = the_lig_atom_is_hbdonor

    def update_charges_ishbond(self):
        flag = 0
        for atom_index, xs in enumerate(self.lig_all_atoms_xs_types):
            if xs == "dummy":
                flag += 1
                continue
            self._lig_neighbor_is_hbdonor(atom_index - flag, atom_index, self.lig_all_atoms_indices)
        self.lig_heavy_atom_is_hbdonor = torch.tensor(
            list(self.lig_heavy_atom_is_hbdonor_dict.values()), dtype=torch.bool
        )

    def get_atom_radius(self):
        for ir in range(len(self.lig_heavy_atoms_element)):
            try:
                atom_type = "radius_" + self.lig_heavy_atoms_element[ir]
                self.atom_radius.append(self.rldock_radii_dict[atom_type])

                atom_sb = "born_scale_" + self.lig_heavy_atoms_element[ir]
                self.atom_sb.append(self.rldock_radii_dict[atom_sb])
            except:
                self.atom_radius.append(self.rldock_radii_dict["radius_C"])
                self.atom_sb.append(self.rldock_radii_dict["born_scale_C"])

        self.atom_sb = torch.tensor(self.atom_sb, dtype=torch.float32)
        self.atom_radius = torch.tensor(self.atom_radius, dtype=torch.float32)

    def get_rb0_and_cal_pol_vector(self):
        self.get_atom_radius()

        n_atoms = len(self.lig_heavy_atoms_element)
        self.atom_rb0 = torch.zeros(n_atoms)

        self.init_lig_heavy_atoms_xyz = self.init_lig_heavy_atoms_xyz[0]

        diff = self.init_lig_heavy_atoms_xyz[:, None, :] - self.init_lig_heavy_atoms_xyz[None, :, :]
        self.distance_square = torch.sum(diff**2, dim=2)

        for ir in range(n_atoms):
            intb = 0.0
            radi = self.atom_radius[ir]

            dis_sq = self.distance_square[ir]
            dis = torch.sqrt(dis_sq)

            radj = self.atom_radius
            radj_sb = self.atom_sb * radj
            radc = dis + radj_sb

            mask = dis != 0

            Lij = torch.where(
                radi >= radc,
                torch.zeros_like(dis),
                torch.where(radi > (dis - radj_sb), radi, dis - radj_sb),
            )
            Uij = dis + radj_sb

            Lij_nonzero = (Lij != 0) & mask
            Uij_nonzero = (Uij != 0) & mask

            if Lij_nonzero.any() and Uij_nonzero.any():
                intb += 0.5 * torch.sum(
                    (1.0 / Lij[Lij_nonzero] - 1.0 / Uij[Uij_nonzero])
                    + (
                        (radj_sb[Lij_nonzero] ** 2 / (4.0 * dis[Lij_nonzero]))
                        - dis[Lij_nonzero] / 4.0
                    )
                    * (1.0 / (Lij[Lij_nonzero] ** 2) - 1.0 / (Uij[Uij_nonzero] ** 2))
                    + (1.0 / (2.0 * dis[Lij_nonzero]))
                    * torch.log(Lij[Lij_nonzero] / Uij[Uij_nonzero])
                )

            self.atom_rb0[ir] = 1.0 / (1.0 / radi - intb)

        self.pol = 0.0
        P = PARAMETER()
        charges = self.heavy_atom_charges

        for il in range(n_atoms):
            for jl in range(il):
                rr_square = self.atom_rb0[il] * self.atom_rb0[jl]
                distance_sq = self.distance_square[il, jl]

                exp_term = torch.exp(-distance_sq / (4.0 * rr_square))
                denominator = distance_sq + rr_square * exp_term
                self.pol += P.pol_par * charges[il] * charges[jl] / torch.sqrt(denominator)

    def get_rb0_and_cal_pol(self):
        self.get_atom_radius()
        self.atom_rb0 = [0] * len(self.lig_heavy_atoms_element)
        self.distance_square = [
            [0.0 for j in range(len(self.lig_heavy_atoms_element))]
            for i in range(len(self.lig_heavy_atoms_element))
        ]
        for ir in range(len(self.lig_heavy_atoms_element)):
            intb = 0.0
            radi = self.atom_radius[ir]
            for jr in range(len(self.lig_heavy_atoms_element)):
                if jr != ir:
                    dis = math.sqrt(
                        (
                            self.init_lig_heavy_atoms_xyz[0][ir][0]
                            - self.init_lig_heavy_atoms_xyz[0][jr][0]
                        )
                        ** 2
                        + (
                            self.init_lig_heavy_atoms_xyz[0][ir][1]
                            - self.init_lig_heavy_atoms_xyz[0][jr][1]
                        )
                        ** 2
                        + (
                            self.init_lig_heavy_atoms_xyz[0][ir][2]
                            - self.init_lig_heavy_atoms_xyz[0][jr][2]
                        )
                        ** 2
                    )
                    self.distance_square[ir][jr] = dis**2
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

                    if Lij != 0 and Uij != 0:
                        intb += 0.5 * (
                            (1.0 / Lij - 1.0 / Uij)
                            + (
                                (radj_sb**2 / (4.0 * dis) - dis / 4.0)
                                * (1.0 / (Lij**2) - 1.0 / (Uij**2))
                            )
                            + (1.0 / (2.0 * dis)) * math.log(Lij / Uij)
                        )

            self.atom_rb0[ir] = 1.0 / (1.0 / radi - intb)

        self.pol = 0.0
        P = PARAMETER()
        for il in range(len(self.lig_heavy_atoms_element)):
            for jl in range(il):
                rr_square = self.atom_rb0[il] * self.atom_rb0[jl]
                self.pol += (
                    P.pol_par
                    * self.heavy_atom_charges[il]
                    * self.heavy_atom_charges[jl]
                    / math.sqrt(
                        self.distance_square[il][jl]
                        + rr_square * math.exp(-self.distance_square[il][jl] / (4.0 * rr_square))
                    )
                )


class LigandConformerGenerator(object):
    """Generator for ligand conformers. This class implements
    the sampler based ligand conformers generation by providing
    a scoring function.

    Methods
    -------
    scoring: the scoring method.

    Attributes
    ----------
    ligand: opendock.core.conformation.LigandConformation
        The ligand object.
    receptor: opendock.core.conformation.ReceptorConformer
        The receptor object.
    sampler: opendock.sampler.base.BaseSampler
        The sampler object.
    scoring_function: opendock.scorer.scoring_function.BaseScorer
        The scoring function object.
    n_steps: int, default = 100
        The sampling step.
    """

    def __init__(self, ligand=None, receptor=None, scoring_function=None, sampler=None, **kwargs):
        self.ligand = ligand
        self.receptor = receptor
        self.scoring_function = scoring_function
        self.sampler = sampler

        self.n_steps = kwargs.pop("n_steps", 100)

    def generate_cnfrs(self, n_steps=None):
        if n_steps is not None:
            self.n_steps = n_steps

        # start from initial cnfrs
        self.sampler.sampling(self.n_steps)
        return self.sampler.ligand_cnfrs_history_
