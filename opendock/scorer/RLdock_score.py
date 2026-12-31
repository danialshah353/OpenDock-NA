import math
import time

import torch

from opendock.core.RL_parameter import PARAMETER
from opendock.scorer.scoring_function import BaseScoringFunction


class RLdockSF(BaseScoringFunction):
    """RLDOCK-derived ligand scoring. scoring() evaluates RL-high.

    The separate scoring_low() function is not the surface-adjusted Vina scorer.
    """

    def __init__(
        self,
        receptor=None,
        ligand=None,
    ):
        super(RLdockSF, self).__init__(receptor=receptor, ligand=ligand)

        # variable of the protein-ligand interaction
        self.dist = torch.tensor([])
        self.P = PARAMETER()
        self.P.atom_radius = torch.tensor(self.P.atom_radius, dtype=torch.float32)
        self.M = None

        self.eq_length = None
        self.eql_lj = None
        self.eql_hb = None
        self.eql_sasa = None

        self.LJ_potential = 0
        self.hb = 0
        self.ele = 0
        self.internal_lj = 0

        self.self_lig = 0
        self.self_rec = 0
        self.pol = 0
        self.sasa = 0

        self.threshold_matrix = []
        self.distance_rec = []

        self.Forcefield_init()

    def Forcefield_init(self):
        P = self.P
        self.M = len(P.atom_radius)
        num_ligand_atom = self.num_of_lig_ha
        num_rec_atom = self.num_of_rec_ha
        # Initialize distance matrices
        self.eq_length = [[0.0 for _ in range(self.M)] for _ in range(self.M)]
        self.eql_lj = [[0.0 for _ in range(self.M)] for _ in range(self.M)]
        self.eql_hb = [[0.0 for _ in range(self.M)] for _ in range(self.M)]
        self.eql_sasa = [[0.0 for _ in range(self.M)] for _ in range(self.M)]

        for i in range(self.M):
            for j in range(self.M):
                self.eq_length[i][j] = P.atom_radius[i] + P.atom_radius[j]
                self.eql_lj[i][j] = self.eq_length[i][j] * P.LJ_cut
                self.eql_hb[i][j] = self.eq_length[i][j] * P.Hbond_max
                self.eql_sasa[i][j] = self.eq_length[i][j] + P.r_water * 2.0
        self.eql_lj = torch.tensor(self.eql_lj, dtype=torch.float32)
        self.eq_length = torch.tensor(self.eq_length, dtype=torch.float32)
        self.eql_hb = torch.tensor(self.eql_hb, dtype=torch.float32)
        self.eql_sasa = torch.tensor(self.eql_sasa, dtype=torch.float32)

        self.threshold_matrix = 2 * P.r_water + torch.tensor(
            [
                [
                    self.receptor.atom_radius[ir] + self.ligand.atom_radius[il]
                    for il in range(num_ligand_atom)
                ]
                for ir in range(num_rec_atom)
            ]
        )
        self.distance_rec = self.generate_intra_mtrx_receptor_rldock()

    def calculate_LJ_potential(self, lig, rec, distance):
        lig_indices = lig.type_idx
        rec_indices = rec.type_idx

        eql_lj_matrix = self.eql_lj[rec_indices][:, lig_indices]
        eq_length_matrix = self.eq_length[rec_indices][:, lig_indices]
        distance_tensor = distance

        rdis_matrix = self.P.equ_LJ * eq_length_matrix

        mask = distance_tensor < eql_lj_matrix

        valid_distances = distance_tensor[mask]
        valid_rdis = rdis_matrix[mask]

        dx = valid_rdis / valid_distances
        x6 = dx**6
        lj_values = x6**2 - x6

        lj_tmp = torch.sum(lj_values)

        if lj_tmp > 20.0:
            return torch.tensor(20.0, dtype=torch.float32)

        return lj_tmp

    def calculate_ele_hb(self, lig, rec, distance):
        lig_indices = lig.type_idx
        rec_indices = rec.type_idx

        lig_index = lig.type_index
        rec_index = rec.type_index

        lig_charges = lig.heavy_atom_charges.unsqueeze(0)
        rec_charges = rec.heavy_atom_charges.unsqueeze(1)
        lig_is_hbdonor = lig.lig_heavy_atom_is_hbdonor.unsqueeze(0)
        rec_is_hbdonor = rec.rec_heavy_atom_is_hbdonor.unsqueeze(1)
        eql_hb_matrix = self.eql_hb[rec_indices][:, lig_indices]
        eq_length_matrix = self.eq_length[rec_indices][:, lig_indices]
        distance_tensor = distance

        ele_matrix = self.P.ele_par * rec_charges * lig_charges / distance_tensor
        ele = torch.sum(ele_matrix)

        hbond_mask = rec_is_hbdonor | lig_is_hbdonor
        valid_distances = distance_tensor[hbond_mask]
        valid_lig_indices = lig_index.unsqueeze(0).expand(len(rec.type_idx), -1)[hbond_mask]
        valid_rec_indices = rec_index.unsqueeze(1).expand(-1, len(lig.type_idx))[hbond_mask]
        valid_eq_length = eq_length_matrix[valid_rec_indices, valid_lig_indices]

        dismax = self.P.Hbond_max * valid_eq_length
        dismin = self.P.Hbond_min * valid_eq_length

        valid_mask = valid_distances < eql_hb_matrix[valid_rec_indices, valid_lig_indices]

        valid_distances = valid_distances[valid_mask]
        dismax = dismax[valid_mask]
        dismin = dismin[valid_mask]

        hb_energy = torch.where(
            valid_distances > dismin,
            torch.tensor(1.0, dtype=torch.float32) - (valid_distances - dismin) / (dismax - dismin),
            torch.tensor(1.0, dtype=torch.float32),
        )

        hb = -torch.sum(hb_energy)

        return ele, hb

    def calculate_inter_lj(self, lig, distance_lig):
        lig_indices = lig.type_idx
        distance_tensor = distance_lig
        num_ligand_atoms = len(lig.type_idx)
        inter_lj_tmp = 0.0
        non_bond_mask = torch.ones((num_ligand_atoms, num_ligand_atoms), dtype=torch.bool)
        for ilig in range(num_ligand_atoms):
            non_bond_mask[ilig, lig.atom_bonds[ilig]] = 0
        non_bonded_mask = non_bond_mask.triu(diagonal=1)

        valid_distances = distance_tensor[non_bonded_mask]

        eql_lj_matrix = self.eql_lj[lig_indices][:, lig_indices]
        eq_length_matrix = self.eq_length[lig_indices][:, lig_indices]
        rdis_matrix = self.P.equ_LJ * eq_length_matrix

        valid_pairs_mask = valid_distances < eql_lj_matrix[non_bonded_mask]

        valid_distances = valid_distances[valid_pairs_mask]

        valid_rdis = rdis_matrix[non_bonded_mask][valid_pairs_mask]

        dx = valid_rdis / valid_distances
        x6 = dx**6
        lj_values = x6**2 - x6

        lj_tmp = torch.sum(lj_values)

        return lj_tmp

    def calculate_rb1(self, lig, rec, distance):
        lig_atom_radius = lig.atom_radius
        rec_atom_radius = rec.atom_radius
        lig_atom_sb = lig.atom_sb
        rec_atom_sb = rec.atom_sb
        lig_atom_rb0 = lig.atom_rb0
        rec_atom_rb0 = rec.atom_rb0
        num_ligand_atom = len(lig.atom_radius)
        num_rec_atom = len(rec.atom_radius)

        rb1_lig = torch.zeros(num_ligand_atom, dtype=torch.float32)
        rb1_rec = torch.zeros(num_rec_atom, dtype=torch.float32)

        for il in range(num_ligand_atom):
            radi = lig_atom_radius[il]
            intb = 0

            dis = distance[:, il]

            radj = rec_atom_radius
            sb_radj = rec_atom_sb * radj

            Lij = torch.ones(num_rec_atom)
            Uij = torch.ones(num_rec_atom)

            mask = radi < (dis + sb_radj)

            Lij[mask] = torch.where(
                radi > (dis[mask] - sb_radj[mask]), radi, dis[mask] - sb_radj[mask]
            )
            Uij[mask] = dis[mask] + sb_radj[mask]

            valid_mask = (Lij != 0) & (Uij != 0)
            if valid_mask.any():
                intb += 0.5 * torch.sum(
                    (1.0 / Lij[valid_mask] - 1.0 / Uij[valid_mask])
                    + ((sb_radj[valid_mask] ** 2 / (4.0 * dis[valid_mask])) - dis[valid_mask] / 4.0)
                    * (1.0 / (Lij[valid_mask] ** 2) - 1.0 / (Uij[valid_mask] ** 2))
                    + (1.0 / (2.0 * dis[valid_mask])) * torch.log(Lij[valid_mask] / Uij[valid_mask])
                )

            rb1_lig[il] = 1.0 / (1.0 / lig_atom_rb0[il] - intb)

        for ir in range(num_rec_atom):
            radi = rec_atom_radius[ir]
            intb = 0

            dis = distance[ir, :]

            radj = lig_atom_radius
            sb_radj = lig_atom_sb * radj

            Lij = torch.ones(num_ligand_atom)
            Uij = torch.ones(num_ligand_atom)

            mask = radi < (dis + sb_radj)

            Lij[mask] = torch.where(
                radi > (dis[mask] - sb_radj[mask]), radi, dis[mask] - sb_radj[mask]
            )
            Uij[mask] = dis[mask] + sb_radj[mask]

            valid_mask = (Lij != 0) & (Uij != 0)
            if valid_mask.any():
                intb += 0.5 * torch.sum(
                    (1.0 / Lij[valid_mask] - 1.0 / Uij[valid_mask])
                    + ((sb_radj[valid_mask] ** 2 / (4.0 * dis[valid_mask])) - dis[valid_mask] / 4.0)
                    * (1.0 / (Lij[valid_mask] ** 2) - 1.0 / (Uij[valid_mask] ** 2))
                    + (1.0 / (2.0 * dis[valid_mask])) * torch.log(Lij[valid_mask] / Uij[valid_mask])
                )

            rb1_rec[ir] = 1.0 / (1.0 / rec_atom_rb0[ir] - intb)

        return rb1_lig, rb1_rec

    def calculate_pol_self(
        self, lig, rec, distance_lig, distance_rec, distance, P, rb1_lig, rb1_rec
    ):
        lig_heavy_atom_charges = lig.heavy_atom_charges
        rec_heavy_atom_charges = rec.heavy_atom_charges

        rr_lig = rb1_lig.unsqueeze(1) * rb1_lig.unsqueeze(0)

        dis_squared = distance_lig**2
        pol_new_lig_matrix = (
            P.pol_par
            * lig_heavy_atom_charges.unsqueeze(1)
            * lig_heavy_atom_charges.unsqueeze(0)
            / torch.sqrt(dis_squared + rr_lig * torch.exp(-dis_squared / (4.0 * rr_lig)))
        )

        pol_new_lig_lower_triangle = torch.tril(pol_new_lig_matrix, diagonal=-1)
        pol_new_lig = torch.sum(pol_new_lig_lower_triangle)

        self_lig = torch.sum(
            0.5
            * P.pol_par
            * lig_heavy_atom_charges
            * lig_heavy_atom_charges
            * (1 / rb1_lig - 1 / lig.atom_rb0)
        )

        rr_rec = rb1_rec.unsqueeze(1) * rb1_rec.unsqueeze(0)
        dis_squared_rec = distance_rec**2
        pol_new_rec_matrix = (
            P.pol_par
            * rec_heavy_atom_charges.unsqueeze(1)
            * rec_heavy_atom_charges.unsqueeze(0)
            / torch.sqrt(dis_squared_rec + rr_rec * torch.exp(-dis_squared_rec / (4.0 * rr_rec)))
        )

        pol_new_rec_lower_triangle = torch.tril(pol_new_rec_matrix, diagonal=-1)
        pol_new_rec = torch.sum(pol_new_rec_lower_triangle)

        self_rec = torch.sum(
            0.5
            * P.pol_par
            * rec_heavy_atom_charges
            * rec_heavy_atom_charges
            * (1 / rb1_rec - 1 / rec.atom_rb0)
        )

        rr_lig_rec = rb1_rec.unsqueeze(1) * rb1_lig.unsqueeze(0)
        dis_lig_rec = distance
        dis_lig_rec_squared = dis_lig_rec**2
        pol_new_lig_rec = torch.sum(
            P.pol_par
            * rec_heavy_atom_charges.unsqueeze(1)
            * lig_heavy_atom_charges.unsqueeze(0)
            / torch.sqrt(
                dis_lig_rec_squared
                + rr_lig_rec * torch.exp(-dis_lig_rec_squared / (4.0 * rr_lig_rec))
            )
        )

        self.pol = pol_new_lig + pol_new_rec + pol_new_lig_rec - rec.pol - lig.pol
        self.self_lig = self_lig
        self.self_rec = self_rec

        return self.pol, self_lig, self_rec

    def calculate_rb1_low(self, lig, rec, distance):
        lig_atom_radius = lig.atom_radius
        rec_atom_radius = rec.atom_radius
        lig_atom_sb = lig.atom_sb
        rec_atom_sb = rec.atom_sb
        lig_atom_rb0 = lig.atom_rb0
        rec_atom_rb0 = rec.atom_rb0
        num_ligand_atom = len(lig.atom_radius)
        num_rec_atom = len(rec.atom_radius)

        rb1_lig = torch.zeros(num_ligand_atom, dtype=torch.float32)

        for il in range(num_ligand_atom):
            radi = lig_atom_radius[il]
            intb = 0

            dis = distance[:, il]

            radj = rec_atom_radius
            sb_radj = rec_atom_sb * radj

            Lij = torch.ones(num_rec_atom)
            Uij = torch.ones(num_rec_atom)

            mask = radi < (dis + sb_radj)

            Lij[mask] = torch.where(
                radi > (dis[mask] - sb_radj[mask]), radi, dis[mask] - sb_radj[mask]
            )
            Uij[mask] = dis[mask] + sb_radj[mask]

            valid_mask = (Lij != 0) & (Uij != 0)
            if valid_mask.any():
                intb += 0.5 * torch.sum(
                    (1.0 / Lij[valid_mask] - 1.0 / Uij[valid_mask])
                    + ((sb_radj[valid_mask] ** 2 / (4.0 * dis[valid_mask])) - dis[valid_mask] / 4.0)
                    * (1.0 / (Lij[valid_mask] ** 2) - 1.0 / (Uij[valid_mask] ** 2))
                    + (1.0 / (2.0 * dis[valid_mask])) * torch.log(Lij[valid_mask] / Uij[valid_mask])
                )

            rb1_lig[il] = 1.0 / (1.0 / lig_atom_rb0[il] - intb)

        return rb1_lig

    def calculate_pol_self_low(self, lig, rec, distance_lig, distance_rec, distance, P, rb1_lig):
        lig_heavy_atom_charges = lig.heavy_atom_charges
        rec_heavy_atom_charges = rec.heavy_atom_charges

        rr_lig = rb1_lig.unsqueeze(1) * rb1_lig.unsqueeze(0)

        dis_squared = distance_lig**2
        pol_new_lig_matrix = (
            P.pol_par
            * lig_heavy_atom_charges.unsqueeze(1)
            * lig_heavy_atom_charges.unsqueeze(0)
            / torch.sqrt(dis_squared + rr_lig * torch.exp(-dis_squared / (4.0 * rr_lig)))
        )

        pol_new_lig_lower_triangle = torch.tril(pol_new_lig_matrix, diagonal=-1)
        pol_new_lig = torch.sum(pol_new_lig_lower_triangle)

        self_lig = torch.sum(
            0.5
            * P.pol_par
            * lig_heavy_atom_charges
            * lig_heavy_atom_charges
            * (1 / rb1_lig - 1 / lig.atom_rb0)
        )

        rr_lig_rec = rec.atom_rb0.unsqueeze(1) * rb1_lig.unsqueeze(0)
        dis_lig_rec = distance
        dis_lig_rec_squared = dis_lig_rec**2
        pol_new_lig_rec = torch.sum(
            P.pol_par
            * rec_heavy_atom_charges.unsqueeze(1)
            * lig_heavy_atom_charges.unsqueeze(0)
            / torch.sqrt(
                dis_lig_rec_squared
                + rr_lig_rec * torch.exp(-dis_lig_rec_squared / (4.0 * rr_lig_rec))
            )
        )

        self.pol = pol_new_lig_rec
        self.self_lig = self_lig

        return self.pol, self_lig

    def SASA_Vall_low(self, P, r1, r2, dis):
        Vall = 0.0
        Rlarge = max(r1, r2)
        Rsmall = min(r1, r2)

        if dis < Rlarge + Rsmall:
            if Rlarge > dis + Rsmall:
                Vall = 4 * P.pi * Rsmall * Rsmall
            else:
                anglelarge = (Rlarge**2 + dis**2 - Rsmall**2) / (2 * Rlarge * dis)
                Hlarge = Rlarge * (1 - anglelarge)
                anglesmall = (Rsmall**2 + dis**2 - Rlarge**2) / (2 * Rsmall * dis)
                Hsmall = Rsmall * (1 - anglesmall)
                Vlarge = 2 * P.pi * Rlarge * Hlarge
                Vsmall = 2 * P.pi * Rsmall * Hsmall
                Vall = Vlarge + Vsmall

        return Vall

    def SASA_low(self, lig, rec, distance, P):
        sasa = 0.0
        for ilig in range(len(distance)):
            for id in range(len(distance[ilig])):
                alig_type_idx = lig.type_idx[ilig]
                arec_type_idx = rec.type_idx[id]
                dis = distance[ilig][id]

                rwater_i = P.atom_radius[alig_type_idx] + P.r_water
                rwater_j = P.atom_radius[arec_type_idx] + P.r_water

                if dis < self.eql_sasa[alig_type_idx][arec_type_idx]:
                    Vall1 = self.SASA_Vall_low(P, rwater_i, rwater_j, dis)
                    Vall2 = self.SASA_Vall_low(P, P.atom_radius[alig_type_idx], rwater_j, dis)
                    Vall3 = self.SASA_Vall_low(P, rwater_i, P.atom_radius[arec_type_idx], dis)

                    sasa += P.gamma_SASA * (Vall1 - Vall2 + Vall1 - Vall3) / P.rate_kcal_to_kt

        return sasa

    def SASA_Vall_low_vector(self, P, r1, r2, dis):
        Rlarge = torch.max(r1, r2)
        Rsmall = torch.min(r1, r2)

        condition = dis < Rlarge + Rsmall
        Vall = torch.zeros_like(Rlarge)

        mask_large = Rlarge > dis + Rsmall
        Vall[mask_large] = 4 * P.pi * Rsmall[mask_large] ** 2

        mask_small = ~mask_large & condition
        anglelarge = (Rlarge[mask_small] ** 2 + dis[mask_small] ** 2 - Rsmall[mask_small] ** 2) / (
            2 * Rlarge[mask_small] * dis[mask_small]
        )
        Hlarge = Rlarge[mask_small] * (1 - anglelarge)

        anglesmall = (Rsmall[mask_small] ** 2 + dis[mask_small] ** 2 - Rlarge[mask_small] ** 2) / (
            2 * Rsmall[mask_small] * dis[mask_small]
        )
        Hsmall = Rsmall[mask_small] * (1 - anglesmall)

        Vlarge = 2 * P.pi * Rlarge[mask_small] * Hlarge
        Vsmall = 2 * P.pi * Rsmall[mask_small] * Hsmall

        Vall[mask_small] = Vlarge + Vsmall

        return Vall

    def SASA_low_vector(self, lig, rec, distance, P):
        lig_type_idx = lig.type_idx
        rec_type_idx = rec.type_idx
        distance_matrix = distance

        rwater_i = P.atom_radius[lig_type_idx] + P.r_water
        rwater_j = P.atom_radius[rec_type_idx] + P.r_water

        mask = distance_matrix < self.eql_sasa[lig_type_idx[:, None], rec_type_idx]

        dis = distance_matrix[mask]

        rwater_i_expanded = rwater_i[:, None].expand(-1, rwater_j.size(0))
        rwater_j_expanded = rwater_j[None, :].expand(rwater_i.size(0), -1)

        rwater_i_broadcast = rwater_i_expanded[mask]
        rwater_j_broadcast = rwater_j_expanded[mask]

        Vall1 = self.SASA_Vall_low_vector(P, rwater_i_broadcast, rwater_j_broadcast, dis)
        Vall2 = self.SASA_Vall_low_vector(
            P,
            P.atom_radius[lig_type_idx][:, None].expand(-1, rwater_j.size(0))[mask],
            rwater_j_broadcast,
            dis,
        )
        Vall3 = self.SASA_Vall_low_vector(
            P,
            rwater_i_broadcast,
            P.atom_radius[rec_type_idx][None, :].expand(rwater_i.size(0), -1)[mask],
            dis,
        )

        sasa = torch.sum(P.gamma_SASA * (Vall1 - Vall2 + Vall1 - Vall3) / P.rate_kcal_to_kt)

        return sasa

    def scoring_low(self):
        time_begin = time.time()

        P = self.P

        rec = self.receptor
        lig = self.ligand

        distance = self.generate_pldist_mtrx()[0]

        distance_lig = self.generate_intra_mtrx_ligand_rldock()

        distance_rec = self.distance_rec

        self.LJ_potential = self.calculate_LJ_potential(lig, rec, distance)

        self.internal_lj = self.calculate_inter_lj(lig, distance_lig)

        time_pol_begin = time.time()

        time_pol_end = time.time()

        time_fist_stage = time.time()

        distance = distance.T

        self.sasa = self.SASA_low_vector(lig, rec, distance, P)

        time_sasa = time.time()

        return self.calculate_score(P.weight_focus1)

    def scoring(self):
        time_begin = time.time()
        P = self.P

        rec = self.receptor
        lig = self.ligand

        distance = self.generate_pldist_mtrx()[0]

        distance_lig = self.generate_intra_mtrx_ligand_rldock()

        distance_rec = self.distance_rec

        self.LJ_potential = self.calculate_LJ_potential(lig, rec, distance)

        self.ele, self.hb = self.calculate_ele_hb(lig, rec, distance)

        self.internal_lj = self.calculate_inter_lj(lig, distance_lig)

        time_pol_begin = time.time()
        rb1_lig, rb1_rec = self.calculate_rb1(lig, rec, distance)

        self.pol, self.self_lig, self.self_rec = self.calculate_pol_self(
            lig, rec, distance_lig, distance_rec, distance, P, rb1_lig, rb1_rec
        )

        time_pol_end = time.time()

        time_fist_stage = time.time()

        sasa_rec, sasa_lig = self.calculate_SASA(lig, rec, distance, P)

        self.sasa = P.gamma_SASA * (sasa_rec + sasa_lig) / P.rate_kcal_to_kt

        time_sasa = time.time()

        return self.calculate_score(P.weight_focus2, is_high=True)

    def scoring_linear(self):  # P:parameter  cmpl:receptor+ligand     fc:precaculate forcefield
        time_begin = time.time()
        P = self.P
        num_ligand_atom = self.num_of_lig_ha
        num_rec_atom = self.num_of_rec_ha

        rec = self.receptor
        lig = self.ligand

        distance = self.generate_pldist_mtrx()[0].T

        distance_lig = self.generate_intra_mtrx_ligand_rldock()

        distance_rec = self.generate_intra_mtrx_receptor_rldock()

        lj_tmp = 0

        for ilig in range(num_ligand_atom):
            for ir in range(num_rec_atom):
                dd = distance[ilig][ir]
                ligidx = lig.type_idx[ilig]
                recidx = rec.type_idx[ir]

                if dd < self.eql_lj[ligidx][recidx]:
                    lj_tmp += self.LJ(P, ligidx, recidx, dd)

                if lj_tmp > 10.0:
                    break
        self.LJ_potential = lj_tmp

        ele = 0
        hb = 0
        for ilig in range(num_ligand_atom):
            for irec in range(len(distance[ilig])):
                dd = distance[ilig][irec]
                ligidx = lig.type_idx[ilig]
                recidx = rec.type_idx[irec]

                ele += P.ele_par * lig.heavy_atom_charges[ilig] * rec.heavy_atom_charges[irec] / dd

                if lig.lig_heavy_atom_is_hbdonor[ilig] or rec.rec_heavy_atom_is_hbdonor[irec]:
                    if dd < self.eql_hb[ligidx][recidx]:
                        hb -= self.HB(P, ligidx, recidx, dd)

        self.ele = ele
        self.hb = hb

        inter_lj_tmp = 0
        for ilig in range(num_ligand_atom):
            for jlig in range(ilig):
                if jlig not in lig.atom_bonds[ilig]:
                    dd = distance_lig[ilig][jlig]
                    ligidx1 = lig.type_idx[ilig]
                    ligidx2 = lig.type_idx[jlig]
                    if dd < self.eql_lj[ligidx][ligidx2]:
                        inter_lj_tmp += self.LJ(P, ligidx1, ligidx2, dd)
        self.internal_lj = inter_lj_tmp

        # next is SF_High
        distance = distance.T

        rb1_lig = [0] * num_ligand_atom
        rb1_rec = [0] * num_rec_atom

        for il in range(num_ligand_atom):
            radi = lig.atom_radius[il]
            intb = 0

            for ir in range(num_rec_atom):
                radj = rec.atom_radius[ir]
                sb_radj = rec.atom_sb[ir] * radj
                Lij, Uij = 1, 1

                if radi < (distance[ir][il] + sb_radj):
                    if radi > (distance[ir][il] - sb_radj):
                        Lij = radi
                    else:
                        Lij = distance[ir][il] - sb_radj

                    Uij = distance[ir][il] + sb_radj

                    intb += 0.5 * (
                        (1.0 / Lij - 1.0 / Uij)
                        + (sb_radj**2 / (4.0 * distance[ir][il]) - distance[ir][il] / 4.0)
                        * (1.0 / (Lij**2) - 1.0 / (Uij**2))
                        + (1.0 / (2.0 * distance[ir][il])) * torch.log(Lij / Uij)
                    )

            rb1_lig[il] = 1.0 / (1.0 / lig.atom_rb0[il] - intb)

        for ir in range(num_rec_atom):
            radi = rec.atom_radius[ir]
            intb = 0

            for il in range(num_ligand_atom):
                radj = lig.atom_radius[il]
                sb_radj = lig.atom_sb[il] * radj
                Lij, Uij = 1, 1

                if radi < (distance[ir][il] + sb_radj):
                    if radi > (distance[ir][il] - sb_radj):
                        Lij = radi
                    else:
                        Lij = distance[ir][il] - sb_radj

                    Uij = distance[ir][il] + sb_radj

                    intb += 0.5 * (
                        (1.0 / Lij - 1.0 / Uij)
                        + (sb_radj**2 / (4.0 * distance[ir][il]) - distance[ir][il] / 4.0)
                        * (1.0 / (Lij**2) - 1.0 / (Uij**2))
                        + (1.0 / (2.0 * distance[ir][il])) * torch.log(Lij / Uij)
                    )

            rb1_rec[ir] = 1.0 / (1.0 / rec.atom_rb0[ir] - intb)

        pol_new_lig = 0.0
        pol_new_rec = 0.0
        pol_new_lig_rec = 0.0
        self_lig = 0
        self_rec = 0

        # POL NEW LIGAND
        for il in range(num_ligand_atom):
            for jl in range(il):
                dis = distance_lig[il][jl]
                rr = rb1_lig[il] * rb1_lig[jl]
                pol_new_lig += (
                    P.pol_par
                    * lig.heavy_atom_charges[il]
                    * lig.heavy_atom_charges[jl]
                    / math.sqrt(dis * dis + rr * math.exp(-dis * dis / (4.0 * rr)))
                )
            self_lig += (
                0.5
                * P.pol_par
                * lig.heavy_atom_charges[il]
                * lig.heavy_atom_charges[il]
                * (1.0 / rb1_lig[il] - 1.0 / lig.atom_rb0[il])
            )
        self.self_lig = self_lig
        # POL NEW RECEPTOR
        test = []
        for ir in range(num_rec_atom):
            for jr in range(ir):
                dis = distance_rec[ir][jr]
                rr = rb1_rec[ir] * rb1_rec[jr]
                pol_new_rec += (
                    P.pol_par
                    * rec.heavy_atom_charges[ir]
                    * rec.heavy_atom_charges[jr]
                    / math.sqrt(dis * dis + rr * math.exp(-dis * dis / (4.0 * rr)))
                )
            self_rec += (
                0.5
                * P.pol_par
                * rec.heavy_atom_charges[ir]
                * rec.heavy_atom_charges[ir]
                * (1.0 / rb1_rec[ir] - 1.0 / rec.atom_rb0[ir])
            )
        self.self_rec = self_rec

        # POL NEW LIGAND-RECEPTOR
        for ir in range(num_rec_atom):
            for il in range(num_ligand_atom):
                dis = distance[ir][il]
                rr = rb1_rec[ir] * rb1_lig[il]
                pol_new_lig_rec += (
                    P.pol_par
                    * rec.heavy_atom_charges[ir]
                    * lig.heavy_atom_charges[il]
                    / math.sqrt(dis * dis + rr * math.exp(-dis * dis / (4.0 * rr)))
                )

        # Final POL calculation
        self.pol = pol_new_lig + pol_new_rec + pol_new_lig_rec - rec.pol - lig.pol

        near_rec = [[] for _ in range(num_rec_atom)]
        near_lig = [[] for _ in range(num_ligand_atom)]

        threshold_matrix = 2 * P.r_water + torch.tensor(
            [
                [rec.atom_radius[ir] + lig.atom_radius[il] for il in range(num_ligand_atom)]
                for ir in range(num_rec_atom)
            ]
        )

        for ir in range(num_rec_atom):
            for il in range(num_ligand_atom):
                if distance[ir][il] < threshold_matrix[ir][il]:
                    near_rec[ir].append(il)
                    near_lig[il].append(ir)

        time_lig = time.time()

        time_sasa_rec = time.time()

        return self.calculate_score(P.weight_focus2)

    def calculate_SASA(self, lig, rec, distance, P):
        near_rec_mask = distance < self.threshold_matrix
        near_lig_mask = near_rec_mask.T

        num_ligand_atom = self.num_of_lig_ha
        num_rec_atom = self.num_of_rec_ha
        lig_positions = lig.pose_heavy_atoms_coords[0]

        sasa_rec = torch.tensor(0.0, dtype=torch.float32, requires_grad=True)
        time_rec_begin = time.time()
        for ir in range(num_rec_atom):
            rrr_rw = rec.atom_radius[ir] + P.r_water
            dsita = P.step_SASA / rrr_rw
            lig_radii = lig.atom_radius[near_rec_mask[ir]]
            if len(lig_radii) == 0:
                continue

            for j, ring_slice in enumerate(rec.radius_rw[ir]):
                sita = (j + 1) * dsita
                dphi = dsita * torch.sin(sita)
                ring_slice = torch.tensor(ring_slice, dtype=torch.float32, requires_grad=True)

                dis2lig = torch.sum(
                    (ring_slice[:, None, :] - lig_positions[near_rec_mask[ir]]) ** 2, dim=2
                )

                valid_lig_mask = dis2lig <= (lig_radii + P.r_water) ** 2

                num = valid_lig_mask.sum(dim=1).gt(0).sum()
                sasa_rec = sasa_rec + rrr_rw**2 * torch.sin(sita) * dsita * dphi * num
        time_rec_end = time.time()
        sasa_lig = torch.tensor(0.0, dtype=torch.float32, requires_grad=True)
        time_lig_begin = time.time()
        for il in range(num_ligand_atom):
            rrr_rw = lig.atom_radius[il] + P.r_water
            dsita = P.step_SASA / rrr_rw
            jmax = int(P.pi / dsita)
            for j in range(1, jmax + 1):
                sita = j * dsita
                dphi = dsita * torch.sin(sita)
                kmax = int(2 * P.pi / dphi) + 1

                phi = torch.arange(1, kmax + 1, dtype=torch.float) * dphi
                rx = (
                    rrr_rw * torch.sin(sita) * torch.cos(phi)
                    + lig.pose_heavy_atoms_coords[0][il][0]
                )
                ry = (
                    rrr_rw * torch.sin(sita) * torch.sin(phi)
                    + lig.pose_heavy_atoms_coords[0][il][1]
                )
                rz = rrr_rw * torch.cos(sita) + lig.pose_heavy_atoms_coords[0][il][2]
                rz = rz.unsqueeze(0)
                rz.expand_as(ry)

                rec_radii = rec.atom_radius[near_lig_mask[il]]
                rec_xyz = rec.rec_heavy_atoms_xyz[near_lig_mask[il]]

                dis2lig = (
                    (rx.unsqueeze(1) - rec_xyz[:, 0]) ** 2
                    + (ry.unsqueeze(1) - rec_xyz[:, 1]) ** 2
                    + (rz.unsqueeze(1) - rec_xyz[:, 2]) ** 2
                )

                valid_rec_mask = dis2lig <= (rec_radii + P.r_water) ** 2
                num = valid_rec_mask.sum(dim=1).gt(0).sum()
                sasa_lig = sasa_lig + rrr_rw**2 * torch.sin(sita) * dsita * dphi * num
        time_lig_end = time.time()
        return sasa_rec, sasa_lig

    def LJ(self, P, i, j, distance):
        # LJ index starts from 1 in calculation, 0 cannot be divided.
        rdis = P.equ_LJ * self.eq_length[i][j]
        dx = rdis / distance
        x6 = dx**6
        return x6**2 - x6

    def HB(self, P, i, j, distance):
        # Calculate hydrogen bond potentials
        dismax = P.Hbond_max * self.eq_length[i][j]
        dismin = P.Hbond_min * self.eq_length[i][j]
        if distance > dismin:
            HB_energy = torch.tensor(1.0, dtype=torch.float32) - (distance - dismin) / (
                dismax - dismin
            )
        else:
            HB_energy = torch.tensor(1.0, dtype=torch.float32)
        return HB_energy

    def calculate_score(self, w, is_high=False):
        if is_high:
            score = (
                self.LJ_potential * w[0]
                + self.ele * w[1]
                + self.pol * w[2]
                + self.self_lig * w[3]
                + self.sasa * w[4]
                + self.hb * w[5]
                + self.internal_lj * w[6]
                + self.self_rec * w[7]
            )
        else:
            score = (
                self.LJ_potential * w[0]
                + self.ele * w[1]
                + self.pol * w[2]
                + self.self_lig * w[3]
                + self.sasa * w[4]
                + self.hb * w[5]
                + self.internal_lj * w[6]
            )

        return score.unsqueeze(0).unsqueeze(0)
