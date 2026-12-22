import numpy as np
import torch
import os, sys
import time
from opendock.core.utils import *
from opendock.core.RL_parameter import PARAMETER
from opendock.scorer.scoring_function import BaseScoringFunction
from opendock.core.receptor import Receptor
from opendock.core.ligand import Ligand
from opendock.core.conformation import LigandConformation
import math
import time
class RLdockSF(BaseScoringFunction):
    """Vina scoring function. This is a pytorch implementation of the
    popular Vina score. This scoring function considers guassian terms,
    hydrogen bonds, and other terms.

    Methods
    -------
    cal_inter_repulsive: calculate the inter-molecular repulsive energy \
        between the ligand and the receptor.
    cal_intra_repulsive: calculate the intra-molecular repulsive energy \
        of the ligand itself.
    scoring: calculate the binding energy between the ligand and the receptor.
    """

    def __init__(self,
                 receptor=None,
                 ligand=None,
                 ):
        # inheritant from base class
        super(RLdockSF, self).__init__(receptor=receptor, ligand=ligand)

        # variable of the protein-ligand interaction
        self.dist = torch.tensor([])
        self.P=PARAMETER()
        self.P.atom_radius=torch.tensor(self.P.atom_radius, dtype=torch.float32)
        self.M = None  # Number of atom types (set later)
       
       
        self.eq_length = None
        self.eql_lj = None
        self.eql_hb = None
        self.eql_sasa = None
        
        self.LJ_potential = 0
        self.hb=0
        self.ele=0
        self.internal_lj = 0
        
        self.self_lig=0
        self.self_rec=0
        self.pol=0
        self.sasa  = 0
        
        self.threshold_matrix = []
        self.distance_rec = []
        
        self.Forcefield_init()
    
    
    def Forcefield_init(self):
        P=self.P
        self.M = len(P.atom_radius)
        num_ligand_atom = self.num_of_lig_ha
        num_rec_atom =  self.num_of_rec_ha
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
            [[self.receptor.atom_radius[ir] + self.ligand.atom_radius[il] for il in range(num_ligand_atom)] for ir in range(num_rec_atom)]
        )
        self.distance_rec = self.generate_intra_mtrx_receptor_rldock()
                
                
    def calculate_LJ_potential(self,lig, rec, distance):
        # 提取分子类型索引并转换为 tensor
        # lig_indices = torch.tensor(lig.type_idx, dtype=torch.long)
        # rec_indices = torch.tensor(rec.type_idx, dtype=torch.long)
        lig_indices = lig.type_idx
        rec_indices = rec.type_idx

        # 获取 LJ 参数矩阵
        # self.eql_lj = torch.tensor(self.eql_lj, dtype=torch.float32)
        # self.eq_length = torch.tensor(self.eq_length, dtype=torch.float32)
        eql_lj_matrix = self.eql_lj[rec_indices][:, lig_indices]  # (num_ligand_atom, num_rec_atom)
        eq_length_matrix = self.eq_length[rec_indices][:, lig_indices]  # (num_ligand_atom, num_rec_atom)
        # print("eql_lj_matrix",eql_lj_matrix.shape)
        # print("eq_length_matrix",eq_length_matrix.shape)
        # 转换距离为 tensor
        distance_tensor =distance
        #distance_tensor = torch.tensor(distance, dtype=torch.float32)

        # 计算 rdis 矩阵
        rdis_matrix = self.P.equ_LJ * eq_length_matrix

        # 找出所有满足条件的距离
        mask = distance_tensor < eql_lj_matrix  # (num_ligand_atom, num_rec_atom)

        # 计算符合条件的 Lennard-Jones 势能
        valid_distances = distance_tensor[mask]
        valid_rdis = rdis_matrix[mask]

        dx = valid_rdis / valid_distances
        x6 = dx ** 6
        lj_values = x6 ** 2 - x6

        # 计算总势能
        #lj_tmp = torch.sum(lj_values).item()
        lj_tmp = torch.sum(lj_values)

        # 如果势能超过阈值，停止计算
        if lj_tmp > 20.0:
            return torch.tensor(20.0, dtype=torch.float32)  # 提前返回

        return lj_tmp
    def calculate_ele_hb(self,lig, rec, distance):
        # 提取所需数据并转换为 tensor
        lig_indices = lig.type_idx
        rec_indices = rec.type_idx
        
        lig_index=lig.type_index
        rec_index=rec.type_index

        lig_charges = lig.heavy_atom_charges.unsqueeze(0)  # (num_ligand_atom, 1)
        rec_charges = rec.heavy_atom_charges.unsqueeze(1)  # (1, num_rec_atom)
        lig_is_hbdonor =lig.lig_heavy_atom_is_hbdonor.unsqueeze(0)
        rec_is_hbdonor =rec.rec_heavy_atom_is_hbdonor.unsqueeze(1)
        #print("lig_is_hbdonor",lig_is_hbdonor)
        eql_hb_matrix = self.eql_hb[rec_indices][:, lig_indices]  # (num_ligand_atom, num_rec_atom)
        eq_length_matrix = self.eq_length[rec_indices][:, lig_indices]  # (num_ligand_atom, num_rec_atom)
        #print("eql_hb_matrix",eql_hb_matrix.shape)
        distance_tensor = distance  # (num_ligand_atom, num_rec_atom)
        
        if False:
            zero_indices = (distance_tensor == 0).nonzero()
            print("***********************************")
            print("zero_indices",zero_indices)
        
            nan_mask = torch.isnan(distance_tensor)

            # 使用 torch.nonzero() 获取 NaN 的索引
            nan_indices = torch.nonzero(nan_mask).squeeze()

            #print("NaN indices:", nan_indices)
        
            test=self.P.ele_par * rec_charges * lig_charges
            print("test",test.shape)
            print("test",test)
            print("distance_tensor",distance_tensor.shape)
            print("Min value of distance_tensor:", torch.min(distance_tensor))


        # 计算静电能量 ele
        ele_matrix = self.P.ele_par * rec_charges * lig_charges / distance_tensor  # Broadcasting (num_ligand_atom, num_rec_atom)
        # ele = torch.sum(ele_matrix).item()
        #print("ele_matrix",ele_matrix.shape)
        ele = torch.sum(ele_matrix)
        if False:
            if torch.isnan(ele_matrix).any():
                print("NaN detected in ele_matrix")
            if torch.isinf(ele_matrix).any():
                print("Inf detected in ele_matrix")
            print("ele",ele)
            print("***********************************")
        #print("ele",ele)

        # 计算氢键能量 hb
        hbond_mask = rec_is_hbdonor | lig_is_hbdonor  # (num_ligand_atom, num_rec_atom)
        #print("hbond_mask",hbond_mask.shape)
        valid_distances = distance_tensor[hbond_mask]
        #print("valid_distances",valid_distances.shape)
        valid_lig_indices = lig_index.unsqueeze(0).expand(len(rec.type_idx),-1)[hbond_mask]
        valid_rec_indices = rec_index.unsqueeze(1).expand(-1,len(lig.type_idx))[hbond_mask]
        # print("valid_lig_indices",valid_lig_indices.shape)
        # print("valid_rec_indices",valid_rec_indices.shape)
        valid_eq_length = eq_length_matrix[valid_rec_indices,valid_lig_indices]
        #print("valid_eq_length",valid_eq_length.shape)

        dismax = self.P.Hbond_max * valid_eq_length
        dismin = self.P.Hbond_min * valid_eq_length
         
        valid_mask = valid_distances < eql_hb_matrix[valid_rec_indices, valid_lig_indices]
    
        valid_distances = valid_distances[valid_mask]
        dismax =dismax[valid_mask]
        dismin =dismin[valid_mask]


        hb_energy = torch.where(
            valid_distances > dismin,
            torch.tensor(1.0, dtype=torch.float32) - (valid_distances - dismin) / (dismax - dismin),
            torch.tensor(1.0, dtype=torch.float32) 
        )

        # hb = -torch.sum(hb_energy).item()
        hb = -torch.sum(hb_energy)

        return ele, hb
    def calculate_inter_lj(self,lig, distance_lig):
        # 提取配体的类型索引
        
        #print("distance_lig",distance_lig)
        # zero_indices = (distance_lig == 0).nonzero()
        # print("***********************************")
        # print("zero_indices",zero_indices)
        # print("***********************************")
        lig_indices = lig.type_idx # (num_ligand_atom,)
        # 提取所有配体原子之间的距离
        distance_tensor =distance_lig # (num_ligand_atom, num_ligand_atom)
        # 获取配体原子之间的 LJ 参数矩阵
        num_ligand_atoms = len(lig.type_idx)
        # 初始化 LJ 计算的临时变量
        inter_lj_tmp = 0.0
        # 创建布尔掩码，标记原子对是否存在键（即：是否在 atom_bonds 中）
        non_bond_mask = torch.ones((num_ligand_atoms, num_ligand_atoms), dtype=torch.bool)
        for ilig in range(num_ligand_atoms):
            non_bond_mask[ilig, lig.atom_bonds[ilig]] = 0
        # 使用布尔掩码去掉配体原子对中已经有键的部分
        non_bonded_mask = non_bond_mask.triu(diagonal=1) # 只保留三角矩阵的上半部分（避免重复计算）
        #print("non_bonded_mask",non_bonded_mask,non_bonded_mask.shape)
       
        valid_distances = distance_tensor[non_bonded_mask]  # (num_valid_pairs,)
        #print("valid_distances",valid_distances.shape)

        eql_lj_matrix =self.eql_lj[lig_indices][:, lig_indices]
        eq_length_matrix =self.eq_length[lig_indices][:, lig_indices]
        rdis_matrix = self.P.equ_LJ * eq_length_matrix
       
        valid_pairs_mask = valid_distances < eql_lj_matrix[non_bonded_mask]  # (num_valid_pairs,)
       
        valid_distances = valid_distances[valid_pairs_mask]
      
        valid_rdis = rdis_matrix[non_bonded_mask][valid_pairs_mask]
        
        dx = valid_rdis / valid_distances
        x6 = dx ** 6
        lj_values = x6 ** 2 - x6

        # 计算总势能
        # lj_tmp = torch.sum(lj_values).item()
        lj_tmp = torch.sum(lj_values)

        return lj_tmp
    
    
    def calculate_rb1(self, lig, rec, distance):
        # 转换为Tensor，以便进行批量计算
        lig_atom_radius = lig.atom_radius
        rec_atom_radius = rec.atom_radius
        lig_atom_sb = lig.atom_sb
        rec_atom_sb = rec.atom_sb
        lig_atom_rb0 = lig.atom_rb0
        rec_atom_rb0 = rec.atom_rb0
        num_ligand_atom = len(lig.atom_radius)
        num_rec_atom = len(rec.atom_radius)

        # 计算 rb1_lig 和 rb1_rec 初始化为0
        rb1_lig = torch.zeros(num_ligand_atom, dtype=torch.float32)
        rb1_rec = torch.zeros(num_rec_atom, dtype=torch.float32)

        # ************************calculate rb-ligand**********
        for il in range(num_ligand_atom):
            radi = lig_atom_radius[il]  # 配体原子的初始半径
            intb = 0  # 初始化积分值

            # 获取配体到受体的距离
            dis = distance[:, il]  # 配体第il个原子与所有受体的距离
            #print("dis",dis,dis.shape)
            
            # 计算受体的半径和缩放半径
            radj = rec_atom_radius
            sb_radj = rec_atom_sb * radj
            
            # 计算Lij和Uij
            Lij = torch.ones(num_rec_atom)
            Uij = torch.ones(num_rec_atom)

            # 使用条件操作（torch.where）来更新Lij和Uij
            mask = radi < (dis + sb_radj)
            #mask_1 = mask & (radi > (dis - sb_radj))
            
            # 更新Lij和Uij
            Lij[mask] = torch.where(radi > (dis[mask] - sb_radj[mask]), radi, dis[mask] - sb_radj[mask])
            Uij[mask] = dis[mask] + sb_radj[mask]
            
            # 更新intb值，使用条件掩码
            valid_mask = (Lij != 0) & (Uij != 0)
            if valid_mask.any():
                intb += 0.5 * torch.sum(
                    (1. / Lij[valid_mask] - 1. / Uij[valid_mask]) +
                    ((sb_radj[valid_mask] ** 2 / (4. * dis[valid_mask])) - dis[valid_mask] / 4.) *
                    (1. / (Lij[valid_mask] ** 2) - 1. / (Uij[valid_mask] ** 2)) +
                    (1. / (2. * dis[valid_mask])) * torch.log(Lij[valid_mask] / Uij[valid_mask])
                )
            
            # 更新配体的修正半径
            rb1_lig[il] = 1. / (1. / lig_atom_rb0[il] - intb)
        
        #print("finish rb1_lig update")
        
        # ************************calculate rb-receptor**********
        for ir in range(num_rec_atom):
            radi = rec_atom_radius[ir]  # 受体原子的初始半径
            intb = 0  # 初始化积分值
            
            # 获取受体到配体的距离
            dis = distance[ir, :]  # 受体第ir个原子与所有配体的距离
            
            # 计算配体的半径和缩放半径
            radj = lig_atom_radius
            sb_radj = lig_atom_sb * radj
            
            # 计算Lij和Uij
            Lij = torch.ones(num_ligand_atom)
            Uij = torch.ones(num_ligand_atom)

            # 使用条件操作（torch.where）来更新Lij和Uij
            mask = radi < (dis + sb_radj)
            #mask = mask & (radi > (dis - sb_radj))
            
            # 更新Lij和Uij
            Lij[mask] = torch.where(radi > (dis[mask] - sb_radj[mask]), radi, dis[mask] - sb_radj[mask])
            Uij[mask] = dis[mask] + sb_radj[mask]
            
            # 更新intb值，使用条件掩码
            valid_mask = (Lij != 0) & (Uij != 0)
            if valid_mask.any():
                intb += 0.5 * torch.sum(
                    (1. / Lij[valid_mask] - 1. / Uij[valid_mask]) +
                    ((sb_radj[valid_mask] ** 2 / (4. * dis[valid_mask])) - dis[valid_mask] / 4.) *
                    (1. / (Lij[valid_mask] ** 2) - 1. / (Uij[valid_mask] ** 2)) +
                    (1. / (2. * dis[valid_mask])) * torch.log(Lij[valid_mask] / Uij[valid_mask])
                )
            
            # 更新受体的修正半径
            rb1_rec[ir] = 1. / (1. / rec_atom_rb0[ir] - intb)

        #print("finish rb1_rec update")

        return rb1_lig, rb1_rec
    
    def calculate_pol_self(self, lig, rec, distance_lig, distance_rec, distance, P,rb1_lig,rb1_rec):
        # 将原子电荷、修正半径和距离矩阵转换为张量以便批量计算
        lig_heavy_atom_charges = lig.heavy_atom_charges
        rec_heavy_atom_charges = rec.heavy_atom_charges
              
        # ************************** 计算 POL NEW LIGAND ******************
        # 计算配体原子间的 POL
        rr_lig = rb1_lig.unsqueeze(1) * rb1_lig.unsqueeze(0)  # 广播计算配体修正半径的乘积
    
        dis_squared = distance_lig ** 2
        pol_new_lig_matrix  = P.pol_par * lig_heavy_atom_charges.unsqueeze(1) * lig_heavy_atom_charges.unsqueeze(0) / torch.sqrt(dis_squared + rr_lig * torch.exp(-dis_squared  / (4.0 * rr_lig)))
        
        pol_new_lig_lower_triangle = torch.tril(pol_new_lig_matrix, diagonal=-1)  # `diagonal=-1` 确保不包括对角线
        pol_new_lig = torch.sum(pol_new_lig_lower_triangle)
        
        # 计算配体自体的 POL
        self_lig = torch.sum(
            0.5 * P.pol_par * lig_heavy_atom_charges * lig_heavy_atom_charges *
            (1/rb1_lig - 1/lig.atom_rb0)  # 原始修正半径和新修正半径的差
        )
        
        # ************************** 计算 POL NEW RECEPTOR ******************
        # 计算受体原子间的 POL
        rr_rec = rb1_rec.unsqueeze(1) * rb1_rec.unsqueeze(0)  # 广播计算受体修正半径的乘积
        dis_squared_rec = distance_rec**2  # 受体原子间的距离
        pol_new_rec_matrix = P.pol_par * rec_heavy_atom_charges.unsqueeze(1) * rec_heavy_atom_charges.unsqueeze(0) /torch.sqrt(dis_squared_rec+ rr_rec * torch.exp(-dis_squared_rec / (4.0 * rr_rec)))
        
        pol_new_rec_lower_triangle = torch.tril(pol_new_rec_matrix, diagonal=-1)  # `diagonal=-1` 确保不包括对角线
        #print("pol_new_rec_lower_triangle",pol_new_rec_lower_triangle[-1],pol_new_rec_lower_triangle.shape)
        pol_new_rec = torch.sum(pol_new_rec_lower_triangle)
        
        
        # 计算受体自体的 POL
        self_rec = torch.sum(
            0.5 * P.pol_par * rec_heavy_atom_charges * rec_heavy_atom_charges*
            (1/rb1_rec - 1/rec.atom_rb0)  # 原始修正半径和新修正半径的差
        )
        
        # ************************** 计算 POL NEW LIGAND-RECEPTOR ******************
        # 计算配体-受体间的 POL
        rr_lig_rec = rb1_rec.unsqueeze(1) * rb1_lig.unsqueeze(0)  # 广播计算配体和受体修正半径的乘积
        #print("rr_lig_rec",rr_lig_rec.shape)
        dis_lig_rec = distance  # 配体和受体的距离
        dis_lig_rec_squared = dis_lig_rec ** 2 
        pol_new_lig_rec = torch.sum(
            P.pol_par * rec_heavy_atom_charges.unsqueeze(1) * lig_heavy_atom_charges.unsqueeze(0) / 
             torch.sqrt(dis_lig_rec_squared+ rr_lig_rec * torch.exp(-dis_lig_rec_squared/ (4.0 * rr_lig_rec)))
        )

        # ************************** 最终 POL 计算 ******************
        # print("2 pol_new_lig",pol_new_lig)
        # print("2 pol_new_rec",pol_new_rec)
        # print("2 pol_new_lig_rec",pol_new_lig_rec)
        
        self.pol = pol_new_lig + pol_new_rec + pol_new_lig_rec - rec.pol - lig.pol
        #self.pol = pol_new_rec + pol_new_lig_rec - rec.pol - lig.pol
        self.self_lig = self_lig
        self.self_rec = self_rec

        return self.pol,self_lig,self_rec

    def calculate_rb1_low(self, lig,rec, distance):
        # 转换为Tensor，以便进行批量计算
        lig_atom_radius = lig.atom_radius
        rec_atom_radius = rec.atom_radius
        lig_atom_sb = lig.atom_sb
        rec_atom_sb = rec.atom_sb
        lig_atom_rb0 = lig.atom_rb0
        rec_atom_rb0 = rec.atom_rb0
        num_ligand_atom = len(lig.atom_radius)
        num_rec_atom = len(rec.atom_radius)

        # 计算 rb1_lig 和 rb1_rec 初始化为0
        rb1_lig = torch.zeros(num_ligand_atom, dtype=torch.float32)
        #rb1_rec = torch.zeros(num_rec_atom, dtype=torch.float32)

        # ************************calculate rb-ligand**********
        for il in range(num_ligand_atom):
            radi = lig_atom_radius[il]  # 配体原子的初始半径
            intb = 0  # 初始化积分值

            # 获取配体到受体的距离
            dis = distance[:, il]  # 配体第il个原子与所有受体的距离
            #print("dis",dis,dis.shape)
            
            # 计算受体的半径和缩放半径
            radj = rec_atom_radius
            sb_radj = rec_atom_sb * radj
            
            # 计算Lij和Uij
            Lij = torch.ones(num_rec_atom)
            Uij = torch.ones(num_rec_atom)

            # 使用条件操作（torch.where）来更新Lij和Uij
            mask = radi < (dis + sb_radj)
            #mask_1 = mask & (radi > (dis - sb_radj))
            
            # 更新Lij和Uij
            Lij[mask] = torch.where(radi > (dis[mask] - sb_radj[mask]), radi, dis[mask] - sb_radj[mask])
            Uij[mask] = dis[mask] + sb_radj[mask]
            
            # 更新intb值，使用条件掩码
            valid_mask = (Lij != 0) & (Uij != 0)
            if valid_mask.any():
                intb += 0.5 * torch.sum(
                    (1. / Lij[valid_mask] - 1. / Uij[valid_mask]) +
                    ((sb_radj[valid_mask] ** 2 / (4. * dis[valid_mask])) - dis[valid_mask] / 4.) *
                    (1. / (Lij[valid_mask] ** 2) - 1. / (Uij[valid_mask] ** 2)) +
                    (1. / (2. * dis[valid_mask])) * torch.log(Lij[valid_mask] / Uij[valid_mask])
                )
            
            # 更新配体的修正半径
            rb1_lig[il] = 1. / (1. / lig_atom_rb0[il] - intb)
        
        #print("finish rb1_lig update")
        
        # # ************************calculate rb-receptor**********
        # for ir in range(num_rec_atom):
        #     radi = rec_atom_radius[ir]  # 受体原子的初始半径
        #     intb = 0  # 初始化积分值
            
        #     # 获取受体到配体的距离
        #     dis = distance[ir, :]  # 受体第ir个原子与所有配体的距离
            
        #     # 计算配体的半径和缩放半径
        #     radj = lig_atom_radius
        #     sb_radj = lig_atom_sb * radj
            
        #     # 计算Lij和Uij
        #     Lij = torch.ones(num_ligand_atom)
        #     Uij = torch.ones(num_ligand_atom)

        #     # 使用条件操作（torch.where）来更新Lij和Uij
        #     mask = radi < (dis + sb_radj)
        #     #mask = mask & (radi > (dis - sb_radj))
            
        #     # 更新Lij和Uij
        #     Lij[mask] = torch.where(radi > (dis[mask] - sb_radj[mask]), radi, dis[mask] - sb_radj[mask])
        #     Uij[mask] = dis[mask] + sb_radj[mask]
            
        #     # 更新intb值，使用条件掩码
        #     valid_mask = (Lij != 0) & (Uij != 0)
        #     if valid_mask.any():
        #         intb += 0.5 * torch.sum(
        #             (1. / Lij[valid_mask] - 1. / Uij[valid_mask]) +
        #             ((sb_radj[valid_mask] ** 2 / (4. * dis[valid_mask])) - dis[valid_mask] / 4.) *
        #             (1. / (Lij[valid_mask] ** 2) - 1. / (Uij[valid_mask] ** 2)) +
        #             (1. / (2. * dis[valid_mask])) * torch.log(Lij[valid_mask] / Uij[valid_mask])
        #         )
            
        #     # 更新受体的修正半径
        #     rb1_rec[ir] = 1. / (1. / rec_atom_rb0[ir] - intb)

        # #print("finish rb1_rec update")

        return rb1_lig
    
    def calculate_pol_self_low(self, lig, rec, distance_lig, distance_rec, distance, P,rb1_lig):
        # 将原子电荷、修正半径和距离矩阵转换为张量以便批量计算
        lig_heavy_atom_charges = lig.heavy_atom_charges
        rec_heavy_atom_charges = rec.heavy_atom_charges
              
        # ************************** 计算 POL NEW LIGAND ******************
        # 计算配体原子间的 POL
        rr_lig = rb1_lig.unsqueeze(1) * rb1_lig.unsqueeze(0)  # 广播计算配体修正半径的乘积
    
        dis_squared = distance_lig ** 2
        pol_new_lig_matrix  = P.pol_par * lig_heavy_atom_charges.unsqueeze(1) * lig_heavy_atom_charges.unsqueeze(0) / torch.sqrt(dis_squared + rr_lig * torch.exp(-dis_squared  / (4.0 * rr_lig)))
        
        pol_new_lig_lower_triangle = torch.tril(pol_new_lig_matrix, diagonal=-1)  # `diagonal=-1` 确保不包括对角线
        pol_new_lig = torch.sum(pol_new_lig_lower_triangle)
        
        # 计算配体自体的 POL
        self_lig = torch.sum(
            0.5 * P.pol_par * lig_heavy_atom_charges * lig_heavy_atom_charges *
            (1/rb1_lig - 1/lig.atom_rb0)  # 原始修正半径和新修正半径的差
        )
        
        # ************************** 计算 POL NEW RECEPTOR ******************
        # 计算受体原子间的 POL
        #rr_rec = rb1_rec.unsqueeze(1) * rb1_rec.unsqueeze(0)  # 广播计算受体修正半径的乘积
        #dis_squared_rec = distance_rec**2  # 受体原子间的距离
        #pol_new_rec_matrix = P.pol_par * rec_heavy_atom_charges.unsqueeze(1) * rec_heavy_atom_charges.unsqueeze(0) /torch.sqrt(dis_squared_rec+ rr_rec * torch.exp(-dis_squared_rec / (4.0 * rr_rec)))
        
        #pol_new_rec_lower_triangle = torch.tril(pol_new_rec_matrix, diagonal=-1)  # `diagonal=-1` 确保不包括对角线
        #print("pol_new_rec_lower_triangle",pol_new_rec_lower_triangle[-1],pol_new_rec_lower_triangle.shape)
        #pol_new_rec = torch.sum(pol_new_rec_lower_triangle)
        
        
        # 计算受体自体的 POL
        # self_rec = torch.sum(
        #     0.5 * P.pol_par * rec_heavy_atom_charges * rec_heavy_atom_charges*
        #     (1/rb1_rec - 1/rec.atom_rb0)  # 原始修正半径和新修正半径的差
        # )
        
        # ************************** 计算 POL NEW LIGAND-RECEPTOR ******************
        # 计算配体-受体间的 POL
        if True:
            rr_lig_rec = rec.atom_rb0.unsqueeze(1) * rb1_lig.unsqueeze(0)  # 广播计算配体和受体修正半径的乘积
            #print("rr_lig_rec",rr_lig_rec.shape)
            dis_lig_rec = distance  # 配体和受体的距离
            dis_lig_rec_squared = dis_lig_rec ** 2 
            pol_new_lig_rec = torch.sum(
                P.pol_par * rec_heavy_atom_charges.unsqueeze(1) * lig_heavy_atom_charges.unsqueeze(0) / 
                torch.sqrt(dis_lig_rec_squared+ rr_lig_rec * torch.exp(-dis_lig_rec_squared/ (4.0 * rr_lig_rec)))
            )

        # ************************** 最终 POL 计算 ******************
        # print("2 pol_new_lig",pol_new_lig)
        # print("2 pol_new_rec",pol_new_rec)
        # print("2 pol_new_lig_rec",pol_new_lig_rec)
        
        # self.pol = pol_new_lig + pol_new_rec + pol_new_lig_rec - rec.pol - lig.pol
        
        self.pol = pol_new_lig_rec   #这里计算有不一样，是lig和rec的电荷相乘？
        if False: 
          self.pol = pol_new_lig + pol_new_lig_rec   
        #self.pol = pol_new_rec + pol_new_lig_rec - rec.pol - lig.pol
        self.self_lig = self_lig
        #self.self_rec = self_rec

        return self.pol,self_lig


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

                        
    def SASA_low(self, lig, rec, distance,P):
        sasa= 0.0
        for ilig in range(len(distance)):  # 对 distance 数组进行遍历
            for id in range(len(distance[ilig])):  # 对每个 ilig 内部的 id 进行遍历
                # 假设 alig.type_idx 和 arec.type_idx 是原子类型索引
                alig_type_idx = lig.type_idx[ilig]  # 计算 alig 的类型索引
                arec_type_idx = rec.type_idx[id]  # 计算 arec 的类型索引
                dis = distance[ilig][id]

                # 计算两个原子加水分子的半径
                rwater_i = P.atom_radius[alig_type_idx] + P.r_water
                rwater_j = P.atom_radius[arec_type_idx] + P.r_water
                #dismax = rwater_i + rwater_j

                # 如果距离小于某个阈值，计算 SASA
                if dis < self.eql_sasa[alig_type_idx][arec_type_idx]:
                    # 直接计算 SASA 潜力，而不是从表中查找
                    Vall1 = self.SASA_Vall_low(P, rwater_i, rwater_j, dis)
                    Vall2 = self.SASA_Vall_low(P, P.atom_radius[alig_type_idx], rwater_j, dis)
                    Vall3 = self.SASA_Vall_low(P, rwater_i, P.atom_radius[arec_type_idx], dis)

                    # 使用即时计算的 SASA 潜力更新 pe.sasa
                    sasa += P.gamma_SASA * (Vall1 - Vall2 + Vall1 - Vall3) / P.rate_kcal_to_kt

        return sasa
    
    def SASA_Vall_low_vector(self, P, r1, r2, dis):
        # 转换为torch tensor进行批量计算
        Rlarge = torch.max(r1, r2)
        Rsmall = torch.min(r1, r2)

        # 判断距离条件
        condition = dis < Rlarge + Rsmall
        Vall = torch.zeros_like(Rlarge)

        # 处理 Rlarge > dis + Rsmall 的情况
        mask_large = Rlarge > dis + Rsmall
        Vall[mask_large] = 4 * P.pi * Rsmall[mask_large] ** 2

        # 处理其它情况
        mask_small = ~mask_large & condition
        anglelarge = (Rlarge[mask_small]**2 + dis[mask_small]**2 - Rsmall[mask_small]**2) / (2 * Rlarge[mask_small] * dis[mask_small])
        Hlarge = Rlarge[mask_small] * (1 - anglelarge)

        anglesmall = (Rsmall[mask_small]**2 + dis[mask_small]**2 - Rlarge[mask_small]**2) / (2 * Rsmall[mask_small] * dis[mask_small])
        Hsmall = Rsmall[mask_small] * (1 - anglesmall)

        Vlarge = 2 * P.pi * Rlarge[mask_small] * Hlarge
        Vsmall = 2 * P.pi * Rsmall[mask_small] * Hsmall

        Vall[mask_small] = Vlarge + Vsmall

        return Vall

    def SASA_low_vector(self, lig, rec, distance,P):
        # 使用torch tensor进行批量计算
        lig_type_idx = lig.type_idx
        rec_type_idx = rec.type_idx
        distance_matrix = distance
        #P.atom_radius=torch.tensor(P.atom_radius, dtype=torch.float32)

        # 计算半径
        rwater_i = P.atom_radius[lig_type_idx] + P.r_water
        rwater_j = P.atom_radius[rec_type_idx] + P.r_water
        #dismax = rwater_i + rwater_j

        # 预计算最大距离，用于距离阈值过滤
        mask = distance_matrix < self.eql_sasa[lig_type_idx[:, None], rec_type_idx]

        # 获取满足条件的距离值
        dis = distance_matrix[mask]
        # rwater_i_broadcast = rwater_i[:, None][mask]
        # rwater_j_broadcast = rwater_j[None, :][mask]
        
        rwater_i_expanded = rwater_i[:, None].expand(-1, rwater_j.size(0))  # [13, 682]
        rwater_j_expanded = rwater_j[None, :].expand(rwater_i.size(0), -1)  # [13, 682]

        # 使用掩码过滤展开后的张量
        rwater_i_broadcast = rwater_i_expanded[mask]  # [filtered]
        rwater_j_broadcast = rwater_j_expanded[mask]  # [filtered]

        # 批量计算 SASA_Vall
        Vall1 = self.SASA_Vall_low_vector(P, rwater_i_broadcast, rwater_j_broadcast, dis)
        Vall2 = self.SASA_Vall_low_vector(P, P.atom_radius[lig_type_idx][:, None].expand(-1, rwater_j.size(0))[mask], rwater_j_broadcast, dis)
        Vall3 = self.SASA_Vall_low_vector(P, rwater_i_broadcast, P.atom_radius[rec_type_idx][None, :].expand(rwater_i.size(0), -1)[mask], dis)

        # 计算 SASA 并返回
        sasa = torch.sum(P.gamma_SASA * (Vall1 - Vall2 + Vall1 - Vall3) / P.rate_kcal_to_kt)

        return sasa
    def scoring_low(self):
        
        time_begin=time.time()
        
        P=self.P
        
        rec = self.receptor
        lig = self.ligand
        
        distance = self.generate_pldist_mtrx()[0]
        
        distance_lig = self.generate_intra_mtrx_ligand_rldock()
        
        #distance_rec = self.generate_intra_mtrx_receptor_rldock()
        distance_rec=self.distance_rec
        
        if True:   
            self.LJ_potential=self.calculate_LJ_potential(lig, rec, distance)
        
        #print("1 LJ_potential",self.LJ_potential)
        
        if False:   
            self.ele,self.hb=self.calculate_ele_hb(lig, rec, distance)
        
        # print("1 ele",self.ele)
        # print("1 hb",self.hb)
        if True:
            self.internal_lj = self.calculate_inter_lj(lig, distance_lig)
        #print("1 internal_lj",self.internal_lj)
        
        #distance = distance.T 
        time_pol_begin=time.time()
        if False:
            rb1_lig=self.calculate_rb1_low(lig, rec, distance)
            
            self.pol,self.self_lig=self.calculate_pol_self_low(lig, rec, distance_lig, distance_rec, distance, P,rb1_lig)
        
        time_pol_end=time.time()
        
        time_fist_stage=time.time()
        
        distance =distance.T
       
        if True:   
            #sasa=self.SASA_low(lig, rec, distance,P)
            
            #self.sasa =self.SASA_low(lig, rec, distance,P)
            self.sasa =self.SASA_low_vector(lig, rec, distance,P)
        
        time_sasa=time.time()
        
        # print("time for pol and self:",time_pol_end-time_pol_begin)
        # print("time for first stage:",time_fist_stage-time_begin)
        # print("time for sasa:",time_sasa-time_fist_stage)
        # print("total time:",time_sasa-time_begin)
       
        return self.calculate_score(P.weight_focus1)
    def scoring(self):
        time_begin=time.time()
        P=self.P
        
        rec = self.receptor
        lig = self.ligand
        
        distance = self.generate_pldist_mtrx()[0]
        
        distance_lig = self.generate_intra_mtrx_ligand_rldock()
        
        #distance_rec = self.generate_intra_mtrx_receptor_rldock()
        distance_rec=self.distance_rec
        
        if True:   
            self.LJ_potential=self.calculate_LJ_potential(lig, rec, distance)
        
        #print("1 LJ_potential",self.LJ_potential)
        
        if True:   
            self.ele,self.hb=self.calculate_ele_hb(lig, rec, distance)
        
        # print("1 ele",self.ele)
        # print("1 hb",self.hb)
        if True:
            self.internal_lj = self.calculate_inter_lj(lig, distance_lig)
        #print("1 internal_lj",self.internal_lj)
        
        #distance = distance.T 
        time_pol_begin=time.time()
        if True:
            rb1_lig,rb1_rec=self.calculate_rb1(lig, rec, distance)
            
            self.pol,self.self_lig,self.self_rec=self.calculate_pol_self(lig, rec, distance_lig, distance_rec, distance, P,rb1_lig,rb1_rec)
        
        time_pol_end=time.time()
        
        time_fist_stage=time.time()
       
        if True:   
            sasa_rec,sasa_lig=self.calculate_SASA(lig, rec, distance,P)
            
            self.sasa = P.gamma_SASA * (sasa_rec + sasa_lig) / P.rate_kcal_to_kt
        
        time_sasa=time.time()
        
        # print("time for pol and self:",time_pol_end-time_pol_begin)
        # print("time for first stage:",time_fist_stage-time_begin)
        # print("time for sasa:",time_sasa-time_fist_stage)
        # print("total time:",time_sasa-time_begin)
       
        return self.calculate_score(P.weight_focus2,is_high=True)


    def scoring_linear(self):#P:parameter  cmpl:receptor+ligand     fc:precaculate forcefield
        time_begin=time.time()
        P=self.P
        num_ligand_atom = self.num_of_lig_ha
        num_rec_atom =  self.num_of_rec_ha
        #print("init:num_ligand_atom,num_rec_atom:",num_ligand_atom,num_rec_atom)
        
        rec = self.receptor
        lig = self.ligand
        
        distance = self.generate_pldist_mtrx()[0].T
        
        distance_lig = self.generate_intra_mtrx_ligand_rldock()
        
        #可以优化，这一步应该只用算一次
        distance_rec = self.generate_intra_mtrx_receptor_rldock()
        
        
        
        # print("distance",distance.shape)
        # print("distance_lig",distance_lig.shape)
        # print("distance_rec",distance_rec.shape)
        lj_tmp = 0
        
        #***************************************************************
        #计算LJ能,采用矩阵批量化处理
        
        #优化存储访问，按行读取数据
        for ilig in range(num_ligand_atom):
            for ir in range(num_rec_atom):
                #print("ilig",ilig,"ir",ir)
                dd=distance[ilig][ir]
                #print("dd",dd)
                ligidx =lig.type_idx[ilig] #ligand·初始化时增加一个 idx_list
                recidx =rec.type_idx[ir]#rec·初始化时增加一个 idx_list
               
                # print("id",ligidx,recidx)
                # print("self.eql_lj[ligidx][recidx]",self.eql_lj[ligidx][recidx])
                if dd < self.eql_lj[ligidx][recidx]:
                    lj_tmp += self.LJ(P,ligidx,recidx,dd)

                if lj_tmp > 10.0:
                    break
        #***************************************************************
        self.LJ_potential=lj_tmp
        #print("1 LJ_potential",self.LJ_potential)
        #self.LJ_potential=self.calculate_LJ_potential(lig, rec, distance)
        #print("2 LJ_potential",self.LJ_potential)
        #print("distance",distance.shape)
        #exit()
            
        ele=0
        hb=0
        # test=[]
        # count=0
        for ilig in range(num_ligand_atom):
            #alig = lig.noH[ilig]
            for irec in range(len(distance[ilig])):
                dd=distance[ilig][irec]
                # print("distance",distance.shape)
                # print("lig.type_idx",len(lig.type_idx))
                # print("rec.type_idx",len(rec.type_idx))
                # print("lig.heavy_atom_charges",len(lig.heavy_atom_charges))
                # print("rec.heavy_atom_charges",len(rec.heavy_atom_charges))
                ligidx =lig.type_idx[ilig] #ligand·初始化时增加一个 idx_list
                recidx =rec.type_idx[irec]#rec·初始化时增加一个 idx_list
                #arec = rec.noH[id]
                
                
                ele += P.ele_par * lig.heavy_atom_charges[ilig] * rec.heavy_atom_charges[irec] / dd
               
                # print("lig.lig_atom_is_hbdonor_dict",ilig,irec,len(lig.lig_heavy_atom_is_hbdonor_dict))
                # print("lig.lig_atom_is_hbdonor_dict",lig.lig_heavy_atom_is_hbdonor_dict)
                # print("rec.rec_atom_is_hbdonor_dict",len(rec.rec_heavy_atom_is_hbdonor_dict))
                
                if lig.lig_heavy_atom_is_hbdonor[ilig] or rec.rec_heavy_atom_is_hbdonor[irec]:
                    # print(self.eql_hb[ligidx][recidx])
                    # count+=1
                    # if count==351:
                    #     print("dd",dd)
                    #     print(self.eql_hb[ligidx][recidx])
                    if dd < self.eql_hb[ligidx][recidx]:
                        #test.append(dd)
                        hb-=self.HB(P,ligidx,recidx,dd)

            
            #**********************self lig rec 计算************************************** 
            # pe.self += 0.5 * P.pol_par * alig.q * alig.q * \
            #         (1.0 / pockets[isite].rb[alig.type_idx] - 1.0 / alig.rrr)
            #**********************self lig rec 计算************************************** 
        
        self.ele=ele
        self.hb=hb
        #print("lig.lig_atom_is_hbdonor_dict",lig.lig_heavy_atom_is_hbdonor_dict)
        #print("1 self.ele",self.ele)
        #print("1 self.hb",self.hb)
        
        #self.ele,self.hb=self.calculate_ele_hb(lig, rec, distance)
         
        
        #************************ele 计算*
        #print("2 self.ele",self.ele)
        #print("2 self.hb",self.hb)
        # print("test",test,len(test))
        # print("count",count)
        #exit()
        #************************internal 计算*********************
        inter_lj_tmp=0
        for ilig in range(num_ligand_atom):
            for jlig in range(ilig):
                if jlig not in lig.atom_bonds[ilig]:
                    dd=distance_lig[ilig][jlig]
                    ligidx1 =lig.type_idx[ilig] #ligand·初始化时增加一个 idx_list
                    ligidx2 =lig.type_idx[jlig]
                    if dd < self.eql_lj[ligidx][ligidx2]:
                       inter_lj_tmp += self.LJ(P,ligidx1,ligidx2,dd)
            #alig = lig.noH[ilig]
        self.internal_lj = inter_lj_tmp
        #print("1 self.internal_lj ", self.internal_lj )
        #self.internal_lj = self.calculate_inter_lj(lig, distance_lig)
        #print("2 self.internal_lj ", self.internal_lj )
        #exit()

        #************************internal 计算*********************
        #************************总能量 计算*********************
        #pe.calculate_energy(P.weight_focus1)
        #************************总能量 计算*********************
        
        
        #***************************flag*****************************
        
        
        #next is SF_High
        distance = distance.T 
        
        # sasa_rec=self.calculate_SASA(lig, rec, distance,P)
        # print("sasa_rec",sasa_rec)      
        # exit() 
        #print("distance",distance.shape)
        rb1_lig=[0]*num_ligand_atom
        rb1_rec=[0]*num_rec_atom
        
        #************************calculate_rb-ligand**********:
        for il in range(num_ligand_atom):
            radi = lig.atom_radius[il]  # 配体原子的初始半径
            intb = 0  # 初始化积分值
            
            for ir in range(num_rec_atom):
                # print("distance",distance.shape)
                # print("len(lig.atom_radius)",len(lig.atom_radius))
                # print("len(rec.atom_radius)",len(rec.atom_radius))
                # print("len(rec.atom_sb)",len(rec.atom_sb))
                
                radj = rec.atom_radius[ir] #  # 受体原子的半径
                sb_radj = rec.atom_sb[ir] * radj  # 受体的缩放半径
                Lij, Uij = 1, 1  # 初始化上下限
                
                # 判断条件，调整上下限
                if radi < (distance[ir][il] + sb_radj):
                    if radi > (distance[ir][il] - sb_radj):
                        Lij = radi
                    else:
                        Lij = distance[ir][il] - sb_radj
                    
                    Uij = distance[ir][il] + sb_radj
                    
                    # 更新积分值
                    intb += 0.5 * (
                        (1. / Lij - 1. / Uij) +
                        (sb_radj**2 / (4. * distance[ir][il]) - distance[ir][il] / 4.) *
                        (1. / (Lij**2) - 1. / (Uij**2)) +
                        (1. / (2. * distance[ir][il])) * torch.log(Lij / Uij)
                    )
            
                # 更新配体原子的修正半径
            rb1_lig[il] = 1. / (1. / lig.atom_rb0[il] - intb)
        #************************calculate_rb-receptor**********
        #print("finish rb1_lig updata")
        
                
        for ir in range(num_rec_atom):
            radi = rec.atom_radius[ir]  # 配体原子的初始半径
            intb = 0  # 初始化积分值
            
            for il in range(num_ligand_atom):
                radj = lig.atom_radius[il] #  # 受体原子的半径
                sb_radj = lig.atom_sb[il] * radj  # 受体的缩放半径
                Lij, Uij = 1, 1  # 初始化上下限
                
                # 判断条件，调整上下限
                if radi < (distance[ir][il] + sb_radj):
                    if radi > (distance[ir][il] - sb_radj):
                        Lij = radi
                    else:
                        Lij = distance[ir][il] - sb_radj
                    
                    Uij = distance[ir][il] + sb_radj
                    
                    # 更新积分值
                    intb += 0.5 * (
                        (1. / Lij - 1. / Uij) +
                        (sb_radj**2 / (4. * distance[ir][il]) - distance[ir][il] / 4.) *
                        (1. / (Lij**2) - 1. / (Uij**2)) +
                        (1. / (2. * distance[ir][il])) *torch.log(Lij / Uij)
                    )
            
                # 更新配体原子的修正半径
            rb1_rec[ir] = 1. / (1. / rec.atom_rb0[ir] - intb)
            
        #print("finish rb1_rec updata")
        #rb1_lig,rb1_rec=self.calculate_rb1(lig, rec, distance)   
        #print("new rb1_rec updata")
        #************************new pol************************
        pol_new_lig = 0.0
        pol_new_rec = 0.0
        pol_new_lig_rec = 0.0
        self_lig=0
        self_rec=0

        # POL NEW LIGAND
        for il in range(num_ligand_atom):
            for jl in range(il):
                dis = distance_lig[il][jl]
                rr = rb1_lig[il] * rb1_lig[jl]
                pol_new_lig += (P.pol_par * lig.heavy_atom_charges[il] * lig.heavy_atom_charges[jl] /
                                math.sqrt(dis * dis + rr * math.exp(-dis * dis / (4.0 * rr))))
            self_lig += (0.5 * P.pol_par * lig.heavy_atom_charges[il] * lig.heavy_atom_charges[il] *
                            (1.0 / rb1_lig[il] - 1.0 / lig.atom_rb0[il]))
        self.self_lig = self_lig
        #print("rec.atom_rb0",rec.atom_rb0)
        #print("rb1_rec",len(rb1_rec))
        #print("rb1_lig",len(rb1_lig))
        # POL NEW RECEPTOR
        test=[]
        for ir in range(num_rec_atom):
            for jr in range(ir):
                dis = distance_rec[ir][jr]
                rr = rb1_rec[ir] * rb1_rec[jr]
                pol_new_rec += (P.pol_par * rec.heavy_atom_charges[ir] * rec.heavy_atom_charges[jr] /
                                math.sqrt(dis * dis + rr * math.exp(-dis * dis / (4.0 * rr))))
                # test.append((P.pol_par * rec.heavy_atom_charges[ir] * rec.heavy_atom_charges[jr] /
                #                 math.sqrt(dis * dis + rr * math.exp(-dis * dis / (4.0 * rr)))))
            self_rec += (0.5 * P.pol_par * rec.heavy_atom_charges[ir] * rec.heavy_atom_charges[ir] *
                            (1.0 / rb1_rec[ir] - 1.0 / rec.atom_rb0[ir]))
        self.self_rec = self_rec
        
        #print("self.self_lig",self.self_lig)
        #print("self.self_rec",self.self_rec)
        
        
      
        #************************new pol*
        # POL NEW LIGAND-RECEPTOR
        for ir in range(num_rec_atom):
            for il in range(num_ligand_atom):
                dis = distance[ir][il]
                rr = rb1_rec[ir] * rb1_lig[il]
                pol_new_lig_rec += (P.pol_par * rec.heavy_atom_charges[ir] * lig.heavy_atom_charges[il] /
                                    math.sqrt(dis * dis + rr * math.exp(-dis * dis / (4.0 * rr))))

        # Final POL calculation
        self.pol = (pol_new_lig + pol_new_rec + pol_new_lig_rec -
                    rec.pol - lig.pol)
        
       
        #print("self.pol",self.pol)
        #print("pol_new_lig",pol_new_lig)
        #print("pol_new_rec",pol_new_rec)
        #print("pol_new_lig_rec",pol_new_lig_rec)
        #print("test",test[-20:],len(test))
        #self.pol,self.self_lig,self.self_rec=self.calculate_pol(lig, rec, distance_lig, distance_rec, distance, P,rb1_lig,rb1_rec)
        #print("new self.pol",self.pol)
        #print("new self.self_lig",self.self_lig)
        #print("new self.self_rec",self.self_rec)
        #exit()
        #exit()
        
        #************************sasa caculate************************
        near_rec = [[] for _ in range(num_rec_atom)]
        near_lig = [[] for _ in range(num_ligand_atom)]

        threshold_matrix = 2 * P.r_water + torch.tensor(
            [[rec.atom_radius[ir] + lig.atom_radius[il] for il in range(num_ligand_atom)] for ir in range(num_rec_atom)]
        )

        for ir in range(num_rec_atom):
            for il in range(num_ligand_atom):
                if distance[ir][il] < threshold_matrix[ir][il]:
                    near_rec[ir].append(il)
                    near_lig[il].append(ir)
                    
        #************************rec sasa caculate************************
        
        #flag----当前验证进度
        if False:
            sasa_rec = 0.0
            for ir in range(num_rec_atom):
                rrr_rw = rec.atom_radius[ir] + P.r_water
                dsita = P.step_SASA / rrr_rw
                for j, ring_slice in enumerate(rec.radius_rw[ir]):#**********flag
                    sita = (j + 1) * dsita
                    dphi = dsita * torch.sin(sita)
                    #print("ir:", ir, " j:", j, " k:", len(ring_slice))
                    for k, point in enumerate(ring_slice):
                        calSASA = False
                        for inear in near_rec[ir]:
                            #print("lig.pose_heavy_atoms_coords",lig.pose_heavy_atoms_coords)
                            ll = lig.pose_heavy_atoms_coords[0][inear]
                            ll_r = lig.atom_radius[inear]
                            dis2lig = (point[0] - ll[0]) ** 2 + (point[1] - ll[1]) ** 2 + (point[2] - ll[2]) ** 2
                            if dis2lig <= (ll_r + P.r_water) ** 2:
                                calSASA = True
                                break
                        if calSASA:
                            sasa_rec += rrr_rw ** 2 * torch.sin(sita) * dsita * dphi
            time_sasa_lig=time.time()
            sasa_lig = 0.0
            for il in range(num_ligand_atom):
                    rrr_rw = lig.atom_radius[il] + P.r_water
                    dsita = P.step_SASA / rrr_rw
                    jmax = int(P.pi / dsita)
                    for j in range(1, jmax + 1):
                        sita = j * dsita
                        dphi = dsita * torch.sin(sita)
                        kmax = int(2 * P.pi / dphi) + 1
                        #print("il:", il, " jmax:", jmax, " kmax:", kmax)
                        for k in range(1, kmax + 1):
                            # phi = torch.tensor(k * dphi).clone().detach().requires_grad_(True)
                            phi = k*dphi
                            rx = rrr_rw * torch.sin(sita) * torch.cos(phi) + lig.pose_heavy_atoms_coords[0][il][0]
                            ry = rrr_rw * torch.sin(sita) * torch.sin(phi) + lig.pose_heavy_atoms_coords[0][il][1]
                            rz = rrr_rw * torch.cos(sita) + lig.pose_heavy_atoms_coords[0][il][2]
                            calSASA = False
                            for inear in near_lig[il]:
                                rra=rec.rec_heavy_atoms_xyz[inear]
                                dis2lig = (rx - rra[0]) ** 2 + (ry - rra[1]) ** 2 + (rz - rra[2]) ** 2
                                if dis2lig <= (rec.atom_radius[inear]+ P.r_water) ** 2:
                                    calSASA = True
                                    break
                            if calSASA:
                                sasa_lig += rrr_rw ** 2 * torch.sin(sita) * dsita * dphi
                
                
            #print("sasa_rec",sasa_rec)
            #print("sasa_lig",sasa_lig)
            self.sasa = P.gamma_SASA * (sasa_rec + sasa_lig) / P.rate_kcal_to_kt
        #print("self.sasa",self.sasa)
        time_lig=time.time()
       
        #sasa_rec,sasa_lig=self.calculate_SASA(lig, rec, distance,P)
        time_sasa_rec=time.time()
        
        #self.sasa = P.gamma_SASA * (sasa_rec + sasa_lig) / P.rate_kcal_to_kt
        # print("2 sasa_rec",sasa_rec)
        # print("2 sasa_lig",sasa_lig)
        # print("self.sasa",self.sasa)
        # print("other time",time_sasa_lig-time_begin)
        # print("time_sasa_lig",time_lig-time_sasa_lig)
        # print("time_sasa_rec",time_sasa_rec-time_lig)
        return self.calculate_score(P.weight_focus2)
    
    
    def calculate_SASA(self, lig, rec, distance,P):
        near_rec_mask = distance < self.threshold_matrix  # (num_rec_atom, num_ligand_atom)
        near_lig_mask = near_rec_mask.T  # 受体与配体的掩码交换
        #print("near_rec_mask",near_rec_mask)
        
        num_ligand_atom = self.num_of_lig_ha
        num_rec_atom =  self.num_of_rec_ha
        lig_positions = lig.pose_heavy_atoms_coords[0]  # (num_ligand_atom, 3)
          # (num_ligand_atom,)

        # ------------------ rec SASA 计算 -------------------
        sasa_rec = torch.tensor(0.0, dtype=torch.float32, requires_grad=True)
        #sasa_rec = torch.tensor(0.0, dtype=torch.float32)
        time_rec_begin=time.time()
        #conut=1
        for ir in range(num_rec_atom):
            rrr_rw = rec.atom_radius[ir] + P.r_water
            dsita = P.step_SASA / rrr_rw
            lig_radii = lig.atom_radius[near_rec_mask[ir]]
            if len(lig_radii) == 0:
                continue
            
            # 计算所有受体原子的 SASA 表面积
            for j, ring_slice in enumerate(rec.radius_rw[ir]): 
                sita = (j + 1) * dsita
                dphi = dsita * torch.sin(sita)
                ring_slice = torch.tensor(ring_slice, dtype=torch.float32, requires_grad=True) 
               
                dis2lig = torch.sum((ring_slice[:, None, :] - lig_positions[near_rec_mask[ir]]) ** 2, dim=2)  # (num_ring_slice, num_ligand_atom)
                
                valid_lig_mask = (dis2lig <= (lig_radii + P.r_water) ** 2)
                
                #num = valid_lig_mask.sum(dim=1).gt(0).sum().item()
                num = valid_lig_mask.sum(dim=1).gt(0).sum()
                #num=torch.sum(valid_lig_mask[j, :])
                sasa_rec =sasa_rec+ rrr_rw ** 2 * torch.sin(sita)* dsita * dphi*num
        time_rec_end=time.time()
        #print("sasa_rec",sasa_rec)
        #exit()
        # ------------------ lig SASA 计算 -------------------
        sasa_lig = torch.tensor(0.0, dtype=torch.float32, requires_grad=True)
        #sasa_lig = torch.tensor(0.0, dtype=torch.float32)
        time_lig_begin=time.time()
        for il in range(num_ligand_atom):
                rrr_rw = lig.atom_radius[il] + P.r_water
                dsita = P.step_SASA / rrr_rw
                jmax = int(P.pi / dsita)
                for j in range(1, jmax + 1):
                    sita = j * dsita
                    dphi = dsita * torch.sin(sita)
                    kmax = int(2 * P.pi / dphi) + 1
    
                    phi = torch.arange(1, kmax + 1, dtype=torch.float)*dphi
                    rx = rrr_rw * torch.sin(sita) * torch.cos(phi) + lig.pose_heavy_atoms_coords[0][il][0]
                    ry = rrr_rw * torch.sin(sita) * torch.sin(phi) + lig.pose_heavy_atoms_coords[0][il][1]
                    rz = rrr_rw * torch.cos(sita) + lig.pose_heavy_atoms_coords[0][il][2]
                    rz=rz.unsqueeze(0)
                    rz.expand_as(ry)
                
                    rec_radii = rec.atom_radius[near_lig_mask[il]]
                    rec_xyz=rec.rec_heavy_atoms_xyz[near_lig_mask[il]]
                    
                    dis2lig = (rx.unsqueeze(1) - rec_xyz[:, 0])**2 + (ry.unsqueeze(1) - rec_xyz[:, 1])**2 + (rz.unsqueeze(1) - rec_xyz[:, 2])**2
                    
                    # print("dis2lig",dis2lig.shape)
                    # print("rec_radii",rec_radii.shape)
                    valid_rec_mask = (dis2lig <= (rec_radii + P.r_water) ** 2)
                    # print("valid_rec_mask",valid_rec_mask.shape)
                    # exit()
                    #num = valid_rec_mask.sum(dim=1).gt(0).sum().item()
                    num = valid_rec_mask.sum(dim=1).gt(0).sum()
                    #print("num",num)
                    sasa_lig =sasa_lig + rrr_rw ** 2 * torch.sin(sita) * dsita * dphi*num
        time_lig_end=time.time()
        #print("time_rec_end-time_rec_begin",time_rec_end-time_rec_begin)
        #print("time_lig_end-time_lig_begin",time_lig_end-time_lig_begin)
        # print("new sasa_lig",sasa_lig)
        # print("new sasa_rec",sasa_rec)
        return sasa_rec,sasa_lig


        
    def LJ(self, P,i,j,distance):
        # LJ index starts from 1 in calculation, 0 cannot be divided.
        rdis = P.equ_LJ *self.eq_length[i][j]
        dx = rdis / distance
        x6 = dx ** 6
        # self.LJ_potential[i][j][istep] = x6 ** 2 - x6
        return x6 ** 2 - x6

    def HB(self, P,i,j,distance):
        # Calculate hydrogen bond potentials
        dismax = P.Hbond_max * self.eq_length[i][j]
        dismin = P.Hbond_min * self.eq_length[i][j]
        if distance > dismin:
            HB_energy = torch.tensor(1.0, dtype=torch.float32)  - (distance - dismin) / (dismax - dismin)
        else:
            HB_energy = torch.tensor(1.0, dtype=torch.float32) 
        return HB_energy 
    
    def calculate_score(self, w, is_high=False):
        # print("self.LJ_potential",self.LJ_potential)
        # print("self.ele",self.ele)
        # print("self.pol",self.pol)
        # print("self.self_lig",self.self_lig)
        # print("self.sasa",self.sasa)
        # print("self.hb",self.hb)    
        # print("self.internal_lj",self.internal_lj)
        #print("self.self_rec",self.self_rec)
        # print("w",w)      
        # self.weight_focus2 = [3.3, 1.32, 1.38, 2.78, 1.26, 0.10, 0.66, 4.98]
        if is_high:
            score = (
                self.LJ_potential * w[0] +
                self.ele * w[1] +
                self.pol * w[2] +
                self.self_lig * w[3] +
                self.sasa * w[4] +
                self.hb * w[5] +
                self.internal_lj * w[6] +
                self.self_rec * w[7]
            )
            # score = (
            #     self.LJ_potential * w[0] +
            #     # self.ele * w[1] +
            #     # self.pol * w[2] +
            #     # self.self_lig * w[3] +
            #     self.sasa * w[4] +
            #     self.hb * w[5] +
            #     self.internal_lj * w[6]
            #     # self.self_rec * w[7]
            # )
        else:
            score = (
                self.LJ_potential * w[0] +
                self.ele * w[1] +
                self.pol * w[2] +
                self.self_lig * w[3] +
                self.sasa * w[4] +
                self.hb * w[5] +
                self.internal_lj * w[6]
                #self.self_rec * w[7]
            )
        if False:
            score = (
                self.LJ_potential * w[0]+
                self.ele * w[1] +
                #self.pol * w[2] +
                #self.self_lig * w[3] +
                #self.sasa * w[4] +
                self.hb * w[5] + 
                self.internal_lj * w[6]
                #self.self_rec * w[7]
                )
            if False:
                score = (
                    self.LJ_potential * w[0]+
                    self.ele * w[1] +
                    #self.pol * w[2] +
                    self.self_lig * w[3] +
                    self.sasa * w[4] +
                    self.hb * w[5] + 
                    #self.internal_lj * w[6])+
                    self.self_rec * w[7]
                    )
                    #self.sasa * w[4] +
                    #self.internal_lj * w[6])
        
        # print("self.LJ_potential",self.LJ_potential)
        # print("self.ele",self.ele)
        # print("self.pol",self.pol)
        # print("self.self_lig",self.self_lig)
        # print("self.sasa",self.sasa)
        # print("self.hb",self.hb)    
        # print("self.internal_lj",self.internal_lj)
        # print("self.self_rec",self.self_rec)
        # print("score",score)
        return score.unsqueeze(0).unsqueeze(0)

class RlscoreVinaSF(RLdockSF):
    def __init__(self,
                 receptor: Receptor = None,
                 ligand: Ligand = None,
                 weight_alpha: float = 0.8,
                 ):
        # inheritant from base class
        super(RlscoreVinaSF, self).__init__(receptor, ligand)
        self.weight_alpha = weight_alpha # the vina score weight
    
    def scoring(self):
        from opendock.scorer.vina_origin import Vina_origin_SF
        _vina_sf = Vina_origin_SF(ligand=self.ligand, 
                          receptor=self.receptor)
        return _vina_sf.scoring() * self.weight_alpha + \
               super().scoring() * (1 - self.weight_alpha)

if __name__ == "__main__":
    import os, sys
    from opendock.core.conformation import LigandConformation, ReceptorConformation
    from opendock.scorer.conformer import ConformerVinaIntraSF
    from opendock.sampler.monte_carlo import MonteCarloSampler
    from opendock.sampler.minimizer import adam_minimizer
    from opendock.scorer.RLdock_score import RLdockSF


    ligand = LigandConformation("../example/test.pdbqt")
    ligand.parse_ligand()
    print("Initial Cnfr", ligand.init_cnfr)
    # print("ligand.pose_heavy_atoms_coords", ligand.pose_heavy_atoms_coords)
    _cnfr = ligand.init_cnfr + 0.05
    print("_mod_cnfr", _cnfr)

    _xyz = ligand.cnfr2xyz(_cnfr)
    print("ligand coords", _xyz, _xyz.shape)

    xyz_center = 35, 35, 23
    receptor = ReceptorConformation("../example/RNA.pdbqt",torch.Tensor(xyz_center).reshape((1, 3)))
    print("receptor coords ", receptor.init_rec_heavy_atoms_xyz,
          receptor.init_rec_heavy_atoms_xyz.shape)

    sf = RLdockSF(receptor, ligand)
       
    print(sf.scoring())
    


 

 