#!/usr/bin/env python
# -*- coding: utf-8 -*-

import math
import random
import numpy as np
from torch.utils.data import Dataset, DataLoader
import scipy.io as scio
from util import normalize_point_cloud,data_preprocessing
from collections import defaultdict


def random_pose(max_angle, max_trans):
    R = random_rotation(max_angle)
    t = random_translation(max_trans)
    return np.concatenate([np.concatenate([R, t], 1), [[0, 0, 0, 1]]], 0)

def random_rotation(max_angle):
    axis = np.random.randn(3)
    axis /= np.linalg.norm(axis)
    angle = (-1)**random.choice([1, 2])*np.random.rand() * max_angle
    R = np.array([
        [np.cos(angle) + axis[0] ** 2 * (1 - np.cos(angle)),
         axis[0] * axis[1] * (1 - np.cos(angle)) - axis[2] * np.sin(angle),
         axis[0] * axis[2] * (1 - np.cos(angle)) + axis[1] * np.sin(angle)],
        [axis[1] * axis[0] * (1 - np.cos(angle)) + axis[2] * np.sin(angle),
         np.cos(angle) + axis[1] ** 2 * (1 - np.cos(angle)),
         axis[1] * axis[2] * (1 - np.cos(angle)) - axis[0] * np.sin(angle)],
        [axis[2] * axis[0] * (1 - np.cos(angle)) - axis[1] * np.sin(angle),
         axis[2] * axis[1] * (1 - np.cos(angle)) + axis[0] * np.sin(angle),
         np.cos(angle) + axis[2] ** 2 * (1 - np.cos(angle))]
    ])
    return R

def random_translation(max_dist):
    t = np.random.randn(3)
    t /= np.linalg.norm(t)
    t *= np.random.rand() * max_dist
    return np.expand_dims(t, 1)


# Load .mat file
def load_mat(mat_filename):
    path = mat_filename
    matdata = scio.loadmat(path)['particles']
    return matdata


def load_data(matdata,partition,max,begin,end,data_type,bound,n_group=100):
    # Data loading
    data_all = []
    uncertainty = []
    trans = []
    rot = []
    gt_sites_all = []

    if data_type == 'sim_data':
        for i in range(begin, end):
            data = matdata[0, i][0][0][0][:, :3]
            u = matdata[0, i][0][0][0][:,4]
            r = matdata[0, i][0][0][1]
            t = matdata[0, i][0][0][2]
            gt_sites = matdata[0, i][0][0][3]
            if data.shape[0] > max:
                data_all.append(data)
                uncertainty.append(u)
                gt_sites_all.append(gt_sites)
                rot.append(r.T)
                trans.append(t)
    elif data_type =='real_data':
        for i in range(begin, end):
            data = matdata[0, i][0][0][0][:, :3]
            u = matdata[0, i][0][0][1][:, 0]
            if data.shape[0] > max:
                for i in range(3):
                    idx_filter = np.where(-bound < data[:, i])[0]
                    data = data[idx_filter]
                    u = u[idx_filter]
                    idx_filter = np.where(data[:, i] < bound)[0]
                    data = data[idx_filter]
                    u = u[idx_filter]
                data_all.append(data)
                uncertainty.append(u)
                gt_sites_all.append(np.array([[0,0,0]]))

    # Prepare return data
    src = []
    target = []
    src_uncertainty_all = []
    tgt_uncertainty_all = []
    trans_all = []
    rot_all = []
    src_gt_sites = []
    tgt_gt_sites = []

    if partition == "train_pair_with_gt" or partition == "test_pair_with_gt" or partition == "evaluate_pair":
        l = len(data_all)
        for i in range(0, math.floor(l / 2)):
            src.append((data_all[i] - trans[i]) @ rot[i].T.T)
            target.append((data_all[-i] - trans[-i]) @ rot[-i].T.T)
            src_uncertainty_all.append(uncertainty[i])
            tgt_uncertainty_all.append(uncertainty[-i])
            src_gt_sites.append(gt_sites_all[i])
            tgt_gt_sites.append(gt_sites_all[-i + 1])

    elif partition == 'train_all2all' or partition == 'test_all2all'or partition == 'evaluate_all2all':
        l = len(data_all)
        src_id = []
        tgt_id = []
        for i in range(l, 1, -1):
            target.extend(data_all[-i + 1:])
            tgt_id.extend(range(l - i + 2, l + 1))
            rot_all.extend(rot[-i + 1:])
            trans_all.extend(trans[-i + 1:])
            tgt_uncertainty_all.extend(uncertainty[-i + 1:])
            if partition == 'evaluate_all2all':
                tgt_gt_sites.extend(gt_sites_all[-i + 1:])
            for j in range(i, 1, -1):
                src.append(data_all[l - i])
                src_uncertainty_all.append(uncertainty[l - i])
                src_id.append(l - i + 1)
                if partition == 'evaluate_all2all':
                    src_gt_sites.append(gt_sites_all[l - i])
                tgt_gt_sites.extend(gt_sites_all[-i + 1:])
                src_gt_sites.append(gt_sites_all[l - i])
        if partition == 'train_all2all' or partition == 'test_all2all':
           return {'source': src, 'target': target, 'source_uncertainty': src_uncertainty_all,
             'target_uncertainty': tgt_uncertainty_all, 'src_gt_sites': src_gt_sites,
             'tgt_gt_sites': tgt_gt_sites,'src_id':src_id,'tgt_id':tgt_id}

    elif partition == 'train_random_pair':
        for i in range(0,len(data_all)):
            idx_all = np.arange(len(data_all)).tolist()
            idx_rand = random.sample(idx_all,n_group)
            for idx in idx_rand:
                src.append((data_all[i] - trans[i]) @ rot[i].T.T)
                target.append((data_all[idx] - trans[idx]) @ rot[idx].T.T)
                src_uncertainty_all.append(uncertainty[i])
                src_gt_sites.append(gt_sites_all[i])
                tgt_uncertainty_all.append(uncertainty[idx])
                tgt_gt_sites.append(gt_sites_all[idx])

    elif partition == 'predict_all2one':
        target = [data_all[0]]*len(data_all)
        tgt_uncertainty_all = [uncertainty[0]] * len(data_all)

        src = data_all
        src_uncertainty_all = uncertainty
        src_gt_sites = gt_sites_all
        tgt_gt_sites = [gt_sites_all[0]]*len(data_all)

        src_gt_sites.append(gt_sites_all[0])
        tgt_gt_sites.append(gt_sites_all[0])


    return {'source':src, 'target':target, 'source_uncertainty':src_uncertainty_all,
            'target_uncertainty':tgt_uncertainty_all,'src_gt_sites': src_gt_sites,
            'tgt_gt_sites':tgt_gt_sites}


class SMLM3d(Dataset):
    def __init__(self,args,matdata,partition,data_type,start,stop,is_norm=True):

        self.partition = partition
        self.n_points_max = args.n_points_max
        self.norm = is_norm
        self.factor = args.factor
        self.max_angle = np.pi / self.factor
        self.max_trans = 0.5
        self.data_type = data_type
        self.is_rotation = args.is_rot
        self.bound = args.bound
        if isinstance(matdata, list):
            data_list=[]
            for data in matdata:
                data_list.append(load_data(data, partition, self.n_points_max, start, stop, data_type,self.bound))
            merged_data = defaultdict(list)
            for data in data_list:
                for key, value in data.items():
                    merged_data[key].extend(value)
            self.data = dict(merged_data)
        else:
            self.data = load_data(matdata, partition, self.n_points_max, start, stop, data_type,self.bound)

    def __getitem__(self, item):
        m_all = []
        src = self.data['source'][item]
        tgt = self.data['target'][item]
        src_uncertainty = self.data['source_uncertainty'][item]
        tgt_uncertainty = self.data['target_uncertainty'][item]
        src_gt_sites = self.data['src_gt_sites'][item]
        tgt_gt_sites = self.data['tgt_gt_sites'][item]
        sigma_low = 0
        s_or = False

        if self.norm == True:
            src_filter, _, m = normalize_point_cloud(src)
            src_uncertainty_filter = src_uncertainty / m
            m_all.append(m)
            tgt_filter, _, m = normalize_point_cloud(tgt)
            tgt_uncertainty_filter = tgt_uncertainty / m

        else:
            src_filter = src
            tgt_filter = tgt
            src_uncertainty_filter=src_uncertainty
            tgt_uncertainty_filter=tgt_uncertainty
        s_id = []
        t_id = []

        if self.partition =='train_all2all' or self.partition =="test_all2all":
            s_id = self.data['src_id'][item]
            t_id = self.data['src_id'][item]

            src_filter, src_uncertainty_filter = data_preprocessing(src_filter, src_uncertainty_filter, src_uncertainty,
                                                                    0.8, -0.8, s_or=s_or, sigma_low=sigma_low)
            tgt_filter, tgt_uncertainty_filter = data_preprocessing(tgt_filter, tgt_uncertainty_filter, tgt_uncertainty,
                                                                    0.8, -0.8, s_or=s_or, sigma_low=sigma_low)

            length = [len(src_filter), len(tgt_filter), len(src_uncertainty_filter)]
        elif self.partition == 'train_random_pair'or self.partition == 'train_pair_with_gt' \
            or self.partition == 'test_pair_with_gt':
            pose1 = random_pose(2 * np.pi, self.max_trans)
            transform = random_pose(2 * np.pi, 0.5 / 2)
            pose2 = transform @ pose1
            src_filter = src_filter @ pose1[:3, :3].T
            tgt_filter = tgt_filter @ pose2[:3, :3].T
            length = [len(src_filter), len(tgt_filter), len(src_uncertainty_filter)]

        elif self.partition == "evaluate_all2all" or self.partition == "evaluate_pair":
            length = [len(src_filter), len(tgt_filter), len(src_uncertainty_filter)]

        elif self.partition =='predict_all2one':
            if self.data_type == 'real_data':
                src_filter,src_uncertainty_filter = data_preprocessing(src_filter,src_uncertainty_filter,src_uncertainty,0.8,-0.8,s_or=s_or,sigma_low=sigma_low)
                tgt_filter,tgt_uncertainty_filter = data_preprocessing(tgt_filter, tgt_uncertainty_filter,tgt_uncertainty,0.8, -0.8,s_or=s_or,sigma_low=sigma_low)
            if self.is_rotation:
                pose1 = random_pose(self.max_angle, self.max_trans)
                src_filter = src_filter @ pose1[:3, :3].T
                src = src @ pose1[:3, :3].T
            length = [len(src_filter), len(tgt_filter), len(src_uncertainty_filter)]

        return {'source_row':src.astype('float32'),'source_filter':src_filter.astype('float32'),
                'target_row':tgt.astype('float32'), 'target_filter':tgt_filter.astype('float32'),
                'source_uncertainty_row':src_uncertainty.astype('float32'),
                'source_uncertainty_filter': src_uncertainty_filter.astype('float32'),
                'target_uncertainty_row': tgt_uncertainty.astype('float32'),
                'target_uncertainty_filter':tgt_uncertainty_filter.astype('float32'),
                'src_gt_sites':src_gt_sites.astype('float32'),
                'tgt_gt_sites':tgt_gt_sites.astype('float32') ,
                'length':length,'m':m_all,'s_id':s_id,'t_id':t_id}

    def __len__(self):
        return len(self.data['source'])

