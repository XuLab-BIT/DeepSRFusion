#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
Particle averaging module for SMLM 3D data.
"""

from __future__ import print_function
import math
import os
import gc
import scipy
import torch
import torch.nn as nn

from data import SMLM3d
from util import vis_gaussandPoints
from util import get_align_all2one ,compute_log_likelihood_batch,get_align_onebyone,gauss_loss_with_sigma,vis_Points
import numpy as np
from torch.utils.data import DataLoader
from tensorboardX import SummaryWriter
from tqdm import tqdm
from visualization import visualize_with_label ,vis_two_cloud
from util import statistical_or
from model import DeepGMR
import time
from data import load_mat
from fine_alignment import fine_alignment_optimize

# Fix for OMP: This means that multiple copies of the OpenMP runtime have been linked into the program.
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

start = time.perf_counter()
class IOStream:
    def __init__(self, path):
        self.f = open(path, 'a')

    def cprint(self, text):
        print(text)
        self.f.write(text + '\n')
        self.f.flush()

    def close(self):
        self.f.close()
def _init_(args):
    if not os.path.exists('checkpoints'):
        os.makedirs('checkpoints')
    if not os.path.exists('checkpoints/' + args.exp_name):
        os.makedirs('checkpoints/' + args.exp_name)
    if not os.path.exists('checkpoints/' + args.exp_name + '/' + 'models'):
        os.makedirs('checkpoints/' + args.exp_name + '/' + 'models')


def predict_gmm(net, test_loader,device,vis_gauss=True):
    """Predict GMM parameters for many-to-one alignment."""

    with torch.no_grad():
        net.eval()

        num_examples = 0
        rotations_pred = []
        translations_pred = []
        gmm_mu_pred = []
        gmm_sigma_pred = []
        gmm_pi_pred = []
        sigma_factor_all = []
        LL_all = []
        particles_return_withoutTrans = []
        particles_return_withoutTrans_row = []
        uncertainty_return = []
        uncertainty_return_row = []
        m_all = []
        gt_sites_return = []

        for data in tqdm(test_loader):
            src_tensor = data['source_filter'].to(device).transpose(-1, -2)
            target_tensor = data['target_filter'].to(device).transpose(-1, -2)
            src_row_tensor = torch.tensor(data['source_row']).to(device).transpose(-1, -2)
            # gt_tensor = data['src_gt_sites'].cuda().transpose(-1, -2)
            m = data['m'].to(device)
            sigma_xy = data['source_uncertainty_filter']
            sigma_xy_row = data['source_uncertainty_row']
            gt_np = data['src_gt_sites']

            batch_size = src_tensor.size(0)
            num_examples += batch_size

            rotation_pred, translation_pred,sigma_factor,gmm_mu,gmm_sigma,gmm_pi, T = net(src_tensor, src_tensor)
            LL = compute_log_likelihood_batch(src_tensor.transpose(-1,-2),gmm_mu,gmm_sigma,gmm_pi)
            g= gauss_loss_with_sigma(src_tensor,src_tensor,sigma_xy,sigma_factor)
            
            rotations_pred.append(rotation_pred.detach().cpu().numpy())
            translations_pred.append(translation_pred.detach().cpu().numpy())
            gmm_mu_pred.append(gmm_mu)
            gmm_sigma_pred.append(gmm_sigma)
            gmm_pi_pred.append(gmm_pi)
            sigma_factor_all.append(sigma_factor)
            LL_all.append(LL)
            particles_return_withoutTrans.append(src_tensor)
            particles_return_withoutTrans_row.append(src_row_tensor)
            uncertainty_return.append(sigma_xy)
            uncertainty_return_row.append(sigma_xy_row)
            gt_sites_return.append(gt_np)
            m_all.append(m)

            if vis_gauss==True:
                net.visualize(0)

        return {'source_withoutTrans_row': particles_return_withoutTrans_row,
                'source_withoutTrans_filter': particles_return_withoutTrans,
                'source_uncertainty_row': uncertainty_return_row,
                'source_uncertainty_filter': uncertainty_return,
                'src_gt_sites': gt_sites_return,
                'm': m_all,
                'gmm_mu_pred':gmm_mu_pred,
                'gmm_sigma_pred':gmm_sigma_pred,
                'gmm_pi_pred':gmm_pi_pred,
                'sigma_factor':sigma_factor_all,
                'LL_all':LL_all }

def predict_gmm_new(net,pts,pts_row,device,vis_gauss=False):
    with torch.no_grad():
        net.eval()

        num_examples = 0
        rotations_pred = []
        translations_pred = []
        gmm_mu_pred = []
        gmm_sigma_pred = []
        gmm_pi_pred = []
        sigma_factor_all = []
        LL_all = []
        particles_return_withoutTrans = []
        particles_return_withoutTrans_row = []
        uncertainty_return = []
        uncertainty_return_row = []
        m_all = []
        gt_sites_return = []
        i = 0
        for data in tqdm(pts):
            src_tensor = torch.tensor(data).unsqueeze(0).to(device).transpose(-1, -2).float()
            target_tensor = src_tensor
            data_row = pts_row[i]
            i=i+1
            src_row_tensor = torch.tensor(data_row).unsqueeze(0).to(device).transpose(-1, -2).float()

            batch_size = src_tensor.size(0)
            num_examples += batch_size

            rotation_pred, translation_pred, sigma_factor, gmm_mu, gmm_sigma, gmm_pi, T = net(src_tensor, target_tensor)
            LL = compute_log_likelihood_batch(src_tensor.transpose(-1, -2), gmm_mu, gmm_sigma, gmm_pi)
            
            rotations_pred.append(rotation_pred.detach().cpu().numpy())
            translations_pred.append(translation_pred.detach().cpu().numpy())
            gmm_mu_pred.append(gmm_mu)
            gmm_sigma_pred.append(gmm_sigma)
            gmm_pi_pred.append(gmm_pi)
            sigma_factor_all.append(sigma_factor)
            LL_all.append(LL)
            particles_return_withoutTrans.append(src_tensor)
            particles_return_withoutTrans_row.append(src_row_tensor)

            if vis_gauss == True:
                net.visualize(0)
        return {'source_withoutTrans_row': particles_return_withoutTrans_row,
                'source_withoutTrans': particles_return_withoutTrans,
                'gmm_mu_pred': gmm_mu_pred,
                'gmm_sigma_pred': gmm_sigma_pred,
                'gmm_pi_pred': gmm_pi_pred,
                'sigma_factor': sigma_factor_all,
                'LL_all': LL_all}

def collate_data(batch):
    sigma_xy_src = [torch.tensor(data['source_uncertainty_filter']) for data in batch]
    sigma_xy_tgt = [torch.tensor(data['target_uncertainty_filter']) for data in batch]

    src = [torch.tensor(data['source_filter']) for data in batch]
    src, sigma_xy_src = batch_pad(src, sigma_xy_src)
    src = np.array(src)
    src = torch.tensor(src)
    sigma_xy_src = np.array(sigma_xy_src)
    sigma_xy_src = torch.tensor(sigma_xy_src)

    target = [torch.tensor(data['target_filter']) for data in batch]
    target, _ = batch_pad(target, sigma_xy_tgt)
    target = np.array(target)
    target = torch.tensor(target)

    length = [torch.tensor(data['length']) for data in batch]

    src_row = [data['source_row'] for data in batch]

    sigma_row = [torch.tensor(data['source_uncertainty_row']) for data in batch]

    m = [data['m'] for data in batch]
    m = torch.tensor(m)

    gt_sites = [data['src_gt_sites'] for data in batch]
    s_id = [data['s_id'] for data in batch]
    t_id = [data['t_id'] for data in batch]

    return {'source_row': src_row, 'source_filter': src,
            'target_filter': target,'source_uncertainty_row': sigma_row,
             'source_uncertainty_filter': sigma_xy_src,
             'target_uncertainty_filter': sigma_xy_tgt,
             'src_gt_sites': gt_sites,
             'length': length, 'm': m, 's_id': s_id, 't_id': t_id }



def batch_pad(data,sig_xy):
    data_length = len(data)
    if(data_length>1):
        temp_data = data[:]
        temp_data.sort(key=len, reverse=True)
        length_max = len(temp_data[0])
        length_min = len(temp_data[-1])
        flag = 0
        for i in data:
            sigma = sig_xy[flag].clone().detach().T.reshape(-1, 1)
            for j in range(int(math.log2(length_max // length_min + 1)) + 1):
                i = torch.cat([i, torch.cat([i[:, :2] +
                                             torch.cat([sigma, sigma], dim=1) * torch.randn(i[:, :2].size()),
                                             i[:, 2].reshape(-1, 1)], dim=1)], dim=0)
                sigma = torch.cat([sigma, sigma], dim=0)

            i = i[:length_max]
            sigma = sigma[:length_max]
            data[flag] = i.detach().numpy()
            sig_xy[flag] = sigma.detach().numpy().reshape(-1)
            flag = flag + 1
    else:
        data[0] = data[0].detach().numpy()
        sig_xy[0] = sig_xy[0].detach().numpy().reshape(-1)
    return data, sig_xy



def all2one_alignment(args,data, net,start,stop,terms,device,vis=True):

    if args.real_data:
        data_type = 'real_data'
    else:
        data_type = 'sim_data'

    test_loader_all2one = DataLoader(
        SMLM3d(args,data,partition='predict_all2one',data_type=data_type, start=start,stop=stop,is_norm=True), batch_size=args.test_batch_size, shuffle=False, drop_last=True,
        collate_fn=collate_data)

    predict_data = predict_gmm(net, test_loader_all2one, device,vis_gauss=False)

    ll_values = [tensor.item() for tensor in predict_data['LL_all']]
    sorted_indices = torch.argsort(torch.tensor(ll_values), descending=True).tolist()
    sorted_predict_data = {}
    for key, value in predict_data.items():
        sorted_predict_data[key] = [value[i] for i in sorted_indices]

    target_mu = sorted_predict_data['gmm_mu_pred'][0]
    target_sigma = sorted_predict_data['gmm_sigma_pred'][0]
    target_pi = sorted_predict_data['gmm_pi_pred'][0]

    trans_data = get_align_all2one(sorted_predict_data, target_mu, target_sigma, target_pi,0.1,vis=False)

    superParticle_all_iter = []
    superParticle = trans_data['super_particles_row']
    superParticle = np.array(superParticle,dtype=object)
    superParticle_all_iter.append(superParticle)

    iter_num = args.iter_times
    t = 0.1
    for i in range(iter_num):
        target_mu_new = trans_data['mu_t_new']
        target_sigma_new = trans_data['sigma_t_new']
        target_pi_new = trans_data['pi_t_new']
        trans_data = get_align_all2one(sorted_predict_data, target_mu_new, target_sigma_new, target_pi_new,t,vis=False)

        superParticle = trans_data['super_particles_row']
        superParticle = np.array(superParticle,dtype=object)
        superParticle_all_iter.append(superParticle)

    save_name = 'checkpoints/' + args.exp_name + '/' + args.save_name + '_group%d_iter_dgmr' % terms
    scipy.io.savemat(save_name + '.mat', {'superParticle_iter': superParticle_all_iter})

    particles_cell=[]
    trans_data['sigma_row'] = sorted_predict_data['source_uncertainty_row']

    for i in range(len(trans_data['particles_trans_row_all'])):
        particle = {
            'points': trans_data['particles_trans_row_all'][i],
            'sigma': np.array(trans_data['sigma_row'][i][0].unsqueeze(1),dtype=np.float64),
            'sigmaz':np.array(trans_data['sigma_row'][i][0].unsqueeze(1),dtype=np.float64),
            'gt_model':trans_data['trans_gt_all'][i],
            'points_row':  np.array(predict_data['source_withoutTrans_filter'][i][0].T.cpu(),dtype=np.float64),
            'mu_all': np.array(predict_data['gmm_mu_pred'][i][0].cpu(),dtype=np.float64),
            'gmm_sigma_all': np.array(predict_data['gmm_sigma_pred'][i][0].cpu(),dtype=np.float64),
            'pi_all': np.array(predict_data['gmm_pi_pred'][i][0].T.cpu(),dtype=np.float64),
        }
        particles_cell.append(particle)
    particles_cell = np.array(particles_cell)
    return particles_cell,superParticle_all_iter

def all2one_alignment_target(args,data, net,start,stop,terms,device,vis=True):

    if args.real_data:
        data_type = 'real_data'
    else:
        data_type = 'sim_data'

    test_loader_all2one = DataLoader(
        SMLM3d(args,data,partition='predict_all2one',data_type=data_type, start=start,stop=stop,is_norm=True), batch_size=args.test_batch_size, shuffle=False, drop_last=True,
        collate_fn=collate_data)

    predict_data = predict_gmm(net, test_loader_all2one, device,vis_gauss=False)

    target_mu = predict_data['gmm_mu_pred'][-1]
    target_sigma = predict_data['gmm_sigma_pred'][-1]
    target_pi = predict_data['gmm_pi_pred'][-1]

    for key in predict_data:
        predict_data[key] = predict_data[key][:-1]

    ll_values = [tensor.item() for tensor in predict_data['LL_all']]
    sorted_indices = torch.argsort(torch.tensor(ll_values), descending=True).tolist()
    sorted_predict_data = {}
    for key, value in predict_data.items():
        sorted_predict_data[key] = [value[i] for i in sorted_indices]

    trans_data = get_align_all2one(sorted_predict_data, target_mu, target_sigma, target_pi,0.1,vis=False)

    superParticle_all_iter = []
    superParticle = trans_data['super_particles_row']
    superParticle = np.array(superParticle,dtype=object)
    superParticle_all_iter.append(superParticle)
    all_iter_particels = []

    particles_cell = []
    trans_data['sigma_row'] = sorted_predict_data['source_uncertainty_row']
    
    for j in range(len(trans_data['particles_trans_row_all'])):
        particle = {
            'points': trans_data['particles_trans_row_all'][j],
            'sigma': np.array(trans_data['sigma_row'][j][0].unsqueeze(1), dtype=np.float64),
            'sigmaz': np.array(trans_data['sigma_row'][j][0].unsqueeze(1), dtype=np.float64),
            'gt_model': trans_data['trans_gt_all'][j]
        }
        particles_cell.append(particle)
    all_iter_particels.append(particles_cell)

    iter_num = args.iter_times
    t = 0.1
    for i in range(iter_num):
        target_mu_new = trans_data['mu_t_new']
        target_sigma_new = trans_data['sigma_t_new']
        target_pi_new = trans_data['pi_t_new']
        trans_data = get_align_all2one(sorted_predict_data, target_mu_new, target_sigma_new, target_pi_new,t,vis=False)

        particles_cell = []
        trans_data['sigma_row'] = sorted_predict_data['source_uncertainty_row']
        
        for j in range(len(trans_data['particles_trans_row_all'])):
            particle = {
                'points': trans_data['particles_trans_row_all'][j],
                'sigma': np.array(trans_data['sigma_row'][j][0].unsqueeze(1), dtype=np.float64),
                'sigmaz': np.array(trans_data['sigma_row'][j][0].unsqueeze(1), dtype=np.float64),
                'gt_model': trans_data['trans_gt_all'][j]
            }
            particles_cell.append(particle)
        all_iter_particels.append(particles_cell)

        superParticle = trans_data['super_particles_row']
        superParticle = np.array(superParticle,dtype=object)
        superParticle_all_iter.append(superParticle)
    
    save_name = 'checkpoints/' + args.exp_name + '/' + args.save_name + '_group%d_iter_superparticles' % terms
    scipy.io.savemat(save_name + '.mat', {'superParticle_iter': superParticle_all_iter})

    save_name = 'checkpoints/' + args.exp_name + '/' + args.save_name + '_group%d_iter_particles' % terms
    scipy.io.savemat(save_name + '.mat', {'particles': np.array(all_iter_particels)})


    particles_cell=[]
    trans_data['sigma_row'] = sorted_predict_data['source_uncertainty_row']

    for i in range(len(trans_data['particles_trans_row_all'])):
        particle = {
            'points': trans_data['particles_trans_row_all'][i],
            'sigma': np.array(trans_data['sigma_row'][i][0].unsqueeze(1),dtype=np.float64),
            'sigmaz':np.array(trans_data['sigma_row'][i][0].unsqueeze(1),dtype=np.float64),
            'gt_model':trans_data['trans_gt_all'][i]
        }
        particles_cell.append(particle)
    particles_cell = np.array(particles_cell)
    return particles_cell,superParticle_all_iter

class arguments():
    def __init__(self, exp_name,  model_path='', eval=True,finetune=False):
        self.exp_name = exp_name
        self.model = 'dgmr'
        self.batch_size = 16
        self.test_batch_size = 1
        self.no_cuda = False
        self.seed = 1
        self.eval = eval
        self.model_path = model_path
        self.n_clusters = 16

        self.is_cluster = False
        self.iter_times = 5
        self.terms = 1
        self.is_fliter = False
        self.start = 0
        self.particle_number = 200
        self.is_rot = False
        self.factor = 1
        self.n_points_max = 5
        self.bound = 0.8

        self.real_data = True
        self.data_path = 'data/SMLM_real/storm_nup96_200.mat'
        self.save_name = 'real_data_result'


def main():
    time_start = time.perf_counter()

    args = arguments('test',
                     'data/Pretrain_model/model.t7')

    torch.backends.cudnn.deterministic = True
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    boardio = SummaryWriter(log_dir='checkpoints/' + args.exp_name)
    _init_(args)

    textio = IOStream('checkpoints/' + args.exp_name + '/run.log')

    if args.model == 'dgmr':
        net = DeepGMR(args)
    else:
        raise Exception("not implemented")

    net.to(device)

    if args.model_path is '':
        model_path = 'checkpoints' + '/' + args.exp_name + '/models/model.best.t7'
    else:
        model_path = args.model_path
        print(model_path)
    if not os.path.exists(model_path):
        print("can't find pretrained model")
        return
    net.load_state_dict(torch.load(model_path), strict=False)
    if torch.cuda.device_count() > 1:
        net = nn.DataParallel(net)
        print("Let's use", torch.cuda.device_count(), "GPUs!")

    matdata= load_mat(args.data_path)
    all_particles = []

    for i in range(args.terms):
        start = i*args.particle_number
        stop = start+args.particle_number
        particles,superParticles_iter = all2one_alignment(args,matdata,net,start,stop, i+1,device)
        all_particles.append(particles)

    all_particles = np.array(all_particles)
    save_name = 'checkpoints/' + args.exp_name +'/'+ args.save_name+'_dgmr'
    save_name_2 = 'checkpoints/' + args.exp_name +'/'+ args.save_name+'_all_data'
    
    scipy.io.savemat(save_name+'.mat', {'particles': all_particles})

    print('FINISH')
    boardio.close()

    time_end = time.perf_counter()
    elapsed = time_end - time_start
    print("Running time:", elapsed)
    textio.cprint('time:%f ' % (elapsed))


if __name__ == '__main__':
    main()
