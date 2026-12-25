#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
Training module for DeepGMR model on SMLM 3D data.
"""
from __future__ import print_function
import math
import os
import gc
import scipy
import torch
import torch.nn as nn
import torch.optim as optim
from matplotlib import pyplot as plt
from torch.optim.lr_scheduler import MultiStepLR, CosineAnnealingLR
from data import SMLM3d
from util import transform_point_cloud, icp, gauss_loss_parallel, gauss_loss_optimized, \
    gauss_loss_ordered, gauss_loss_ordered_withWeight, mds_fuction, gauss_error, error_NPC, gauss_loss_MLE, \
    vis_gaussandPoints
from util import get_align_all2one, compute_log_likelihood_batch, get_align_onebyone, gauss_loss_with_sigma
import numpy as np
from torch.utils.data import DataLoader
from tensorboardX import SummaryWriter
from tqdm import tqdm
from visualization import visualize_with_label, vis_two_cloud
from util import statistical_or
from model import DeepGMR
import time
from data import load_mat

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


def test_one_epoch(net, test_loader, vis=False):
    """Test the network for one epoch."""
    with torch.no_grad():
        net.eval()
        mse_ab = 0
        mae_ab = 0
        total_loss = 0
        num_examples = 0
        rotations_ab_pred = []
        translations_ab_pred = []
        g_loss_all = 0
        mse_loss_all = 0

        for data in tqdm(test_loader):
            src_tensor = data['source_filter'].cuda().transpose(-1, -2)
            target_tensor = data['target_filter'].cuda().transpose(-1, -2)
            m = data['m'].cuda()
            sigma_xy = data['source_uncertainty_filter']
            sigma_xy_row = data['source_uncertainty_row']
            length = data['length']
            src = src_tensor
            target = target_tensor
            sigma_xy = sigma_xy.cuda()

            batch_size = src_tensor.size(0)
            num_examples += batch_size

            rot, trans, sigma_gmm, _, _, _, T = net(src, target)

            pointcloud1 = src.clone().detach().cpu().numpy()
            pointcloud2 = target.clone().detach().cpu().numpy()

            ## save rotation and translation
            rotations_ab_pred.append(rot.detach().cpu().numpy())
            translations_ab_pred.append(trans.detach().cpu().numpy())

            transformed_src = transform_point_cloud(src, rot, trans)

            tran_pointcloud1 = transformed_src.clone().detach().cpu().numpy()

            g = gauss_loss_MLE(transformed_src, target, sigma_xy, sigma_gmm)
            g_loss = - torch.log(g)

            g_loss_all = g_loss_all + g * batch_size

            loss = g_loss
            total_loss += loss.item() * batch_size

            if vis == True:
                n = 0
                vis_two_cloud(pointcloud1[n].T, pointcloud2[n].T, 'src & target')
                point_add = np.append(pointcloud2[n], tran_pointcloud1[n], axis=1)
                vis_two_cloud(pointcloud2[n].T, tran_pointcloud1[n].T, 'src -> target')

        rotations_ab_pred = np.concatenate(rotations_ab_pred, axis=0)
        translations_ab_pred = np.concatenate(translations_ab_pred, axis=0)

    return total_loss * 1.0 / num_examples, \
           mse_ab * 1.0 / num_examples, mae_ab * 1.0 / num_examples, \
           rotations_ab_pred, translations_ab_pred, g_loss_all * 1.0 / num_examples, mse_loss_all * 1.0 / num_examples


def train_one_epoch(net, train_loader, opt):
    net.train()

    mse_ab = 0
    mae_ab = 0
    total_loss = 0
    num_examples = 0
    rotations_ab_pred = []
    translations_ab_pred = []
    g_loss_all = 0
    mse_loss_all = 0
    g_oderder_all = 0

    for data in tqdm(train_loader):
        src_tensor = data['source_filter'].cuda().transpose(-1, -2)
        target_tensor = data['target_filter'].cuda().transpose(-1, -2)
        m = data['m'].cuda()
        sigma_xy = data['source_uncertainty_filter']
        sigma_xy_row = data['source_uncertainty_row']
        length = data['length']

        pts1 = src_tensor
        pts2 = target_tensor
        batch_size = src_tensor.size(0)

        opt.zero_grad()
        num_examples += batch_size

        rot, trans, sigmas_gmm, _, _, _, T = net(pts1, pts2)
        transformed_src = transform_point_cloud(pts1, rot, trans)

        g = gauss_loss_MLE(transformed_src, pts2, sigma_xy, sigmas_gmm)
        loss = - torch.log(g)

        with torch.no_grad():
            g_orderd = gauss_loss_ordered(transformed_src, pts2, sigma_xy, length)
            g_loss_ordered = - torch.log(g_orderd)

        loss.backward()
        opt.step()

        total_loss += loss.item() * batch_size
        g_loss_all = g_loss_all + g.detach().cpu().numpy() * batch_size
        g_oderder_all = g_oderder_all + g_orderd.detach().cpu().numpy() * batch_size

        # Note: For convenience, these variables are not renamed but actually represent GMM sigma values
        mse_ab += torch.log(torch.mean(torch.diagonal(sigmas_gmm, dim1=2, dim2=3))).detach().cpu().numpy()
        mae_ab += torch.mean(torch.diagonal(sigmas_gmm, dim1=2, dim2=3)).detach().cpu().numpy()

        del src_tensor, target_tensor, sigma_xy, rot, trans, sigmas_gmm, transformed_src, g, loss
        torch.cuda.empty_cache()

    return total_loss * 1.0 / num_examples, \
           mse_ab * 1.0 / num_examples, mae_ab * 1.0 / num_examples, \
           rotations_ab_pred, translations_ab_pred, g_loss_all * 1.0 / num_examples, \
           g_oderder_all * 1.0 / num_examples


def test(args, net, test_loader, boardio, textio, vis=False):
    """Test the network."""
    test_loss, \
    test_mse_ab, test_mae_ab, \
    test_rotations_ab_pred, \
    test_translations_ab_pred, g_loss, mse_loss = test_one_epoch(net, test_loader, vis=vis)

    test_rmse_ab = np.sqrt(test_mse_ab)

    textio.cprint('==FINAL TEST==')
    textio.cprint('A--------->B')
    textio.cprint('EPOCH:: %d, Loss: %f'
                  % (-1, test_loss))


def train(args, net, train_loader, test_loader, boardio, textio):
    if args.use_sgd:
        print("Use SGD")
        opt = optim.SGD(net.parameters(), lr=args.lr * 100, momentum=args.momentum, weight_decay=1e-4)
    else:
        print("Use Adam")
        opt = optim.Adam(net.parameters(), lr=args.lr, weight_decay=1e-4)

    scheduler = MultiStepLR(opt, milestones=[75, 150, 200], gamma=0.1)

    best_test_loss = np.inf
    best_test_cycle_loss = np.inf
    best_test_mse_ab = np.inf
    best_test_rmse_ab = np.inf
    best_test_mae_ab = np.inf
    loss_history = []

    for epoch in range(args.epochs):
        train_loss, \
        train_mse_ab, train_mae_ab, \
        train_rotations_ab_pred, \
        train_translations_ab_pred, \
        g_loss, g_odered = train_one_epoch(net, train_loader, opt)

        scheduler.step()

        test_loss, \
        test_mse_ab, test_mae_ab, \
        test_rotations_ab_pred, \
        test_translations_ab_pred, test_g_loss, test_mse_loss = test_one_epoch(net, test_loader)

        if best_test_loss >= test_loss:
            best_test_loss = test_loss
            best_test_mse_ab = test_mse_ab
            best_test_rmse_ab = 0
            best_test_mae_ab = test_mae_ab

            if torch.cuda.device_count() > 1:
                torch.save(net.module.state_dict(), 'checkpoints/%s/models/model.best.t7' % args.exp_name)
            else:
                torch.save(net.state_dict(), 'checkpoints/%s/models/model.best.t7' % args.exp_name)

        loss_history.append([train_loss, test_loss, train_mae_ab])

        textio.cprint('==TRAIN==')
        textio.cprint('A--------->B')
        textio.cprint('EPOCH:: %d, Loss: %f, Gauss:%f, Gauss_o:%f'
                      % (epoch, train_loss, g_loss, g_odered))

        boardio.add_scalar('A->B/train/loss', train_loss, epoch)
        boardio.add_scalar('A->B/test/loss', test_loss, epoch)
        boardio.add_scalar('A->B/best_test/loss', best_test_loss, epoch)

        if torch.cuda.device_count() > 1:
            torch.save(net.module.state_dict(), 'checkpoints/%s/models/model.%d.t7' % (args.exp_name, epoch))
        else:
            torch.save(net.state_dict(), 'checkpoints/%s/models/model.%d.t7' % (args.exp_name, epoch))
        gc.collect()
    return loss_history


def optimize(args, net, train_loader, test_loader, boardio, textio):
    if args.use_sgd:
        print("Use SGD")
        opt = optim.SGD(net.parameters(), lr=args.lr * 100, momentum=args.momentum, weight_decay=1e-4)
    else:
        print("Use Adam")
        opt = optim.Adam(net.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = MultiStepLR(opt, milestones=[75, 150, 200], gamma=0.1)
    loss_history = []
    target_tensor_new = []

    for epoch in range(args.epochs):
        net.train()

        mse_ab = 0
        mae_ab = 0
        total_loss = 0
        num_examples = 0
        rotations_ab_pred = []
        translations_ab_pred = []
        all_transformed_src = []

        g_loss_all = 0
        mse_loss_all = 0
        g_oderder_all = 0

        if epoch == 0:
            target_tensor_new = None
        else:
            flattened_tensors = []
            for tensor in all_transformed_src:
                flattened = tensor.permute(1, 0, 2).reshape(3, -1)
                flattened_tensors.append(flattened)

            merged_tensor = torch.cat(flattened_tensors, dim=-1)

            print("Merged Tensor Shape:", merged_tensor.shape)

            target_tensor_new = merged_tensor.unsqueeze(0).expand(16, -1, -1)

        all_transformed_src = []

        for data in tqdm(train_loader):
            src_tensor = data['source_filter'].cuda().transpose(-1, -2)
            target_tensor = data['target_filter'].cuda().transpose(-1, -2)
            m = data['m'].cuda()
            sigma_xy = data['source_uncertainty_filter']
            sigma_xy_row = data['source_uncertainty_row']
            length = data['length']

            pts1 = src_tensor
            if epoch == 0:
                pts2 = target_tensor
            else:
                pts2 = target_tensor_new

            batch_size = src_tensor.size(0)
            opt.zero_grad()
            num_examples += batch_size

            rot, trans, sigmas_gmm, _, _, _, T = net(pts1, pts2)
            rotations_ab_pred.append(rot.detach().cpu().numpy())
            translations_ab_pred.append(trans.detach().cpu().numpy())

            transformed_src = transform_point_cloud(pts1, rot, trans)

            all_transformed_src.append(transformed_src.detach())

            g = gauss_loss_MLE(transformed_src, pts2, sigma_xy, sigmas_gmm)
            g_loss = -torch.log(g)
            loss = g_loss

            with torch.no_grad():
                g_orderd = gauss_loss_ordered(transformed_src, pts2, sigma_xy, length)
                g_loss_ordered = -torch.log(g_orderd)

            mse_loss = 0
            loss.backward()
            opt.step()

            total_loss += loss.item() * batch_size
            g_loss_all = g_loss_all + g * batch_size
            g_oderder_all = g_oderder_all + g_orderd * batch_size
            mse_loss_all = mse_loss_all + mse_loss * batch_size

            len1 = len(transformed_src[0][0])
            len2 = len(pts2[0][0])
            mse_ab += torch.mean((transformed_src[:, :, :len2] - pts2[:, :, :len1]) ** 2,
                                 dim=[0, 1, 2]).item() * batch_size
            mae_ab += torch.mean(torch.abs(transformed_src[:, :, :len2] - pts2[:, :, :len1]),
                                 dim=[0, 1, 2]).item() * batch_size

        scheduler.step()
        loss_history.append([total_loss * 1.0 / num_examples, 0])

    final_super_particle = target_tensor_new[0].detach().cpu().numpy()
    visualize_with_label(final_super_particle.T)
    return loss_history


def collate_data(batch):
    """Custom collate function to concatenate batch data."""
    src = [torch.tensor(data['source_filter']) for data in batch]
    sigma_xy_src = [torch.tensor(data['source_uncertainty_filter']) for data in batch]
    src, sigma_xy_src = batch_pad(src, sigma_xy_src)
    src = np.array(src)
    src = torch.tensor(src)
    sigma_xy_src = torch.tensor(sigma_xy_src)

    target = [torch.tensor(data['target_filter']) for data in batch]
    sigma_xy_tgt = [torch.tensor(data['target_uncertainty_filter']) for data in batch]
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
            'target_filter': target, 'source_uncertainty_row': sigma_row,
            'source_uncertainty_filter': sigma_xy_src,
            'target_uncertainty_filter': sigma_xy_tgt,
            'src_gt_sites': gt_sites,
            'length': length, 'm': m, 's_id': s_id, 't_id': t_id}


def batch_pad(data, sig_xy):
    data_length = len(data)
    if (data_length > 1):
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


def train_model(args, net):
    boardio = SummaryWriter(log_dir='checkpoints/' + args.exp_name)
    textio = IOStream('checkpoints/' + args.exp_name + '/run.log')
    matdata_8 = load_mat(
        'D:/user/work/deepfusion_v5/data/SMLM3dtrain_nfold/nfold_train8fold_2pi_dol70_locPerSite_rand10_sigmamean_locPerSite_tr10_nmN1000sym.mat')

    matdata_133 = load_mat(
        'D:/user/work/deepfusion_v5/data/SMLM_3Ddata_train/nup133.mat')
    matdata_160 = load_mat(
        'D:/user/work/deepfusion_v5/data/SMLM_3Ddata_train/nup160.mat')
    matdata_96 = load_mat(
        'D:/user/work/deepfusion_v5/data/SMLM_3Ddata_train/nup96.mat')
    matdata_107 = load_mat(
        'D:/user/work/deepfusion_v5/data/SMLM_3Ddata_train/nup107.mat')

    if args.dataset == 'SMLM3d':
        train_loader = DataLoader(
            SMLM3d(args, matdata=[matdata_133,matdata_160,matdata_96,matdata_107], partition='train_random_pair', data_type='sim_data', start=0,
                   stop=4368, is_norm=True), batch_size=args.batch_size, shuffle=False, drop_last=True,
            collate_fn=collate_data)
        test_loader = DataLoader(
            SMLM3d(args, matdata=matdata_8, partition='test_pair_with_gt', data_type='sim_data', start=0,
                   stop=100, is_norm=True), batch_size=args.test_batch_size, shuffle=False, drop_last=True,
            collate_fn=collate_data)
    else:
        raise Exception("not implemented")

    textio.cprint('lr: %f , n_clusters: %d ' % (args.lr, args.n_clusters))
    history = train(args, net, train_loader, test_loader, boardio, textio)

    history = np.array(history)
    plt.subplot(2, 1, 1)
    plt.plot(history[:, 0], label="train")
    plt.xlabel('epoch')
    plt.ylabel('loss')
    plt.title("Loss History (Train) - lr %f" % (args.lr))
    plt.grid(True, alpha=0.5, axis='both', linestyle=':')
    plt.legend()

    plt.subplot(2, 1, 2)
    plt.plot(history[:, 2], label="gmm_sigma")
    plt.xlabel('epoch')
    plt.ylabel('value')
    plt.grid(True, alpha=0.5, axis='both', linestyle=':')
    plt.legend()

    plt.tight_layout()
    plt.savefig('checkpoints/' + args.exp_name + '/losshistory_lr%f.jpg' % (args.lr))
    plt.show()


def main():
    time_start = time.perf_counter()

    args = arguments('train_model')

    torch.backends.cudnn.deterministic = True
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)

    boardio = SummaryWriter(log_dir='checkpoints/' + args.exp_name)
    _init_(args)

    textio = IOStream('checkpoints/' + args.exp_name + '/run.log')

    if args.model == 'dgmr':
        net = DeepGMR(args)
    else:
        raise Exception("not implemented")

    if torch.cuda.is_available():
        net.cuda()

    train_model(args, net)

    print('FINISH')
    boardio.close()

    time_end = time.perf_counter()
    elapsed = time_end - time_start
    print("Training time:", elapsed)
    textio.cprint('time:%f ' % (elapsed))


class arguments():
    def __init__(self, exp_name):
        self.exp_name = exp_name
        self.model = 'dgmr'
        self.batch_size = 16
        self.test_batch_size = 1
        self.epochs = 200
        self.use_sgd = False
        self.lr = 0.0001
        self.momentum = 0.9
        self.no_cuda = False
        self.seed = 1
        self.dataset = 'SMLM3d'
        self.factor = 4
        self.use_tnet = False
        self.n_clusters = 16
        self.d_model = 1024
        self.n_points_max = 25
        self.is_rot = False
        self.bound = 80


if __name__ == '__main__':
    main()



