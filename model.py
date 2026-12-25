#!/usr/bin/env python
# -*- coding: utf-8 -*-



import torch
import torch.nn as nn
import torch.nn.functional as F
from visu_util import plot_gmm,plot_pcd
import numpy as np
from util import gmm_register_ds
import matplotlib.pyplot as plt

def gmm_params(gamma, pts):
    '''
    Inputs:
        gamma: B x N x J
        pts: B x N x 3
    '''
    # pi: B x J
    pi = gamma.mean(dim=1)
    Npi = pi * gamma.shape[1]
    # Npi = Npi+ 1e-6
    # mu: B x J x 3
    mu = gamma.transpose(1, 2) @ pts / Npi.unsqueeze(2)
    mu = torch.where(Npi.unsqueeze(2) == 0, torch.zeros_like(mu), mu)
    # diff: B x N x J x 3
    diff = pts.unsqueeze(2) - mu.unsqueeze(1)
    # sigma: B x J x 3 x 3
    eye = torch.eye(3).unsqueeze(0).unsqueeze(1).to(gamma.device)
    sigma = (
        ((diff.unsqueeze(3) @ diff.unsqueeze(4)).squeeze() * gamma).sum(dim=1) / Npi
    ).unsqueeze(2).unsqueeze(3) * eye
    sigma = torch.where(Npi.unsqueeze(2).unsqueeze(3) == 0, eye, sigma)
    sigma = torch.where(sigma== 0, eye, sigma)
    return pi, mu, sigma

class Conv1dBNReLU(nn.Sequential):
    def __init__(self, in_planes, out_planes):
        super(Conv1dBNReLU, self).__init__(
            nn.Conv1d(in_planes, out_planes, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_planes),
            nn.ReLU(inplace=True))

class FCBNReLU(nn.Sequential):
    def __init__(self, in_planes, out_planes):
        super(FCBNReLU, self).__init__(
            nn.Linear(in_planes, out_planes, bias=False),
            nn.BatchNorm1d(out_planes),
            nn.ReLU(inplace=True))


class PointNet(nn.Module):
    def __init__(self, args):
        super(PointNet, self).__init__()
        d_input = 3
        self.encoder = nn.Sequential(
            Conv1dBNReLU(d_input, 64),
            Conv1dBNReLU(64, 128),
            Conv1dBNReLU(128, 256),
            Conv1dBNReLU(256, 1024))
        self.decoder = nn.Sequential(
            # Conv1dBNReLU(args.d_model+args.k*4, 512),
            Conv1dBNReLU(1024 * 2, 512),
            Conv1dBNReLU(512, 256),
            Conv1dBNReLU(256, 128),
            nn.Conv1d(128, args.n_clusters, kernel_size=1)) # args.n_clusters

    def forward(self, feats):
        # f_loc = self.encoder(pts[:,:3])
        f_loc = self.encoder(feats)
        f_glob, _ = f_loc.max(dim=2)
        loc_feature = feats
        f_glob = f_glob.unsqueeze(2).expand_as(f_loc)
        y = self.decoder(torch.cat([f_loc, f_glob], dim=1))
        return y.transpose(1, 2)


class DeepGMR(nn.Module):
    def __init__(self, args):
        super(DeepGMR, self).__init__()
        self.backbone = PointNet(args)

    def forward(self,*imput):
        # length = imput[2]
        pts1 = imput[0]
        # pts1 = pts1[:,:,length[0]] #src
        pts2 = imput[1] #tgt
        batch_size = pts1.size(0)

        feats1 = pts1
        feats2 = pts2

        self.pts1 = pts1.transpose(-1, -2)
        self.pts2 = pts2.transpose(-1, -2)
        
        self.gamma1 = F.softmax(self.backbone(feats1), dim=2)
        self.gamma2 = F.softmax(self.backbone(feats2), dim=2)
        
        self.pi1, self.mu1, self.sigma1 = gmm_params(self.gamma1, self.pts1)
        self.pi2, self.mu2, self.sigma2 = gmm_params(self.gamma2, self.pts2)
        
        R12, t12, T = gmm_register_ds(self.pi1, self.pi2, self.mu1, self.mu2, self.sigma2)

        posterior_probs = self.gamma1.unsqueeze(-1).unsqueeze(-1)
        gmm_covariances = self.sigma1.unsqueeze(1)
        point_sigmas = (posterior_probs * gmm_covariances).sum(dim=2)

        return R12,t12,point_sigmas,self.mu1,self.sigma1,self.pi1,T

    def visualize(self, i):
        gamma1 = self.gamma1[i].detach().cpu().numpy()
        pts1 = self.pts1[i].detach().cpu().numpy()
        pi1 = self.pi1[i].detach().cpu().numpy()
        mu1 = self.mu1[i].detach().cpu().numpy()
        sigma1 = self.sigma1[i].detach().cpu().numpy()

        gamma2 = self.gamma2[i].detach().cpu().numpy()
        pts2 = self.pts2[i].detach().cpu().numpy()
        pi2 = self.pi2[i].detach().cpu().numpy()
        mu2 = self.mu2[i].detach().cpu().numpy()
        sigma2 = self.sigma2[i].detach().cpu().numpy()

        fig = plt.figure(figsize=(8, 8))
        # fig = plt.figure()
        ax = fig.add_subplot(221, projection='3d')
        color1 = np.argmax(gamma1, axis=1) / (gamma1.shape[1] - 1)
        plot_pcd(ax, pts1, color1)
        plot_gmm(ax, pi1, mu1, sigma1)
        ax.set_title('Source GMM')

        ax = fig.add_subplot(222, projection='3d')
        color1 = np.argmax(gamma1, axis=1) / (gamma1.shape[1] - 1)
        plot_pcd(ax, pts1, color1)
        ax.set_title('Source points')

        ax = fig.add_subplot(223, projection='3d')
        plot_gmm(ax, pi2, mu2, sigma2)
        ax.set_title('Target GMM')

        ax = fig.add_subplot(224, projection='3d')
        color2 = np.argmax(gamma2, axis=1) / (gamma2.shape[1] - 1)
        plot_pcd(ax, pts2, color2)
        ax.set_title('target points')

        plt.subplots_adjust(wspace=0, hspace=0)

        plt.show()
