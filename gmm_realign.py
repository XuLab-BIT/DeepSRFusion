#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
@Project -> File   ：ogmm&dgmr_v1 -> gmm_realign
@IDE    ：PyCharm
@Author ：Xijiayi
@Date   ：2024/10/30 13:41
@Desc   ：
"""
import numpy as np
from scipy.optimize import minimize
from visualization import visualize_with_label
from data import normalize_point_cloud
import torch
from util import transform_point_cloud

def gauss_loss_function(params,src,tgt,sigma_xy):

    anglex= params[0]
    angley = params[1]
    anglez = params[2]
    rx = np.array([
        [1, 0, 0],
        [0, np.cos(anglex), -np.sin(anglex)],
        [0, np.sin(anglex), np.cos(anglex)]
    ])

    ry = np.array([
        [np.cos(angley), 0, np.sin(angley)],
        [0, 1, 0],
        [-np.sin(angley), 0, np.cos(angley)]
    ])

    rz = np.array([
        [np.cos(anglez), -np.sin(anglez), 0],
        [np.sin(anglez), np.cos(anglez), 0],
        [0, 0, 1]
    ])

    r = np.dot(rx, np.dot(ry, rz))
    t = [params[3],params[4],params[5]]

    r = torch.tensor(r).double().cuda()
    t = torch.tensor(t).double().cuda()
    src = src.double()
    tgt = tgt.double()
    sigma_xy = sigma_xy.double()
    t = t.unsqueeze(1)
    trans_src = torch.matmul(r,src)+t

    gauss_one_point_per_particle = []
    total_gauss_loss = 0

    for i in range(trans_src.size(1)):
        src_one_point = trans_src[:, i].unsqueeze(1)
        src_expanded = src_one_point.repeat(1, tgt.size(1))
        a = (src_expanded - tgt) ** 2
        a = a.sum(dim=0)

        b = (sigma_xy[i].pow(2) * 2).to(a)
        gauss_weights = torch.exp(-a / b)
        gauss_one_point = gauss_weights.sum(dim=0) / tgt.size(1)
        gauss_one_point_per_particle.append(gauss_one_point.item())

    gauss_per_point = np.array(gauss_one_point_per_particle)
    total_gauss_loss = total_gauss_loss + gauss_per_point.mean()
    total_gauss_loss = - total_gauss_loss

    return total_gauss_loss

def gauss_realign(matdata,is_real=False):
    if is_real:
        all_tran_particles_row = matdata[9]
        particles_return_withTrans_row = matdata[6]
        sigma = matdata[5]
    else:
        all_tran_particles_row = matdata[11]
        particles_return_withTrans_row = matdata[6]
        sigma = matdata[5]

    initial_params = [0,0,0,0,0,0]
    total_gauss_loss = 0

    super_particle = all_tran_particles_row
    num = 0
    i = 0
    super_particle_return = []

    for data in particles_return_withTrans_row:
        data_length = data.shape[0]
        super_particle_cut = np.concatenate((super_particle[:num], super_particle[num + data_length:]), axis=0)
        num = num + data_length
        src = torch.tensor(data.T).cuda()
        tgt = torch.tensor(super_particle_cut.T).cuda()
        sigma_xy = torch.full((data_length,), 0.1).cuda()

        options = {'disp':False,'maxiter':300}
        from scipy.optimize import minimize, LinearConstraint, Bounds, NonlinearConstraint
        factor = 4
        lb = [-np.pi / factor, -np.pi / factor, -np.pi / factor, -1, -1, -1]
        ub = [np.pi / factor, np.pi / factor, np.pi / factor, 1, 1, 1]
        bounds = Bounds(lb,ub)
        result = minimize(gauss_loss_function, initial_params, method='SLSQP',args=(src,tgt,sigma_xy),# SLSQP L-BFGS-B
                          options =options,bounds=bounds)

        anglex = result.x[0]
        angley = result.x[1]
        anglez = result.x[2]
        rx = np.array([
            [1, 0, 0],
            [0, np.cos(anglex), -np.sin(anglex)],
            [0, np.sin(anglex), np.cos(anglex)]
        ])

        ry = np.array([
            [np.cos(angley), 0, np.sin(angley)],
            [0, 1, 0],
            [-np.sin(angley), 0, np.cos(angley)]
        ])

        rz = np.array([
            [np.cos(anglez), -np.sin(anglez), 0],
            [np.sin(anglez), np.cos(anglez), 0],
            [0, 0, 1]
        ])

        optimized_r = torch.tensor(np.dot(rx, np.dot(ry, rz)))
        optimized_t = torch.tensor([result.x[3],result.x[4],result.x[5]])
        total_gauss_loss = total_gauss_loss+result.fun
        if not is_real:
            gt =torch.tensor(matdata[8]).cuda()
            trans_gt =  torch.matmul(optimized_r.to(gt),gt)+ optimized_t.unsqueeze(1).to(gt)
            matdata[8][i] = trans_gt.clone().detach().cpu().numpy()

        trans_src = torch.matmul(optimized_r.to(src),src)+ optimized_t.unsqueeze(1).to(src)
        particles_return_withTrans_row[i] = trans_src.T.clone().detach().cpu().numpy()
        super_particle_return.extend(trans_src.T.clone().detach().cpu().tolist())

        print("data{}/{} done".format(i, len(particles_return_withTrans_row)))
        i= i+1
    total_gauss_loss = -np.log(-total_gauss_loss / i)
    print(total_gauss_loss)

    from visualization import visualize_with_label
    all_tran_particles = np.array(super_particle_return)
    visualize_with_label(all_tran_particles)

    if is_real:
        matdata[9] = all_tran_particles
        matdata[6] = particles_return_withTrans_row
    else:
        matdata[11] = all_tran_particles
        matdata[6] = particles_return_withTrans_row

    return matdata
