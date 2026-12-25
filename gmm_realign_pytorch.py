#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
@Project -> File   ：ogmm&dgmr_v1 -> gmm_realign_pytorch
@IDE    ：PyCharm
@Author ：Xijiayi
@Date   ：2024/11/1 15:50
@Desc   ：
"""
import torch.optim as optim
import torch
import numpy as np

def gauss_loss_function_pytorch(params, src, tgt, sigma_xy):
    anglex, angley, anglez = params[:3]
    rx = torch.tensor([
        [1, 0, 0],
        [0, torch.cos(anglex), -torch.sin(anglex)],
        [0, torch.sin(anglex), torch.cos(anglex)]
    ], device=src.device,requires_grad=True)

    ry = torch.tensor([
        [torch.cos(angley), 0, torch.sin(angley)],
        [0, 1, 0],
        [-torch.sin(angley), 0, torch.cos(angley)]
    ], device=src.device,requires_grad=True)

    rz = torch.tensor([
        [torch.cos(anglez), -torch.sin(anglez), 0],
        [torch.sin(anglez), torch.cos(anglez), 0],
        [0, 0, 1]
    ], device=src.device,requires_grad=True)

    r = torch.matmul(rx, torch.matmul(ry, rz))

    src = src.to(src.device)
    tgt = tgt.to(tgt.device)
    sigma_xy = sigma_xy.to(sigma_xy.device)

    trans_src = torch.matmul(r, src)
    total_gauss_loss  = 0
    num_points, _ = src.size()

    for i in range(trans_src.size(1)):
        src_one_point = trans_src[:, i].unsqueeze(1)
        src_expanded = src_one_point.repeat(1, tgt.size(1))
        a = (src_expanded - tgt) ** 2
        a = a.sum(dim=0)

        b = (sigma_xy[i].pow(2) * 2).to(a)
        gauss_weights = torch.exp(-a / b)
        gauss_loss_per_point = gauss_weights.mean(dim=0)
        total_gauss_loss = total_gauss_loss + gauss_loss_per_point

    total_gauss_loss = - total_gauss_loss/trans_src.size(1)
    return total_gauss_loss

def gauss_realign_pytroch(matdata,is_real=False):
    if is_real:
        all_tran_particles_row = matdata[9]
        particles_return_withTrans_row = matdata[6]
        sigma = matdata[5]
    else:
        all_tran_particles_row = matdata[11]
        particles_return_withTrans_row = matdata[6]
        sigma = matdata[5]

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
        sigma_xy = torch.tensor(sigma[i+1]).cuda()

        x0 = torch.zeros(3,requires_grad=True)
        optimizer = optim.Adam([x0], lr=0.1)
        final_loss=0

        epoch = 10
        for iter in range(epoch):
            optimizer.zero_grad()
            loss = gauss_loss_function_pytorch(x0, src, tgt, sigma_xy)
            loss.backward()
            optimizer.step()

            if iter % 100 == 0:
                print(f"Iteration {iter}, Loss: {loss.item()}")
            final_loss = loss.item()

        total_gauss_loss = total_gauss_loss + final_loss

        optimized_params = x0.detach().cpu().numpy()
        print(optimized_params)
        anglex = optimized_params[0]
        angley = optimized_params[1]
        anglez = optimized_params[2]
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

        if not is_real:
            gt = torch.tensor(matdata[8]).cuda()
            trans_gt = torch.matmul(optimized_r.to(gt), gt)
            matdata[8][i] = trans_gt.clone().detach().cpu().numpy()

        trans_src = torch.matmul(optimized_r.to(src), src)
        particles_return_withTrans_row[i] = trans_src.T.clone().detach().cpu().numpy()
        super_particle_return.extend(trans_src.T.clone().detach().cpu().tolist())

        print("data{}/{} done".format(i, len(particles_return_withTrans_row)))
        i = i + 1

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

def fx(x):
    return (x[0]**2+x[1]-11)**2 + (x[0]+x[1]**2-7)**2

if __name__ == '__main__':

    x0 = torch.zeros(2,requires_grad=True)
    optimizer = optim.Adam([x0], lr=0.01)

    epoch = 300
    for i in range(epoch):
        optimizer.zero_grad()
        loss = fx(x0)
        loss.backward()
        optimizer.step()

        if i % 100 == 0:
            print(f"Iteration {i}, Loss: {loss.item()}")
