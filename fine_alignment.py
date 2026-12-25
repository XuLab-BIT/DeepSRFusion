#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
@Project -> File   ：deepfusion_v4 -> fine-alignment
@IDE    ：PyCharm
@Author ：Xijiayi
@Date   ：2025/3/27 15:27
@Desc   ：
"""
import numpy as np
import torch
from tqdm import tqdm
from scipy.optimize import minimize, Bounds

import numpy as np
import torch
from tqdm import tqdm
from scipy.optimize import minimize, Bounds
from visualization import visualize_with_label ,vis_two_cloud


def gauss_loss_function(params, src, tgt, sigma_xy):
    # Parse parameters
    anglex, angley, anglez = params[0], params[1], params[2]
    t_vec = torch.tensor(params[3:6], device=src.device, dtype=src.dtype)
    variation = torch.tensor(params[6], device=src.device, dtype=src.dtype)

    # Create rotation matrices
    rx = torch.tensor([
        [1, 0, 0],
        [0, np.cos(anglex), -np.sin(anglex)],
        [0, np.sin(anglex), np.cos(anglex)]
    ], device=src.device, dtype=src.dtype)

    ry = torch.tensor([
        [np.cos(angley), 0, np.sin(angley)],
        [0, 1, 0],
        [-np.sin(angley), 0, np.cos(angley)]
    ], device=src.device, dtype=src.dtype)

    rz = torch.tensor([
        [np.cos(anglez), -np.sin(anglez), 0],
        [np.sin(anglez), np.cos(anglez), 0],
        [0, 0, 1]
    ], device=src.device, dtype=src.dtype)

    # Combine rotation matrices
    r = torch.mm(rx, torch.mm(ry, rz))

    # Transform source point cloud (3, N) -> (3, N)
    trans_src = torch.mm(r, src) + t_vec.unsqueeze(1)

    # Compute final sigma (N,) -> (1, N, 3)
    final_sigma = torch.sqrt(sigma_xy ** 2 + variation ** 2)
    final_sigma = final_sigma.unsqueeze(0).unsqueeze(-1).repeat(1, 1, 3)

    # Adjust shape to match loss function requirements
    src_batch = trans_src.unsqueeze(0)
    tgt_batch = tgt.unsqueeze(0)

    # Compute volume term (1, N, 1)
    svol = ((2 * torch.pi) ** (-3 / 2)) / (final_sigma[:, :, 0] * final_sigma[:, :, 1] * final_sigma[:, :, 2])
    svol = svol.unsqueeze(-1)

    # Compute distances between all point pairs
    src_expanded = src_batch.unsqueeze(-1)
    tgt_expanded = tgt_batch.unsqueeze(2)

    # Compute normalized distances (1, N, M)
    dx = (src_expanded[:, 0, :, :] - tgt_expanded[:, 0, :, :]) / final_sigma[:, :, 0].unsqueeze(-1)
    dy = (src_expanded[:, 1, :, :] - tgt_expanded[:, 1, :, :]) / final_sigma[:, :, 1].unsqueeze(-1)
    dz = (src_expanded[:, 2, :, :] - tgt_expanded[:, 2, :, :]) / final_sigma[:, :, 2].unsqueeze(-1)

    termR2 = dx ** 2 + dy ** 2 + dz ** 2
    expDist = torch.exp(-termR2 / 2)

    # Compute likelihood (1, N)
    sumDist = torch.sum(expDist, dim=2)
    likelihood = svol.squeeze(-1) * sumDist / tgt_batch.shape[2]

    # Return negative mean likelihood
    return -torch.mean(likelihood).item()


def fine_alignment_optimize(trans_data):
    device = torch.device('cuda')
    dtype = torch.float32

    optimized_particles = []
    total_gauss_loss = 0
    initial_params = np.array([0, 0, 0, 0, 0, 0, 0], dtype=np.float64)
    superParticles = np.array(trans_data['super_particles_row'])

    superParticles_tensor = torch.tensor(superParticles.T, device=device, dtype=dtype)

    num = 0
    i = 0
    for i in tqdm(range(len(trans_data['particles_trans_row_all']))):
        data = trans_data['particles_trans_row_all'][i]
        data_length = data.shape[0]

        src = torch.tensor(data.T, device=device, dtype=dtype)
        tgt = torch.cat([superParticles_tensor[:, :num],
                         superParticles_tensor[:, num + data_length:]], dim=1)

        sigma_xy = trans_data['sigma_row'][i][0].to(device)

        # Optimization parameter settings
        factor = 4
        lb = [-np.pi / factor, -np.pi / factor, -np.pi / factor, -0.1, -0.1, -0.1, 0]
        ub = [np.pi / factor, np.pi / factor, np.pi / factor, 0.1, 0.1, 0.1, 0.5]

        bounds = Bounds(lb, ub)

        # Optimization
        result = minimize(
            gauss_loss_function,
            initial_params,
            method='Nelder-Mead',
            args=(src, tgt, sigma_xy),
            bounds=bounds,
            options={'maxiter': 100, 'disp': False}
        )

        # Apply optimized transformation
        anglex, angley, anglez = result.x[0], result.x[1], result.x[2]
        rx = torch.tensor([
            [1, 0, 0],
            [0, np.cos(anglex), -np.sin(anglex)],
            [0, np.sin(anglex), np.cos(anglex)]
        ], device=device, dtype=dtype)

        ry = torch.tensor([
            [np.cos(angley), 0, np.sin(angley)],
            [0, 1, 0],
            [-np.sin(angley), 0, np.cos(angley)]
        ], device=device, dtype=dtype)

        rz = torch.tensor([
            [np.cos(anglez), -np.sin(anglez), 0],
            [np.sin(anglez), np.cos(anglez), 0],
            [0, 0, 1]
        ], device=device, dtype=dtype)

        r = torch.mm(rx, torch.mm(ry, rz))
        t = torch.tensor(result.x[3:6], device=device, dtype=dtype).unsqueeze(1)
        variation = torch.tensor(result.x[6], device=device, dtype=dtype)

        transformed = torch.mm(r, src) + t
        optimized_particles.append(transformed.cpu().numpy().T)
        trans_data['sigma_row'][i][0] = torch.sqrt(sigma_xy ** 2 + variation ** 2)

        total_gauss_loss += result.fun
        num += data_length

    final_particles = np.concatenate(optimized_particles, axis=0)
    visualize_with_label(final_particles)
    trans_data['particles_trans_row_all'] = optimized_particles
    trans_data['super_particles_row'] = final_particles

    return trans_data
