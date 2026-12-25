#!/usr/bin/env python
# -*- coding: utf-8 -*-


from __future__ import print_function
import os
import argparse
import torch
# import torch.nn as nn
# import torch.nn.functional as F
# import torch.optim as optim
import numpy as np
from scipy.spatial.transform import Rotation
import open3d
from scipy.spatial.transform import Rotation as R
from sklearn.cluster import DBSCAN
import torch.distributions as dist
from tqdm import tqdm

from visu_util import plot_pcd, plot_gmm
from visualization import visualize_with_label


# Part of the code is referred from: https://github.com/ClementPinard/SfmLearner-Pytorch/blob/master/inverse_warp.py

def quat2mat(quat):
    x, y, z, w = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]

    B = quat.size(0)

    w2, x2, y2, z2 = w.pow(2), x.pow(2), y.pow(2), z.pow(2)
    wx, wy, wz = w*x, w*y, w*z
    xy, xz, yz = x*y, x*z, y*z

    rotMat = torch.stack([w2 + x2 - y2 - z2, 2*xy - 2*wz, 2*wy + 2*xz,
                          2*wz + 2*xy, w2 - x2 + y2 - z2, 2*yz - 2*wx,
                          2*xz - 2*wy, 2*wx + 2*yz, w2 - x2 - y2 + z2], dim=1).reshape(B, 3, 3)
    return rotMat


def transform_point_cloud(point_cloud, rotation, translation):
    if len(rotation.size()) == 2:
        rot_mat = quat2mat(rotation)
    else:
        rot_mat = rotation
        # trans_src = torch.matmul(rot_mat,point_cloud) + translation.unsqueeze(2)
        trans_src = torch.matmul(rot_mat, point_cloud) + translation
    return trans_src


def npmat2euler(mats, seq='zyx'):
    """Convert rotation matrices to Euler angles."""
    eulers = []
    for i in range(mats.shape[0]):
        r = Rotation.from_matrix(mats[i])
        eulers.append(r.as_euler(seq, degrees=True))
    return np.asarray(eulers, dtype='float32')

def icp(src, target, name='after_icp',vis=True):

        point_s1 = src
        point_s2 = target

        source = open3d.geometry.PointCloud()
        source.points = open3d.utility.Vector3dVector(point_s1)
        target = open3d.geometry.PointCloud()
        target.points = open3d.utility.Vector3dVector(point_s2)
        target.paint_uniform_color([0,1,0])

        icp = open3d.pipelines.registration.registration_icp(
            source=source,
            target=target,
            max_correspondence_distance=0.01,
            estimation_method=open3d.pipelines.registration.TransformationEstimationPointToPoint()
        )

        source.transform(icp.transformation)
        print(icp.transformation)
        source.paint_uniform_color([1,0,0])

        if vis==True:
            open3d.visualization.draw_geometries([source, target], window_name=name, width=500, height=500)

        points =np.array(source.points)
        return points,icp.transformation

import open3d as o3d
import numpy as np

def get_mash(data):
    """Voxelize point cloud."""
    source = open3d.geometry.PointCloud()
    source.points = open3d.utility.Vector3dVector(data)
    print('Voxelizing point cloud')
    voxel_grid = o3d.geometry.VoxelGrid.create_from_point_cloud(source, voxel_size=0.0007)
    print("Visualizing voxels...")
    o3d.visualization.draw_geometries([voxel_grid])

def psa(data):
    """Poisson surface reconstruction."""
    source = open3d.geometry.PointCloud()
    source.points = open3d.utility.Vector3dVector(data)
    pcd_rc3 = source
    pcd_rc3.translate([0, 0, 50])
    pcd_rc3.estimate_normals(
        search_param=open3d.geometry.KDTreeSearchParamHybrid(radius=0.01, max_nn=30)
    )
    mesh_rc3, densities = open3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd_rc3, depth=5)
    mesh_rc3 = open3d.geometry.TriangleMesh(mesh_rc3)
    threshold_value = np.quantile(densities, 0.35)
    vertices_to_remove = densities < threshold_value
    mesh_rc3.remove_vertices_by_mask(vertices_to_remove)
    mesh_rc3.paint_uniform_color([0, 0, 1])
    o3d.visualization.draw_geometries([mesh_rc3])

def statistical_or(data):
    """Statistical outlier removal."""
    source = open3d.geometry.PointCloud()
    source.points = open3d.utility.Vector3dVector(data)
    cl, ind = source.remove_statistical_outlier(nb_neighbors=20, std_ratio=0.5)
    pcd = source.select_by_index(ind)
    points = np.array(pcd.points)
    return points,ind

def bpa(data):
    """Ball-pivoting algorithm for surface reconstruction."""
    source = open3d.geometry.PointCloud()
    source.points = open3d.utility.Vector3dVector(data)
    pcd_rc2 = source
    pcd_rc2.translate([-50, 0, 50])
    pcd_rc2.estimate_normals(
        search_param=open3d.geometry.KDTreeSearchParamHybrid(radius=0.01, max_nn=30)
    )
    radii = [2, 5, 8]
    mesh_rc2 = open3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(
        pcd=pcd_rc2,
        radii=open3d.utility.DoubleVector(radii)
    )
    mesh_rc2 = open3d.geometry.TriangleMesh(mesh_rc2)
    mesh_rc2.paint_uniform_color([0, 1, 0])
    o3d.visualization.draw_geometries([mesh_rc2])


def gauss_loss(src,tgt,sigma_xy,length):
    """Basic Gaussian loss computation."""
    batch_size = src.size(0)
    gauss = 0
    gauss_one_pointes = []
    for i in range(0,batch_size):
        length_one_particle = length[i]
        src_one_particle = src[i]
        tgt_one_particle = tgt[i][:,:length_one_particle[1]]
        gauss_one_particle = 0
        sigma_one_particle = sigma_xy[i]
        for j in range(sigma_one_particle.size(0)):
            sigma = sigma_one_particle[j]
            src_one_point = src_one_particle[:,j]
            src_one_point = src_one_point.repeat(tgt_one_particle.size(1),1).T
            a = torch.sum(torch.pow(torch.sub(src_one_point,tgt_one_particle[:,:length_one_particle[1]]), 2), dim=0)
            b = torch.pow(sigma, 2) * 2
            gauss_one_point =torch.sum(torch.exp(-a / b))
            gauss_one_pointes.append(gauss_one_point)
    return gauss_one_pointes


import torch


def gauss_loss_parallel(src, tgt, sigma_xy, length):
    """Parallel computation of Gaussian loss."""
    batch_size, dim, num = src.size()
    num_sigmas = sigma_xy.size(1)
    src_size = src.size(2)
    tgt_size = tgt.size(2)
    size = min(src_size,tgt_size)

    gauss = torch.zeros(1, device=src.device)

    for i in range(size):
        sigma = sigma_xy[:, i]
        src_expanded = src[:, :, :size].unsqueeze(2).repeat(1, 1, size, 1).transpose(2,3)
        tgt_cut = tgt[:, :, :size]

        a = torch.sum((src_expanded[:, :, i, :] - tgt_cut) ** 2,dim=1)
        b = sigma ** 2 * 2
        b = b.unsqueeze(1).repeat(1,size).to(a)

        gauss_weights = torch.exp(-a / b)
        gauss_one_particle = torch.sum(gauss_weights, dim=1)

        gauss = gauss + gauss_one_particle.sum()

    gauss = gauss / (batch_size * size * size)
    return gauss


def gauss_loss_optimized(src, tgt, sigma_xy, length):
    """Optimized Gaussian loss computation."""
    size = min(src.size(2), tgt.size(2))
    batch_size = src.size(0)

    src_cut = src[:, :, :size]
    tgt_cut = tgt[:, :, :size]
    sigma_xy = sigma_xy[:,:size]

    src_expanded = src_cut.unsqueeze(2).repeat(1, 1, size, 1).transpose(-1,-2)
    a = (src_expanded - tgt_cut.unsqueeze(2)) ** 2
    a = a.sum(dim=1)

    b = sigma_xy.unsqueeze(2).pow(2) * 2
    b = b.repeat(1, 1, size).to(a)

    gauss_weights = torch.exp(-a / b)
    gauss_one_particle = gauss_weights.sum(dim=2)

    gauss = gauss_one_particle.sum()
    gauss = gauss / (batch_size * size * size)
    return gauss

def gauss_loss_with_sigma(src, tgt, sigma_xy,sigma_gmm):
    """Gaussian loss with combined sigma from localization and GMM."""
    size = min(src.size(2), tgt.size(2))
    batch_size = src.size(0)

    src_cut = src[:, :, :size]
    tgt_cut = tgt[:, :, :size]
    sigma_xy = sigma_xy[:,:size].cuda()

    sigma_gmm_diag = torch.mean(torch.diagonal(sigma_gmm, dim1=2, dim2=3))
    final_sigma = torch.sqrt(sigma_xy ** 2 + sigma_gmm_diag**2)

    src_expanded = src_cut.unsqueeze(2).repeat(1, 1, size, 1).transpose(-1,-2)
    a = (src_expanded - tgt_cut.unsqueeze(2)) ** 2
    a = a.sum(dim=1)

    b = final_sigma.unsqueeze(2).pow(2) * 2
    b = b.repeat(1, 1, size).to(a)

    gauss_weights = torch.exp(-a / b)
    gauss_one_particle = gauss_weights.sum(dim=2)

    gauss = gauss_one_particle.sum()
    gauss = gauss / (batch_size * size * size)
    return gauss

def gauss_loss_MLE(src, tgt, sigma_xy, sigma_gmm,dist_cutoff=2.0):
    """
    Compute MLE-based Gaussian loss between two point clouds.

    Args:
    - src: Source point cloud, shape (B, 3, N)
    - tgt: Target point cloud, shape (B, 3, M)
    - sigma_xy: Localization uncertainty for each point, shape (B, N)
    - dist_cutoff: Distance cutoff value, default 2.0
    - sigma_gmm: GMM covariance matrices, shape (B, N, 3, 3)

    Returns:
    - loss: Computed loss value
    """
    src = src.cuda()
    tgt = tgt.cuda()
    sigma_xy = sigma_xy.cuda()

    sigmas = sigma_xy.unsqueeze(-1).expand(-1, -1, 3)
    sigma_gmm_diag = torch.diagonal(sigma_gmm, dim1=2, dim2=3)
    final_sigma = sigmas

    svol = ((2 * torch.pi) ** (-3 / 2)) / (final_sigma[:, :, 0] * final_sigma[:, :, 1] * final_sigma[:, :, 2])

    B, _, N = src.shape
    _, _, M = tgt.shape

    src_expanded = src.unsqueeze(-1)
    tgt_expanded = tgt.unsqueeze(2)

    dx = (src_expanded[:, 0, :, :] - tgt_expanded[:, 0, :, :]) / final_sigma[:, :, 0].unsqueeze(-1)
    dy = (src_expanded[:, 1, :, :] - tgt_expanded[:, 1, :, :]) / final_sigma[:, :, 1].unsqueeze(-1)
    dz = (src_expanded[:, 2, :, :] - tgt_expanded[:, 2, :, :]) / final_sigma[:, :, 2].unsqueeze(-1)

    termR2 = dx**2 + dy**2 + dz**2

    expDist = torch.exp(-termR2/ 2)
    sumDist = torch.sum(expDist, dim=2)
    likelihood = svol * sumDist/M
    meanDist = torch.mean(expDist, dim=2)

    loss = torch.mean(likelihood)
    return loss


def gauss_loss_ordered(src, tgt, sigma_xy, length):
    """Gaussian loss with ordered point correspondence."""
    size = min(src.size(2), tgt.size(2))
    batch_size = src.size(0)

    src_cut = src[:, :, :size]
    tgt_cut = tgt[:, :, :size]
    sigma_xy = sigma_xy[:,:size]

    a = (src_cut - tgt_cut) ** 2
    a = a.sum(dim=1)
    b = sigma_xy.pow(2) * 2
    b = b.to(a)
    gauss_weights = torch.exp(-a / b)
    gauss_one_particle = gauss_weights.sum(dim=1)

    gauss = gauss_one_particle.sum()
    gauss = gauss / (batch_size*size)
    return gauss

def gauss_loss_ordered_withWeight(src, tgt, sigma_xy, length):
    """Gaussian loss with weighted ordered correspondence."""
    size = min(src.size(2), tgt.size(2))
    batch_size = src.size(0)

    src_cut = src[:, :, :size]
    tgt_cut = tgt[:, :, :size]
    sigma_xy = sigma_xy[:,:size]

    n = 1

    src_expanded = src_cut.unsqueeze(2).repeat(1, 1, 2, 1)
    a = (src_expanded - tgt_cut.unsqueeze(2)) ** 2
    a = a.sum(dim=1)

    b = sigma_xy.unsqueeze(1).pow(2) * 2

    b1 = torch.cat((b,torch.full((batch_size,b.size(1),b.size(2)),(10/100)**2* 2).to(b)),dim=1).to(a)

    gauss_weights1 = torch.exp(-a / b1)

    gauss_one_particle = gauss_weights1.sum(dim=1)

    gauss = gauss_one_particle.sum()
    gauss = gauss / (batch_size*size)
    return gauss

def gauss_error(src, tgt, sigma_xy):
    """Compute Gaussian error for each point."""
    gauss_one_point_per_particle = []
    for i in range(src.size(1)):
        src_one_point = src[:, i].unsqueeze(1)
        src_expanded = src_one_point.repeat(1,tgt.size(1))
        a = (src_expanded - tgt) ** 2
        a = a.sum(dim=0)

        b = (sigma_xy[i].pow(2)).to(a)
        gauss_weights = torch.exp(-a / b)
        gauss_one_point = torch.mean(gauss_weights)
        gauss_one_point_per_particle.append(gauss_one_point.item())

    return gauss_one_point_per_particle

def generate_uniform_rotations(num_rotations, random_state=None):
    """
    Generate a set of uniformly distributed rotations in 3D space.

    Parameters:
        num_rotations (int): Number of rotations to generate.
        random_state (int or None): Random seed for reproducibility.

    Returns:
        rotations (list of Rotation objects): List of scipy.spatial.transform.Rotation objects.
    """
    if random_state is not None:
        np.random.seed(random_state)

    rotations = []
    for _ in range(num_rotations):
        # Generate a random rotation axis (unit vector)
        rotation_axis = np.random.randn(3)
        rotation_axis /= np.linalg.norm(rotation_axis)

        # Generate a random rotation angle (in radians)
        rotation_angle = np.random.uniform(low=0, high=2 * np.pi)

        # Create a rotation object from the axis and angle
        rotation = R.from_rotvec(rotation_angle * rotation_axis)
        rotation_matrix = rotation.as_matrix()
        rotations.append(rotation_matrix)

    return rotations


from sklearn.manifold import MDS
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
def mds_fuction(matdata,dim ,clusters,is_row=True,is_real_data=False):
    self_sim = []
    particles = matdata['source_withTrans_row']
    sigma_all = matdata['source_uncertainty_row']
    for i in range(len(particles)):
        # sigma = torch.tensor(matdata[idx_sigma][i + 1])
        # idx = sigma < torch.mean(sigma)
        # sigma = sigma[idx].unsqueeze(0)
        # src = torch.tensor(matdata[idx_point][i].T[:, idx]).unsqueeze(0)
        # tgt = src
        src = torch.tensor(particles[i].T).unsqueeze(0)
        tgt =src
        # sigma = torch.tensor(matdata[idx_sigma][i+1]).unsqueeze(0)
        sigma = torch.tensor(sigma_all[i])
        sigma = torch.full(sigma.size(), torch.mean(sigma)).unsqueeze(0)
        # sigma = torch.full(sigma.size(), 10).unsqueeze(0)
        self_gauss = gauss_loss_optimized(src,tgt,sigma,0)
        self_sim.append(self_gauss.item())
    # self_sim = np.array(self_sim)

    dis_sim = np.zeros((len(particles),len(particles)))
    for i in range (0,len(particles)-1):
        # sigma = torch.tensor(matdata[idx_sigma][i + 1])
        # idx = sigma<torch.mean(sigma)
        # sigma = sigma[idx].unsqueeze(0)
        # src = torch.tensor(matdata[idx_point][i].T[:, idx]).unsqueeze(0)
        for j in range(i,len(particles)):
            src = torch.tensor(particles[i].T).unsqueeze(0)
            tgt = torch.tensor(particles[j].T).unsqueeze(0)

            sigma = torch.tensor(sigma_all[i])
            sigma = torch.full(sigma.size(),torch.mean(sigma)).unsqueeze(0)
            # sigma = torch.full(sigma.size(), 10).unsqueeze(0)
            # sigma = torch.tensor(matdata[idx_sigma][i + 1]).unsqueeze(0)

            cross_gauss = gauss_loss_optimized(src,tgt,sigma,0)
            # cross_gauss = np.array(cross_gauss)
            # dis_sim[i][j] = self_sim[i]-cross_gauss.item()
            dis_sim[i][j] = 1 - cross_gauss.item()
    dis_sim = dis_sim + dis_sim.T
    # sim_matrix = np.mean(dis_sim)
    mds = MDS(n_components=dim,dissimilarity='precomputed')
    mds_data = mds.fit_transform(dis_sim)
    kmeans = KMeans(n_clusters=clusters)
    kmeans.fit(mds_data)
    labels = kmeans.labels_
    plt.scatter(mds_data[:, 0], mds_data[:, 1], c=labels, cmap='viridis', marker='o', edgecolor='k')
    plt.show()

    new_clustered_particles = []
    new_clustered_gt = []
    new_clustered_sigma = []
    all_idx_values = []
    for i in range (clusters):
        idx_values = np.where(labels == i)[0]
        all_idx_values.append(idx_values)
        cluster_particles = [particles[i] for i in idx_values]
        new_clustered_particles.append(cluster_particles)
        cluster_sigma = [particles[i] for i in idx_values]
        new_clustered_sigma.append(cluster_sigma)
        # if not is_real_data:
        #     cluster_gt = [matdata[9][i] for i in idx_values]
        #     new_clustered_gt.append(cluster_gt)
        # cluster_particles = np.array(cluster_particles)
    return new_clustered_particles,new_clustered_sigma,all_idx_values

def error_NPC(all_gt_sites):
    """Compute error metric for Nuclear Pore Complex."""
    n = len(all_gt_sites)
    distances_all = 0
    for i in range(n):
        src = all_gt_sites[i]
        for j in range(i + 1, n):
            tgt = all_gt_sites[j]
            diff = src[:, np.newaxis, :] - tgt[np.newaxis, :, :]
            distances = np.linalg.norm(diff, axis=2)
            min_distances = np.min(distances, axis=1)
            distances_all = distances_all+np.mean(min_distances)
    distances_all = distances_all/(n*(n-1)/2)
    return distances_all



def normalize_point_cloud(pc):
    centroid = np.mean(pc, axis=0)
    t = np.sqrt(np.sum(pc ** 2, axis=1))
    m = np.max(np.sqrt(np.sum(pc ** 2, axis=1)))
    pc_normalized = pc / m
    return pc_normalized

def dbscan_center(data):
    """Find cluster centers using DBSCAN."""
    X = data
    dbscan = DBSCAN(eps=0.1, min_samples=5)
    dbscan.fit(X)
    labels = dbscan.labels_
    unique_labels = set(labels)
    cluster_centers = []
    
    for label in unique_labels:
        if label == -1:
            continue
        cluster = X[labels == label]
        center = cluster.mean(axis=0)
        cluster_centers.append(center)
    cluster_centers = np.array(cluster_centers)

    return cluster_centers

def normalize_point_cloud(pc):
    """Normalize point cloud to unit scale."""
    centroid = np.mean(pc, axis=0)
    t = np.sqrt(np.sum(pc ** 2, axis=1))
    m = np.max(np.sqrt(np.sum(pc ** 2, axis=1)))
    pc_normalized = pc / m
    return pc_normalized, centroid, m

def data_preprocessing(pc,u,u_row,upper_bound,lower_bound,s_or,sigma_low=0):
    for i in range(3):
        idx_filter = np.where(lower_bound < pc[:, i])[0]
        pc = pc[idx_filter]
        u_row = u_row[idx_filter]
        u = u[idx_filter]
        # u_z = u_z[idx_filter]
        idx_filter = np.where(pc[:, i] < upper_bound)[0]
        pc = pc[idx_filter]
        u_row = u_row[idx_filter]
        u = u[idx_filter]

    if s_or:
        pc,idx  = statistical_or(pc)
        u_row = u_row[idx]
        u = u[idx]

    if sigma_low !=0:
        idx = np.where(u_row < sigma_low)[0]
        pc = pc[idx]
        u = u[idx]
    # u_z = u_z[idx]
###################################################
    # idx_filter = np.where(0 < pc[:, 2])[0]
    # pc = pc[idx_filter]
    # u = u[idx_filter]
    # pc[:, 2] = 0

    return pc,u

def realign_icp(matdata,is_row=False):
    all_tran_particles = []
    particles_return = []
    num = 0
    if is_row:
        idx = 6
    else:
        idx = 3
    for i in range(len(matdata[idx])):
        particle = matdata[idx][i]
        length = np.shape(particle)[0]
        superparticle = matdata[2]
        templete = np.concatenate((superparticle[:num], superparticle[num + length:]), axis=0)
        # if i == 0:
        #     templete = np.concatenate((superparticle[:num], superparticle[num + length:]), axis=0)
        # else:
        #     templete = particles_return[i-1]
        num = num + length
        x, tran = icp(particle, templete, vis=False)
        all_tran_particles.extend(x)
        particles_return.append(x)
    all_tran_particles = np.array(all_tran_particles)
    np.savetxt('checkpoints/dgmr_result_realign.txt', all_tran_particles)
    # all_tran_particles,ind = statistical_or(all_tran_particles)
    return [matdata[0],matdata[1],all_tran_particles,particles_return,matdata[4],matdata[5],matdata[6]]

def transform_gmm(means, covariances, weights, R, t):
    """
    Transform GMM by rotation and translation.

    Args:
    - means: Mean vectors, shape (B, J, 3)
    - covariances: Covariance matrices, shape (B, J, 3, 3)
    - weights: Weights, shape (B, N, J)
    - R: Rotation matrix, shape (B, 3, 3)
    - t: Translation vector, shape (B, 3, 1)

    Returns:
    - transformed_means: Transformed mean vectors, shape (B, J, 3)
    - transformed_covariances: Transformed covariance matrices, shape (B, J, 3, 3)
    """
    transformed_means = torch.matmul(means.unsqueeze(-2), R.transpose(1, 2)).squeeze(-2) + t.squeeze(-1)
    transformed_covariances = torch.matmul(R, torch.matmul(covariances, R.transpose(1, 2)))

    return transformed_means, transformed_covariances

def gmm_register_ds(pi_s, pit_s, mu_s, mu_t, sigma_t):
    '''
    Inputs:
        pi: B x J
        mu: B x J x 3
        sigma: B x J x 3 x 3
    '''
    c_s = pi_s.unsqueeze(1) @ mu_s
    # c_t = pit_s.unsqueeze(1) @ mu_t  # why pi_s
    c_t = pi_s.unsqueeze(1) @ mu_t

    # sigma_t = sigma_t.float() ##############################################
    Ms = torch.sum((pi_s.unsqueeze(2) * (mu_s - c_s)).unsqueeze(3) @
                   (mu_t - c_t).unsqueeze(2) @ sigma_t.inverse(), dim=1)

    epsilon = 1e-2* torch.max(torch.abs(Ms)).to(Ms)
    Ms_stable = Ms + epsilon * torch.eye(Ms.shape[-2], Ms.shape[-1]).to(Ms)

    Ms_stable = Ms_stable / torch.norm(Ms_stable)
    if torch.isnan(Ms_stable).any() or torch.isinf(Ms_stable).any():
        print("Ms_stable contains invalid values!")
        Ms_stable = torch.nan_to_num(Ms_stable, nan=0.0, posinf=1e6, neginf=-1e6)

    U, _, V = torch.linalg.svd(Ms_stable.cpu())
    U = U.cuda()
    V = V.transpose(-1,-2).cuda()
    S = torch.eye(3).unsqueeze(0).repeat(U.shape[0], 1, 1).to(U.device)
    S[:, 2, 2] = torch.det(V @ U.transpose(1, 2))
    R = V @ S @ U.transpose(1, 2)
    t = c_t.transpose(1, 2) - R @ c_s.transpose(1, 2)
    bot_row = torch.Tensor([[[0, 0, 0, 1]]]).repeat(R.shape[0], 1, 1).to(R.device)
    T = torch.cat([torch.cat([R, t], dim=2), bot_row], dim=1)
    return R,t,T
def transform_gmm(means, covariances, weights, R, t):
    """
    Transform GMM by rotation and translation.

    Args:
    - means: Mean vectors, shape (B, J, 3)
    - covariances: Covariance matrices, shape (B, J, 3, 3)
    - weights: Weights, shape (B, N, J)
    - R: Rotation matrix, shape (B, 3, 3)
    - t: Translation vector, shape (B, 3, 1)

    Returns:
    - transformed_means: Transformed mean vectors, shape (B, J, 3)
    - transformed_covariances: Transformed covariance matrices, shape (B, J, 3, 3)
    """
    transformed_means = torch.matmul(means.unsqueeze(-2), R.transpose(1, 2)).squeeze(-2) + t.squeeze(-1)
    transformed_covariances = torch.matmul(R, torch.matmul(covariances, R.transpose(1, 2)))

    return transformed_means, transformed_covariances

def merge_gmms(pi, mu, sigma):
    """
    Merge multiple Gaussian Mixture Models.

    Args:
    - pi: GMM weights, shape (B, J)
    - mu: GMM means, shape (B, J, 3)
    - sigma: GMM covariance matrices, shape (B, J, 3, 3)

    Returns:
    - pi_expanded: Merged weights, shape (B, J)
    - mu_expanded: Merged means, shape (B, J, 3)
    - sigma_expanded: Merged covariance matrices, shape (B, J, 3, 3)
    """
    B,_ = pi.size()
    pi_merged = pi.mean(dim=0)
    mu_merged = mu.mean(dim=0)
    sigma_merged = sigma.mean(dim=0)

    pi_expanded = pi_merged.unsqueeze(0)
    mu_expanded = mu_merged.unsqueeze(0)
    sigma_expanded = sigma_merged.unsqueeze(0)

    return pi_expanded, mu_expanded, sigma_expanded

def filter_and_merge_gmms(pi, mu, sigma, sigma_threshold=0.1, pi_threshold=0.01):
    """
    Filter and merge Gaussian Mixture Models.
    Removes Gaussians with large sigma values or small pi values.

    Args:
    - pi: Weights, shape (B, J)
    - mu: Means, shape (B, J, 3)
    - sigma: Covariance matrices, shape (B, J, 3, 3)
    - sigma_threshold: Sigma threshold, default 0.1
    - pi_threshold: Pi threshold, default 0.01

    Returns:
    - pi_merged: Merged weights, shape (1, J)
    - mu_merged: Merged means, shape (1, J, 3)
    - sigma_merged: Merged covariance matrices, shape (1, J, 3, 3)
    """
    B, J, _ = mu.shape

    pi_merged = torch.zeros(J, device=pi.device)
    mu_merged = torch.zeros(J, 3, device=mu.device)
    sigma_merged = torch.zeros(J, 3, 3, device=sigma.device)

    for j in range(J):
        eigenvalues = torch.linalg.eigvalsh(sigma[:, j, :, :])
        max_eigenvalues = torch.max(eigenvalues, dim=1).values

        sigma_valid_mask = max_eigenvalues < sigma_threshold
        pi_valid_mask = pi[:, j] > pi_threshold

        valid_mask = sigma_valid_mask & pi_valid_mask
        valid_count = torch.sum(valid_mask)

        if valid_count > 0:
            valid_pi = pi[valid_mask, j]
            valid_mu = mu[valid_mask, j, :]
            valid_sigma = sigma[valid_mask, j, :, :]

            weights = valid_pi / torch.sum(valid_pi)

            pi_merged[j] = torch.sum(valid_pi)
            mu_merged[j] = torch.sum(weights[:, None] * valid_mu, dim=0)
            sigma_merged[j] = torch.sum(weights[:, None, None] * valid_sigma, dim=0)
        else:
            pi_merged[j] = 0.0
            mu_merged[j] = mu[0, j, :]
            sigma_merged[j] = sigma[0, j, :, :]

    pi_expanded = pi_merged.unsqueeze(0)
    mu_expanded = mu_merged.unsqueeze(0)
    sigma_expanded = sigma_merged.unsqueeze(0)

    return pi_expanded, mu_expanded, sigma_expanded

def vis_gauss(pi,mu,sigma,i):
    """Visualize Gaussian Mixture Model."""
    pi = pi[i].detach().cpu().numpy()
    mu = mu[i].detach().cpu().numpy()
    sigma = sigma[i].detach().cpu().numpy()
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.set_axis_off()
    ax.grid(False)
    ax.set_box_aspect([1, 1, 1])
    ax.set_xlim([-1,1])
    ax.set_ylim([-1,1])
    ax.set_zlim([-1,1])

    plot_gmm(ax, pi, mu, sigma)
    plt.show()

def vis_gaussandPoints(pi,mu,sigma,i,pts,num):
    """Visualize GMM and point cloud together."""
    pi = pi[i].detach().cpu().numpy()
    mu = mu[i].detach().cpu().numpy()
    sigma = sigma[i].detach().cpu().numpy()
    fig = plt.figure(figsize=(4, 4),facecolor='black')
    ax = fig.add_subplot(111, projection='3d')

    ax.set_box_aspect([1, 1, 1])
    ax.set_xlim([-1,1])
    ax.set_ylim([-1,1])
    ax.set_zlim([-1,1])

    plot_gmm(ax, pi, mu, sigma)
    plot_pcd(ax, pts)

    plt.savefig(
        "D:/xijiayi/work/deepfusion_v5/checkpoints/fig/%d_gmm_and_points.png"%num,
        dpi=300,
        bbox_inches='tight',
        pad_inches=0.1,
        facecolor='white'
    )
    plt.close(fig)

def vis_Points(pts,num):
    """Visualize point cloud only."""
    fig = plt.figure(figsize=(4, 4),facecolor='black')
    ax = fig.add_subplot(111, projection='3d')

    ax.set_box_aspect([1, 1, 1])
    ax.set_xlim([-1,1])
    ax.set_ylim([-1,1])
    ax.set_zlim([-1,1])

    plot_pcd(ax, pts)

    plt.savefig(
        "D:/xijiayi/work/deepfusion_v5/checkpoints/fig/%d_gmm_and_points.png"%num,
        dpi=300,
        bbox_inches='tight',
        pad_inches=0.1,
        facecolor='white'
    )
    plt.close(fig)

def compute_log_likelihood_batch(points, means, covariances, weights):
    """
    Compute log-likelihood of point cloud data under GMM (supports batch computation).

    Args:
        points: Point cloud data, shape (B, N, 3)
        means: Gaussian means, shape (B, K, 3)
        covariances: Gaussian covariance matrices, shape (B, K, 3, 3)
        weights: Mixture coefficients, shape (B, K)

    Returns:
        log_likelihood: Log-likelihood values, shape (B,)
    """
    B, N, _ = points.shape
    _, K, _ = means.shape

    points = points.unsqueeze(2)
    means = means.unsqueeze(1)
    covariances = covariances.unsqueeze(1)

    gaussian = dist.MultivariateNormal(means, covariances)

    log_probs = gaussian.log_prob(points)
    probs = torch.exp(log_probs)

    weights = weights.unsqueeze(1)
    weighted_probs = weights * probs
    point_probs = weighted_probs.sum(dim=-1)

    log_likelihood = torch.log(point_probs).sum(dim=-1)

    return log_likelihood

def get_align_all2one(predict_data, mu_t, sigma_t, pi_t,t,vis=True):
    """Align all particles to one reference using GMM."""
    super_particles = []
    super_particles_row = []
    mu_trans_all = []
    sigma_trans_all = []
    pi_trans_all = []
    particles_trans_all = []
    particles_trans_row_all = []
    sigma_factor_mean_all = []
    trans_gt_all = []

    _, J, _ = mu_t.size()
    super_mu = torch.empty(0, J, 3).cuda()
    super_pi = torch.empty(0, J).cuda()
    super_sigma = torch.empty(0, J, 3, 3).cuda()

    for i in tqdm(range(len(predict_data['gmm_mu_pred']))):
    # for i in range(100):
        mu = predict_data['gmm_mu_pred'][i]
        sigma = predict_data['gmm_sigma_pred'][i]
        pi = predict_data['gmm_pi_pred'][i]
        pts = predict_data['source_withoutTrans_filter'][i]
        pts_row = predict_data['source_withoutTrans_row'][i]
        sigma_factor = predict_data['sigma_factor'][i]
        gt_sites = torch.tensor(predict_data['src_gt_sites'][i]).transpose(-1,-2).to(mu)
        m = predict_data['m'][i]
        R, t, T = gmm_register_ds(pi, pi_t, mu, mu_t, sigma_t)

        trans_mu,trans_sigma = transform_gmm(mu,sigma,pi,R,t)
        trans_pi = pi
        trans_points = transform_point_cloud(pts,R,t)
        trans_points_row = transform_point_cloud(pts_row,R,t*m)
        trans_gt = transform_point_cloud(gt_sites,R,t*m)

        sigma_factor = torch.diagonal(sigma_factor, dim1=2, dim2=3)
        sigma_factor_mean = sigma_factor.mean(dim=2)
        mu_trans_all.append(trans_mu)
        sigma_trans_all.append(trans_sigma)
        pi_trans_all.append(trans_pi)
        #
        super_mu = torch.cat([super_mu, trans_mu], dim=0)
        super_pi = torch.cat([super_pi, trans_pi], dim=0)
        super_sigma = torch.cat([super_sigma, trans_sigma], dim=0)
        #
        batch_size = pts.size(0)
        for b in range(batch_size):
            particles_trans_all.append(trans_points[b].clone().detach().cpu().numpy().T)
            particles_trans_row_all.append(trans_points_row[b].clone().detach().cpu().numpy().T)
            super_particles.extend(trans_points[b].clone().detach().cpu().numpy().T)
            super_particles_row.extend(trans_points_row[b].clone().detach().cpu().numpy().T)
            sigma_factor_mean_all.append(sigma_factor_mean[b])
            trans_gt_all.append(trans_gt[b].clone().detach().cpu().numpy().T)

    pi_t_new,mu_t_new,sigma_t_new = filter_and_merge_gmms(super_pi,super_mu,super_sigma,sigma_threshold=0.1)
    if vis == True:
        visualize_with_label(super_particles)
        visualize_with_label(super_particles_row)
        vis_gauss(pi_t_new,mu_t_new,sigma_t_new,0)

    return {    'mu_trans_all': mu_trans_all,
                'sigma_trans_all': sigma_trans_all,
                'pi_trans_all': pi_trans_all,
                'super_particles': super_particles,
                'super_particles_row': super_particles_row,
                'particles_trans_all': particles_trans_all,
                'particles_trans_row_all': particles_trans_row_all,
                'mu_t_new': mu_t_new,
                'sigma_t_new': sigma_t_new,
                'pi_t_new': pi_t_new,
                'sigma_factor_mean_all':sigma_factor_mean_all,
                'trans_gt_all':trans_gt_all}

def get_align_onebyone(predict_data, mu_t, sigma_t, pi_t,len,threshold,vis=True):
    """Align particles one by one iteratively."""
    super_particles = []
    super_particles_row = []
    mu_trans_all = []
    sigma_trans_all = []
    pi_trans_all = []
    particles_trans_all = []
    particles_trans_row_all = []
    sigma_factor_mean_all = []

    _, J, _ = mu_t.size()
    super_mu = torch.empty(0, J, 3).cuda()
    super_pi = torch.empty(0, J).cuda()
    super_sigma = torch.empty(0, J, 3, 3).cuda()

    for i in tqdm(range(len)):
        mu = predict_data['gmm_mu_pred'][i]
        sigma = predict_data['gmm_sigma_pred'][i]
        pi = predict_data['gmm_pi_pred'][i]
        pts = predict_data['source_withoutTrans_filter'][i]
        pts_row = predict_data['source_withoutTrans_row'][i]
        sigma_factor = predict_data['sigma_factor'][i]
        m = predict_data['m'][i]
        R, t, T = gmm_register_ds(pi, pi_t, mu, mu_t, sigma_t)
        trans_mu,trans_sigma = transform_gmm(mu,sigma,pi,R,t)
        trans_pi = pi
        trans_points = transform_point_cloud(pts,R,t)
        trans_points_row = transform_point_cloud(pts_row,R,t*m)

        sigma_factor = torch.diagonal(sigma_factor, dim1=2, dim2=3)
        sigma_factor_mean = sigma_factor.mean(dim=2)
        mu_trans_all.append(trans_mu)
        sigma_trans_all.append(trans_sigma)
        pi_trans_all.append(trans_pi)

        super_mu = torch.cat([super_mu, trans_mu], dim=0)
        super_pi = torch.cat([super_pi, trans_pi], dim=0)
        super_sigma = torch.cat([super_sigma, trans_sigma], dim=0)
        pi_t, mu_t, sigma_t = filter_and_merge_gmms(super_pi, super_mu, super_sigma, threshold)

        batch_size = pts.size(0)
        for b in range(batch_size):
            particles_trans_all.append(trans_points[b].clone().detach().cpu().numpy().T)
            particles_trans_row_all.append(trans_points_row[b].clone().detach().cpu().numpy().T)
            super_particles.extend(trans_points[b].clone().detach().cpu().numpy().T)
            super_particles_row.extend(trans_points_row[b].clone().detach().cpu().numpy().T)
            sigma_factor_mean_all.append(sigma_factor_mean[b])

    pi_t_new = pi_t
    mu_t_new = mu_t
    sigma_t_new = sigma_t

    if vis == True:
        visualize_with_label(super_particles)
        visualize_with_label(super_particles_row)
        vis_gauss(pi_t_new,mu_t_new,sigma_t_new,0)

    return { 'mu_trans_all': mu_trans_all,
                'sigma_trans_all': sigma_trans_all,
                'pi_trans_all': pi_trans_all,
                'super_particles': super_particles,
                'super_particles_row': super_particles_row,
                'particles_trans_all': particles_trans_all,
                'particles_trans_row_all': particles_trans_row_all,
                'mu_t_new': mu_t_new,
                'sigma_t_new': sigma_t_new,
                'pi_t_new': pi_t_new,
                'sigma_factor_mean_all':sigma_factor_mean_all}

if __name__ == '__main__':
    num_rotations = 10
    rotation_matrices = generate_uniform_rotations(num_rotations, random_state=None)

    print(rotation_matrices)











