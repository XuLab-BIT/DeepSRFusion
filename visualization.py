#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
Visualization module for point cloud data.
"""
import h5py
import numpy as np
from numpy.core.fromnumeric import reshape
import open3d as o3d
import matplotlib.pyplot as plt
import scipy.io as scio

def load_mat(mat_filename):
    """Load .mat file and extract superParticle data."""
    path = mat_filename
    matdata = scio.loadmat(path)['superParticle']
    return matdata

def load_one_particle(matdata,n):
    """Load a single particle from mat data."""
    data = matdata[0, n][0][0][0]
    data =data[:,:3]
    return data

def load_all_particles(matdata):
    """Load all particles from mat data."""
    n = matdata.shape[1]
    data_all = matdata[0,0][0][0][0][:,:3]
    for i in range(1,n):
        data = matdata[0,i][0][0][0]
        data = data[:,:3]
        data_all = np.concatenate((data_all,data),axis=0)
    return data_all

def visualize_with_label(cloud, window_name="open3d"):
    """Visualize a single point cloud."""
    pt = o3d.geometry.PointCloud()
    pt.points = o3d.utility.Vector3dVector(cloud)
    pt.paint_uniform_color([1,0,0])

    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name= window_name , width=500, height=500)
    render_option: o3d.visualization.RenderOption = vis.get_render_option()
    render_option.background_color = np.array([0,0,0])
    render_option.point_size = 1.0

    vis.add_geometry(pt)

    vis.run()

def vis_two_cloud(a,b,name):
    """Visualize two point clouds together."""
    pt1=o3d.geometry.PointCloud()
    pt1.points=o3d.utility.Vector3dVector(a)
    pt1.paint_uniform_color([1,0,0])

    pt2=o3d.geometry.PointCloud()
    pt2.points=o3d.utility.Vector3dVector(b)
    pt2.paint_uniform_color([0,0,1])

    vis1 = o3d.visualization.Visualizer()
    vis1.create_window(window_name=name, width=500, height=500)
    vis1.add_geometry(pt1)
    vis1.add_geometry(pt2)
    vis1.run()


def vis_together(a,b,c,d):
    """Visualize four point clouds together."""
    pt1=o3d.geometry.PointCloud()
    pt1.points=o3d.utility.Vector3dVector(a)
    pt1.paint_uniform_color([1,0,0])

    pt2=o3d.geometry.PointCloud()
    pt2.points=o3d.utility.Vector3dVector(b)
    pt2.paint_uniform_color([0,1,0])

    pt3=o3d.geometry.PointCloud()
    pt3.points=o3d.utility.Vector3dVector(c)
    pt3.paint_uniform_color([1,0,0])

    pt4=o3d.geometry.PointCloud()
    pt4.points=o3d.utility.Vector3dVector(d)
    pt4.paint_uniform_color([0,1,0])

    vis1 = o3d.visualization.Visualizer()
    vis1.create_window(window_name='src & target', width=500, height=500)
    vis1.add_geometry(pt1)
    vis1.add_geometry(pt2)

    vis2 = o3d.visualization.Visualizer()
    vis2.create_window(window_name='src -> target', width=500, height=500)
    vis2.add_geometry(pt3)
    vis2.add_geometry(pt4)
    vis1.run()
    vis2.run()



def load_h5(h5_filename):
    """Load .h5 file for ModelNet40 data."""
    f = h5py.File(h5_filename)
    data = f['data'][:]
    label = f['label'][:]
    return (data, label)

def load_h5_data_label_seg(h5_filename):
    f = h5py.File(h5_filename)
    data = f['data'][:]
    label = f['label'][:]
    seg = f['pid'][:]
    return (data, label, seg)

import open3d as o3d
import numpy as np

def icp_all2one(matdata):
    """Apply ICP alignment to all particles to a single reference."""
    n=50
    data_all = []
    all_tran_particles = []
    all_tran_matrix = []
    for i in range(0, n):
        data = matdata[0, i][0][0][0][:, :3]
        if data.shape[0]>550:
            data_all.append(data)
    data_all = np.array(data_all, dtype=object)
    target = data_all[2]
    for p in range(0,data_all.shape[0]):
        src = data_all[p]
        points,trans = icp(src,target,vis=False)
        np.savetxt('result/'+str(p)+'.txt', points)
        all_tran_particles.extend(points)
        all_tran_matrix.append(trans[:3, :3].reshape(-1))
    
    all_tran_particles = np.array(all_tran_particles)
    visualize_with_label(all_tran_particles)
    
    all_tran_matrix = np.array(all_tran_matrix)
    np.savetxt('icp_matrix_all.txt', all_tran_matrix)








if __name__ == '__main__':
    mat_filename = "data/SMLM_3Ddata/groundtruth3D.mat"
    matdata = load_mat(mat_filename)
    visualize_with_label(matdata)



