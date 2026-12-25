#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
@Project -> File   ：DeepFusionV2 -> configs
@IDE    ：PyCharm
@Author ：Xijiayi
@Date   ：2024/12/19 14:00
@Desc   ：
"""
import argparse


def configs():
    parser = argparse.ArgumentParser(description='Point Cloud Registration')

    parser.add_argument('--exp_name', type=str, default='test', help='Name of the experiment')
    parser.add_argument('--model', type=str, default='dgmr', help='Model to use, [dcp] [pcr] [deepgmr] [ogmm]')
    parser.add_argument('--batch_size', type=int, default=16, help='Size of batch')
    parser.add_argument('--test_batch_size', type=int, default=1, help='Size of test batch')
    parser.add_argument('--epochs', type=int, default=100, help='number of episode to train')
    parser.add_argument('--use_sgd', type=bool, default=False, help='Use SGD')
    parser.add_argument('--lr', type=int, default=0.0001, help='learning rate (default: 0.001, 0.1 if using sgd)')
    parser.add_argument('--momentum', type=int, default=0.9, help='SGD momentum (default: 0.9)')
    parser.add_argument('--no_cuda', type=bool, default=False, help='enables CUDA training')
    parser.add_argument('--seed', type=int, default=1, help='random seed (default: 1)')
    parser.add_argument('--eval', type=bool, action='store_true', help='evaluate the model')
    parser.add_argument('--finetune', type=bool, action='store_true', help='finetune the model')

    parser.add_argument('--dataset', type=str, default='SMLM3d')
    parser.add_argument('--model_path', type=str, help='model path')
    parser.add_argument('--factor', type=int, default=4,help='model path')
    parser.add_argument('--n_clusters', type=int, default=16, help='clusters number')

    parser.add_argument('--real_data', type=bool, action='store_true', help='data type')
    parser.add_argument('--is_cluster', type=bool, action='store_true')
    parser.add_argument('--iter_times', type=int, default=4)
    parser.add_argument('--is_fliter', type=bool, action='store_true')

    return parser.parse_args()

