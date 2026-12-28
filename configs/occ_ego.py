"""Ego grid shared by the three-class baseline and FlashOCC label generator."""
_base_ = './bevdet_r50.py'
pc_range = [-40., -40., -1., 40., 40., 5.4]
bev_step = 0.4
z_bins = 16
lidar_dim = 4
occ_mode = 'three'
coordinate_frame = 'ego'
