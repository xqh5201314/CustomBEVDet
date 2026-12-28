"""Optional ablation for the free-space imbalance on mini. Same dense labels."""
_base_ = './occ_ego_dense.py'
occ_class_weights = [1., 6., 20.]  # free, ground, obstacle
