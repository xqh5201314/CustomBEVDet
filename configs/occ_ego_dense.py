"""Add past measurements and terrain supervision only on the training split."""
_base_ = './occ_ego.py'
dense_occ = True
occ_sweeps = 3
max_age_us = 2000000
history_weight = 0.5
fill_weight = 0.25
ground_radius = 1.6  # metres to each bracketing measurement
