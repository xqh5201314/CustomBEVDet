"""Forward Ego detection grid for the shared front-view benchmark."""
_base_ = './bevdet_r50.py'
coordinate_frame = 'ego'
lidar_dim = 4
pc_range = [0., -25.6, -5., 51.2, 25.6, 3.]
bev_step = .4
score_threshold = .03
cameras = ['CAM_FRONT']
supervision_cameras = ['CAM_FRONT']
