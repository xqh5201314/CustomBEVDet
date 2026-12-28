"""Dense train targets, single-scan evaluation on the front Ego grid."""
_base_ = './occ_ego_dense_obstacle.py'
pc_range = [0., -25.6, -1., 51.2, 25.6, 5.4]
cameras = ['CAM_FRONT']
supervision_cameras = ['CAM_FRONT']
