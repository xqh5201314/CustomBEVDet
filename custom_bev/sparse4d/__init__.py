"""Sparse4D camera detectors for the simplified BEV manifest."""

CLASSES = ('car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
           'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone')
CAMERAS = ('CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_FRONT_LEFT', 'CAM_BACK',
           'CAM_BACK_LEFT', 'CAM_BACK_RIGHT')
WEIGHTS = {'v1': 'sparse4dv1_r101_H4_release.pth',
           'v2': 'sparse4dv2_r50_HInf_256x704.pth', 'v3': 'sparse4dv3_r50.pth'}
