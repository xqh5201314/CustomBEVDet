# MMDetection3D 0.17.1, single-frame, camera-only. All coordinates in meters.
classes = ['car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
           'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone']
input_size = (256, 448)  # height, width. Both divisible by 32.
pc_range = [-51.2, -51.2, -5., 51.2, 51.2, 3.]
bev_step = 0.8
depth = [1., 61., 1.]
# Profiles are resolved once for a new run. Resume uses the saved transforms.
# Preserve the resize distribution relative to the authors' 704/1600 width ratio.
aug_defaults = dict(det='bevdet', occ='flashocc')
_ida = dict(mode='ida', resize_range=[.38 / .44, .55 / .44],
            bottom=[0., 0.], rotate_deg=5.4, flip_prob=.5)
_bda = dict(rotate_deg=22.5, scale=[.95, 1.05], flip_x_prob=.5, flip_y_prob=.5)
aug_profiles = dict(
    bevdet=dict(image=_ida, bev=_bda),
    bevdepth=dict(image=dict(_ida, resize_range=[.386 / .44, .55 / .44]), bev=_bda),
    flashocc=dict(image=_ida, bev=dict(_bda, rotate_deg=0., scale=[1., 1.])),
    surroundocc=dict(image=dict(mode='photometric', brightness=32., contrast=[.5, 1.5],
                                saturation=[.5, 1.5], hue=18., swap_channels=True),
                     grid=dict(prob=.7, ratio=.5), bev=None),
    legacy=dict(image=dict(zoom=1.10, rotate_deg=4., flip_prob=.5, brightness=12., contrast=.10),
                bev=dict(rotate_deg=15., scale=[.95, 1.05], flip_x_prob=0., flip_y_prob=.5)))
del _ida, _bda
lidar_dim = 5
depth_weight = 0.5
max_objs = 500
batch_size = 2
epochs = 12
workers = 2
lr = 0.0002
grad_clip = 5.
score_threshold = 0.1
backbone_weights = '~/.cache/torch/hub/checkpoints/resnet50-0676ba61.pth'
# Use -1 to fine-tune the whole backbone. Stage 4 still trains by default.
frozen_stages = 3
image_channels = 128
lift_channels = 32
bev_channels = 128

# Only used with --task occ. XYZ grid spacing is (0.8, 0.8, 0.5) m.
z_bins = 16
positive_weight = 3.0
occ_mode = 'binary'  # --occ-mode three to split hits into ground / obstacle
occ_class_weights = [1., 6., 7.]  # free, ground, obstacle
# Occ3D order, including others at 0 and free at 17. Fixed training priors.
semantic_class_weights = [16., 20., 30., 16., 12., 20., 30., 24., 30., 24., 16.,
                          6., 14., 10., 10., 8., 8., 1.]
occ_mask = 'camera'
mesh_weight = .25
sensor_height = None  # optional positive height in m, auto-estimated per scan
ground_tolerance = .18
occ_sweeps = 4  # maximum number of past scans if frames.json includes relative poses
history_weight = 0.5
fill_weight = 0.25
