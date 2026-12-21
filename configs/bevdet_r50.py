# MMDetection3D 0.17.1, single-frame, camera-only. All coordinates in meters.
classes = ['car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
           'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone']
input_size = (256, 448)  # height, width. Both divisible by 32.
pc_range = [-51.2, -51.2, -5., 51.2, 51.2, 3.]
bev_step = 0.8
depth = [1., 61., 1.]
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
