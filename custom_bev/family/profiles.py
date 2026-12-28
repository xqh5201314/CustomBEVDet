"""The six-view networks with deployed weights in the adjacent SDK."""
from dataclasses import dataclass

RANKS = ('ranks_depth', 'ranks_feat', 'ranks_bev', 'interval_starts', 'interval_lengths')
HEADS = ('reg_0', 'height_0', 'dim_0', 'rot_0', 'vel_0', 'heatmap_0')


@dataclass(frozen=True)
class Profile:
    name: str
    task: str
    config: str
    checkpoint: str
    engine: str
    adj_num: int = 0
    channels: int = 64
    voxel: bool = False
    stereo: bool = False
    sid: bool = False
    size: tuple = (256, 704)
    crop: tuple = (140, 0)
    sampling: str = 'bilinear'
    cameras: tuple = ('CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT',
                      'CAM_BACK_LEFT', 'CAM_BACK', 'CAM_BACK_RIGHT')
    classes: tuple = ('car', 'truck', 'construction_vehicle', 'bus', 'trailer',
                      'barrier', 'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone')

    @property
    def temporal(self):
        return self.adj_num > 0

    @property
    def temporal_channels(self):
        return self.channels * (16 if self.voxel else 1)

    @property
    def stereo_channels(self):
        return 64 if self.voxel else (128 if self.size[0] == 512 else 256)

    @property
    def cam_params(self):
        return self.voxel or (self.temporal and self.name != 'bevdet_r50_4d') or self.task in ('panoptic', 'joint')

    @property
    def grid(self):
        return 128 if self.task == 'det' else 200

    @property
    def bounds(self):
        return (-51.2, -51.2, -5, 51.2, 51.2, 3) if self.task == 'det' else (-40, -40, -1, 40, 40, 5.4)

    @property
    def step(self):
        return .8 if self.task == 'det' else .4

    @property
    def z_step(self):
        return .4 if self.voxel else self.bounds[5] - self.bounds[2]

    @property
    def depth(self):
        if self.task == 'det':
            return (1., 60., .5 if self.name == 'bevdet_lt_depth' else 1.)
        return (1., 45., 1. if self.name in ('flashocc_m0', 'bevdepth_pano', 'bevdepth_pano_joint') else .5)

    @property
    def inputs(self):
        names = ('img',) + RANKS
        if self.cam_params:
            names += ('cam_params',)
        if self.temporal:
            names += ('adj_feats', 'transforms', 'flag')
        if self.stereo:
            names += ('prev_stereo_feat', 'curr2adjsensor')
        return names

    @property
    def outputs(self):
        if self.name == 'bevdet_multi':
            return tuple(f'{head[:-1]}{task}' for task in range(6) for head in HEADS)
        names = HEADS if self.task in ('det', 'joint') else ()
        if self.task != 'det':
            names += ('cls_occ_label',)
        if self.task == 'panoptic':
            names += ('inst_center', 'inst_offset')
        if self.temporal:
            names += ('curr_bevfeat',)
        if self.stereo:
            names += ('curr_stereo_feat',)
        return names


_PANO = 'checkpoints/panoptic-flashocc-r50-depth-tiny-pano/epoch_24_ema.pth'
PROFILES = {p.name: p for p in (
    Profile('bevdet_r50', 'det', 'bevdet-oh', 'checkpoints/bevdet-r50-cbgs.pth', 'bevdet_r50_fp16'),
    Profile('bevdet_r50_4d', 'det', 'bevdet_4d', 'checkpoints/bevdet-r50-4d-cbgs.pth',
            'bevdet_r50_4d_fp16', adj_num=1, channels=80),
    Profile('flashocc_m0', 'occ', 'flashocc_m0', 'checkpoints/flashocc-r50-M0-256x704.pth', 'ckpt_m0_fp16'),
    Profile('flashocc_m1', 'occ', 'flashocc', 'onnx/flashocc-r50/bevdet_fp16_fuse_for_c_and_trt.onnx',
            'bevdet_fp16'),
    Profile('flashocc_m2_stereo', 'occ', 'flashocc_4d_stereo', 'checkpoints/flashocc-r50-4d-stereo-256x704.pth',
            'flashocc_m2_4d_stereo_fp16', adj_num=1, channels=80, stereo=True, sid=True),
    Profile('flashocc_m3_swin_stereo', 'occ', 'flashocc_stbase_4d_stereo_512x1408',
            'checkpoints/flashocc-stbase-4d-stereo-512x1408.pth', 'flashocc_m3_4d_stereo_fp16',
            adj_num=1, channels=80, stereo=True, size=(512, 1408), crop=(280, 0)),
    Profile('bevdepth_pano', 'panoptic', 'panoptic_flashocc_r50_tiny', _PANO, 'panoptic_r50_tiny_fp16'),
    Profile('bevdepth_pano_joint', 'joint', 'bevdet_occ_joint', _PANO, ''),
    # SDK configuration templates. Trainable from scratch, no assumed checkpoint.
    Profile('bevdet_multi', 'det', 'bevdet', '', '', channels=80),
    Profile('bevdet_lt_depth', 'det', 'bevdet_lt_depth', '', '', adj_num=8, channels=80, sampling='nearest'),
    Profile('flashocc_4d', 'occ', 'flashocc_4d', '', '', adj_num=1, sampling='nearest'),
    Profile('flashocc_4d_longterm', 'occ', 'flashocc_4d_longterm', '', '', adj_num=8, sampling='nearest'),
    Profile('panoptic_flashocc', 'panoptic', 'panoptic_flashocc', '', '', sampling='nearest'),
    Profile('bevdet_occ_3d', 'occ', 'bevdet_occ_3d', '', '', channels=32, voxel=True, sampling='nearest'),
    Profile('bevdet_occ_r50_4d_stereo', 'occ', 'bevdet_occ_r50_4d_stereo', '', '',
            channels=32, voxel=True, stereo=True, adj_num=1, sampling='nearest'),
    Profile('bevdet_occ_stbase_4d_stereo_512x1408', 'occ', 'bevdet_occ_stbase_4d_stereo_512x1408', '', '',
            channels=32, voxel=True, stereo=True, adj_num=1, sampling='nearest', size=(512, 1408), crop=(280, 0)),
)}
ALIASES = dict(bevdet='bevdet_r50', bevdet4d='bevdet_r50_4d', m0='flashocc_m0',
               m1='flashocc_m1', m2='flashocc_m2_stereo', m3='flashocc_m3_swin_stereo',
               panoptic='bevdepth_pano', joint='bevdepth_pano_joint')


def get(name):
    return PROFILES[ALIASES.get(name, name)]
