"""Small trainable 3D encoder for the SDK's 32-channel voxel templates."""
from torch import nn
from torch.nn import functional as F

from .ops import _AlignBEVOp, _GatherBEVOp


class VoxelEncoder(nn.Module):
    """Keep all height slices and project each voxel to the 18 occupancy classes."""

    def __init__(self, profile):
        super().__init__()
        self.temporal = profile.temporal
        # Reduce the full-resolution volume before spatial filtering. The
        # depthwise 3D kernel mixes neighbours in all three spatial dimensions.
        width = 16
        self.stem = nn.Sequential(
            nn.Conv3d(64 if self.temporal else 32, width, 1, bias=False),
            nn.BatchNorm3d(width),
            nn.ReLU(inplace=True),
        )
        self.residual = nn.Sequential(
            nn.Conv3d(width, width, 3, padding=1, groups=width, bias=False),
            nn.BatchNorm3d(width),
            nn.ReLU(inplace=True),
            nn.Conv3d(width, width, 1, bias=False),
            nn.BatchNorm3d(width),
        )
        self.occ_head = nn.Conv3d(width, 18, 1)

    @staticmethod
    def _fuse(current, inputs):
        batch, channels, z, y, x = current.shape
        # SDK history channel c*Z+z stores a full XY plane before fusion.
        cache = current.reshape(batch, channels * z, y, x)
        aligned = _AlignBEVOp.apply(inputs['adj_feats'], inputs['transforms'])
        # The generic 3D exporter uses GatherBEV's default current-first order.
        fused = _GatherBEVOp.apply(aligned, cache, inputs['flag'], 1)
        return fused.reshape(batch, 2 * channels, z, y, x), cache

    def forward(self, bev, inputs):
        # Pool layout [B,Z,Y,X,C] becomes Conv3d layout [B,C,Z,Y,X].
        volume = bev.permute(0, 4, 1, 2, 3).contiguous()
        outputs = {}
        if self.temporal:
            volume, outputs['curr_bevfeat'] = self._fuse(volume, inputs)
        features = self.stem(volume)
        features = F.relu(features + self.residual(features), inplace=True)
        # Labels use [B,X,Y,Z]. Keep the class dimension last for the loss.
        outputs['occ_logits'] = self.occ_head(features).permute(0, 4, 3, 2, 1).contiguous()
        return outputs
