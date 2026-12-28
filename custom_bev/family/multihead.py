"""BEVDet's six CenterPoint tasks, in the SDK's binding order."""
from torch import nn

from .blocks import ConvModuleWrapper, SeparateHead

# The ten profile classes are contiguous within each task.
GROUP_SIZES = (1, 2, 2, 1, 2, 2)
NMS_SCALE = (1., .7, .7, .4, .55, 1.1, 1., 1., 4.5, 9.)
NMS_THRESHOLD = (.2, .2, .2, .2, .2, .5)
POST_MAX_SIZE = 83
HEADS = tuple(f'{key}_{task}' for task in range(len(GROUP_SIZES))
              for key in ('reg', 'height', 'dim', 'rot', 'vel', 'heatmap'))


class MultiTaskHead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.shared_conv = ConvModuleWrapper(width, 64, 3, padding=1, bias=False,
                                             with_bn=True, with_relu=True)
        self.task_heads = nn.ModuleList(SeparateHead(num_cls=n) for n in GROUP_SIZES)
        for head in self.task_heads:
            nn.init.constant_(head.heatmap[-1].bias, -2.19)

    def forward(self, x):
        shared = self.shared_conv(x)
        return {f'{key}_{task}': value for task, head in enumerate(self.task_heads)
                for key, value in head(shared).items()}
