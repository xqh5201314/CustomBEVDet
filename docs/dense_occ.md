# 让 Ego OCC 训练标签更密

[单帧格式](ego.md)不变。使用 [occ_ego_dense.py](../configs/occ_ego_dense.py) 时，训练加载器会为每帧找出最近 2 秒内至多 3 帧历史点云，在当前 Ego 网格内补充占用监督。三分类在取样时计算，18 类先离线生成。新增监督只用于训练，验证和测试仍看单帧实测标签。推理端无需增加输入。

## 自采车怎么接

```text
data/my_car_dense/
├── frames.json
├── calib.json
├── cameras/
└── lidar/
    ├── 1000000.bin
    ├── 1500000.bin
    └── boxes/
        ├── 1000000.json
        └── 1500000.json
```

沿用 `calib.json` 中的 `lidar2ego` 和相机标定。以下只展示同一采集段的两条训练记录。正式训练还需提供独立路段的验证帧。

```json
[
  {
    "scene": "drive_01", "split": "train", "timestamp": 1000000,
    "cams": {"front":"cameras/front/1000000.jpg"},
    "lidar": "lidar/1000000.bin", "anns": "lidar/boxes/1000000.json"
  },
  {
    "scene": "drive_01", "split": "train", "timestamp": 1500000,
    "cams": {"front":"cameras/front/1500000.jpg"},
    "lidar": "lidar/1500000.bin", "anns": "lidar/boxes/1500000.json",
    "curr2prev": [[1,0,0,0.8],[0,1,0,0],[0,0,1,0],[0,0,0,1]]
  }
]
```

- `timestamp` 是整数微秒。每段行程使用唯一的 `scene`。同场景按时间排序，第一帧没有历史。同一段数据不能跨训练集和验证集。
- **一个相对位姿就够用**。`curr2prev` 把当前雷达系的点映射到上一帧雷达系。示例中雷达沿 X 前进 0.8 m，上一帧静态点变到当前系要减去 0.8 m。它可以来自里程计或配准。若已知车体系相对变换，先转成 `inv(lidar2ego_prev) @ ego_curr2prev @ lidar2ego_curr`。
- 也可逐帧提供同一局部坐标系中的 `lidar2world`。若只对部分时刻保存图像，直接为参考帧提供 `sweeps` 数组，每个元素给出 `timestamp`、`lidar`、`sweep2lidar` 和可选 `anns`。这里 `sweep2lidar` 把**历史雷达系映射到当前雷达系**。显式列表优先，其次为 `curr2prev`，最后为两帧位姿。缺失的运动信息不会被当成单位矩阵。
- 只想补地面时，保留原始单帧数据即可。没有可用运动信息时会跳过历史融合。没有检测框时三分类只累积历史地面，避免把运动物体当作静态障碍物。

**运动目标补偿**

沿用每帧的障碍物 JSON，只给同一物体补一个跨帧稳定的 `track_id`。下例是其中一帧，下一帧同一物体仍使用 42 并更新其位置和朝向。

```json
[
  {"track_id":42,"category":"car","translation":[10.0,1.5,-0.9],
   "size":[4.5,1.8,1.6],"yaw":0.15,"velocity":[2.5,0.0]}
]
```

中心、长宽高和 yaw 沿用原始雷达系，长度用米，角度用弧度。历史框内的点先变到目标局部坐标，再用当前框恢复到当前雷达系。目标的平移和转弯都会参与补偿。随后统一应用当前 `lidar2ego`。速度字段可省略。只用速度外推难以确定转弯和遮挡后的目标位置。

三分类会屏蔽框内未匹配的历史点，缺少 ID、朝向或类别不匹配时不会把它们搬到当前帧。框外点按静态点处理，所以漏标目标仍可能产生拖影。只有确实没有物体时才写空数组，缺少检测标注时请省略 `anns`。

## 运行现有 mini 示例

已生成 `data/my_car_dense` 时，直接执行下面的检查。所有相对路径以 CustomBEVDet 根目录为准。

```bash
bash run.sh audit-dense --data data/my_car_dense --index 2
bash run.sh check --config configs/occ_ego_dense.py --task occ --data data/my_car_dense --training-preview --no-augment --index 2 --device cpu --work-dir build/dense/three
bash run.sh train --config configs/occ_ego_dense.py --task occ --data data/my_car_dense --epochs 5 --batch-size 1 --workers 0 --work-dir work_dirs/ego_dense
bash run.sh eval --task occ --data data/my_car_dense --checkpoint work_dirs/ego_dense/best.pth --work-dir build/dense/eval
```

首次从 mini 导出时执行下面两行。为保持与旧样例逐帧可比，仍选 40 个图像参考帧，额外只复制 72 个连续的训练历史扫描。只训练三分类时可省略 `--lidarseg-root` 和第二行。只采集原始点云时也可省略 `--boxes`。

```bash
bash run.sh export-ego --source ../VAD/data/nuscenes --data data/my_car_dense --history 3 --boxes --lidarseg-root data/lidarseg_mini
bash run.sh prepare-occ --config configs/occ_ego_dense.py --data data/my_car_dense --no-poisson
```

18 类要求逐点 `point_semantics`。准备好标签后用 `--occ-mode semantic` 检查和训练，另选工作目录。修改标定、点云、位姿或跟踪框后需要重建 18 类标签。已有目标会被保护，仅在确认重建时加 `--overwrite`。

## 融合与质量检查

1. 当前扫描按原来的射线规则生成已观测空闲、地面和障碍物。无论历史或插值结果如何，已测体素始终优先。三分类只补历史命中，不沿运动补偿后的虚拟射线标记空闲。历史类别冲突位置保留未知。
2. 地面补全使用实际回波高度。在 X、Y 和两个对角方向寻找两侧同类地面，每侧最远 1.6 m，至少两个方向独立支持。遇到障碍物或当前框的投影就停止该方向。两侧高度差超过 0.10 m 加水平距离的 12%，或不同方向的估计相差超过 0.12 m，放弃插值。新填的点不再充当支撑点。18 类只补可行驶路面、其他平面和人行道，保留类别边界。
3. 三分类当前、历史和补全面的损失置信度依次为 1、0.5、0.25。用 `--occ-sweeps 0` 或 `--no-occ-fill` 分别关闭历史或地面补全。18 类沿用原有的 `source` 编码，2 代表历史，3 代表重建面，新增 `mask_ground_fill` 标出地面插值。新配置默认关闭泊松重建，需要时在 `prepare-occ` 显式指定 `--mesh-step 0.4`。
4. `build/dense/audit/comparison.png` 展示原始标签、补全标签和新增来源。图中白色同时包含未观测和空闲位置。对应 `example.npz` 的 `reference`、`target`、`weight` 和 `source` 用 ZYX 顺序保存。此三分类样例中来源 0 表示未知、1 当前、2 静态历史、3 跟踪目标、4 地面插值。完整统计见 `dense.json`。
5. 若有逐点语义，`audit-dense` 另做一次留出检查。每个有历史的训练帧移除最近一次扫描，只用更早数据和当前帧补全，再与留出扫描经位姿和轨迹对齐的命中点比较地面和障碍物分类。统计限于重叠体素，使用了同一套标定与跟踪。它不能衡量非重叠区域，也无法替代独立人工真值。

## 本地对照结果

固定 32 个训练帧，关闭增强计数。三分类的地面与障碍物体素从 178,540 增至 286,706，新增静态历史 92,503、跟踪目标 5,310、地面插值 10,353。空闲体素维持 3,759,362。18 类相机可见的非空体素由 116,745 增至 146,088。8 个验证帧未加入任何历史或插值。

留出 24 次历史扫描，静态历史类别一致 13,141 / 14,372，跟踪目标 1,197 / 1,205，地面插值 1,057 / 1,131。跟踪目标也包含静止的有框物体。

三组均训练 5 轮，按验证 mIoU 选取最佳权重，使用相同的 8 帧单帧几何标签评估。

| 三分类实验 | Ground IoU | Obstacle IoU | mIoU |
|---|---:|---:|---:|
| 原单帧基线 | 33.82% | 2.72% | 43.86% |
| 多帧与地面补全 | 29.68% | 1.88% | 42.00% |
| 补全并把障碍物类别权重从 7 提至 20 | 28.40% | 3.33% | 38.54% |

本次标签覆盖率提高，尚未观察到整体模型精度提升。[高障碍物权重配置](../configs/occ_ego_dense_obstacle.py)只用于对照，空闲体素误判为障碍物明显增加。默认训练仍用原始类别权重，原有单帧配置和权重保留。
