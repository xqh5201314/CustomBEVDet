# 自采 OCC 数据接入与地面裁剪检查

地面位置检查通过后，可沿用本目录结构接入[连续帧融合与地面补全](dense_occ.md)。

单帧三分类训练只需同步图像、原始点云和标定。固定安装的车辆只标定一次。训练时激光雷达提供监督，推理时只读图像和标定。已有自采数据可直接从第 1 节开始，不需要安装或整理 nuScenes 数据表。若使用已经生成好的 mini 示例，直接运行第 2 节。

## 1. 自己采集的文件

```text
data/my_car/
├── frames.json
├── calib.json
├── cameras/
│   └── front/
│       ├── 1000000.jpg
│       └── 2000000.jpg
└── lidar/
    ├── 1000000.bin
    └── 2000000.bin
```

`frames.json` 中一条记录对应一次雷达采集。下例分别展示训练和验证格式，实际训练应使用更多独立路段。

```json
[
  {"timestamp":1000000,"split":"train","cams":{"front":"cameras/front/1000000.jpg"},"lidar":"lidar/1000000.bin"},
  {"timestamp":2000000,"split":"val","cams":{"front":"cameras/front/2000000.jpg"},"lidar":"lidar/2000000.bin"}
]
```

- 时间戳用整数微秒。路径相对数据根目录。建议按采集路段分组划分训练和验证，避免相邻帧泄漏。可选字段 `scene` 标识一次连续采集。
- 增加相机只需在 `cams` 和标定里添加同名键，每帧保持相机集合一致。图像已去畸变，内参对应当前图像分辨率。单帧基线可使用单相机，预训练 FlashOCC 系列需要[指定的六路相机](../custom_bev/family/README.md)。
- 点云保存原始雷达系米制 XYZ。支持 `.npy` 的 N×D 数组、带 XYZ 的 `.pcd`，以及小端 float32 的 `.bin`。本配置的二进制默认 XYZI 四列，只有 XYZ 时在地面检查、数据检查和训练命令中加 `--lidar-dim 3`。
- 无需全局位姿、框、逐点语义或逐体素标注。默认用激光几何自动估计三分类标签。可选 `point_labels` 指向按原始点顺序排列的 uint8 NPY，1 是地面，2 是障碍物，255 忽略。射线穿过的体素为 0 空闲，未观测体素为 255。不会把遮挡后方当成空闲。

**固定标定的 `calib.json` 示例**

```json
{
  "lidar2ego": [[1,0,0,1.2],[0,1,0,0],[0,0,1,1.8],[0,0,0,1]],
  "front": {
    "camera_intrinsic": [[1200,0,960],[0,1200,540],[0,0,1]],
    "cam2lidar": [[0,0,1,0.4],[-1,0,0,0],[0,-1,0,-0.35],[0,0,0,1]]
  }
}
```

这里假设雷达位于车体原点前方 1.2 m、高 1.8 m，雷达轴与车体轴平行。示意值请换成实测标定。Ego 建议取后轴中点的地面投影，X 前、Y 左、Z 上。相机光学坐标 x 右、y 下、z 前。平地上车体原点附近的地面高度应接近 0 m。

矩阵左乘齐次列向量，`lidar2ego` 从雷达到车体。每路相机任选 `cam2lidar`、`lidar2cam` 或直接给 `cam2ego`。后者是相机到参考时刻车体的矩阵，程序不会重复变换。雷达点和标注保持原始雷达系，不要提前加安装高度。

## 2. 先查几何，再训练

从 CustomBEVDet 根目录运行。示例的 5 轮为小数据验证。

```bash
bash run.sh audit-ego --data data/my_car --work-dir build/ego/raw
bash run.sh check --task occ --config configs/occ_ego.py --data data/my_car --device cpu --work-dir build/ego/check
bash run.sh train --task occ --config configs/occ_ego.py --data data/my_car --epochs 5 --batch-size 1 --workers 0 --work-dir work_dirs/ego_three
bash run.sh eval --task occ --data data/my_car --checkpoint work_dirs/ego_three/best.pth --work-dir build/ego/three
```

- 先看 `build/ego/raw/ground.png` 和 `ground.json`。检查相同点在雷达系、车体系下落入 Z 范围的比例。没有逐点语义时用拟合地面，报告标明 `estimated_ground`。道路坡度、安装角度和标定质量都会影响结果。若没有验证帧，用 `--split all` 做检查。
- `build/ego/check/occ_target.png` 是自动标签，`build/ego/three/eval.png` 对比标签与图像预测。三分类几何标签属于弱监督，模型分数与几何保留率分开看。
- [配置](../configs/occ_ego.py) 的物理范围为 X、Y 各 [−40,40) m，Z 为 [−1,5.4) m，分辨率 0.4 m。网格 XYZ 为 200×200×16，保存的 OCC 数组轴顺序为 ZYX，体素中心为 `lower_xyz + ([ix,iy,iz]+0.5)*step_xyz`。

## 3. 用本地 mini 重建示例

只在首次转换时读取原始库。输出目录必须为空，已有示例无需重复导出。默认按 mini 官方场景切分，每个场景取 4 帧，共 32 帧训练、8 帧验证。`--per-scene 0` 导出全部关键帧。

```bash
bash run.sh export-ego --source ../VAD/data/nuscenes --data data/my_car
```

导出的 `lidar/*.npy` 为 XYZI，`frames.json` 只有场景、切分、时间戳、相机与点云路径。mini 涉及不同安装标定，六路相机与雷达也存在采样时差。转换时已将每路相机补偿到雷达帧时刻，`calib.json` 用 `by_timestamp` 按微秒时间戳直接存矩阵。固定且同步的自采车使用第 1 节的平铺标定即可。异步采集需自行同步或补偿运动，训练程序不会根据文件名猜测时间偏移。

**可选的 18 类与检测验证**

只有逐点语义才能按以下流程生成 18 类标签。另建目录，保持基础样例独立。这里采用单帧实测点，关掉历史和泊松重建，便于检查坐标。

```bash
bash run.sh export-ego --source ../VAD/data/nuscenes --data data/my_car_occ18 --lidarseg-root data/lidarseg_mini --boxes --poses
bash run.sh prepare-occ --config configs/occ_ego.py --data data/my_car_occ18 --history 0 --no-poisson
bash run.sh check --task occ --config configs/occ_ego.py --occ-mode semantic --data data/my_car_occ18 --device cpu --work-dir build/ego/occ18
bash run.sh check --task det --config configs/occ_ego.py --data data/my_car_occ18 --device cpu --work-dir build/ego/det
bash run.sh audit-ego --data data/my_car_occ18 --reference data/mini_occ18 --work-dir build/ego/audit
bash run.sh family eval m0 --data data/my_car_occ18 --engine sdk --work-dir build/ego/m0
```

`--reference` 可省略。它需要同一批场景、时间戳的旧版雷达系 18 类数据，用于复核旧体素和相机投影。最后一行使用本地 M0 权重与 SDK 引擎，省略 `--engine sdk` 可仅执行 PyTorch。

| mini 验证集 8 帧，固定 Z 窗口与共有 XY 范围 | 直接使用雷达坐标 | 变换到 Ego |
|---|---:|---:|
| 可行驶路面点的高度中位数 | −1.826 m | −0.005 m |
| 可行驶路面点落入高度范围 | 787 / 82,785 | 82,783 / 82,785 |
| 原有相机可见路面体素中心落入高度范围 | 337 / 3,953 | 3,952 / 3,953 |

第一组统计使用 lidarseg 的 `driveable_surface`，忽略距传感器不足 1 m 的点。第二组固定原有标签的体素中心，单独测算高度裁剪。两者分母不同，都不代表模型 IoU。相机复核比较相机深度大于 1 m 的点在两条变换链中的像素坐标，只检验数值一致性，实车仍需看投影图。

## 4. 坐标约定与旧数据

- 以参考雷达时间的车体为 OCC 网格。雷达点用 `lidar2ego @ point`，相机用 `lidar2ego @ cam2lidar`。射线从变换后的雷达原点起算。地面拟合先按车体方向旋转，保持传感器相对高度。图像深度取相机 Z，BEV 增强在坐标统一之后应用。
- 检测框的 `anns` 仍采用[原有 JSON](../README.md#障碍物-json)。中心做刚体变换，航向和速度只旋转。直立框的 yaw 和 vx、vy 取旋转后的水平投影，不能表达完整的俯仰、横滚和垂直速度。检测预测与评分都在当前网格系。
- 18 类 `point_semantics` 为映射到项目类别的逐点 uint8，0 到 16 为语义命中，255 忽略。预生成 NPZ 中 17 表示空闲。修改标定后要重建标签。导出器可用 `--boxes` 附加检测标注，`--poses` 附加雷达位姿。多帧融合需要运动信息，跨帧累积运动物体还需稳定的跟踪 ID。单帧路径均无需这些字段。
- 旧标定缺少 `lidar2ego` 时保持雷达系，旧数据继续使用原配置。Ego 专用配置要求提供此矩阵。旧版雷达系标签与新坐标系不能混用。训练产生的 checkpoint 和本项目导出的模型描述记录 `coordinate_frame`。历史模型输入名 `cam2lidar` 保留，Ego 模式下其值为相机到网格的矩阵。
