# CustomBEVDet

用同步相机图像、相机标定和雷达坐标系下的 JSON 标注训练单帧 3D 检测模型。另一个独立的二值 OCC 模型使用激光点云生成监督信号。两个模型推理时都只需要图像、内外参。

| 任务 | 训练时需要的真值 | 输出与评估 |
|---|---|---|
| BEVDet 适配版 | 类别、中心、长宽高、yaw 和速度，部分字段可缺省 | 3D 框、置信度、速度，nuScenes 风格 mAP、NDS 和五项误差 |
| 二值 OCC | 单帧激光扫描 | 三维占用概率，已观测体素的占用 IoU |
| 三端验收 | 有标注时可同时评估任务精度 | 对比 PyTorch、ONNX Runtime 和 TensorRT C++ 的输入、原始输出与解码结果 |

[自采数据格式](#自采数据格式) · [检测评估](#检测评估) · [二值占用](#二值占用) · [可视化](#逐轮可视化) · [C++ 推理和精度对齐](tools/custom_bev/README.md)

## 快速开始

在 Linux 或 WSL2 中进入仓库根目录。仓库只提供代码、配置、测试和文档。图像、点云、训练权重、可视化结果和 TensorRT 引擎均由使用者在本地准备或生成。

训练环境采用 Python 3.7、PyTorch 1.9.1+cu111、mmcv-full 1.4.0、MMDetection 2.14.0、MMSegmentation 0.14.1 和 [MMDetection3D 0.17.1](https://github.com/open-mmlab/mmdetection3d/tree/v0.17.1)。请按该版本安装匹配的 CUDA 扩展，并对照 [实测依赖清单](requirements-versions.txt) 核对环境。此项目依赖旧版 LiDAR 框约定。离线评分只用 Python、NumPy、pyquaternion 和 nuScenes-devkit 1.1.9 及其依赖。

```bash
# 指定已安装依赖的 Python。默认优先选择 ~/anaconda3/envs/vad/bin/python
export BEV_PYTHON="$(command -v python)"
bash run.sh test --disable-warnings

# 用自己的数据可跳过导出，直接按下文创建 data/my_car
bash run.sh export --source /path/to/nuscenes --data data/mini --per-scene 4
bash run.sh check --data data/mini

# 从随机初始化开始跑通检测训练和验证
bash run.sh train --data data/mini --work-dir work_dirs/mini --epochs 2 --from-scratch --record-val
bash run.sh eval --data data/mini --work-dir work_dirs/mini --checkpoint work_dirs/mini/best.pth
```

示例导出需要已解压的 [nuScenes v1.0-mini](https://www.nuscenes.org/nuscenes)，源目录下应有 `v1.0-mini/`、`samples/` 等目录。导出目标必须为空。按官方 mini_train 与 mini_val 场景划分，每场景取 4 帧时得到 32 帧训练和 8 帧验证。`--per-scene 0` 取全部关键帧。新导出的 JSON 保留源数据提供的物体属性。

默认训练会读取 ImageNet 预训练权重 `~/.cache/torch/hub/checkpoints/resnet50-0676ba61.pth` 并冻结前三级。准备好该文件后可去掉 `--from-scratch`。缓存路径可在 [配置文件](configs/bevdet_r50.py) 修改。显存紧张时可用 `--batch-size 1`，调试数据加载可用 `--workers 0`。优先检查 `work_dirs/mini/projection.jpg` 中的真值投影和速度方向。

## 检测评估

`eval` 自动保存 `eval_predictions.json`、`metrics.json`、`nuscenes_metrics.json` 和 `nuscenes_curves.json`。训练加 `--record-val` 时，每轮保存 `epochs/001.json` 和 `epochs/001.metrics.json` 等文件，摘要写入 `history.json`。已有预测可在 CPU 上重新评分，无需权重、图像解码、点云或全局位姿。

```bash
bash run.sh score --data data/mini --split val \
  --settings work_dirs/mini/settings.json \
  --predictions work_dirs/mini/eval_predictions.json --work-dir work_dirs/score

# 自采数据只在训练网格内评估，按你的类别和坐标范围使用对应训练配置
bash run.sh score --data data/my_car --range-mode grid \
  --settings work_dirs/my_multi/settings.json \
  --predictions work_dirs/my_multi/eval_predictions.json --work-dir work_dirs/score_custom
```

预测文件为 JSON 数组，每条记录的 `scene` 和 `timestamp` 与所选集合的一帧对应。每个物体沿用标注字段，另加 `score`。没有检测框也必须保留该帧，写成 `"objects": []`。重复、缺少或多出的帧均会报错。

```json
[
  {
    "scene": "drive_B",
    "timestamp": 20001,
    "objects": [
      {"category": "car", "translation": [10.2, 1.3, -0.2], "size": [4.2, 1.8, 1.6],
       "yaw": 0.15, "velocity": [2.0, 0.1], "score": 0.91}
    ]
  }
]
```

### 计算方式

[评估实现](custom_bev/detection_metrics.py) 直接调用 [nuScenes-devkit 的匹配和积分函数](https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/eval/detection/algo.py)，以每帧雷达坐标代替全局坐标。预测按类别和置信度降序处理，只在同帧找最近的同类未匹配真值，XY 中心距离必须严格小于阈值。Z 参与范围筛选，中心距离只计算 XY。

| 指标 | 计算口径 |
|---|---|
| mAP | 分别在 0.5、1、2、4 米计算 AP，使用 101 个召回率采样点，扣除最低精确率和召回率 0.1，先按距离再按类平均 |
| mATE | XY 中心距离误差，米 |
| mASE | 中心和朝向对齐后的 1 − 3D IoU，反映尺寸误差 |
| mAOE | 朝向误差，弧度。隔离栏按 π 周期，交通锥跳过 |
| mAVE | 平面速度向量差的模，米/秒。隔离栏与交通锥跳过 |
| mAAE | 属性分类错误率。隔离栏与交通锥跳过 |

五项误差都用 2 米匹配，在有效召回率采样点上求平均，再按适用类别平均。当某类达不到首个有效点 11% 时，开发包将该类适用误差记为 1。该值是评分规则的惩罚值，不能当作匹配框的实测平均误差。

五项均可计算时，`NDS = (5 × mAP + Σ max(0, 1 − 平均误差)) / 10`。若没有属性标注，`mAAE` 和 `NDS` 为 `null`。同时提供 `NDS_custom`，按可用的 K 项计算 `(5 × mAP + Σ 可用项得分) / (5 + K)`。有 yaw 和速度、缺属性时 K 为 4。对比实验需固定可用项、范围和类别，保留 `protocol`、`per_class` 和 `tp_scores` 以便核对。全部没有真值的集合默认返回空分数。

- **属性来源**。真值仅使用标注中的 `attribute_name`。预测优先用显式属性。字段缺失时沿用 [MMDetection3D 的 nuScenes 导出规则](https://github.com/open-mmlab/mmdetection3d/blob/v0.17.1/mmdet3d/datasets/nuscenes_dataset.py)，按类别和 0.2 m/s 速度阈值估计车辆、行人和骑行者状态。自定义类别可直接给出预测和真值属性。属性仅用于评估，检测头没有独立属性分支。
- **范围与类别**。先对预测和真值使用相同的三维网格。默认按雷达原点额外限制车辆 50 米、行人和两轮车 40 米、隔离栏和交通锥 30 米。自定义类仅使用网格。`--range-mode grid` 关闭额外半径限制。默认仅平均存在真值的类别，`--include-empty-classes` 将配置中的空类也计入均值。空类预测仍列在每类统计中。
- **可比性**。这里使用自定义数据划分、雷达原点和本地标注，不执行依赖地图或自行车架的过滤。分数用于本项目内的实验比较，不能作为 nuScenes 榜单成绩。详见 [官方评估说明](https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/eval/detection/README.md)。
- **低分排查**。检测头默认分数阈值 0.1，NMS 后每帧最多 100 框。评估器接受每帧最多 500 框。可用 `eval --score-threshold 0` 重新解码，已被过滤的预测无法通过离线评分恢复。`metrics.json` 另保留旧的网格内同类中心距离 ≤ 2 米的精确率和召回率，方便诊断。

## 自采数据格式

### 文件结构

```text
data/my_car/
├── frames.json
├── calib.json
├── cams/front/10001.jpg
├── cams/front/20001.jpg
├── labels/10001.json
├── labels/20001.json
└── lidar/                 # 只做检测可以省略
    ├── 10001.bin
    └── 20001.bin
```

`frames.json` 中每一项表示已经同步的一组数据。文件路径相对于 `data/my_car`，也接受绝对路径。以下是单相机样例，实车有多路时在 `cams` 中增加对应键，并给每路提供同名标定。每帧相机集合保持一致。

```json
[
  {
    "scene": "drive_A",
    "split": "train",
    "timestamp": 10001,
    "cams": {"front": "cams/front/10001.jpg"},
    "anns": "labels/10001.json",
    "lidar": "lidar/10001.bin"
  },
  {
    "scene": "drive_B",
    "split": "val",
    "timestamp": 20001,
    "cams": {"front": "cams/front/20001.jpg"},
    "anns": "labels/20001.json",
    "lidar": "lidar/20001.bin"
  }
]
```

- `timestamp` 建议用整数微秒。`scene` 用于防止同段行程跨集合，建议按采集行程拆分。
- 省略 `split` 时默认 `train`。只有一个场景也可以先训练，届时只有 `latest.pth`，不会拿训练帧冒充验证集。
- `predict` 可省略 `anns` 和 `lidar`。训练时已核实没有目标的帧写空数组 `[]`。未标注的帧不要当作空帧。
- 只有前视相机时，建议只保留覆盖范围内的标签并缩小检测范围。项目只做三维范围过滤，不会自动裁掉视野外的标注。

### 障碍物 JSON

一个 `labels/10001.json` 对应一帧，直接写数组。示例使用右手系，Z 朝上。

```json
[
  {
    "category": "car",
    "translation": [10.2, 1.3, -0.2],
    "size": [4.2, 1.8, 1.6],
    "yaw": 0.15,
    "velocity": [2.0, 0.1],
    "attribute_name": "vehicle.moving"
  }
]
```

| 字段 | 约定 |
|---|---|
| `translation` | 雷达系几何中心 `[x,y,z]`，单位 m。若原始标注为底面中心，先做 `z += h / 2` |
| `size` | `[长,宽,高]`，单位 m，长度沿物体局部 +X |
| `yaw` | 从雷达 +X 朝 +Y 逆时针为正，弧度，沿车头方向。角度制先乘 π/180 |
| `velocity` | 雷达系 `[vx,vy]`，单位 m/s。样例为地面绝对速度在雷达轴上的分量 |
| `category` | 多类时必须属于 `--classes` 列表。`--single-class` 将所有框合并为 `obstacle`，可以不写类别 |
| `attribute_name` | 可选的真实状态属性，如 `vehicle.moving`。没有则省略或写 `null` |

若标注只有中心、尺寸和速度，可以直接用下面的格式配合 `--single-class` 训练。

```json
[
  {"translation": [10.2, 1.3, -0.2], "size": [4.2, 1.8, 1.6], "velocity": [2.0, 0.1]}
]
```

`yaw`、`velocity` 都可缺省或写 `null`。损失只忽略对应字段。整个训练集都没有该字段时推理输出 `null`，预览用中心点表示未知朝向。真实静止目标填 `[0,0]`。速度方向无法确定静止车、倒车或侧滑时的车头方向。从单帧图像学习速度也有歧义，需要可靠速度时应引入连续帧和自车运动补偿。相对速度与绝对速度不要混用，雷达径向多普勒速度也不能直接当成二维速度。

坐标轴可用自车前向为 X、左向为 Y，也可保留原始雷达水平轴。核心要求是中心、朝向、速度、点云和外参全部使用同一个右手坐标系。若雷达明显倾斜，需要先统一到重力对齐的参考系。若各传感器异步，固定外参不能消除自车运动误差。

### 标定 JSON

静态标定写在数据根目录 `calib.json`。下例假设雷达 X 向前、Y 向左、Z 向上，相机光学坐标 x 向右、y 向下、z 向前。矩阵仅解释字段，请换成实车参数。

```json
{
  "front": {
    "camera_intrinsic": [[1200,0,960],[0,1200,540],[0,0,1]],
    "cam2lidar": [[0,0,1,1.5],[-1,0,0,0],[0,-1,0,-0.4],[0,0,0,1]]
  }
}
```

1. `cam2lidar` 左乘相机系齐次列向量得到雷达系坐标。若手头只有反向矩阵，键名直接用 `lidar2cam`，程序会求逆。不要同时写两个。
2. 也可用车体系作中间坐标系。相机和 `LIDAR_TOP` 均提供到车体系的 `rotation` 与 `translation`，四元数顺序为 `[w,x,y,z]`，自动计算 `inv(T_ego_lidar) @ T_ego_camera`。
3. 每帧标定不同时，在 `frames.json` 的对应记录加 `"calib": "calib/10001.json"`，优先读取那份文件。
4. 输入已去畸变的针孔图像，使用与原图匹配的 3×3 内参。项目按输入大小缩放图像并同步更新内参。原始鱼眼图像需要先完成重投影。训练前检查 `projection.jpg` 中近车、远车、路边目标是否都贴合，尤其注意左右翻转、米和毫米、框中心高度及时间同步。

### 训练命令

```bash
# 只有“障碍物”一个类别
bash run.sh check --data data/my_car --single-class --work-dir work_dirs/my_car --index 0
bash run.sh train --data data/my_car --single-class --work-dir work_dirs/my_car --epochs 12
bash run.sh eval --data data/my_car --work-dir work_dirs/my_car --checkpoint work_dirs/my_car/best.pth

# 多类时直接给出类别列表。顺序会写入权重
bash run.sh train --data data/my_car --classes car pedestrian truck --work-dir work_dirs/my_multi --epochs 12

bash run.sh eval --data data/my_car --work-dir work_dirs/my_multi --checkpoint work_dirs/my_multi/best.pth

# 断点恢复到累计 24 轮
bash run.sh train --data data/my_car --resume work_dirs/my_car/latest.pth --work-dir work_dirs/my_car --epochs 24

# 可将 data/new_drive 替换为没有框标注的新行程
bash run.sh predict --data data/new_drive --checkpoint work_dirs/my_car/latest.pth --work-dir work_dirs/new_drive
```

选用实际需要的命令。无验证集时跳过 `eval`。`best.pth` 按验证损失选取，`latest.pth` 还含优化器状态。推理与验证从权重中读取配置、相机名与类别顺序。不传 `--checkpoint` 默认读取所选工作目录的 `latest.pth`。推理输出 `predict_predictions.json` 保持与输入相同的雷达系、尺寸顺序和几何中心定义。每组实验用不同的 `--work-dir`，相同目录再次训练会更新其中的输出。

## 二值占用

```bash
bash run.sh check --task occ
bash run.sh train --task occ --epochs 4
bash run.sh eval --task occ --checkpoint work_dirs/occ/best.pth

# 自采 XYZI，每点 4 个 float32
bash run.sh train --task occ --data data/my_car --lidar-dim 4 --work-dir work_dirs/my_occ --epochs 4
bash run.sh eval --task occ --data data/my_car --lidar-dim 4 --work-dir work_dirs/my_occ --checkpoint work_dirs/my_occ/best.pth
bash run.sh predict --task occ --data data/new_drive --checkpoint work_dirs/my_occ/latest.pth --work-dir work_dirs/new_occ
```

- 监督来自真实激光回波。`.bin` 为小端 float32，前三列 XYZ，nuScenes 每点 5 列。`.npy` 支持 N×D。`.pcd` 支持 ASCII 和未压缩 binary，按 x、y、z 字段取值。毫米波雷达的稀疏检测点不满足这里的激光射线假设。
- 以雷达原点为射线起点，忽略 1 m 内回波，沿射线按最小体素边长的一半采样。命中格为 1，沿途采样格为 0，其余为 255 并忽略。命中格优先。道路、墙、树木等表面也算占用。这里没有语义类别、相机可见性掩码、多帧融合或动态目标补偿，不能对照 [Occ3D 语义基准](https://github.com/Tsinghua-MARS-Lab/Occ3D) 解释结果。
- 模型把高度分成 16 层，输出 `[Z,Y,X] = [16,128,128]`。每个体素为 0.8×0.8×0.5 m。`eval_voxels/` 和 `predict_voxels/` 保存按所选集合顺序编号的 npz，包含 `probability`、`timestamp`、`lower_xyz`、`step_xyz`。第 `[k,j,i]` 格中心为 `lower_xyz + ([i,j,k] + 0.5) * step_xyz`。
- 评估阈值为 0.5，可用 `--score-threshold` 修改。IoU 按三维格计算。`eval.png`将已观测格沿 Z 压平，绿色是点云监督，橙色是相机预测，蓝灰为空闲，暗色为未观测。预测文件保留全部格。

## 逐轮可视化

使用相同的数据、验证帧顺序与空间范围，分别训练检测和占用模型。下面的训练命令默认使用预训练骨干。运行完可在浏览器打开 `work_dirs/study/index.html`，查看每一轮的验证帧、检测框和占用切片。目录还包含 `training.png` 和 `summary.json`。

```bash
out=work_dirs/study
bash run.sh train --record-val --epochs 20 --work-dir "$out/det"
bash run.sh train --task occ --record-val --epochs 12 --work-dir "$out/occ"
bash run.sh eval --work-dir "$out/det" --checkpoint "$out/det/best.pth"
bash run.sh eval --task occ --work-dir "$out/occ" --checkpoint "$out/occ/best.pth"
bash run.sh report --root "$out"
```

如果已经保存逐轮预测，可用 `bash run.sh report --root work_dirs/study --data data/mini --rescore --output work_dirs/review` 复算各轮检测分数，不改动训练记录。打开 `work_dirs/review/index.html`，拖动轮次可查看该轮全验证集的 mAP 和 NDS 或 NDS_custom。逐轮明细在 `epoch_metrics.json` 中。复算时需保持原验证帧及标注一致。

## C++ 推理与三端验收

使用上一步的模型执行 `bash tools/custom_bev/run.sh all`。完整依赖、引擎目录和验收阈值见 [部署说明](tools/custom_bev/README.md)。只训练了检测模型时可以设 `TASK=det`。项目内包含所需的池化插件源码，可单独构建。

### 40 帧样例实测

在 RTX 3070 Laptop 上用相同的 8 帧验证数据做 FP32 对齐，检测取第 8 轮、OCC 取第 9 轮的最低验证损失权重。以下分数均使用 0 到 1 的尺度。

| 结果 | PyTorch | ONNX Runtime | TensorRT C++ |
|---|---:|---:|---:|
| mAP，7 个有真值的类 | 0.000011598 | 0.000011598 | 0.000011598 |
| NDS，含属性 | 0.000005799 | 0.000005799 | 0.000005799 |
| 已观测体素占用 IoU | 0.193327 | 0.193327 | 0.193327 |

三端原始张量最大绝对差约 7.63×10⁻⁶，二值占用结果逐体素一致。检测网格内有 326 个真值，按类别半径过滤后有 311 个。模型输出 800 个框，2 米内只命中 10 名行人和 1 辆车。固定全部十类计分时 mAP 为 0.000008119、NDS 为 0.000004059，已在同一批过滤后的框上用官方 `DetectionEval` 交叉核对。样例仅验证流程，两个验证场景不足以判断实际泛化能力。改变训练数据、随机种子、软件或硬件环境都会影响复现结果。

## 示例数据转换与模型实现

默认样例按官方 mini_train 的 8 个场景和 mini_val 的 2 个场景拆分，每场景均匀取 4 帧。复制 240 张原图和 40 个激光扫描。按 [nuScenes 数据定义](https://github.com/nutonomy/nuscenes-devkit/blob/master/docs/schema_nuscenes.md)，原始框为全局系、尺寸顺序为宽长高。转换脚本选取 10 个检测类别并去掉激光和雷达均无点的框，得到 1,405 个框。检测范围内有 933 个训练框和 326 个验证框。生成样例时使用 devkit 的相邻标注估计速度。直接用自采数据时不依赖这些关系。

导出过程用相机采集时的位姿和激光关键帧位姿计算 `T_lidar_cam = inv(T_world_lidar) @ T_world_cam`。中心应用完整变换，速度只旋转。朝向取物体长轴在雷达 XY 平面的投影。生成的目录可单独搬移，训练不再读取源数据。样例及其衍生数据请遵循源数据附带的 使用条款。

[上游 BEVDet-R50 配置](https://github.com/HuangJunJie2017/BEVDet/blob/dev3.0/configs/bevdet/bevdet-r50.py) 对应另一套 MMDetection3D 依赖。这里注册了 `CustomBEVDet`，使用 ResNet-50、FPN、Lift-Splat、残差 BEV 编码器和原生 CenterHead。视角变换通过可微的 PyTorch `index_add_` 汇聚，使用较窄的通道和 circle NMS。权重不能直接加载到上游 BEVDet 或 TRT_FlashOcc。OCC 复用同一编码结构并独立训练高度通道预测头。

| 要修改的内容 | 位置 |
|---|---|
| 类别、输入分辨率、检测范围、深度、网格、学习率 | [configs/bevdet_r50.py](configs/bevdet_r50.py) |
| 自采字段、标定、框转换 | [geometry.py](custom_bev/geometry.py) 和 [dataset.py](custom_bev/dataset.py) |
| 模型注册、池化、损失、CenterHead 编解码设置 | [model.py](custom_bev/model.py) |
| 训练与验证、保存和恢复 | [train.py](custom_bev/train.py) |
| 数据抽取和传感器对齐 | [export_mini.py](custom_bev/export_mini.py) |
| 检测评估与离线复算 | [detection_metrics.py](custom_bev/detection_metrics.py) |
| C++ 推理、ONNX 导出和三端验收 | [tools/custom_bev](tools/custom_bev/README.md) |
| 激光射线和二值 OCC 评估 | [occupancy.py](custom_bev/occupancy.py) |

`pc_range` 顺序为 `[xmin,ymin,zmin,xmax,ymax,zmax]`，中心坐标按左闭右开过滤。默认 XY 均为 ±51.2 m，Z 为 [-5,3) m。修改范围时保持 X/Y 网格数量各自为 8 的倍数且至少 16，图像高宽为 32 的倍数，同时检查深度覆盖范围。仅前视、X 向前的场景可先尝试 `[0,-25.6,-5,51.2,25.6,3]`，仍须按真实视场校验。

特别注意旧版 [MMDetection3D LiDAR 框约定](https://github.com/open-mmlab/mmdetection3d/blob/v0.17.1/mmdet3d/core/bbox/structures/lidar_box3d.py)。项目对外一律长宽高、几何中心、+X 起逆时针为正。只在框接口处交换长宽并做 `yaw_old = wrap(-yaw - π/2)`，用 `origin=(0.5,0.5,0.5)` 转为底面中心。预测通过 `gravity_center` 和反向变换还原。不要在自采 JSON 中再做一遍。测试使用真实框的八角点验证了该转换。
