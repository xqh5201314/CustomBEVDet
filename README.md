# CustomBEVDet

**[单目与多相机统一训练](docs/camera_views.md)**　同一份数据按名称选择相机。运行 `bash run.sh train-views` 训练单目和六相机的 BEV 检测与三分类 OCC，再用 `bash run.sh compare-views` 核对真值、重算指标并逐帧查看预测。

**[Sparse4D 训练与导出](docs/sparse4d.md)**　支持 v1 R101 H1/H4、v2 R50 和 v3 R50。复用简化 BEV 数据与检测评分，v2、v3 输出跟踪 ID。运行 `bash run.sh sparse4d report` 生成逐帧对照。

**[全量 mini 训练与逐帧对照](docs/mini_full.md)**　404 个连续关键帧，323 帧训练、81 帧验证。使用 `bash run.sh compare-occ` 重评单帧和多帧两种监督方式，生成中文离线对照报告。

**[连续帧累积、运动目标补偿与地面补全](docs/dense_occ.md)**　使用 `configs/occ_ego_dense.py` 提高三分类和 18 类 OCC 训练标签密度。用 `bash run.sh audit-dense --data data/my_car_dense --index 2` 查看三分类补全来源和留出检查结果。

**[自采 OCC 快速开始 · 方案 A](docs/ego.md)**　单帧三分类只需 `frames.json`、`calib.json`、`cameras/` 和 `lidar/`。在标定中给出 `lidar2ego`，相机、雷达、检测框和 OCC 网格统一到车体系，无需全局位姿。用 `bash run.sh audit-ego --data data/my_car` 检查地面裁剪。

本项目用同步相机图像、标定和雷达坐标系下的 JSON 标注训练 BEV 检测与 OCC。原有单帧模型支持检测、二值、三分类和 18 类语义占用。

**[六相机模型的训练、量化与 TensorRT 对齐](custom_bev/family/README.md)** 通过 `bash run.sh family list` 查看。已接入 BEVDet、BEVDet4D、FlashOCC M0 至 M3、Panoptic Tiny、联合检测和 OCC，以及多任务、长时序和三维体素配置。时序模型还需要相对位姿或连续帧的雷达到世界变换。

| 任务 | 训练时需要的真值 | 输出与评估 |
|---|---|---|
| BEVDet 适配版 | 类别、中心、长宽高、yaw 和速度，部分字段可缺省 | 3D 框、置信度、速度，nuScenes 风格 mAP、NDS 和五项误差 |
| 二值 OCC | 当前激光扫描，可选带相对位姿的历史扫描 | 三维占用概率，已观测体素的占用 IoU |
| 三分类 OCC | 激光扫描，可选逐点标签和历史扫描 | 三类概率、各类 IoU、mIoU、去空闲 mIoU、合并占用 IoU |
| [18 类语义 OCC](#18-类语义占用) | 逐点语义，可选位姿和带跟踪 ID 的框 | 相机可见区域的 17 类占用语义 mIoU、空闲 IoU、合并占用 IoU |
| 三端验收 | 有标注时可同时评估任务精度 | 对比 PyTorch、ONNX Runtime 和 TensorRT C++ 的输入、原始输出与解码结果 |
| [量化和敏感层分析](tools/custom_bev/quantization/README.md) | INT8 使用训练图片和标定校准，验证标签可选 | FP32、FP16、Entropy2、MinMax、ModelOpt 显式 Q/DQ，逐层扰动、任务精度和延迟 |

[自采数据格式](#自采数据格式) · [训练策略与断点恢复](#训练策略与断点恢复) · [增强与深度监督](#增强与深度监督) · [检测评估](#检测评估) · [三分类占用](#三分类占用) · [二值占用](#二值占用) · [可视化](#逐轮可视化) · [C++ 推理和精度对齐](tools/custom_bev/README.md)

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

## 量化与部署交付

本仓库负责训练、ONNX 导出、量化、TensorRT 引擎构建和一致性验证。C++ 程序用于对照预处理、网络输出和解码结果。另一个推理工程独立维护，高性能推理接入时请先核对输入输出协议。

在仓库根目录执行以下命令，每个新实验指定一个空的输出目录。原来的 `bash tools/custom_bev/run.sh all` 仍是严格 FP32 验收入口。

```bash
bash run.sh quantize --task occ --data data/mini_occ18 --study work_dirs/occ18 \
  --weights best_miou.pth --out build/my_quant_occ18
bash run.sh quantize --task det --data data/mini_attr --study work_dirs/study \
  --weights best.pth --out build/my_quant_det
bash run.sh package --out build/my_quant_occ18 --mode fp16 --diagnostic
```

打开输出目录中的 `index.html`，查看每种精度的 P50、P95、原始张量误差、预测一致率、各类 IoU 或检测 mAP、NDS。详细结果保存在 `comparison.json`。低精度默认报告差异，对齐检查可传 `--max-drop` 和 `--min-agreement`。详见[中文量化指南](tools/custom_bev/quantization/README.md)。

在已有量化实验上重新跑带标注的全验证集，并抽帧逐层检查数值。下面的命令使用本机已有的实验目录，复现新实验时将 `--out` 换成对应路径。

```bash
bash run.sh audit-layers --out build/quant_occ18 --study work_dirs/occ18 --data data/mini_occ18
bash run.sh audit-layers --out build/quant_det --study work_dirs/study --data data/mini_attr
```

打开各实验下的 `layer_audit/index.html` 查看 GT 评分、逐层误差和诊断引擎对最终输出的影响。默认抽取首尾两帧，`--frames 0` 可对所有验证帧逐层检查。详见[精度检查说明](tools/custom_bev/quantization/README.md#从-gt-到逐层数值的检查)。

### 自动搜索 INT8 和 FP16 混合精度

完成上述审计后，可按逐层误差和敏感度排名，自动回退部分卷积到 FP16。每个方案重新构建发布引擎，在完整验证集对 GT 评分，复测达标方案并选出延迟最低的候选。追加 `--diagnostic` 可导出诊断包。

```bash
bash run.sh search-mixed --out build/quant_det --study work_dirs/study \
  --data data/mini_attr --steps 0 4 16 40 --min-agreement 0.90
bash run.sh search-mixed --out build/quant_occ18 --study work_dirs/occ18 \
  --data data/mini_occ18 --steps 0 4 16 40 --min-agreement 0.97
```

结果见实验目录下的 `mixed_search/index.html`。已有结果请用 `--output` 指定新目录。可选 `--plan-only` 预览策略。详见[搜索流程、门限和交付物](tools/custom_bev/quantization/README.md#自动混合精度搜索)。

### 最终候选的逐层复核

```bash
bash run.sh audit-layers --out build/quant_det --winner build/quant_det/mixed_search \
  --study work_dirs/study --data data/mini_attr --frames 0
```

先核对选出的引擎和原始计时，再以原引擎重跑 GT 和输出对齐。在 `mixed_search/layer_audit/index.html` 区分原始输出、独立诊断图的中间特征以及开启观测前后的输出偏差。详见[最终候选复核说明](tools/custom_bev/quantization/layer_winner.md)。

### 模型发布验收

`quantize` 和 `search-mixed` 负责验证与选型。交付前用 `verify-release` 对冻结的引擎重新跑 PTH、ONNX、TensorRT 和 GT。正式包要求独立 test、明确的任务精度下限、输出一致性、解码误差和延迟全部通过。打包会重新检查模型、数据、门限和实测结果的摘要。

```bash
# nuScenes mini 只做 val 诊断，输出带 -diagnostic 后缀的 review 包
bash run.sh verify-release --out build/quant_det/mixed_search \
  --study work_dirs/study --data data/mini_attr \
  --policy configs/release_det.example.json --output build/check_det --diagnostic
```

在 `build/check_det/performance.md` 查看预处理、几何索引、传输、执行、后处理以及从读图到预测的 P50、P95、P99。逐帧样本保存在 `<精度>/<任务>/cpp/profile.csv`。

正式验收使用包含独立 test 的数据，明确填写业务门限并去掉 `--diagnostic`。详见[从候选到发布](tools/custom_bev/quantization/README.md#从候选到发布)。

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

[评估实现](custom_bev/detection_metrics.py) 直接调用 [nuScenes-devkit 的匹配和积分函数](https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/eval/detection/algo.py)，使用每帧的网格坐标（Ego 或雷达系）进行匹配。预测按类别和置信度降序处理，只在同帧找最近的同类未匹配真值，XY 中心距离必须严格小于阈值。Z 参与范围筛选，中心距离只计算 XY。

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

新采集的车体坐标系 OCC 数据请先看[最小四项目录与地面检查](docs/ego.md)。下文展示带检测框的格式，并保留旧数据的雷达系示例。路径由 JSON 指定，图片目录名可以是 `cameras` 或 `cams`。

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

选用实际需要的命令。无验证集时跳过 `eval`。`best.pth` 按任务指标选取，`latest.pth` 还含续训状态。推理与验证从权重中读取配置、相机名与类别顺序。不传 `--checkpoint` 默认读取所选工作目录的 `latest.pth`。推理输出 `predict_predictions.json` 保持与输入相同的雷达系、尺寸顺序和几何中心定义。每组实验用不同的 `--work-dir`，相同目录再次训练会更新其中的输出。

## 训练策略与断点恢复

新实验只要有验证集，每轮都计算验证损失和任务指标。`--record-val` 额外保存逐帧预测，供 `report` 回放。没有验证集时只保存 `latest.pth` 和训练历史，不能按验证指标选模。

| 任务 | 默认 `best.pth` | 可选 `--best-metric` |
|---|---|---|
| 检测 | mAP 最高 | `mAP`、`NDS`、`NDS_custom`、`loss` |
| 二值 OCC | 占用 IoU 最高 | `occupied_iou`、`loss` |
| 三分类 OCC | 三类 mIoU 最高 | `miou`、`obstacle_iou`、`occupied_iou`、`loss` |
| 18 类语义 OCC | 排除空闲的语义 mIoU 最高 | `miou`、`occupied_iou`、`loss` |

`--best-metric auto` 使用表中默认值。分数相同取较晚轮次。另存 `best_loss.pth` 和每个可计算指标的最佳权重，如 `best_map.pth`、`best_nds_custom.pth` 或 `best_miou.pth`。在 `selection.json` 查看轮次、分数和权重路径。指定 `NDS` 时若标注不支持该指标，训练报错并提示检查 GT。缺少属性的自采数据可选 `NDS_custom`。

### 先检查小样本，再跑正式训练

```bash
# 固定最前面的 3 个训练样本，关闭图像增强、GridMask 和 BEV 增强
bash run.sh train --data data/mini_attr --work-dir work_dirs/check_3/det \
  --overfit-frames 3 --epochs 20 --batch-size 1 --workers 0 --record-val

# CUDA 上用梯度累积和混合精度。总计划 12 轮，在第 4 轮末暂停
bash run.sh train --data data/mini_attr --work-dir work_dirs/experiment/det \
  --epochs 12 --stop-after 4 --batch-size 1 --accum-steps 4 --amp \
  --lr 0.0002 --lr-schedule cosine --warmup-steps 8 --min-lr-ratio 0.01 \
  --best-metric mAP --tensorboard --record-val
bash run.sh train --resume work_dirs/experiment/det/latest.pth

# 使用相同策略训练语义 OCC，要求已有 prepare-occ 标签
bash run.sh train --task occ --occ-mode semantic --data data/mini_occ18 \
  --work-dir work_dirs/experiment/occ --epochs 12 --batch-size 1 --accum-steps 4 \
  --lr-schedule cosine --warmup-steps 8 --amp --tensorboard --record-val
bash run.sh report --root work_dirs/experiment --data data/mini_occ18 --occ-only
```

- 小样本模式在每轮更新后重新推理这几个训练样本，`history.json` 的 `overfit` 记录训练子集指标。另看 `train.loss` 是否下降。验证集保持原样，选模只读 `val.loss` 和 `metrics`。即使训练子集表现很好，仍要在独立场景评价泛化。
- 默认固定学习率、无预热、每批更新一次、FP32。预热和余弦调度按实际优化器更新计步。累积窗口按真实样本数加权，末尾不足一个窗口也会更新。AMP 先取消梯度缩放再裁剪，溢出时跳过更新并记录次数。累积不会合并各微批次的 BatchNorm 统计。
- 续训使用 `latest.pth`，恢复优化器、更新步数、AMP 缩放器及 Python、NumPy、PyTorch 和 CUDA 随机状态。恢复点位于轮次边界。固定学习率可扩展总轮数，余弦计划必须保留原来的总轮数。若中途暂停，用 `--stop-after` 指定停止轮次。设备、库版本或非确定性 CUDA 算子仍可能带来数值差异。
- 续训会校验任务、相机与类别顺序、增强、批大小、worker 数、种子及数据文件摘要。移动原数据后可指定新的 `--data`。请保留同目录的各项最佳权重和 `epochs/`，单独复制最新权重无法恢复早期最佳参数或逐帧快照。旧实验继续按最低损失选模，缺少随机状态或数据摘要时会警告。
- 可选的 `--tensorboard` 依赖训练环境中的 TensorBoard。查看 `train`、`val`、`metrics`、`optimization` 和小样本模式的 `overfit` 曲线。在原有 vad 环境可运行下列命令。

```bash
PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
  ~/anaconda3/envs/vad/bin/tensorboard --logdir work_dirs/experiment
```

## 增强与深度监督

新训练默认开启图像增强、BEV 增强和稀疏深度监督。两个模型都只用单帧图像和标定做前向推理。训练时，激光点云提供深度目标，OCC 还用它生成三维标签。**单帧训练无需全局位姿**。验证、评估、推理和普通 `check` 都关闭随机增强、深度辅助损失、历史融合和补洞。旧权重沿用保存的配置，新增选项缺省时保持关闭。

### 按任务选择增强

[BEVDet 第 3.2 节和表 4](https://arxiv.org/pdf/2112.11790v3)说明图像变换与 BEV 变换作用在不同空间。图像翻转同步更新投影矩阵后，三维目标仍在原位置。要改变 BEV 中的布局，还须同步变换视角转换的落格坐标和训练目标。

新训练根据 [aug_defaults 与 aug_profiles](configs/bevdet_r50.py) 选方案，检测默认 `bevdet`，各类占用都默认 `flashocc`。这些名字只选择训练增强，模型结构和推理预处理保持不变。下表具体参数来自各论文的作者代码。

| `--aug-profile` | 图像空间 | BEV 空间 |
|---|---|---|
| [bevdet](https://github.com/HuangJunJie2017/BEVDet/blob/dev3.0/configs/bevdet/bevdet-r50.py) | 按目标宽度缩放至 0.864～1.25 倍，底部对齐，随机横裁，水平翻转概率 0.5，旋转 ±5.4° | 旋转 ±22.5°，等比缩放 0.95～1.05，X、Y 各自以 0.5 概率反向 |
| [bevdepth](https://github.com/Megvii-BaseDetection/BEVDepth/blob/main/bevdepth/exps/nuscenes/base_exp.py) | 缩放区间改为 0.877～1.25 倍，其他同上 | 同 bevdet |
| [flashocc](https://github.com/Yzichen/FlashOCC/blob/master/projects/configs/flashocc/flashocc-r50.py) | 同 bevdet | 双轴独立翻转，不旋转、不缩放，与 [BEVDet-OCC](https://github.com/HuangJunJie2017/BEVDet/blob/dev3.0/configs/bevdet_occ/bevdet-occ-r50-4d-stereo-24e.py) 一致 |
| [surroundocc](https://github.com/weiyithu/SurroundOcc/blob/main/projects/configs/surroundocc/surroundocc.py) | 亮度 ±32，对比度和饱和度 0.5～1.5 倍，色相 ±18°，随机交换通道。以 0.7 概率启用 GridMask | 不改变三维几何 |
| `legacy` | 保留旧版放大 1～1.10 倍、随机裁切、旋转 ±4°、水平翻转、亮度与对比度扰动 | 旋转 ±15°，等比缩放 0.95～1.05，Y 取反概率 0.5 |

- **分辨率适配**　[FlashOcc 加载器](https://github.com/Yzichen/FlashOCC/blob/master/projects/mmdet3d_plugin/datasets/pipelines/loading.py)使用原图宽 1600、输入宽 704，基准为 0.44，缩放区间 0.38～0.55。项目按相对倍率换算，例如 448 宽时从原图按 `448 / 原图宽 × U(0.38 / 0.44, 0.55 / 0.44)` 缩放一次。裁切越界补黑，按 OpenCV 像素中心和实际整数尺寸更新 K。每路独立采样。
- **雷达坐标适配**　同一帧共用一个 BEV 变换，同步更新 cam2lidar、中心、尺寸、朝向向量、速度以及当前和历史射线的起点与端点。变换后重新过滤范围。新方案对范围不对称的轴关闭反射，例如前视 X 范围为 [0, 51.2) 时不反转 X。
- **遮挡适配**　[SurroundOcc 模型](https://github.com/weiyithu/SurroundOcc/blob/main/projects/mmdet3d_plugin/surroundocc/detectors/surroundocc.py)使用 [GridMask 模式 1](https://github.com/weiyithu/SurroundOcc/blob/main/projects/mmdet3d_plugin/models/utils/grid_mask.py)。这里同帧相机共用网格，归一化后将遮挡位置置零。颜色在各路独立扰动并限制像素范围。跳过被遮挡的深度回波和特征中心，三维监督保留。
- **论文范围**　[BEVDepth](https://arxiv.org/pdf/2206.10092v2)的深度分支使用独热目标与 BCE。本次只替换增强，保留项目原有深度损失。[FlashOcc](https://arxiv.org/pdf/2311.12058v1) 的语义占用头和 [SurroundOcc](https://arxiv.org/pdf/2303.09551v2) 的泊松表面重建没有引入。

```bash
# 不指定方案时自动选用所在任务的默认值
bash run.sh check --training-preview --task det --data data/mini_sweeps --index 1 --work-dir work_dirs/preview_det
bash run.sh check --training-preview --task occ --data data/mini_sweeps --aug-profile surroundocc --index 1 --work-dir work_dirs/preview_mask
bash run.sh train --task det --data data/mini_sweeps --aug-profile bevdepth --work-dir work_dirs/exp_bevdepth
bash run.sh train --task occ --data data/mini_sweeps --aug-profile flashocc --work-dir work_dirs/exp_flashocc
```

`--no-image-aug` 同时关闭图像几何、颜色与 GridMask，`--no-bev-aug` 只关闭 BEV 增强，`--no-augment` 关闭两者。训练记录和权重保存实际参数。断点恢复默认沿用原方案，显式传入 `--aug-profile` 才更换方案。验证与推理不接受训练增强选项。

### 深度目标

| [配置](configs/bevdet_r50.py) | 默认值与处理 |
|---|---|
| `depth` | 取当前点云投影到相机后的 Z 深度。每路在 stride 16 的视锥采样位置保留最近的正深度，按 [1,61) m、间隔 1 m 分箱。原图和增强后图像都要在视场内。无回波和越界位置填 -1 |
| `depth_weight` | 默认 0.5。直接对 LiftSplat 的深度 logits 做交叉熵，按有效格子数归一化。深度不随 BEV 缩放变化，历史扫描不参与深度监督 |

检测训练可省略 `lidar`，这类样本跳过深度损失。若整个训练集都没有点云，默认回退到框监督。显式传正的 `--depth-weight` 要求至少一帧有激光点云。声明了路径时需保证文件存在。自采 `.bin` 为 XYZI 时，检测训练、OCC 训练和预览都传 `--lidar-dim 4`，训练会把列数写入配置。

```bash
# 自采单帧数据，检查图像、投影框和深度
bash run.sh check --training-preview --data data/my_car --single-class --lidar-dim 4 --work-dir work_dirs/my_preview
bash run.sh train --data data/my_car --single-class --lidar-dim 4 --depth-weight 0.5 --work-dir work_dirs/my_depth

# 分别关闭图像增强、BEV 增强，或全部增强与深度监督
bash run.sh check --training-preview --data data/mini --no-image-aug --work-dir work_dirs/only_bev_aug
bash run.sh check --training-preview --data data/mini --no-bev-aug --work-dir work_dirs/only_image_aug
bash run.sh train --data data/mini --no-augment --depth-weight 0 --work-dir work_dirs/det_baseline
```

`check --training-preview` 遍历训练集，输出 `check.json` 和指定 `--index` 的 `train_preview.jpg`。绿框是增强后真值，彩色点标在受监督的视锥格中心，近处偏橙、远处偏蓝。靠近裁切边缘时，格中心与格内的原始投影点会有偏移。可固定 `--seed` 重现预览。若 `valid_depth` 为零，优先排查外参方向、点云列数、单位和相机时间同步。训练日志的 `loss_depth` 已乘权重，训练总损失含该项，验证损失只含主任务，曲线分开显示。

### 复现增强对照

使用下文导出的 `data/mini_sweeps`，在新目录分别运行。只有当前帧点云时换成自采目录即可。以下沿用旧实验的两段训练和损失选模方式。新版会恢复随机状态，结果可能与旧实验不同。使用相同的类别、点云、标签策略、深度损失、输入分辨率、种子和验证阈值，按最低验证主任务损失挑选权重。

```bash
run_aug_trial() {
    local task="$1" profile="$2" dir="work_dirs/aug_trials/$1-$2"
    local opts=(--task "$task" --data data/mini_sweeps --work-dir "$dir")
    bash run.sh check "${opts[@]}" --training-preview --index 1 --aug-profile "$profile" || return 1
    bash run.sh train "${opts[@]}" --aug-profile "$profile" --seed 42 --record-val --best-metric loss --epochs 4 || return 1
    bash run.sh train "${opts[@]}" --resume "$dir/latest.pth" --seed 42 --record-val --epochs 12 || return 1
    bash run.sh eval "${opts[@]}" --checkpoint "$dir/best.pth"
}
for profile in legacy bevdet bevdepth; do run_aug_trial det "$profile" || break; done
for profile in legacy flashocc surroundocc; do run_aug_trial occ "$profile" || break; done
```

本机在 nuScenes mini 的 32 帧训练和 8 帧验证上实测。OCC 三组均启用最多 4 次历史扫描和低权重补洞，验证只统计当前实测的 266,925 个体素。阈值固定为 0.5。下表使用重新加载 `best.pth` 的结果，末列单独列出训练时第 12 轮的验证快照。

| OCC 增强 | 选中轮次 | IoU | 精确率 | 召回率 | 假阳性体素 | 第 12 轮 IoU |
|---|---:|---:|---:|---:|---:|---:|
| legacy | 12 | 18.31% | 52.21% | 22.00% | 4,999 | 18.31% |
| flashocc | 7 | 19.21% | 50.62% | 23.64% | 5,723 | 18.76% |
| surroundocc | 10 | 19.80% | 40.90% | 27.74% | 9,947 | 19.91% |

SurroundOcc 配置的 IoU 和召回率最高，假阳性体素也接近旧版的两倍。项目默认选用 FlashOcc 方案。切换到自采数据时，建议先固定验证集和阈值，比较误报和漏报，再决定是否加遮挡。这里每组只训练了一次，只有两个验证场景，不能推断普遍提升。

| 检测增强 | 选中轮次 | mAP | NDS | 同类 2 m 内匹配 | 第 12 轮 mAP |
|---|---:|---:|---:|---:|---:|
| legacy | 9 | 0 | 0.02196 | 18 / 326 | 0 |
| bevdet | 10 | 0 | 0.02023 | 19 / 326 | 0 |
| bevdepth | 8 | 0 | 0.02735 | 17 / 326 | 0.00150 |

三组按最低验证损失选出的权重在这个小验证集上 mAP 都为零。NDS 还会计入可计算的匹配误差，不能把 NDS 的变化解释为 AP 提升。最后一列来自第 12 轮快照，选模规则不同。检测增强用的是本项目的中心、长宽高、逆时针 yaw、速度约定。

固定种子 42 运行一次 `check --training-preview`，共 86,016 个深度格，`bevdet` 和 `flashocc` 均有 60,261 个有效格，`bevdepth` 为 60,727 个，`surroundocc` 为 49,792 个。各组改变的只是增强配置，激光标签生成策略和验证划分保持一致。

## 三分类占用

新训练使用 `--task occ --occ-mode three`。已有二值权重及默认 `--task occ` 命令继续可用。`eval`、`predict` 和 `--resume` 从权重恢复任务模式和地面参数。三分类的默认目录为 `work_dirs/occ3/occ`，与旧的 `work_dirs/occ` 分开。

| 体素值 | 含义 | 监督来源 |
|---|---|---|
| 0 | 空闲 free | 激光从原点到回波之前穿过的采样格 |
| 1 | 地面 ground | 属于地表的回波，可能包括路肩、地形、人行道，不能据此判定可通行 |
| 2 | 障碍物 obstacle | 非地面回波，包括车辆、行人、墙、树、悬空物等。按高度层保留 |
| 255 | 未观测或忽略 | 不参与损失和指标。模型只预测前三类 |

在 `frames.json` 提供相机图像、标定和 `lidar` 即可训练。仅单帧时无需位姿、目标 ID 或检测框。使用 Z 轴向上的激光雷达坐标系，单位为米。训练之前先看图，特别检查坡道、路沿、栏杆和近车区域。

```bash
# 已有 data/mini_sweeps 时跳过导出
bash run.sh export --data data/mini_sweeps --sweeps 4
data=data/mini_sweeps
out=work_dirs/occ3
bash run.sh check --task occ --occ-mode three --data "$data" --split val --work-dir "$out/occ"
bash run.sh check --task occ --occ-mode three --data "$data" --training-preview --index 1 --work-dir "$out/occ/preview"
bash run.sh train --task occ --occ-mode three --data "$data" --epochs 24 --record-val --work-dir "$out/occ"
bash run.sh eval --task occ --data "$data" --checkpoint "$out/occ/best_miou.pth" --work-dir "$out/occ"
bash run.sh predict --task occ --data "$data" --split val --checkpoint "$out/occ/best_miou.pth" --work-dir "$out/occ"
bash run.sh report --occ-only --root "$out" --data "$data"

# 自采 XYZ + 强度四列 float32，雷达高 1.8 m 的单帧示例
bash run.sh train --task occ --occ-mode three --data data/my_car --lidar-dim 4 \
  --sensor-height 1.8 --ground-tolerance 0.18 --occ-sweeps 0 --record-val --work-dir work_dirs/my_car/occ
```

`--record-val` 需要非空验证集。三分类默认将最高验证 mIoU 的权重保存为 `best.pth` 和 `best_miou.pth`，同时保留 `best_loss.pth`。续训用 `latest.pth`。打开 `work_dirs/occ3/index.html` 切换验证帧、轮次和高度。投影图优先显示障碍物，绿色是地面，橙色是障碍物，灰蓝色是空闲。指标按三维体素计算。

### 给自采点云生成标签

- **缺少逐点标签时**，[地面估计](custom_bev/ground.py)在每次扫描的原始雷达系内，按 2 m 网格取低分位点，迭代拟合倾斜平面，再用附近低点残差的中位数修正局部高度。距估计地面上下 0.18 m 内的回波标为地面，其余标为障碍物。`--sensor-height` 提供正值安装高度先验，缺省从近距离点估计，近处有效样本不足时回退到 1.8 m。低矮物体、陡坡、台阶、低于地面的噪声都可能误分。
- **已有逐点标签时**，在对应帧或历史扫描增加 `"point_labels": "lidar/10001.hits.npy"`。文件为一维 `uint8` 数组，与原始点云逐点同序，包含非有限点所在的行。只允许 1、2、255，255 跳过整条 OCC 射线。过滤无效 XYZ 时标签同步过滤。图像分割结果投到点云前应校验时间同步、外参、遮挡和深度一致性。原始语义 ID 应另存，以便以后扩展细分类别。
- **同一体素冲突时**，障碍物命中优先于地面，两种命中都优先于穿过的射线。地面分类完成后再做历史帧配准和 BEV 增强。历史帧只为当前未知区域提供弱监督，空闲、地面、障碍物意见不一致时跳过。补洞只接受同一类在两个方向上具有成对实测邻居的格子，两类都满足则跳过。历史融合、补洞、可选的框过滤规则见[下节](#稀疏标签与历史扫描)。
- **损失与输出**采用类别权重 `[1, 6, 7]` 的交叉熵，叠加实测、历史和补洞置信权重，除以有效权重总和。模型在类别轴做 softmax，取最大值的索引，不使用二值阈值。单帧 NPZ 的 `probability` 为 `[3,16,128,128]`，顺序为 `[类别,Z,Y,X]`，`prediction` 为 `[16,128,128]`。体素中心为 `lower_xyz + ([x,y,z]+0.5)*step_xyz`。文件保留全图模型输出，未观测格的预测没有真值验证。
- **评估**只统计当前帧实测射线，排除 255。先在全验证集累加混淆矩阵，行是真值、列是预测，再逐类算交并比。三类平均值为 `miou`，地面和障碍物平均值为 `miou_without_free`，并集为空的类记为 null 并跳过。合并占用 `occupied_iou` 将 1 和 2 折叠为占用，此时把障碍物错分成地面也会算命中。判断障碍物效果请单看 `obstacle_iou` 和混淆矩阵。

### 三分类 mini 实测

使用上面的 24 轮训练命令，按场景划分 32 帧训练和 8 帧验证。每帧有六路相机，训练集另含 96 次历史激光扫描。这里的 40 帧均使用几何伪标签，尚无逐点人工语义真值。验证网格共 2,097,152 格，观测到 266,925 格，其中空闲 242,106 格、地面 6,712 格、障碍物 18,107 格。将 1 和 2 合并后与同一验证集的二值监督逐格一致。

| 选用的权重 | 空闲 IoU | 地面 IoU | 障碍物 IoU | 三类 mIoU | 去空闲 mIoU | 合并占用 IoU |
|---|---:|---:|---:|---:|---:|---:|
| 第 22 轮 `best_miou.pth` | 85.40% | 36.72% | 10.45% | 44.19% | 23.59% | 20.44% |

当前验证集只涵盖两个场景，且用于选权重。障碍物只有 3,689 格预测正确，精确率 17.67%，召回率 20.37%。远处物体和边界仍有较多误报、漏报。三分类验证、独立评估和纯图片预测均默认逐帧使用确定性 FP32，关闭 TF32。本次独立评估与第 22 轮验证记录的已观测标签预测相同，去掉点云和标注路径后纯图片预测的概率逐元素相同。

同一组 8 帧按 [C++ 部署流程](tools/custom_bev/README.md)验收。RTX 3070 Laptop 上 FP32 的 PyTorch、ONNX Runtime、TensorRT 三端，两两概率最大绝对差分别为 1.67×10⁻⁶、1.91×10⁻⁶、1.58×10⁻⁶。全部 2,097,152 个体素的类别逐个相同。该结果仅适用于本次权重与运行环境。

### nuScenes 的语义从哪里来

[nuScenes 原始数据](https://github.com/nutonomy/nuscenes-devkit/blob/master/docs/schema_nuscenes.md)包含传感器记录、标定、位姿和关键帧物体框。[nuScenes-lidarseg 扩展](https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/eval/lidarseg/README.md)提供关键帧激光点的 32 类原始标签。安装该扩展后可用下列命令。导出器按 devkit 原始类别名把 `flat.*` 映为地面，忽略 `noise` 和 `vehicle.ego`，其余映为障碍物。没有逐点标注的历史扫描仍用几何估计。

```bash
bash run.sh export --source ../VAD/data/nuscenes --data data/mini_lidarseg --lidarseg
bash run.sh check --task occ --occ-mode three --data data/mini_lidarseg --work-dir work_dirs/mini_lidarseg/occ
```

[Occ3D 的标注流程](https://tsinghua-mars-lab.github.io/Occ3D/)分开累积静态背景和运动物体，传播点语义并重建表面，再从激光雷达和相机视角判断遮挡，借助图像细化体素。[Occ3D-nuScenes 的 labels.npz](https://github.com/Tsinghua-MARS-Lab/Occ3D/blob/master/README.md)包含 `semantics`、`mask_lidar`、`mask_camera`。类别 0 至 16 为占用语义，17 为空闲。官方可见区域评估用 `mask_camera`。若合并为本项目三类，可先忽略不可见格，17 映为空闲，11 至 14 映为地面，其余有效占用映为障碍物。

该数据的 XYZ 网格为 200×200×16，体素边长 0.4 m，范围从 (-40,-40,-1) 到 (40,40,5.4) m。本项目使用雷达系 128×128×16 网格和 0.8×0.8×0.5 m 体素，数组存储次序为 ZYX。下文从逐点语义重建本地体素标签。原版 Occ3D 的稠密文件需另行对齐坐标、空间采样和可见性掩码。

## 18 类语义占用

用 `--task occ --occ-mode semantic` 训练。权重、标签和二值、三分类分开存放。**语义模式的 0 是其他占用物，17 是空闲，255 仅表示忽略**。默认类别顺序见 [taxonomy.py](custom_bev/taxonomy.py)。

| ID | 类别 | ID | 类别 | ID | 类别 |
|---:|---|---:|---|---:|---|
|0|其他|6|摩托车|12|其他平面|
|1|隔离栏|7|行人|13|人行道|
|2|自行车|8|交通锥|14|地形|
|3|公交车|9|拖车|15|人造物|
|4|汽车|10|卡车|16|植被|
|5|工程车|11|可行驶路面|17|空闲|

### 复现实验

本机已准备好 `data/lidarseg_mini` 和 `data/mini_occ18`。复用数据时直接从 `check` 开始。新环境按[官方教程](https://www.nuscenes.org/tutorials/nuscenes_lidarseg_panoptic_tutorial.html)下载 [mini 逐点语义扩展](https://www.nuscenes.org/data/nuScenes-lidarseg-mini-v1.0.tar.bz2)，解压至 `data/lidarseg_mini`，保留其中的 `v1.0-mini` 和 `lidarseg`。训练环境另用 SciPy 1.7.3 和 scikit-image 0.19.3。

```bash
data=data/mini_occ18
out=work_dirs/occ18

# 新数据目录只运行一次。--with-context 保留场景的全部带语义关键帧点云
bash run.sh export --source ../VAD/data/nuscenes --lidarseg --lidarseg-root data/lidarseg_mini \
  --with-context --per-scene 4 --data "$data"
bash run.sh prepare-occ --data "$data" --history 3 --max-age-us 2000000 --mesh-step 0.4 --radius 1.2

bash run.sh check --task occ --occ-mode semantic --split val --data "$data" --work-dir "$out/occ"
bash run.sh check --task occ --occ-mode semantic --training-preview --index 1 --data "$data" --work-dir "$out/occ/preview"
bash run.sh train --task occ --occ-mode semantic --data "$data" --epochs 24 --record-val --work-dir "$out/occ"
ckpt="$out/occ/best_miou.pth"
bash run.sh eval --task occ --data "$data" --checkpoint "$ckpt" --work-dir "$out/occ"
bash run.sh predict --task occ --data "$data" --split val --checkpoint "$ckpt" --work-dir "$out/occ"
bash run.sh report --data "$data" --root "$out" --occ-only
bash run.sh audit-occ --data "$data" --work-dir "$out/occ"
```

打开 `work_dirs/occ18/index.html` 查看标签来源、监督和模型输出。可逐类查看全部高度投影和单层切片。两幅语义图共用验证掩码。`eval_voxels` 和 `predict_voxels` 中的 NPZ 保留完整概率 `[18,Z,Y,X]` 和分类结果 `[Z,Y,X]`，无需真值即可推理。审计命令要求按验证集顺序保存评估和预测，使用同一个权重和默认单帧批次。可附加 `--build build/occ18` 核对部署输出。

若使用完整训练集，导出时设置 `--version v1.0-trainval --per-scene 0`，并指定对应的数据和扩展目录。已在同一根目录安装扩展时可省略 `--lidarseg-root`。本机只实测了 mini。应按 nuScenes 数据许可管理原始和衍生数据。

### 标签如何生成

1. [导出器](custom_bev/export_mini.py)按 LIDAR_TOP 的 sample_data_token 关联原始 uint8 标签，检查点数并保留原始 32 类 ID。参考 [devkit 的映射](https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/eval/lidarseg/utils.py)，噪声和自车忽略，其他有物理回波且未归到 16 个常用类的点保留为 0。
2. [多帧融合](custom_bev/semantic_fusion.py)默认使用同场景同集合中过去 2 秒内最近 3 个有标注的关键帧。静态点按自车位姿对齐。车辆、行人等按实例和类别匹配，从过去的物体坐标系变换到当前物体坐标系，丢弃未匹配动态点。当前测量保留。历史端点不用于生成当前空闲射线。
3. 参考 [SurroundOcc](https://github.com/weiyithu/SurroundOcc) 分开处理背景和各实例。[均匀网格泊松重建](custom_bev/poisson_surface.py)用局部 PCA 估算法线，朝各自传感器原点定向，求解带 Neumann 边界的泊松方程，通过 Marching Cubes 提取等值面。用邻近点距离加权投票传播语义，至少有 3 个近邻且获胜类权重占比不低于 60%。只在未知格中补充，优先级为当前扫描、历史端点、重建表面。
4. [可见性计算](custom_bev/voxel_geometry.py)用 3D DDA 沿当前激光射线标记空闲格。对已知体素用原图内参和相机位姿投影，检查体素中心及占用格朝向相机的表面。至少一路相机在视野内且视线上没有更近占用格时保留。未观测区域的遮挡关系无法确定，此掩码是几何估计。
5. [语义训练](custom_bev/semantic_dataset.py)对标签和来源使用与 BEV 增强一致的最近邻变换。18 通道 softmax 使用加权交叉熵，当前、历史、重建体素训练权重为 1、0.5、0.25。验证按选定掩码直接累计混淆矩阵，不按来源降权。

标签在 `occ18/*.npz`，包含 `semantics`、`source`、`mask_current`、`mask_lidar`、`mask_camera`、类别表、网格参数及帧标识。`source` 的 0、1、2、3 依次表示未知、当前帧、历史、泊松补全。用 `--occ-mask camera` 训练和评估相机可见区域，默认启用。可选 `current` 仅当前射线，`lidar` 包括历史实测端点，`all` 包括全部已知区域。切换口径时要单独报告掩码。对照实验可在独立数据目录使用 `prepare-occ --history 0 --no-poisson`。重新生成已有标签需显式 `--overwrite`。

### 自采数据

在既有相机、标定和点云字段上增加 `point_semantics`，指向与原始点云同序的一维 uint8 NPY，每点为 0 至 16 或 255。空闲 17 由射线产生。三分类的 `point_labels` 文件不能代替该字段。没有逐点语义时需要先做人工标注或将分割伪标签对齐到点云。检测框只能提供部分目标信息。

单帧可用 `prepare-occ --history 0`，无需全局位姿。四列点云在准备和训练时均传 `--lidar-dim 4`。多帧需要 `scene`、微秒时间戳、同一场景内一致的 `split` 和 4×4 的 `lidar2world`，可使用局部里程计坐标系。用 `occ_boxes` 指向包含 `track_id`、`category`、`size`（LWH）、`box2lidar` 的 JSON 列表。也支持原有 `anns` 增加稳定的 `track_id`，用中心和弧度 yaw 构建直立框。没有实例 ID 时动态点仅使用当前帧。

### 语义 OCC 实测

官方 mini 共 404 个带语义关键帧，14,026,208 个原始点。采样 32 帧训练、8 帧验证。在 40 个参考帧中，历史端点新增 58,182 格，泊松表面新增 76,102 格，以上为相机掩码前的数量。验证的 170,887 个可见格中有 154,778 个为空闲。24 轮中按语义 mIoU 选出第 23 轮。

| 语义 mIoU | 含空闲 mIoU | 合并占用 IoU | 空闲 IoU | 可行驶路面 IoU | 汽车 IoU |
|---:|---:|---:|---:|---:|---:|
| 5.06% | 9.81% | 19.17% | 85.86% | 46.02% | 10.22% |

语义 mIoU 计算 0 至 16 类，跳过并集为零的类别，本次为 16 个有效类别。工程车没有真值与预测，标为 null。行人、自行车等类别 IoU 为零。训练样本少，验证只有两个场景，还用于选择权重。体素标签由逐点语义和本地重建规则生成，没有使用官方 Occ3D 稠密真值，不能与其排行榜比较。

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
- 以雷达原点为射线起点，忽略 1 m 内回波，沿射线按最小体素边长的一半采样。命中格为 1，沿途采样格为 0，其余为 255 并忽略。命中格优先。道路、墙、树木等表面也算占用。这里没有语义类别、相机可见性掩码或逐目标运动补偿，不能对照 [Occ3D 语义基准](https://github.com/Tsinghua-MARS-Lab/Occ3D) 解释结果。
- 模型把高度分成 16 层，输出 `[Z,Y,X] = [16,128,128]`。每个体素为 0.8×0.8×0.5 m。`eval_voxels/` 和 `predict_voxels/` 保存按所选集合顺序编号的 npz，包含 `probability`、`timestamp`、`lower_xyz`、`step_xyz`。第 `[k,j,i]` 格中心为 `lower_xyz + ([i,j,k] + 0.5) * step_xyz`。
- 评估阈值为 0.5，可用 `--score-threshold` 修改。IoU 按三维格计算。`eval.png`将已观测格沿 Z 压平，绿色是点云监督，橙色是相机预测，蓝灰为空闲，暗色为未观测。预测文件保留全部格。

### 稀疏标签与历史扫描

1. **只有当前帧**时保留实测体素，权重为 1。在 3×3×3 邻域内，若一个未知格在至少两个不同方向的两侧都有实测命中，给它一个权重 `fill_weight=0.25` 的占用标签。只补一遍，不扩散、不覆盖空闲格、不填满障碍物框。补洞是弱监督，无法恢复被遮挡物体的真实形状。
2. **有可靠相对位姿**时可增加 `sweeps`，默认最多用最近 4 次历史扫描。按各次雷达的真实原点投射射线，历史只补当前未知格，权重 `history_weight=0.5`。历史观测冲突的格子继续忽略。历史观测优先于插值。其余 255 不参与 BCE，按有效权重和归一化。
3. **运动目标**可借助两端的 `anns` 过滤。移除历史扫描中落在当时标注框内的回波，并屏蔽当前框内的历史标签，框各向外扩 0.2 m。所有有框目标都按此规则处理。缺少对应框时跳过该侧过滤，移动目标可能留下重影。没有可靠配准时省略 `sweeps` 或使用 `--occ-sweeps 0`。

给前文 `timestamp=10001` 的训练帧追加以下字段即可。示例中的变换表示历史雷达原点在当前系的 X 为 -0.5 m。实际值由相对里程计或点云配准给出。每个 `sweep2lidar` 为 4×4 刚体变换，按列向量计算 `p_current = sweep2lidar @ p_sweep`。若有全局位姿，可用 `inv(T_world_current) @ T_world_sweep`。时间戳采用同一单位，历史扫描必须早于参考帧，来自同一场景和训练集。可选的历史框使用各自扫描时刻的雷达坐标系。

```json
{
  "sweeps": [{
    "scene": "drive_A", "split": "train", "timestamp": 9901,
    "lidar": "sweeps/9901.bin", "anns": "sweeps/9901.json",
    "sweep2lidar": [[1,0,0,-0.5],[0,1,0,0],[0,0,1,0],[0,0,0,1]]
  }]
}
```

```bash
# 另选空目录导出。nuScenes 源目录还需有 sweeps/LIDAR_TOP
bash run.sh export --source ../VAD/data/nuscenes --data data/mini_sweeps --per-scene 4 --sweeps 4
data=data/mini_sweeps
out=work_dirs/aug_depth
bash run.sh check --training-preview --data "$data" --index 1 --work-dir "$out/preview"
bash run.sh check --task occ --training-preview --data "$data" --no-augment --occ-sweeps 0 --index 1 --work-dir "$out/single"
bash run.sh check --task occ --training-preview --data "$data" --no-augment --index 1 --work-dir "$out/coverage"
bash run.sh train --data "$data" --task det --epochs 12 --record-val --best-metric loss --work-dir "$out/det"
bash run.sh train --data "$data" --task occ --epochs 12 --record-val --best-metric loss --work-dir "$out/occ"
bash run.sh eval --data "$data" --task det --work-dir "$out/det" --checkpoint "$out/det/best.pth"
bash run.sh eval --data "$data" --task occ --work-dir "$out/occ" --checkpoint "$out/occ/best.pth"
bash run.sh report --data "$data" --root "$out"
```

每个 OCC 训练预览都会保存 `occ_supervision.png`，从左到右为当前实测、训练标签和新增监督的俯视投影。右图橙色为新增占用，蓝灰色为新增空闲。统计以 `check.json` 里的三维体素为准。加上 `--occ-sweeps 0 --no-occ-fill` 可仅使用当前实测射线。再加 `--no-augment --depth-weight 0` 可复现原训练设置。

在 32 帧 mini 训练集上关闭随机增强，固定相同网格和 96 次可选历史扫描，得到以下标签数量。覆盖率按参与损失的占用和空闲体素之和除以所有体素数计算，不乘置信度。验证集始终只用当前扫描的 266,925 个已观测体素，含 24,819 个占用格。

| 训练目标 | 占用格数 | 参与监督的总格数 | 覆盖率 |
|---|---:|---:|---:|
| 当前扫描 | 100,508 | 1,072,337 | 12.78% |
| 当前扫描加单帧补洞 | 105,995 | 1,077,824 | 12.85% |
| 当前扫描加历史融合与补洞 | 119,669 | 1,293,717 | 15.42% |

### 旧版增强的 40 帧标签对照

下表使用 `--aug-profile legacy`。在同一份 `data/mini_sweeps` 上训练 12 轮，固定种子 42、批大小 2、两个数据加载进程，均开启图像和 BEV 增强以及深度监督。三个 OCC 实验仅改变标签策略。为匹配本次运行，先训练 4 轮，再用各自的 `latest.pth` 恢复到第 12 轮。恢复时会重新初始化随机数据流，连续跑 12 轮的结果可能不同。

| OCC 训练参数 | 验证损失最低的轮次 | 重新加载 best.pth 的占用 IoU | 第 12 轮训练时记录的验证 IoU |
|---|---:|---:|---:|
| `--occ-sweeps 0 --no-occ-fill` | 9 | 18.40% | 19.27% |
| `--occ-sweeps 0` | 12 | 18.17% | 18.17% |
| `--occ-sweeps 4` | 12 | 18.31% | 18.31% |

本次标签覆盖面增加，验证 IoU 没有提高。只有两个验证场景，建议在自采数据上以实测射线为对照，固定验证标签和阈值后再决定是否启用补洞、历史融合。阈值 0.5 附近的浮点差异可能改变少量二值预测。三组的验证标签逐体素相同。检测模型第 9 轮验证损失最低，重新加载后 mAP 为 0，NDS 为 0.02196，同类 2 m 范围内匹配到 18 个目标，仍需扩大训练和验证集。

使用下列命令可复核本例的 40 帧原始标注、历史扫描、相对位姿、前景框和评估结果。审计脚本专用于上述 10 类 mini 样例。

```bash
"$BEV_PYTHON" -m tools.custom_bev.audit_mini data/mini_sweeps work_dirs/aug_depth ../VAD/data/nuscenes work_dirs/aug_depth/audit.json
```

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

### 40 帧样例原始权重实测

下表使用加入增强和显式深度监督前的原始权重。重新训练后需重新导出并验收。在 RTX 3070 Laptop 上用相同的 8 帧验证数据做 FP32 对齐，检测取第 8 轮、OCC 取第 9 轮的最低验证损失权重。以下分数均使用 0 到 1 的尺度。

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
| 图像增强、BEV 增强、深度目标 | [augmentation.py](custom_bev/augmentation.py) 和 [depth.py](custom_bev/depth.py) |
| 模型注册、池化、损失、CenterHead 编解码设置 | [model.py](custom_bev/model.py) |
| 训练与验证、保存和恢复 | [train.py](custom_bev/train.py) |
| 数据抽取和传感器对齐 | [export_mini.py](custom_bev/export_mini.py) |
| 检测评估与离线复算 | [detection_metrics.py](custom_bev/detection_metrics.py) |
| C++ 推理、ONNX 导出和三端验收 | [tools/custom_bev](tools/custom_bev/README.md) |
| 激光射线、地面估计与二值、三分类 OCC 评估 | [occupancy.py](custom_bev/occupancy.py)、[ground.py](custom_bev/ground.py)、[occ_metrics.py](custom_bev/occ_metrics.py) |

`pc_range` 顺序为 `[xmin,ymin,zmin,xmax,ymax,zmax]`，中心坐标按左闭右开过滤。默认 XY 均为 ±51.2 m，Z 为 [-5,3) m。修改范围时保持 X/Y 网格数量各自为 8 的倍数且至少 16，图像高宽为 32 的倍数，同时检查深度覆盖范围。仅前视、X 向前的场景可先尝试 `[0,-25.6,-5,51.2,25.6,3]`，仍须按真实视场校验。

特别注意旧版 [MMDetection3D LiDAR 框约定](https://github.com/open-mmlab/mmdetection3d/blob/v0.17.1/mmdet3d/core/bbox/structures/lidar_box3d.py)。项目对外一律长宽高、几何中心、+X 起逆时针为正。只在框接口处交换长宽并做 `yaw_old = wrap(-yaw - π/2)`，用 `origin=(0.5,0.5,0.5)` 转为底面中心。预测通过 `gravity_center` 和反向变换还原。不要在自采 JSON 中再做一遍。测试使用真实框的八角点验证了该转换。
