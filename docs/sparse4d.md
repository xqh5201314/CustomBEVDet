# 用简化 BEV 数据微调 Sparse4D

Sparse4D 从六路图像预测十类三维框。训练、验证、预测和导出沿用 `CustomBEVDet` 的 `frames.json` 和 `calib.json`。检测标签使用逐帧的 JSON 框，无需 OCC 标签、点云文件、nuScenes 表或 pkl。运行时不读取真值轨迹 ID。

| 模式 | 网络输入 | 时间信息 | 跟踪 ID | 结果目录 |
|---|---|---|---|---|
| v1 H1 | R101 DCNv2，640×1600 BGR | 单帧 | 无 | `v1_h1` |
| v1 H4 | R101 DCNv2，640×1600 BGR | 当前特征及最多 3 帧历史特征 | 无 | `v1` |
| v2 | R50，256×704 RGB | 900 个查询，最多保留 600 个 | 有 | `v2` |
| v3 | R50，256×704 RGB | 600 个历史查询，解耦注意力，中心度重评分 | 有 | `v3` |

## 数据和坐标

[全量 mini 数据准备](mini_full.md)中的 `data/mini_full_ego` 可直接使用。按场景隔离训练和验证，分别为 8 个场景的 323 帧和 2 个场景的 81 帧。自采数据参照[简化格式](ego.md)，检测任务需提供 `anns`。

- `timestamp` 的单位为微秒。提供 `scene` 和每帧的 `lidar2world` 即可使用历史。坐标原点可选取本段里程计起点。换场景、跨划分、位姿缺失或帧间隔超限会重置历史。v1 H4 的间隔上限为 5 秒，v2、v3 为 2 秒。没有位姿时可以单帧运行。
- 相机键按 `CAM_FRONT`、`CAM_FRONT_RIGHT`、`CAM_FRONT_LEFT`、`CAM_BACK`、`CAM_BACK_LEFT`、`CAM_BACK_RIGHT` 排列。逐帧读取相机内外参，缩放和裁切同步更新投影矩阵。
- JSON 框按 LiDAR 系存储，`translation` 为几何中心，`size` 为长宽高（米），`yaw` 单位为弧度，`velocity` 为 XY 速度（米/秒）。缺测 yaw、速度可省略。训练用 LiDAR 系匹配，读取半径 55 米内的框。推理后通过 `lidar2ego` 将预测与 GT 转到相同的 Ego 系。无该标定时均保留 LiDAR 系。与 C++ 的底面中心比较时须先统一 z 定义。
- 类别及顺序固定为 `car, truck, construction_vehicle, bus, trailer, barrier, motorcycle, bicycle, pedestrian, traffic_cone`。同名类别会使用项目对应的类别评估半径。自定义类别须先定义映射或调整分类头和评估配置。

## 训练

在项目根目录执行。默认使用 `~/anaconda3/envs/sparsee2e/bin/python`，可用 `SPARSE_PYTHON` 覆盖。本机测试环境为 Python 3.8、PyTorch 2.0.0+cu118、torchvision 0.15.1、NumPy、SciPy、OpenCV 和 nuScenes-devkit。导出还需要 ONNX。v1 使用 torchvision 的调制可变形卷积，采样和损失可直接反向传播。

从 `--checkpoint` 指定的文件严格加载参数。省略时在 `--weights-dir` 查找，下列命令使用已有的本地预训练权重。默认优先查找本项目的 `checkpoints`，再查找相邻推理仓库的 `checkpoints`。H1 和 H4 使用同一份 v1 初始权重，各自独立微调。

```bash
cd /home/xqh/linus/BEV_OCC_perception/CustomBEVDet
runs=work_dirs/sparse4d_repeat
common=(--data data/mini_full_ego --weights-dir ../TRT_FlashOcc/checkpoints
        --epochs 1 --scope tail --lr 0.00001 --accumulate 4 --seed 42)
bash run.sh sparse4d train --version v3 "${common[@]}" --work-dir "$runs/v3/train"
bash run.sh sparse4d train --version v2 "${common[@]}" --work-dir "$runs/v2/train"
bash run.sh sparse4d train --version v1 --history 4 "${common[@]}" --work-dir "$runs/v1/train"
bash run.sh sparse4d train --version v1 --history 1 "${common[@]}" --work-dir "$runs/v1_h1/train"
bash run.sh sparse4d report --runs "$runs" --work-dir build/sparse4d_repeat
```

本机的初始权重文件为 `sparse4dv1_r101_H4_release.pth`、`sparse4dv2_r50_HInf_256x704.pth` 和 `sparse4dv3_r50.pth`。可从 [Sparse4D 官方仓库](https://github.com/HorizonRobotics/Sparse4D) 获取对应版本。下载权重和生成的数据不随代码提交。

- 这是预训练模型的检测头微调流程。默认 `tail` 更新最后一级 FFN、归一化及框、分类和可选质量分支。`refine` 只更新最后的预测模块，`block` 更新最后一个解码块，显存消耗更大。骨干与 FPN 冻结。使用末层监督，没有加入完整预训练的去噪查询、辅助深度损失及跟踪损失。
- 单流按时间顺序输入，历史缓存不反传。每轮训练前重置缓存，验证用独立缓存。每 4 帧累积一次梯度，最后不足 4 帧时按实际数量归一。每轮 81 次更新。使用 AdamW、余弦学习率、梯度裁剪、匈牙利匹配、Focal Loss 和加权框回归，v3 还监督中心度与朝向质量。
- `--limit N` 可对各划分前 N 帧做快速检查。训练目录须为空。每次训练先保存 `baseline`，之后保存各轮验证结果、按微调轮次 mAP 选择的 `best.pth` 和最后的 `latest.pth`。`run.json` 含损失、有效历史帧数和指标。初始权重单独保留，微调后有可能下降。保存的权重可继续作为 `--checkpoint` 启动新的微调，未保存优化器断点。

## 验证和推理

```bash
bash run.sh sparse4d eval --version v3 --checkpoint work_dirs/sparse4d/v3/train/best.pth
bash run.sh sparse4d predict --version v1 --history 4 --split val \
  --checkpoint work_dirs/sparse4d/v1/train/best.pth
bash run.sh sparse4d report --preview-index 20
```

默认在 `work_dirs/sparse4d/<模式>/` 下分别输出 `train/`、`eval/`、`predict/` 和 `export/`。预测 JSON 每帧最多保留 300 个框。评估复用 `custom_bev.detection_metrics`，按场景与时间戳匹配帧，先按网格和类别半径过滤，再计算 mAP、NDS 和五项 TP 误差。属性从速度估计。mini 验证集有 3,393 个范围内真值框，计分的 7 类为汽车、卡车、公交车、摩托车、自行车、行人和路锥。缺少工程车、挂车和隔离栏真值。这是项目自定义划分与计分范围下的检测指标，不能直接和官方十类榜单比较。当前未计算 AMOTA、AMOTP。

打开 `build/sparse4d/index.html` 可离线检查各版本的初始权重与微调结果，切换场景、帧、类别、范围和阈值。图中显示通过评估范围过滤的框，最低可视化阈值 0.05。评分使用过滤显示阈值之前的完整预测。汇总在同目录 `summary.json`。可选的 `--preview-index 20` 使用 Matplotlib 生成第 21 个验证帧的 `preview.png`，图中 mAP 和 NDS 使用完整验证集。

## mini 全量关键帧实测

在 RTX 3070 Laptop 上用 FP32 独立微调 1 轮，超参数见上面的训练命令。验证场景为 `scene-0103`、`scene-0916`。H1 全程没有历史输入。H4、v2、v3 的 79 个验证帧使用了历史，另外两帧为场景首帧。

| 版本 | 初始 mAP | 微调 mAP | mAP 变化（百分点） | 初始 NDS | 微调 NDS |
|---|---:|---:|---:|---:|---:|
| v1 R101 H1 | 49.13% | 49.07% | -0.06 | 52.61% | 52.47% |
| v1 R101 H4 | 57.35% | 57.29% | -0.06 | 64.04% | 63.98% |
| v2 R50 | 62.47% | 62.28% | -0.19 | 68.07% | 68.02% |
| v3 R50 | 63.66% | 64.30% | +0.64 | 69.96% | 70.44% |

本次 v3 的 mAP 和 NDS 最高。两种 v1 部署模式从同一份 H4 预训练权重开始，微调后 H4 的 mAP 比 H1 高 8.23 个百分点。H1 未使用独立的单帧预训练权重。验证场景只有两个，这些变化不能代表在其他道路和传感器上的收益。

## 导出到推理框架

导出命令加载本地已信任的推理框架脚本，原仓库仅供读取，产物写入训练项目。v1 同时读取导出脚本旁的 `sparse4d_v1_model.py`。v2、v3 还使用本地 SparseEnd2End 的网络定义。

```bash
exporter=../TRT_FlashOcc/tools/export_sparse4d_onnx.py
for v in v2 v3; do
  bash run.sh sparse4d export --version "$v" --device cpu \
    --checkpoint "work_dirs/sparse4d/$v/train/best.pth" \
    --exporter "$exporter" --sparse-repo ../SparseEnd2End
done
bash run.sh sparse4d export --version v1 --history 4 --device cpu \
  --checkpoint work_dirs/sparse4d/v1/train/best.pth --exporter "$exporter"
bash run.sh sparse4d export --version v1 --history 1 --device cpu \
  --checkpoint work_dirs/sparse4d/v1_h1/train/best.pth --exporter "$exporter"
```

导出时，数值比较使用 `--device` 指定的设备，ONNX 跟踪和常量折叠统一在 CPU 上执行，避免 PyTorch 2.0 在 CUDA 上混用索引设备。导出前用相同图像、标定和历史输入比较训练模型与导出包装模型的 PyTorch 张量。默认 H1 检查 1 帧，H4 检查 4 帧，v2、v3 检查 3 帧。误差记录在 `pytorch_parity.json`。导出后检查 ONNX 结构、输入输出名称和插件数量。自定义插件需要 TensorRT 运行时。上述检查不覆盖引擎的实际数值误差、量化或性能。

v1 H4 使用 3 个从旧到新的历史特征槽，第一帧掩码为全零。时序投影使用实测间隔，速度残差沿用参考权重的 0.5 秒回归间隔。导出适配器保留训练端第 4 级 FPN 的线性输入，并在边缘补偿 DFA 与零填充双线性采样的差异。v2 按正常顺序写入 yaw 正弦和余弦，v3 保留对应部署配置的 `legacy_yaw_projection`。缓存、ID 分配和 Ego 转换由运行端完成。

网络实现参照 [Horizon Sparse4D v2.0](https://github.com/HorizonRobotics/Sparse4D/tree/fec3a5ea673034a15a2502b0195e3611ae5c7298) 和 [v3](https://github.com/HorizonRobotics/Sparse4D/tree/249ffbb695f4e9db628d953e2bf6d36de04bbb69)，许可见 `custom_bev/sparse4d/LICENSE.Hust`、`LICENSE.Horizon`。

## 在 C++ 端检查 ONNX 接口

可选的 [check_sparse4d_onnx.cpp](../tools/custom_bev/check_sparse4d_onnx.cpp) 调用 TensorRT 解析器，加载本机已经编译的推理库，逐一核对张量名称、顺序、数据类型和解析后的静态维度。自定义算子的输出在 ONNX 中可能只有符号维度，解析后才能核对具体尺寸。程序只创建网络定义，未构建引擎或运行推理。

```bash
set -eo pipefail
trt=$HOME/share/tensorrt/TensorRT-10.9.0.34
cuda=/usr/local/cuda-12.8
runtime=$(realpath ../TRT_FlashOcc/build)
export LD_LIBRARY_PATH="/usr/lib/wsl/lib:$trt/lib:$cuda/lib64:$runtime:${LD_LIBRARY_PATH:-}"
mkdir -p build/sparse4d
g++ -std=c++17 tools/custom_bev/check_sparse4d_onnx.cpp \
  -isystem "$trt/include" -isystem "$cuda/include" -L"$trt/lib" -L"$runtime" \
  -Wl,--no-as-needed -ltrt_bev_occ -lnvinfer -lnvonnxparser -o build/sparse4d/check_sparse4d_onnx
for name in v1_h1 v1_h4 v2 v3; do
  folder=$name
  if [[ $name == v1_h4 ]]; then folder=v1; fi
  build/sparse4d/check_sparse4d_onnx "$name" "work_dirs/sparse4d/$folder/export/"sparse4d_*.onnx \
    | tee "work_dirs/sparse4d/$folder/export/tensorrt_parse.log"
done
```

v1 H1 的 `time_interval` 输入使用 0.5 秒。H4 的 `hist_feats` 输入形状为 `[3,127500,256]`，与 `curr_mc_ms_feat` 输出的每帧特征对应。v2 和 v3 均传入 600 个历史查询，输出 900 个当前查询。v3 的 `pred_quality_score` 形状为 `[1,900,2]`。
