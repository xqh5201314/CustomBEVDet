# CustomBEVDet 的 C++ 推理和三端精度验收

本目录为 `CustomBEVDet` 训练项目提供独立的单帧 FP32 推理入口。检测和二值 OCC 各用一套权重和引擎，使用内置的 [BEVPoolV2 插件](plugin/)，独立编译。验收采用逐帧执行、CPU 预处理、CPU 检测解码和同步 TensorRT 推理。

## 运行

在 WSL2 中进入 `CustomBEVDet` 根目录。脚本默认使用本机 CUDA 11.8、TensorRT 8.5.1.7、sm_86、系统 OpenCV 和 yaml-cpp、Eigen3、C++17。训练侧用 `~/anaconda3/envs/vad/bin/python` 和 MMDetection3D 0.17.1，ONNX 侧用 `~/anaconda3/bin/python` 中的 onnx 1.14.0、onnxruntime 1.15.1。可通过 `CUDA_HOME`、`TRT_ROOT`、`GPU_ARCH`、`BEV_PYTHON`、`ORT_PYTHON` 覆盖。

```bash
# 复核原始 40 帧 nuScenes mini 导出、训练目标、参数更新和已保存的评估
bash tools/custom_bev/run.sh audit

# 从两个 best.pth 开始，编译、导出、构建、运行并验收
bash tools/custom_bev/run.sh all

# 只复测已有引擎
bash tools/custom_bev/run.sh verify

# 只运行 C++。不读取雷达、标注、Python 权重或 ONNX 文件
bash tools/custom_bev/run.sh infer
cat build/custom_bev/alignment.json
```

`audit` 用于复核 40 帧示例，依赖 `../VAD/data/nuscenes` 中的 v1.0-mini 和已有评估输出。脚本在内存中做一次优化更新，不改权重，结果写入 `build/custom_bev/audit.json`。该报告复算历史评估文件，`alignment.json` 则记录当前统一 FP32 设置下的重新推理，临近 0.5 阈值的历史体素可能有少量差别。

默认数据为 `data/mini` 的 val 集。默认权重为 `work_dirs/study/{det,occ}/best.pth`。运行 `build` 只构建，状态保留为待验证。每次写入指定的 `OUT`，不同实验可分目录保存。以新模型和自采数据为例，`STUDY` 下应有对应的 `det` 或 `occ` 子目录。

```bash
TASK=det WEIGHTS=latest.pth STUDY=/path/to/study DATA=/path/to/data \
  OUT=build/my_det SPLIT=val bash tools/custom_bev/run.sh all

# 无标注采集数据也可验证三端一致性，跳过对真值打分
TASK=det DATA=/path/to/images_and_calib OUT=build/my_det SPLIT=all \
  WEIGHTS=latest.pth STUDY=/path/to/study LABELS=0 bash tools/custom_bev/run.sh verify

# 使用已有模型单独部署
TASK=det DATA=/path/to/images_and_calib OUT=build/my_det SPLIT=all \
  bash tools/custom_bev/run.sh infer
```

`TASK` 可取 `both`、`det`、`occ`。验证时 `LABELS=1` 需要相应的真值。二值 OCC 的 `.bin` 每点默认 5 个 float32，自采 4 列点云可设 `LIDAR_DIM=4`。新权重、分辨率、类别顺序、体素配置、插件、GPU 或运行库变化时应重新执行 `all`。

## 部署包与数据

从 `build/custom_bev/` 带走以下文件，目录结构保持不变。仅部署一个任务时只需相应的子目录。TensorRT 序列化引擎在目标环境构建。引擎、元数据和视锥常量必须配套。

```text
custom_infer
libcustom_pool.so
det/model.engine    det/model.json    det/frustum.f32
occ/model.engine    occ/model.json    occ/frustum.f32
```

已配置 CUDA、TensorRT 和 OpenCV 运行库路径时，可以直接执行以下命令。

```bash
build/custom_bev/custom_infer build/custom_bev/det data/mini val build/custom_bev/det/predictions
build/custom_bev/custom_infer build/custom_bev/occ data/mini val build/custom_bev/occ/predictions
```

数据目录沿用训练项目的 `frames.json`。每帧需要整数时间戳 `timestamp`、按名称索引的 `cams` 及 `calib` 路径。未指定标定文件时读取根目录 `calib.json`。图像路径相对数据根目录。推理依据 `model.json` 的相机顺序取图。仅含图片与标定的数据可用 `SPLIT=all`。推理结果在 `predictions/<帧序号>/`，以 `timestamp.txt` 对照原始帧，验收时使用单独的 `cpp/` 目录。

- 检测输出 `boxes.csv`。类别 ID 对应 `model.json.classes`，其余为置信度、雷达系几何中心 XYZ、长宽高（米）、绕 +Z 逆时针的 yaw（弧度）、雷达坐标轴下的 vx、vy（米/秒）。无监督的字段留空。单帧网络估计的速度不具备跨帧跟踪信息。
- OCC 输出 `probability.f32` 和 `occupied.u8`，按连续的 `[Z,Y,X]` 存放。当前模型为 `[16,128,128]`，阈值 0.5，对应空闲 0 和占用 1。体素中心为 `lower_xyz + ([x,y,z]+0.5)*[0.8,0.8,0.5]`。标注里的 255 表示未观测，评估时忽略。网络不会直接输出未知类别。

## 对接现有框架

| 阶段 | 当前训练模型与 C++ 约定 |
|---|---|
| 图像 | 六路全图 OpenCV 双线性缩放至高 256 宽 448，BGR 转 RGB，按训练均值和标准差归一化，FP32 NCHW。关闭原 FlashOcc 的 ROI 裁剪 |
| 标定 | 使用原图内参和相机到当前雷达的外参，支持 `cam2lidar`、`lidar2cam` 或同一时刻的传感器到车体位姿。缩放主点使用 `(c+0.5)*scale-0.5`。针孔模型要求图像已去畸变 |
| 视锥与网格 | 深度 1 至 60 米共 60 层，图像特征高 16 宽 28，XY 为 [-51.2,51.2) 米，步长 0.8 米。Z 为 [-5,3) 米，在池化阶段合成一层，输出 32 通道，OCC 头再预测 16 层 |
| 池化 | `ranks_depth`、`ranks_feat`、`ranks_bev`、`interval_starts`、`interval_lengths` 为一维 int32，按 BEV 格排序。前 3 个的最大长度为 161280，后 2 个为 16384。标定或输入尺寸变化时重算 |
| 检测 | 输出 `reg/height/dim/rot/vel/heatmap`，按名称取绑定。全类别 top 300，分数大于 0.1，单任务圆形 NMS，距离平方阈值 1，最多 100 框。将内部 WLH 和角度还原为 LWH 与 `wrap(-atan2(sin,cos)-π/2)`。原始 height 已为几何中心 Z |
| OCC | 直接使用 sigmoid 后的概率。原 FlashOcc 的 18 类融合头、ArgMax、int32 打包和 [X,Y,Z] 标签布局不适用于这份模型 |

同帧、同步且外参已对齐到雷达时，推理不依赖全局位姿。nuScenes 转换时用位姿把异步传感器对齐到参考雷达时刻。若车在运动且图像和雷达异步，静态安装外参无法补偿采集间的车体运动。

## 验收范围

1. `export.py` 读取权重和视锥常量，`portable.py` 用 ONNX opset 16 的 Gather、Mul 和 ScatterND 加法定义池化函数。交付给 ONNX Runtime 和 TensorRT 的是同一个 `model.onnx`。中间文件 `trace.onnx` 仅用于转换。
2. `reference.py` 运行原始 MMDetection3D 的测试路径，关闭 TF32，记录图像、池化索引、原始头和解码结果。ONNX Runtime 在 CPU 上运行同一输入，检测后处理使用 MMDetection3D。引擎使用仓库的 CUDA 池化插件，由 C++ 独立从图片和标定构造输入、解码并做 NMS。引擎的五个索引输入必须合法，禁止直接用随机输入跑插件。
3. `validate.py` 核对时间戳、逐元素图像和五组索引，再对三端两两比较。原始张量最大绝对差上限 2e-5，置信度 1e-5，中心、尺寸、yaw 和速度各自的上限为 1e-3（米、弧度或米/秒）。类别和框数一致，按同类中心距离一对一配对。全体素阈值化结果必须一致。超限会以非零状态退出，需排查报告后再部署。不同设备和模型可能在阈值边界出现翻转。
4. 端间一致性和任务精度分开看。检测按同类、XY 中心距离不超过 2 米、置信度降序一对一匹配，报告 precision、recall 和匹配成功框的误差。该匹配不评价尺寸、Z 或 3D IoU。三端各自另用同一份标签计算 [nuScenes 风格 mAP、NDS 和五项误差](../../README.md#检测评估)。有标注时会比较可用指标，绝对差上限为 1e-4。各端的预测及明细在 `$OUT/det/{pth,onnx,engine}/` 下，汇总见 `$OUT/alignment.json`。OCC 的任务指标只在单帧点云射线标记的已观测位置统计二值占用 IoU。未知区域的预测未经真值验证。

当前验收仅覆盖 FP32、单帧、单任务检测头和二值 OCC。若改为 FP16、INT8、全融合头或异步双缓冲，需重新测量相同输入上的逐层和后处理差异。


## 插件来源

`plugin/` 的 BEVPoolV2 接口和 CUDA 实现沿用 [TRT_FlashOcc](https://github.com/hitumwangli/TRT_FlashOcc) 项目中的池化插件及本地改动。独立构建移除了对原项目 `common.h` 的依赖，保留了源文件中的版权声明和 [Apache 2.0 许可文本](plugin/LICENSE)。训练、导出、编译和验证都无需在同级目录克隆该项目。
