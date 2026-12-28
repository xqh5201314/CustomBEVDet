# CustomBEVDet 的 C++ 推理和三端精度验收

本目录为 `CustomBEVDet` 训练项目提供独立的单帧 FP32 推理入口。检测、二值 OCC、三分类 OCC 和 18 类语义 OCC 各用一套权重和引擎，使用内置的 [BEVPoolV2 插件](plugin/)，独立编译。验收采用逐帧执行、CPU 预处理、CPU 解码和同步 TensorRT 推理。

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

# 三分类 OCC，选用按验证 mIoU 保存的权重
TASK=occ STUDY=work_dirs/occ3 WEIGHTS=best_miou.pth DATA=data/mini_sweeps \
  OUT=build/occ3 bash tools/custom_bev/run.sh all
cat build/occ3/alignment.json

# 单独部署三分类 OCC，直接读图像和标定
TASK=occ DATA=data/mini_sweeps SPLIT=val OUT=build/occ3 bash tools/custom_bev/run.sh infer

# 18 类语义 OCC，使用按语义 mIoU 选出的权重，构建并验收三端
TASK=occ STUDY=work_dirs/occ18 WEIGHTS=best_miou.pth DATA=data/mini_occ18 \
  OUT=build/occ18 bash tools/custom_bev/run.sh all
bash run.sh audit-occ --data data/mini_occ18 --work-dir work_dirs/occ18/occ --build build/occ18

# 本机例子，清单只含场景、时间、划分、相机图像与标定。也可改为自采数据目录
TASK=occ DATA=work_dirs/occ18/images_only SPLIT=val OUT=build/occ18 bash tools/custom_bev/run.sh infer

# 使用已有模型单独部署
TASK=det DATA=/path/to/images_and_calib OUT=build/my_det SPLIT=all \
  bash tools/custom_bev/run.sh infer
```

`TASK` 可取 `both`、`det`、`occ`。验证时 `LABELS=1` 需要相应的真值。OCC 的 `.bin` 每点默认 5 个 float32，自采 4 列点云可设 `LIDAR_DIM=4`。新权重、分辨率、类别顺序、体素配置、插件、GPU 或运行库变化时应重新执行 `all`。

## 选模和验证

新训练默认按验证集的检测 mAP、二值占用 IoU 或分类 OCC mIoU 生成 `best.pth`。使用 `WEIGHTS=best_loss.pth` 可单独验证最低验证损失的模型。新版导出的 `model.json` 含 `selection`，实际导出轮次见 `epoch`。旧权重缺少 `selection` 仍可使用。

混合精度搜索的最终候选可以[按引擎摘要复核逐层误差](quantization/layer_winner.md)。使用 [verify-release](quantization/README.md#从候选到发布) 验收同一个引擎，`performance.md` 会报告每帧从读图到生成预测的耗时分布。以上操作使用本仓库的 C++ 参考实现。

OCC 的 `alignment.json` 在 `voxel_mismatches` 中保留按帧和 ZYX 顺序遇到的前 16 个分歧位置，记录时间戳、体素坐标、GT 和三端分类。GT 为 255 表示未观测，无标签时为 null。分类模型记录第一、第二名的类别与分差，二值模型记录占用概率与阈值的距离。FP32 验收仍检查整个网格，未观测位置的差异也会触发失败。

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
- OCC 的 `model.json.dims` 按 XYZ 记录网格尺寸。`occupied.u8` 是 ZYX 连续布局的类别 ID，当前为 `[16,128,128]`。三分类由 `occ_mode=three` 标识，类别顺序看 `occ_classes`。二值旧模型没有 `occ_mode` 时仍按二值读取。体素中心为 `pc_range[:3] + ([x,y,z]+0.5)*[0.8,0.8,0.5]`。训练标注的 255 表示忽略，网络不会直接输出未知类别。
- 二值 `probability.f32` 是 `[Z,Y,X]` 的 sigmoid 概率，阈值 0.5，对应空闲 0 和占用 1。三分类是 `[3,Z,Y,X]` 的 softmax 概率，对应空闲 0、地面 1、障碍物 2。单体素三类概率在文件中相隔 `Z*Y*X` 个 float32。不能用非零判断障碍物。
- 18 类模式使用 `occ_mode=semantic` 和 `free_id=17`。按 `occ_classes` 读取类别顺序。`probability.f32` 为连续的 `[18,Z,Y,X]` float32 概率，`occupied.u8` 为 `[Z,Y,X]` 的 uint8 类别 ID。0 是其他物体，1 至 16 为各语义类，17 为空闲。255 仅用于忽略标签。推理对全网格取概率最大的类别，无需设置二值阈值。

## 对接现有框架

| 阶段 | 当前训练模型与 C++ 约定 |
|---|---|
| 图像 | 六路全图 OpenCV 双线性缩放至高 256 宽 448，BGR 转 RGB，按训练均值和标准差归一化，FP32 NCHW。关闭原 FlashOcc 的 ROI 裁剪 |
| 标定 | 使用原图内参和相机到当前雷达的外参，支持 `cam2lidar`、`lidar2cam` 或同一时刻的传感器到车体位姿。缩放主点使用 `(c+0.5)*scale-0.5`。针孔模型要求图像已去畸变 |
| 视锥与网格 | 深度 1 至 60 米共 60 层，图像特征高 16 宽 28，XY 为 [-51.2,51.2) 米，步长 0.8 米。Z 为 [-5,3) 米，在池化阶段合成一层，输出 32 通道，OCC 头再预测 16 层 |
| 池化 | `ranks_depth`、`ranks_feat`、`ranks_bev`、`interval_starts`、`interval_lengths` 为一维 int32，按 BEV 格排序。前 3 个的最大长度为 161280，后 2 个为 16384。标定或输入尺寸变化时重算 |
| 检测 | 输出 `reg/height/dim/rot/vel/heatmap`，按名称取绑定。全类别 top 300，分数大于 0.1，单任务圆形 NMS，距离平方阈值 1，最多 100 框。将内部 WLH 和角度还原为 LWH 与 `wrap(-atan2(sin,cos)-π/2)`。原始 height 已为几何中心 Z |
| OCC | 引擎绑定名为 `probability`。二值取 `[1,Z,Y,X]` 做阈值判断。三分类取 `[1,3,Z,Y,X]`，语义占用取 `[1,18,Z,Y,X]`，均沿类别轴 argmax，并列时取较小 ID。C++ 对所有体素解码，不使用标签掩码 |

同帧、同步且外参已对齐到雷达时，推理不依赖全局位姿。nuScenes 转换时用位姿把异步传感器对齐到参考雷达时刻。若车在运动且图像和雷达异步，静态安装外参无法补偿采集间的车体运动。

## 验收范围

1. `export.py` 读取权重和视锥常量，`portable.py` 用 ONNX opset 16 的 Gather、Mul 和 ScatterND 加法定义池化函数。交付给 ONNX Runtime 和 TensorRT 的是同一个 `model.onnx`。中间文件 `trace.onnx` 仅用于转换。
2. `reference.py` 运行原始 MMDetection3D 的测试路径，关闭 TF32，记录图像、池化索引、原始头和解码结果。ONNX Runtime 在 CPU 上运行同一输入，检测后处理使用 MMDetection3D。引擎使用仓库的 CUDA 池化插件，由 C++ 独立从图片和标定构造输入、解码并做 NMS。引擎的五个索引输入必须合法，禁止直接用随机输入跑插件。
3. `validate.py` 核对时间戳、逐元素图像和五组索引，再对三端两两比较。原始张量最大绝对差上限 2e-5，置信度 1e-5，中心、尺寸、yaw 和速度各自的上限为 1e-3（米、弧度或米/秒）。类别和框数一致，按同类中心距离一对一配对。全体素解码结果必须一致。超限会以非零状态退出，需排查报告后再部署。不同设备和模型可能在阈值边界出现翻转。
4. 端间一致性和任务精度分开看。检测按同类、XY 中心距离不超过 2 米、置信度降序一对一匹配，报告 precision、recall 和匹配成功框的误差。该匹配不评价尺寸、Z 或 3D IoU。三端各自另用同一份标签计算 [nuScenes 风格 mAP、NDS 和五项误差](../../README.md#检测评估)。有标注时会比较可用指标，绝对差上限为 1e-4。各端的预测及明细在 `$OUT/det/{pth,onnx,engine}/` 下，汇总见 `$OUT/alignment.json`。二值和三分类 OCC 的合并占用 IoU 只在单帧点云射线标记的已观测位置统计。语义 OCC 按权重记录的掩码统计，默认使用相机可见掩码。未知区域的预测未经真值验证。

三分类和 18 类语义 OCC 以单帧为批次，关闭 TF32 并启用 PyTorch 确定性算法。三端全部体素的 argmax 类别必须相同，包括未观测区域。三分类的任务指标还包含三类 IoU 和 mIoU，仅统计当前扫描的已观测体素。三端对齐验证实现的一致性，不能证明未观测空间预测准确。

18 类语义 OCC 示例在 8 帧上比较了全部 2,097,152 个体素。三端类别差异为 0，概率最大绝对误差约为 2.38e-6。语义 mIoU 排除空闲和并集为零的类别，见 [训练与评估说明](../../README.md)。模型更新或换 GPU、TensorRT 版本后，请在目标机重新构建并验收。

上述入口覆盖 FP32、单帧、单任务检测头、二值 OCC、三分类 OCC 和 18 类语义 OCC。运行 `bash run.sh quantize --help` 查看 FP16、两种原生 INT8 PTQ 和显式 Q/DQ 的[独立构建与验收流程](quantization/README.md)。量化流程共用同一个 C++ 参考程序、插件、单帧输入和评分代码。


## 插件来源

`plugin/` 的 BEVPoolV2 接口和 CUDA 实现沿用 [TRT_FlashOcc](https://github.com/hitumwangli/TRT_FlashOcc) 项目中的池化插件及本地改动。独立构建移除了对原项目 `common.h` 的依赖，保留了源文件中的版权声明和 [Apache 2.0 许可文本](plugin/LICENSE)。训练、导出、编译和验证都无需在同级目录克隆该项目。
