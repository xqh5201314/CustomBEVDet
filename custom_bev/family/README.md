# 六相机 BEVDet 与 FlashOCC

在 CustomBEVDet 根目录运行。训练、生成标签、导出和误差分析放在这里。相邻的 TRT_FlashOcc 只提供已有权重、YAML、融合脚本、编译器、插件和参考引擎。所有新文件都写在训练项目或临时目录。

## 从这里开始

```bash
bash run.sh family list
bash run.sh family train m0 --data data/mini_occ18 --epochs 1 --limit 2 --work-dir work_dirs/m0
bash run.sh family eval m0 --checkpoint work_dirs/m0/last.pth --work-dir work_dirs/m0
bash run.sh family predict m0 --checkpoint work_dirs/m0/last.pth --split val --limit 1 --work-dir work_dirs/m0
bash run.sh family train m0 --resume work_dirs/m0/last.pth --limit 2 --epochs 2 --work-dir work_dirs/m0
```

- 默认优先用 `~/anaconda3/envs/Model-Optimizer/bin/python`，可指定 `FAMILY_PYTHON`。实测环境为 Python 3.10、PyTorch 2.10、CUDA 12.8、OpenCV、NumPy、SciPy、PyYAML、ONNX 1.19、ONNX Runtime GPU 1.22 和 ModelOpt 0.41。检测评分复用本仓库 nuScenes 评分器。当前 Python 没装 nuScenes-devkit 时会调用 `BEV_PYTHON`，默认指向 vad 环境。
- `FLASHOCC_SDK` 或子命令后的 `--sdk` 可指定 SDK 根目录。默认使用同级的 `../TRT_FlashOcc`。用自己的权重或从头训练时，普通 PyTorch 训练和评估可以脱离 SDK。只加载可信的 pth、ONNX、动态库和引擎。
- `--device cpu` 可做小规模 PyTorch 或混合 ONNX 验证。TensorRT 要求 NVIDIA GPU、匹配的 TensorRT 10 与 `build/libtrt_bev_occ.so`。本机用 10.9.0.34。未安装 Python 包时可设 `TENSORRT_ROOT` 指向含 lib 和匹配 Python wheel 的解压目录。
- 原有的 `bash run.sh train` 和 `quantize` 等命令仍用于原来的 MMDetection3D 模型。此处是独立 PyTorch 训练入口，适配已有部署图的结构和命名，不要求安装另一套 MMDetection3D。不能直接互换两套模型的 checkpoint。原流程的图像增强、显式深度监督、自动混合精度搜索、逐层分析和发布打包尚未接入此入口。

## 选模型

下表前七项有本机 FP16 引擎。默认按 `checkpoints/` 下的文件严格加载权重，M1 是例外。输入为六路 256×704 图像，Swin-B 为 512×1408。

| 简写 | 完整名 | 训练及部署约定 |
|---|---|---|
| bevdet | bevdet_r50 | 10 类单任务 CenterHead，128×128，59 个深度采样点 |
| bevdet4d | bevdet_r50_4d | 2 帧检测，当前特征在前 |
| m0 | flashocc_m0 | 单帧，44 个深度采样点，本机另有显式 INT8 引擎 |
| m1 | flashocc_m1 | 单帧，88 个深度采样点，从原始 ONNX 导入 |
| m2 | flashocc_m2_stereo | R50，2 帧立体匹配，SID 深度采样，历史特征在前 |
| m3 | flashocc_m3_swin_stereo | Swin-B，2 帧立体匹配，线性深度采样 |
| panoptic | bevdepth_pano | Panoptic Tiny，18 类语义加实例中心和偏移 |
| joint | bevdepth_pano_joint | 同一份 Tiny 权重输出检测和语义，需进一步联合训练，未提供现成引擎 |

M1 的 `onnx/flashocc-r50/bevdet_fp16_fuse_for_c_and_trt.onnx` 已折叠卷积与 BN。导入器核对节点、名字和维度，再恢复与推理等价的初始化。无法恢复原始 BN 统计和优化器。可运行 `bash run.sh family convert m1 --work-dir work_dirs/m1` 得到 `flashocc_m1.pth`。Joint 构建时在工作目录生成适合这份权重的 D44、双线性采样、±40 m 配置，部署应使用生成的 YAML。

另外 8 项按 SDK 配置实现了可训练的适配版，**没有本地原版权重，也没有验证第三方 checkpoint 或发布引擎兼容性**。这些配置用 `--scratch` 启动，之后显式传入自己的 `--checkpoint`。

| 名称 | 实现 |
|---|---|
| bevdet_multi | 6 个检测任务，36 个原始输出。按 SDK 代码逐任务做旋转框 NMS，含 barrier |
| bevdet_lt_depth | 带相机参数的 BEVDepth 检测，当前帧加 8 个历史槽位 |
| flashocc_4d、flashocc_4d_longterm | 无立体匹配的 2 帧、9 帧语义 OCC |
| panoptic_flashocc | D88 全景配置 |
| bevdet_occ_3d、bevdet_occ_r50_4d_stereo、bevdet_occ_stbase_4d_stereo_512x1408 | 保留 16 层高度的 5D 池化，自建轻量残差 Conv3d 编码器。时序版本按 C×Z 缓存 512 通道 |

```bash
bash run.sh family train bevdet_multi --scratch --data data/mini_occ18 --limit 1 --work-dir work_dirs/multi
bash run.sh family train m2 --trainable all --limit 2 --max-gap-us 8000000 --work-dir work_dirs/m2
```

## 数据与训练

沿用[项目数据格式](../../README.md)。每帧用 `frames.json` 中的 `scene`、`timestamp`（微秒）、`split`、`cams` 和任务真值。标定默认读取根目录的 `calib.json`，可用帧内 `calib` 指定。六个相机的顺序为前左、前、前右、后左、后、后右，键名见 [profiles.py](profiles.py)。输入按 SDK 约定以 BGR 归一化，使用每帧标定构建真实的池化索引。建议使用[车体坐标系样例](../../docs/ego.md)。有 `lidar2ego` 时，池化、时序对齐和真值均使用 Ego 网格。无此字段的旧标定继续使用雷达系。两种坐标系的体素标签不能互换。

- 单帧不需要位姿。时序按场景排序，使用两帧的 `lidar2world` 或当前帧的 `curr2prev` 4×4 矩阵。两者均按原始雷达坐标给出，后者将当前雷达系映射到上一帧雷达系。跨场景、切分、超时或无场景名时清空历史。连续帧缺变换会报错。9 帧模型用最早有效帧补齐历史。训练时按当前参数重算历史并截断历史梯度。评估时每个后端独立滚动缓存。
- 默认最大间隔为 1 秒。现有 mini_occ18 每个场景只有 4 帧，间隔约 6 秒。示例放宽到 8 秒只为覆盖时序代码，不能代表正常帧率的效果。正式验证建议用连续关键帧。
- 检测使用固定的 nuScenes 10 类和项目 JSON 几何中心、长宽高、yaw、vx、vy，缺失的 yaw 和速度会屏蔽对应回归项。输出为当前网格系的框，使用项目现有的 mAP 和 NDS 评分。
- 语义任务需要现有 18 类 NPZ。将 ZYX 标签按物理体素中心采样到 XYZ 200×200×16，范围为 x、y 各 ±40 m，z 从 −1 到 5.4 m。17 是空闲，255 是未知，未知、相机不可见和源范围外的体素不参与损失和 GT 评分。重采样不会产生新的可观测信息。全景训练用同类框中心生成偏移近似监督，没有逐体素实例 ID 时只报告 2 m 中心匹配与语义分数，不报告 PQ。
- 一个优化步骤处理一个六相机帧组。默认微调任务头，`--trainable bev` 同时训练 BEV 编码器，`--trainable all` 训练全网络。`--scratch` 默认训练全网络。使用 AdamW，默认学习率 1e-5，梯度范数裁剪为 5。每轮写 `epoch_N.json` 和 `last.pth`。续训时保持数据根目录、样本顺序、限制数、学习率和间隔一致，`--epochs` 为目标总轮数。
- `predict` 不读取真值。用 `predict.json` 对应序号和时间戳，读取各后端子目录下的框 JSON、语义或实例 NPZ。`eval --save-predictions` 可同时保存预测和 GT 分数。

## 导出、量化和精度对照

```bash
# 以下示例统一用默认 M0 权重。换训练结果时所有命令都要使用同一份 --checkpoint。
bash run.sh family export m0 --fuse --build --work-dir build/m0_fp16
bash run.sh family export m0 --int8 --fuse --build --data data/mini_occ18 --work-dir build/m0_int8
bash run.sh family eval m0 --data data/mini_occ18 \
  --onnx build/m0_fp16/flashocc_m0.onnx \
  --engine build/m0_fp16/flashocc_m0.fused.fp16.engine \
  --engine build/m0_int8/flashocc_m0.qdq.fused.int8.engine \
  --work-dir build/m0_compare
bash run.sh family eval bevdet4d --engine sdk --max-gap-us 8000000
bash run.sh family export m3 --fuse --build --work-dir build/m3_new
```

1. 不加 `--build` 只导出 ONNX。已有图可用 `bash run.sh family build m0 --onnx path/to/model.onnx --work-dir build/new` 编译。使用新目录避免旧引擎混入。索引和区间长度动态，六路相机、分辨率和历史槽数固定。Swin 用 opset 17 原生 LayerNormalization，避免 FP16 对大数值做平方溢出。其他模型用 opset 13。
2. `--fuse` 为支持的二维 OCC 头额外生成 TensorRT 插件图，保留未融合图用于验证。ONNX 含自定义节点。`--onnx` 对普通子图执行 ONNX Runtime，对池化、对齐、拼接与立体代价体使用同一组 PyTorch 实现。它只能验证普通子图和连接。验证插件本身要加 `--engine`，由 TensorRT 10 执行真实引擎。
3. `--int8` 使用 ModelOpt 显式 Q/DQ，折叠卷积与 BN，仅量化图像主干的 Conv2d。默认使用全部训练帧校准，可用 `--limit` 限制，`--fp16-layer img_backbone.conv1` 可重复排除敏感卷积。Swin 的注意力和全连接层保留浮点，INT8 覆盖很小。校准记录写入 `calibration.json`。
4. `eval.json` 同时保存各后端的 GT 指标、相对 PyTorch 的变化、每帧浮点输出 MAE 和最大绝对误差、标签一致率及有效区域一致率。同时传入两种后端时还有 `onnx_to_engine`。例如 `--min-agreement 0.99` 检查每帧全部体素，`--max-gt-drop 0.01` 检查各可用任务指标的绝对下降。失败时保留报告并返回非零退出码。阈值应按模型单独设置。后端共享预处理和解码，未覆盖独立 C++ 图像解码、后处理或端到端延迟。

## 本机验证记录

RTX 3070 Laptop、TensorRT 10.9、mini_occ18 的 8 个验证帧，时间间隔放宽到 8 秒。检测栏为 mAP / NDS，语义栏为去掉空闲类的 mIoU，均以百分数显示。最后一列比较引擎与 PyTorch 的标签，分母依次是全部 5,120,000 个体素和 680,968 个有真值的体素。

| 模型与引擎 | PyTorch GT | 引擎 GT | 标签一致率 全部 / 有效 |
|---|---:|---:|---:|
| BEVDet SDK FP16 | 44.71 / 50.78 | 44.79 / 50.79 | — |
| BEVDet4D SDK FP16 | 39.21 / 44.36 | 39.39 / 44.40 | — |
| M0 新 FP16 | 3.02 | 2.82 | 99.78 / 99.79 |
| M0 新 INT8，两帧校准 | 3.02 | 2.94 | 95.63 / 96.00 |
| M0 SDK Q/DQ INT8 | 3.02 | 3.17 | 77.09 / 93.88 |
| M1 SDK FP16 | 3.62 | 3.62 | 99.86 / 99.90 |
| M2 SDK FP16 | 3.01 | 3.01 | 99.62 / 99.87 |
| M3 SDK FP16 | 2.29 | 2.34 | 87.63 / 88.50 |
| M3 重建 FP16，opset 17 | 2.29 | 2.29 | 99.63 / 99.78 |
| Panoptic Tiny SDK FP16 | 2.64 | 2.63 | 99.97 / 99.94 |

M3 新引擎最差帧为 98.75%，原引擎为 72.63%。新 M3 的混合 ONNX 路径单独验证了 2 帧，一致率 99.97%。其余带权重模型和 Joint 的混合 ONNX 验证覆盖 8 帧。M1 的原始 ONNX 在 CPU 上另测了全部 8 帧，有效体素预测完全一致。

所有配置都用真实样本做过任务头参数更新与 ONNX 导出。M0、BEVDet4D、M2 和 M3 还完成了全网络单步更新。只有 M0 测过新建 INT8 引擎。上述 GT 分数来自迁移的权重和稀疏自制标签。高后端一致率无法证明语义预测正确，尤其是空闲体素占多数时。不可作为 nuScenes 官方分数、训练收敛或量产精度结论。
