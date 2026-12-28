# 量化、敏感层分析与三端验收

在 [CustomBEVDet](../../../README.md) 根目录运行。训练仓库维护模型、精度策略、校准、引擎、对照程序和报告。高性能推理工程通过独立的部署包对接。本目录没有引用或写入其他推理仓库。

## 环境

沿用[基础部署环境](../README.md)，需要 TensorRT 8.5.1.7 的头文件、`libnvonnxparser`、`libnvinfer`，CUDA 11.8、C++17、OpenCV、Eigen3 和 yaml-cpp。默认 GPU 架构为 `sm_86`，可设置 `GPU_ARCH`。原生校准器按 TensorRT 8.5 接口实现。

| 变量 | 本机解释器 | 用途 |
|---|---|---|
| BEV_PYTHON | ~/anaconda3/envs/vad/bin/python | PyTorch 1.9.1、MMDetection3D、评分和敏感层分析 |
| ORT_PYTHON | ~/anaconda3/bin/python | ONNX 1.14.0、ORT 1.15.1 CPU，运行独立 ONNX 前向 |
| MO_PYTHON | ~/anaconda3/envs/Model-Optimizer/bin/python | Python 3.10、nvidia-modelopt 0.41.0、ONNX 1.19.1、onnxruntime-gpu 1.22.0 的 CPU 后端，仅显式 Q/DQ 需要 |

## 构建与复测

```bash
# 语义 OCC，使用一个新的空目录
args=(--task occ --study work_dirs/occ18 --weights best_miou.pth \
      --data data/mini_occ18 --out build/occ18_trial)
bash run.sh quantize "${args[@]}"

# 检测，独立输出目录
bash run.sh quantize --task det --study work_dirs/study --weights best.pth \
  --data data/mini_attr --out build/det_trial

# 针对已有实验重新计算指标，或更换验收阈值
bash run.sh quantize "${args[@]}" --stage report
bash run.sh quantize "${args[@]}" --stage report --max-drop 0.01 --min-agreement 0.95

# 单独打包一个候选引擎
bash run.sh package --out build/occ18_trial --mode fp16 --diagnostic
```

默认按顺序运行全部阶段。若需分步运行，保留其余参数不变。

| 阶段 | 作用 |
|---|---|
| `--stage prepare` | 编译插件、参考程序与 Builder，导出有模块名的 ONNX，生成校准样本，逐层分析并生成量化策略 |
| `--stage build` | 从同一份准备结果构建选定引擎，刷新引擎清单，旧验收状态失效 |
| `--stage verify` | 重新采集 PTH、ONNX、TensorRT 的输入输出，计时、评分和生成报告 |
| `--stage report` | 只读取已有结果并重算指标，可调整验收阈值，无需 GPU |
| `--stage all` | 默认，从准备到报告 |

`--modes fp16 int8_entropy` 只增加这两种候选，始终附带 FP32 基准。仅选 FP32 或 FP16 时不需要训练帧或 ModelOpt。三分类可用 `--task occ --study work_dirs/occ3 --weights best_miou.pth --data data/mini_sweeps`。二值可用 `--task occ --study work_dirs/study --weights best.pth --data data/mini_attr`。评估时可选 `--split val`、`--split test`、`--no-labels`、`--lidar-dim 4`。无标签时仍检查原始输出和预测一致性。

## 精度策略

| 名称 | ONNX 输入图 | 构建和校准 |
|---|---|---|
| fp32 | FP32 | 关闭 TF32，按原严格门限验收 |
| fp16 | FP32 | 允许半精度，浮点归一化优先 FP32 |
| int8_entropy | FP32 | TensorRT IInt8EntropyCalibrator2，INT8 与 FP16 混合 |
| int8_minmax | FP32 | TensorRT IInt8MinMaxCalibrator，INT8 与 FP16 混合 |
| int8_qdq | 显式 Q/DQ | ModelOpt 在 ONNX 上进行 Max 校准，逐输出通道权重、逐张量激活，权重折叠成 INT8 + DQ，保留激活 Q/DQ |

原生 PTQ 通过层名设置 FP16 偏好，TensorRT 可根据可用实现回退。显式路径在 ONNX 量化前选层，Builder 检查 Q/DQ 节点并跳过原生校准器。各路径都保留完整的 BEVPoolV2 运算。报告统计 `layers.json` 中卷积权重的实际类型。融合可能改变卷积数，权重类型不等同于整个网络所有算子和累加器的计算类型。

- 默认从 `frames.json` 按顺序选最多 32 个 train 帧，排除与保留集重叠的时间戳、图像路径及具名场景。使用 `--calib-frames N` 调整。校准只读取图像、相机标定和模型几何，验证集默认使用 val。建议先把训练帧排成覆盖多场景的顺序。
- 原生 PTQ 按帧计算五组真实索引。校准采用固定的最大样本形状，补齐的区间长度为零，CUDA 池化内核会跳过。正式推理和 Q/DQ 校准均使用实际动态长度。缓存按算法、ONNX、校准内容、策略、插件与 Builder 摘要隔离，`timing.cache` 只缓存 TensorRT 策略计时。
- `--probe-frames 4` 从上述训练样本中等间隔取帧。在校准集合统计每层输入绝对峰值，随后一次只改变一个卷积的权重与输入激活，用对称 W8A8 模拟量化再还原。比较最终原始张量的相对 L2 误差，先跨输出头取均值，再跨帧取均值。另记录最大绝对差及 OCC 全体素类别变化率或检测 heatmap sigmoid 的平均绝对误差。这是逐层扰动排序，不能直接相加推算实际精度损失。
- `--scope backbones` 允许图像主干和部分 BEV 残差层量化。首层、Neck、深度分支、BEV 首个卷积及降采样支路、各输出头默认保护。默认再保护候选中相对 L2 最高的 3 层。可用 `--scope image`、`--scope all`、`--protect-top 5` 或 `--protect '^bev_encoder\.stages\.0\.'` 对比。更换策略使用新的输出目录。选择 all 时只有手动、排名和 Softmax 等精度约束保留，适合做消融实验。
- 模型导出时把 PyTorch 模块名暂存到卷积输入标记中，在 ONNX 转换阶段恢复到卷积节点并删除标记。新增未识别模块默认保护。两种 PTQ 共享 `policy.json`。

## 报告与门限

打开 `index.html`，按引擎切换三端误差、逐类结果、权重类型。可按模块名和保护策略筛选敏感层。机读文件为 `comparison.json`、`summary.csv`、`sensitivity.json`、`sensitivity.csv`。每个模式目录另有 `alignment.json`、`manifest.json`、`layers.json`。校准和验证的中间文件包含图像张量和标签，建议保留在本地。

三端逐帧核对时间戳、图像和五组索引。PTH 使用真实 MMDetection3D 预测作为基准。ONNX 在 CPU 上用可移植 ScatterND 函数，TensorRT 加载原生插件。主要比较口径如下。

- FP32 继续使用 [validate.py](../validate.py) 的严格检查，包括输入逐元素一致、原始张量最大误差 2e-5、离散 OCC 标签零差异和检测框匹配误差。
- 低精度报告区分输入完整性、推理差异、对真值评分。没有显式精度门限时为 `review`，不会宣称精度验收通过。任何输入不一致、非有限输出、C++ 体素解码不一致等仍会报错。
- `--max-drop 0.01` 表示相对 PTH 的指标绝对下降最多 1 个百分点。OCC 检查有定义的 mIoU 与合并占用 IoU，检测检查可用的 mAP、NDS 和自定义 NDS。`--min-agreement 0.95` 要求引擎与 PTH 一致率至少 95%。二者都用于引擎与 PTH 的对比，任一模式失败会返回非零。示例数值只用于说明参数。
- 检测一致率用同帧、同类、XY 中心距离小于 0.5 m 的一对一匹配 F1，与针对真值的检测评估分开。OCC 报告全网格和有效掩码内两种一致率，有标签时门限用后者。多类 OCC 在类别轴取 argmax，二值用 0.5 阈值。
- PTH 性能采样运行相同权重的导出前向，已将原始输出与 MMDetection3D 核对。计时含主机到设备、网络前向、原始输出回传，排除图片读取、几何准备、磁盘写入和后处理。默认逐帧预热 2 次、计时 5 次，可改 `--warmup` 和 `--repeats`。P50 为中位数，P95 取最近秩，帧率按平均毫秒数换算。CPU 的 ONNX 时延与 GPU 时延不能直接解释为量化加速比。

## 从 GT 到逐层数值的检查

在已有的 `quantize` 输出上执行。任务、权重文件名、相机顺序和精度选项来自该实验。权重可以是这个工程的 `.pth` 或 `.pt` checkpoint，需要包含模型配置和状态字典。运行前会核验权重、数据清单、导出文件、引擎、插件和相关校准文件的哈希。

```bash
bash run.sh audit-layers --out build/quant_det --study work_dirs/study \
  --data data/mini_attr --frames 2
bash run.sh audit-layers --out build/quant_occ18 --study work_dirs/occ18 \
  --data data/mini_occ18 --frames 2
```

1. **发布端对 GT**。从指定数据集重新生成标注和输入，在整份 `--split val` 上依次运行原始 MMDetection3D、FP32 ONNX、可用的 Q/DQ ONNX 和所选的原始 TensorRT 引擎。检测用当前数据集的 mAP、NDS 和自定义 NDS。语义 OCC 在配置的掩码内算排除 free 的 mIoU 和合并后的占用 IoU。这组实验的语义标签为项目构造的体素标注，精度受标签质量影响。评估需要标注，训练集校准帧不参与评分。
2. **发布端之间**。逐帧检查时间戳、预处理后的图像、五个几何索引、各输出头和解码结果。检测一致率是同类别框在平面中心距离小于 0.5 m 时的一对一匹配 F1。OCC 一致率只统计有标注的有效体素。高一致率只能说明复现了基线预测。
3. **中间特征**。标签只定义最终任务的正确答案。使用同一 checkpoint、同一图像和索引的 PyTorch FP32 导出前向作为参照，另核对它与原始模型的最终输出。抓取全部具名卷积、折叠 BN 后且激活前的结果、残差和、激活、缩放、深度分支、BEVPool、融合与任务头等共有浮点节点。排除常量、权重、形状计算和整数索引。按图中的张量名、模块名、算子和形状对齐，无法对应的节点会报错。检测为 195 个节点，包含 89 个卷积，OCC18 为 178 个节点，包含 77 个卷积。
4. **相邻步骤**。分别看 PyTorch 到各版本、FP32 ONNX 到 Q/DQ ONNX、对应 ONNX 到 TensorRT，以及 FP32 TensorRT 到各低精度 TensorRT。同一个 Q/DQ ONNX 内还测量了每个激活量化前后的变化。本次每个模型有 56 处。Conv 输出误差包含上游误差，定位嫌疑层后可结合 `sensitivity.csv` 做单层保护消融。
5. **诊断干扰**。TensorRT 8.5 的发布引擎会融合、重排或消除中间结果。工具在临时目录用同一 ONNX、精度策略、插件和训练校准输入新建多输出引擎。隐式 INT8 在诊断图上重新校准。额外暴露节点会改变融合和精度选择，ORT 优化也可能变化。报告同时给出发布和诊断版本的输出差异、卷积权重类型、融合名称与引擎哈希。逐层值是诊断图的实测值。发布模型精度以第 1 步为准。

默认对首尾两帧逐层比较。用 `--frames 0` 遍历全部验证帧，或用 `--modes fp16 int8_qdq` 选子集，始终包含 FP32。可通过 `--output` 指定独立报告目录，避免覆盖其他实验。中间特征逐帧清理，发布模型的整套验证输出在运行期间暂存。当前 mini 配置建议临时目录至少有 10 GB 可用空间，更大数据集请通过 `TMPDIR` 指向容量充足的磁盘，避免并行跑多个任务。

### 报告与判定

打开 `<实验目录>/layer_audit/index.html`。先核对 GT 指标和发布输出，再选择“发布与诊断输出”检查诊断干扰，最后按相对 L2 排序或按前向顺序查找误差起点。

| 文件 | 内容 |
|---|---|
| `production.csv`、`production.json` | 整个验证集的真实模型评分、每个输出头差异、各对比路径和解码统计 |
| `layers.csv`、`frames.json` | 每组对比的逐层汇总及逐帧原始统计，含相对 L2 最大的帧和时间戳 |
| `mapping.json`、`audit.json` | 图节点、张量映射、阈值、发布和诊断引擎的卷积权重类型与哈希 |
| `status.json` | `passed`、`review`、`failed` 或执行未结束的 `incomplete` |

相对 L2 为误差向量范数除以参考向量范数，分母下限为 1e-12。SQNR 为信号与误差能量比的分贝值。报告取逐帧最大绝对误差、最大相对 L2、最低余弦相似度和最低有限 SQNR，MAE 取帧均值。两侧全零时余弦记为 1，单侧全零时记为 0。

FP32 发布端沿用原有严格判定。中间特征和诊断末端默认要求每帧相对 L2 不超过 `1e-4` 或最大绝对误差不超过 `2e-5`，相对阈值可通过 `--fp32-rel-l2` 调整。低精度可用 `--max-rel-l2`、`--min-cosine` 检查特征、激活舍入和诊断末端，用 `--max-drop`、`--min-agreement` 检查发布模型的任务指标下降量和预测一致率。误差下降量和一致率均用 0 到 1 的小数。未配置的检查组保持 `review`，超限写入 `failed` 并以非零状态退出。输入、身份或数值完整性检查报错会终止并写入 `failed`。未正常结束的进程可能留下 `incomplete`。逐层报告独立于原有 `quantize` 和打包状态。

## 自动混合精度搜索

在同一套验证帧上重新构建 INT8 发布引擎，逐步把敏感卷积回退到 FP16。搜索以 PyTorch FP32 的任务指标为精度基准，对达标引擎再做多轮延迟测试。前置步骤为 `quantize` 和带标注的 `audit-layers`。搜索固定使用 `val`，校准和单层敏感度来自 `train`，保留独立的 `test` 做最终评估。

```bash
# 只检查模型、审计报告、验证集和策略，并预览候选，不启动 GPU
bash run.sh search-mixed --out build/quant_det --study work_dirs/study \
  --data data/mini_attr --steps 0 4 16 40 --plan-only

# 检测
bash run.sh search-mixed --out build/quant_det --study work_dirs/study \
  --data data/mini_attr --steps 0 4 16 40 --refine 3 \
  --max-drop 0.005 --min-retention 0.95 --min-agreement 0.90

# 18 类语义 OCC
bash run.sh search-mixed --out build/quant_occ18 --study work_dirs/occ18 \
  --data data/mini_occ18 --steps 0 4 16 40 --refine 3 \
  --max-drop 0.005 --min-retention 0.95 --min-agreement 0.97
```

默认读取 `--out` 下的 `layer_audit`，也可传 `--audit 其他审计目录`。默认输出在 `<实验目录>/mixed_search/`。对已有搜索使用新的 `--output` 目录。中断后用原参数追加 `--resume`，程序会检查搜索计划、引擎哈希、策略和评分记录，重新计算参考模型并复测入围引擎。已生成推荐包的实验保留原结果。

### 每轮如何选择和验收

1. **排序**。保留初始策略保护的所有卷积。按 TensorRT 检查器的融合名称匹配源发布引擎实际使用 INT8 的卷积。将 `sensitivity.json` 中单层扰动的相对 L2 和 `layer_audit/audit.json` 中相对 PyTorch 的逐层相对 L2 分别换算为百分位，数值越高越优先保护。综合分为 `(1-w) × 扰动百分位 + w × 逐层百分位`。权重 `w` 取 `--layer-weight / (1 + 诊断输出相对 L2 偏移)`，初始参数默认为 0.5。诊断卷积未使用 INT8 时，逐层权重再减半。
2. **构建**。各量化方法分别排序。默认使用审计覆盖的全部 INT8 方法，也可用 `--modes int8_minmax int8_qdq` 等选子集。`--steps` 表示相对源策略累计新增的保护层数，默认 0、4、12、24、40。始终从原策略重建 0 层对照组。超大步数会截断以预留至少一个 INT8 候选。Entropy 和 MinMax 每次在原训练帧上校准，ModelOpt 每次重新生成 Q/DQ ONNX 并用 ORT 推理。每个候选都用原构建器重新生成无中间观测输出的发布引擎。
3. **实际精度和 GT**。每轮核对图像、索引、时间戳、解码和引擎检查器。检查指定回退的卷积是否实际使用 Half 权重，保护层不能仍为 INT8，且至少一个卷积须为 INT8。保留具体融合名称和权重类型。权重类型无法说明整个算子内部的累加精度。用完整验证集比较检测 mAP、NDS、NDS_custom，或 OCC 的 mIoU、占用 IoU 等可用指标。每项须同时满足 `候选值 ≥ 基线值 - max_drop` 和 `候选值 ≥ 基线值 × min_retention`。另检查与 PyTorch 的检测框 F1 或有标注体素的一致率。任何一项不满足就淘汰。默认绝对损失上限为 0.005，保留比例为 0.95，一致率下限为检测 0.90、OCC 0.97。这些是样例搜索门限，不代表业务上线要求。
4. **细搜**。初始候选全部跑完后，在首次测速最快的达标方案附近选择相邻档位的中点，优先试较少的保护层数。如果全都未达标，优先从违反条件少且一致率高的量化方法继续增加保护层。默认最多增加 3 次构建。`--refine 0` 只运行初始档位。搜索覆盖排序后的部分组合，最快结果仅适用于已测试候选和本机环境。
5. **复测与交付**。按 `--rounds 2` 正反序交替复测所有入围引擎和 FP32、可用的 FP16 基线。每帧 `--warmup 3` 次，正式 `--repeats 10` 次，复测时再次核对 GT 和一致率。计时覆盖数据上传、引擎执行及输出回传，排除图像解码、后处理和文件读写。按合并复测样本的 `--objective p50_ms` 选择最小值，可改 `p95_ms` 或 `mean_ms`。入选后只保存候选与评分。显式传入 `--diagnostic` 可另生成诊断包。若全部淘汰，保留报告，返回非零状态和 `no_feasible_candidate`，不生成推荐包。

多个策略可能构建出相同的发布引擎。对于 SHA-256 相同的达标引擎，先核对 GT 分数和一致率相同，再汇总复测样本计算延迟，避免同一个引擎因计时波动获得多次入选机会。报告中保留各策略的单独复测延迟和合并计时来源。

### 结果文件

| 路径 | 用途 |
|---|---|
| `index.html` | 离线报告，可按量化方法筛选，点击散点或表格行查看回退层和淘汰原因 |
| `plan.json`、`ranking.csv`、`refinements.json` | 输入版本、初始计划、分项排名、实际追加的细搜策略 |
| `production.json`、`progress.json` | 重新计算的基线和已完成试验的首次测速与评分 |
| `trials/<方案>/` | 每次的 `policy.json`、`precision.json`、ONNX、发布引擎、构建日志和三端 `alignment.json` |
| `summary.csv`、`search.json`、`timings.json` | 选优总表、完整搜索结果和每轮计时样本 |
| `best.json`、`diagnostics/*.zip` | 达标候选中的最优策略、门限、引擎路径、校验值和可选诊断包 |

搜索开始时严格检查 FP32 的 PyTorch、ONNX 和 TensorRT 输出。OCC 搜索将 CPU 验证进程的 `BEV_ORT_THREADS` 固定为 1，降低并行累加引入的波动，原有 FP32 门限保持不变。该设置不影响 TensorRT 测速。基线不通过时查看 `logs/failed_alignment_fp32.json`。如果构建或输入完整性检查失败，先处理原因，再用 `--resume` 继续。

多次构建会保留候选模型，需要有足够的磁盘空间。可用 `TMPDIR` 指定临时目录。源实验文件保持不变，搜索过程中不会写入外部高性能推理工程。

## 从候选到发布

`quantize` 的 `passed` 表示选定的精度检查通过。`search-mixed` 的 `passed` 表示找到了满足搜索条件的候选。二者都可以用于定位差异，正式交付另用 `verify-release` 评估冻结的引擎。

### 对搜索胜出的实际引擎做逐层复核

```bash
bash run.sh audit-layers --out build/quant_occ18 --winner build/quant_occ18/mixed_search \
  --data data/mini_occ18 --study work_dirs/occ18 --frames 0
```

程序复核搜索计时和策略，再用获选的原始引擎重算 GT 评分。报告 `mixed_search/layer_audit/index.html` 将原始输出误差、插桩前后的输出偏差以及独立诊断图的中间层误差分开显示。旧版搜索缺少历史数据文件摘要，报告会标为 `legacy`。详见[输入与可观测范围](layer_winner.md)。

### 用已有引擎复测

每次为 `--output` 指定新目录。命令只重编译本仓库的 C++ 参考程序，使用选中引擎和原插件。在同一批数据上重新运行 checkpoint、对应的 ONNX 和引擎，逐帧核对预处理、六个检测头或 OCC 概率、解码结果和 GT。QDQ 候选使用该策略量化后的 ONNX。原搜索目录及历史分数保持不变。

```bash
# mini 只有 train 和 val，诊断包始终标记为 review
bash run.sh verify-release --out build/quant_det/mixed_search \
  --study work_dirs/study --data data/mini_attr \
  --policy configs/release_det.example.json --diagnostic --output build/check_det

bash run.sh verify-release --out build/quant_occ18/mixed_search \
  --study work_dirs/occ18 --data data/mini_occ18 \
  --policy configs/release_occ18.example.json --diagnostic --output build/check_occ18

# 正式示例，使用独立 test 和已确定的项目门限
bash run.sh verify-release --out build/my_quant --mode fp16 \
  --study work_dirs/my_project --data data/my_project \
  --policy configs/my_release.json --output build/release_001

# 在原始数据和权重仍可访问时，再次核验并打包
bash run.sh package --out build/release_001 --mode fp16
```

普通量化目录需要 `--mode`。混合精度搜索目录省略该参数，程序从 `best.json` 定位胜出引擎并核对 SHA256。缺少新版证据的旧评分不能直接打包。完整的旧实验仍可通过上述命令重新采集。单独重算量化报告时需先运行新版 `quantize --stage verify`，再使用 `--stage report`。切换解码器版本时建议新建实验，旧的搜索进度不能直接续跑。

### 设置验收门限

[检测示例](../../../configs/release_det.example.json) 和 [18 类 OCC 示例](../../../configs/release_occ18.example.json) 用于演示拒绝条件，项目没有内置业务合格线。正式使用前先按任务确定门限，锁定模型与策略，再运行独立测试。所有分数均用 0 到 1 的比例，`0.005` 代表 0.5 个百分点。

| 配置 | 判定方式 |
|---|---|
| `min_gt` | PTH、ONNX、Engine 各自都必须达到的绝对下限，必填且大于零 |
| `max_drop`、`min_retention` | ONNX 和 Engine 对 PTH 的最大绝对下降量、最低保留比例 |
| `min_agreement` | 三端两两比较。检测按同类且 XY 距离小于 0.5 米的一对一匹配 F1，OCC 仅计算已观察体素 |
| `max_decoded` | 检测任务对匹配框逐项约束置信度、三维中心和尺寸。监督 yaw 或速度时还需对应的弧度、米每秒上限 |
| `min_frames`、`min_scenes` | 有标注的 test 最少帧数及具名场景数 |
| `max_p95_ms` | 检查 H2D、执行和 D2H 三项合计的 P95，排除图像预处理、解码和文件读写 |
| `max_e2e_p95_ms`、`max_e2e_p99_ms` | 可选。检查从读取图像到生成预测的完整单帧 P95 和 P99，单位为毫秒 |
| `max_device_delta_mib` | 可选。引擎加载前与逐帧推理后设备空闲显存的最大下降量。受其他 GPU 进程影响，不能表示进程内存峰值 |

`min_gt` 的检测字段为 `mAP` 加 `NDS`，适用标签不完整时可以明确选择 `NDS_custom` 替代 `NDS`。二值 OCC 使用 `occupied_iou`，三分类增加 `miou`、`obstacle_iou`，18 类使用 `miou` 和 `occupied_iou`。缺失指标、非有限值或错误的任务字段会阻止正式发布。

同一份 `frames.json` 在量化前就应包含 train 和带标签的 test，有 val 时单独划分。test 不得参与训练、校准、选模、搜索和调门限。程序检查跨集合场景、时间戳和图像内容重复。实际使用历史仍需由数据管理流程确保。mini 的 8 帧 val 不能改名充当独立 test。

### 端到端计时

`verify-release` 使用 C++ 的 `--profile WARMUP REPEATS`。默认预热 3 轮，测量 10 轮。每轮按相同顺序逐帧读取整个指定集合，每次重新读取图片和标定、准备几何索引并生成预测。最后一轮额外保存该轮的数值对齐样本。模型加载、初始化、设备空闲显存采样和结果写盘在计时区间外。重复读取可能命中文件缓存。

| 产物 | 用途 |
|---|---|
| `performance.md`、`performance.json` | 设备、引擎摘要、轮数、各阶段及整帧的均值、P50、P95 和 P99 |
| `<精度>/<任务>/cpp/profile.csv` | 每次的轮次、帧序号、时间戳、八段耗时、推理与整帧耗时和显存采样 |
| `<精度>/<任务>/cpp/profile_memory.json` | 加载前后设备空闲显存、设备总量及 TensorRT 上下文需求 |
| `comparison.json` | 与验收记录绑定的实测样本，打包时按样本重新检查时长与门限 |

整帧取从读取到预测的墙钟时间，再对所有帧取分位数。各阶段的 P95 不能相加得到整帧 P95。H2D 后同步以分开计时，TensorRT 使用同步执行，反映单帧串行参考路径。设备空闲显存受其他进程影响，I/O 缓冲区容量和上下文需求也不能直接相加推算进程峰值。

`quantize` 和 `search-mixed` 沿用 `--bench`，对同一帧已准备好的输入重复测量传输和执行。正式选型时需另看完整帧延迟，并在目标硬件和真实输入上复核尾延迟。8 帧各测 5 轮只有 40 个样本，此时 P99 是最大样本值。

### 解码与证据

Python 和 C++ 统一按 FP32 分数降序、类别与网格组成的扁平索引降序选取候选，并在圆形 NMS 保留这一顺序。每次检测验证还将引擎本身的原始头交给 Python 复解码，核对 C++ 输出数量、类别、顺序及各监督字段。`engine_decode` 记录每项最大误差，分数容差 1e-7，其余字段容差 1e-5。此项检查在混合精度下也执行，独立于不同后端之间的量化误差。

`status.json` 记录发布状态，`comparison.json` 和 `alignment.json` 记录对齐、逐项门限及失败原因。只有通过独立验收的结果才生成 `deploy/<任务>-<精度>.zip`。诊断模式在 val 对齐通过后可生成带 `-diagnostic.zip` 后缀的文件，`deployment.json` 中始终为 `acceptance=review`。诊断命令成功仅表示诊断完成。

打包前复核权重、清单、评估所用图像和标定、任务标签、ONNX、引擎、插件、视锥文件、元数据、门限和评分。打包后复核 ZIP 中的文件摘要。摘要用于检测实验混用和文件变动，不提供发布者身份认证。本地报告含数据和权重路径，请只交付 ZIP。包内含引擎、模型元数据、视锥常量、池化插件、插件许可及 `deployment.json`，不含样本或 checkpoint。

当前输入为 FP32 全图 RGB NCHW 和五个动态 INT32 索引，输出为 FP32 概率或六个检测头。18 类概率布局为 BCZYX，类别 17 为空闲。消费方应按 `model.json` 读取图像分辨率、类别顺序和坐标，按名称绑定。若目标框架已有同名插件，先检查序列化字段和版本，再决定加载哪一份。使用 FP16 图像绑定、ROI 裁剪或直接读取类别 ID 的运行时需要另做适配。更换 GPU 或 TensorRT 版本时在目标环境重新构建并验收。


## 本机样例

本次在 RTX 3070 Laptop GPU 上使用 `data/mini_attr` 的第 8 轮检测权重和 `data/mini_occ18` 的第 23 轮语义 OCC 权重。两组各用 32 帧校准，4 帧逐层探测，8 帧验证。下表延迟为主机输入到主机输出的 TensorRT P50。检测一致率为框匹配 F1，OCC 一致率按相机掩码内 170,887 个体素计算。

| 引擎 | 检测 ms | 检测一致率 | 语义 OCC ms | OCC 一致率 | 语义 mIoU | 合并占用 IoU |
|---|---:|---:|---:|---:|---:|---:|
| FP32 | 20.77 | 100% | 22.77 | 100% | 5.06% | 19.17% |
| FP16 | 8.44 | 94.50% | 11.57 | 99.95% | 5.06% | 19.15% |
| INT8 Entropy2 | 6.51 | 54.00% | 9.62 | 96.24% | 5.07% | 18.52% |
| INT8 MinMax | 6.45 | 89.50% | 9.65 | 96.22% | 5.16% | 18.65% |
| INT8 Q/DQ | 6.90 | 88.50% | 10.01 | 96.30% | 4.90% | 19.78% |

检测基准 mAP 约为 0.00116%，语义 OCC 的 mIoU 也很低。样本小、权重未充分训练，不宜根据微小指标差异认定精度提升。原生 PTQ 的每个引擎实测有 58 个 INT8 卷积权重，显式 Q/DQ 为 60 个。当前实验没有设定低精度上线门限。结果保存在本机 `build/quant_det` 和 `build/quant_occ18`，不随源码提交。
