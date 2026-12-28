# 单目与多相机统一训练

本阶段覆盖单帧 CustomBEVDet 和 CameraOCC。输入为图像、内参和相机到网格的变换。LiDAR 用于生成训练标签、辅助深度监督和评估。推理只需选中的相机与标定。Sparse4D 和其他时序模型仍按各自的相机配置运行。

## nuScenes mini 实测

使用全部 404 个连续关键帧，按场景切分为 323 帧训练、81 帧验证。验证场景为 `scene-0103` 和 `scene-0916`。两组都只对 `CAM_FRONT` 范围内的标签和前视深度做监督。六相机组额外输入其余五路图像，因此本实验衡量它们对前视任务的帮助，无法衡量环视覆盖收益。

| 第 8 轮 | BEV mAP | NDS | 三类 mIoU | 障碍物 IoU | 地面 IoU | 空闲 IoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 单目 | 0.975% | 4.061% | 35.943% | 4.309% | 21.567% | 81.953% |
| 六相机 | 0.531% | 4.062% | 35.255% | 4.147% | 21.969% | 79.650% |

![同一验证集上的前视检测与占用曲线](views404_curves.png)

[查看逐轮指标、各类别 AP 和混淆矩阵](views404_metrics.json)

- 四组均使用 ImageNet 初始化的 ResNet-50、256 × 448 图像、batch size 4、种子 42 和 AMP。AdamW 学习率 0.0002，前 81 步预热，随后余弦退火。关闭图像和 BEV 随机增强，逐组执行 648 次有效优化，未跳步。六相机 OCC 训练曾中断，通过数据指纹校验后从完整轮次恢复。
- Ego 网格的前向范围为 0 至 51.2 米，横向为 −25.6 至 25.6 米，步长 0.4 米。检测 Z 范围为 −5 至 3 米。OCC 的 Z 范围为 −1 至 5.4 米，共 16 层。检测分数下限为 0.03。验证集前视网格内 862 个标注框，按类别距离筛选后 826 个框进入 nuScenes 风格评分。评估的 6 个类别中，只有汽车 AP 大于零，单目 5.85%，六相机 3.19%。此处 mAP 和 NDS 不能与官方全视野榜单直接比较。
- 三分类 OCC 使用空闲、地面、障碍物，损失权重为 1、6、20。训练阶段最多融合 3 个历史关键帧，加入动态目标补偿和地面补全。单帧占用体素从 293,332 个增至 438,697 个。验证只使用当前帧点云和拟合地面，两个模型按完全相同的 2,523,785 个已观测体素评分。
- 按验证 mIoU 选轮时，两组均在第 1 轮达到最高值，分别为 37.259% 和 38.325%。此时障碍物 IoU 只有 2.090% 和 1.777%。单目障碍物 IoU 最高为第 8 轮的 4.309%，六相机最高为第 2 轮的 4.376%。应同时检查各类 IoU 和误检漏检，尤其是稀疏障碍物。

当前结果显示了小样本训练的局限。仅两个验证场景、一个随机种子，且存在严重类别不均衡。两组检测和障碍物识别精度都很低，无法据此判断哪种相机布局更适合量产。

## 复现四组实验

在项目根目录使用原来的 `vad` 环境和 CUDA。已准备好 `data/mini_full_ego` 时可直接执行以下命令。首次导出见[全部关键帧的准备步骤](mini_full.md)。本实验使用几何地面拟合，无需下载 lidarseg。

```bash
bash run.sh train-views data/mini_full_ego work_dirs/views404 8
bash run.sh compare-views --data data/mini_full_ego --root work_dirs/views404 --out build/views404
```

四次训练顺序执行，输出目录为 `work_dirs/views404/{det,occ}/{mono,six}`。脚本拒绝覆盖已存在的训练。完成后打开 `build/views404/index.html`。页面可离线运行，包含当前轮次全部验证帧、检测阈值、朝向、占用投影、逐轮曲线和各类 AP。调整显示阈值只影响绘图。原始指标及数据指纹保存在 `comparison.json`。默认比较最后一轮。可追加 `--epoch 5 --out build/views404-e5` 检查相同的第 5 轮。

报告会重新计算数据指纹，检查相机顺序、实验配置与帧号，核对两组 OCC 真值和未知掩码逐体素相同，最后从指定轮次的快照重算检测和占用指标。数据移动后可显式传入新的 `--data` 路径，内容必须一致。WSL 下并行读取 Windows 挂载盘若发生短读，可将数据复制到 Linux 文件系统，再从上一个完整轮次恢复。

```bash
bash run.sh train --resume work_dirs/views404/occ/six/latest.pth \
  --work-dir work_dirs/views404/occ/six --data data/mini_full_ego
```

## 自采数据只要一份清单

继续使用 [Ego 数据格式](ego.md)。相机名称来自 `frames.json` 的 `cams`，并与 `calib.json` 中的名称一一对应。无需生成额外的单目清单。只有一台相机时可以只保留它的文件和标定。

- `--cameras` 按指定顺序选取一路或多路图像和对应标定，名称必须唯一且每帧可用。新配置也可以直接设置 `cameras`。
- `--supervision-cameras` 选择输入相机中的一部分来定义目标视野。显式选择输入时默认使用全部已选视野的并集。两份前视配置把监督固定为 `CAM_FRONT`，换名称时需同时指定两个参数。
- 旧配置省略这两项时仍要求每帧相机集合一致，并保留旧的全网格标注方式。验证、推理及续训从权重恢复选择，拒绝改变相机顺序或监督范围。
- 在相机原图上投影框中心及体素中心。要求相机深度为正且投影落在图像内。这是几何视野测试，遮挡仍会影响可见性。检测真值和预测按相同规则筛选。二值与三分类 OCC 在历史融合后将视野外标签设为 255，并把权重置零。18 类语义 OCC 使用 `camera` 掩码时，按所选相机重新计算带遮挡的可见性。
- 原生单帧模型支持不同相机数。各视角先统一缩放到配置给定的图像尺寸。特征、内外参和深度标签保持同一相机顺序。未选为监督来源的深度图整张标为忽略。

以下命令可单独训练一组，或用同一份数据检查输入。自采数据只有单帧点云、无相对位姿时，可用 `configs/occ_ego.py` 和对应的网格配置，省去历史融合。

```bash
bash run.sh check --task det --config configs/front_det.py --data data/mini_full_ego \
  --cameras CAM_FRONT --work-dir build/front-check
bash run.sh check --task occ --config configs/front_occ.py --data data/mini_full_ego \
  --training-preview --no-augment --index 7 --work-dir build/front-labels
bash run.sh train --task det --config configs/front_det.py --data data/mini_full_ego \
  --cameras CAM_FRONT_LEFT CAM_FRONT CAM_FRONT_RIGHT --supervision-cameras CAM_FRONT \
  --epochs 8 --record-val --amp --work-dir work_dirs/front3
```

## 单目推理和评估

`best.pth` 由检测 mAP 或三类 mIoU 选择。关注障碍物时可读取 `best_obstacle_iou.pth`。`latest.pth` 保存最后一轮的训练状态。以下示例直接使用最后一轮，与默认对比页对应。

```bash
bash run.sh eval --task det --checkpoint work_dirs/views404/det/mono/latest.pth \
  --data data/mini_full_ego --work-dir build/eval-front
bash run.sh predict --task occ --checkpoint work_dirs/views404/occ/mono/latest.pth \
  --data data/mini_full_ego --split val --work-dir build/predict-front
```

三分类输出 `predict_voxels/*.npz` 中，`prediction` 为 ZYX，`probability` 为 CZYX，`mask_fov` 为 ZYX 布尔值。保留未裁剪输出用于数值对齐。实际使用时对 `~mask_fov` 置 255 表示未覆盖，不得当成空闲。掩码只表示几何范围，不能代替由传感器实际观测生成的真值掩码。独立检测评分请传 `bash run.sh score --settings .../settings.json`，以便复用相同网格和视野。
