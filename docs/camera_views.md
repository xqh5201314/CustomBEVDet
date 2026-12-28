# 单目与多相机统一训练

本阶段覆盖单帧 CustomBEVDet 和 CameraOCC。输入为图像、内参和相机到网格的变换。LiDAR 用于生成训练标签、辅助深度监督和评估。推理只需选中的相机与标定。Sparse4D 和其他时序模型仍按各自的相机配置运行。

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
