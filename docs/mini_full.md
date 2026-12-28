# mini 全部连续关键帧的三分类 OCC 对照

这组实验比较同一批图像采用两种监督方式的效果。模型均只看当前帧六路图像和标定。单帧组仅用当前激光扫描生成空闲、地面和障碍物，多帧组在训练时加入历史观测、跟踪框运动补偿及地面插值。验证使用相同的单帧标签，历史点不会进入验证输入或真值。

## 数据与划分

在 CustomBEVDet 根目录运行。已生成的本地数据放在 `data/mini_full_ego`，目录结构仍是 `frames.json`、`calib.json`、`cameras/`、`lidar/`。自采车沿用[简化数据格式](ego.md)与[连续帧说明](dense_occ.md)。

仅首次从原始 mini 导出时执行下面的命令，目标目录应为空。这里的 `--per-scene 0` 表示保留全部关键帧。各帧已连续保存在同一清单，直接使用相邻的 `lidar2world` 建立相对位姿，不重复拷贝历史扫描。

```bash
bash run.sh export-ego --source ../VAD/data/nuscenes --data data/mini_full_ego \
  --per-scene 0 --boxes --poses --lidarseg-root data/lidarseg_mini
bash run.sh audit-dense --data data/mini_full_ego --index 20 --work-dir build/mini_full/labels
```

| 项目 | 训练 | 验证 |
|---|---:|---:|
| 独立场景 | 8 | 2 |
| 参考帧 | 323 | 81 |
| 图像 | 1,938 | 486 |
| 使用过历史的参考帧 | 315 | 0 |
| 历史扫描被引用次数 | 921 | 0 |

验证场景为 `scene-0103` 和 `scene-0916`。全量样例的间隔中位数约 0.50 秒，选取同场景、同切分、最近 2 秒的至多 3 次过去扫描。该样例覆盖 mini 的 404 个关键帧，不含关键帧之间更高频的非关键扫描。原始 nuScenes 数据仅用于转换。

在无增强的训练集上，三分类已观测的地面与障碍物体素由 1,791,941 增至 3,147,696。当前观测保持原样，新增静态历史 1,172,120、跟踪目标 64,251、地面补全 119,384。单独留出最近的历史扫描做复核时，重叠位置的类别一致率分别为 92.13%、98.86%、94.22%。这些统计只覆盖被留出扫描再次观测到的位置。

若还要生成 18 类语义 OCC 标签，使用以下命令。它们与三分类训练独立，本次两组实验都没有使用 18 类体素训练。

```bash
bash run.sh prepare-occ --config configs/occ_ego_dense.py --data data/mini_full_ego --no-poisson
```

## 同条件训练

使用相同的 ImageNet ResNet-50 初始化、相机顺序、FlashOCC 图像及 BEV 增强、深度损失、类别权重和优化器。每组 12 轮，每轮 81 个批次，最后一个批次含 3 帧。第 1 轮线性预热到 0.0002，再按余弦计划降至 0.00001。AMP 用于训练，验证使用批大小 1 的 FP32 推理。

已有训练结果时，重新训练请给 `runs` 指定新目录。训练与评估均从项目根目录执行。

```bash
runs=work_dirs/mini_full
common=(--task occ --data data/mini_full_ego --device cuda --epochs 12 --batch-size 4
        --workers 3 --seed 42 --lr 0.0002 --lr-schedule cosine --warmup-steps 81
        --min-lr-ratio 0.05 --best-metric miou --amp)
bash run.sh train --config configs/occ_ego.py "${common[@]}" \
  --occ-sweeps 0 --no-occ-fill --work-dir "$runs/single"
bash run.sh train --config configs/occ_ego_dense.py "${common[@]}" \
  --work-dir "$runs/dense"
```

两组都用验证集三类平均 IoU 选择 `best.pth`，另存 `best_obstacle_iou.pth`、`best_occupied_iou.pth` 和 `latest.pth`。若训练中断，可指定 `--resume` 和 `--data` 继续原定的 12 轮。不要在恢复余弦计划时修改总轮数。

## 重新评分与逐帧检查

```bash
bash run.sh compare-occ --data data/mini_full_ego --runs work_dirs/mini_full \
  --work-dir build/mini_full/comparison --previous work_dirs
```

可选的 `--previous work_dirs` 会额外加载 `ego_three/best.pth` 和 `ego_dense/best.pth`，用相同 81 帧重评两份旧模型。没有历史权重时省略此参数。旧模型用 32 个训练帧、5 轮、批大小 1 和固定学习率，按原来 8 帧验证集选权重。它们与全量训练的差异包含数据量、训练预算和训练策略，不能只归因于增加帧数。

- `index.html` 是离线对照报告。切换验证标签或场景，拖动帧索引，比较相同观测区域的鸟瞰投影。
- `comparison.json` 包含每轮训练指标、逐帧混淆矩阵、分场景和分距离汇总。混淆矩阵行是真值，列是预测。先累加体素计数再计算 IoU。包含空闲类的 mIoU 与不含空闲类的 mIoU 分别报告。
- `curves.png` 标出实际选中的权重轮次。`bev.npz` 只保存显示用的二维投影。用 `bash run.sh compare-occ --render-only` 从已有结果重新生成页面。
- 程序会复核两组训练设置、数据指纹、相机和网格定义。新权重的重评混淆矩阵必须与对应轮次的训练验证记录一致。

报告的几何标签基于单帧雷达地面拟合。若清单含有逐点语义，工具还单独以 lidarseg 将可行驶路面、其他平面、人行道映射为地面，剩余有效回波映射为障碍物，自车和噪声忽略。两种口径都通过当前激光射线推断空闲，只评价已观测体素。lidarseg 复核没有使用配准后的历史点，也没有完整人工标注遮挡区域。两个验证场景参与了模型选择，分数不等同于独立测试集表现。
