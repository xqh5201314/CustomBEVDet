# 对混合精度搜索选出的引擎逐层复核

`--out` 指向原始 `quantize` 目录，提供 FP32 基准、训练校准数据和第一次逐层审计。`--winner` 指向完整的 `search-mixed` 目录，其中应保留 `best.json`、`plan.json`、`progress.json`、`timings.json`、`search.json`、`status.json`、`trials/` 和细搜生成的 `refinements.json`。命令按文件摘要确认选中的 `model.engine`，用该文件重新推理。原目录下同名 INT8 模式只用于检查搜索来源。

```bash
bash run.sh audit-layers --out build/quant_det \
  --winner build/quant_det/mixed_search --study work_dirs/study \
  --data data/mini_attr --frames 0

bash run.sh audit-layers --out build/quant_occ18 \
  --winner build/quant_occ18/mixed_search --study work_dirs/occ18 \
  --data data/mini_occ18 --frames 0
```

- 默认输出到 `<搜索目录>/layer_audit/`。已有报告会保留。再次复核请用 `--output 新目录`。搜索时若指定过 `--audit`，这里传入同一份原始审计目录。
- 自动选择原 FP32 和一个最终候选，不能同时指定 `--modes`。不传 `--winner` 时沿用普通审计流程。
- 默认重跑全部带标注的 `val` 帧，取首尾两帧逐层对比。`--frames 0` 对全部帧逐层对比。使用 `--split test` 时额外检查场景、时间戳和图像跨集合重叠。校准仍取原训练帧。
- 复核需要原始 checkpoint、数据、插件、完整引擎清单、校准文件和编译环境。运行程序与诊断引擎均在临时目录编译。可以用 `TMPDIR` 指定有足够空间的磁盘。

## 如何读报告

先打开 `index.html` 核对候选 ID、引擎 SHA-256、策略和新增 FP16 回退层。标注评分来自未加观测点的实际推理。逐层表提供以下四种视图。

| 对比类型 | `layers.csv` 中的 `kind` | 可以回答的问题 |
| --- | --- | --- |
| 原始模型输出 | `release` | 同帧候选引擎与原 FP32 引擎、PyTorch 各输出头的误差有多大？ |
| 发布与诊断输出 | `endpoint` | 为观测中间特征增加输出，改变了多少末端数值？ |
| 诊断图共有特征 | `layer` | 哪些共有浮点节点开始出现较大累计差异？ |
| Q/DQ 激活舍入 | `rounding` | 显式量化 ONNX 中同一激活量化前后的差异有多大？ |

原引擎能直接核对输入、输出、解码结果以及随引擎保存的 TensorRT 检查器记录。融合后的中间张量通常无法直接读取。诊断图额外导出共有浮点节点，可能改变算子融合、内核选择及卷积权重类型。对 Entropy 和 MinMax，复用候选策略、原 FP32 ONNX 和训练输入，在诊断图上重新校准。对 Q/DQ，直接读取该候选保存的量化 ONNX。请结合端点偏移、权重类型变化和实际标注评分判断误差来源。

`audit.json` 的 `winner` 记录引擎、策略、ONNX、清单、运行程序和搜索计划摘要，以及本次数据来源。`engines` 分开记录原始与诊断引擎。`production.json` 包含本次完整推理的标注评分。`frames.json` 可按时间戳复查逐帧误差。报告含本地路径，仅供内部复核。

## 校验边界与状态

根据原始候选、追加方案和各轮计时样本重新排名，对相同引擎合并计时，核对汇总与胜出记录。加载前检查候选路径、来源清单、原始审计摘要、排序及策略、实际卷积映射、训练校准输入和验证帧顺序。新版搜索还会校验评分与数据文件摘要的绑定。旧版搜索在 `winner.search_evidence` 标为 `legacy`，只核对可用的历史记录，并为当前输入重新计算摘要和评分。旧记录无法证明历史图像或标签文件内容完全相同。

`--max-drop`、`--min-agreement` 控制任务指标，`--max-rel-l2`、`--min-cosine` 控制低精度数值误差。未设置的检查组保留 `review`。阈值超限保留报告并以非零状态退出。来源或输入校验失败会记录到 `status.json`，相关日志保存在 `logs/`。本命令不修改搜索结果或打包状态。正式发布仍需执行独立的 `verify-release` 验收。
