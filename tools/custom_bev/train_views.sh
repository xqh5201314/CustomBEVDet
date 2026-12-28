#!/usr/bin/env bash
# Reproduce the front-view ablation. Keep identical schedules across both rigs.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
  echo 'Usage: bash run.sh train-views [DATA [WORK_DIR [EPOCHS]]]'
  exit 0
fi
data=${1:-data/mini_full_ego}
work=${2:-work_dirs/views404}
epochs=${3:-8}
if [[ $# -gt 3 || ! -f "$data/frames.json" || ! $epochs =~ ^[1-9][0-9]*$ ]]; then
  echo 'Expected a dataset with frames.json, a work directory and a positive epoch count.' >&2
  exit 2
fi
for task in det occ; do
  metric=mAP
  if [[ $task == occ ]]; then metric=miou; fi
  for rig in mono six; do
    out="$work/$task/$rig"
    if [[ -e "$out/settings.json" ]]; then
      echo "Run already exists at $out. Use a new output directory." >&2
      exit 1
    fi
    cams=(CAM_FRONT)
    if [[ $rig == six ]]; then
      cams=(CAM_FRONT_LEFT CAM_FRONT CAM_FRONT_RIGHT CAM_BACK_LEFT CAM_BACK CAM_BACK_RIGHT)
    fi
    mkdir -p "$out"
    bash run.sh train --task "$task" --config "configs/front_${task}.py" \
      --data "$data" --work-dir "$out" --cameras "${cams[@]}" --supervision-cameras CAM_FRONT \
      --epochs "$epochs" --batch-size 4 --workers 3 --amp --seed 42 --no-augment \
      --lr 0.0002 --lr-schedule cosine --warmup-steps 81 --min-lr-ratio 0.05 \
      --record-val --best-metric "$metric" 2>&1 | tee "$out/train.log"
  done
done
