#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PYTHON_BIN="${BEV_PYTHON:-$HOME/anaconda3/envs/vad/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then PYTHON_BIN="$(command -v python)"; fi
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/.cache/matplotlib}"
mkdir -p "$MPLCONFIGDIR"
case "${1:-help}" in
  quantize|audit-layers|search-mixed|verify-release) exec bash tools/custom_bev/run.sh "$@" ;;
  package) shift; exec "$PYTHON_BIN" -m tools.custom_bev.quantization.package "$@" ;;
  demo)
    if [[ $# != 1 ]]; then echo 'Use check/train/eval for custom options.' >&2; exit 2; fi
    if [[ ! -f data/mini/frames.json ]]; then bash run.sh export; fi
    bash run.sh check
    bash run.sh train
    bash run.sh eval --checkpoint work_dirs/mini/best.pth
    ;;
  report) shift; exec "$PYTHON_BIN" -u -m custom_bev.report "$@" ;;
  score) shift; exec "$PYTHON_BIN" -u -m custom_bev.detection_metrics "$@" ;;
  export) shift; exec "$PYTHON_BIN" -u -m custom_bev.export_mini "$@" ;;
  prepare-occ) shift; exec "$PYTHON_BIN" -u -m custom_bev.prepare_occ "$@" ;;
  audit-occ) shift; exec "$PYTHON_BIN" -u -m tools.custom_bev.audit_semantic "$@" ;;
  check|train|eval|predict) exec "$PYTHON_BIN" -u -m custom_bev.main "$@" ;;
  test) shift; exec "$PYTHON_BIN" -m pytest -q tests "$@" ;;
  *) echo "Usage: bash run.sh {demo|export|prepare-occ|audit-occ|check|train|eval|predict|score|report|test|quantize|audit-layers|search-mixed|verify-release|package} [--help]" ;;
esac
