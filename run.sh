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
if [[ ${1:-} == train ]]; then
  # The TensorBoard bundled with the original vad environment uses older protobuf stubs.
  export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION="${PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION:-python}"
  export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
fi
case "${1:-help}" in
  sparse4d)
    shift
    SPARSE_PYTHON="${SPARSE_PYTHON:-$HOME/anaconda3/envs/sparsee2e/bin/python}"
    if [[ ! -x "$SPARSE_PYTHON" ]]; then SPARSE_PYTHON="$PYTHON_BIN"; fi
    if [[ -d /usr/lib/wsl/lib ]]; then export LD_LIBRARY_PATH="/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"; fi
    if [[ ${1:-} == report ]]; then shift; exec "$SPARSE_PYTHON" -u -m custom_bev.sparse4d.report "$@"; fi
    exec "$SPARSE_PYTHON" -u -m custom_bev.sparse4d "$@" ;;
  family)
    shift
    FAMILY_PYTHON="${FAMILY_PYTHON:-$HOME/anaconda3/envs/Model-Optimizer/bin/python}"
    if [[ ! -x "$FAMILY_PYTHON" ]]; then FAMILY_PYTHON="$PYTHON_BIN"; fi
    if [[ -z "${TENSORRT_ROOT:-}" && -d "$HOME/share/tensorrt/TensorRT-10.9.0.34" ]]; then
      export TENSORRT_ROOT="$HOME/share/tensorrt/TensorRT-10.9.0.34"
    fi
    if [[ -n "${TENSORRT_ROOT:-}" ]]; then
      export LD_LIBRARY_PATH="/usr/lib/wsl/lib:$TENSORRT_ROOT/lib:${CUDA_HOME:-/usr/local/cuda-12.8}/lib64:${LD_LIBRARY_PATH:-}"
    fi
    exec "$FAMILY_PYTHON" -u -m custom_bev.family "$@" ;;
  quantize|audit-layers|search-mixed|verify-release) exec bash tools/custom_bev/run.sh "$@" ;;
  package) shift; exec "$PYTHON_BIN" -m tools.custom_bev.quantization.package "$@" ;;
  demo)
    if [[ $# != 1 ]]; then echo 'Use check/train/eval for custom options.' >&2; exit 2; fi
    if [[ ! -f data/mini/frames.json ]]; then bash run.sh export; fi
    bash run.sh check
    bash run.sh train
    bash run.sh eval --checkpoint work_dirs/mini/best.pth
    ;;
  train-views) shift; exec bash tools/custom_bev/train_views.sh "$@" ;;
  compare-views) shift; exec "$PYTHON_BIN" -u -m custom_bev.view_report "$@" ;;
  report) shift; exec "$PYTHON_BIN" -u -m custom_bev.report "$@" ;;
  score) shift; exec "$PYTHON_BIN" -u -m custom_bev.detection_metrics "$@" ;;
  export-ego) shift; exec "$PYTHON_BIN" -u -m custom_bev.export_ego "$@" ;;
  export) shift; exec "$PYTHON_BIN" -u -m custom_bev.export_mini "$@" ;;
  prepare-occ) shift; exec "$PYTHON_BIN" -u -m custom_bev.prepare_occ "$@" ;;
  compare-occ) shift; export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
    exec "$PYTHON_BIN" -u -m tools.custom_bev.compare_occ "$@" ;;
  audit-dense) shift; exec "$PYTHON_BIN" -u -m tools.custom_bev.audit_dense "$@" ;;
  audit-ego) shift; exec "$PYTHON_BIN" -u -m tools.custom_bev.audit_ego "$@" ;;
  audit-occ) shift; exec "$PYTHON_BIN" -u -m tools.custom_bev.audit_semantic "$@" ;;
  check|train|eval|predict) exec "$PYTHON_BIN" -u -m custom_bev.main "$@" ;;
  test) shift; exec "$PYTHON_BIN" -m pytest -q tests "$@" ;;
  *) echo "Usage: bash run.sh {demo|family|sparse4d|export-ego|export|prepare-occ|train-views|compare-views|compare-occ|audit-dense|audit-ego|audit-occ|check|train|eval|predict|score|report|test|quantize|audit-layers|search-mixed|verify-release|package} [--help]" ;;
esac
