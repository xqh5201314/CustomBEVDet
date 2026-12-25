#!/usr/bin/env bash
# Standalone reference path. The FlashOcc demo, profiles and plans are untouched.
set -euo pipefail
cd "$(dirname "$0")/../.."
here=tools/custom_bev
project=${PROJECT:-.}
data=${DATA:-$project/data/mini}
study=${STUDY:-$project/work_dirs/study}
split=${SPLIT:-val}
weights=${WEIGHTS:-best.pth}
export OUT=${OUT:-build/custom_bev}
vad=${BEV_PYTHON:-$HOME/anaconda3/envs/vad/bin/python}
ort=${ORT_PYTHON:-$HOME/anaconda3/bin/python}
export TRT_ROOT=${TRT_ROOT:-$HOME/share/tensorrt/TensorRT-8.5.1.7}
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-11.8}
export PATH="$TRT_ROOT/bin:$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="/usr/lib/wsl/lib:$TRT_ROOT/lib:$CUDA_HOME/lib64:/usr/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$project${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$OUT/matplotlib"
if [[ ${1:-} == quantize || ${1:-} == audit-layers || ${1:-} == search-mixed || ${1:-} == verify-release ]]; then
    module=cli
    if [[ $1 == audit-layers ]]; then module=layer_audit; fi
    if [[ $1 == search-mixed ]]; then module=mixed_search; fi
    if [[ $1 == verify-release ]]; then module=release; fi
    shift
    export PYTHONPATH="$PWD:$PYTHONPATH"
    export BEV_PYTHON="$vad" ORT_PYTHON="$ort" CUBLAS_WORKSPACE_CONFIG=:4096:8
    exec "$vad" -u -m "tools.custom_bev.quantization.$module" "$@"
fi
case "${TASK:-both}" in
    both) tasks=(det occ) ;;
    occ|det) tasks=("$TASK") ;;
    *) echo 'TASK must be both, occ or det' >&2; exit 2 ;;
esac
labels=()
if [[ ${LABELS:-1} == 1 ]]; then labels=(--labels); fi

build_models() {
    bash "$here/build.sh"
    for task in "${tasks[@]}"; do
        dir="$OUT/$task"
        "$vad" -u "$here/export.py" "$study/$task/$weights" "$dir"
        "$ort" -u "$here/portable.py" "$dir/trace.onnx" "$dir/model.onnx"
        bash "$here/engine.sh" "$OUT" "$task"
    done
}

run_cpp() {
    local destination=$1
    shift
    for task in "${tasks[@]}"; do
        "$OUT/custom_infer" "$OUT/$task" "$data" "$split" "$OUT/$task/$destination" "$@"
    done
}

verify_models() {
    "$vad" -u "$here/reference.py" "$OUT" "$study" "$data" "$split" \
        --lidar-dim "${LIDAR_DIM:-5}" --weights "$weights" "${labels[@]}" --tasks "${tasks[@]}"
    "$ort" -u "$here/ort_infer.py" "$OUT" --tasks "${tasks[@]}"
    run_cpp cpp --dump
    "$vad" -u "$here/validate.py" "$OUT" "$study" --weights "$weights" --data "$data" --split "$split" \
        "${labels[@]}" --tasks "${tasks[@]}"
}

mode=${1:-all}
case "$mode" in
    audit)
        mkdir -p "$OUT"
        "$vad" -u "$here/audit_mini.py" "$data" "$study" \
            "${NUSCENES:-../VAD/data/nuscenes}" "$OUT/audit.json" ;;
    build|verify|all)
        mkdir -p "$OUT"
        printf '%s\n' '{"passed":false,"status":"pending verification"}' > "$OUT/alignment.json"
        if [[ $mode != verify ]]; then build_models; fi
        if [[ $mode != build ]]; then verify_models; fi ;;
    infer) run_cpp predictions ;;
    *) echo "Usage: bash $here/run.sh {all|build|verify|infer|audit|quantize|audit-layers|search-mixed|verify-release}" >&2; exit 2 ;;
esac
