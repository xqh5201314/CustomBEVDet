#!/usr/bin/env bash
# Generate a new TensorRT 8.5 plan from an exported model. Do not run inference
# with trtexec's random index inputs. The pool plugin requires valid intervals.
set -euo pipefail
out=${1:?pass the build directory containing libcustom_pool.so}
task=${2:?pass det or occ}
dir="$out/$task"
read -r points cells < <(python3 - "$dir/model.json" "$task" <<'PY'
import json, sys
with open(sys.argv[1]) as stream:
    m = json.load(stream)
if m['task'] != sys.argv[2]:
    raise ValueError('Model task and directory disagree')
h, w = m['input_size']
nx, ny, _ = m['dims']
p = len(m['cameras']) * m['bins'] * (h // 16) * (w // 16)
print(p, min(p, nx * ny))
PY
)
pool_shapes() {
    printf 'ranks_depth:%s,ranks_feat:%s,ranks_bev:%s,interval_starts:%s,interval_lengths:%s' "$1" "$1" "$1" "$2" "$2"
}
trtexec --buildOnly --noTF32 --avgTiming=1 --memPoolSize=workspace:1024 \
    --onnx="$dir/model.onnx" --plugins="$out/libcustom_pool.so" \
    --minShapes="$(pool_shapes 1 1)" \
    --optShapes="$(pool_shapes "$(((points+1)/2))" "$(((cells+1)/2))")" \
    --maxShapes="$(pool_shapes "$points" "$cells")" \
    --timingCacheFile="$out/plan.cache" --saveEngine="$dir/model.engine" \
    >"$dir/build.log" 2>&1 || { tail -n 35 "$dir/build.log"; exit 1; }
tail -n 3 "$dir/build.log"
