#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
out=${OUT:-build/custom_bev}
plugin=tools/custom_bev/plugin
mkdir -p "$out"
: "${TRT_ROOT:?Source the TensorRT 8.5 and CUDA environment first}"
: "${CUDA_HOME:?Set CUDA_HOME}"
if [[ ${1:-} != builder ]]; then
    if [[ ${1:-} != runner ]]; then
        nvcc -shared -Xcompiler=-fPIC -arch="${GPU_ARCH:-sm_86}" -std=c++14 -O3 \
            -I"$plugin" -I"$TRT_ROOT/include" "$plugin"/bevpoolv2_plugin.cpp "$plugin"/bevpoolv2_plugin.cu \
            -L"$TRT_ROOT/lib" -lnvinfer -o "$out/libcustom_pool.so"
    fi
    opencv=opencv
    if pkg-config --exists opencv4; then opencv=opencv4; fi
    g++ -std=c++17 -O2 -ffp-contract=off -Wall -Wextra -Wno-deprecated-declarations \
        -I"$CUDA_HOME/include" -I"$TRT_ROOT/include" -I/usr/include/eigen3 \
        $(pkg-config --cflags "$opencv") tools/custom_bev/runner.cpp \
        -L"$out" -Wl,-rpath,'$ORIGIN' -Wl,--no-as-needed -lcustom_pool -Wl,--as-needed \
        -L"$CUDA_HOME/lib64" -L"$TRT_ROOT/lib" -lnvinfer -lcudart -lyaml-cpp \
        $(pkg-config --libs "$opencv") -o "$out/custom_infer"
fi
if [[ ${1:-} == quantize || ${1:-} == builder ]]; then
    g++ -std=c++17 -O2 -Wall -Wextra -Wno-deprecated-declarations \
        -I"$CUDA_HOME/include" -I"$TRT_ROOT/include" \
        tools/custom_bev/quantization/builder.cpp \
        -L"$out" -Wl,-rpath,'$ORIGIN' -Wl,--no-as-needed -lcustom_pool -Wl,--as-needed \
        -L"$CUDA_HOME/lib64" -L"$TRT_ROOT/lib" -lnvinfer -lnvonnxparser -lcudart -lyaml-cpp \
        -o "$out/build_engine"
fi
