#!/bin/bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

profile=$1
shift
gpu=src/plugins/intel_gpu
onednn=$gpu/thirdparty
targets=(
    "src/inference/$CMAKE_BUILD_TYPE/ov_plugins.hpp"
    "$gpu/kernel_selector/codegen/include/ks_primitive_db.inc"
    "$gpu/graph/impls/ocl_v2/codegen/include/gpu_ocl_kernel_sources.inc"
    "$gpu/graph/impls/cm/codegen/include/gpu_cm_kernel_sources.inc"
)
suffixes=()
case "$profile" in
    sycl)
        suffixes=("")
        ;;
    combined)
        suffixes=("" _ocl)
        targets+=(prepare_ze_headers
            "$gpu/kernel_selector_ocl/codegen/include/ks_primitive_db.inc"
            "$gpu/graph_ocl/impls/ocl_v2_ocl/codegen/include/gpu_ocl_kernel_sources.inc"
            "$gpu/graph_ocl/impls/cm_ocl/codegen/include/gpu_cm_kernel_sources.inc")
        ;;
    ze-no-onednn)
        targets+=(prepare_ze_headers)
        ;;
    *)
        printf 'Unknown GPU clang-tidy input profile: %s\n' "$profile" >&2
        exit 2
        ;;
esac
for suffix in "${suffixes[@]}"; do
    project=onednn_gpu_build${suffix}
    targets+=("$onednn/onednn_gpu_root$suffix/src/$project-stamp/$CMAKE_BUILD_TYPE/$project-configure")
done

plan="$RUNNER_TEMP/gpu-tidy-input-commands.txt"
ninja -C "$BUILD_DIR" -f "build-$CMAKE_BUILD_TYPE.ninja" -t commands "${targets[@]}" > "$plan"
if grep -Eq ' -c .* -o | -o .* -c | to (build|install) .*onednn' "$plan"; then
    echo 'GPU clang-tidy input preparation schedules compilation' >&2
    exit 1
fi
cmake --build "$BUILD_DIR" --parallel "$CMAKE_BUILD_PARALLEL_LEVEL" --config "$CMAKE_BUILD_TYPE" \
    --target "${targets[@]}" -- "$@"
for suffix in "${suffixes[@]}"; do
    python3 "$OPENVINO_REPO/.github/scripts/stage_onednn_headers.py" \
        "$OPENVINO_REPO/$onednn/onednn_gpu" \
        "$BUILD_DIR/$onednn/onednn_gpu_build$suffix" \
        "$BUILD_DIR/$onednn/onednn_gpu_install$suffix"
done
