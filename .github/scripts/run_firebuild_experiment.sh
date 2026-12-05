#!/bin/bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

[[ "$OPENVINO_REPO" == "$GITHUB_WORKSPACE/openvino" ]]
[[ "$BUILD_DIR" == "$GITHUB_WORKSPACE/openvino_build" ]]
trial=$(mktemp -d "$RUNNER_TEMP/firebuild.XXXXXX")

install_firebuild() {
    local -x PATH="/usr/bin:$PATH"
    local source_archive=$trial/firebuild.tar.gz
    curl --fail --silent --show-error --location --retry 2 \
        https://api.github.com/repos/firebuild/firebuild/tarball/v0.8.6.2 -o "$source_archive"
    printf '%s  %s\n' 482b20da36a2bfe8839957c938062f10e266d9108d202a864c3ec4914104a8b4 "$source_archive" \
        | sha256sum --check
    apt-get update
    apt-get install -y --no-install-recommends \
        bats bc clang docbook-xml docbook-xsl fakeroot libconfig++-dev libelf-dev \
        libjemalloc-dev libtsl-hopscotch-map-dev libxxhash-dev libzstd-dev \
        moreutils node-d3 python3-jinja2 xsltproc
    mkdir "$trial/source"
    tar -xzf "$source_archive" --strip-components=1 -C "$trial/source"
    cmake -S "$trial/source" -B "$trial/build" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=/usr/bin/gcc \
        -DCMAKE_CXX_COMPILER=/usr/bin/g++
    cmake --build "$trial/build" --parallel "$CMAKE_BUILD_PARALLEL_LEVEL"
    cmake --install "$trial/build"
    ldconfig
}

record_output() {
    local mode=$1
    sha256sum "$BUILD_DIR/compile_commands.json" > "$trial/$mode.sha256"
    find "$OPENVINO_REPO/bin" -type f -path '*/Release/*' -name 'libopenvino*_plugin*.so' -print0 \
        | sort -z | xargs -0 -r sha256sum >> "$trial/$mode.sha256"
    [[ $(wc -l < "$trial/$mode.sha256") -gt 1 ]]
}

run_sycl_fallback() {
    local mode=$1 start
    local -x FIREBUILD_CACHE_DIR="$trial/sycl-fallback-cache"
    firebuild -z
    start=$(date +%s%3N)
    env -u SCCACHE_AZURE_CONNECTION_STRING -u SCCACHE_AZURE_BLOB_CONTAINER \
        firebuild "${firebuild_options[@]}" cmake --build "$BUILD_DIR" \
        --parallel "$CMAKE_BUILD_PARALLEL_LEVEL" --config "$CMAKE_BUILD_TYPE" \
        --target "${sycl_fallback_targets[@]}" -- --quiet -k 0
    echo "Firebuild $mode SYCL fallback CMake build: $(( $(date +%s%3N) - start )) ms"
    firebuild -s
    sccache --show-stats
}

run_build() {
    local mode=$1 start build_start finish elapsed
    shift
    # The already started sccache server has the Azure settings.
    local -a build_env=(env -u SCCACHE_AZURE_CONNECTION_STRING -u SCCACHE_AZURE_BLOB_CONTAINER)
    firebuild -z
    sccache --zero-stats
    start=$(date +%s%3N)
    if [[ "${FIREBUILD_SYCL:-false}" == true ]]; then
        run_sycl_fallback "$mode"
        sccache --zero-stats
        build_env+=("PATH=$trial/direct-launcher:$PATH")
    fi
    build_start=$(date +%s%3N)
    "${build_env[@]}" firebuild "${firebuild_options[@]}" "$@"
    finish=$(date +%s%3N)
    elapsed=$(( finish - start ))
    if [[ "${FIREBUILD_SYCL:-false}" == true ]]; then
        echo "Firebuild $mode SYCL direct CMake build: $(( finish - build_start )) ms"
    fi
    echo "Firebuild $mode CMake build: $elapsed ms"
    printf '\n### Firebuild %s CMake build\n\n%s ms\n\n```text\n' "$mode" "$elapsed" >> "$GITHUB_STEP_SUMMARY"
    firebuild -s | tee -a "$GITHUB_STEP_SUMMARY"
    printf '```\n' >> "$GITHUB_STEP_SUMMARY"
    sccache --show-stats
    record_output "$mode"
}

echo "::group::Install Firebuild 0.8.6.2"
install_firebuild
firebuild --version
echo "::endgroup::"

firebuild_options=(-o 'env_vars.pass_through+=".*"')
if [[ "$(uname -m)" == aarch64 ]]; then
    # Both passes share one ACL archive because SCons varies the member order.
    cmake --build "$BUILD_DIR" --parallel "$CMAKE_BUILD_PARALLEL_LEVEL" \
        --config "$CMAKE_BUILD_TYPE" --target arm_compute_build
    firebuild_options+=(-o 'processes.dont_intercept+="scons"')
fi
if [[ "${FIREBUILD_SYCL:-false}" == true ]]; then
    # Firebuild 0.8.6.2 stalls while launching the Ninja recipe for this object.
    target=src/plugins/intel_gpu/graph/impls/cpu/CMakeFiles/openvino_intel_gpu_cpu_backend.dir/Release/detection_output.cpp.o
    cmake --build "$BUILD_DIR" --parallel "$CMAKE_BUILD_PARALLEL_LEVEL" --config "$CMAKE_BUILD_TYPE" --target "$target"

    # IntelLLVM uses temporary sources for these objects. Their paths can cause
    # replay misses, and recompiling changes the plugin's static symbol strings.
    ocl_v2_dir=src/plugins/intel_gpu/graph/impls/ocl_v2/CMakeFiles/openvino_intel_gpu_ocl_v2_backend.dir
    sycl_fallback_targets=()
    for source in \
        gated_residual/gated_residual.cpp \
        gather_matmul/gather_matmul.cpp \
        moe/moe_3gemm_swiglu_opt.cpp \
        moe/moe_gather.cpp \
        moe/moe_mask_gen.cpp \
        moe/moe_router_fused_opt.cpp \
        moe/moe_scatter_reduction_opt.cpp \
        moe/moe_scatter_reduction_ref.cpp \
        qsa_indexer/paged_qsa_indexer.cpp \
        qsa_indexer/qsa_indexer.cpp \
        sdpa/paged_attention_opt.cpp \
        sdpa/sdpa_opt.cpp \
        sdpa/sdpa_ref.cpp \
        sparse_attention/sparse_pa.cpp \
        sparse_attention/sparse_sdpa.cpp
    do
        sycl_fallback_targets+=("$ocl_v2_dir/$CMAKE_BUILD_TYPE/$source.o")
    done
    runtime_dir=src/plugins/intel_gpu/runtime/CMakeFiles/openvino_intel_gpu_runtime.dir
    sycl_fallback_targets+=("$runtime_dir/$CMAKE_BUILD_TYPE/sycl/intel/sycl_kernel_builder.cpp.o")

    # Bypass the sccache launcher for the rest of the build. It still runs IntelLLVM
    # preprocessing on hits, outside the Firebuild process tree.
    mkdir "$trial/direct-launcher"
    printf '%s\n' '#!/bin/sh' 'exec "$@"' > "$trial/direct-launcher/sccache"
    chmod +x "$trial/direct-launcher/sccache"
fi

mkdir "$trial/input" "$trial/cold"
cp -a --reflink=auto -- "$OPENVINO_REPO" "$BUILD_DIR" "$trial/input/"
export FIREBUILD_CACHE_DIR=$trial/cache
run_build cold "$@"
mv -- "$OPENVINO_REPO" "$BUILD_DIR" "$trial/cold/"
mv -- "$trial/input/openvino" "$trial/input/openvino_build" "$GITHUB_WORKSPACE/"
run_build warm "$@"

diff -u "$trial/cold.sha256" "$trial/warm.sha256"
echo 'Cold and warm builds produced identical compile commands and plugin hashes.'
