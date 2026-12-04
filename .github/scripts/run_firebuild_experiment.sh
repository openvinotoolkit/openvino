#!/bin/bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

[[ "$OPENVINO_REPO" == "$GITHUB_WORKSPACE/openvino" ]]
[[ "$BUILD_DIR" == "$GITHUB_WORKSPACE/openvino_build" ]]
trial=$(mktemp -d "$RUNNER_TEMP/firebuild.XXXXXX")

install_firebuild() (
    export PATH="/usr/bin:$PATH"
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
)

record_output() {
    local mode=$1
    sha256sum "$BUILD_DIR/compile_commands.json" > "$trial/$mode.sha256"
    find "$OPENVINO_REPO/bin" -type f -path '*/Release/*' -name 'libopenvino*_plugin*.so' -print0 \
        | sort -z | xargs -0 -r sha256sum >> "$trial/$mode.sha256"
    [[ $(wc -l < "$trial/$mode.sha256") -gt 1 ]]
}

run_build() {
    local mode=$1 start elapsed
    shift
    firebuild -z
    sccache --zero-stats
    start=$(date +%s%3N)
    # Keep the Azure connection string in the already started sccache server.
    env -u SCCACHE_AZURE_CONNECTION_STRING \
        firebuild "${firebuild_options[@]}" "$@"
    elapsed=$(( $(date +%s%3N) - start ))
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
