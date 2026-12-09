#!/bin/bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

args=(-I "pigz -p ${CMAKE_BUILD_PARALLEL_LEVEL}" -cf "${RUNNER_TEMP}/prepared-build.tar.gz" -C "$GITHUB_WORKSPACE")
if [[ "$PREPARED_INPUTS_ONLY" == true ]]; then
    args+=(--exclude='openvino/bin'
        --exclude='openvino_build/*.o' --exclude='openvino_build/*.a'
        --exclude='openvino_build/*.pch' --exclude='openvino_build/*.gch'
        --exclude='openvino_build/*.so' --exclude='openvino_build/*.so.[0-9]*')
fi
tar "${args[@]}" openvino openvino_build
