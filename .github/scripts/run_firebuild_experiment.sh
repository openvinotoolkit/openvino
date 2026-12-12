#!/bin/bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

[[ "$OPENVINO_REPO" == "$GITHUB_WORKSPACE/openvino" ]]
[[ "$BUILD_DIR" == "$GITHUB_WORKSPACE/openvino_build" ]]

install_firebuild() {
    local -x PATH="/usr/bin:$PATH"
    local trial
    trial=$(mktemp -d "$RUNNER_TEMP/firebuild.XXXXXX")
    local source_archive=$trial/firebuild.tar.gz
    curl --fail --silent --show-error --location --retry 2 \
        https://api.github.com/repos/firebuild/firebuild/tarball/v0.8.6.2 -o "$source_archive"
    printf '%s  %s\n' 482b20da36a2bfe8839957c938062f10e266d9108d202a864c3ec4914104a8b4 "$source_archive" \
        | sha256sum --check
    # The build dependencies only need package indexes. Skip AppStream metadata.
    apt-get -o Acquire::Retries=3 -o Acquire::IndexTargets::deb::DEP-11::DefaultEnabled=false update
    apt-get -o Acquire::Retries=3 install -y --no-install-recommends \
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


install_stamp=$RUNNER_TEMP/firebuild-0.8.6.2-installed
if [[ ! -f "$install_stamp" ]]; then
    echo "::group::Install Firebuild 0.8.6.2"
    install_firebuild
    firebuild --version
    touch "$install_stamp"
    echo "::endgroup::"
fi

# The compiler cache server must keep its own Azure environment.
pass_name='clang-tidy'
if [[ "${1##*/}" == cmake ]]; then
    if [[ "${FIREBUILD_SYCL_COMPILE:-false}" == true ]]; then
        pass_name='SYCL compilation and link'
    elif [[ "${FIREBUILD_PREPARE_ONLY:-false}" == true ]]; then
        sccache --show-stats > /dev/null
        pass_name='link'
    else
        sccache --zero-stats
        pass_name='clang-tidy build'
    fi
fi

# Per-step runner paths and tokens vary even when the input snapshot is identical.
analysis_env=(env -u HOSTNAME -u GITHUB_ARTIFACTS -u GITHUB_ARTIFACTS_LIST
    -u GITHUB_ENV -u GITHUB_OUTPUT -u GITHUB_PATH
    -u GITHUB_STATE -u GITHUB_STEP_SUMMARY -u GITHUB_RUN_ATTEMPT -u GITHUB_TOKEN
    -u RUNNER_NAME -u RUNNER_TRACKING_ID)
for variable in "${!ACTIONS_@}" "${!SCCACHE_AZURE_@}"; do
    analysis_env+=(-u "$variable")
done
firebuild_options=(-o 'env_vars.pass_through+=".*"'
    -o 'processes.shortcut_allow_list+="clang-tidy"'
    -o 'processes.shortcut_allow_list+="clang-tidy-18"'
    -o 'processes.shortcut_allow_list+="firebuild_link.sh"')
if [[ "${FIREBUILD_SYCL_COMPILE:-false}" == true ]]; then
    # IntelLLVM accesses randomly named directories under TMPDIR. They contain
    # compiler intermediates and must not invalidate a cache hit on replay.
    sycl_tmpdir="$RUNNER_TEMP/firebuild-sycl-tmp"
    mkdir -m 700 -- "$sycl_tmpdir"
    trap 'rm -rf -- "$sycl_tmpdir"' EXIT
    export TMPDIR="$sycl_tmpdir"
    firebuild_options+=(-o "ignore_locations+=\"${TMPDIR}\""
        -o 'processes.shortcut_allow_list+="icx"'
        -o 'processes.shortcut_allow_list+="icpx"')
fi
if [[ "$(uname -m)" == aarch64 ]]; then
    firebuild_options+=(-o 'processes.dont_intercept+="scons"')
fi

# Read the runner process's cgroup before and after each Firebuild pass.
read_cpu_counters() {
    awk '$1 == "usage_usec" { usage = $2 }
         $1 == "throttled_usec" { throttled = $2 }
         END { if (usage != "") print usage, throttled + 0 }' "$1"
}

cpu_group=$(awk -F: '$1 == "0" { print $3; exit }' /proc/self/cgroup)
cpu_dir="/sys/fs/cgroup${cpu_group}"
firebuild -z
cpu_before=
if [[ -n "$cpu_group" && -r "$cpu_dir/cpu.stat" ]]; then
    read -r cpu_before throttled_before < <(read_cpu_counters "$cpu_dir/cpu.stat") || true
fi

start=$(date +%s%3N)
status=0
"${analysis_env[@]}" firebuild "${firebuild_options[@]}" -- "$@" || status=$?
elapsed=$(( $(date +%s%3N) - start ))
printf 'Firebuild %s pass took %s ms\n' "$pass_name" "$elapsed"
if [[ -n "$cpu_before" && "$elapsed" -gt 0 ]] &&
        read -r cpu_after throttled_after < <(read_cpu_counters "$cpu_dir/cpu.stat"); then
    used=$((cpu_after - cpu_before))
    throttled=$((throttled_after - throttled_before))
    awk -v used="$used" -v elapsed="$elapsed" -v throttled="$throttled" \
        'BEGIN { printf "Build cgroup averaged %.2f CPUs, throttled %.3f s\n", used / (1000 * elapsed), throttled / 1000000 }'
    if [[ -r "$cpu_dir/cpu.max" ]]; then
        printf 'Build cgroup CPU quota and period: %s\n' "$(<"$cpu_dir/cpu.max")"
    fi
fi
printf '\n### Firebuild %s pass\n\n%s ms\n\n```text\n' "$pass_name" "$elapsed" >> "$GITHUB_STEP_SUMMARY"
firebuild -s | tee -a "$GITHUB_STEP_SUMMARY"
printf '```\n' >> "$GITHUB_STEP_SUMMARY"
exit "$status"
