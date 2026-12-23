#!/usr/bin/env bash
# Periodically append node-wide (/proc) and container (cgroup v2) CPU, memory and pressure
# counters plus the number of running compiler/linker processes to a file. Runs until killed.
# /proc/stat is node-wide inside a container, so comparing it with the cgroup cpu.stat
# usage shows how much CPU other workloads on the node consume. Usage:
#   monitor_build_resources.sh <output_file> [<interval_seconds>]
set -uo pipefail

if [[ $# -lt 1 ]]; then
  echo "usage: $0 <output_file> [<interval_seconds>]" >&2
  exit 1
fi

OUT="$1"
INTERVAL="${2:-10}"
CGROUP=/sys/fs/cgroup

count_procs() {
  grep -lx "$1" /proc/[0-9]*/comm 2>/dev/null | wc -l
}

{
  echo "# nproc: $(nproc)"
  echo "# cpu.max: $(cat "${CGROUP}/cpu.max" 2>/dev/null || echo n/a)"
  echo "# memory.max: $(cat "${CGROUP}/memory.max" 2>/dev/null || echo n/a)"
  echo "# ninja: $(command -v ninja) $(ninja --version 2>/dev/null)"
  echo "# cmake: $(command -v cmake) $(cmake --version 2>/dev/null | head -n1)"
  echo "# ld: $(ld --version 2>/dev/null | head -n1)"
  echo "# g++: $(g++ --version 2>/dev/null | head -n1)"

  while true; do
    echo "=== $(date -u +%FT%T.%3NZ)"
    head -n1 /proc/stat
    echo "loadavg $(cat /proc/loadavg)"
    echo "procs cc1plus=$(count_procs cc1plus) cc1=$(count_procs cc1) ld=$(count_procs ld) python3=$(count_procs python3)"
    grep -E '^(MemTotal|MemAvailable|Cached|Dirty|SwapTotal|SwapFree):' /proc/meminfo
    for f in "${CGROUP}/cpu.stat" "${CGROUP}/memory.current" "${CGROUP}/memory.peak" "${CGROUP}/memory.events" \
             "${CGROUP}/cpu.pressure" "${CGROUP}/memory.pressure" "${CGROUP}/io.pressure" \
             /proc/pressure/cpu /proc/pressure/memory /proc/pressure/io; do
      if [[ -r "${f}" ]]; then
        echo "--- ${f}"
        cat "${f}"
      fi
    done
    sleep "${INTERVAL}"
  done
} >> "${OUT}" 2>&1
