---
name: xe-profiling-tools-cookbook
description: Commands and interpretation limits for Intel Xe2 / Xe-HPG GPU performance tools in OpenVINO intel_gpu - cliloader (-d -dv, -h census, stderr timing block), usm_device inputs, kernel source dumps and final-linked oneDNN-microkernel reference binaries, standalone OpenCL harness and live-kernel probe, VTune GPU Hotspots (overview / lsc-slm / source-analysis), GTPin bb-latency, IGC ShaderDump / ocloc / iga64, cycle-counter phase timers, microbenchmark ceilings (A770 / DG2), clock and PL2 throttle sampling, timing discipline. Use when you must collect or read profile data for a GPU OpenCL kernel.
---

# Xe GPU performance tool cookbook

Source: guide ch07 (`src/plugins/intel_gpu/docs/ocl_perf_guide/07-profiling-tool-cookbook.md`). Investigation procedure: ch06 /
`ocl-kernel-performance-investigation`; attribution and proof: ch05 / `ocl-kernel-ab-methodology`; ISA reading and spill: ch04 /
`xe-spill-isa-profiling`. Numbers are A770 (DG2) unless marked B70; re-check numbers and the BDF on other GPUs. The harnesses and
helper scripts described are not part of the repository.

## Question -> tool (ch07 §7.0)
| Question | Tool | Does not tell you |
|---|---|---|
| Which kernels ran, how often, with what geometry | cliloader `-d -dv`, `OV_VERBOSE=4` census | why it is slow |
| Pure GPU time of one call | cliloader device time, harness OpenCL events | e2e latency, host overhead |
| Spill / scratch | cliloader `SPILL=` / `TPM=`, ocloc `.zeinfo` | whether spill is the bottleneck |
| Are execution units idle, is DPAS used | VTune GPU Hotspots `overview` | the stalling line / instruction |
| Where the memory hierarchy blocks | VTune `lsc-slm`, microbench ceilings | latency of one load |
| Which basic blocks / instructions hold the time | VTune `source-analysis` + GTPin (`bb-latency`, `mem-latency`, `instruction-count`) | product latency (instrumentation changes the schedule) |
| Which ISA the compiler emitted | IGC ShaderDump, ocloc, iga64 | execution frequency, latency hiding |
| Per-phase ratio inside a kernel | `__builtin_IB_read_cycle_counter` timer | uninstrumented time |
| Hardware ceilings | microbenchmarks | whether the kernel is capped by one |
| Is one change the cause | paired A/B + bidirectional controls (ch05) | - (a discipline, not a tool) |
| Did the GPU run at the pinned clock | `act_freq` + `throttle/reasons` sampler | which kernel ran at which clock |

## Commands
```bash
CL=cliloader                                         # from opencl-intercept-layer; always -d -dv
ARGS=("$@"); source <build>/ov_install/setupvars.sh  # setupvars wipes "$@": save the arguments first
$CL -d -dv bin/intel64/<cfg>/ov_gpu_unit_tests --device_suffix=<n> --gtest_filter='<perf_test_pattern>*'
# kernel sources / binaries: absolute path + trailing slash, one kernel per program
OV_GPU_DUMP_SOURCES_PATH=/abs/dir/ OV_GPU_MAX_KERNELS_PER_BATCH=1 <run>
# VTune: GPU pinned by PCI BDF; create the result parent first
mkdir -p /tmp/vt
vtune -collect gpu-hotspots -knob gpu-profiling-mode=characterization -knob characterization-mode=overview \
  -knob target-gpu=0:3:0.0 -allow-multiple-runs -result-dir /tmp/vt/NAME -- <command...>
vtune -report hotspots -r /tmp/vt/NAME -group-by computing-task -format csv
AMPLXE_MORE_GTPIN_OPTIONS='-allow_sregs 1' vtune -collect gpu-hotspots \
  -knob gpu-profiling-mode=source-analysis -knob source-analysis=bb-latency \
  -knob computing-tasks-of-interest='<kernel_pattern>*#2#1#3' -knob target-gpu=0:3:0.0 -result-dir /tmp/vtsa/NAME -- <harness command>
# ISA (run ocloc in a temporary directory: it writes *.bin / *.spv into the cwd)
IGC_ShaderDumpEnable=1 IGC_DumpToCustomDir=/abs/dir <run>
ocloc compile -file build.cl -device dg2 -options "-cl-mad-enable -cl-std=CL3.0 -cl-intel-256-GRF-per-thread ..." \
  -internal_options "-cl-intel-greater-than-4GB-buffer-required -cl-intel-has-buffer-offset-arg -cl-store-cache-default=2 -cl-load-cache-default=4"
```

## cliloader (ch07 §7.1)
- min / avg / max are over the calls of one process: run arms as separate processes in ABBA order (env is cached per process).
- **Inputs in `usm_device`**: on a dGPU the unit-test engine allocates `usm_host` and the kernel reads over PCIe (151.8 vs ~110 ms).
  Make the perf test copy its inputs to device memory and discard usm_host results.
- Confirm the kernel name (`<kernel_name>__<hash>`) in every arm: a `supported()` refusal falls back silently; a forced variant shows
  as a changed hash suffix.
- Read the real configuration back from `-dv` (GWS / LWS / SLM give subgroups per WG, row groups, partitions); a knob can move a
  derived parameter. Bucket by dispatch size to see wave steps (B70: 23.9 -> 35.4 us at 256 -> 272 WGs).
- `cliloader -h` counts every OpenCL call per process (host-API census, per token across builds).
- Real-model runs: parse the "Device Performance Timing" block on stderr; the dumped `clintercept_report.txt` was truncated by a
  second process of the same run.
- Attribute an e2e gap with one run per arm: target-kernel delta x calls must equal the e2e delta, and the other kernels must match
  (B70, SD3.5: 134 us x 38 layers = 5.1 ms per step; rest 2712.6 vs 2715.2 ms).
- Per decode token: the same prompt at `-ic 1` and `-ic 129` (`-n 1`), subtract the per-family totals, divide by runs x 128.
- Device time hardly depends on a Debug host library, but a Release re-check is a separate item.
- **Reference built on oneDNN microkernels**: only its final-linked native binary (`*_<hash>_GPU.bin`, empty build options) is
  valid; a recompiled wrapper or the first post-`clBuildProgram` binary lacks the fused GEMM and FAILs accuracy. Sibling kernels can
  share a hash file: check the kernel name inside the ELF (a wrong one gave `argument-52`), make the harness refuse missing bytes,
  re-dump the binary for every new shape (the reference geometry changes with the shape).

## Standalone harness and live-kernel probe (ch07 §7.2)
- Arms: an OpenCL source compiled at run time (with options) or a prebuilt native binary; shape, warm-up and iterations as parameters;
  a verify mode against a CPU reference. The product kernel without a build: jit header dump + current `.cl` (ch04 §4.6).
- Traps: a `#define` in the variant overrides the harness `-D` (`#ifndef` guard; a wrong kernel still times normally, read the verify
  line); row-sampling verify samples with replacement (all-rows mode, rc = 2 on FAIL); unused pre-arranged buffers and a pre-pass run
  once outside timing (measure the pipeline with the pre-pass separately); shape-specific reference binary; discard FAIL timings.
- Live-kernel probe: compile the live product `.cl` with a jit prelude, NaN-poisoned tails vs a CPU reference, a case filter,
  per-variant build options, a twin directory (base revision) for A/B, raw output dumps for `cmp`, event timing with a 256 MB fill
  before each launch, `CL_KERNEL_SPILL_MEM_SIZE_INTEL`, device-memory inputs.
- Accuracy before timing: NaN-poisoned output, CPU double reference on every element, `maxabs < 1e-2` never relaxed, bit-identical
  against the previous variant for math-preserving changes, ordinary and *sharp* inputs matching the real workload.

> **Case (attention decode kernel, B70, MEASURED):** probe vs cliloader on gemma-4-26b at 33K keys: 679 vs 714 us, 398 vs 422 and 630 vs 624 for three configs; at short context the model's data stays L2-resident while the probe flushes it, so confirm short-context conclusions on the model.

## VTune GPU Hotspots and GTPin (ch07 §7.3)
- Linux (Ubuntu) setup before collecting, once per boot (restore afterwards: paranoid keys to 1, `ptrace_scope` to its
  previous value, 1 on default Ubuntu):
  ```bash
  sudo sysctl -w dev.i915.perf_stream_paranoid=0   # i915: GPU metrics for non-root
  sudo sysctl -w dev.xe.observation_paranoid=0     # xe: the same
  sudo sysctl kernel.yama.ptrace_scope=0           # VTune attach / trace
  ```
  A key exists only while its driver is loaded; ignore the error for a missing one.
- `target-gpu` is a PCI BDF; check the OpenVINO device and the BDF separately (A770: OpenCL p0 / d0 = `GPU.1` = `0:3:0.0`). The wrong
  GPU still collects without an error.
- Modes: `overview`, `lsc-slm` (needs `-allow-multiple-runs`), `full-compute`, `instruction-count`. Filter the progress log with
  `tr '\r' '\n' | grep -v "Executing actions"`.
- xe driver (B70): "lack of permissions" -> `dev.xe.observation_paranoid=0` from the setup above (the message names only
  i915's `perf_stream_paranoid`). The default `target-gpu` also lists the iGPU.
- VTune strips the double quotes of target arguments: pass JSON through a file. The absolute `vtune` path works without sourcing
  `setvars.sh`, which keeps oneAPI libraries out of the OpenVINO process. Limit collection with
  `-knob computing-tasks-of-interest=<kernel_pattern>*` and llm_bench `-n 1 -ic 1`; report with `-csv-delimiter tab`, select rows by
  kernel name and `Work Size:Global`.
- B70 `overview` per task: XVE active / stalled / idle, occupancy, XMX active, stall reasons (SBID, Barrier, Send, Dist/Acc, Pipe),
  `GPU L3: Busy / Average Bandwidth Read / Miss Ratio`, TLB misses, GPU memory bandwidth.
- Reading:
  - occupancy is not a speed verdict (24x gap at equal occupancy; equal time at 5.6% vs 5.5%);
  - "XMX active" counts latency (60% active ~ 32% actual throughput);
  - metrics are fractions of time; profiled time is longer (178 / 140 vs clean 137 / 123 us);
  - 0 stall PCs: hypotheses only, adopt through an A/B (ch04 §4.1.1);
  - cross-check bandwidth with computed traffic (GB/s x call time = bytes per call; B70: 9.0 GB vs 9.1 GB computed); `L3: Busy` ~100%
    is not saturation (the reference pulled 1.8x the bandwidth at the same Busy); a rising `L3 Miss Ratio` with DRAM read far below
    peak means latency;
  - compare per-type instruction totals (XMX, ALU, Send) with the reference before the stall mix: equal utilisation with +35% XMX
    instructions was redundant work (ch06 §6.8).
- GTPin source-analysis: without `-allow_sregs 1` it exits 0 with no data ("kernels not found"): confirm events and PCs exist.
  `computing-tasks-of-interest` = `pattern#callOrder...`; few iterations (2 warm-up + 2 timed). A oneDNN-microkernel native binary
  asserted (`it != _insIdByOrigOffset.end()`: ELF `st_size` smaller than the fused `.text`): fix the symbol size only in a
  profiling copy, never the product binary, and do not retry without new grounds. Trust BB sums only (in-BB distribution is
  modelled); ablate with SLM reads rather than synthetic operands; never use instrumented timings for acceptance.

> **Case (attention kernel, A770, MEASURED):** GTPin BB cycles put 49% and 28% of the time in the two operand loaders, and load ablation independently gave 7 ms and 6.8 ms; two independent pieces of evidence agreeing established "operand load is ~70% of the time".

## IGC ShaderDump / ocloc / iga64 (ch07 §7.4)
- A small script that compiles a variant (optionally at 128 GRF) and summarizes send / dpas / spill pays off; read it first (one
  changed the working directory and cleaned up).
- Scratch comes from `.zeinfo`; the runtime value is cliloader `SPILL=`. Offline ISA can differ: conclude only after reproducing it
  with the runtime options and the zebin actually loaded. Filter the `//.declare` header and `strings libigc.so`.
- Confirmed in ISA: IGC sinks loads to their use (`loads -> sync.allwr -> dpas` every step); the executed ISA corrected a reader
  hypothesis; `-cl-intel-no-prera-scheduling` leaves the ISA identical (do not record it as "tried"); `__asm__ volatile("":::"memory")`
  scalarizes block reads and spills; same-meaning sources varied +-40% and some 256-GRF configurations were wrong (verify every
  variant). Signature table: `xe-spill-isa-profiling`.

## Cycle-counter phase timer (ch07 §7.5)
- `__builtin_IB_read_cycle_counter()` works on DG2 (1 tick ~ 1.08 ns); write per-WG ticks into a debug buffer argument.
- Instrumentation changes the ISA (158 vs 152 us; +1-8% on other shapes) and phases include inactive-SG and barrier waits: ratios
  only for hypotheses; confirm any fix with an uninstrumented paired A/B.

## Microbenchmarks: A770 ceilings (ch07 §7.6)
| Item | Value |
|---|---|
| `dpas.8x8` f16 | 1 in flight per thread (~30 ns, even with 8 accumulators); saturates at >= 4 threads/EU: 104 TFLOPS at 128 GRF, 116 at 256 |
| `dpasw` | same speed as `dpas`; the opcode is not a performance cause |
| L1-hit block read | 64 B: 2.84 msg/clk/core, 256 B: 0.93 msg/clk; L1 hit latency ~137 ns |
| L3 stream / SLM block read / GDDR | ~4.1 TB/s / up to 12.4 TB/s / 2-3 TB/s |
| Occupancy | 256 GRF 4 threads/EU, 128 GRF 8; unchanged at SLM 18-31 KB/WG, halved at 47.7 KB (SLM/WG rounds up to 16/32/64 KB) |

Ceilings locate a kernel; do not convert microbench throughput into kernel speed.

## Timing discipline (ch07 §7.7)
1. One GPU job at a time (benchmarks, dumps, VTune / GTPin); confirm the previous process finished (rc).
2. Median of same-round paired ratios; report per-arm medians and the paired ratio; never pass a threshold by rounding.
3. Both cadences, `queued32/gap0` and `batch1/wait_each/gap200us`; the first wait_each call is cold and bimodal (20-40 vs 100-140 us);
   adopt only what wins in both.
4. State warm-up and rounds; repeat with the seed and the arm order changed.
5. Accuracy before performance; discard the times of FAIL variants.
6. Keep result files, the exact command, the source SHA256 and the reference binary together, with failed / excluded runs and reasons.
7. Absolute paths in scripts; filter large output; do not edit a running script (ch05 §5.1).
8. An idle-gap effect (+0.7-5.9% at gaps of 0 / 200 / 1000 us) is "cadence sensitivity" unless the sampled clock and throttle reason
   prove power.
9. llm_bench prints sub-model times in whole ms: time the sub-model alone (compile, first infer, 2 s settle, warm-up, median of 30,
   one process per case).

## Clock and power: the pin is a request (B70, ch07 §7.8)
- `min_freq` = `max_freq` (`/sys/class/drm/card<N>/device/tile0/gt0/freq0/`) is a request; sample `act_freq`, `throttle/status`,
  `throttle/reasons` (`pl1`, `pl2`, `pl4`, `prochot`, `thermal`, `vr_tdc`) during the run (read-only, no root).
- 32K prefills at a 2800 MHz pin: busy means 2321 / 2238 MHz (plateau 2133-2167), `pl2` in 68-78% of busy samples; 8K: ~2545 MHz, 4%;
  an 1800 MHz pin: flat, 0% `pl2`. PL2 (`power1_cap` 230 W, package <= 64 C) capped it, not temperature.
- `act_freq` = 0 is idle: count busy samples only; whole-run means mix kernels.
- A kernel A/B at one length stays fair at the pin; comparisons across sizes or across layers that run at different times need a
  fixed clock below the limit (two variants: 6-10% apart at 32K, 0.2% at a fixed clock). Changing the pin needs root: when lowering
  set `min_freq` first, when raising `max_freq` first.
