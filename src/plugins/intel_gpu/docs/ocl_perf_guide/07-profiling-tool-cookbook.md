# 07. Performance analysis tool cookbook (cliloader / VTune / GTPin / IGC / ocloc / harness / microbench)

This chapter collects in one place the tools and commands actually used in the DG2 case of chapter 06 (an attention kernel from a 24x gap to within 3% of the reference kernel), their interpretation limits, and the traps we fell into. When investigating a performance problem of a new kernel, first look at "which tool for which question" and "what that tool does not tell you", then copy the commands.

The B70 part of §7.3, §7.8, the probe calibration in §7.2 and the gemma-4 / real-model items are B70 measurements; the other numbers are MEASURED on Arc A770 (DG2, xe_hpg, OpenVINO `GPU.1`, driver 26.27.39122.14) with VTune 2026.4. On other GPUs (Xe2/B70 etc.) use the same tools but re-check the numbers and the BDF. The harnesses and helper scripts described here are not part of this repository.

## 7.0 Question → tool at a glance

| Question | 1st-line tool | What this tool does not tell you |
|---|---|---|
| Which kernels actually ran, how many times, with what geometry? | cliloader `-d -dv`, `OV_VERBOSE=4` dispatch census (needs a `-DENABLE_DEBUG_CAPS=ON` build) | Why it is slow |
| Pure GPU time of one call? | cliloader device time, the harness's OpenCL events | e2e latency, host overhead |
| Is there register spill/scratch? | cliloader `SPILL=`/`TPM=`, ocloc `.zeinfo` | Whether the spill *is the bottleneck* |
| Are the execution units idle, is DPAS used? | VTune GPU Hotspots `overview` (XVE active/stalled, XMX active, occupancy) | The source line/instruction of a stall |
| Where in the memory hierarchy is the blockage? | VTune `lsc-slm` / L3/SLM bandwidth, microbench ceilings | Latency of an individual load |
| Which basic blocks/instructions does the time concentrate in? | VTune `source-analysis` + GTPin (`bb-latency`, `mem-latency`, `instruction-count`) | Product latency, since instrumentation changes the schedule |
| What instructions did the compiler actually emit? | IGC ShaderDump, ocloc, iga64 | Execution frequency, latency hiding |
| Per-phase ratio inside one kernel (e.g. matmul / softmax / matmul)? | `__builtin_IB_read_cycle_counter` timer | Time of the uninstrumented kernel (instrumentation changes the ISA) |
| DPAS/load/SLM ceilings of this hardware? | microbenchmarks (§7.6) | Whether our kernel is limited by that ceiling |
| Is one change the cause? | Paired A/B in the harness + bidirectional controls | — (a discipline, not a tool; chapter 05) |
| Did the GPU run at the clock I pinned? | `act_freq` + `throttle/reasons` sampler (§7.8) | Which kernel ran at which clock (whole-run averages mix kernels) |

## 7.1 cliloader (CLIntercept): what actually ran

```bash
CL=cliloader                                # built from opencl-intercept-layer
source build/ov_install/setupvars.sh        # caution: setupvars wipes "$@", so save the arguments before source
$CL -d -dv bin/intel64/Debug/ov_gpu_unit_tests --device_suffix=<n> \
  --gtest_filter='<perf_test_pattern>*'
```

- `-d` records device time, and `-dv` also GWS/LWS (dispatch geometry). Recording the geometry lets you check immediately "whether it actually launched with the intended tile/subgroup settings".
- The min/avg/max in the output are over the calls within one process. Run different arms as **separate processes, in ABBA order** (environment variables are cached per process).
- **On a dGPU the input memory location changes the result.** The unit-test engine allocates inputs with `allocate_memory(layout)`, which defaults to `usm_host` on a dGPU, and the kernel reads them over PCIe. In an A770 attention prefill test, usm_host came out at 151.8 ms and usm_device at about 110 ms. Make the perf test copy its inputs to `usm_device` (a test-side option) and discard usm_host results. The CPU reference still works in that mode: locking a `usm_device` buffer (`gpu_usm::lock`) stages it through a blocking copy to host memory, so keep the reference check and take those locks outside the timed region.
- Confirm which kernel was selected by its name (`<kernel_name>__<hash>`) in every arm. If the implementation's `supported()` check refuses the op, execution silently falls back to another implementation and the measurement is not a measurement of your kernel.
- The `-d -dv` output was obtained with the Debug host library. Device kernel time is JIT-compiled OpenCL and hardly depends on the host build type, but a Release re-check remains a separate item to verify.
- **Read the real configuration back from `-dv`.** GWS/LWS/SLM encode the parameters the host derived: for one decode kernel, `SLM=... GWS[ 16 x A x P ] LWS[ 16 x SG x 1 ]` gives the subgroups per WG (LWS dim 1), the row groups (`A / SG`), and the partition count P (GWS dim 2); `SLM` cross-checks the rows per WG. Aggregating per dispatch-size bucket shows wave steps (e.g. 23.9 -> 35.4 us when 256 -> 272 workgroups on the B70). A knob can move a derived parameter (16 subgroups also raised the rows per WG from 2 to 4), so do this for every arm before attributing.
- **Which variant did the model use?** Plugin or model defaults select different kernel variants (e.g. 4-bit-weight LLMs get a u4 KV cache by default; `OV_KV_CACHE_PRECISION=i8` forces i8). Confirm that a forced setting took effect from the changed hash suffix of the kernel names (`<kernel_name>__<hash>`).
- **Host-API census.** `cliloader -h` counts every OpenCL call (`clSetKernelArg`, `clFlush`, USM allocations, memcpy) per process; dividing by the decode steps compares two builds per token. An LD_PRELOAD shim that timestamps `clEnqueueNDRangeKernel`/`clFinish`/`clFlush` and splits at syncs gives the per-step kernel sequence.

- **Parse stderr, not the dumped report, for real-model runs**: with `CLI_DumpDir` the dumped `clintercept_report.txt` was
  truncated/overwritten by a second process of the same llm_bench run, while the "Device Performance Timing" block printed to stderr was
  complete. Small parsers of that block gave ms per prefill per kernel family, per-call us + REG/SLM/SPILL/GWS/LWS,
  and, for a model whose layers differ in shape, the lines of one kernel split by GWS/LWS with per-hash call counts.
- **Attribute an e2e gap in one run per arm**: the real pipeline command under `cliloader -d -dv` on both installs,
  then per-kernel totals with the build hash stripped from the names. The check is an
  equation: target-kernel delta x calls must equal the e2e delta (SD3.5: 134 us x 38 layers = 5.1 ms per step), and the sum of
  every other kernel must match (2712.6 vs 2715.2 ms). If both hold there is one cause; if the rest moves, look there first.
- **Per decode token, every kernel**: run the same prompt twice under `cliloader -d -dv`, `-ic 1` and `-ic 129`
  (`-n 1` = warm-up + 1 iteration per prompt), subtract the per-family totals and divide by runs x 128. Prefill cancels exactly,
  so the result is the decode step split by kernel family, plus per-call averages of each kernel.
  Comparing two builds this way located a long-context gap of gemma-4-26b in one kernel within one round of runs (chapter 06 §6.10).

### Kernel source/binary dump (getting the reference kernel exactly)

```bash
OV_GPU_DUMP_SOURCES_PATH=/abs/dir/ OV_GPU_MAX_KERNELS_PER_BATCH=1 \
  $CL --dump-output-binaries $BIN --device_suffix=<n> --gtest_filter=...
```

- `OV_GPU_DUMP_SOURCES_PATH` is a debug option: it needs a `-DENABLE_DEBUG_CAPS=ON` build (any build type) and is silently ignored
  otherwise. `OV_GPU_MAX_KERNELS_PER_BATCH` works in every build.
- Any directory works: the plugin appends a missing trailing `/`. An absolute path keeps the dump location independent of the working directory. While the path is set, OpenCL batches are built with an extra `-g -s <dumped file>` option. With `MAX_KERNELS_PER_BATCH=1` each kernel gets its own `.cl`, which makes comparison easy.
- The plugin dumps sources only. The native binaries come from CLIntercept `--dump-output-binaries`, which saves one `CLI_<program>_<program hash>_<compile count>_<options hash>_GPU.bin` per `clBuildProgram`.
- **A kernel built on oneDNN microkernels cannot be reproduced from the OpenCL source alone.** Recompiling the source wrapper drops the fused GEMM that nGEN splices in, and accuracy FAILs. CLIntercept saves two binaries for such a kernel: the first, from the `clBuildProgram` of the source, is from before the splice and FAILs. The comparison baseline is the second one, the **final-linked native binary** of the exact kernel, saved when the plugin rebuilds the program from the fused binary with empty build options.
- Two kernels of one primitive (e.g. a prefill and a decode variant) can share the same hash file. Do not trust the hash alone; check the **kernel name inside the ELF** (`<kernel_name>`). Using the wrong one gave an argument error (`argument-52`) or invalid timing. Make the harness refuse to launch when the expected kernel's bytes are missing.

> **Case (attention kernel, A770, MEASURED):** the reference kernel's geometry changed with the shape (head 16/32: Q tile 128 / 16 SGs; 48/64: Q128/SG32, head 64 spill 1,440 B, SLM 59,904; 80/96/128: Q32/SG16; >128 mostly Q32/SG32), so the baseline binary for every new shape must be re-dumped from the product.

### Source and build-option injection into a model run (kernel A/B without a rebuild)

CLIntercept can replace a program's source, and its build options, at `clCreateProgramWithSource` time. That gives a kernel
A/B inside the real model run (llm_bench, a gtest) with every other kernel unchanged:

```bash
# 1. dump the programs once (any build; no debug caps needed)
CLI_DumpProgramSource=1 CLI_DumpDir=/abs/dump OV_GPU_MAX_KERNELS_PER_BATCH=1 cliloader <cmd>
#    -> /abs/dump/CLI_<n>_<program hash>_source.cl (+ _options.txt)
# 2. per arm: edited copies named CLI_<program hash>_source.cl (optionally CLI_<program hash>_options.txt) in <dir>/Inject
CLI_InjectProgramSource=1 CLI_DumpDir=<dir> OV_GPU_MAX_KERNELS_PER_BATCH=1 \
  CLI_DevicePerformanceTiming=1 CLI_DevicePerformanceTimeKernelInfoTracking=1 cliloader -d -dv <cmd>
```

- The key is the hash of the whole program source as the plugin generated it. Keep `OV_GPU_MAX_KERNELS_PER_BATCH=1` in both
  steps, so the batch composition and the hash are the same. Count the "Injecting source file" lines of each run: they must
  equal the number of files written, otherwise the arm silently ran the built-in kernel.
- Re-dump whenever the plugin changes (a rebuilt plugin embeds another kernel, so the hashes differ) and for each model:
  dumps from another model, or from an older build, inject nothing.
- To A/B two kernel files, splice each file into the dumped program in place of the embedded kernel and keep the dumped JIT
  prelude. Splicing the unmodified repository file must reproduce the original shader (same ISA) as the control; then the
  unmodified injected run is the baseline of every comparison.
- An `options.txt` per hash injects build options as well (`-cl-intel-128-GRF-per-thread`, chapter 04 §4.4.2).
- The same mechanism runs negative controls on a gtest without a rebuild (a deliberately wrong kernel must fail the expected
  cases; chapter 10 §10.8).

**Plugin-only e2e A/B.** Two copies of the install's runtime library directory that differ only in
`libopenvino_intel_gpu_plugin.so`, each selected with `LD_LIBRARY_PATH`, give an e2e A/B with everything else identical
(GenAI, tokenizer, CPU plugin). Take both plugins from the build tree (`bin/`) or both from an install: the install rewrites
the RPATH, so a build-tree and an installed copy of the same source have different checksums. Run the arms interleaved and
compare the outputs (greedy MD5) as well as the latencies.

## 7.2 Standalone harness: iterating on the kernel without a product build

Rebuilding OpenVINO takes several minutes each time and mixes in host code. Kernel design exploration was done in a **standalone OpenCL harness** (not part of this repository).

- Each arm is either an OpenCL source compiled at run time (with build options) or a prebuilt native binary (e.g. the final-linked reference binary). The problem shape, warm-up and iteration counts are parameters, and a verify mode checks the arms against a CPU reference.
- To test the product kernel without a build, combine the JIT header dump with the current product `.cl` into a runnable kernel (the splice of chapter 04 §4.6). Re-assemble when the product code changes.
- Variant generation: named source edits (including phase timer insertion), rewriting the tiling defines, a valid-tiling sweep/ranking, and shape rewrites.

Traps the harness created (each one actually happened):

| Trap | Symptom | Countermeasure |
|---|---|---|
| A `#define N 256` in the variant source overrode the harness's `-DN=<value>` | If the shape does not match, the pre-arranged operand addresses are wrong and `verify FAIL` (maxabs ≈ 4.9), but **the time looks normal** | `#ifndef` guard. Look at the verify line, not just the time |
| The row-sampling verify mode **samples the reference rows with replacement** | A "fullrow PASS" label was actually a sample | An all-rows verify mode and rc=2 on accuracy FAIL |
| The harness allocated and uploaded, outside timing, pre-arranged operand buffers that are not used | Traces of the pre-pass remained in raw-only experiments | The raw-only harness refuses the allocation and the pre-pass run |
| The pre-pass option runs the pre-pass only once and AB-measures only the kernel | Misread `prepass avg 0.000` as the "included time" | Measure the pipeline including the pre-pass separately |
| The reference binary is specific to one shape (head 128, 32/8 heads) | Used on other shapes it gives wrong/invalid results | Get a new final-linked binary from the product for each shape |
| Times of failed variants | A wrong kernel gets "benchmarked" as fast | Discard the times of accuracy-FAIL variants and keep only the log |

**A probe of the live product kernel as a bench**: compile the live product `.cl` with a jit prelude, check it against a CPU reference with NaN-poisoned tails, and give it switches for a case filter, extra build options per variant, a twin kernel directory (e.g. a copy of the base revision) for A/B, raw output dumps for `cmp`, and event timing with a 256 MB fill before each launch plus `CL_KERNEL_SPILL_MEM_SIZE_INTEL`. Inputs live in device memory (`clCreateBuffer`), unlike the unit tests' usm_host.

> **Case (attention decode kernel, B70, MEASURED):** probe vs cliloader on gemma-4-26b at 33K keys: 679 vs 714 us, 398 vs 422 and 630 vs 624 for three configs; at short context the model's data stays L2-resident while the probe flushes it, so confirm short-context conclusions on the model.

**Verify accuracy before timing.** Poison the output with NaN, compare against a CPU double reference for every output element (`maxabs < 1e-2`, no relaxing the tolerance), and separately check whether the result is **bit-identical** to the previous variant (a change with the same math must be bit-identical). Use two input distributions: ordinary and *sharp*, matching the value range of the product test or the real workload. Smooth data hides errors in nonlinear steps (chapter 03, chapter 05).

> **Case (attention kernel, A770, MEASURED):** inputs with std 1 and sharp inputs (Q/K std √1.28, V std 0.1, scale 1/√head, matching the logit distribution of the product test's N(0,0.1)×gain128) were both used, because smooth data hides softmax/mask errors.

## 7.3 VTune GPU Hotspots

### Linux (Ubuntu) setup

Before collecting on Ubuntu, allow GPU metric collection and process tracing. These commands need root and relax system-wide
security settings (`ptrace_scope=0` lets any process of a user attach to any other process of that user): **the user runs
them; an agent runs them only after the user's explicit approval.** `sysctl` changes do not survive a reboot, so do this
once per boot:

```bash
sudo sysctl -w dev.i915.perf_stream_paranoid=0   # i915 driver: GPU metric streams for non-root users
sudo sysctl -w dev.xe.observation_paranoid=0     # xe driver: the same
sudo sysctl kernel.yama.ptrace_scope=0           # let VTune attach to and trace the profiled process
```

- A key exists only while its driver is loaded (a system with an i915 iGPU and an xe dGPU has both). `sysctl` reports an
  error for a missing key; ignore it.
- Restore them after profiling: the two paranoid keys to 1, `ptrace_scope` to its previous value (1 on a default Ubuntu).

### Environment and basic commands

```bash
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1
mkdir -p /tmp/vt                                  # without the parent directory the redirection fails before the GPU starts
vtune -collect gpu-hotspots \
  -knob gpu-profiling-mode=characterization -knob characterization-mode=overview \
  -knob target-gpu=0:3:0.0 -allow-multiple-runs \
  -result-dir /tmp/vt/NAME -- <command...>
vtune -report hotspots -r /tmp/vt/NAME -group-by computing-task -format csv
```

- `target-gpu` is a **PCI BDF**. On a 2-GPU system, check OpenVINO `GPU.1` (`--device_suffix=1`) and the VTune BDF separately (A770: OpenCL platform 0 / device 0 / `GPU.1` / BDF `0:3:0.0`). Profiling the wrong GPU still collects without any error.
- Wrap the above per result name and mode to get a one-line CSV summary. Modes used: `overview`, `lsc-slm`, `full-compute`, `instruction-count`, etc. `lsc-slm` needs `-allow-multiple-runs`.
- The progress log keeps overwriting one line with `\r`, so the output gets very large. Filter it with `tr '\r' '\n' | grep -v "Executing actions"`.

### B70 (xe driver) and real-model runs

- Permission: "Cannot collect GPU hardware metrics due to a lack of permissions" on the xe driver needs
  `dev.xe.observation_paranoid=0` from the setup above; the message names only i915's `perf_stream_paranoid`.
  B70 BDF `0:3:0.0`; the default `target-gpu` lists the iGPU too.
- VTune passes the target's arguments without their double quotes: an inline JSON argument breaks (llm_bench
  `--cb_config '{...}'` -> "json format is incorrect"). Pass a file path instead. The absolute `vtune` path works without
  sourcing `setvars.sh`, which keeps oneAPI libraries out of the OpenVINO process.
- Keep the collection to the kernels of interest: `-knob computing-tasks-of-interest=<kernel_pattern>*`, llm_bench `-n 1 -ic 1` (no
  decode); `-report hotspots -group-by computing-task -format csv -csv-delimiter tab`, then select rows by kernel name and
  `Work Size:Global`. A gemma-4 run at 32K took about a minute.
- `characterization-mode=overview` on B70 reports, per computing task: XVE active/stalled/idle, occupancy, XMX active, stall
  reasons (SBID, Barrier, Send, Dist/Acc, Pipe), `GPU L3: Busy / Average Bandwidth Read / Miss Ratio`, TLB misses,
  `GPU Memory Bandwidth Read/Write`. The other modes (`global-memory-accesses`, `compute-extended`, `full-compute`,
  `instruction-count`) were not used here.
- Cross-check a bandwidth against a computed traffic before reading it: L3 read GB/s x call time = bytes per call (an attention
  kernel at 8K: 1,231 GB/s x 7.28 ms = 9.0 GB against 9.1 GB computed for one operand read per workgroup). `GPU L3: Busy` near 100% is not a saturation
  verdict: the reference kernel pulled 1.8x the L3 bandwidth at the same Busy value. A rising `L3 Miss Ratio` with a DRAM read far under
  the peak points at latency, not bandwidth.

### How to read it (actual values from the chapter 06 DG2 case)

| Metric | OpenCL original | reference kernel | Interpretation |
|---|---:|---:|---|
| XVE active / stalled | 15.6% / 81.8% | 44.2% / 55.6% | Execution units underused |
| XVE occupancy | 47.9% | 49.7% | Same level → occupancy cannot explain 24x |
| XMX active | 2.0% | 24.4% | DPAS barely used |
| L3 read bandwidth | 247 GB/s | 784–858 GB/s | Only a clue, not evidence of DRAM saturation |

- **Occupancy is not a verdict on speed.** At the same occupancy there was a 24x difference, and conversely, even at low occupancy (one short shape, 5.6% vs 5.5%) the two kernels finished in the same time.
- **"XMX active" also counts latency.** A saturating DPAS microbench hits 100%, but our best kernel had an actual throughput of about 32% at XMX active 60% (cross-checked with phase timers/instruction counts).
- These metrics are *fractions of time*, not wall time. Time under profiling is longer than in a clean measurement (one shape, OpenCL/reference: 178/140 µs under profiling vs clean 137/123 µs).
- In the Xe2/B70 GPU Hotspots case there were 0 stall PCs, so nothing could be attributed to source lines/ISA instructions. In that case use the metrics only for *hypothesis generation* and adopt via A/B (chapter 04 §4.1.1).

### source-analysis + GTPin (basic block / memory latency / instruction count)

```bash
AMPLXE_MORE_GTPIN_OPTIONS='-allow_sregs 1' vtune -collect gpu-hotspots \
  -knob gpu-profiling-mode=source-analysis -knob source-analysis=bb-latency \
  -knob computing-tasks-of-interest='<kernel_pattern>*#2#1#3' -knob target-gpu=0:3:0.0 \
  -result-dir /tmp/vtsa/NAME -- <harness command>
```

(Join GTPin events to native ISA PCs to aggregate per basic block.)

- **Without `-allow_sregs 1`**, low-spill variants can return exit 0 yet have empty data ("kernels not found"). After collection, always check that real events and PCs were produced.
- `computing-tasks-of-interest` has the form `kernelNamePattern#callOrder...`. Instrumentation is slow, so run few iterations, e.g. 2 warm-up + 2 timed.
- **GTPin source-analysis failed on a oneDNN-microkernel native binary (the reference kernel) with an assertion (`it != _insIdByOrigOffset.end()`).** The ELF function `st_size` was smaller than the actual fused `.text` length. It was reproduced by fixing only the symbol size in a profiling-only *copy*; the product native/fuser was not touched. Do not retry the same failure without new grounds. Overview characterization works normally on that binary too.
- **GTPin's per-instruction cycles within a BB are a modelled distribution.** Trust only the BB sums. Ablating with synthetic operands (especially at 128 GRF) distorts the result through extra ALU/registers, so replacing the loads with SLM reads was cleaner.
- The instrumented build has a different schedule. Do not substitute instrumented results for acceptance timing.

> **Case (attention kernel, A770, MEASURED):** GTPin BB cycles put 49% and 28% of the time in the two operand loaders, and load ablation independently gave 7 ms and 6.8 ms; two independent pieces of evidence agreeing established "operand load is ~70% of the time".

## 7.4 IGC ShaderDump / ocloc / iga64: the ISA the compiler actually emitted

```bash
# dump the runtime compilation
IGC_ShaderDumpEnable=1 IGC_DumpToCustomDir=/abs/dir  <run>
# offline (no GPU needed): with the same options as the runtime
ocloc compile -file build.cl -device dg2 \
  -options "-cl-mad-enable -cl-std=CL3.0 -cl-intel-256-GRF-per-thread ..." \
  -internal_options "-cl-intel-greater-than-4GB-buffer-required -cl-intel-has-buffer-offset-arg -cl-store-cache-default=2 -cl-load-cache-default=4"
```

- A small script that compiles a variant (optionally at 128 GRF) into `.asm`/`.zeinfo` and summarizes the send/dpas/spill counts pays off. Check where such a script runs and what it deletes (one changed the working directory and cleaned up).
- spill/scratch: the scratch in `.zeinfo` (the runtime value is cliloader `SPILL=`).
- `ocloc compile` **writes `*.bin/*.spv` into the cwd.** Running it from the repository root leaves stray files there. Run it in a temporary directory or clean up afterwards.
- The `//.declare` header of `.asm` and `strings libigc.so` are huge. Narrow the output with grep.
- Offline ISA can differ from the runtime. Write conclusions only after confirming reproduction with the runtime options and the zebin actually loaded.
- Reading signatures (detailed table in chapter 04 §4.4): the `dpas` count and the instructions between them, `load.ugm.d32x8t` (block transposed), `send`/`sync.allwr` (waiting for load completion), `spill`/scratch fill, `goto/join` (dynamic branch).

### Examples of what was confirmed in the ISA

| Observation | Conclusion |
|---|---|
| IGC **sinks loads to right before their use**. At 128 GRF every step is `loads → sync.allwr → dpas`; even with full unroll at 256 GRF they are hoisted only about 20 lines ahead | Latency is exposed at every step. Moving a load earlier in the source may not change the ISA, so check with the ISA |
| In the original kernel one operand was already a 32 B dword block read and only the other repeated lane gather+pack | Corrected the "both operands are scalar gathers" hypothesis. Look at the **executed ISA** first, not the source path |
| After limiting unroll, scratch fill ~104x lower, spill 7,872→704 B | The load count was unchanged, but spill reloads were a large part of the time |
| The full-tile guard cut dynamic goto/join by about 85.8% | 28→19 ms from control-flow cost alone at the same send count |
| `-cl-intel-no-prera-scheduling` is accepted but the ISA is identical | Do not record an ineffective option as "tried"; confirm with an ISA diff |
| `__asm__ volatile("":::"memory")` breaks block reads into scalar loads and causes spill | A compiler barrier is not free |
| Source variants with the same meaning varied by ±40%, and some 256-GRF fuse configurations were wrong | Verify accuracy for every variant. Keep the possibility of an IGC miscompile open |

## 7.5 In-kernel cycle counter phase timer

`__builtin_IB_read_cycle_counter()` works on DG2 (1 tick ≈ 1.08 ns). Insert phase timers into the kernel source (a variant-generation step) and record per-WG ticks into a debug buffer passed as an extra kernel argument.

> **Case (attention kernel, A770, MEASURED):** ticks per iteration at head 128, 4096 tokens: first matmul 5,068 / row max 1,784 (barrier wait 607) / exp 2,533 (split wait 139) / second matmul 5,116, total 14.5K; replacing the pre-arranged global operands with SLM reads cut 1,230 and 1,460 ticks → global latency ≈ 19%, SLM operand latency ≈ 15%, serial DPAS ≈ 2.7K per phase.

Limits (always observe them):
- **Instrumentation changes the ISA and the schedule.** For one shape the instrumented kernel took 158 µs vs 152 µs uninstrumented; on other shapes +1~8%. Use phase ratios only for *hypothesis generation*, not for acceptance timing or exact latency attribution.
- The phases mix in the waits of inactive SGs and barrier synchronization (the "max" phase looked like 53%, but that included inactive-SG waiting).
- Always confirm the effect of a fix derived from these values with a paired A/B of the *uninstrumented* kernel.

## 7.6 Microbench

Microbenchmarks worth having: a runner, DPAS peak, load bandwidth, SLM bandwidth, ALU IPC, reordering, a cycle-counter runner. Use them to gauge where a kernel stands relative to the hardware ceilings. A770 measurements:

| Item | Value |
|---|---|
| dpas.8x8 f16 | A thread has **only 1 in flight at a time** (~30 ns each, even with 8 independent accumulators). Saturates at ≥4 threads per EU: 128 GRF 10.05 ns/dpas = 104 TFLOPS, 256 GRF 9.04 ns = 116 TFLOPS. Operand values do not affect speed |
| dpasw | Same speed as dpas. The src1 sharing order also does not affect time → do not conclude that the opcode itself is a performance cause |
| L1 hit block read | 64 B messages 2.84 msg/clk/core, 256 B 0.93 msg/clk (~240 B/clk). L1 hit latency ≈ 137 ns |
| L3 stream | ≈ 4.1 TB/s (72 B/clk/core) |
| SLM block read | Up to 12.4 TB/s (215 B/clk/core) |
| GDDR | 2–3 TB/s |
| Occupancy | 256 GRF 4 threads/EU (occupancy ~50%), 128 GRF 8 threads/EU. No change at SLM 18–31 KB/WG, **halved at 47.7 KB** (SLM/WG is rounded up to 16/32/64 KB) |

Do not convert microbench throughput into overall kernel speed. Microbenchmarks are for knowing the ceilings and message costs.

- **Check that a DPAS microbenchmark runs the DPAS you think.** An integer accumulation chain (int8 DPAS) is reassociable, so the
  compiler may fold or hoist part of it: confirm the exact `dpas` count of the loop body in the ISA and vary the data and the
  order of the chains before trusting a rate.
- **A rate ratio between DPAS types is not a kernel speedup.** On Xe3p the register-microbenchmark ratio of 8-bit to f16 DPAS
  did not carry to attention kernels, which were limited by ALU issue (chapter 10 §10.7). Quote such a ratio only with
  "microbenchmark" next to it.

## 7.7 Timing discipline summary (common to all tools)

1. **Run only one thing at a time on a GPU.** If benchmarks, compiler dumps, VTune/GTPin, or native dump diagnostics overlap, the measurements in that interval are invalid. In practice a measurement accidentally overlapped another test and was excluded from acceptance. Confirm that the previous GPU process completed (`rc`) before running the next.
2. **Aggregate the same-round paired ratio.** Measure candidate/reference alternately in the same round and use the median of the ratios. It can differ in the decimals from the ratio of separate median times; do not treat a value above 1.03 as PASS by rounding. Report **both** the per-arm medians and the paired ratio; do not pick just one.
3. **Look at both cadences.** `queued32/gap0` (32 kernels queued back to back) and `batch1/wait_each/gap200µs` (wait after every call). In wait_each the first call has a cold clock and cache and is strongly bimodal (20–40 µs vs 100–140 µs). Do not adopt a candidate that wins in only one of them. It was also confirmed that cliloader is not the cause (the same gap reproduces in the native harness without cliloader).
4. State the warm-up and round counts (e.g. queued warm6/48 rounds, gap warm64/256, final repeat warm8/64·warm100/512). Repeat with the seed and the arm order changed independently.
5. Accuracy before performance. Stop at an accuracy FAIL before timing, and discard the times of FAILed variants.
6. Keep the result files (JSON/log), the exact command, the source SHA256, and the reference binary used, together. Preserve failed/excluded runs with their reasons too (to prevent retries).
7. Use absolute paths in scripts. Filter large output (VTune progress logs, IGC `.asm` headers, `strings`).
8. Idle gap and clock: measuring the same kernel with gaps of 0/200/1000 µs showed a consistent +0.7~5.9% difference on some shapes, but a power/frequency cause was not proven. In that case record it only as "cadence sensitivity" and do not attribute it to power. On B70 a power cause *was* measured for long real-model runs (§7.8): attribute to power only with the sampled clock and throttle reason in hand.
9. **Check the printed resolution of an e2e metric**: llm_bench reports sub-model times in whole ms (VAE decoder "68.00 ms"), which
   hides sub-ms changes. Time the sub-model alone: compile, first infer, settle 2 s, warm up, median of 30, one process per case.

## 7.8 GPU clock and power: the pin is a request (B70)

`min_freq` = `max_freq` (`/sys/class/drm/card<N>/device/tile0/gt0/freq0/`) is a request. Under a sustained heavy load the firmware
lowers the clock anyway and reports why in `throttle/reasons` (`pl1`, `pl2`, `pl4`, `prochot`, `thermal`, `vr_tdc`, ...;
`throttle/status` 0/1). Read-only sampling needs no root:

```bash
# <sampler> <out.tsv> [interval_ms]: a small script logging t, act_freq, throttle status, reasons, card W (hwmon energy1 delta), pkg C
<sampler> run.tsv 5 & SP=$!; <run>; kill $SP
awk -F'\t' '$2>0{n++; s+=$2; if($3==1)t++} END{print n, s/n, t/n}' run.tsv   # busy samples, mean MHz, pl share
```

| Run (gemma-4-e2b) | Mean busy `act_freq` | `pl2` share |
|---|---|---|
| 2800 pin, attention kernel under development, 32K prefill | 2321 MHz (plateau 2133-2167) | 68% |
| 2800 pin, reference attention kernel, 32K prefill | 2238 MHz | 78% |
| 2800 pin, either kernel, 8K prefill | ~2545 MHz | 4% |
| 1800 pin, every sampled run (about 80 minutes of sweeps) | 1800 MHz | 0% |

- `act_freq` = 0 means idle (RC6); count busy samples only. Whole-run means mix kernels (MLP, attention) and say nothing about the
  clock during one kernel.
- At a pin above the power limit, a same-length A/B measures power-limited performance: the two arms can throttle differently
  (the 32K rows above: 2321 vs 2238 MHz, `pl2` 68% vs 78%). Report it as such, with the `act_freq` of both arms. To attribute a
  difference to the kernel change, compare at matched clocks: check `act_freq` in both arms, or pin below the limit, which
  anything compared across sizes or across layers that run at different times needs anyway (two kernel variants of one model
  differed 6-10% at 32K, 0.2% at a fixed clock). Changing the pin needs root: the user changes it; an agent changes it only
  after the user's explicit approval. When lowering set `min_freq` first, when raising `max_freq` first.
- Power was capped by PL2 (`power1_cap` 230 W, package at most 64 C), not by temperature.
