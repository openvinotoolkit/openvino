---
name: ocl-kernel-performance-investigation
description: Investigate large or unexplained Intel Xe GPU OpenCL kernel performance gaps in OpenVINO intel_gpu - comparison validity (dispatch, device memory, final-linked reference binary, same work), runtime timing with cliloader, VTune/GTPin, compiler ISA, matched A/B attribution, ratios drifting with problem size (clock throttling vs cache knee), equal utilisation but slower, compiler-upgrade regressions, bench vs model mismatch, branch vs reference build gaps. Use before tuning when the bottleneck is not yet established.
---

# OpenCL GPU kernel performance investigation

Use when a kernel is unexpectedly slower than a reference kernel or build, regressed without explanation, or when profile counters disagree with device time. This skill diagnoses; prove a change with `ocl-kernel-ab-methodology`, go deeper on scratch/ISA with `xe-spill-isa-profiling`.

Source: `src/plugins/intel_gpu/docs/ocl_perf_guide/06-performance-gap-investigation.md` (ch06); tool commands and limits in ch07 (`xe-profiling-tools-cookbook`), inline vISA in ch08, lessons in ch09, benchmark discipline in ch05.

## 1. Make the comparison trustworthy (06 §6.1)

1. **Kernel that actually ran**: `OV_VERBOSE=4` dispatch census or cliloader kernel names, every arm. A fallback after an applicability-gate refusal, a skip or a swallowed build failure is not a measurement of the candidate.
2. **GPU and memory location**: on multi-GPU systems check the OpenVINO device suffix and the VTune GPU BDF separately. Unit-test inputs can default to `usm_host` on a dGPU; use `usm_device` (a `usm_host` run read inputs over PCIe and was discarded).
3. **Real reference binary**: a source wrapper or an early `clBuildProgram` dump can miss a microkernel fused only at final link; use the final-linked binary and check the kernel name.
4. **Same work**: input values/dtypes, shape, layout, op attributes, index ranges, subgroup/WG placement, warm-up, enqueue cadence. Compute any difference in work or padding before comparing efficiency.
5. **Kinds of time**: device kernel time, primitive pipeline time and e2e latency are different metrics; measure a pre-pass separately.
6. **Repetitions and order**: no single mean for few calls; pinned clock, ABBA or independent re-measurement, same-round paired ratios, both cadences (queued and wait-each). Do not pass a threshold by rounding.

## 2. Procedure (06 §6.4)

1. Define the problem as one exact call: operation, actual dispatch, shape/layout/dtype, attributes, data placement, device/driver, build, timing API, cadence.
2. Confirm comparability (above). Mark product path vs standalone probe. For a branch vs reference build, diff the per-step kernel sequence and host-API census before any kernel analysis; a missing upstream commit is a suspect (§6.6).
3. Cheap runtime evidence: device time and geometry, `SPILL=`/`TPM=`, SIMD/GRF/SLM, call count, min/median or paired ratio. Occupancy explains utilisation, it is not a verdict on speed.
4. One profiler per question (table below); if the output does not answer the question, do not add a heavier profile.
5. Make the most plausible cause falsifiable: a predicted observation, not "memory-bound"; set up the controls (bit-identical / no-op arm).
6. One change per A/B; confirm before and after that the JIT config, final binary and ISA signature changed as intended.
7. Accuracy of a fast kernel first: every row/channel, NaN/Inf, tails, partial tiles, padded/dynamic layouts, data that does not hide read errors.
8. Widen the gate: short/long, boundaries, odd tails, head counts, cadences. Harness, product dispatch and e2e are different stages of proof.
9. Record measured/predicted, device/driver/clock, options/JIT constants, source/native hash, exact arms and commands, warm-up/repetitions, failed/excluded runs, coverage holes.
10. If the ratio changes with problem size, separate the clock from the kernel first (section 4.2 below).
11. Serialize GPU measurements: no overlapping benchmarks, dumps or VTune/GTPin on one GPU; fresh result directories; discard suspect runs.

## 3. Which tool answers which question (06 §6.5, 07 §7.0)

| Tool | Good question | Cannot tell alone |
|---|---|---|
| cliloader `-d -dv` / CLIntercept | Which kernels ran, how often, device time, dispatch geometry | e2e latency, source-level cause |
| VTune GPU Hotspots | Which candidate active/stalled/occupancy/XMX/memory point to | A source line without stall PCs; stall % as wall time |
| VTune source-analysis + GTPin | Load/latency/instruction events per native PC / basic block | Product latency (instrumentation changes the schedule); incomplete mapping |
| IGC ShaderDump / ocloc / iga64 | Memory messages, DPAS, spill/scratch, control flow actually emitted | Frequency, cache hits, latency hiding; cross-check offline vs runtime first |
| Component microbench | Ceilings and message costs of DPAS/load/SLM/ALU | Whether the whole kernel hits that limit |
| Phase cycle counter | Relative phase cost in one diagnostic build | Acceptance timing (instrumentation changes ISA) |

- Record VTune version, driver and Metrics Discovery versions, GPU BDF, workload/repetitions, selected kernel, knobs and result id (04 §4.1.1). Exit code 0 is not validity: confirm GPU metrics and PC records exist (GTPin needed `AMPLXE_MORE_GTPIN_OPTIONS='-allow_sregs 1'`; without it "kernels not found" with exit 0). Map addresses only to the exact zebin in the result.
- Spill bytes, instruction count, bandwidth and occupancy are independent clues; a speed conclusion needs a matched device-time A/B.

## 4. Patterns by symptom

### 4.1 e2e gap against another build (06 §6.6, §6.11; 07 §7.1)
- Run the pipeline under `cliloader -d -dv` once per arm; check target-kernel delta x calls = e2e delta, with the sum of every other kernel as the control.
- Diff the per-step kernel sequence (LD_PRELOAD shim or `cliloader -h` host-API census). Credit a cause only when both controls reproduce it (reference without the feature = branch, branch with the feature = reference). Test a platform hypothesis by forcing the condition.
- Before benching, read the stage and variant the model really runs (kernel row `__sa` = shape-agnostic; dumped jit for features passed as tensors); bench exactly that; key rules on op-level properties.

### 4.2 Ratio changes with problem size (06 §6.7; 07 §7.8)
1. Clean the axis: inputs from one source, time normalised by the expected growth of work; locate the knee.
2. Sample the clock reached (`act_freq`, `throttle/reasons`), not the pin; repeat the sweep at a fixed clock below the power limit (B70: PL2 held a 2800 MHz pin at 2133-2167 MHz in long runs; 1800 MHz had 0 `pl2`).
3. Match the knee to a working set crossing a cache size; profile both ends at the fixed clock (rising L3 miss ratio with DRAM read far under peak = latency, not bandwidth).
4. Falsify with value-preserving changes (reorder, prefetch) so a bit-identical check covers correctness; cost a prefetch in cache-line requests (stride 64/128/256 B: +17.0/+4.4/-0.5%).
5. Adopt the narrow form and measure where it does not apply.

### 4.3 Gap that grows with the problem in a per-token loop (06 §6.10)
- Per-token kernel time: two cliloader runs differing only in generated tokens (`-ic 1` / `-ic 129`), per-family totals subtracted, divided by runs x 128.
- Read the dispatch geometry before guessing (LWS/GWS give derived parameters); check how often each input block is read per output.
- Sweep existing knobs before code (needs a build with the debug knobs compiled in). A standalone probe is a bench only after it reproduces the in-model per-call times. Keep changes data-movement-only so bitwise checks cover them; bench every shape the new rule reaches.

### 4.4 Equal utilisation, slower (06 §6.8)
- Compare per-type instruction totals (XMX, ALU, Send) before the stall mix: equal XVE active / XMX busy with +35% XMX instructions was redundant work.
- Bound a candidate with the ideal layout first; remove a confound shared by both arms before attributing the rest. A skip is a branch every tile pays: measure per configuration and length.

### 4.5 Slower after a compiler upgrade (06 §6.9)
- Re-measure the baseline under the installed driver; read `TPM=`/`SPILL=`. `TPM=` with no `//.spill size` is a private array (name it from `alloca`s in `*_optimized.ll`); GRF modes and IGC knobs do not fix it, compile-time indices do.
- Calibrate a standalone probe against cliloader at the real dispatch size; sweep every shape after the fix (removing one cost can expose another); judge a writer by its bytes.

## 5. Turn evidence into a testable cause

- Read the executed ISA before labelling a path (one operand was already a block read; only the other gathered).
- Separate spill from other private memory: runtime `SPILL=`/`TPM=`, compiler scratch metadata and the actual scratch sequence answer different questions.
- Do not optimise one summary metric: 256 GRF removed spill and lost; 99% occupancy coexisted with 52% stalled; L3 bandwidth alone did not prove saturation.
- Count executed messages, useful work, padded/tail work, SLM traffic and producer/consumer bounds instead of inferring cost from source.
- Inline vISA fixes message order, but IGC still allocates physical GRFs and schedules; the same asm can change with the IGC version. Use it only after the structure is right, and validate product integration separately (08 §8.5-§8.6).

> **Case (attention kernel, A770, MEASURED):** a 24x prefill gap closed by single-change matched A/Bs (not additive): runtime spill 7,872 B and XMX active 2.0% vs 24.4% -> ISA showed scratch fill and a V-only lane gather; unroll limits 126.8 -> 51.0 ms; V block read 28.2; K full-tile guard 19.0 (goto/join -85.8%); dropping an extra accumulator 11.8; tile-major pre-pass 5.1; 256 GRF tile 4.25 vs reference 4.52. A length scan then showed the pre-pass losing at short lengths (44-47 µs fixed cost), so the final candidate read raw operands in one kernel with vISA. It passed a standalone gate (candidate <= reference x 1.03, worst +2.6234%) that proves only its matrix; the product path is a separate kernel and the 3% result does not transfer to it.

## 6. Close honestly

Report the measured baseline, the strongest supported cause, the A/B behind it, rejected hypotheses and remaining coverage, each labelled measured or predicted with device, input, binary/source hash, options, repetitions, cadence and metric. Keep proof levels apart: a profiler finds a candidate; a device-time A/B attributes a change on that workload; a shape/cadence matrix establishes a gate; product dispatch, product correctness and e2e establish integration.
