---
name: ocl-kernel-dev-lessons
description: Cross-kernel lessons for developing and optimizing Intel Xe2/Xe-HPG OpenCL and DPAS kernels in OpenVINO intel_gpu - bottleneck decision tree, effect-size ordering, design principles (message form before tiles, live ranges, prefetch cost in cache lines, skips, register caps, private arrays, store order), accuracy discipline, fixed-policy gates and experiment management, tool/environment traps, a start-a-new-kernel checklist. Use when starting or tuning any GPU OpenCL kernel, planning a performance investigation, or reviewing a performance claim.
---

# General lessons for developing and optimizing GPU kernels

Source: `src/plugins/intel_gpu/docs/ocl_perf_guide/09-general-lessons-for-new-kernels.md` (ch09); evidence in the chapters cited per item. Numbers hold only for the hardware and conditions of their chapter.

## 1. Diagnosis (09 §9.1, §9.2)

Look in the order **measurement reliability -> spill -> message form** before textbook tuning: the first two-digit factors came from those three; tile tuning and prefetch were within the last 10%.

| Symptom | Check first -> confirm |
|---|---|
| Several to tens of times slower | Same work? kernel name/geometry, `usm_device`, final-linked reference binary, silent fallback (07 §7.1) |
| Large gap, XMX active ~2%, large spill | Limit the unroll, drop options that keep extra accumulators live; watch spill and time (06 §6.3) |
| Gap, low XMX, small spill | Load messages in the ISA (lane gather, word-mov packing, block IO disabled by alignment): separate the gate conditions, use block reads (02) |
| `sync.allwr` between `dpas` every step | IGC sank loads: change load position / message grouping, compare ISA; native may be needed (08) |
| Slow only at short lengths | Waves, prologue, pre-pass fixed cost, tile padding: small per-length geometry (06 §6.3) |
| Wins in one cadence only | Same kernel at gap 0/200/1000 µs; do not conclude power |
| Wrong only at specific lengths/widths | Producer/consumer bound, unwritten SLM, clamps: boundary scan + all rows + NaN poison |
| ±tens of % regardless of source meaning | IGC schedule, `inline` vs `always_inline`: no-op control by ISA SHA256 (04 §4.8) |
| 256 GRF removed spill but slower | Dominant cost (e.g. gathers) + halved occupancy: measure GRF/tile/SG count together (04 §4.5) |
| Ratio drifts with problem size | Clock actually reached, time / expected growth; fixed clock below the power limit; knee = working set crossing a cache size (06 §6.7) |
| Faster in the bench, not in the model | The stage (`__sa`) and variant the model runs: dump its sources, bench that exact mode (06 §6.11) |
| Prefetch costs more than it saves | Line requests per byte: stride sweep 64/128/256 B, L3-only vs L1+L3 (02 §7.6) |

## 2. Design principles (09 §9.3)

1. Message form first, tile later (9.28x and 51 -> 28 ms in two cases); separate the legality conditions to get block IO back (#1).
2. Design live ranges: a second accumulator set loses to spill; 256 GRF halves occupancy (4 vs 8 threads/EU), so check whether the tile needs it (#2).
3. One value for the producer/consumer bound of an SLM tile: `limit = min(WG_TILE, valid - k0)` on both sides; test tails separately (#3).
4. A WG barrier wherever SLM ownership changes (#4).
5. Branches change code generation: "run everything and mask" can win; an early exit produced NaN in some lowerings (#5).
6. Small shapes are a separate configuration (e.g. 8x64 tile at 128 GRF); switch the policy at the boundary (#6). Select geometry from explicit arguments; with several sequences, by the maximum length (#7).
7. Generalise by alignment/depth/active-group conditions, not specific sizes (#8). Treat each problem dimension (e.g. row width, head count) as an independent axis: an improvement on one shape can hide a defect on another (06 §6.3).
8. A pre-pass is temporary: its fixed cost (~44-110 µs) loses at short lengths; solve it inside the kernel (#9).
9. Measure hardware facts first (1 DPAS in flight per thread, dpasw ~ dpas, SLM 47.7 KB halves occupancy; microbenchmarks 07 §7.6) (#10).
10. A static tiling is a compromise over runtime shapes: model threads vs device threads, pick the smaller worst-case loss (#11).
11. Count a prefetch in cache-line requests: one per line (`clinfo` "Global Memory cache line size", 256 B on B70), into the level that misses, only where the working set exceeds that cache (#12). A faster kernel exposes more latency at the large-size end (#13).
12. "Fewer messages, more ALU" is regime-dependent and a default reaches every variant: measure short and long and every variant it compiles to, split per kernel hash, gate on compile-time features (#14).
13. When the layout does not fit the read, permute the contraction axis instead of the data (wider-pitch surface + 32b transpose; probe the builtin's lane layout first) (#15).
14. Write each DPAS operand row once on every path; fold fix-ups into the producing instruction (#16). Keep code the configuration never needs out of the hot loop (5-14%) (#17).
15. A skip is a branch every iteration pays: measure over lengths and stages per tiling (#18). Read the instruction mix against the reference before the stall mix (+35% XMX instructions = redundant work) (#19).
16. Index private arrays with compile-time constants only; a compiler upgrade is a reason to re-read `TPM=` on every kernel (#20).
17. Threads writing the same cache lines should not write them in the same order (5.75 -> 5.03 us with a per-partition start row) (#21).
18. Do not let a register cap shrink an amortization factor: move invariant data to SLM or stream it, bit-identically; a ratio that grows with problem size points at work that scales with it (#22). A load every subgroup repeats in the inner loop is a latency chain (38 -> 24 us) (#23).

## 3. Accuracy (09 §9.4)

Accuracy before timing; discard times of FAIL variants. All rows, NaN-poisoned output, fixed tolerance (`maxabs < 1e-2`, never relaxed for speed). Math-invariant changes are bit-identical to the previous variant. Use sharp inputs matching the real value distribution; check for degenerate LCG data. Boundary scan: 1, 16, 31-33, 63-65, 96/97, 127-129, 255-257, 511-513, 1024/1025/1033, 2048, 4096, 8192; odd depth, unaligned band, several sequences, padding with NaN in the physical pad. A PASS at one length does not revive a candidate (256 PASS, 257 NaN). Check the producer's bytes, not only the consumer's output (05 §5.6 #45).

## 4. Experiment management (09 §9.5)

1. Freeze the selection policy and source SHA256 before measuring; stop at the first FAIL; no cherry-picking.
2. One change at a time, controls on both sides; no-op / branch-only controls with identical final ISA SHA256.
3. Independent repeats (seed, reversed order, both cadences queued32 / wait_each gap200); no adoption of a <=2% gain before a repeat.
4. Do not pass by rounding (1.0306 vs 1.03 is a FAIL). Report arm medians and the same-round paired ratio.
5. Record failures with why and a do-not-retry list; record and exclude overlapped GPU jobs, close with a clean repeat.
6. Separate evidence layers: standalone harness PASS, product dispatch, product accuracy test, e2e, other-architecture regression gate; write coverage holes next to the PASS table.
7. Metrics are clues; the verdict is a matched device-time A/B. Instrumentation (phase timers, GTPin) is not for acceptance.

Tool and environment traps (input memory, reference binary, device selection, clocks, drivers, shared machines, arm globs, env knobs per stage): the table in 09 §9.6.

## 5. Start-a-new-kernel checklist (09 §9.7)

1. Define one call (operation, dtype, shape, layout, op attributes, device/driver, build, timing API, cadence); fix the reference binary.
2. Confirm the same work (kernel name, memory location, useful FLOPs, real element count/padding).
3. Runtime evidence first (device time + geometry, SPILL/TPM, SIMD/GRF/SLM); a length/shape scan normalised by expected growth, with the clock reached per run.
4. Several-fold gap: section 1 from the top, one profiler per question (07 §7.0).
5. A falsifiable prediction; one change, both-direction controls, accuracy -> performance; confirm JIT constants, final binary and ISA signature changed as intended.
6. Widen the gate: short/long, boundaries, shape variety, two cadences.
7. Record results, failures, coverage holes and commands with source hashes.
8. Product integration is separate: dispatch census, accuracy test with sharp inputs, other-architecture byte identity, e2e. If asm is needed, plan with the chapter 08 checklist.
