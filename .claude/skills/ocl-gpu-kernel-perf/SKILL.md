---
name: ocl-gpu-kernel-perf
description: Entry point for developing, optimizing and debugging OpenCL kernels on Intel Xe GPUs in OpenVINO intel_gpu (DPAS/XMX, subgroup/workgroup tiling, 2D block IO, prefetch, split barrier, int8/u4 dequant, register spill, ISA dump, VTune/GTPin, A/B attribution, benchmark discipline, performance gap, new kernel). Routes to the specialised xe-* / ocl-* skills and the ocl_perf_guide chapters. Use first when working on any GPU OpenCL kernel.
---

# Xe OpenCL kernels: entry skill

Guide: `src/plugins/intel_gpu/docs/ocl_perf_guide/` (chapters 01-09). Numbers in the chapters hold only for the device, clock and workload stated there.

## Symptom / task -> skill

| Situation | Skill | Chapter |
|---|---|---|
| Choosing the DPAS operand mapping, subgroup/workgroup tiling or GRF mode; wrong output after a tiling change | `xe-dpas-kernel-design` | 01 §2-§4, §7 |
| Threads per WG vs work per thread; a register cap that forces re-reads (ratio to the reference grows with problem size) | `xe-dpas-kernel-design` | 01 §8, §8.4 |
| Illegal or corrupt block reads, block IO disabled by a host gate, rows shorter than 64 B, scalar gathers, padded views, OOB | `xe-block-io-prefetch-barrier` | 02 §2.1, §3, §4.5, §9, §11 |
| Fewer/wider reads, a prefetch that costs more than it saves, split barriers, store order / store sectors | `xe-block-io-prefetch-barrier` | 02 §5.4, §7.6, §8, §10 |
| int8/u4 -> f16 dequant (`0x6480`), scale/zp folding, exact widen with a non-integer zp, bf16, -inf/NaN in reductions, accuracy regressions, test data that hides errors | `ocl-quant-numerics` | 03 §0.1, §4, §4.8, §5, §8, §9 |
| Spill, `TPM=`/scratch, 256 GRF, ISA dump, ocloc splice, `inline` vs `always_inline` | `xe-spill-isa-profiling` | 04 |
| A kernel slower after a driver/IGC upgrade, `TPM=` on every shape (private array in scratch) | `xe-spill-isa-profiling`, `ocl-kernel-performance-investigation` | 02 §10.3, 04 §4.9 A, 06 §6.9 |
| Proving behaviour preserved, A/B, attribution, negative controls, oracle design, speedup claims | `ocl-kernel-ab-methodology` | 05 |
| Large or unexplained gap vs a reference; is the comparison valid? | `ocl-kernel-performance-investigation` | 06 §6.1, §6.4, §6.5 |
| Ratio to the reference drifting with problem size, suspected clock throttling | `ocl-kernel-performance-investigation`, `xe-profiling-tools-cookbook` | 06 §6.7, 07 §7.8 |
| Same utilisation as the reference but slower; a skip that wins on one shape and loses on another | `ocl-kernel-performance-investigation`, `ocl-kernel-dev-lessons` | 06 §6.8, 09 §9.3 #18-19 |
| Branch vs reference build gap; faster in the bench but not in the model | `ocl-kernel-performance-investigation` | 06 §6.6, §6.11 |
| Running cliloader, VTune, GTPin, IGC dump/ocloc/iga64, phase timers, microbenchmarks, a standalone harness, clock sampling | `xe-profiling-tools-cookbook` | 07 |
| IGC sinks loads or splits packing into movs -> inline vISA; verifier errors; wrong asm results | `xe-visa-inline-asm` | 08 |
| Porting an Xe2 SG16 kernel to Xe-HPG SG8 | `xe-hpg-porting` | 01 §11, 02 §5.3, 04 §4.13 |
| Starting a new kernel, planning a performance investigation, gate design, experiment discipline | `ocl-kernel-dev-lessons` | 09 |

## Common principles

1. Numerical correctness before performance: check NaN/Inf, accumulator type, precision conversion, quantization, dynamic shape and shape inference.
2. No performance claim without a measurement. State the hardware, clock, repetitions and metric, and label MEASURED vs ASSUMED.
3. An A/B differs in exactly one thing; a one-sided control is a hypothesis. Run the negative control before the fix.
4. Static metrics (instruction counts, ocloc spill, occupancy %) are clues. Runtime `SPILL=`/`TPM=` and a matched device-time A/B decide.
5. Test data can hide errors: prove the check can fail (negative control, NaN-poisoned output, non-degenerate data).
6. Get approval before long or heavy runs on shared hardware; propose exact command blocks with predicted values; plan before code changes; record out-of-scope findings instead of fixing them.
7. On multi-GPU machines select the device explicitly (`--device_suffix=<n>`, numbering differs per machine) and confirm the kernel that actually dispatched (`OV_VERBOSE=4`).
8. A build option can compile env switches out: confirm a switch took effect, e.g. from the dumped kernel source.

## First 5-minute check

- Hardware family: Xe2 (SG16) or Xe-HPG (SG8)? For a port, start with `xe-hpg-porting`.
- Which kernel and device actually ran, inputs in device memory (`usm_device`), and the final-linked native binary of the reference (06 §6.1).
- Long or heavy runs: sample the clock actually reached (`act_freq`, `throttle/reasons`); a pin is a request (07 §7.8).
- After a driver/IGC upgrade every older number is stale: re-measure the baseline and read `SPILL=`/`TPM=` on every kernel first (09 §9.6).
- Large unexplained gap: comparison validity -> runtime evidence -> one profiler per question -> ISA -> matched A/B (06 §6.4).
- Wrong output: block IO legality / host gate (02 §2.1, §3), tiling invariants (01 §4), padding/OOB (02 §11), producer/consumer bound (09 §9.3 #3). Before blaming the consumer, run the same test on another implementation and check the producer's bytes (05 §5.6 #1, #45).
