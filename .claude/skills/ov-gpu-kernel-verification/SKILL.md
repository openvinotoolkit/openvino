---
name: ov-gpu-kernel-verification
description: >
  Prove and measure a change to an OpenCL kernel of the OpenVINO intel_gpu plugin on Intel
  Xe GPUs: offline proof levels for behaviour-preserving changes (JIT text, tokens, ISA,
  built binary, output checksum), A/B attribution with both controls, negative controls,
  accuracy checks (test data that hides errors, layer-0 oracle, bit-preserving vs
  order-changing changes), benchmark and performance-claim discipline, execution and
  environment pitfalls. Use before claiming that a kernel optimization or refactoring
  preserves behaviour or is faster, when attributing a performance or accuracy change to one
  kernel change, or when a test is meant to prove a kernel fix (it must fail without the
  fix). Do NOT use to write the change (use ov-gpu-kernel-design), to find an unknown
  bottleneck (use ov-gpu-kernel-perf) or for model-level accuracy debugging with tensor
  dumps (use ov-debug).
---

All proof levels, rules and pitfall catalogues are in the guide
[src/plugins/intel_gpu/docs/ocl_perf_guide/](../../../src/plugins/intel_gpu/docs/ocl_perf_guide/README.md)
(chapters 01-10, "ch05 §5.4" = chapter 05, section 5.4). This skill only routes to them: read the section
before applying it, and treat its numbers as valid only for the device and conditions stated there.

Chapter files:

- ch01 [01-dpas-and-tiling.md](../../../src/plugins/intel_gpu/docs/ocl_perf_guide/01-dpas-and-tiling.md)
- ch02 [02-memory-io-prefetch-barriers.md](../../../src/plugins/intel_gpu/docs/ocl_perf_guide/02-memory-io-prefetch-barriers.md)
- ch03 [03-numerics-quantization.md](../../../src/plugins/intel_gpu/docs/ocl_perf_guide/03-numerics-quantization.md)
- ch04 [04-spill-isa-profiling.md](../../../src/plugins/intel_gpu/docs/ocl_perf_guide/04-spill-isa-profiling.md)
- ch05 [05-methodology-and-pitfalls.md](../../../src/plugins/intel_gpu/docs/ocl_perf_guide/05-methodology-and-pitfalls.md)
- ch06 [06-performance-gap-investigation.md](../../../src/plugins/intel_gpu/docs/ocl_perf_guide/06-performance-gap-investigation.md)
- ch07 [07-profiling-tool-cookbook.md](../../../src/plugins/intel_gpu/docs/ocl_perf_guide/07-profiling-tool-cookbook.md)
- ch08 [08-inline-visa-asm.md](../../../src/plugins/intel_gpu/docs/ocl_perf_guide/08-inline-visa-asm.md)
- ch09 [09-general-lessons-for-new-kernels.md](../../../src/plugins/intel_gpu/docs/ocl_perf_guide/09-general-lessons-for-new-kernels.md)
- ch10 [10-fp8-e4m3-kernels.md](../../../src/plugins/intel_gpu/docs/ocl_perf_guide/10-fp8-e4m3-kernels.md)

1. Working rules (one change per A/B, approval before long runs, out-of-scope findings): ch05 §5.1.
2. This is a routing table: pick the rows that match the claim and read only their sections; if no row
   matches, pick the chapter from the guide README.

   | Claim or task | Sections |
   |---|---|
   | "Behaviour preserved" without a GPU: proof levels, workflow, false proofs, recipe per kind of change | ch05 §5.2 |
   | Knob A/B without a rebuild | ch05 §5.2.5, ch04 §4.6 |
   | Attribution, both controls, negative controls, bisecting a failure | ch05 §5.4, §5.6 |
   | Accuracy: test data that hides errors, layer-0 oracle, bit-preserving vs order-changing | ch03 §9, ch09 §9.4 |
   | Speedup claim: measurement method, clock, device-USM inputs | ch05 §5.5, ch07 §7.7-§7.8 |
   | Inline vISA change | ch08 §8.5 |
   | fp8 (e4m3) kernel: exact emulation, producer bytes, tails, negative controls, model-level KL | ch10 §10.8 |
   | Negative controls and kernel A/B by source injection; plugin-only e2e A/B | ch07 §7.1 |
   | Kernel timing from gtests on a dGPU | ch05 §5.3 E34 |
   | Xe-HPG (SG8) port without a DG2, and on a DG2 | ch01 §11, ch04 §4.13 |
   | Experiment and result records | ch09 §9.5 |

3. Check the run environment against ch05 §5.3 and ch09 §9.6 (device selection, switches that never took
   effect, stale baselines).
4. Before reporting, go through the checklist in ch05 §5.9, including its regression-risk and closure
   items, with the labels (MEASURED / ASSUMED) the README conventions define.
