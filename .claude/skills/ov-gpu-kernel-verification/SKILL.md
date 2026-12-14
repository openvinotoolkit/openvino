---
name: ov-gpu-kernel-verification
description: >
  Prove and measure a change to an OpenCL kernel of the OpenVINO intel_gpu plugin on Intel
  Xe GPUs: offline proof levels for behaviour-preserving changes (JIT text, tokens, ISA,
  built binary, output checksum), A/B attribution with both controls, negative controls,
  accuracy checks (test data that hides errors, layer-0 oracle, bit-preserving vs
  order-changing changes), benchmark and performance-claim discipline, execution and
  environment pitfalls. Use before claiming that a kernel change preserves behaviour, is
  correct or is faster, when bisecting a kernel failure, or when reviewing kernel results.
  Do NOT use to find an unknown bottleneck (use ov-gpu-kernel-perf) or for model-level
  accuracy debugging with tensor dumps (use ov-debug).
---

All proof levels, rules and pitfall catalogues are in the guide
[src/plugins/intel_gpu/docs/ocl_perf_guide/](../../../src/plugins/intel_gpu/docs/ocl_perf_guide/README.md)
(chapters 01-09, "ch05 §5.4" = chapter 05, section 5.4). This skill only routes to them: read the section
before applying it, and treat its numbers as valid only for the device and conditions stated there.

1. Working rules (one change per A/B, approval before long runs, out-of-scope findings): ch05 §5.1.
2. Read the sections for the claim:

   | Claim or task | Sections |
   |---|---|
   | "Behaviour preserved" without a GPU: proof levels, workflow, false proofs, recipe per kind of change | ch05 §5.2 |
   | Knob A/B without a rebuild | ch05 §5.2.5, ch04 §4.6 |
   | Attribution, both controls, negative controls, bisecting a failure | ch05 §5.4, §5.6 |
   | Accuracy: test data that hides errors, layer-0 oracle, bit-preserving vs order-changing | ch03 §9, ch09 §9.4 |
   | Speedup claim: measurement method, clock, device-USM inputs | ch05 §5.5, ch07 §7.7-§7.8 |
   | Inline vISA change | ch08 §8.5 |
   | Xe-HPG (SG8) port without a DG2, and on a DG2 | ch01 §11, ch04 §4.13 |
   | Experiment and result records | ch09 §9.5 |

3. Check the run environment against ch05 §5.3 and ch09 §9.6 (device selection, switches that never took
   effect, stale baselines).
4. Before reporting, go through the checklist in ch05 §5.9, including its regression-risk and closure
   items, with the labels (MEASURED / ASSUMED) the README conventions define.
