---
name: ov-gpu-kernel-design
description: >
  Write, modify or port the source of an OpenCL kernel of the OpenVINO intel_gpu
  plugin on Intel Xe GPUs with XMX (Xe2 SG16, Xe-HPG SG8, fp8 on Xe3p): DPAS operand mapping and
  subgroup/workgroup tiling, GRF mode, 2D block IO legality and host gates, prefetch,
  split barriers, SLM, OOB and dynamic-shape safety, int8/u4/e4m3 dequantization and precision
  rules, porting an SG16 kernel to Xe-HPG, inline vISA. Use when writing a new XMX kernel
  (one that uses DPAS or 2D block IO) or porting one between SG16 and SG8, or when changing
  the tiling, GRF mode, block IO, prefetch / barriers, SLM, tails / OOB handling,
  accumulator or dequantization of an existing XMX kernel, or the host code that gates,
  tiles or dispatches it. Do NOT use
  to find why a kernel is slow (use ov-gpu-kernel-perf), to prove a change or claim a
  speedup (use ov-gpu-kernel-verification), or for model-level debugging (use ov-debug).
---

All rules, limits and measured cases are in the guide
[src/plugins/intel_gpu/docs/ocl_perf_guide/](../../../src/plugins/intel_gpu/docs/ocl_perf_guide/README.md)
(chapters 01-10, "ch01 §4" = chapter 01, section 4). This skill only routes to them: read the section
before applying its rule, and treat its numbers as valid only for the device and conditions stated there.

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

1. Read the guide README (conventions, evidence labels) and find the target: Xe2 (SG16, 2D block IO) or
   Xe-HPG (SG8, no 2D block IO), ch01 §1; for fp8 (e4m3) on Xe3p, ch10 §10.1.
2. This is a routing table: pick the rows that match the task and read only their sections; if no row
   matches, pick the chapter from the guide README.

   | Task | Sections |
   |---|---|
   | DPAS built-ins, operand forms, register layout, which matrix is A / B | ch01 §1-§2 |
   | Subgroup / workgroup tiling, SLM size; wrong output after a tiling change | ch01 §3-§4, §12 |
   | GRF mode, threads per workgroup vs work per thread, register budget | ch01 §7-§8, ch04 §4.5 |
   | Tails, sizes that are not multiples of 16 | ch01 §9 |
   | SLM vs SLM-free | ch01 §10, ch02 §6 |
   | 2D block read / transform / transpose / prefetch legality, host gates, base fixup, padded views | ch02 §1-§4 |
   | Rows shorter than 64 B, classic / 1D / local block IO, fewer and wider reads | ch02 §4.3-§5 |
   | Software prefetch, split barriers | ch02 §7-§8 |
   | Scalar gathers, relayout, per-row scale / zero-point loads | ch02 §9 |
   | Write path, store sectors, private arrays | ch02 §10, ch04 §4.9 |
   | OOB, padding, dynamic shape | ch02 §11 |
   | NaN / Inf, accumulator type, precision conversion | ch03 §0, §5.2-§5.3 |
   | int8 / u4 widening, scale / zero-point folding, VNNI-stride dequant, bf16 | ch03 §4-§8 |
   | `inline` vs `always_inline`, unroll guards | ch04 §4.8, §4.10 |
   | Porting an SG16 kernel to Xe-HPG (SG8) | ch01 §11 |
   | Inline vISA | ch08 |
   | FP8 (e4m3) storage or DPAS: device gate, built-ins, operand layouts, scales, conversions | ch10 |
   | Masks / guards and the register allocation mode (`//.RA type`) | ch04 §4.4.2, ch10 §10.6 |
   | Producer-side operand layout for 8-bit data; rows outside a 2D surface | ch10 §10.2, ch02 §4.1, §11 |
   | Read-ahead of operands staged in SLM | ch02 §7.7 |
   | Starting a new kernel | ch09 §9.3, §9.7, ch01 §12 |
   | What already failed | ch01 §13, ch02 §12, ch04 §4.11 |

3. Keep numerical correctness first (ch03 §0) and change one thing at a time (ch05 §5.1). For a tiling,
   record the chosen configuration and the invariant checks as in ch01 §12 step 9.
4. Before reporting the change as behaviour-preserving or faster, or relying on a test as proof of a fix,
   follow `ov-gpu-kernel-verification`.
