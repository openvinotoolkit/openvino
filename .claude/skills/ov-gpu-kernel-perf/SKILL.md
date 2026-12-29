---
name: ov-gpu-kernel-perf
description: >
  Investigate why an OpenCL kernel of the OpenVINO intel_gpu plugin on Intel Xe GPUs is
  slower than expected or than a reference implementation: comparison validity, bottleneck
  decision tree, profiling with cliloader, VTune, GTPin, cycle counters and microbenchmarks,
  register spill / TPM, register allocation mode and GEN ISA analysis (IGC dump, ocloc, iga64),
  256 GRF and occupancy,
  clock throttling, compiler-upgrade regressions. Use when the bottleneck of a kernel or a
  performance gap is not yet explained, or when profile or ISA data of a kernel must be
  collected or read. Do NOT use to write the kernel change (use ov-gpu-kernel-design), to
  prove a change or claim a speedup (use ov-gpu-kernel-verification), or for model-level
  slowness not yet traced to one kernel (use ov-debug).
---

All procedures, tool commands and measured cases are in the guide
[src/plugins/intel_gpu/docs/ocl_perf_guide/](../../../src/plugins/intel_gpu/docs/ocl_perf_guide/README.md)
(chapters 01-10, "ch06 §6.4" = chapter 06, section 6.4). This skill only routes to them: read the section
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

1. Make the comparison valid before measuring anything: ch06 §6.1.
2. Follow the investigation procedure, ch06 §6.4, with the decision tree in ch09 §9.1. Pick one tool per
   question: ch07 §7.0, ch06 §6.5.
3. This is a routing table: pick the rows that match the symptom and read only their sections; if no row
   matches, pick the chapter from the guide README.

   | Symptom or question | Sections |
   |---|---|
   | Large or unexplained gap to a reference | ch06 §6.1-§6.5 |
   | Ratio to the reference drifts with problem size; clock throttling vs cache knee | ch06 §6.7, ch07 §7.8 |
   | Same utilisation as the reference but slower | ch06 §6.8 |
   | Slower after a driver / IGC upgrade; `TPM=` on every shape | ch06 §6.9, ch02 §10.3, ch04 §4.9 |
   | Branch vs reference build gap; faster in the bench than in the model | ch06 §6.6, §6.10, §6.11 |
   | Spill, `TPM=`, scratch, 256 GRF, occupancy | ch04 §4.0-§4.5, §4.14 |
   | Reading ISA, ocloc splice, iga64, `always_inline` | ch04 §4.3-§4.4, §4.6-§4.8 |
   | Hybrid vs graph-coloring allocation; a removal ceiling slower than a real variant | ch04 §4.4.2, §4.11 |
   | A lower-precision DPAS (e4m3, int8) gains less than its rate; conversion moves | ch10 §10.5, §10.7, ch09 §9.1 |
   | Kernel A/B inside a model run without a rebuild (source / option injection) | ch07 §7.1 |
   | dGPU: inputs in host memory (model metadata, gtest buffers) | ch05 §5.3 E33-E34 |
   | cliloader, kernel source / binary dumps, standalone harness | ch07 §7.1-§7.2 |
   | VTune, GTPin | ch07 §7.3, ch04 §4.1.1 |
   | Phase timers, microbenchmark ceilings | ch07 §7.5-§7.6, ch04 §4.12 |
   | Xe-HPG (DG2) measurement, GPU hang | ch04 §4.13, ch07 §7.6 |
   | Effect sizes: which change is worth trying first | ch09 §9.2-§9.3 |

4. Timing rules for every tool: ch07 §7.7. Environment traps: ch05 §5.3, ch09 §9.6.
5. Record and report as in ch06 §6.4 step 9 and ch05 §5.9, with MEASURED / ASSUMED labels (README
   conventions). To change the kernel, use `ov-gpu-kernel-design`; to prove the fix and claim the gain,
   use `ov-gpu-kernel-verification`.
