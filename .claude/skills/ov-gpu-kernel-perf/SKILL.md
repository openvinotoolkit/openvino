---
name: ov-gpu-kernel-perf
description: >
  Investigate why an OpenCL kernel of the OpenVINO intel_gpu plugin on Intel Xe GPUs is
  slower than expected or than a reference implementation: comparison validity, bottleneck
  decision tree, profiling with cliloader, VTune, GTPin, cycle counters and microbenchmarks,
  register spill / TPM and GEN ISA analysis (IGC dump, ocloc, iga64), 256 GRF and occupancy,
  clock throttling, compiler-upgrade regressions. Use when the bottleneck of a kernel or a
  performance gap is not yet explained, or when profile or ISA data of a kernel must be
  collected or read. Do NOT use to write the kernel change (use ov-gpu-kernel-design), to
  prove a change or claim a speedup (use ov-gpu-kernel-verification), or for model-level
  slowness not yet traced to one kernel (use ov-debug).
---

All procedures, tool commands and measured cases are in the guide
[src/plugins/intel_gpu/docs/ocl_perf_guide/](../../../src/plugins/intel_gpu/docs/ocl_perf_guide/README.md)
(chapters 01-09, "ch06 §6.4" = chapter 06, section 6.4). This skill only routes to them: read the section
before applying it, and treat its numbers as valid only for the device and conditions stated there.

1. Make the comparison valid before measuring anything: ch06 §6.1.
2. Follow the investigation procedure, ch06 §6.4, with the decision tree in ch09 §9.1. Pick one tool per
   question: ch07 §7.0, ch06 §6.5.
3. Read the sections for the symptom:

   | Symptom or question | Sections |
   |---|---|
   | Large or unexplained gap to a reference | ch06 §6.1-§6.5 |
   | Ratio to the reference drifts with problem size; clock throttling vs cache knee | ch06 §6.7, ch07 §7.8 |
   | Same utilisation as the reference but slower | ch06 §6.8 |
   | Slower after a driver / IGC upgrade; `TPM=` on every shape | ch06 §6.9, ch02 §10.3, ch04 §4.9 |
   | Branch vs reference build gap; faster in the bench than in the model | ch06 §6.6, §6.10, §6.11 |
   | Spill, `TPM=`, scratch, 256 GRF, occupancy | ch04 §4.0-§4.5, §4.14 |
   | Reading ISA, ocloc splice, iga64, `always_inline` | ch04 §4.3-§4.4, §4.6-§4.8 |
   | cliloader, kernel source / binary dumps, standalone harness | ch07 §7.1-§7.2 |
   | VTune, GTPin | ch07 §7.3, ch04 §4.1.1 |
   | Phase timers, microbenchmark ceilings | ch07 §7.5-§7.6, ch04 §4.12 |
   | Xe-HPG (DG2) measurement, GPU hang | ch04 §4.13, ch07 §7.6 |
   | Effect sizes: which change is worth trying first | ch09 §9.2-§9.3 |

4. Timing rules for every tool: ch07 §7.7. Environment traps: ch05 §5.3, ch09 §9.6.
5. Record and report as in ch06 §6.4 step 9 and ch05 §5.9, with MEASURED / ASSUMED labels (README
   conventions). To change the kernel, use `ov-gpu-kernel-design`; to prove the fix and claim the gain,
   use `ov-gpu-kernel-verification`.
