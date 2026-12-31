# Intel Xe OpenCL kernel guide: development, optimization and debugging

A guide for writing, optimizing and debugging OpenCL kernels of the OpenVINO intel_gpu plugin on Intel Xe GPUs with
XMX (Xe2 and Xe-HPG, and fp8 on Xe3p). It covers DPAS/XMX use and tiling, the memory path (2D block IO, prefetch,
barriers), numerics of quantized data, register spill and ISA analysis, A/B and benchmark methodology, performance-gap
investigation, profiling tools, inline vISA, general lessons for new kernels, and fp8 (e4m3) kernels. It does not depend
on any particular kernel.

The material was learned while building and tuning an attention kernel family. Where an example helps, it appears as a
self-contained case box:

> **Case (attention kernel, <hardware>, MEASURED|ASSUMED):** what was tried, the number, the lesson.

Conventions:

- Hardware: **B580** = Arc B580 and **B70** = Arc Pro B70 (both Xe2, SG16), **A770** / **DG2** = Arc A770 (Xe-HPG,
  SG8). `bmg` / `dg2` are the `ocloc -device` names. **Xe3p** = an Xe3p dGPU with native e4m3 DPAS and conversions
  (gfx 35.11, SG16; `ocloc -device 35.11.0`). Its measurements are not published: Xe3p cases give the direction of a
  result and the lesson, without numbers.
- **MEASURED** = measured on that hardware; **ASSUMED** = derived from code, static ISA or a model, not measured.
  A number without a device in its sentence carries the device of its section or case.
- Section numbers are stable identifiers. Gaps in the numbering are intentional, so references stay valid.

## Chapters

| Chapter | Content |
|---|---|
| [01-dpas-and-tiling.md](01-dpas-and-tiling.md) | DPAS built-ins and register layout, operand mapping (lane = column), subgroup / workgroup tiling of a fused two-GEMM kernel, the tiling invariants that silently give wrong answers, GRF mode, threads per workgroup vs work per thread, problem-dimension tails, SLM vs SLM-free, the SG16 → SG8 rewrite pattern, choosing a tiling |
| [02-memory-io-prefetch-barriers.md](02-memory-io-prefetch-barriers.md) | 2D block IO legality (width / pitch / base), transform / transpose limits, base fixup and padded views, contraction-axis permutation, sub-64 B rows, classic / 1D / local block IO, prefetch, split barriers, scalar gathers vs block-readable layouts, write path and store sectors, OOB / dynamic shape |
| [03-numerics-quantization.md](03-numerics-quantization.md) | numerics rules (NaN / Inf, accumulators, rounding order), int8 / u4 → f16 widening (`0x6480`), dequant identities around DPAS, VNNI-stride dequant, bf16, accuracy verification method |
| [04-spill-isa-profiling.md](04-spill-isa-profiling.md) | spill / TPM diagnosis, runtime vs static ground truth, ISA dump, ocloc splice, iga64, reading ISA, 256 GRF trade-off, kernel embedding (.cl → .inc), `always_inline`, removing spill, unroll traps |
| [05-methodology-and-pitfalls.md](05-methodology-and-pitfalls.md) | working style, proving "behaviour preserved", execution / environment pitfalls (E1-E32), attribution and verification rules, performance-claim discipline, pitfall catalogue, checklist |
| [06-performance-gap-investigation.md](06-performance-gap-investigation.md) | making a comparison trustworthy, a reusable investigation procedure, what each tool can answer, and cases (a different cause per workload, a 24x gap closed step by step, clock throttling vs a cache knee, redundant work, a compiler-upgrade regression, per-token decode time, benchmarking in the model's run mode) |
| [07-profiling-tool-cookbook.md](07-profiling-tool-cookbook.md) | commands, interpretation limits and traps of cliloader, standalone harnesses, VTune, GTPin, IGC dump / ocloc / iga64, cycle counters, microbenchmarks, timing discipline, GPU clock and power |
| [08-inline-visa-asm.md](08-inline-visa-asm.md) | when inline vISA (`__asm__` with `.decl` / alias / `lsc_load` / `dpas`) helps, syntax, verified patterns, verifier constraints, what broke, verification protocol |
| [09-general-lessons-for-new-kernels.md](09-general-lessons-for-new-kernels.md) | bottleneck decision tree, effect sizes, design principles, accuracy and experiment discipline, tool pitfalls, checklist for a new kernel |
| [10-fp8-e4m3-kernels.md](10-fp8-e4m3-kernels.md) | fp8 (e4m3) kernels on Xe3p: device gate and toolchain traps, built-ins and operand layouts, format traps (NaN, no Inf, exact widen), scale choice and `hi` + `lo` split, conversion cost, masks and register allocation, when e4m3 DPAS pays, verification, checklist |

Agent skills that route to these chapters:
[`ov-gpu-kernel-design`](../../../../../.claude/skills/ov-gpu-kernel-design/SKILL.md) (writing, modifying or porting a
kernel), [`ov-gpu-kernel-perf`](../../../../../.claude/skills/ov-gpu-kernel-perf/SKILL.md) (an unexplained performance
gap, profiling, spill and ISA) and
[`ov-gpu-kernel-verification`](../../../../../.claude/skills/ov-gpu-kernel-verification/SKILL.md) (proving a change,
A/B, accuracy checks, performance claims). The skills hold no rules of their own: fix a rule here, in its chapter.

## Technique → chapter

| Technique | Chapter |
|---|---|
| DPAS built-ins, operand forms, VNNI, SG8 vs SG16 | 01 (§1-§2, §11) |
| subgroup / workgroup tiling, tiling invariants, SLM sizing | 01 (§3-§4, §12) |
| GRF mode, 256 GRF and occupancy | 01 (§7), 04 (§4.5) |
| threads per workgroup vs work per thread, low-register layouts | 01 (§8) |
| tails and sizes that are not multiples of 16 | 01 (§9) |
| 2D block IO read / transform / transpose legality, base fixup | 02 (§1-§4) |
| reading rows narrower than 64 B, permuting the contraction axis | 02 (§4.3-§4.5) |
| classic, 1D and local (SLM) block IO | 02 (§5) |
| software prefetch, L3-only prefetch, split barriers | 02 (§7-§8) |
| scalar gathers vs block-readable layouts | 02 (§9) |
| write path, store sectors, private arrays in scratch after a compiler upgrade | 02 (§10), 04 (§4.9) |
| OOB, padding, dynamic shapes | 02 (§11) |
| int8 / u4 → f16 widening, exact widen with a non-integer zero point | 03 (§4) |
| folding scale / zero point outside DPAS, VNNI-stride dequant | 03 (§5-§6) |
| test data that hides errors, layer-0 oracle, bit-preserving vs order-changing changes | 03 (§9), 05 (§5.4) |
| spill, TPM, ISA dump, ocloc splice, iga64, `always_inline` | 04 |
| kernel embedding (.cl → .inc) and codegen traps | 04 (§4.7) |
| proof levels of a behaviour-preserving change, negative controls | 05 (§5.2, §5.4) |
| execution / environment traps | 05 (§5.3), 09 (§9.6) |
| benchmark discipline, clock pin vs PL2, device-USM inputs | 05 (§5.5), 07 (§7.7-§7.8) |
| an unexplained performance gap | 06 |
| cliloader, VTune, GTPin, cycle counters, microbenchmarks, standalone harness | 07 |
| inline vISA | 08 |
| starting a new kernel | 09 |
| register allocation mode (`//.RA type`), hybrid vs graph coloring, removal ceilings | 04 (§4.4.2, §4.11) |
| cost of rows outside a 2D surface (Xe3p), read-ahead of staged operands | 02 (§4.1, §7.7, §11) |
| kernel A/B inside a model run (cliloader source / option injection), plugin-only e2e A/B | 07 (§7.1) |
| inputs in host memory on a dGPU (model metadata, unit-test buffers) | 05 (§5.3 E33-E34) |
| fp8 (e4m3): device gate, built-ins, operand layouts, scales, conversions, verification | 10 |
| strided e4m3 widen / pack in inline vISA | 08 (§8.3), 10 (§10.5) |

## Before you read

- Numbers are tied to the hardware, driver and compiler version they were measured with. Re-measure on yours; an IGC
  upgrade alone changed kernel speed and spill (chapter 06 §6.9).
- Static ISA counts are evidence about the code, not about time. Runtime `SPILL=` / `TPM=` and device timing decide.
- Some tools the chapters describe (A/B harnesses, standalone harnesses, ISA splice scripts) were local tools and are
  not part of this repository. The chapters describe what they do so they can be rebuilt.
- Items whose evidence is incomplete are marked ASSUMED, unconfirmed or "hardware not recorded". Do not promote them to
  rules without a measurement.
