---
name: xe-visa-inline-asm
description: Playbook for writing and reviewing inline vISA assembly (__asm__ volatile with .decl / alias, lsc_load, dpas / dpasw, regions, predicates and labels) inside Intel Xe-HPG (DG2, SG8) OpenCL kernels when IGC sinks loads, scatters VNNI packing into movs or swings with source variants - when to use it and when not, syntax, verified patterns, inline-verifier limits, 16 recorded failure modes, verification protocol, pre-integration review. Use when considering, writing or reviewing inline asm / native code in an OpenCL GPU kernel.
---

# Inline vISA assembly in OpenCL kernels

Source: guide ch08 (`src/plugins/intel_gpu/docs/ocl_perf_guide/08-inline-visa-asm.md`). Everything here comes from standalone
experimental kernels on DG2; this asm was never integrated into a product kernel. That project met its performance target first and
left an OpenCL C / intrinsic conversion to a maintainability review, so read §4 also as a pre-integration review checklist.
Bottleneck procedure: ch06 / `ocl-kernel-performance-investigation`; ISA reading: `xe-spill-isa-profiling`; SG8 port:
`xe-hpg-porting`.

## 1. When, and when not (ch08 §8.1, §8.6)
Use asm only after source-variant ablation plus the ISA have shown that scheduling, message shape or packing instructions are the
bottleneck. The evidence that justified it:
- IGC sinks OpenCL C block reads / gathers to just before the DPAS: `loads -> sync.allwr -> dpas` every step, no overlap.
- `-cl-intel-no-prera-scheduling` gives identical ISA; `__asm__ volatile("":::"memory")` unrolls the block read into scalars and spills.
- VNNI packing costs ~80 word-movs per operand in OpenCL C; two native `mov <2>:uw` do it.
- Semantically equivalent source variants swung by +-40%.

Do not use it when the bottleneck is bandwidth or algorithm structure (an unnecessary pre-pass, a wrong tile); on the strength of one
good number (about 224+ asm / native variants were discarded for accuracy or performance); or in source that must stay byte-identical
for SG16 / Xe2, unless the asm sits inside an `#if` for the SG8 path and SG16 identity is proven against the base revision with an
offline ISA A/B (ch04 §4.6.4).

## 2. Syntax (ch08 §8.2)
```c
__asm__ volatile("{\n"
  ".decl PW v_type=G type=uw num_elts=256 alias=<%0,0>\n"   // reinterpret byte offset 0 of C operand %0 as uw
  ".decl P0 v_type=G type=ud num_elts=64 align=wordx32\n"   // GRF-aligned virtual register (raw payloads)
  ".decl PRED v_type=P num_elts=1\n"
  "mov (M1_NM,8) PW(0,0)<2> XW(0,0)<16;8,2>\n"              // region <vstride;width,hstride>, exec 8, mask ignored
  "lsc_load.ugm.ca.ca (M1,8) %9:d32x8 flat[%13]:a64\n"       // global, per-lane address
  "lsc_load.slm (M1_NM,1) P0:d32x64t flat[%12+0]:a32\n"      // SLM block, transposed, 256 B
  "dpas.hf.hf.8.8 (M1,8) %0.0 %0.0 P0.0 PD0(0,0)\n"          // C = C + A*B; split-matrix: dpasw.hf.hf.8.8
  "cmp.ne (M1_NM,1) PRED %7(0,0)<0;1,0> 0:ud\n(PRED) jmp (M1_NM,1) LBL\n" "LBL:\n"
  "}\n" : "=rw"(out) : "rw"(in));                           // accumulator: "+rw"
```
- `.decl NAME v_type=G type=<ud|uw|uq|f|hf...> num_elts=N [align=wordx32] [alias=<%k,off>]`; `alias` is the key tool for VNNI /
  transposed rearrangement. A local `.decl` is valid only inside its `{ }`.
- Values live in virtual registers; IGC allocates the physical GRFs.
- A uniform branch inside the asm was safer than an OpenCL C branch.
- First DPAS depth: `%null.0` (`%%null.0` in the C string) as `src0` removes the zero-init movs (142.7 -> 140.6 us, same order).

## 3. Verified patterns (ch08 §8.3)
1. A whole matmul phase in one asm block (depth loop, next-operand load, register transpose): 179.5 -> 171.6 us.
2. The second matmul in one block: `d32x64t` transposed SLM load -> 8 DPAS and the next operand load -> next uw packing.
3. `d64x4` gather + `uq` register transpose instead of `d32x8` (same 32 B/lane, same tile): 138.6 -> 129.3 us (reference 136.7).
   Native message grouping changes the compiler's lowering.
4. Clamped whole-tile matmul: clamp addresses to a valid row, always run the full DPAS, mask invalid rows to 0: 146.3 -> 134.4 us and
   323.7 -> 232.0 us. The gain came from codegen and marshalling, not provably from fewer tail iterations.
5. Address algebra only (shared column / first / last byte address + unsigned min): gap +4.06% -> +1.70%.

## 4. What broke (ch08 §8.4)
| # | Symptom | Rule |
|---|---|---|
| 1 | subgroup-varying SLM address passed as `"rw.u"`: wrong output | varying values use `rw`; isolate by splitting the bundle and removing pieces one at a time |
| 2 | 64-bit `uq` ADD lost the carry (maxabs 1.854) | `addc` (low / high) or precompute in C |
| 3 | 272-wide row: a new vector address computation broke only the upper band; cause unidentified | do not generalise; keep the original pointer and skip the absent band with a uniform native branch |
| 4 | OpenCL C skip guard around the second matmul: NaN / Inf at length 257, 256 PASS | guards near barriers / SLM as a native uniform branch inside the asm; a PASS at one length revives nothing |
| 5 | early exit of the first matmul: NaN | do not use it; keep the mask and clamp every raw load |
| 6 | producer WG tile narrowed, consumer kept the old bound: unwritten SLM read (NaN / Inf) | one bound for both: `limit = min(WG_TILE, valid - k0)` |
| 7 | labelled asm inlined twice: verifier duplicate-label error (renaming did not help) | labelled asm once per call site, or no labels |
| 8 | `lsc_load.slm d32x128t` / `d64x64t` (512 B) rejected: "more than 8 registers" | the inline verifier is narrower than nGEN: compile a one-line kernel first |
| 9 | `gather d64x8`, ExecSize 8 transposed gather, mov stride 8 (allowed 0/1/2/4) rejected | keep the error logs; do not retry the form |
| 10 | raw payload not GRF-aligned: wrong output | build payloads with `align=wordx32` or an alias |
| 11 | `dpas.w.hf...` syntax error | `dpasw.hf.hf.8.8`; check new syntax in a one-line kernel |
| 12 | 64 accumulator zero-init `mov`s | `%null.0` as `src0` of the first depth |
| 13 | first native variant wrong, `memory` clobber had no effect | = #1; a clobber is no cure; timings with wrong output are invalid |
| 14 | moving the origin of the last 8-row bundle (`min(k0+sg*8, k-8)`) failed at 129 / 511 / 513 | native only for full tiles; partial tiles take a verified path |
| 15 | 48-wide row: clamping a 32-wide output-group start shifted valid channels | clamp only when the row width is aligned to the output tile width; else a 16-wide tile |
| 16 | wrong DPAS operand source mapping (the most common mistake) | discard every result of the wrong mapping; check the mapping (ch01 §1.3) first |

## 5. Verification protocol (ch08 §8.5)
1. Get every new instruction / message / region through syntax and the verifier in a single-instruction kernel first.
2. Accuracy first: NaN poison + CPU double on all rows, then full-output bit-identical against the previous OpenCL variant for a
   change that keeps the math and accumulation order; an order-changing change only within tolerance, always recorded.
3. Boundary lengths first: 1, 16, 31, 32, 33, 64, 65, 97, 127, 129, 255, 257, 511, 513, 1025, 1033; the last band of a row; odd depth
   (5 DPAS depths failed through a `/2` floor); multiple subsequences.
4. Check spill = 0 and the send / dpas counts after every asm change (it perturbs IGC's allocation).
5. One change at a time; a candidate combining many structural changes gives only a total effect.
6. Freeze the selection policy and source SHA256 before measuring (ch09 §9.5).
7. IGC decides physical GRFs and the schedule: the same asm can time differently under another IGC version. Integration review:
   alias byte pitch / operand shape, `M1_NM` mask, barrier order, partial-row / unused-band / multi-iteration paths, clobber / liveness.
