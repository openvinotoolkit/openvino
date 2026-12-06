---
name: xe-spill-isa-profiling
description: Playbook for diagnosing register spill, scratch / private memory (TPM), 256-GRF and occupancy problems in Intel Xe2 / Xe-HPG OpenCL (DPAS) kernels in OpenVINO intel_gpu - cliloader SPILL= / TPM= / REG lines, IGC ShaderDump, ocloc splice A/B without a rebuild, iga64 disassembly, ISA signatures, inline vs always_inline, unroll guard shape, runtime-indexed private arrays, levers with evidence. Use for "spill", "TPM", "scratch", "256 GRF", "ISA dump", "ocloc", "iga64", "always_inline", "unroll", "r[a0]".
---

# Xe spill / ISA playbook

Source: guide ch04 (`src/plugins/intel_gpu/docs/ocl_perf_guide/04-spill-isa-profiling.md`) plus ch07 §7.4. Tiles: ch01 /
`xe-dpas-kernel-design`; memory messages: ch02 / `xe-block-io-prefetch-barrier`; dequant numerics: ch03; measurement: ch05 /
`ocl-kernel-ab-methodology`; tool commands: ch07 / `xe-profiling-tools-cookbook`; large gaps: ch06 /
`ocl-kernel-performance-investigation`; Xe-HPG: `xe-hpg-porting`.

## 0. Rules
- No performance claim without a device measurement; give hardware and conditions and mark MEASURED / ASSUMED.
- Spill is often a symptom: find *why* so many values are live before shrinking spill bytes (ch04 §4.0, §4.5.3).
- Static ISA shows structure; cliloader device time judges performance (ch04 §4.0).
- Correctness gate on every change: NaN / Inf, f32 accumulator, precision-conversion order, dynamic shape (shape_info). A tile
  override can give silently wrong output with no crash and no spill (ch04 §4.14).
- A new `.cl` file needs a cmake rerun (GLOB is configure-time) (ch04 §4.7).
- Propose runs as exact command blocks with predicted values (ch05 §5.1).

## 1. Observe: runtime ground truth (ch04 §4.2)
```bash
ARGS=("$@")    # setupvars.sh wipes "$@" with `set --`: save the arguments first
source <build>/ov_install/setupvars.sh
cliloader -d -dv python <llm_bench>/benchmark.py -d GPU.<n> -m <model> -n 1 -ic 4 -pf <prompt.jsonl> 2>&1 | grep -E "<kernel_pattern>"
```
- Line: `<kernel_name>__<hash>_sa SIMD16 REG128|REG256 [SPILL=N] [TPM=N] SLM=N GWS[..] LWS[..]`; no `SPILL=` when 0.
- Judge spill / TPM only from the runtime line (or `CL_KERNEL_SPILL_MEM_SIZE_INTEL`). ocloc spill matched once (2688 B) and was
  wrongly 0 for 4 candidates of a 256-GRF sweep that spilled 3.3k-19k B at runtime (ch04 §4.11-8).
- Multi-GPU: select the dGPU (`--device_suffix=<n>` / `-d GPU.<n>`); otherwise the iGPU runs, possibly another implementation.
- Configs that should differ but show identical SLM / GWS / LWS: the toggle never applied (arguments lost to setupvars, or the path
  never launched the kernel).
- occupancy % is not a speed metric (the highest, 70%, was the slowest). `-d -dv` is host-bound: compare summed per-kernel device
  time, not e2e.
- VTune GPU Hotspots only narrows hypotheses; with 0 stall PCs no source-line attribution; map addresses only to the exact zebin in
  that result; record VTune / driver / Metrics Discovery versions and the BDF (ch04 §4.1.1).

## 2. Classify (ch04 §4.1, §4.9-A)
| Observation | Meaning | First response |
|---|---|---|
| `TPM>0`, no spill, scratch store / load in the hot loop | private array with a runtime index | compile-time index or select chain + `sub_group_broadcast` (one kernel: private ops 4 -> 0, 0.8% device time) |
| same `TPM=N` at every shape, new after a compiler upgrade, no `//.spill size` | IGC 2.41 no longer promotes a uniform runtime index; `*_optimized.ll` keeps the `alloca` (two helpers' arrays may be merged) | full-range `unroll_for` + uniform `if`, write `if (s == slot) a[s] = v` over every slot, read through a select chain (a writer kernel: `TPM=576`, 322 -> 172 us). 256 GRF and IGC knobs do not help; a `half16` with a runtime subscript avoids scratch but was slower |
| `SPILL>0` | register pressure (many independent gathers live at once, large tiles) | load geometry first, then tile / GRF (§7 below) |
| `grep spill` matches the `.asm` | meaningless: `-abortOnSpill` in `//.full_options` | read `//.spill size`, `//.private memory size`, `.zeinfo` |

## 3. Get the ISA without a rebuild (ch04 §4.3, §4.6, §4.7)
1. Dump: `OV_GPU_DUMP_SOURCES_PATH=<abs dir>/ OV_GPU_MAX_KERNELS_PER_BATCH=1` (standalone `.cl` with the jit prelude; needs an
   `ENABLE_DEBUG_CAPS` build; strip the trailing `/* Build Log */`) and `IGC_ShaderDumpEnable=1 IGC_DumpToCustomDir=<dir>` (`.asm`,
   `.visaasm`, `.ll` stages, `.zeinfo`, `*_options.txt`). Names are hashes: `grep -lE 'kernel <kernel_name>' <dir>/*.asm`. One kernel
   per batch hides `FUNC()` name collisions. Not `cliloader --dump-kernel-isa-binaries` (raw GEN, no ELF).
2. ocloc: `ocloc compile -file X.cl -device bmg -options '<*_options.txt>' -internal_options '<*_internal_options.txt>'`. `bmg` = B70 /
   B580, `xe2` = the lnl-m iGPU, DG2 = `dg2`; `-cl-mad-enable` inside `-options`. Run in a temp dir (it writes `*.bin` / `*.spv` to
   the cwd).
3. Splice: dump prelude up to a stable marker + `#include "<worktree>/<kernel>.cl"`; delete the swept `#define`s with `sed` and supply
   them again. A ShaderDump `.cl` can hold a batch (`//====`): cut out the target's jit section.
4. Prove reproduction first: the HEAD splice must match the runtime instCount / spill / dpas / hash (one kernel: spill 2688 B;
   dpas 32 = 32, inst 3039 = 3039). Use a dump of the build you splice; compare absolute instCount / spill only within one table.
5. Disassemble a zebin: `readelf -S -W X.bin | grep '] .text.<kernel_name>'` -> `dd` -> `iga64 -p=xe2 -d`. A kernel built on oneDNN
   microkernels hides its GEMM (`dpas.8x1 ... null` + `0xFADECAFE`); ocloc on it gives ~709 fake instructions: never quote them.
6. After a build, confirm the intended text is in the `.inc` (raw-string chunks joined), the linked plugin `.so` and
   `ov_gpu_unit_tests` (its own static copy).

## 4. Read the ISA (ch04 §4.4, ch07 §7.4)
| Signature | Meaning / response |
|---|---|
| many `load.ugm.d8u32/d16u32 (1\|M0)` | SIMD-1 scalar gather, usually per-row scale / zp: one wide load (row per lane) + `sub_group_broadcast` (128 -> 0, B580) |
| dozens of `load.ugm.d8u32 (16\|M0)` | mid-size per-lane gather, too many messages: target `d32xKt` wide transposed or `load_block2d` |
| `load_block2d.ugm.*` / `.d32t` | 2D block read / 32b transposed read (rules: ch02) |
| `dpas.8x8` count | IGC peels the first iteration (52 = 2 x 26): the steady state is half. 0 on DG2 = DPAS dropped |
| `dpas.8x1 ... null` + `0xFADECAFE` | microkernel placeholder, not compute |
| many strided `mov` (`<2>`, `<4;1,0>`) | int8 -> f16 widen + VNNI repack; the repack is IGC's floor, the convert chain is not |
| per element `mov :b <4;1,0>`, `<2>:w <- :b`, `<2>:hf <- :w`, `:uw <- <2;1,0>:uw` | `(half)(char)byte` / `(half)nibble`: 4-5 movs per element; exact widen on a 16-bit word (`as_half(0x6480 ^ b) - 1152`): `mov` 5,147 -> 2,003 in one int8 loop (ch03 §4.8) |
| `mov <2>:hf ... :w` + `:uw<2>` repack | half intermediate: dequant arithmetic in float, `(half)` once at the end |
| 16 `mov` of a DPAS operand after a branch merge | phi copies: write each row once on every path (AND with a broadcast mask, not `if`) |
| `load.slm.d64x64t` + 8 `mov (16) r<1>:d r<2;1,0>:d` | `ulong4` read reinterpreted as `int8`, deinterleaved per read; pays only when memory-bound (ch02 §5.4) |
| `r[a0]` surge | private array under a lane-varying loop variable / runtime index (2 -> 274, 1.8x slower) |
| backward branch (target on an earlier line) | a rolled loop (a forward `goto` is a predicated skip); bounds the hot loop body |
| `goto/join` collapse, `load.ugm.d32x8t` 51 -> 27 | unroll lost (guard shape, §6 below) |
| `loads -> sync.allwr -> dpas` every step | IGC sinks loads to their use: latency exposed; moving a load in the source may not change the ISA |
| `sync.*` +-1..5 | SWSB jitter if send / dpas / math / load / store / call counts and barriers are unchanged |
| zeinfo `disable_mid_thread_preemption` true -> None | IGC ~600-instruction threshold, not functional |
| `call` / `ret` | a helper was not inlined |
| `numGRF=256` / `-TotalGRFNum 256` | 256 GRF mode |
- Region profiles (landmarks: first dpas, `math.exp`, SLM barrier, `store.slm`) are static counts, not time (ch04 §4.4.1).
- `-cl-intel-no-prera-scheduling` is accepted but leaves the ISA identical; `__asm__ volatile("":::"memory")` splits block reads into
  scalar loads and spills (ch07 §7.4).

## 5. 256 GRF and occupancy (ch04 §4.5)
- `-cl-intel-256-GRF-per-thread` halves threads per EU. Alone on non-spilling default tiles it lost: 2.18M -> 2.73M ns (+25%, B70).
- It pays only as a pair with larger tiles that spill at 128 GRF (7.0% faster than the reference kernel, B70).
- Gather-bound kernels: 256 GRF removed the spill and was +47% (2688 -> 0 B) and +70% (5952 -> 0 B) slower; the fix that won the latter
  *raised* spill 5952 -> 13760 B. Spill bytes are not the objective.
- A per-arch 256 default is legitimate when measured (DG2: every measured tile spilled at 128). A GRF debug switch can be overridden
  by such a force or compiled out: check `*_options.txt` before trusting a 128 / 256 comparison.
- Occupancy has two axes (WG count vs threads per WG): 8 -> 16 subgroups per WG was 2.07x faster at one shape and neutral or
  worse at another (discriminator: >= 16 output tiles per subgroup). "More SLM -> lower occupancy" was refuted on the device
  (ch04 §4.11-3).

## 6. IGC pipeline traps (ch04 §4.8, §4.10)
- Helpers only as `__attribute__((always_inline)) inline` (one project macro). A plain `inline` helper switches the whole module's
  pipeline: 121 of 122 configs graded C; an unrelated identity helper reproduced it.
- The ISA still moves with `always_inline` when: a parameter cast widens (pass `size_t lane` + `int lane_i`), a branch on a parameter
  becomes constant (test at the call site or in `#if`), combined coordinates are passed (pass the leaves), the helper declares arrays
  (declare in the caller, pass `__private` pointers), a loop-carried output stays local (use an out-parameter).
- Unroll: trip counts are macros; guards at the call site, wrapping the loop (`if (skip) return;` at the helper top lost the unroll:
  18.7 vs 5.6 us). Ablate by setting the loop bound to 0, not `if (0)` (that produced an OOB read, CL error -14).
- Loop variables subgroup-uniform; private arrays indexed only by unroll constants.
- Branch intent != codegen: IGC flattened a block-level skip (+16 instructions) (ch04 §4.11-4).
- Static instCount is not the metric: a fix with +643 static instructions was faster; the dynamic count matters (ch04 §4.10-6).
- `reqd_work_group_size` vs the enqueued LWS: `CL_INVALID_WORK_GROUP_SIZE` (-54) (ch04 §4.10-5).

## 7. Levers with evidence (ch04 §4.9)
| Lever | Evidence |
|---|---|
| select chain / compile-time indices | TPM removed (§4.9-A) |
| scalar gathers -> block reads (keep each alignment rule of the gate separate) | spill 2688 -> 0 as a by-product, 9.28x overall (B70) (§4.9-B) |
| scale / zp hoist: one wide load + broadcast, broadcast outside any per-lane guard | 128 -> 0 SIMD-1 loads, instructions 4154 -> 3504 (B580) (§4.9-C) |
| move loop-invariant data to SLM / load per-channel params with each read, instead of shrinking the work per thread | spill 17,408 B -> 0 at 128 GRF, bit-identical, 630 -> 191 us (B70) (§4.9-D, ch01 §8.4) |
| shrink the tile, keep the threads | narrower tile 146,417 vs 153,227 ns; fewer subgroups 372,628 ns with 11,776 B spill (§4.9-D) |
| 256 GRF + tile retune as a pair | §5 above |
| limit the unroll | DG2: spill 7,872 -> 704 B; not tried on Xe2 (§4.9-E) |
| host live-register estimate (budget 112) | coarse gate only: differences under ~15 GRF not separated (§4.9-D) |

No evidence: splitting a kernel to reduce spill (splitting was used only for performance).

## 8. Triage and verdict (ch04 §4.14)
1. Observe (cliloader) -> confirm the kernel launched and the configs differ (SLM / GWS / LWS) -> classify (§2 above) -> ISA via a splice
   with reproduction proven -> bound the hot loop by the backward branch and tally dpas / block2d / load kinds / wide mov / sync /
   `r[a0]` -> cause -> lever (§7 above).
2. ISA A/B: configs the change does not target keep an identical instCount + opcode histogram; on grade C diff
   `beforeUnification -> afterUnification -> optimized -> ISA` for the first divergent stage (ch04 §4.6.4).
3. Performance only by device measurement: env toggle within one binary if the build exposes the knobs; 8 runs, min / median;
   cliloader per-kernel time; against the production baseline's absolute value on the same shape.
4. Ablate with bound = 0. Equal static counts but different time: suspect store sectors / cache patterns (a store loop 4.8x slower
   with equal ISA, ch04 §4.11-6).
5. Negative control: the effect must revert with the change; no attribution from a one-sided control.
- A standalone probe matched a large ratio within 1 pp (+13.2% vs +12.1%) but not a small one (-4.4% vs parity): judge small tunings
  on the real model (ch04 §4.12).
- Observer effect: removing only one operand path's dequant made a kernel slower (28.1 -> 32.9 us, B580) (ch04 §4.11-1).
- Record failed experiments with the cause hypothesis (non-transform 8b 2D read of an int8 operand 30.8 us vs scalar 26.1 us;
  dequant in half slower; halving reads by pairing no gain) (ch04 §4.11).

## 9. DG2 / GPU hang (ch04 §4.13)
- `CL_OUT_OF_RESOURCES` / `clFinish` abort can be a hang reset: `dmesg | grep -i 'GPU HANG'` against the PID; the hanging kernel may be
  another one. An abort only inside a full sweep needs a two-sided control before blaming a switch.
- `ocloc -device dg2` spill is the compiler's value, not DG2 runtime spill or time; `dpas` count 0 = DPAS dropped.

## 10. Report
Per change or hypothesis: hardware, exact command, metric (cliloader SPILL / TPM / time, or ocloc instCount marked static),
MEASURED / ASSUMED, correctness checks done, regression risks, open questions.
