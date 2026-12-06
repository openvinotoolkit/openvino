---
name: xe-hpg-porting
description: Playbook for porting (or writing) an Intel Xe2 SG16 DPAS / 2D-block-IO OpenCL kernel for Xe-HPG (xe_hpg - DG2 / Arc A-series, ARL-H) in OpenVINO intel_gpu - SG8 DPAS operand forms (int8 A), no 2D block IO or buffer prefetch, 32 B GRF and 256 GRF, 64 KB SLM, dword block-read alignment, silent-failure traps (an SG16 short8 operand compiles with no DPAS), offline checks with ocloc -device dg2 / arl-h, negative controls, DG2 measurement rules. Use when touching xe_hpg, DG2, A770, ARL-H, SG8, SUBGROUP_SIZE 8 or a non-2D fallback path.
---

# Xe-HPG (SG8) porting playbook

Sources (guide `src/plugins/intel_gpu/docs/ocl_perf_guide/`): ch01 §1.3 and §11 (SG8 DPAS, rewrite pattern), ch02 §1, §5.1, §5.3
(no 2D block IO, dword and local block IO), ch04 §4.5 and §4.13 (256 GRF, DG2 offline checks, GPU hang), ch07 (tools, A770
ceilings), ch08 (inline vISA, DG2-only experiments). Numbers are MEASURED on an Arc A770 (DG2) unless marked; the chapters record
no ARL-H measurement beyond the missing 2D block IO (ch02 §1) and `ocloc -device arl-h` as an offline target (ch05 §5.2.2).
Related skills: `xe-dpas-kernel-design`, `xe-block-io-prefetch-barrier`, `xe-spill-isa-profiling`, `xe-profiling-tools-cookbook`,
`ocl-kernel-ab-methodology`, `xe-visa-inline-asm`.

## 1. Hardware differences
| Item | Xe2 (SG16) | Xe-HPG (SG8) |
|---|---|---|
| Subgroup size | 16 | **8** |
| DPAS A (f16 / bf16 `k16`) | `short8`: lane l = K element l, component = row | **`int8`**: lane l = K(2l, 2l+1) in one dword (low half = 2l), component = row |
| DPAS B | `int8` VNNI, lane = column N (16), dword j = K(2j, 2j+1) | same shape, N = 8 |
| DPAS C | `float8`, lane = column, component = row | same, N = 8 |
| DPAS forms | f16 / bf16 x M = 1/2/4/8 | 16/16 compile (`dpas.8xM`, exec 8) |
| 2D block read / write / prefetch, subgroup buffer prefetch | yes (`cl_intel_subgroup_2d_block_io`) | **no**: not advertised, rejected at compile time; the pragma only warns and the macro stays undefined |
| Generic `prefetch()` | - | one null-destination `load.ugm`; no effect in one recorded measurement |
| Global `uint` / `ushort` subgroup block IO | yes | yes, only with an even pitch and a 4 B-aligned address |
| Local (SLM) block IO | yes | yes, no pragma (`addr = base + j*8 + lane`) |
| Local float max atomic, split barrier, subgroup ops | yes | PASS (36/36 small kernel tests) |
| GRF | 64 B | **32 B**: 256 GRF = 8 KB/thread = Xe2 128 GRF; a 16 x 16 C tile = 4 DPAS (SG16: 2) |
| Threads per EU (A770) | - | 128 GRF: 8, 256 GRF: 4 |
| SLM per WG / max WG | 128 KiB | **64 KiB** / 1024 |
| Split-matrix MAD (`dpasw`) | - | DG2 only; same speed as `dpas` on A770 |

(ch01 §1.1, §1.3, §3.3, §7.1, §11.1; ch02 §1, §5.1, §5.3, §8; ch07 §7.6)

## 2. What the port changes (ch01 §11.2)
- SG8 changes only the code that puts the DPAS K axis on the lanes: the A operands. Code built on lane = C column (per-row state,
  broadcasts, stores, elementwise stages) is shared, so design per-row state that way and the port stays small.
- A from global: per row one `intel_sub_group_block_read((const __global uint *)row)` (8 lanes x 4 B), only when the pitch is even,
  the base 4 B-aligned (prove it once per WG) and the whole tile inside the valid depth. Otherwise a fallback that reads each lane's
  two halves as one aligned dword (dword load at `addr & ~3` + shift, ch02 §5.1). A quantized int8 A is dequantised
  `(q - zp) * scale` per element straight into the dword A (byte loads, no alignment assumption).
- A from SLM: `as_int8(intel_sub_group_block_read8((__local uint *)p))`. Make an SLM row = DPAS K (16 halves = 8 dwords) so it is one
  block-read row on both widths (ch01 §4).
- The DPAS A type: one typedef switched on `SUBGROUP_SIZE == 8`. Enable `cl_intel_subgroup_2d_block_io` only when
  `SUBGROUP_SIZE == 16` (ch01 §1.1).
- Every 2D block reader needs a non-2D path, selected by a host jit switch (subgroup size 16, Xe2+ target), not by `#ifdef`
  (ch02 §1, ch01 §11.3).
- GRF and device fit: choose the GRF mode by measurement (a per-arch 256 default is legitimate when measured, ch04 §4.5.1); one host
  function checks SLM per WG (64 KiB) and work-items per WG, GRF-aware (ch01 §3.3). Limiting the unroll cut DG2 spill
  7,872 -> 704 B (ch04 §4.9-E).

> **Case (attention kernel, DG2, MEASURED):** microbenchmark of a depth-128 mini fused kernel: 256 GRF, a 16 x 16 subgroup tile and 4 subgroups along the streamed axis was fastest with spill 0 (4 x 2 subgroups: 3353 us min); every config spilled 3.8-11 KB at 128 GRF (best 5896 us), and 16 x 32 / 32 x 32 tiles spilled even at 256 GRF. Microbenchmark only; real-model performance was not verified (ch01 §11.3).

## 3. Traps that fail silently
1. **SG16 `short8` A on SG8** compiles without error, but the ISA has no DPAS and the input loads vanish (only stores remain):
   garbage output. Put an `#error` at every point that would be silently wrong on SG8; a DG2 ISA `dpas` count of 0 is a failure
   (ch01 §1.3, ch02 §5.3, ch04 §4.13).
2. **2D block IO cannot be `#ifdef`'d**: the macro is undefined, the pragma only warns. A reader that always uses a 2D transform breaks
   the DG2 build even with every 2D switch off (ch01 §11.1, §11.3; ch02 §1).
3. **Dword block reads**: `block_read uint` at an odd row pitch was wrong (error 49), `block_read_us` at a 2 B offset was wrong, and a
   fallback of two separate `ushort` loads was miscompiled for some pitches / views (second row block wrong) (ch01 §11.2, ch02 §5.1).
4. **Per-lane vs uniform**: block read / write addresses and broadcast indices must be subgroup-uniform
   (`sub_group_broadcast(get_local_id(1), 0)`, not raw `get_local_id(1)`, ch05 §5.6 #27); keep `sub_group_broadcast` outside per-lane
   guards (ch04 §4.9-C); per-lane predicates must use the SG8 width (a wrong width is one of the negative controls below); in inline
   vISA a subgroup-varying value declared `rw.u` gave wrong output (ch08 §8.4 #1).
5. **Silent fallback**: an SG8 codegen failure can be swallowed while the kernel stages are created; another implementation then
   serves the primitive and tests PASS. Confirm the dispatch (`OV_VERBOSE=4` `Enqueue stage` lines, cliloader kernel names)
   (ch01 §11.3, ch05 §5.4 #11).
6. **Switches that do nothing**: a GRF-mode debug switch can be overridden by a per-arch force or compiled out (check `*_options.txt`,
   ch04 §4.5.3); env knobs compiled out of a build are silent no-ops (ch05 §5.3 E14).
7. **Inline vISA**: the verifier rejects 512 B `d64x64t` on DG2 ("more than 8 registers" at 32 B GRF) although nGEN emits it
   (ch02 §5.4, ch08 §8.4).

## 4. Offline checks without a DG2
1. SG16 invariance: keep SG8 code under `#if` on the subgroup size; prove the Xe2 ISA unchanged (or changed only in the intended
   configs) with an offline ISA A/B at `ocloc -device bmg` (instCount + opcode histogram) (ch04 §4.6.4, ch05 §5.2.2, ch08 §8.6).
2. SG8 jit: an xe_hpg jit dump needs a local patch that forges the device arch (not in the repository, ch04 §4.13). Dump with
   `OV_GPU_DUMP_SOURCES_PATH=<abs dir>/ OV_GPU_MAX_KERNELS_PER_BATCH=1`, then `ocloc compile -device dg2` (ARL-H: `-device arl-h`) with
   the runtime `-options` / `-internal_options` (incl. `-cl-intel-256-GRF-per-thread`), in a temporary directory.
3. Per kernel check: compile rc, `dpas` count > 0 and the expected `dpas.8xM` forms, no `load_block2d`, `numGRF`, spill
   (`//.spill size`, `.zeinfo`), SLM <= 64 KiB (ch04 §4.6.4 other-device level).
4. Limits: only the dumped sources mean anything; kernel choices and test results of a forged-arch run on another machine are
   meaningless (ch01 §11.3). ocloc spill is the compiler's value, not DG2 runtime spill or time: a large static spill is an
   investigation candidate, not a confirmed regression (ch04 §4.13).

## 5. What must be measured on the device
- Accuracy (NaN-poisoned output, all rows, sharp data), the dispatch census, runtime spill (cliloader `SPILL=` / `TPM=`,
  `CL_KERNEL_SPILL_MEM_SIZE_INTEL`), device time.
- Lane layouts: the SG8 DPAS mapping was an inference until hardware confirmed it (8/8 for f16 / bf16 x M = 1/2/4/8; permuted A / B
  matched the predicted permutations 24/24) (ch01 §1.3). Probe any new layout on the device.
- GRF mode: compare the same kernel at 128 vs 256 GRF on the device instead of predicting; IGC sometimes takes a hand-written
  register-heavy kernel to 0 spill (ch04 §4.13). On a new architecture run the ceiling microbenchmarks first (ch09 §9.3 #10).
- **Negative controls** (ch01 §11.2): env-selected deliberate mistakes: swap the K pair order inside a dword, read the SLM
  intermediate transposed, swap SLM pairs, force the misaligned fallback (must still pass), use a wrong lane width in a per-lane
  predicate. Each must fail a test with sharp data; one that passes shows the test cannot observe that feature. Run them before the
  fix and keep both sides of every control (ch05 §5.4).
- **GPU hang**: a `CL_OUT_OF_RESOURCES` / `clFinish` abort can be a hang reset; check `dmesg` for `GPU HANG` with the matching PID (the
  hanging kernel may not be yours). A failure only inside a full sweep needs on / off controls inside and outside the sweep
  (ch04 §4.13, ch05 §5.4 #1).

## 6. Performance comparison on DG2
- Inputs in `usm_device`: a dGPU unit-test engine defaults to `usm_host` (PCIe): 151.8 vs ~110 ms (ch07 §7.1).
- Compare with the reference that actually dispatched; a reference built on oneDNN microkernels counts only as its final-linked
  native binary, re-dumped for every shape (its geometry changes with the shape) (ch07 §7.1).
- Same-round candidate / reference paired ratio (median), `queued32/gap0` and `batch1/wait_each/gap200` both, warm-up and rounds
  stated, no pass by rounding, one GPU job at a time (ch07 §7.7).
- Device selection: on a DG2 PC OpenVINO `GPU.1` = OpenCL HWQ 0 (ch05 §5.3 E1); VTune `target-gpu` takes the PCI BDF (A770
  `0:3:0.0`); check both separately (ch07 §7.3).
- Reading: occupancy is not a verdict (24x gap at equal occupancy); XMX active counts latency (60% active ~ 32% throughput); cycle
  counters (1 tick ~ 1.08 ns) change the ISA by +1-8%: hypotheses only (ch07 §7.3, §7.5).
- A770 ceilings (ch07 §7.6): `dpas.8x8` f16 1 in flight per thread (~30 ns), saturating at >= 4 threads/EU (104 TFLOPS at 128 GRF,
  116 at 256); L3 ~4.1 TB/s, SLM up to 12.4 TB/s, GDDR 2-3 TB/s; occupancy halves at 47.7 KB SLM per WG.
- A standalone gate proves only its matrix; product dispatch, product accuracy, e2e and SG16 / Xe2 regressions are separate proofs
  (ch06 §6.3, ch09 §9.5).

> **Case (attention kernel, A770/DG2, MEASURED):** a prefill kernel was ~24x slower than the reference (110.42-113.27 vs ~4.616 ms; VTune XVE stalled 81.8%, XMX active 2.0% vs 24.4%, runtime spill 7,872 B). Single-change A/Bs: limiting the unroll of two inner loops 126.8 -> 57.6 -> 51.0 ms (spill 704 B), full-tile guards and 64 B row reads -> 19.0 ms, dropping an extra live accumulator -> 11.8 ms, a relayout pre-pass -> 5.1 ms, a 256 GRF tile -> 4.25 vs 4.52 ms; the pre-pass lost at short lengths, and a single kernel with inline vISA passed a standalone `<= reference x 1.03` gate. The product uses a separate OpenCL kernel without inline assembly; the 3% result does not transfer to it (ch06 §6.3).

## 7. Don'ts
- Do not leave an SG16-only operand form reachable on SG8, and do not ship a reader without a non-2D path.
- Do not carry DG2 accuracy, performance, spill or best-tile results to ARL-H or other devices, or claim them from
  `ocloc -device arl-h`; re-measure after a hardware move (ch05 §5.9, ch06 §6.0).
- Do not read ocloc spill as DG2 runtime spill, or the run results of a forged-arch run as DG2 results.
- Do not expect generic `prefetch()` to replace the missing 2D prefetch.
- Do not invent DG2 numbers: without a device run, report the check as not done.
