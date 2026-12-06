---
name: xe-dpas-kernel-design
description: Playbook for designing Intel Xe2 (SG16) and Xe-HPG/DG2 (SG8) OpenCL DPAS/XMX kernels in OpenVINO intel_gpu - DPAS built-ins and A/B/C register layout (lane = column, VNNI B), operand mapping choices, small-M row filling, subgroup/workgroup tiling of fused two-GEMM kernels and the 4 silent-wrong-output invariants, SLM sizing, GRF mode (128 vs 256), threads per workgroup vs work per thread, register-capped M, tails and non-multiple-of-16 dimensions, SLM vs SLM-free, SG16 to SG8 port, tiling-choice procedure. Use for DPAS tiling, choosing a tile config, SG8 port, 256 GRF, "wrong output after tiling change".
---

# Xe DPAS kernel design playbook

Source of every rule and number: `src/plugins/intel_gpu/docs/ocl_perf_guide/01-dpas-and-tiling.md` ("ch01").
Memory IO / barriers: `02-memory-io-prefetch-barriers.md`; numerics: `03-numerics-quantization.md`; spill / ISA: `04-spill-isa-profiling.md`; methodology: `05-methodology-and-pitfalls.md`; tools: `07-profiling-tool-cookbook.md`.

## 0. Working rules
- Correctness first: a timing counts only after the config passes the full accuracy suite (ch01 §12 step 6). Check NaN / Inf in tails, accumulator dtype, dynamic shape.
- No performance claim without a measurement; give device and clock per number, mark MEASURED / ASSUMED. Old B580 numbers are stale unless re-measured.
- Agree on long or heavy runs on shared hardware before starting them and record exact command blocks (ch01 §12 step 7). One change per A/B. Select the device explicitly on multi-GPU machines.

## 1. DPAS built-ins and operands (ch01 §1)
- f16 `intel_sub_group_f16_f16_matrix_mad_k16(A, B, acc)`, bf16 `intel_sub_group_bf16_bf16_matrix_mad_k16`; i8/u8 `k32`, i4/u4 `k64`; split-matrix variants are DG2-only.
- Enable `cl_intel_subgroup_matrix_multiply_accumulate`, `cl_intel_subgroups`, `cl_intel_subgroups_short`; `cl_intel_subgroup_2d_block_io` only when `SUBGROUP_SIZE == 16`. Add `-Dcl_intel_subgroup_matrix_multiply_accumulate -Dcl_intel_subgroup_split_matrix_multiply_accumulate` to the build options.

| Operand | SG16 (Xe2) | SG8 (Xe-HPG) | Lane | Component / register |
|---|---|---|---|---|
| A | `short8` | `int8` | K index (SG16: 1 half; SG8: K 2l, 2l+1, low half = 2l) | row M = i |
| B | `int8` | `int8`, N = 8 | column N | 8 dwords = 16 K in VNNI (dword j = K 2j, 2j+1) |
| C | `float8` | `float8` | column N | row M = i |

- **Key rule: in every operand the lane is that matrix's column index** (A: K; B, C: N).
- K = 16 for f16 / bf16. M is the repeat count: 1, 2, 4 or 8 (vector width of A and C).
- Accumulate in float; convert down once in the epilogue.
- In a fused kernel the intermediate is rounded to f16 / bf16 before the second DPAS, while float statistics from it refer to unrounded values (-> ch03).
- bf16: only the built-in name changes; keep dtype-dependent conversions behind per-dtype macros. Switch the A typedef on `SUBGROUP_SIZE == 8`.
- **SG16 `short8` A compiled for DG2 compiles without error but the ISA has no DPAS: silent garbage.** Put an `#error` at every point that would be silently wrong on SG8; compile with `ocloc -device dg2` and require a non-zero `dpas` count.
- SG8 GRF is 32 B: a 16 x 16 C tile is 4 DPAS on SG8, 2 on SG16.

## 2. Operand mapping (ch01 §2)
For `C[m][n] = sum_k A[m][k] * B[k][n]`, choosing which input is A decides:
1. **Reductions:** over C's M axis = in-lane component sum; over N = `sub_group_reduce_*` / shuffles. Put the reduced axis on M.
2. **Stage chaining:** C1 (lane = n1, component = m1) is a valid stage-2 A only if n1 is stage 2's contraction axis and m1 its row axis; else transpose via one SLM round trip (`vstore`, subgroup block read back). Points 1 and 2 often conflict.
3. **Per-row factors** reach stage 2 component by component (`sub_group_broadcast(x, lane0 + r)`); the subgroup applying them must own the row in both stages (invariant 4).
4. **B is the fixed-VNNI operand** (no transpose flag): an input read with a VNNI transform goes to B.
- **Small M (ch01 §2.2):** fill M (1 / 2 / 4 / 8) with independent problems sharing B; one B load serves up to 8 rows. Register cost: ch01 §8.
- **OpenCL limits (ch01 §2.3):** `bdpas` is Xe3p-only. OpenCL C cannot control GRF regions or strides, so the reassembly `mov`s IGC inserts around in-place dequant are a floor, not a bug.
- **Layout forces mapping (ch01 §2.4):** a block read puts the innermost memory axis on lanes; if that is not the operand's lane axis (A: K, B: N) the operand becomes per-lane scalar gathers. Transposed 2D reads are 32-bit only (-> ch02).
- Permuting the contraction axis identically in A and B keeps the math (it reorders the f32 sum: order-changing, ch03 §9.3). Use it when a packed format (u4: two channels per byte) delivers K out of order: permute the other operand once, at staging.

## 3. Tiling model (ch01 §3)
Fused two-GEMM model: stage 1 `C1[r][s] = sum_k X[r][k] * Y[s][k]`, stage 2 `O[r][v] = sum_s f(C1)[r][s] * Z[s][v]`. A WG owns rows r and loops over the **streamed axis s**, which is a reduction axis.

| Term | Definition |
|---|---|
| `s1_tile_s x s1_tile_r`, `s1_per_wg_s`, `s1_per_wg_r` | stage-1 subgroup tile and arrangement (JIT) |
| `sg_per_wg` | `s1_per_wg_s * s1_per_wg_r` = `reqd_work_group_size(SUBGROUP_SIZE, sg_per_wg, 1)` |
| `wg_tile_s` / `wg_tile_r` | `s1_tile_s * s1_per_wg_s` / `s1_tile_r * s1_per_wg_r` |
| `s2_tile_v x s2_tile_r`, `s2_per_wg_v`, `s2_per_wg_r` | stage 2: the same subgroups re-partitioned |
| depth blocks | `ceil(K / 16)` |

- Dispatch `LWS = {SG, sg_per_wg, 1}`, `GWS[0] = SG * ceil(rows / wg_tile_r)`. If the host computes row-block offsets, its stride must equal the JIT-ed `wg_tile_r`: derive it once for host, JIT and dispatch; env overrides go through the same derivation.
- Total subgroups = (aligned rows / `wg_tile_r`) x problems x `sg_per_wg`: a performance indicator.
- Stages read `sg_ij` differently: `sg_s1 = sg_ij % s1_per_wg_s; sg_r1 = sg_ij / s1_per_wg_s; sg_r2 = sg_ij / s2_per_wg_v; sg_v2 = sg_ij % s2_per_wg_v`.
- Stage shared operands round-robin: `for (tile = sg_ij; tile < n_tiles; tile += sg_per_wg)` (1:1 leaves tiles unstaged once `n_tiles > sg_per_wg`).
- **Compute per-WG loop bounds** so structurally zero tiles are never visited; do not count on IGC taking a skip branch (it flattened one).
- Guard every division by a merged sum: `l > 0 ? recip(l) : 0`.
- More subgroups along s or a larger `wg_tile_s` add merges, barriers, SLM round trips and live ranges without useful work.
- WGs share operands only through L2; to amortise, put sharing problems in one WG or on one DPAS's M axis.
- **SLM size (ch01 §3.3):** one formula per buffer; derive host bytes and `__local` declarations from the same formulas; difference vs cliloader must be 0. f16: staged `depth_padded * wg_tile_r * 2`, intermediate `wg_tile_s * wg_tile_r * 2`, partials `wg_tile_r * s1_per_wg_s * 4`, max `wg_tile_r * 4` B.
- One host fit function (SLM per WG: Xe2 128 KiB, Xe-HPG 64 KiB; work-items) for config asserts and `supported()`. **Make it GRF-aware:** a 256-GRF kernel with 16 x 4 SG16 subgroups (1024 work-items) fails with `CL_INVALID_WORK_GROUP_SIZE` (-54); keep 256-GRF tilings at <= 32 SG16 subgroups.

## 4. Invariants that silently produce wrong output (ch01 §4)
| # | Invariant | Symptom |
|---|---|---|
| 1 | `s2_tile_v * s2_per_wg_v >= V` (exactly `==` padded V) | output columns never computed |
| 2 | `s2_tile_r * s2_per_wg_r == wg_tile_r` | output rows never computed |
| 3 | `s2_per_wg_v * s2_per_wg_r == sg_per_wg` | a nonexistent subgroup owns output columns |
| 4 | per subgroup: `r0_2 >= r0_1` and `r0_2 + s2_tile_r - 1 < r0_1 + s1_tile_r` (so `s2_tile_r <= s1_tile_r`) | a row multiplied by another row's per-row factor |

- Check #4 **per subgroup**, not from tile sizes. Encode JIT-constant conditions as kernel `#error`, per-subgroup ones in a host solver with unit tests; route every override (env knobs, tuning tables) through it and assert when no valid split exists.
- Make the SLM intermediate row = DPAS K (16 halves = 8 dwords): one block-read row on SG16 and SG8.
- Select per-row factors with a select chain, not a runtime-indexed private array (scratch, -> ch04).

> **Case (attention kernel, B70, MEASURED):** (stage-1 row tile 16, stage-2 row tile 32) and (32, 64) failed accuracy through invariant 4, while re-deriving the same stage 1 with stage-2 row tile 16 passed. An early env sweep that overrode one stage-1 arrangement only violated invariant 3 and produced timings for a kernel that skipped part of its output. Re-derive the dependents on every override; a timing is valid only after accuracy passes.

## 5. GRF mode and spill (ch01 §7)
- `-cl-intel-256-GRF-per-thread`; GRF is 64 B on Xe2, 32 B on Xe-HPG (DG2 256 GRF = Xe2 128 GRF bytes). 256 GRF halves the threads per EU and the dispatchable WG.
- Choose per tiling, by measurement. Non-spilling tiles lose with 256 GRF on Xe2; on DG2 every measured tile spilled at 128 GRF. A generated-GEMM reference may run at 256 GRF, so a 128-GRF comparison is unfair.
- 256 GRF pays only if the spill gain exceeds halving the threads: tune it **as a pair** with large tiles. Spill can be a symptom (a load method), not the cause.
- ocloc spill prediction is unreliable (8 candidates ocloc-clean, 4 spilled 3.3-19 KB at runtime): trust runtime cliloader `SPILL=`. ocloc instruction / dpas / send counts matched the runtime exactly. A host live-register estimate is a coarse gate (~15 GRF resolution).

> **Case (attention kernel, B70, MEASURED):** 256 GRF on tiles that did not spill: 2,181,376 → 2,725,145 ns (+25%); at head size 72 with scalar-gather loads, spill 2688 B → 0 but 9,570,971 → 14,119,903 ns (+47%); a single-query stage at head size 256: 408.9 M → 505.3 M ns (sum of device time); the same stage at head size 512: 256 GRF with 8 subgroups 157.1 M ≈ 16 subgroups' 158.6 M.

## 6. Threads per WG, work per thread, register budget (ch01 §8)
- Occupancy has two non-substitutable axes (number of WGs, threads per WG); work per thread (M rows sharing one loaded B tile) trades parallelism for reuse and is capped by registers.
- Absorbing extra work for free signals idle thread slots. At equal total threads the wave count is equal; crossing a wave boundary is a step (B70 runs ~2048 threads at once at 128 GRF). Choose (subgroups per WG, M) as a pair against the wave count, per size.
- A neutral knob in one shape is not a dead knob. Recover the dispatched config from the cliloader `-dv` line (LWS, GWS, SLM) before attributing: one knob can move another.
- Static "messages per unit of work" is not a performance metric; the thread count weighed more.
- **Register-capped M (ch01 §8.4):** a capped M re-reads (and re-dequantises) the shared operand once per M rows; a ratio vs a reference that grows with problem size points at it. Look at what fills the registers and move loop-invariant data out:

| Technique | What moves |
|---|---|
| per-read params | per-channel scale / zp loaded with the data read it belongs to |
| invariant A in SLM | the loop-invariant (scaled) A, one M-wide vector per (tile, lane), read back per DPAS |
| paired reads | two tiles covered by one read (only where no reduction is added) |
| stage-2 params in SLM | per-block scale / zp loaded once per block by its stage-1 owner |

  Keep these bit-identical (a change of M alone must be); configs that do not switch must compile to identical ISA (IGC source-hash `mov null` lines aside). Apply only where the cap binds. A per-block param load waited on inside every subgroup's loop serialises it, and instruction counts do not show that.

## 7. Problem-dimension generality (ch01 §9)
- Padded dims cost DPAS (depth 72 -> 128 runs 3 of 8 blocks on zeros): run the depth loop and staging over the `ceil(K/16)` active blocks, keep the padded value for derivations (stage-2 split, nesting). With the paired u4 permutation round the active count up to even.
- Tails contribute exactly 0: zero or mask the operand read from possibly-garbage memory, along depth and the streamed axis (0 x NaN = NaN).
- Stricter-than-spec 2D gates (three separate rules: width >= 64 B, pitch % 16, base 64 B-aligned) silently turn the fast path off; rows < 64 B need another load (-> ch02). **Check that the IO path is on before suspecting the tiling.**
- A `CL_OUT_OF_RESOURCES` only in a full suite run needs a two-sided control before attribution. Run the reference implementation on a failing case before debugging your kernel.

## 8. SLM vs SLM-free (ch01 §10)
- A generated GEMM microkernel can use no SLM (operands stream from global with prefetch); a fused kernel's SLM is wrapper staging that scales with tile sizes.
- SLM reasons: pack a shared operand once per WG; transpose the intermediate between stages; merge per-row partials across streamed-axis subgroups.
- Reducing SLM (ASSUMED, untried): one subgroup per whole streamed tile, or consume stage-1 output in registers. SLM-derived occupancy is not a performance metric.

## 9. SG16 -> SG8 (Xe-HPG) rewrite (ch01 §11)
- DG2 facts: SG8 DPAS f16 / bf16 x M = 1/2/4/8 compiles; 2D block IO, prefetch and `cl_intel_subgroup_buffer_prefetch` are rejected (JIT switch from the host, not `#ifdef`); global `block_read uint` is wrong at an odd row pitch and `block_read_us` at a 2 B offset; local block IO, local fmax atomic, split barrier and sub_group ops pass; SLM 64 KiB, max WG 1024; generic `prefetch()` had no effect.
- Only the A operands depend on the lane layout; design per-row state as lane = C column so everything else is shared. Rewrite:
  1. Stage-1 A load: `ushort8` -> `int8`; fast path one `intel_sub_group_block_read((const __global uint *)row)` per row, guarded by even pitch + 4 B-aligned base (proven once per WG) + whole tile in the valid depth; fallback reads each lane's two halves as one aligned dword (two `ushort` loads were miscompiled). Quantized int8 A: `(q - zp) * scale` per element into the dword.
  2. Stage-2 A from SLM: `intel_sub_group_block_read_us8` -> `as_int8(intel_sub_group_block_read8((__local uint *)p))`.
  3. The DPAS A typedef.
- Negative controls (env-selected): swap the K pair in a dword, read the SLM intermediate transposed, swap SLM pairs, force the misaligned fallback (must pass), wrong lane width in a per-lane predicate. Each must fail a sharp-data test.
- Seed (DG2 microbenchmark only, real models unverified): 16 x 16 subgroup tile, 4 x 2 subgroups, 256 GRF; every config spilled at 128 GRF.
- Traps: a swallowed SG8 codegen failure silently serves the op from another implementation (check which kernels ran); a reader that always uses a 2D transform breaks the DG2 build (every reader needs a non-2D path); `ocloc -device dg2` on another machine proves compile and ISA only, never execution.

## 10. Tiling-choice procedure (ch01 §12)
1. Write (lane, component) of A / B / C per GEMM; VNNI input -> B; reduction axis on components; price any inter-stage transpose and its invariants.
2. Encode the invariants in a host solver + kernel `#error`; every override through it.
3. Filter with a resource model: SLM formulas, GRF-aware work-item limit, live registers (float8 C tiles + temporaries). ocloc spill is reference only.
4. Rebuild-free knobs first: JIT constants with env overrides and a trace of the chosen config; sweep in a build that keeps the knobs. Confirm the config applied (identical results across "different configs" = knob never reached the kernel; `setupvars.sh` wipes positional args with `set --`). ISA A/B: edit `#define`s in a dumped source + ocloc (ch04).
5. Grid: total subgroups (thousands) x `wg_tile_s` 64 / 128 x `wg_tile_r` 32 / 64 x `sg_per_wg` 8 / 16 x GRF 128 / 256, GRF paired with tiles. Too few subgroups (<= 2048) lack TLP, too many (8192) add overhead; 4096 was best in one model only: re-measure per shape.
6. Accuracy first; a fast timing of an invariant-violating config is invalid.
7. Lock the clock; per-kernel device time (cliloader), min / avg over >= 3 passes, real models + representative synthetics; sweep problem size (a constant kernel ratio can become a growing end-to-end gap). Not SLM size or occupancy %. Mirror a reference's **workgroup** tile, not only its subgroup tile (operand re-reads = length / `wg_tile_r`, work per barrier = `wg_tile_s x wg_tile_r`). Tile the stage the model actually runs: key the choice on op-level properties compile time and dispatch both see; dump the model's JIT constants.
8. Before changing a default, check other sizes, dtypes (i8 / u4) and archs (DG2) for accuracy, performance, dispatch and memory.
9. Record failed configs as (config, device, result, cause hypothesis, falsified or not).

## 11. Rules from failed experiments (ch01 §13)
- Derived tiles (`wg_tile_s`, `sg_per_wg`) carry the cost, not the subgroup tile. Measure occupancy hypotheses; cliloader occupancy % ran opposite to speed.
- Never override one tiling parameter without re-deriving its dependents. Too few threads lose even with the fewest loads per unit of work.
- 256 GRF on a non-spilling tiling loses. Per-iteration fixed costs and spill matter, not the minimum iteration count. Static spill prediction cannot screen candidates.
- Instruction-level edits have a low ceiling and IGC may undo them. Prefetch only where latency is exposed. No long-lived private arrays.
- Mirroring part of a reference tiling is not enough. When the GPU is full, more subgroups per WG only add waves unless each subgroup's work is heavy.
- An unexplained wrong output keeps the config forbidden. Subgroup block reads are strided: component i of lane L is `p[i*SG + L]`.
- Debugging a wrong-output tiling: run each knob alone and combined; force fast paths to scalar; decode the first wrong index into problem then tile coordinates; validate the analytic model on a working config first; confirm with a sentinel that a probe wrote.

## 12. Deliverable
Chosen config (tiles, `sg_per_wg`, SLM, GRF, runtime spill), invariant 1-4 check results, accuracy results, device / clock / methodology, failed candidates in the ch01 §12 step 9 form, MEASURED vs ASSUMED.
