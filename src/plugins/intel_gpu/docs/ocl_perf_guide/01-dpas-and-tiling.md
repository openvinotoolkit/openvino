# 01. Using DPAS/XMX and designing the tiling

Audience: developers who hand-write DPAS (XMX) kernels in OpenCL C for OpenVINO intel_gpu on Intel Xe2 (Arc B580 / B70, SG16) and
Xe-HPG (DG2, SG8). The chapter covers the DPAS built-ins and their register layout, how GEMM operands map onto them, how work is
tiled across subgroups and workgroups, the GRF mode, and the tiling invariants that break a fused kernel without any error.
Most measurements come from developing a fused two-GEMM attention kernel; they appear as case boxes.

Notation
- **MEASURED**: measured on a real device (hardware and conditions given). **ASSUMED**: hypothesis or inference. No performance claim is made without a measurement.
- Hardware: **B580** = Arc B580 (Xe2), **B70** = Arc Pro B70 (Xe2, clock locked at 2800 MHz unless a case says otherwise), **DG2** = Arc A770 (Xe-HPG, SG8).
  The iGPU has no XMX. Absolute times hold only for the device and clock stated; B580 values are stale unless re-measured on the B70.
- **Reference kernel**: an existing implementation of the same op built from generated GEMM microkernels, used as the accuracy and performance baseline in the cases.
- GEMM terms: C[M×N] = A[M×K] · B[K×N]; K is the reduction (contraction) depth. A **fused two-GEMM kernel** computes stage 1, applies an
  elementwise / per-row transform to its result, and uses that result as an operand of stage 2 without leaving the workgroup (WG).
- Other chapters: memory / IO / barriers → `02-memory-io-prefetch-barriers.md`, numerics / quantization → `03-numerics-quantization.md`,
  spill / ISA → `04-spill-isa-profiling.md`, methodology → `05-methodology-and-pitfalls.md`, tools → `07-profiling-tool-cookbook.md`.

---

## 1. DPAS built-ins and register layout

### 1.1 APIs

| Use | Built-in (OpenCL `cl_intel_subgroup_matrix_multiply_accumulate`) |
|---|---|
| f16 | `intel_sub_group_f16_f16_matrix_mad_k16(A, B, acc)` |
| bf16 | `intel_sub_group_bf16_bf16_matrix_mad_k16(A, B, acc)` |
| Others | i8/u8 `k32`, i4/u4 `k64`, split-matrix variants (Khronos spec; split-matrix is DG2-only) |
| e4m3 (Xe3p) | `__spirv_SubgroupMatrixMultiplyAccumulateINTEL(32, A, B, acc, 0x4000 \| 0x8000)`, hand-declared; layouts and device gate in chapter 10 §10.1-§10.2 |

Pragmas: `#pragma OPENCL EXTENSION <ext> : enable` for `cl_intel_subgroup_matrix_multiply_accumulate`, `cl_intel_subgroups`,
`cl_intel_subgroups_short`, and `cl_intel_subgroup_2d_block_io` only when `SUBGROUP_SIZE == 16` (Xe-HPG has no 2D block IO, §11.1).
A working setup also adds `-Dcl_intel_subgroup_matrix_multiply_accumulate -Dcl_intel_subgroup_split_matrix_multiply_accumulate` to the kernel build options.

### 1.2 Operation shape (SG16, Xe2): M=8, N=16, K=16

```c
float8 C = intel_sub_group_f16_f16_matrix_mad_k16(short8 A, int8 B, float8 C);
```

| Operand | Type (SG16) | Meaning of the lane | Meaning of the component / register |
|---|---|---|---|
| A | `short8` | lane = 1 **K (contraction) index** (1 half) | component i = **row M=i** |
| B | `int8` | lane = **column N** | 8 dwords = K=16 halves packed as **VNNI** (two consecutive K in one dword) |
| C | `float8` | lane = **column N** | component i = row M=i |

Key rule: **in every operand the lane is that matrix's column index** (for A, K is the column; for B and C, N is the column). Every mapping in §2 follows from it.
- K = 16 is fixed for the f16/bf16 `k16` built-ins. M is the DPAS repeat count, so only 1, 2, 4 or 8 rows are possible (selected by the vector width of A and C).
- Accumulate in **float** (`float8`); half / short accumulators exist only for SG16. Convert down once, in the epilogue (`convert_half8` or a bf16 conversion)
  → no precision loss during accumulation.
- **Precision-conversion asymmetry in a fused kernel**: an intermediate that enters a second DPAS must first be rounded to f16/bf16, while a float statistic
  computed from it before rounding (for example a per-row sum used for normalisation) refers to the unrounded values. Keep this in mind when comparing numerics
  with a reference that rounds elsewhere (→ chapter 03).
- bf16: only the DPAS built-in name changes; keep the dtype-dependent conversions (float → output type, scale and mask conversions) behind per-dtype macros.

### 1.3 SG8 (Xe-HPG / DG2) shape

| | SG16 (Xe2) | SG8 (DG2) |
|---|---|---|
| A type | `short8` | **`int8`** (one dword per lane = 2 halves) |
| K mapping of the lane | lane l = K element `l` | lane l = K elements `2l, 2l+1` (low half = `2l`) |
| B | `int8`, lane = column | same shape, N=8, dword j = K `2j, 2j+1` |
| C | `float8` | `float8` (lane = column N=8) |
| In code | one A typedef switched on `SUBGROUP_SIZE == 8` | |

- **Wrong SG width (MEASURED, DG2 A770)**: the SG16 `short8` A shape compiled for DG2 **compiles without error, but the ISA has no DPAS** (the input loads
  disappear too and only the stores remain; the optimised IR still contains `__builtin_IB_sub_group16_fdpas`). That is **silent garbage output**; the prediction
  "compile failure" was wrong. Put an `#error` at every point that would be silently wrong on SG8.
  Detection: compile offline with `ocloc -device dg2` and check that the ISA's `dpas` count is not 0 (→ chapter 04).
- **SG8 DPAS mapping confirmed (MEASURED, DG2 A770 IP12.55.8)**: 8/8 identical for f16/bf16 × M=1/2/4/8.
  A: lane l = K(2l,2l+1). B: dword j = K(2j,2j+1), lane n = column. C: lane = column, component m = row. Negative controls (permuted A, permuted B) matched
  the predicted permutations 24/24. The Khronos docs give no per-lane element table, so this was an inference until confirmed on hardware.
- On SG8 a GRF is 32 B, so the same tile needs 2x the floats per lane of SG16 (a 16×16 C tile = 4 DPAS on SG8, 2 on SG16).

---

## 2. Operand mapping: which matrix becomes A / B

### 2.1 The lane = column rule and its consequences

For C[m][n] = Σ_k A[m][k] · B[k][n]:

```
A : lane = k (SG16: 1 half, SG8: 2 halves)   component = m
B : lane = n                                 8 dwords = 16 k values as VNNI
C : lane = n                                 component = m
```

Choosing which input is A and which is B (equivalently, computing C or Cᵀ) decides four things:
1. **Where a post-GEMM reduction runs.** A reduction over C's M axis is a scalar reduction over the components inside each lane; a reduction over N (the lanes)
   needs `sub_group_reduce_*` or shuffles. If possible, put the axis you reduce over on M.
2. **Whether stage 1's C can feed stage 2 directly.** C1 (lane = n1, component = m1) is already a valid stage-2 A (lane = k2, component = m2) when n1 is stage 2's
   contraction axis and m1 is stage 2's row axis. Otherwise the intermediate must be transposed, typically by one SLM round trip (write with `vstore`, read back
   with a subgroup block read). Points 1 and 2 often conflict: the layout that keeps the reduction in registers forces the transpose.
3. **How per-row factors reach stage 2.** If stage 2's C has lane = column and component = row, a per-row scalar that stage 1 holds with row = lane must be
   broadcast component by component (`sub_group_broadcast(x, lane0 + r)`), and the subgroup that applies it must own that row in both stages (§4, invariant 4).
4. **B is the fixed-VNNI operand.** The OpenCL built-ins (SPV_INTEL_subgroup_matrix_multiply_accumulate) have a fixed B layout, no transpose flag and only
   type-reinterpretation flags. An input loaded with a VNNI-transform read therefore goes to B.

> **Case (attention kernel, B70, MEASURED):** stage 1 computed Sᵀ[key, query] with A = K (lane = depth, component = key: exactly what a row block read of row-major K gives) and B = Q (lane = query, packed to VNNI once in SLM), so the per-query max / sum is an in-register reduction; the price is one SLM round trip to turn C1 (lane = query) into the stage-2 A (lane = key), with B = V from a VNNI-transform read. The reference kernel runs stage 1 as A = Q, B = K (its reductions become `sub_group_reduce`) and stage 2 as A = V with VNNI on A, because its generated GEMM picks the VNNI side from the operand's global memory layout, not from the A / B role. Disassembly shows the same `dpas.8x8 hf` in both; only the operand feeding differs, and a standalone DPAS microbenchmark gave maxerr = 0 between the two mappings.

### 2.2 Small M: fill the rows with problems that share B

When a problem has fewer than 8 rows (for example a single output row), fill the M axis with independent problems that read the same B operand (M ∈ {1, 2, 4, 8}
through the repeat count). One B tile load then serves up to 8 rows. If stage 1's N is stage 2's contraction axis, stage 1's C feeds stage 2's A as is
(no shuffle, §2.1 point 2), and a reduction over stage 1's N becomes a subgroup reduce (§2.1 point 1). The register cost of M and what to do when it caps M: §8.

### 2.3 What OpenCL C cannot express

- `bdpas` (DPAS with fused dequantisation) is Xe3p-only, so it is not available on Xe2 / B70.

> **Case (attention kernel, B70, MEASURED):** disassembly of the reference kernel shows int8 dequantisation done in place on the VNNI stride (`mov` i8→w with a `<4;2,1>:b` region → stride-2 `add` of the zero point, even / odd separately → `mov hf` → `rol 0x10` → stride-2 `mul` by the scale), so it needs no repack. OpenCL C cannot control GRF regions or strides, so IGC inserts `half4 → as_int` reassembly movs: this is an OpenCL floor that cannot be imitated, not a bug to chase (→ chapter 03).

### 2.4 The memory layout forces the mapping

- A coalesced or block read puts the innermost (contiguous) memory axis on the lanes. If that axis is not the one the operand needs on lanes (A: K; B: N),
  the operand degenerates into per-lane scalar gathers. A transposed 2D block read is 32-bit only, so 8-bit / 16-bit data cannot be read transposed (→ chapter 02).

> **Case (attention kernel, B580, MEASURED):** a quantized cache stored with the contraction axis outermost gave lane = token on a coalesced read, while A needed lane = depth, so A became a SIMD-1 scalar gather; that was the dominant cost of the int8 kernel (1.69x slower than the reference). The fix was to store the cache with the contraction axis innermost (→ chapter 02).

- **Permuting the contraction axis identically in A and B leaves the result mathematically unchanged.** It can change the f32 accumulation
  order, so treat it as order-changing (chapter 03 §9.3): outputs may differ in the last bits. Use it when a packed format delivers K elements to the lanes in a
  different order: with u4, one byte holds two adjacent channels, so lane L receives channels `(2L, 2L+1)` of a window. Instead of shuffling the packed operand in
  every iteration, apply the same permutation to the other operand's depth once, when it is staged.

---

## 3. Work distribution: subgroup / workgroup tiling

Model used in §3-§4 and §6: a fused two-GEMM kernel

```
stage 1:  C1[r][s] = Σ_k X[r][k] · Y[s][k]          k = stage-1 depth
stage 2:  O[r][v]  = Σ_s f(C1)[r][s] · Z[s][v]       s = stage-2 contraction axis
```

A WG owns a block of output rows r and loops over the **streamed axis** s in chunks; stage 2 contracts over s, so s is a reduction axis for the whole kernel.
Which of X / Y is DPAS operand A is a separate choice (§2).

### 3.1 Terms and formulas

| Term | Definition | Meaning |
|---|---|---|
| `s1_tile_s × s1_tile_r` | JIT constant | stage-1 C tile computed by one subgroup |
| `s1_per_wg_s`, `s1_per_wg_r` | JIT constant | stage-1 subgroup arrangement inside the WG |
| `sg_per_wg` | `s1_per_wg_s * s1_per_wg_r` | subgroups per WG = `reqd_work_group_size(SUBGROUP_SIZE, sg_per_wg, 1)` |
| `wg_tile_s` | `s1_tile_s * s1_per_wg_s` | streamed-axis elements consumed per loop iteration |
| `wg_tile_r` | `s1_tile_r * s1_per_wg_r` | output rows owned by a WG |
| `s2_tile_v × s2_tile_r`, `s2_per_wg_v`, `s2_per_wg_r` | JIT constant | stage-2 tile and arrangement: the same subgroups re-partitioned |
| depth blocks | `ceil(K / 16)` | DPAS steps along the stage-1 depth (padded vs active: §9) |

- Dispatch: `LWS = {SG, sg_per_wg, 1}`, `GWS[0] = SG * ceil(rows / wg_tile_r)`; the other GWS dimensions enumerate independent problems (one WG per problem along them).
  When the host computes row-block offsets itself (for example for packed variable-length sequences), its row-block stride must equal the JIT-ed `wg_tile_r`:
  derive it once and feed host, JIT constants and dispatch from that one value. Env overrides must go through the same derivation.
- **Total subgroups = (aligned rows / wg_tile_r) × problems × sg_per_wg.** This value is meaningful as a performance indicator (§8, §12).

### 3.2 Kernel flow and subgroup roles

```c
// the two stages interpret the same subgroup index differently
sg_s1 = sg_ij % s1_per_wg_s;   sg_r1 = sg_ij / s1_per_wg_s;   // stage 1: (s, r)
sg_r2 = sg_ij / s2_per_wg_v;   sg_v2 = sg_ij % s2_per_wg_v;   // stage 2: (r, v)
```

1. Prologue: the WG cooperatively stages a shared operand in SLM (for example packs it to VNNI once). Assign the tiles round-robin,
   `for (tile = sg_ij; tile < n_tiles; tile += sg_per_wg)`: a 1:1 assignment leaves tiles unstaged once `n_tiles > sg_per_wg`, a silent wrong answer.
2. Bound the streamed loop per WG to the range that can contribute, so tiles that are structurally zero or fully excluded are never visited.
3. Loop over s in steps of `wg_tile_s`: load the stage-1 tile → DPAS over the depth blocks → per-row partial reduction merged across the `s1_per_wg_s` subgroups
   through SLM (for a max, `__builtin_IB_atomic_max_local_f32`) → barrier → elementwise transform, intermediate written to SLM → stage-2 DPAS.
4. Epilogue: merge the per-row partial sums, normalise, store. Guard every division by a merged sum (`l > 0 ? recip(l) : 0`) so an empty row gives 0
   instead of NaN / Inf.
- **The streamed axis is a reduction axis**: the subgroups along it compute the same rows over different s ranges, so their partials must be merged
  (SLM atomics, SLM partial sums, barriers). More subgroups along s, or a larger `wg_tile_s`, add merges, barriers, SLM round trips and live ranges
  without adding useful work (§6).
- WGs that read the same operand share it only through L2; there is no register or SLM sharing across WGs. To amortise such loads, put the sharing problems
  in one WG or on the M axis of one DPAS (§2.2).

> **Case (attention kernel, B580, MEASURED):** at head size ≥ 256 the staging tiles outnumbered the subgroups and the 1:1 assignment left some unwritten: wrong output with no error. Round-robin assignment fixed it (head 64 / 128 / 256 / 512 pass).

> **Case (attention kernel, B70, MEASURED):** without per-WG bounds on the streamed loop, a causal prefill at 1024 × 1024 with `wg_tile_r` = 32 visited 256 tiles instead of 144 (1.78x waste), the root cause of trailing the reference kernel. A block-level skip branch inside the loop was no substitute: IGC flattened it instead of taking it (+16 instructions, cmp 20 → 36). Compute loop bounds; do not count on IGC taking a skip branch.

### 3.3 SLM size

Write one formula per SLM buffer in terms of the tile parameters, derive both the host's SLM byte count and the kernel's `__local` declarations from the same
formulas, and check the total against the SLM size cliloader reports (the difference must be 0). Typical buffers of a fused two-GEMM kernel with f16 operands:

```
staged operand    = depth_padded * wg_tile_r * 2 B
intermediate      = wg_tile_s * wg_tile_r * 2 B       (stage-1 → stage-2 transpose)
per-row partials  = wg_tile_r * s1_per_wg_s * 4 B     (one float per row per streamed-axis subgroup)
per-row max       = wg_tile_r * 4 B
```

> **Case (attention kernel, B70, MEASURED):** depth 128, `wg_tile_r` = 32, `wg_tile_s` = 128, 8 subgroups along s: 8192 + 8192 + 1024 + 128 = 17,536 B, difference 0 against cliloader.

- Device fit: one host function checks the SLM per WG (Xe2 128 KiB, Xe-HPG 64 KiB) and the work-items per WG; use the same function to assert on the chosen
  config and to reject unsupported shapes in `supported()`.
- **The work-item limit depends on the GRF mode**: a 256-GRF kernel with 16 × 4 SG16 subgroups (1024 work-items) fails with `CL_INVALID_WORK_GROUP_SIZE`
  (-54, MEASURED B70), although a device check of "≤ 1024 work-items" allows it. Keep 256-GRF tilings at ≤ 32 SG16 subgroups and make the fit check GRF-aware.

---

## 4. Tiling invariants that silently produce wrong answers

For a fused two-GEMM kernel in which stage 2 re-partitions the subgroups of stage 1. Violating them still **compiles and runs**; only the accuracy comparison
fails (no crash, no spill warning).

| # | Invariant | Where to check | Symptom when violated |
|---|---|---|---|
| 1 | `s2_tile_v * s2_per_wg_v >= V` (exactly: `==` the padded V width) | kernel `#error` + host solver | some output columns never computed |
| 2 | `s2_tile_r * s2_per_wg_r == wg_tile_r` | `#error` + host solver | some output rows never computed |
| 3 | `s2_per_wg_v * s2_per_wg_r == sg_per_wg` (= `s1_per_wg_s * s1_per_wg_r`) | `#error` | `reqd_work_group_size` comes from stage 1; if the stage-2 product differs, **a nonexistent subgroup owns output columns** and they are never written |
| 4 | **Per-row state nesting**: in every subgroup, `r0_2 >= r0_1` and `r0_2 + s2_tile_r - 1 < r0_1 + s1_tile_r` (⟹ `s2_tile_r <= s1_tile_r`), where `r0_1` / `r0_2` are the subgroup's first row in stage 1 / stage 2 | host solver, looping over every subgroup | a per-row factor held in the subgroup's registers (only for its own stage-1 rows) is read at a stage-2 row outside that range → the output row is **multiplied by the factor of the wrong row** |

- Check No. 4 **per subgroup, not from the tile sizes alone**: the two stages map `sg_ij` to different coordinates (§3.2).
- Enforcement pattern: every condition expressible on JIT constants as a kernel `#error`; per-subgroup conditions in a host solver with unit tests; every
  override path (env knobs, tuning tables) goes through the same solver and asserts when no valid split exists.
- Make the SLM intermediate's row length equal to the DPAS K (16 halves = 8 dwords), so a row is one block-read row on SG16 and SG8 (§11.2).

> **Case (attention kernel, B70, MEASURED):** (stage-1 row tile 16, stage-2 row tile 32) and (32, 64) failed accuracy through invariant 4, while re-deriving the same stage 1 with stage-2 row tile 16 passed. An early env sweep that overrode one stage-1 arrangement only violated invariant 3 and produced timings for a kernel that skipped part of its output. Re-derive the dependents on every override; a timing is valid only after accuracy passes.

> **Case (attention kernel, B70, MEASURED):** selecting the per-row factor with a select chain instead of indexing a private array with a runtime index removed `private memory size 128` and 4 scratch loads / stores inside the main loop (about 0.8%). Runtime-indexed private arrays go to scratch (→ chapter 04).

---

## 6. Measured tiling results: cases with lessons

Tiling results do not transfer between shapes; these cases are kept for their lessons, not their configs. Terms as in §3.1.

> **Case (attention kernel, B70 2800 MHz, MEASURED):** a config timed at 3,526,979 ns against the reference's 4.17 M ns could not be confirmed: one record says that sweep overrode only one stage-1 arrangement (an invariant-3 violation), another says accuracy passed, and neither explains the other. Validity before speed: treat "faster than the reference" as unconfirmed until the timed config itself passes accuracy.

> **Case (attention kernel, B70 2800 MHz, MEASURED):** at 4096 rows with an int8 quantized operand, bigger was slower on both axes: `wg_tile_s` 64 < 128 < 256 at equal `sg_per_wg`, and `sg_per_wg` 8 < 16 < 32 at equal `wg_tile_s` (a subgroup s tile 16 → 32 grew `wg_tile_s` 128 → 256: +9.5%; the smaller-WG points of this sweep include the unconfirmed config of the previous case). "More SLM → lower occupancy" was falsified (the slower config had spill 0, 2% fewer instructions, fewer syncs and an identical dispatch), and cliloader occupancy % was inversely correlated with speed. At 1024 rows in f16 with loop bounds, however, 16 subgroups with `wg_tile_r` = 64 and `wg_tile_s` = 64 (2,268,020 ns) beat 8 subgroups (2,795,208 / 4,189,687) and 4 (3,892,187). WG size has no general direction; occupancy % is not a speed metric.

> **Case (attention kernel, B70 2800 MHz, MEASURED):** at head size 128 our tile (128 streamed × 32 rows, 128 GRF) re-read every streamed-operand row once per 32 rows, 4x as often as the reference's 256 × 128, and did a quarter of the DPAS per barrier. The kernel ratio was constant (1.30x at 2K, 1.39-1.42x from 4K to 32K), yet the first-token gap grew with the prompt (+2.0% at 2K → +24.0% at 32K) because the kernel's share grew from 13% to 66%, so a 1K benchmark cannot show it. Mirroring the reference's workgroup tile alone gave 1.03-1.14x the reference; four loop changes (branchless exp, prefetch of the stage-2 operand, a split barrier, masking only the last tile; → chapters 02, 03) took it to 0.91-0.93x. Mirror the reference's workgroup tile, not only its subgroup tile (operand re-reads = length / `wg_tile_r`, work per barrier = `wg_tile_s × wg_tile_r`); tile and loop are one tuning unit.

> **Case (attention kernel, B70, MEASURED):** in a stage whose streamed axis comes from two sources, the tile straddling them was ~2.2x slower on one side, and stage 1 ends with a WG barrier, so every subgroup waited for the slowest. Halving `wg_tile_s` with the same 16 subgroups won (146,417 vs 153,227 ns per call); halving the subgroups instead lost (157,877 ns with 512 B spill; 372,628 ns with 11,776 B spill, neither predicted by ocloc). Narrow the reduction-axis tile while keeping the threads (mechanism ASSUMED: a WG barrier charges every subgroup the slowest one's time).

---

## 7. GRF mode and spill

### 7.1 Selecting it

- Build option `-cl-intel-256-GRF-per-thread`. GRF size: Xe2 64 B, Xe-HPG 32 B → DG2 256 GRF = 8 KB per thread = the same bytes as Xe2 128 GRF.
  256 GRF halves the threads per EU and the dispatchable WG (§3.3).
- Choose the GRF mode per tiling, by measurement: with tiles that do not spill, 256 GRF is a loss on Xe2 (§7.2); on DG2 every tile measured in §11.3
  spilled at 128 GRF.
- A generated-GEMM reference runs at 256 GRF whenever its microkernel asks for more than 128, so comparing a 128-GRF kernel against it is unfair from the
  start; 256 GRF is what unblocks the large tiles that spill was blocking.

> **Case (attention kernel, B70, MEASURED):** every tiling with a stage-2 row tile ≥ 64 spilled 3.8-19 KB at 128 GRF and had spill 0 at 256 GRF.

### 7.2 256 GRF is not free (MEASURED)

> **Case (attention kernel, B70, MEASURED):** 256 GRF on tiles that did not spill: 2,181,376 → 2,725,145 ns (+25%); at head size 72 with scalar-gather loads, spill 2688 B → 0 but 9,570,971 → 14,119,903 ns (+47%); a single-query stage at head size 256: 408.9 M → 505.3 M ns (sum of device time); the same stage at head size 512: 256 GRF with 8 subgroups 157.1 M ≈ 16 subgroups' 158.6 M.

→ 256 GRF pays off only when the gain from removing spill exceeds **the cost of halving the thread count**; tune it **as a pair** with large (spill-inducing) tiles.
Spill can be a **symptom**: in the head-72 case the cost was 128 scalar gathers (the LSC message count), and once the loads became block reads the 2688 B spill
disappeared as a side effect (§9).

### 7.3 Limits of spill prediction (MEASURED)

- The spill prediction of `ocloc -device bmg` was useless here: 8 256-GRF candidates had ocloc spill = 0, yet 4 spilled 3.3-19 KB at runtime (B70).
  **Trust only the runtime cliloader `SPILL=`** (→ chapters 04, 07). The instruction / dpas / send counts of the ocloc ISA, on the other hand, matched the runtime
  exactly (dpas 32 = 32, send.ugm 98 = 98, inst 3039 = 3039, same hash).
- A host live-register estimate is only a coarse gate:

> **Case (attention kernel, B70, MEASURED):** a host estimate with a 112-GRF budget, calibrated against runtime spill, could not resolve differences below about 15 GRF (estimate 136 → spill 0, estimate 126 → spill 640 B) and was conservative elsewhere (116 rejected although it had spill 0).

---

## 8. Threads per workgroup, work per thread and the register budget

Occupancy has two axes that cannot substitute for each other: the number of WGs and the threads (subgroups) per WG. A third knob, the work per thread
(here the rows M of each DPAS that share one loaded B tile, §2.2), trades parallelism against operand reuse and is capped by the register file.

> **Case (attention kernel, B70, MEASURED):** a single-query stage with 8 subgroups per WG was thread-starved: at M = 1, 16 subgroups were 2.07x (head size 512) and 1.26x (head size 256) faster, 4 subgroups 2.2x slower. A 2.5x larger problem (5 streamed-axis partitions instead of 2) changed device time by +0.5% (121,728 → 122,290 ns) while the baseline kernel went +103%: absorbing extra work for free is the sign of idle thread slots. The same 16-subgroup setting was neutral or a loss at head size 128, so a knob that is neutral in one shape is not a dead knob.

> **Case (attention kernel, B70, MEASURED):** wave model of a single-query stage. B70 runs about 2048 threads at once (32 Xe-cores × 64 threads at 128 GRF); at equal total threads the wave count is equal and the config with the shorter per-wave time wins, while crossing a wave boundary is a step: 256 → 272 WGs took a call from 23.9 to 35.4 us (+48%). A larger M shares each loaded tile across more rows (less total load and dequantisation) but halves the WGs: with 8 subgroups, M = 4 vs M = 2 was 304.2 vs 219.8 ms total at short prompts, 208.1 vs 285.5 at 4K. Choose (subgroups per WG, M) as a pair against the wave count, per size.

> **Case (attention kernel, B70, MEASURED):** changing the subgroup count also changed M, because the host register estimate admits a larger M at 16 subgroups; the first reading "16 subgroups = 0.8x" was two knobs moving together. Recover the dispatched configuration from the cliloader `-dv` line (LWS, GWS, SLM) before attributing (→ chapter 07), and change one thing per A/B.

> **Case (attention kernel, B70, MEASURED):** halving the total subgroups 8192 → 4096 (subgroup row tile doubled) took a model's attention total from 632,343,047 to 397,934,594 ns; halving again to 2048 (fewer subgroups per WG) gave 427,729,494 ns, although that config had the fewest loads per unit of work (80 vs 288 block reads per 4096 element pairs). Static "messages per unit of work" is not a performance metric; the thread count weighed more.

### 8.4 When the register budget caps the work per thread, move data out of registers

When a host register estimate caps M below the useful value, the shared operand is re-read (and re-dequantised) once per M rows: a fixed register problem is
traded for traffic that grows with the problem size. A ratio against a reference that grows with the problem size points at such a cost. Before accepting the
cap, look at what fills the registers; often it is loop-invariant data that can move to SLM or be loaded where it is used. Techniques (data movement only):

| Technique | What moves |
|---|---|
| per-read params | the per-channel (scale, zero point) of a quantized operand, loaded together with the data read it belongs to instead of held for the whole loop |
| invariant A in SLM | the loop-invariant A operand (already scaled), kept in SLM as one M-wide vector per (tile, lane) and read back per DPAS A operand |
| paired reads | two tiles that one read can cover share it (only where that adds no reduction) |
| stage-2 params in SLM | the per-block (scale, zero point) of the stage-2 operand, loaded once per block by the subgroup that owns the block in stage 1; the scale folded into the intermediate with the same f16 multiply, the zero point staged |

- Keep such changes **bit-identical**: each row is its own DPAS row and every product, fma and reduction keeps its order, so the output is identical at any M and
  the bitwise oracle carries the whole correctness argument (→ chapter 05). A change of M alone must be bit-identical; a change that reorders a reduction
  (for example a different subgroup split of the streamed axis) may change bits.
- Check that configurations which do not switch compile to the identical ISA (only IGC's source-hash `mov null` lines may differ).
- Apply the layout only where the cap binds (case below).

> **Case (attention kernel, B70 1800 MHz, MEASURED):** second-token latency against the previous implementation grew from 0.99x at 278 tokens to 1.13x at 133K: the register cap had set M = 1 for a head-size-512 shape with 8 rows sharing each quantized (u4) operand, so every block was read and dequantised 8 times (previous implementation: twice). An env sweep first (no rebuild): M = 8 at 256 GRF took 269 us per call even with an 8.6 KB spill, against 712.8 us at M = 1, so amortisation wins and the register file is the limit. Standalone probe, M = 8, 33.4K keys: plain 630 us (17.7 KB spill) → per-read params 394 → invariant A in SLM 191 (spill 0) → paired reads 177 → stage-2 params in SLM 161 us; per call across 300 ... 33.4K keys 28/36/74/122/205/362/679 → 24/25/27/34/48/94/161 us; end to end 0.843x of the previous implementation at 128K. The probe flushed L2 and reproduced the in-model per-call times (M = 1: 679 vs 714 us, M = 8: 630 vs 624), so all of this ran without a plugin rebuild; at short sizes the real data is cache-resident, so confirm short cases on the model.

> **Case (attention kernel, B70 1800 MHz, MEASURED):** loading the stage-2 params per block inside every subgroup's loop and waiting for them serialised the loop: moving them to SLM took M = 8 at 300 keys from 38 to 24 us. The prefetch covered only the data rows, and instruction counts do not show such a serialised load. Where the plain layout already reached M = 4 (head size 64), the low-register layout lost 6-15% up to 2K keys.

---

## 9. Problem-dimension generality (tails, sizes that are not multiples of 16)

- **Padded dimensions cost DPAS**: if tiles are derived from a padded dimension (for example the depth rounded up to a power of two), DPAS still runs on all-zero
  blocks: depth 72 → 128 runs 3 of 8 depth blocks on zeros. Run the loops that touch that axis (the stage-1 depth loop and the staging) over only the
  `ceil(K/16)` active blocks, and keep the padded value for the derivations that depend on it (the stage-2 split and the nesting of §4). A generated GEMM that
  takes the contraction length as a runtime argument does not pay this cost. With the u4 depth permutation of §2.4, which groups depth blocks in pairs,
  round the active block count up to even.
- **Tails and NaN**: out-of-range elements must contribute exactly 0. Zeroing one operand's tail is enough only if the other operand's tail is finite: memory past
  the valid range can hold NaN / Inf, and 0 × NaN = NaN. Zero (or mask) the operand that is read from possibly-garbage memory, along the depth and along the
  streamed axis.
- **Row widths and 2D block IO**: the 2D block rules are three separate hardware rules (width ≥ 64 B, pitch % 16, base 64 B-aligned). A helper or host gate
  stricter than the spec silently turns the fast path off for widths that are not a multiple of 64 B; rows below 64 B need another load, such as a 1D block read
  of the whole contiguous chunk (→ chapter 02).
- Loops that distribute tiles over subgroups must be round-robin (§3.2), or large dimensions leave tiles unprocessed.
- A `CL_OUT_OF_RESOURCES` that appears only in a full suite run (suite-level resource pressure) and does not reproduce alone must not be attributed to a change
  without a two-sided (on / off) control.

> **Case (attention kernel, B70, MEASURED):** at head size 72 the kernel was 8.11x slower than the reference (9,570,971 vs 1,179,897 ns) and became 1.14x faster (1,030,869 ns). The host gate had lumped the three 2D block rules into `row_bytes % 64`, so it was off for 144 B rows and the operands became 256 per-lane scalar gathers; relaxing it to `% 16` plus an in-kernel base fixup gave 6.96x; running only the active depth blocks gave another 1.33x, more than the 19% work cut (SLM 17,536 → 14,464 B, resident WGs 7 → 9). The tiling was unchanged: before suspecting the tiling, check that the IO path is on. Fewer active blocks did increase the spill of the scalar fallback path (static ocloc only: 8/6/5 blocks → 2688/13,568/16,064 B), so re-check spill per path.

> **Case (attention kernel, B580, MEASURED):** head size 32 failed some tests, and the reference kernel failed the same cases identically: a test / reference problem, not the kernel. Run the reference implementation on a failing case before debugging your kernel.

---

## 10. SLM vs SLM-free design

- A generated GEMM microkernel can use **no SLM at all**: it streams the operands from global memory straight into DPAS (prefetch only). In a fused kernel,
  SLM comes from the wrapper's staging and scales with the tile sizes, so "uses a lot of SLM" is a statement about tile size, not about the GEMM.
- Reasons to use SLM in a fused two-GEMM kernel: (1) pack a shared operand (for example to VNNI) once per WG, in the prologue; (2) transpose the intermediate
  between the stages (§2.1): reading stage 2's A from SLM with a block read is a cheap way to transpose the layout, not GEMM operand feeding; (3) merge per-row
  partials across the subgroups that split the streamed axis.
- To reduce SLM (ASSUMED, not tried): give one subgroup the whole streamed tile so that no cross-subgroup merge is needed, or consume stage 1's output in
  registers the way the reference does. Reducing the subgroups along the streamed axis was already a gain in one shape (§6).

> **Case (attention kernel, B70, MEASURED):** computed from the buffer formulas and matching cliloader (difference 0): the reference used 107,008 B (intermediate 65,536 + staged operand 32,768 + partial sums 8,192 + max 512; its GEMM 0) against our 17,536 B (6.1x smaller), and the whole difference was two tile sizes (128 rows / 256 streamed vs 32 / 128). By arithmetic the reference fits 1 WG per Xe-core (82% of 128 KB) against 7, and the reference was still faster (candidate reasons, ASSUMED: 80% vs 50% useful tiles, 256 GRF and microkernel ILP). Occupancy derived from SLM is not a performance metric.

---

## 11. SG16 → SG8 (Xe-HPG / DG2) rewrite pattern

### 11.1 Hardware facts (MEASURED, DG2 A770 IP12.55.8, driver 25.13.33276.16)

ARL-H is also Xe-HPG (SG8, no 2D block IO, chapter 02 §1), but every number in this section is from the DG2; no ARL-H run is recorded. An
`ocloc -device arl-h` compile checks compilation and ISA only: DG2 accuracy, spill, timing and best tiles are not ARL-H results. Without a run on the
target device, report those checks as not done.

| Item | Result |
|---|---|
| SG8 DPAS f16/bf16 × M=1/2/4/8 | 16/16 compile successfully (`dpas.8xM`, exec8) |
| SG16 `short8` A | compiles + **no DPAS** (silently dropped, §1.3) |
| 2D block IO / prefetch / `cl_intel_subgroup_buffer_prefetch` | **unsupported (compile rejected)**. Turn the 2D paths off with a JIT switch set by the host (an `#ifdef` cannot do it: the pragma only warns and the macro stays undefined) |
| global uint/ushort block IO | works, but **`block_read uint` is wrong at an odd row pitch** (err 49), and `block_read_us` at a 2 B offset is wrong → block read only when the pitch is even and the base 4 B-aligned, otherwise fall back |
| local block IO | works (`addr = base + j*8 + lane`) |
| local fmax atomic, split barrier, sub_group operations | PASS |
| `-cl-intel-256-GRF-per-thread` | numGRF 128 → 256 |
| SLM / max WG | 64 KiB / 1024 |
| generic `prefetch()` | no effect |

### 11.2 Which pieces depend on the lane layout

SG8 changes only the code that puts the DPAS K axis on the lanes, that is, the A operands. Code built on "lane = C column" (per-row state, broadcasts, stores,
elementwise stages) is shared. Designing the per-row state as lane = C column is what makes the port small. The pieces that change:
1. **The stage-1 A-operand load**: SG16 `ushort8` (lane = one K element) → SG8 `int8` (lane = one dword = two K elements), component = row.
   Fast path: one `intel_sub_group_block_read((const __global uint *)row)` per row (8 lanes × 4 B = 32 B), guarded by an even pitch with a 4 B-aligned base
   (proven once per WG) and by the whole tile lying inside the valid depth. Tails and misaligned views use a fallback built from 4 B-aligned dword loads only.
   When the lane's first half starts a dword, one load gives both halves, and the second half is masked to 0 if it lies past the valid depth. At a 2 B offset
   the two halves straddle two dwords: the lane takes the high half of the dword at `addr & ~3` and the low half of the next one (`p[0] >> 16 | p[1] << 16`),
   and skips the second load when that half lies past the valid depth. A lane whose first half lies past the valid depth gets 0. Two separate `ushort` loads
   were **miscompiled** on DG2 for some pitches / views (MEASURED: the second row block was wrong).
   A quantized int8 A is dequantised `(q - zp) * scale` per element straight into the dword A (byte loads, no alignment assumption).
2. **The stage-2 A read from SLM**: `intel_sub_group_block_read_us8` → `as_int8(intel_sub_group_block_read8((__local uint *)p))`. One SLM row = DPAS K halves
   = 8 dwords = one SG8 block-read row.
3. **The A type of the DPAS call** (one typedef, §1.3).

> **Case (attention kernel, DG2 A770, MEASURED):** only these three pieces changed in the port; operand staging fallbacks, the B-operand gather, per-row `sub_group_broadcast`, scalar output stores and the elementwise stage stayed shared, because the per-row state sat on lane = C column on both widths.

- **Negative controls**: build env-selected deliberate mistakes into the port (swap the K pair order inside a dword, read the SLM intermediate transposed,
  swap SLM pairs, use a wrong lane width in a per-lane predicate). Each must make a test with sharp
  (high-contrast) data fail; one that passes shows that the test cannot observe that feature (→ chapter 05).
  Forcing the misaligned fallback is a positive control, not a negative one: it must still pass.

### 11.3 SG8 tiles and GRF

> **Case (attention kernel, DG2, MEASURED):** microbenchmark of a depth-128 mini fused kernel: 256 GRF, a 16 × 16 subgroup tile and 4 subgroups along the streamed axis was fastest with spill 0 (4 × 2 subgroups: 3353 us min, 4 × 1: 3400 us); every config spilled 3.8-11 KB at 128 GRF (best 5896 us). 32 streamed × 16 rows was slower (8 × 2: 4553 us, spill 0), and 16 × 32 / 32 × 32 tiles spilled even at 256 GRF (96 B to 21 KB). The 16 × 16, 4 × 2 seed rests on the microbenchmark only; real-model performance was not verified.

Failure modes to watch:
1. An SG8 codegen failure can be swallowed while the kernel stages are created, and the primitive is then **silently served by another implementation**:
   check which kernels actually ran (cliloader census, → chapter 07).
2. A reader that always uses a 2D transform breaks the DG2 build even with every 2D switch off: every reader needs a non-2D path.
3. Compiling, on another machine, a kernel source dumped with a forced DG2 configuration (`ocloc -device dg2`) checks compilation and ISA only;
   **execution results there are meaningless**.

---

## 12. Procedure for choosing the tiling of a new kernel

1. **Fix the operation shape and the operand mapping first.**
   - For each GEMM, write down the (lane, component) of A / B / C with the lane = column rule (§2.1). The VNNI side is B for the OpenCL built-ins, so an input read
     with a VNNI transform goes to B; for an input that has to be read transposed, choose A or B by the axis it can be loaded along (§2.4).
   - Decide whether each post-GEMM reduction runs over **lanes or components**: lanes mean shuffles / subgroup reduces, components an in-register sum.
     If possible, make the reduction axis the component.
   - If a layout transpose is needed between two GEMMs, derive now the cost of the SLM round trip and the invariants it creates (problems like per-row state
     nesting, where the two stages map subgroups differently).
2. **Encode the invariants in a host solver** (§4): tile products as coverage conditions, matching subgroup counts, per-subgroup nesting conditions. Whatever can
   be, as a kernel `#error`; whatever cannot, as a solver unit test. Route every override path through the same solver.
3. **Filter candidates with a resource model**: the SLM formulas (§3.3), the GRF-aware work-item limit (§3.3), a live-register estimate (the float8 C count =
   the tile count, plus operand temporaries). Static prediction (ocloc spill) is **for reference only**; the runtime `SPILL=` is the final verdict (§7.3).
4. **Build rebuild-free knobs first**: expose tiles / GRF mode / paths as JIT constants with env overrides and a trace of the config actually chosen. If release
   builds compile the knobs out, sweep in a build that keeps them. Confirm with a source dump (needs a `-DENABLE_DEBUG_CAPS=ON` build) or the trace that the config was applied: identical results across
   "different configs" mean the knob never reached the kernel. Trap: `setupvars.sh` wipes the positional arguments with `set --`, so an env passed that way was
   never applied (→ chapter 05). For ISA A/B, edit the `#define`s in a dumped source and compile with ocloc (→ chapter 04).
5. **Candidate grid**: (total subgroup count, in the thousands) × (`wg_tile_s` 64 / 128) × (`wg_tile_r` 32 / 64) × (`sg_per_wg` 8 / 16) × (GRF 128 / 256).
   Treat **GRF and tiles as a pair** (§7.2). Too few subgroups (≤ 2048) means insufficient TLP, too many (8192) means overhead; 4096 was best in one model
   (§8). ASSUMED beyond that model: do not generalise, re-measure per shape.
6. **Accuracy first**: time a candidate only after it passes the full accuracy suite. A fast timing from a config that violates an invariant is invalid (§4, §6).
7. **Measurement**: lock the clock, measure per-kernel device time (cliloader), min / avg over 3 or more passes, on real models and on synthetic cases
   representative of the shapes. Sweep the problem size: a constant kernel ratio can still become a growing end-to-end gap (§6). Do not use SLM size or
   occupancy % as metrics. Change one thing per A/B (§8). Do not promote one shape's result to a general rule; find the discriminator (§8).
   On shared hardware, agree on long or heavy runs before starting them, and record exact command blocks.
   - **Tile the stage the model actually runs.** An op compiled for dynamic shapes may never get a static-shape compile (for example an op that is not
     async-compiled), so its shape-agnostic variant needs a tile that is good for every size, and a policy keyed on runtime sizes never reaches it. Key the
     choice on op-level properties that compile time and dispatch both see (inputs present, flags, dimension sizes fixed in the model), and dump the model's JIT
     constants to learn which variant it really runs (→ chapters 05, 06).

   > **Case (attention kernel, B70 1800 MHz, MEASURED):** an LLM prompt reached the kernel as the variant with an explicit mask input rather than the causal flag; on masked shapes every tiling other than the default lost at 4K (1.06-1.21x), while without a mask a different tiling at 256 GRF was 0.52-0.93x the default at head size 64. The tiling rule had to be split by the op's mask input, a property known at compile time.

8. **Check regressions on other paths** before changing a default: other sizes, other dtypes (i8 / u4), other archs (DG2), and accuracy, performance, dispatch and
   memory together on every path.
9. **Record** the chosen configuration (tiles, subgroups per WG, SLM, GRF mode, runtime spill) with the result of each §4 invariant check, and failed
   configs too, as (config, device, result, cause hypothesis and whether it was falsified) (§13).

---

## 13. General rules from failed experiments

1. **The derived tiles carry the cost, not the subgroup tile.** A change that "removes waste" in one load (a 32-row transform read of which 16 rows are used) but
   enlarges `wg_tile_s` or `sg_per_wg` adds reduction overhead (§6: +9.5%).
2. **Measure occupancy hypotheses; do not reason them.** "More SLM → lower occupancy" was falsified, and cliloader occupancy % ran opposite to speed (§6).
3. **Never override one tiling parameter without re-deriving its dependents**: the timings are invalid (§4, invariant 3).
4. **Too few threads lose even with the fewest loads per unit of work** (§6: 4 subgroups 1.72x slower than 16; §8: 2048 total subgroups slower than 4096).
5. **256 GRF on a tiling that does not spill loses** (§7.2: +25%, +47%).
6. **The minimum loop iteration count is not the goal; per-iteration fixed costs and spill are** (B70, MEASURED: the largest tiling ran exactly as many iterations as
   the reference (272) yet took 4,148,942 ns with 3,328 B spill, and the next largest 13,795,231 ns with 13,952 B spill, against 1,794,065 ns for the best
   tiling. In the default tiling DPAS was 8.4% of the
   main-loop instructions; it ran 7.76x as many iterations as the reference while computing 2.9% fewer elements, so merges, barriers, SLM round trips and per-row
   rescales per iteration were the cost; → chapter 04).
7. **Static spill prediction cannot screen candidates** (§7.3: 4 of 8 ocloc-clean candidates spilled at runtime).
8. **Instruction-level edits have a low ceiling, and IGC may undo them** (B70 ISA: a block-level skip branch flattened, +16 instructions; removing a remainder
   add made IGC emit movs instead, add 60 → 20 but mov 59 → 82, -3 instructions overall, not measured on device).
9. **Prefetch only where latency is exposed** (B70, MEASURED: prefetching an operand whose loop already had many independent DPAS chains was 3.6% slower; → chapter 02).
10. **No long-lived private arrays** (B70, MEASURED: keeping packed operand dwords in a long-lived private array was about 12% worse; → chapter 04).
11. **Mirroring part of a reference tiling is not enough** (B70, MEASURED: matching the reference's rows per WG but not its streamed tile ran 1.20x the reference
    with 256 B spill; the mirrored tile at 128 GRF instead of 256 ran 2.05x with 5,952 B spill; §6).
12. **When the GPU is already full, more subgroups per WG only add waves** unless each subgroup's work is heavy (B70, MEASURED: in a stage with one output row per problem, 16
    subgroups per WG were 1.26x / 1.29x slower at 4K with a fast int8 WG, but paid with a slow u4 WG at M ≥ 4; at M = 2 they doubled the threads and added
    a wave: 229.5 vs 195.1 ms at 4K; §8).
13. **An unexplained wrong output keeps the config forbidden.** (B70, MEASURED: streamed subgroup tile 32 with ≥ 4 subgroups along the streamed axis and
    ≥ 2 row blocks gave wrong output starting exactly at the second row block; memory-path switches, 256 GRF, the tiling invariants and SLM capacity / conflicts
    were ruled out, and the cause was not found. The default tilings never use it, so it is reachable only by override: do not ship it.)
14. **Subgroup block reads are strided**: component i of lane L is `p[i*SG + L]`, not lane-contiguous. Misreading this once made an SLM layout analysis wrong
    (a derived value, not measured on device).

Reusable debugging methods for a wrong-output tiling: (1) run each knob alone and in combination to isolate interactions; (2) force every optional fast path to
scalar to separate indexing from memory operations; (3) decode the first wrong output index into problem coordinates, then tile coordinates; (4) **validate the
analytic model on a working config first**; (5) confirm with a sentinel that a probe really wrote (a probe once reported "drop-in confirmed" while both compared
built-ins had returned 0 and written nothing).
