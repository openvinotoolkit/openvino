# 02. Memory IO, prefetch, barriers (Xe2 / Xe-HPG)

Scope: memory-path techniques for hand-written OpenCL C kernels on Intel Xe2 (SG16) and Xe-HPG (SG8) in OpenVINO intel_gpu:
2D / 1D / classic / local block IO and their legality, host gates for unaligned and padded inputs, SLM, software prefetch,
split barriers, layouts that defeat block reads, the write path, and OOB / dynamic-shape risks.
For DPAS and tiling see [chapter 01](01-dpas-and-tiling.md), for numerics and dequantization [chapter 03](03-numerics-quantization.md),
for ISA / spill / profiling [chapter 04](04-spill-isa-profiling.md), for methodology [chapter 05](05-methodology-and-pitfalls.md).

## 0. Notation and evidence grades

- Hardware: **B580** = Arc B580 (Xe2, early measurements), **B70** = Arc Pro B70 (Xe2), **DG2** = Arc A770 (Xe-HPG, SG8).
  B580 and B70 are the same Xe2, so builtin availability, layouts and ISA analysis carry over, but absolute ns are device-dependent.
- **MEASURED** = run on hardware (conditions given). **ISA** = static ocloc / IGC ISA count, not runtime; it disagreed with
  runtime several times (§9.2, §10.2). **ASSUMED** = hypothesis, not measured. Never claim a performance improvement without a measurement.
- **Case** boxes record one experience from developing an attention kernel; their numbers hold only for the stated hardware and
  conditions. Text outside the boxes is kernel-agnostic.
- GEMM terms: M x N output, K = reduction (contraction) depth, A / B / C operands. A *surface* is the (base, width, height, pitch)
  rectangle a 2D block message addresses; a *row* is its innermost, contiguous axis.

## 1. 2D block IO builtin summary

Extension: `cl_intel_subgroup_2d_block_io` (`#pragma OPENCL EXTENSION ... : enable`). Available only on Xe2 (bmg).
**DG2 / ARL-H (xe_hpg) do not advertise this extension and reject read, write and prefetch at compile time** (MEASURED, DG2 compile
probe; compute-runtime `compiler_product_helper_before_xe_hpc.inl`). On DG2 the pragma only emits a warning and the macro is not
defined, so it cannot be switched off with `#ifdef`: decide on the host (subgroup size 16, Xe2+ target) and pass a jit switch.

Signature shape (read): `intel_sub_group_2d_block_read_<variant>_<bits>_<rows>r<cols>x<count>c(void* base, int width_bytes, int height, int pitch_bytes, int2 coord, T* dst)`.
The unit of `coord.x` is **elements** (byte for 8b, half for 16b, dword for 32b), `coord.y` is rows. width / pitch are in **bytes**.

| Use | builtin | lane meaning | Typical use |
|---|---|---|---|
| plain read | `read_16b_16r16x1c` | lane = column, element = row (16) | f16 / bf16 DPAS A operand straight from a row-major surface |
| plain read 32b | `read_32b_8r16x1c` | lane = dword column, element = row (8) | a 16-bit surface viewed as dwords (element pairs, §4.3) |
| transpose | `read_transpose_32b_16r8x1c` | lane = row, 8 dwords = the 16 halves of one row | operand whose lane axis is the surface row; 8-bit rows viewed as dwords (§4.2); short rows through a wider-pitch surface (§4.5) |
| transpose 32-row | `read_transpose_32b_32r8x1c` | lane L = rows y+L **and** y+16+L, interleaved: element 2i = (y+L, x+i), 2i+1 = (y+16+L, x+i) (probed on B70 with a standalone OpenCL probe) | two 16-row tiles in one message (§4.5) |
| transform (VNNI) 16b | `read_transform_16b_16r16x1c` | lane = column, dword = 2 rows | VNNI-packed 16-bit DPAS B operand |
| transform 8b | `read_transform_8b_32r16x1c` (`_32r16x2c`, `_32r16x4c`) | lane = column, uint = 4 rows as bytes | 8-bit data (i8 / u4) in VNNI order |
| write | `write_16b_8r16x1c` | lane = column | 16-bit output tile |
| prefetch | `prefetch_16b_16r16x1c`, `prefetch_8b_32r16x1c`, `prefetch_32b_16r8x1c` | no destination (null destination) | §7 |

Builtin availability (MEASURED, ocloc `-device bmg`):

| Kind | Exists | Missing |
|---|---|---|
| 8b transform | `32r16x1c`, `32r16x2c`, `32r16x4c` | `16r16x1c/2c/4c` (**no 16-row transform**) |
| 8b plain | `16r16x4c`, `16r32x1c`, `32r16x4c` | `32r16x1c` (1-byte needs a column count that is a multiple of 4, except transform) |
| transpose | 32b only (`transpose_32b_16r8x1c`, `_32r8x1c`) | `transpose_8b_*`, `transpose_16b_*`; IGC 2.41's libigc also carries `transpose_32b_16r16x1c` and `transpose_64b_*`, but OpenCL C does not declare them ("undeclared identifier", ocloc) |
| 16b plain | `16r16x1c`, `32r16x1c` (compiles, layout unverified) | |
| prefetch 8b | `32r16x1c`, `16r16x4c`, `16r32x1c/2c`, `32r16x2c/4c`, `32r32x1c/2c`, 1/2/4/8 rows | (prefetch has no transform / transpose distinction) |

Always **confirm the lane / element meaning with a device probe** (a standalone OpenCL kernel per read shape): fill each source
element with its own coordinate (e.g. `src[row][col] = row`) and print which coordinate each destination slot holds.
Trap: a probe once reported "match" while both builtins had written nothing (all-zero comparison). Always fill the destination with a
sentinel and check the number of slots written. **Whether `16b_32r16x1c` is a drop-in for `2x 16b_16r16x1c` is not verified** (that probe was invalid).

## 2. Rules: spec vs measured

Undefined-behavior conditions of the spec (`cl_intel_subgroup_2d_block_io` §6.13.X.6) and the boundaries measured on B70.

| Rule | spec | B70 measured |
|---|---|---|
| subgroup | size 16, full | - |
| `coord.x` | multiple of 4 for 8b, multiple of 2 for 16b | - |
| base address | 64 B aligned | **a base misaligned by 4/16/32/48 B reads correctly even without fixup if the pitch is a multiple of 16 B**; misaligned by 2 B gives wrong results |
| width | 64..2^24 B, multiple of 4 (8/16b) | f16 reads with width 256 B and 1024 B were correct; both widths are within the specified range |
| pitch | >= width, multiple of 16 B | a row stride of 260 B / 264 B (not a multiple of 16) gives **wrong results** |
| height | (0, 2^24] | HW fills OOB rows with 0 |

- A host gate written as `row_bytes >= 64 && row_bytes % 64 == 0` is **stricter** than the spec. For a tensor whose pitch and base
  are integer multiples of the row, the spec effectively requires only `width >= 64` and `pitch % 16`, plus a base that the kernel can
  fix up (§3.2). 8-bit rows of 80 / 96 / 112 B are legal per spec but fail `% 64`.
- Device tolerance is not a rule. Because B70 reads a misaligned base correctly, a device test proves only the pitch rule: keep the
  spec's 64 B base / 16 B pitch rules in the gate and guard the base rule with a host-side test of the gate.

### 2.1 Block IO legality checklist

All must pass before adding a new 2D block path or changing a gate.

| # | Check | How to verify | Symptom if violated |
|---|---|---|---|
| 1 | Subgroup size 16 on an Xe2+ target (on DG2 / SG8 the builtins do not exist) | host gate | DG2 compile failure or silent wrong result |
| 2 | The (bits, rows, cols, variant) combination exists | compile probe, ocloc | compile failure |
| 3 | For 8b transform, accept 32-row consumption / over-read; for transpose, use 32b | §4 | no 16-row variant |
| 4 | width >= 64 B, multiple of 4 for 8b/16b | row-byte computation | UB |
| 5 | Pitch a multiple of 16 B (the row stride including padding) | §2, §3.5 | **silent wrong result** (B70 measured) |
| 6 | 64 B base alignment proven, or base fixup on (round down, x shift, width widening) with `width + prem <= pitch` still proven | §3.2 | wrong result, or (on B70) correct by chance; widened width > pitch is undefined behaviour |
| 7 | With base fixup, is the remainder `prem % 4 == 0` (a 4 B-aligned base) provable for every read width: §2 needs `coord.x` a multiple of 4 for 8b and of 2 for 16b and the widened width a multiple of 4; a 32b (transpose) read shifts x in dwords | host proof; otherwise no fixup and the strict gate | WRONG result (32b) or undefined behaviour (8b / 16b), not a performance problem |
| 8 | Unit of `coord.x` (8b = byte, 16b = half, 32b = dword) | code review | columns off by 1/2x |
| 9 | Surface height clamped to the rows actually valid (unwritten rows, last tile) | height = valid rows | NaN from unwritten memory leaks into the output |
| 10 | No read issued with height <= 0 | guard + zero-fill | illegal read |
| 11 | Column tail (row not a multiple of the tile width) left to HW zero-fill via width = valid row bytes, or a kernel guard | width computation | values of the next segment of a packed row mix in |
| 12 | Dynamic padding: the host cannot prove it; document the assumptions (row stride % 16, start % 4) next to the gate | gate comment | wrong result for dynamic inputs (residual risk) |
| 13 | A paired / multi-block read assumes the next rows are contiguous; paged or indirectly addressed storage breaks that | layout review | reads a different block |
| 14 | A debug override that forces a 2D path on: is every dependent flag (base fixup) derived after the override | §3.2 | timing right, result wrong |

## 3. Host gates: base fixup, padded views

When a 2D gate fails, the usual fallback is per-lane scalar gathers, which cost an order of magnitude more messages (§3.3 case: 16x).
Check every spec rule separately before accepting the fallback.

### 3.2 Relax `% 64` to `% 16` and fix the base in the kernel

A single `row_bytes % 64` gate lumps three rules (width, pitch, base). If pitch and base offset are integer multiples of the row,
`row_bytes % 16 == 0 && row_bytes >= 64` already implies the width and pitch rules; only the base alignment remains. Fix it in the kernel:
round the base down to 64 B, shift x by the remainder, widen the surface by the remainder. The widened surface must still satisfy
`pitch >= width`.

```c
const uint prem = (uint)(as_long(src) & 63);                       // bytes below the 64 B boundary
const global T *src_b2d = (const global T *)((const global char *)src - prem);
const int width_b2d = width_bytes + (int)prem;                     // widen backwards; must stay <= pitch_bytes
const int x0 = (int)(prem / sizeof(T));                            // shift in elements
// read at (int2)(x0 + x, y) with width width_b2d; pitch and height unchanged
```

- The widening extends **backwards** (to lower addresses), so columns past the valid row stay OOB and the HW fills them with 0;
  the next segment of a packed row does not leak in (same effect as a column guard).
- The pitch is unchanged, so the gate must prove `width_bytes + prem <= pitch_bytes`. `prem` is known only at run time: for a base
  that is a multiple of `a` bytes, `prem <= 64 - a` (48 for 16 B), so gate on `pitch_bytes >= width_bytes + 64 - a`, or on the
  exact `prem` when the view offset is static. Tightly packed rows fail it: 80 B rows with an 80 B pitch and a view that starts at
  the second row give `prem = 16`, width 96 > pitch 80; keep the fallback for them. Rows of 144 B with a 2304 B pitch (the case
  below) pass. Device behaviour with width > pitch was not tested.
- Prove that `base - prem` stays inside the allocation: true when the allocation base is 64 B aligned and the view base is
  `alloc_base + m * row`.
- Cost: 2 ANDs hoisted out of the loop (MEASURED, B70 / B580: within 0.7%).
- Every read width needs `prem % 4 == 0`, that is a 4 B-aligned base (§2.1 #7): `x0` must stay a multiple of 4 elements for 8b
  and of 2 for 16b, and `width_bytes + prem` a multiple of 4 (§2); a 32b read shifts in dwords. A 16-bit view that starts 2 B
  off a dword keeps the fallback. A read without fixup keeps the strict 64 B gate.
- Derive the fixup flag **after** any override that forces the 2D path; then the override is a safe A/B lever without a rebuild.

> **Case (attention kernel, B70, MEASURED):** f16 rows of 144 B (head size 72) failed a `% 64` gate only on base alignment (width 144 B and pitch 2304 B were legal), so two operands fell back to 256 per-lane scalar gathers per subgroup per loop iteration; `% 16` plus the base fixup made that prefill 6.96x faster, and skipping the all-zero depth tiles past the row end added 1.33x (9,570,971 -> 1,030,869 ns, 9.28x): check width, pitch and base separately before accepting a gather fallback.

> **Case (attention kernel, B70, MEASURED):** in the same kernel 256 GRF removed the spill but was 47% slower (9.57 -> 14.12 ms): the bottleneck was the LSC message count and halving the resident threads cost more; the spill (SPILL=2688) disappeared by itself once the load method changed, so it was a symptom, not the cause.

> **Case (attention kernel, B70, MEASURED):** a forced-2D override applied after the fixup flag had been derived gave the right timing with 12 of 16 heads wrong; forcing 2D on tensors read or written only outside the hot loop changed time by +0.35% and, with no fixup there, only added wrong-result risk.

### 3.3 Padded views

In a simple data format every OpenVINO pitch is a product of padded dimensions, i.e. an integer multiple of the padded X pitch.
**If X has no padding**:
- `row % 16 == 0 && row >= 64` implies the pitch rules (`pitch % 16`, `pitch >= width`);
- batch / feature / Y padding only **multiplies** the pitch;
- pad-before folds into the input offset as an integer multiple of rows, so the base is off by a multiple of 16 B and the base fixup
  (§3.2) recovers it exactly when the pitch leaves the headroom §3.2 requires.

So a gate that refuses any `data_padding` is stricter than needed: the condition is "simple format and X unpadded". Read
`padding::_lower_size` / `_upper_size` / `_dynamic_dims_mask` of the X channel through `get_channel_index`, the same way `jitter.cpp` does.

Trap: when the logical rows are sub-spans of one padded axis (e.g. a rank-2 `[rows, groups * group_size]` tensor), feature padding
moves the base and the row stride by an **arbitrary** amount, so the "integer multiple of the row" argument fails, and an "X unpadded"
check passes vacuously because the format has no X (`get_channel_index` returns -1). Gate such layouts on the actual start offset and
row stride; with dynamic padding the host cannot prove them (§2.1 #12).

> **Case (attention kernel, B70, MEASURED):** in-place padded views produced by a fused-QKV split were refused by a no-padding gate and read by scalar gathers: 3,097,727 ns vs 411,976 ns for the reference kernel (7.52x slower); with the 2D path forced on, 393,355 ns and spill 9,344 B -> 0. Per subgroup and iteration the fallback issued 80 gathers vs 5 block reads for one operand and 128 vs 8 for the other (16x the messages), and about 16 live gather addresses caused the spill.

### 3.5 The row is the innermost axis (pitch unit trap)

The surface row is the innermost (contiguous) axis of the layout, not the axis you think of as a row. If that axis is short, e.g. a
`[C][16]` tile of 16-bit elements has 32 B rows, the surface is below the 64 B width and also violates `pitch >= width`, and no size of
the outer axes fixes it. Options: re-declare a wider-pitch surface over the same bytes (§4.4, §4.5), read whole contiguous tiles with a
1D block read (§5.2), or change the layout (§9).

## 4. 8b transform is 32-row only, transpose is 32b only

### 4.1 Facts

- The 8b VNNI transform read exists on bmg **only in 32-row form** (§1). A consumer of 16 rows (16-row tiles or pages) cannot call a
  16-row form: it reads 32 rows and discards 16, a **50% row over-read**.
- nGEN-generated GEMMs (gemmstone) have 0 over-read: nGEN programs the block2D descriptor height directly, so it is not bound to the
  fixed 32-row geometry of the OpenCL builtin (source trace). For an 8-bit A operand gemmstone picks by `problem.A.layout`: T ->
  Block2DTranspose (`ka_load = 16`, a d32 transposed read that reinterprets s8 as u32), N -> Block2DVNNI (crosspack 4). OpenCL does
  not expose descriptor control, so this cannot be mimicked exactly.
- Removing the over-read only matters if (a) a 16-row, VNNI-aligned, shuffle-free path exists and (b) it is measured to reduce device
  time. Neither was shown in the case below.
- On Xe3p the discarded rows are not free when they fall **outside the surface**: such a message took longer than the same message
  over real rows, and the cost grew with the share of rows outside (§11). For 16-row pages, write the operand in the DPAS layout
  instead, so a 1D block read gives it (chapter 10 §10.2).

> **Case (attention kernel, B580, MEASURED):** three attempts to reuse the discarded half of 32-row i8 reads (8 -> 4 reads per tile: a parity gate, an explicit 2-step unroll, a grouped schedule) were slower or flat (21,666 -> 22,812 ns for the first); the bottleneck was the dequant `mov` storm, later removed by the bias trick of chapter 03: cutting the read count is not a goal by itself.

### 4.2 Transpose is 32b only: view an 8-bit surface as dwords

To transpose-read an 8-bit surface, **give the same `transpose_32b_16r8x1c` call a width and pitch in bytes**: 4 consecutive bytes
form one dword. It is legal if the pitch is a multiple of 16 B (and the other §2 rules hold). For 8-bit data, 8 dwords = 32 bytes =
32 elements = two f16 DPAS depth tiles after dequantization, so the read messages halve (ISA: 16 -> 8 for 128-element rows).
The dword coordinate `x = r * 8` is the same for f16, i8 and u4, so one call site (and its prefetch) serves every precision:

```c
// 8 dwords per lane = 16 f16, 32 i8 or 64 u4 elements of one row
intel_sub_group_2d_block_read_transpose_32b_16r8x1c((__global void*)(src + tile_off),
        ROW_BYTES, ROWS, ROW_BYTES, (int2)(r * 8, 0), (private uint*)&dst);
```

### 4.3 Packed pairs as dwords: permute the contraction axis

When two elements share one storage unit (two 4-bit codes per byte), a read gives lane L the pair (2L, 2L+1), not the contiguous
`base + L` that a DPAS operand expects. The contraction axis is a sum, so applying **the same permutation to both operands** preserves
the result up to summation order (order-changing, not bit-preserving). Example: depth tile db, lane L holds channel
`32 * (db >> 1) + 2L + (db & 1)`. Everything indexed by the contraction axis (the other operand, per-channel scale / zp) must follow the
same order.

To read a 16-bit operand in that order, **view it as a dword surface**: `read_32b_8r16x1c` with x in dwords gives lane L the element
pair (2L, 2L+1); take the half that matches the parity of the depth tile. Each window is read twice, once per parity (the second read
hits L1). The dword view needs an even element offset: check `(x0 & 1) == 0` at run time (runtime padding can make it odd) and fall back
to an exact per-lane gather of the same data (§11). Packed dequantization is in chapter 03.

### 4.4 Short 8-bit columns through a reinterpreted surface (NOT hw-verified)

A layout of C channels x (16 data bytes + 4 trailing metadata bytes) = 20 B per channel cannot be block-read channel by channel. The
bytes are contiguous, so a **different surface** can be declared: width = pitch = 80 B (4 channels per reinterpreted row), height = C / 4.
Reinterpreted row r holds channels 4r..4r+3, and `transform_8b_32r16x1c` at `coord.x = 20 * c` reads only the 16 data bytes of
channel 4r + c (metadata bytes 16..19 are outside the window). It satisfies every spec rule (width 80, pitch % 16, `x = 20c` % 4, base % 64).
**Trap**: the contraction axis is permuted (slot i = channel 4i + c), so the other operand and per-channel scale / zp must be read in the
same order. **This reinterpreted read has never been run on hardware**; probe it first (§1). The same idea for a 16-bit layout is
hardware-verified (§4.5).

### 4.5 Sub-64 B rows through a wider-pitch surface + 32b transpose (B70, MEASURED)

A `[C][16]` layout of 16-bit elements has 32 B rows (§3.5). Re-declare it as a **64 B pitch surface** (width = pitch = 64 B,
height = C / 2): surface row r = channel 2r (16 elements = 8 dwords of element pairs) followed by channel 2r + 1. A **32b transpose**
read gives lane L surface row y + L and element i = dword column x + i. At x = 8 * (db & 1), y = 16 * (db >> 1), lane L holds channel
`32 * (db >> 1) + 2L + (db & 1)`, exactly the permuted order of §4.3, so a consumer built for that order serves it unchanged. Dword i
holds elements (2i, 2i + 1) of one channel; the 16 element positions are the word halves of the 8 dwords (one `and` per position).

- `transpose_32b_32r8x1c` reads depth tiles db and db + 2 in one message (lane layout in §1). It keeps 16 dwords per parity live
  across the depth loop: no spill at 256 GRF, a spill at 128 GRF (case) -> 32 rows with 256 GRF, 16 rows with 128 GRF.
- Element positions that were never written can hold NaN, and the read cannot clamp them (the original rows became columns). AND
  each extracted position with its lane of an all-ones-below-valid-count mask (`sub_group_broadcast`): as a scalar region operand
  the extraction `mov` becomes an `and`, at no cost. A fully out-of-range group reads a clamped valid address and is masked whole.
- Negative control: reading the other parity on purpose must fail the tests (in the case it failed all 9 f16 rows of the test set).

> **Case (attention kernel, B70 1800 MHz, MEASURED):** a 16-bit cache with 32 B rows was read with one gather message per key: 1,465 us per call; the 64 B surface with one 16-row transpose per depth tile and an `if (valid < 16)` branch for the partial tile: 565 us (the branch made IGC copy the extracted rows, 16 phi `mov`s per depth tile); the `and` mask instead of the branch: 508 us; the 32-row transpose: 460 us, against 441 us for a block-readable relayout that would have moved every reader of the layout.

> **Case (attention kernel, B70 1800 MHz, MEASURED):** the 32-row transpose at 128 GRF spilled 4,096 B and ran 497 vs 413 us with the 16-row form: choose the row count per GRF mode.

## 5. Classic block read, 1D whole-tile read, local block IO

### 5.1 Classic subgroup block read

- `intel_sub_group_block_read_us8`, `intel_sub_group_block_read8` (e.g. a DPAS operand from SLM), `intel_sub_group_block_read(const global uint*)`.
- **4 B address alignment is required.** DG2 (MEASURED): `block_read uint` with an odd row pitch gave wrong results (error 49), and
  `block_read_us` at a 2 B offset was also wrong.
- Use the block read only when the pitch is even and the address 4 B aligned (and the tile is whole); otherwise fall back to 4 B-aligned
  dword loads. At an aligned address one dword holds both 16-bit halves. At a 2 B offset the halves straddle two dwords: take the high
  half of the dword at `addr & ~3` and the low half of the next one (`p[0] >> 16 | p[1] << 16`); one load and a shift recover only the
  first half. A half past the valid extent is masked to 0 or its dword is not loaded (chapter 01 §11.2). A fallback that loaded two
  `ushort`s was miscompiled on DG2 for some pitches / views (the second row block was wrong, chapter 01 §11.2).

### 5.2 1D whole-tile read for rows shorter than 64 B (`intel_sub_group_block_read_uc16`)

Rows below the 64 B block2D minimum otherwise become per-lane byte gathers. If the R x ROW bytes of a tile are contiguous,
`intel_sub_group_block_read_uc16` (SG16) puts component i at byte `SUBGROUP_SIZE * i + L` of lane L within a 256 B window. With
`COLS = ROW / 16` (16 B column groups), r = read index, i = component, t = row, c = column group:

```
16 * r + i == t * COLS + c
```

so byte 16c + L of row t is component i of read r on lane L: no shuffle and no per-lane address.

- With COLS a power of 2, r is a compile-time constant even when c is a runtime value; i is not. Bias the base by
  `SUBGROUP_SIZE * c` bytes and pass c = 0 (a runtime i turns the `uchar16` subscript into indirect register addressing). If c is a
  compile-time constant, read from the plain base and hoist the reads out of the inner loop.
- ISA (bmg): `uc16` -> one `load.ugm.d32x64t.a64` (256 B), `uc8` -> `d32x32t`. It also works on `__local` (`load.slm.d32x64t`).
- The read touches whole 256 B windows: check that the last byte touched stays inside the allocation.
- A per-row guard can go only where the value cannot matter. A value later multiplied by an exact 0 weight only has to be finite
  (0 x NaN and 0 x Inf are NaN); integer codes such as 4-bit nibbles in [0, 15] always are.
- When two fast paths are selected by mutually exclusive gates (2D on, 1D when 2D is off), relaxing one gate silently replaces the
  other: re-measure the shapes that change path.

> **Case (attention kernel, B70, MEASURED):** a 4-bit cache with 32 B rows (head size 64) was read with 192 per-lane `load.ugm.d8u32` vs 16 dpas per iteration (ISA, 5952 B spill); the uc16 mapping, with the reads of one operand hoisted (64 -> 2, most of the gain), took static instructions 5733 -> 3516, gathers 192 -> 0 and spill to 0, and dropping per-row guards for rows whose score is -inf cut `cmp` 240 -> 39 (ISA); a whole-model run went 1,474,574,702 -> 632,343,047 ns, and 376,221,254 ns (3.92x) after two further changes.

> **Case (attention kernel, B70, MEASURED):** in the same model about 4096 subgroups in total was the sweet spot (8192: 632 ms, 4096: 398 ms, 2048: 428 ms), and the tiling with the minimum static message count lost (397.9 M -> 427.7 M ns, subgroups per workgroup 16 -> 8): static message count is the wrong metric when the thread count changes.

### 5.3 Local (SLM) block IO and Xe-HPG (DG2)

DG2 (MEASURED: compile + ISA + 36/36 small kernel tests on hardware): local `uint` / `ushort` block IO works **without a pragma**,
global `uint` / `ushort` block IO works, and an SG8 DPAS operand read from SLM with
`as_int8(intel_sub_group_block_read8((local uint*)&slm[...]))` works.
- DG2 rejects both 2D block IO and subgroup buffer prefetch. Generic `prefetch()` compiles to one null-destination `load.ugm`; its
  effect was not measured beyond one recorded DG2 observation of no effect (§7.4).
- On DG2 an SG16 `short8` DPAS operand **drops the DPAS without an error** (no `dpas` in the ISA): a silent wrong result. Treat a
  `dpas` count of 0 in the ISA as a failure.

### 5.4 Fewer, wider reads (value-preserving)

Merging reads (one 2-block `16b_32r16x2c` / `16b_16r16x2c` / `transform_16b_16r16x2c` read instead of two 1-block reads) or widening an
SLM read (`intel_sub_group_block_read_ul4` = `load.slm.d64x64t`, 512 B) keeps values bit-identical when the same bytes land in the same
registers and the DPAS order is unchanged. Whether it pays is regime-dependent:
- it pays while the loop waits on memory (Send-bound) and loses where the data stays in cache;
- a wider message that needs deinterleave `mov`s (`ulong4` -> `int8` DPAS operand: 8 `mov (16) r<1>:d r<2;1,0>:d` per read) adds
  instructions that dominate when the loop is not memory-bound;
- several merges do not add up, and the sign can follow the kernel variant: decide per variant and problem size.
- A movs-free 512 B SLM read would need inline vISA (`lsc_load.slm d64x64t` into a dword-typed destination); the inline-asm verifier
  rejected `d64x64t` on DG2 ("more than 8 registers" at 32 B GRF, chapter 08); untested on Xe2 (8 x 64 B GRF).

> **Case (attention kernel, B70 1800 MHz, MEASURED):** all three merges were -21..-31% at 8K-32K keys on a Send-bound tiling (VTune Send stall 26.5% vs 5.1% for the reference kernel), and the subsets kept on other tilings -0.1..-5.6%; the 512 B SLM read alone was +2.4% at 1K and -2.9% at 32K on one model, +1.4..+4.0% where K / V stayed in cache, and +10..+12% together with the K merge on a 128-key sliding-window variant.

> **Case (attention kernel, B70, MEASURED):** `intel_sub_group_block_write_ul4` to SLM stored wrong data on dynamically padded inputs even with a 64 B aligned SLM buffer (cause not identified), while per-lane `ulong` stores of the same layout passed at no measurable cost: prove a new IO path with it forced on for every shape in the test set.

## 6. Using SLM vs not using it

- Use SLM for data that several subgroups of a workgroup reuse: an operand staged once and read by every subgroup, results fed
  back as a DPAS operand, cross-subgroup reductions (e.g. the local float max atomic `__builtin_IB_atomic_max_local_f32`). A GEMM inner
  loop does not need SLM: operands can stream from global memory into DPAS with block reads and prefetch.
- SLM per workgroup caps the resident workgroups per Xe-core (Xe2: 128 KB SLM per Xe-core), but occupancy headroom is not
  throughput. Before spending SLM to remove redundant work, compute the resident-workgroup change.
- Lay an SLM buffer out for its reader: for a block read, the read's vector element must be innermost.
- Splitting the reduction axis over several subgroups adds an SLM partial buffer and a barrier.

> **Case (attention kernel, Xe2, MEASURED):** the reference kernel used 107,008 B of SLM per workgroup (6.1x our 17,536 B), all of it staging outside its GEMMs, which used 0 SLM; the difference came only from tile sizes (128 vs 32 query rows, 256 vs 128 keys); it ran 1 workgroup per Xe-core (82%) vs our 7 and still won (better causal-skip efficiency, 256 GRF): occupancy headroom is not throughput.

> **Case (attention kernel, B70 estimated, ISA):** an SLM partial-result buffer written head-major instead of key-indexed with the head innermost became 64 separate 32 B SLM reads (SLM loads 44 -> 72, instCount +12%).

> **Case (attention kernel, Xe2, ASSUMED):** sharing a 4x redundant dequant through SLM would save about 24% of the ops, but +16 KB SLM takes resident workgroups 4 -> 3 (-25%); dropped unmeasured as a blind bet.

> **Case (attention kernel, DG2, MEASURED):** fixing a wrong-axis layout with an SLM transpose was the slowest candidate (head size 128, median: contiguous layout 286 us, scalar gather 365 us, `vload8` + pack 370 us, operand swap 344 us, SLM transpose 449 us).

## 7. Software prefetch

- A 2D block prefetch needs no destination register, so it gives memory-level parallelism that occupancy cannot buy. Each costs about
  8 instructions of a64 address / descriptor setup (ISA: 32 prefetches took instCount 1202 -> 1469, mostly `mov`).
- 8b prefetch builtins exist (§1), so 8-bit data can be prefetched in 2D too. Use **the same surface, base fixup and coordinates** as
  the read it serves.
- Prefetch an operand whose loads are exposed (one dependent accumulator chain walking many different blocks), not one whose loads are
  already pipelined (several independent DPAS chains over one block) or already hit in L1 / L3.
- Issue it where independent work hides it, e.g. inside a split-barrier window (§8), not right before the consumer (§7.4).
- Its cost is the number of cache-line requests it adds (§7.6): cover each line once.
- A prefetch changes no value: outputs must be bit-identical with it forced on and off at every shape.

### 7.2 Distance, and where loads are exposed

> **Case (attention kernel, hardware not recorded (B70 estimated), MEASURED):** prefetching the operand walked by one accumulator chain over 16 different pages gained 2.1%; prefetching the operand whose loop already interleaved independent DPAS chains over one 4 KB page lost 3.6%; both together +0.8%. Distance 1 / 2 / 4 / 8 / 16 iterations: -1.45 / -1.87 / -2.10 / -0.56 / +2.21%, non-monotonic: the distance changed only where prefetches were issued (`min(dist, chunks)` inside a barrier window, the rest one iteration ahead), and beyond ~4 the in-flight set (8 KB per subgroup x 8) overflowed L1 and was evicted before use.

### 7.4 Failed / invalid prefetch

- Right before consuming the same tile there is no compute to hide it behind: pure overhead (case below).
- A prefetch toggle whose gain was never measured on its own is unproven, however plausible; measure it alone before keeping it.
- `tile_ops.cl`'s `cooperative_prefetch_2d_*` issues one `__builtin_IB_lsc_prefetch_global_uint/uchar` per lane with one 64 B address
  each. The address form is reusable; over long rows step it by one cache line, not 64 B (§7.6).
- DG2: generic `prefetch()` had no effect in one recorded measurement (record only, not re-verified).

> **Case (attention kernel, hardware not recorded, MEASURED):** a V-tile prefetch issued inside the loop iteration right before its consumer lost about 11 us net.

### 7.6 Cost = cache-line requests; L3-only address prefetch

- **The cost of a prefetch is the number of line requests it adds to L3**, not the message count and not the cache level at a
  sub-line stride. L3 fills whole lines, 256 B on B70 (`clinfo` "Global Memory cache line size"), so step the addresses by exactly one
  line: a smaller step multiplies the requests, a larger one leaves lines out.
- L3-only address prefetch: one `__builtin_IB_lsc_prefetch_global_uchar(p, 0, 2u /* L1UC_L3C */)` per 256 B line, lines dealt over all
  lanes of the workgroup, row indices clamped so no address leaves the tensor (the byte form needs no alignment).
- It helps against an L3-capacity knee (time per unit of work rising once the working set exceeds L3). Where the data already fits
  L3 it only adds requests.
- **Declaring the builtin in a kernel file**: the batch header `tile_ops.cl` declares `__builtin_IB_lsc_prefetch_global_*` with
  `enum LSC_LDCC`. In a kernel file that does not include it, declare the cache control as `uint` (the enum is compatible with
  `unsigned int`; ocloc compiles both prototypes in one translation unit) and guard with `!defined(GPU_OCL_TILE_OPS_H)`. Defining
  the enum there needs its own bodyless include guard: the `ocl_v2` codegen (`kernels_db_gen.py` `add_missing_undefs`) `#undef`s
  every other macro of a kernel file after each kernel, and a batch puts several kernels of one file into one program, so an `enum`
  under `#if PREFETCH_V_L3 && !defined(GPU_OCL_TILE_OPS_H)` alone failed with "redefinition of 'LSC_LDCC'" in the second kernel
  (guard rules: chapter 04 §4.7).

> **Case (attention kernel, B70 1800 MHz, MEASURED):** address prefetch of one tile's 1 KiB rows, per call vs none at 8K / 32K keys: 64 B stride (4 requests per line) `L1UC_L3C` +17.0% / +4.5%, `L1C_L3C` +15.0% / +4.4%; 128 B +4.4% / -5.8%; 256 B (one request per line) -0.5% / -11.0%, with `L1C_L3C` +1.2% / -8.9%; 512 B -0.1% / -3.5%. Demand reads with 4x fewer messages for the same lines (32-row x 2-block) were 4-14% slower (one run).

> **Case (attention kernel, B70, MEASURED):** for head size 512 (2 KiB of K + V per token, 24 MiB L3 = 12K tokens) time per key^2 had a knee at 16K-20K keys at a fixed 1800 MHz (VTune L3 miss 3.0% -> 18.2%); the 256 B L3 prefetch flattened it (-1.6% at 2K to -11.1% at 32K), but at head size <= 256, where the data fits L3, it was +1..+5% (one variant -1%); an earlier 2D prefetch with 64 B blocks on the same 1 KiB rows had cost +10% at 8K (2800 MHz pin) because of its 4 requests per line, not the tile's byte size.

### 7.7 Read-ahead of staged operands by source order

A software prefetch does not apply to an operand already staged in local memory, but the same latency shows there: with each
local-memory read written just before its DPAS, IGC issued it there and the DPAS waited for the read in every window.

- Write the reads of the operands for window `w + N` before the DPAS of window `w` (a small ring of registers). IGC then issued
  most reads before the first DPAS and ran the DPAS in long bursts.
- Deeper read-ahead raises the register pressure, and IGC then picks a slower order: the best depth was small (2 blocks), and
  the response was not monotonic and depended on the source order of the reads (all reads of one operand before those of the
  other, not interleaved per window).
- It is a scheduling effect: confirm it in the `.asm` dump (the loads before the `dpas` bursts) and re-scan the depth after a
  compiler upgrade.

> **Case (attention prefill kernel, Xe3p, head 256, MEASURED, no numbers):** reading the staged Q and P operands two blocks ahead of their DPAS, together with a longest-first workgroup order, gave the head-256 gain; with the extra operands of a second Q part the best depths changed, so each variant needed its own scan.

## 8. Split barrier (`intel_work_group_barrier_arrive/wait`)

`intel_work_group_barrier_arrive(flags)` / `intel_work_group_barrier_wait(flags)` (`cl_intel_split_work_group_barrier`) let a
work-item do independent work between signalling arrival and waiting.

| Before arrive | Between arrive and wait | After wait |
|---|---|---|
| SLM atomics / writes that other subgroups read (e.g. a max aggregation) | prefetch of the next operand tiles | read the aggregated SLM value |
| write a result tile to SLM that other subgroups read as a DPAS operand | rescale a private accumulator | block-read the SLM tile |
| write partial results to SLM | prefetch the first tiles of the next phase | reduce the partials |

- Between arrive and wait, place only independent work that **does not read the SLM data the barrier protects** (private
  accumulators, prefetches).
- Do not change the number or placement of the barriers when adding a fast path: a loop that skips blocks with `continue` keeps its
  barriers outside the loop, so every work-item meets the same barriers.
- The local float max atomic (`__builtin_IB_atomic_max_local_f32`) and the split barrier pass on DG2 SG8 hardware (36/36 small kernel tests).
- A split barrier gains only when there is work to put in the window.

> **Case (attention kernel, B70 pinned 2800 MHz, MEASURED):** turning the barrier after an SLM atomic aggregation into arrive -> V-tile prefetch -> wait gave 7,555 -> 7,218 us (-4.5%) on top of the prefetch, +5.4% when switched off again, and 0% on a tiling with nothing in the window.

> **Case (attention kernel, hardware not recorded (B70 estimated), MEASURED):** 0.7 points of a 2.1% prefetch gain came from issuing the prefetches inside the barrier window; the standalone effect of a split barrier around an accumulator rescale was never isolated (ASSUMED).

## 9. Scalar gathers and block-readable layouts

### 9.1 Why a layout forces SIMD-1 scalar gathers

A DPAS operand fixes which axis lives on lanes (chapter 01); a block read of a row-major surface puts the innermost axis on lanes. If the
stored layout has the other axis innermost, a block read delivers the wrong axis and the kernel falls back to **per-element SIMD-1
scalar gathers**. The usual exits can all be closed:
- transpose is 32b only (§4), and packing two 16-bit elements puts two elements of the *wrong* axis in one dword;
- the innermost axis may be too short for a legal surface (§3.5);
- swapping the operands (A <-> B) yields the transposed result, which can turn per-row reductions that were free in registers into
  cross-lane `sub_group_reduce`.

Fixes: re-declare a reinterpreted surface (§4.4, §4.5), or store the data with the lane axis innermost so a plain
`read_16b_16r16x1c` applies (relayout). If the kernel must also run before Xe2, a 2D-based fix needs an arch gate and a non-2D fallback.

> **Case (attention kernel, B70 estimated, ISA):** relayouting a key cache from token-innermost to head-dim-innermost (like the value cache) took the key reads from 128 scalar gathers per tile to 0: total ops 2651 -> 1353 (-49%) at head size 128 with dpas unchanged (32), instCount 2322 -> 1288 and `load.ugm.d16u32` 64 -> 0 at head size 64.

### 9.2 Relayout: every consumer, and the right metric

- A layout change must reach every writer and reader. Enumerate them from the single place where the layout is decided (5 kernels in
  the case below).
- **A green suite is not evidence that a consumer matches the layout.** Check that some test observes the values a kernel writes
  (read the buffer back); tests that share the old layout assumption are blind.
- **When the access pattern changes, instruction / message count is the wrong metric.** Compare the message *kind* (block vs scatter
  vs transform) and the number of touched cache lines. A SIMD-1 `load.ugm.d32x8t (1|M0)` is a **block load** (one address, 32 B of
  contiguous data distributed across the lanes, already optimal), not a scalar gather; `vload16` of per-lane rows is a scatter of 16
  `load.ugm.d32 (16|M0)` to different addresses.

> **Case (attention kernel, B70 estimated, MEASURED):** after a cache relayout a rotation kernel paired different tokens and corrupted all 512 pairs while all 59 default tests passed; a test that read the cache back failed 4/4, and a reorder kernel's 8/8 green test shared the old layout assumption, so kernel and test were fixed together.

> **Case (attention kernel, B70 estimated, MEASURED):** a reader moved from SIMD-1 block loads to per-lane `vload16` rows: instCount 1076 -> 980, loads 178 -> 114, wall-clock unchanged to slightly slower (8 scatters touching 16 lines vs 16 block messages on ~8 lines).

### 9.4 Per-row scale / zp loads and table lookups

Per-row values (scale, zp, an index-table entry) read in the innermost loop are lane-uniform, so IGC issues one SIMD-1 `(1|M0)` message
per value with 15 / 16 lanes idle. Fix: one subgroup-cooperative wide load (lane = row) at the top of the tile + `sub_group_broadcast`
with a compile-time lane (it folds into a register region). A `block_read` instead gains ≈ 0 once the load is one SIMD16 gather (ISA).
Hoist indirection-table lookups (e.g. a page table) the same way, from depth tiles x blocks x rows lookups to one per block; if a subgroup's
work covers exactly `SUBGROUP_SIZE` entries, read the table once per lane and broadcast.

> **Case (attention kernel, B70 estimated, ISA):** 128 SIMD-1 loads that looked like key-data gathers were per-key scale / zp loads; the cooperative load removed them (256 -> 0 per tile in another variant, instCount 5450 -> 4868), and reading the page table once per lane cut global loads 53 -> 36.

## 10. Write path: packed writes, store sectors, store order

### 10.1 Packed 4-bit writes along a strided axis

When two 4-bit codes share a byte and the loop walks an axis whose elements are not contiguous, IGC cannot merge the read-modify-write
into wide messages, and one element per lane needs `intel_sub_group_shuffle` plus a divergent nibble select per element. Give each lane
**a byte and a row parity** instead (`col = sglid % (SG/2)`, `par = sglid / (SG/2)`) and combine the halves with one butterfly
(`sglid ^ (SG/2)`); for min / max this is bit-identical (fmax / fmin are commutative and associative). Traps:
- a loop variable that varies by lane (`for (t = par; ...; t += 2)`) steals the registers of a private array: keep loop bounds and
  indices uniform;
- the **shape** of a uniform guard decides whether the inner loop unrolls: a loop bound set to 0 or `if (skip) return;` at the top of
  an inline helper lost the unroll, the same check at the **call site** kept it;
- preserve type promotion per expression (`(max == min) ? 0.004 : (max - min)` subtracts in half, then widens);
- `reqd_work_group_size(1, 1, SUBGROUP_SIZE)` rejects any other local size with CL_INVALID_WORK_GROUP_SIZE (-54): remove it before
  widening the workgroup.

> **Case (attention kernel, B70, MEASURED):** in a KV-cache writer kernel, a 4-bit cache layout with a strided packed axis raised the per-token instruction slope 18.3 -> 40.3 and one decode dispatch 2904 -> 3427 ns; the byte-plus-parity mapping gave 2776 ns (whole model, 31,620 calls: 192,259,083 / 216,920,855 / 192,274,023 ns); a lane-varying loop variable had been 1.8x slower (`r[a0]` 2 -> 274) and the guard in the helper body 18.7 us vs 5.6 us at the call site. A standalone probe predicted the large prefill ratio (-52.1% vs -52.2% in the model) but not the small decode one (-4.4% predicted, a tie measured).

### 10.2 Store-sector floor

- Store cost scales with the number of distinct sectors written by the dispatch: one thread writing 8 B into each of 16 rows 128 B
  apart dirties 16 sectors; a thread that owns one contiguous, line-aligned 192 B span dirties 2.
- Xe2 does not merge sub-line writes from different threads that share L1 (co-locating them in one workgroup did not help, §12).
- **ISA / message count cannot see this.** Only an ablation (TIMING-ONLY variants that remove one part, e.g. the data stores) found it.

> **Case (attention kernel, B70, MEASURED):** in a KV-cache writer kernel, ablation of one dispatch in ns (floor / old-data loads / data stores / total): contiguous layout 2201 / 723 / 423 / 3353, strided layout 1283 / 889 / 2014 / 3700, although the strided version had fewer instructions (4249 vs 4448) and the same store messages (50 vs 51); about 0.5-0.8 ns per sector (1024 sectors -> 912 ns, 2048 -> 2014 ns); four candidate fixes all failed, so the +12.1% dispatch regression was accepted (+0.019 ms per token).

### 10.3 Private arrays in scratch after a compiler upgrade, and store order

- After an IGC upgrade (2.36.3 -> 2.41.5) a kernel reported `TPM=576` at every shape. **Not register spill**: the `.asm` header had
  `//.private memory size 576` and no `//.spill size`; `*_optimized.ll` kept one `alloca` into which LLVM had merged two helpers'
  private arrays (576 = 2 x 9 halves x 16 lanes). Every index was subgroup-uniform but a runtime value: IGC 2.36 promoted that,
  2.41 does not. 256 GRF, `IGC_ByPassAllocaSizeHeuristic=1`, `IGC_DisablePromotePrivMem=0` and
  `IGC_LLVMCommandLine=-disable-inlined-alloca-merging` all left 576.
- Fix: compile-time indices only. Loop over all slots with `unroll_for` and a uniform `if (it < n)`; write or read a value whose slot
  is known only at run time through a select over every slot; give odd tails their own variable. A runtime subscript into a vector
  type avoids scratch but costs indirect `r[a0]` accesses (§12).
- **Store order across threads**: when many workgroups write small pieces of the **same** lines in the same row order, they queue on
  the lines. Start each workgroup at a different row (e.g. `get_group_id(2) % 8` over 8 rows, one indirect register read per store),
  only where it measures faster. Ordering across threads mattered even though co-location (§10.2) did not.
- Compare the written buffer bytes, not only the downstream output: the functional test passed two writer variants that corrupted the
  written buffer (chapter 05).

> **Case (attention kernel, B70 1800 MHz, MEASURED):** in a KV-cache writer kernel, the scratch made the prefill dispatch 1.3-1.6x the older writer (322 vs 224 us at 8K for one model), compile-time indices took it to 172 us with cache bytes bit-identical; with the scratch gone one decode dispatch got slower (5.75 vs 5.35 us) because 16 workgroups now stored 8 B each into the same 128 B rows back to back (a TIMING-ONLY variant without the 8 data stores: 3.99 us), and rotating the start row gave 5.03 us at that head size but +3-8% / +5% at the others.

## 11. Dynamic shape, padding, OOB risks

| Risk | Fact | Mitigation |
|---|---|---|
| 2D block OOB | HW fills with 0 outside width / height. **A global scalar OOB read on Xe2 gives not 0 but CL_OUT_OF_RESOURCES or garbage** | clamp the 2D surface to the valid region; always guard scalar reads |
| cost of OOB rows (Xe3p) | rows outside the surface are zero-filled but **not free**: a message took longer the more of its rows fell outside (height or y < 0); Xe2 not measured | match the message height to the data (e.g. the page height); prefer a layout that needs no partly-outside message (chapter 10 §10.2) |
| unwritten memory (partially filled buffers or pages) | NaN survives masking (`-inf + NaN` and `0 * NaN` are NaN) | clamp the surface height to the valid rows; for a dequantized operand that is not overwritten later, force both scale and zp to 0 on invalid rows |
| indirect lookup past the valid range | an out-of-range index-table entry can point anywhere | clamp to an entry that is always valid (always-allocated block 0); values read there must be finite if their weight is exactly 0 |
| last tile | the tile base can exceed the valid count -> a read with height <= 0 is illegal | skip the read and zero-fill |
| column tail | with surface width = valid row bytes the HW zero-fills; no leak into the next segment | set the width to the valid bytes |
| dynamic padding | pads arrive at run time via shape_info; the host cannot prove pitch % 16 or start alignment | refuse the 2D path, or trust documented assumptions (residual wrong-result risk, §2.1 #12) |
| dynamic broadcast dims | a dim that is dynamic at JIT time can be 1 at run time; assuming the full extent reads past the buffer | index with `D == 1 ? 0 : i` and bound by the runtime dims (static shapes fold to byte-identical code; dynamic adds one compare to the prologue) |
| runtime alignment of a packed view | runtime padding can make the first element offset odd, breaking a dword view (§4.3) | runtime check + exact fallback that reads the same data (not a copy that differs numerically) |
| ignored pitch | an index computed from logical sizes instead of the padded pitch misreads padded inputs (a writer misread every row after the first) | use the layout pitch everywhere; include padded inputs in the tests |

> **Case (attention kernel, B70, MEASURED):** a mask whose trailing dim was dynamic at JIT time was assumed to have one row per query; at run time it was `[B, H, 1, K]` and the kernel read the 1-row buffer for up to 15x the rows: CL_OUT_OF_RESOURCES / NaN.

> **Case (attention kernel, B70, MEASURED):** with N(0, 0.1) test data the scores were nearly uniform after softmax, which hid misreads of the score operands (only value misreads showed); scaling the logits by 128 exposed one (error 0.068 vs 0.003), but not in every case (0.0021): make the test data sensitive to the operand whose read path changes.

### 11.1 Operands with different work splits inside one tile

> **Case (attention kernel, B70 estimated, MEASURED):** a kernel read rows [0, p) of K and V from a cache and [p, n) from raw inputs, choosing the source per subgroup inside one loop tile; K's choice followed the per-subgroup key split of the first GEMM, V's the different split of the second, and only V was wrong (also with an f16 cache, so not quantization error); the mechanism was never identified, and cutting each iteration exactly at p, so every iteration's source choice is workgroup-uniform, fixed it.

Lesson: when two operands of one tile are split across subgroups differently, a per-subgroup source boundary is dangerous; make the
boundary workgroup-uniform.

## 12. Failed / rejected experiments: general rules

| # | Rule | Evidence |
|---|---|---|
| 1 | Coalescing alone does not beat scalar gathers if the new read needs shuffles or per-element scale reloads; a transform read and cached scales must ship together | B580, MEASURED: i8 `8b_16r16x4c` 30,780 ns and transform 8b without scale caching 29,687 ns, both slower than the scalar path |
| 2 | Cutting the read count (reusing an over-read half) is not a goal: gates and iteration-carried state perturb IGC scheduling, caches absorb the discarded half | B580, MEASURED: 3 attempts, 21,666 -> 22,812 ns or flat |
| 3 | Removing work to measure its cost changes scheduling / register allocation (observer effect) | B580, MEASURED: removing the dequant made it slower (32,916 ns) |
| 4 | Fewer messages is not faster: count `mov`s, message kind and touched lines | ISA: `vload16` instCount 4868 -> 4565 but `mov` 2185 -> 2275, d32 16 -> 48; B70, MEASURED (one run): 4x fewer demand messages +3.8 / +14 / +9% |
| 5 | 256 GRF halves the resident threads: it loses on message- or gather-bound kernels even when it removes spill | B70, MEASURED: +47% (9.57 -> 14.12 ms), +70% (1,474,574,702 -> 2,502,030,737 ns) |
| 6 | The tiling with the minimum static message count can lose to more threads | B70, MEASURED: 397.9 M -> 427.7 M ns |
| 7 | Prefetching loads that are already pipelined or cache-resident costs | MEASURED: 3.6% slower (B70 estimated); next-tile address prefetch +15.7% / +4.0% at 64 / 256 B stride (B70); 0 to +1.6% where re-reads hit L1 (B70) |
| 8 | A prefetch distance whose in-flight set overflows L1 loses | MEASURED, hardware not recorded: +2.21% at distance 16 |
| 9 | Spending SLM to remove redundant work: compute the occupancy change first | ASSUMED: -24% ops vs -25% resident workgroups, dropped |
| 10 | 2D block IO outside the hot loop is not worth a correctness risk | MEASURED: +0.35% |
| 11 | Xe2 does not merge sub-line writes from different threads that share L1 | B70, MEASURED: co-located writers no gain (+479 ns at 2 per workgroup) |
| 12 | Judge by absolute time against the production baseline, not by a ratio | B70, MEASURED: fewer partitions improved the ratio (0.90) but 4337 vs 3700 ns |
| 13 | A long-lived private array across iterations raises register pressure | B70, MEASURED: about 12% worse (177,716 vs 158,661 ns) |
| 14 | A runtime subscript into a vector costs indirect `r[a0]` reads (selects over a static array cost less); compiler knobs do not move a runtime-indexed private array out of scratch | B70 IGC 2.41, MEASURED: 353 indirect accesses, 6.15 vs 5.35 us and 31.4 vs 13.7 us; 256 GRF / IGC knobs left `TPM=576` |
| 15 | Store-order rotation is shape-dependent; select chains or a `switch` per store cost more than one indirect read | B70, MEASURED: +3..8% and +5% at other shapes |
| 16 | Sharing tiles across concurrent workgroups (workgroup order) does not remove a miss-latency knee | B70 1800 MHz, MEASURED: +5.2% / +4.1% at 8K / 32K, knee unchanged |
| 17 | A branch around partial-tile zeroing can make IGC copy whole tiles; fold the mask into the extraction | B70 1800 MHz, MEASURED: 565 vs 508 us |
| 18 | Paired / multi-block reads across indirectly addressed blocks are forbidden | blocks are not adjacent |
| 19 | A probe comparing two builtins needs a sentinel fill and a written-slot count | an all-zero "match" left one comparison undetermined |
| 20 | Some builtins exist in libigc but are not declared in OpenCL C | IGC 2.41, ocloc: `transpose_32b_16r16x1c` undeclared |
