---
name: xe-block-io-prefetch-barrier
description: Playbook for the memory path of Intel Xe2 (SG16) / Xe-HPG (SG8) OpenCL kernels in OpenVINO intel_gpu - 2D block read/transform/transpose/write/prefetch legality (width/pitch/base, 8b transform 32-row only, 32b-only transpose), host gates with in-kernel base fixup and padded views, contraction-axis permutation, sub-64 B rows (wider-pitch surface, 1D uc16 read), classic/local block IO, SLM use, prefetch cost in cache lines, split barriers, scalar gathers vs relayout, store sectors, OOB/dynamic-shape hazards. Use for block2d, unaligned or padded inputs, prefetch, barrier_arrive, scalar gather, memory-bound kernels.
---

# Xe memory IO / prefetch / split barrier playbook

Source of every rule and number: `src/plugins/intel_gpu/docs/ocl_perf_guide/02-memory-io-prefetch-barriers.md` ("ch02").
DPAS / tiling: `01-dpas-and-tiling.md`; numerics / dequant: `03-numerics-quantization.md`; ISA / spill: `04-spill-isa-profiling.md`; methodology: `05-methodology-and-pitfalls.md`.

## 0. Working rules
- Numerical correctness before performance: check NaN / Inf from unwritten memory and OOB rows, dynamic shape, padding.
- No performance claim without a measurement; mark MEASURED / ISA / ASSUMED and give hardware and conditions. Static ISA counts disagreed with runtime several times (ch02 §9.2, §10.2): compare message *kind* and touched lines / sectors; time decides.
- Get approval before long or heavy runs on shared hardware; propose exact command blocks (ch05 §5.1). One change per A/B. Select the device explicitly on multi-GPU machines.

## 1. 2D block IO builtins (ch02 §1)
- `cl_intel_subgroup_2d_block_io` exists only on Xe2. Xe-HPG (DG2, ARL-H) rejects read, write and prefetch at compile time; the pragma only warns and the macro stays undefined, so `#ifdef` cannot switch it: decide on the host (SG16, Xe2+ target) and pass a JIT switch.
- `intel_sub_group_2d_block_read_<variant>_<bits>_<rows>r<cols>x<count>c(base, width_bytes, height, pitch_bytes, int2 coord, dst)`: `coord.x` in **elements** (8b byte, 16b half, 32b dword), `coord.y` in rows, width / pitch in **bytes**.
- Lane meaning: plain read lane = column, element = row; transpose (32b) lane = row; 16b transform lane = column, dword = 2 rows; 8b transform lane = column, uint = 4 rows. `transpose_32b_32r8x1c`: lane L = rows y+L and y+16+L, element 2i = (y+L, x+i), 2i+1 = (y+16+L, x+i).

| Kind (ocloc `-device bmg`) | Exists | Missing |
|---|---|---|
| 8b transform | `32r16x1c`, `32r16x2c`, `32r16x4c` | any 16-row transform |
| 8b plain | `16r16x4c`, `16r32x1c`, `32r16x4c` | `32r16x1c` (1-byte needs a column count multiple of 4) |
| transpose | 32b only: `16r8x1c`, `32r8x1c` | 8b / 16b; `transpose_32b_16r16x1c` / `64b` are in libigc but undeclared in OpenCL C |
| 16b plain | `16r16x1c`, `32r16x1c` (layout unverified) | |
| prefetch 8b | `32r16x1c`, `16r16x4c`, `16r32x1c/2c`, `32r16x2c/4c`, `32r32x1c/2c` | no transform / transpose distinction |

- **Probe every new read shape on the device**: fill each source element with its coordinate, fill the destination with a sentinel, count written slots (an all-zero "match" once hid that nothing was written). `16b_32r16x1c` as a drop-in for 2x `16b_16r16x1c` is NOT verified.

## 2. Legality (ch02 §2, §2.1)
| Rule | Spec | B70 measured |
|---|---|---|
| subgroup | 16, full | - |
| `coord.x` | multiple of 4 (8b), 2 (16b) | - |
| base | 64 B aligned | misaligned 4 / 16 / 32 / 48 B read correctly if pitch % 16; 2 B wrong |
| width | 64..2^24 B, multiple of 4 | 256 B and 1024 B f16 correct (within the specified range) |
| pitch | >= width, multiple of 16 B | 260 / 264 B: **wrong results** |
| height | (0, 2^24] | HW fills OOB rows with 0 |

- `row_bytes >= 64 && row_bytes % 64 == 0` is stricter than the spec. With pitch and base integer multiples of the row, the spec needs only `width >= 64`, `pitch % 16` and a fixable base; 80 / 96 / 112 B rows are legal.
- Device tolerance is not a rule: keep the 64 B base / 16 B pitch rules in the gate and guard the base rule with a host-side test of the gate.
- Before a new 2D path or a gate change, check all of: SG16 on Xe2+; variant exists; 8b transform consumes 32 rows, transpose is 32b; width >= 64 B; pitch % 16 (row stride including padding); base 64 B aligned or fixed up with `width + prem <= pitch` proven; with fixup on a 32b read `prem % 4 == 0` provable; `coord.x` unit; surface height clamped to valid rows; no read with height <= 0; column tail via width = valid row bytes; dynamic-padding assumptions documented next to the gate; multi-block reads only over contiguous rows (not paged / indirect storage); fixup flags derived after any debug override.

## 3. Host gates: base fixup, padded views (ch02 §3)
- A failed gate usually falls back to per-lane scalar gathers (an order of magnitude more messages): check width, pitch and base separately before accepting it.
- Relax `% 64` to `row_bytes % 16 == 0 && row_bytes >= 64` and fix the base in the kernel:
  ```c
  const uint prem = (uint)(as_long(src) & 63);
  const global T *src_b2d = (const global T *)((const global char *)src - prem);
  const int width_b2d = width_bytes + (int)prem;   // widen backwards; must stay <= pitch_bytes
  const int x0 = (int)(prem / sizeof(T));          // read at (x0 + x, y)
  ```
  The widening goes to lower addresses, so columns past the row stay OOB and zero-filled. The pitch is unchanged, so prove `width_bytes + prem <= pitch_bytes`: for an `a`-byte-aligned base `prem <= 64 - a` (48 for 16 B), or use the exact static `prem`. Tightly packed rows fail it (80 B rows, pitch 80, view at row 1: prem 16, width 96 > 80) and keep the fallback; width > pitch on the device is untested. Prove `base - prem` stays in the allocation (64 B-aligned allocation, view base `alloc_base + m * row`). Cost: 2 ANDs hoisted. 32b reads need `prem % 4 == 0`, else keep the strict gate. Derive the fixup flag **after** any override that forces 2D.

> **Case (attention kernel, B70, MEASURED):** f16 rows of 144 B (head size 72) failed a `% 64` gate only on base alignment (width 144 B and pitch 2304 B were legal), so two operands fell back to 256 per-lane scalar gathers per subgroup per loop iteration; `% 16` plus the base fixup made that prefill 6.96x faster, and skipping the all-zero depth tiles past the row end added 1.33x (9,570,971 -> 1,030,869 ns, 9.28x): check width, pitch and base separately before accepting a gather fallback.

- **Padded views (ch02 §3.3):** in a simple format with X unpadded, `row % 16 == 0 && row >= 64` implies the pitch rules, other padding only multiplies the pitch, and pad-before shifts the base by a multiple of 16 B that the fixup recovers. Gate on "simple format and X unpadded", reading `padding::_lower_size` / `_upper_size` / `_dynamic_dims_mask` via `get_channel_index` as `jitter.cpp` does.
- Trap: rows that are sub-spans of one padded axis (rank-2 `[rows, groups * group_size]`) move base and stride arbitrarily, and "X unpadded" passes vacuously (`get_channel_index` returns -1): gate on the actual start offset and row stride; dynamic padding cannot be proven.
- **The row is the innermost axis (ch02 §3.5):** a `[C][16]` 16-bit tile has 32 B rows (below 64 B, pitch < width) whatever the outer sizes. Options: wider-pitch surface (ch02 §4.4, §4.5), 1D block read (ch02 §5.2), relayout (ch02 §9).

## 4. 8b transform 32-row only, transpose 32b only (ch02 §4)
- A 16-row consumer of the 8b transform reads 32 rows and discards 16 (50% over-read). nGEN GEMMs avoid it by programming the descriptor height; OpenCL cannot. Removing the over-read is not a goal unless a 16-row, VNNI-aligned, shuffle-free path exists and measurably reduces time.
- **Transpose an 8-bit surface as dwords:** pass byte width / pitch to `transpose_32b_16r8x1c`; 8 dwords = 32 8-bit elements = two f16 depth tiles after dequant (messages halve). `x = r * 8` is the same for f16, i8 and u4, so one call site and its prefetch serve every precision.
- **Permute the contraction axis (ch02 §4.3):** when a read gives lane L the pair (2L, 2L+1), apply the same permutation to both operands (order-changing), e.g. lane L holds channel `32 * (db >> 1) + 2L + (db & 1)`. Everything indexed by the contraction axis (other operand, per-channel scale / zp) follows. A 16-bit operand in that order: `read_32b_8r16x1c` with x in dwords, take the half matching the tile parity (second read hits L1); check `(x0 & 1) == 0` at run time and fall back to an exact per-lane gather.
- **Reinterpreted 8-bit surface (ch02 §4.4, NOT hw-verified):** 16 data + 4 metadata bytes per channel -> width = pitch = 80 B, height C / 4, `transform_8b_32r16x1c` at `coord.x = 20 * c`; slot i = channel 4i + c. Probe first.
- **Sub-64 B rows via a wider-pitch surface + 32b transpose (ch02 §4.5, hw-verified):** declare `[C][16]` 16-bit as width = pitch = 64 B, height C / 2; at x = 8 * (db & 1), y = 16 * (db >> 1) lane L holds channel `32 * (db >> 1) + 2L + (db & 1)`; dword i holds elements (2i, 2i+1).
  - `transpose_32b_32r8x1c` reads tiles db and db + 2 in one message but keeps 16 dwords per parity live: 32 rows at 256 GRF, 16 rows at 128 GRF.
  - Never-written positions can hold NaN and the read cannot clamp them: AND each extracted position with an all-ones-below-valid-count mask (`sub_group_broadcast`), which turns the extraction `mov` into a free `and`. Do not branch on the partial tile (IGC copies the rows). Negative control: reading the other parity must fail the tests.

> **Case (attention kernel, B70 1800 MHz, MEASURED):** a 16-bit cache with 32 B rows was read with one gather message per key: 1,465 us per call; the 64 B surface with one 16-row transpose per depth tile and an `if (valid < 16)` branch for the partial tile: 565 us (the branch made IGC copy the extracted rows, 16 phi `mov`s per depth tile); the `and` mask instead of the branch: 508 us; the 32-row transpose: 460 us, against 441 us for a block-readable relayout that would have moved every reader of the layout.

## 5. Classic, 1D and local block IO; wider reads (ch02 §5)
- **Classic** (`intel_sub_group_block_read_us8`, `_read8`, `block_read(const global uint*)`): 4 B address alignment required. DG2: odd row pitch with `block_read uint` and a 2 B offset with `block_read_us` gave wrong results. Use it only for an even pitch, 4 B-aligned address and a whole tile; else load a dword at `addr & ~3` and shift (a two-`ushort` fallback was miscompiled on DG2).
- **1D whole-tile read** (`intel_sub_group_block_read_uc16`, SG16) for contiguous tiles with rows < 64 B: component i is byte `SUBGROUP_SIZE * i + L` of lane L in a 256 B window; with `COLS = ROW / 16`: `16 * r + i == t * COLS + c`.
  - COLS a power of 2 keeps r compile-time. For a runtime c, bias the base by `SUBGROUP_SIZE * c` and pass c = 0 (a runtime i becomes indirect register addressing); for a compile-time c, hoist the reads out of the inner loop.
  - ISA: `uc16` = one `load.ugm.d32x64t.a64` (256 B), `uc8` = `d32x32t`; works on `__local`. Keep the last touched byte inside the allocation.
  - Drop a per-row guard only where the value is multiplied by an exact 0 and is always finite (4-bit codes are).
  - Mutually exclusive fast-path gates: relaxing one silently replaces the other; re-measure the shapes that change path.
- **Local / Xe-HPG (ch02 §5.3):** local `uint` / `ushort` block IO works without a pragma; an SG8 DPAS operand from SLM via `as_int8(intel_sub_group_block_read8((local uint*)&slm[...]))` works. DG2 rejects 2D block IO and subgroup buffer prefetch; generic `prefetch()` compiles to one null-destination `load.ugm` (no effect in one recorded DG2 observation). An SG16 `short8` DPAS on DG2 is silently dropped: treat 0 `dpas` in the ISA as failure.
- **Fewer, wider reads (ch02 §5.4):** merged 2-block reads or `intel_sub_group_block_read_ul4` (512 B SLM) are value-preserving if the same bytes land in the same registers. They pay while Send-bound and lose when data stays in cache; `ulong4` -> `int8` costs 8 deinterleave `mov`s per read; merges do not add up and can flip sign with the kernel variant: decide per variant and size.
- Prove a new IO path forced on for every shape in the test set: `block_write_ul4` to SLM stored wrong data on dynamically padded inputs while per-lane `ulong` stores passed.

## 6. SLM (ch02 §6)
- Use SLM for data several subgroups reuse (staged operand, results fed back as a DPAS operand, cross-subgroup reductions such as `__builtin_IB_atomic_max_local_f32`). A GEMM inner loop needs none: stream operands with block reads + prefetch.
- SLM per workgroup caps resident workgroups (Xe2: 128 KB per Xe-core), but occupancy headroom is not throughput: compute the resident-workgroup change before spending SLM.
- Lay SLM out for its reader (the read's vector element innermost). Splitting the reduction axis across subgroups adds an SLM partial buffer and a barrier.

## 7. Software prefetch (ch02 §7)
- No destination register, so it buys memory-level parallelism occupancy cannot; ~8 instructions of address / descriptor setup each. Use the **same surface, base fixup and coordinates** as the read it serves (8b prefetch exists).
- Prefetch loads that are exposed (one dependent accumulator chain walking many blocks), not loads already pipelined (independent DPAS chains over one block) or hitting L1 / L3. Issue it where independent work hides it (split-barrier window), never right before the consumer.
- Distance is non-monotonic; a distance whose in-flight set overflows L1 loses.
- **Cost = cache-line requests to L3 (ch02 §7.6):** L3 fills whole lines (256 B on B70, `clinfo` "Global Memory cache line size"); step addresses by exactly one line.
- L3-only address prefetch: one `__builtin_IB_lsc_prefetch_global_uchar(p, 0, 2u /* L1UC_L3C */)` per 256 B line, lines dealt over all lanes of the workgroup, rows clamped inside the tensor. It helps against an L3-capacity knee; where data fits L3 it only adds requests. `cooperative_prefetch_2d_*` (`tile_ops.cl`) issues 64 B addresses per lane: step by one line over long rows.
- Declaring the builtin in a kernel file: cache control as `uint`, guarded by `!defined(GPU_OCL_TILE_OPS_H)`; an `enum` fails ("redefinition of 'LSC_LDCC'") because the codegen `#undef`s file macros between kernels of a batch.
- A prefetch changes no value: outputs bit-identical with it forced on and off at every shape. A toggle never measured alone is unproven.

> **Case (attention kernel, B70 1800 MHz, MEASURED):** address prefetch of one tile's 1 KiB rows, per call vs none at 8K / 32K keys: 64 B stride (4 requests per line) `L1UC_L3C` +17.0% / +4.5%, `L1C_L3C` +15.0% / +4.4%; 128 B +4.4% / -5.8%; 256 B (one request per line) -0.5% / -11.0%, with `L1C_L3C` +1.2% / -8.9%; 512 B -0.1% / -3.5%. Demand reads with 4x fewer messages for the same lines (32-row x 2-block) were 4-14% slower (one run).

## 8. Split barrier (ch02 §8)
| Before arrive | Between arrive and wait | After wait |
|---|---|---|
| SLM atomics / writes other subgroups read | prefetch of next operand tiles | read the aggregated SLM value |
| result tile to SLM used as a DPAS operand | rescale a private accumulator | block-read the SLM tile |
| partial results to SLM | prefetch first tiles of the next phase | reduce the partials |

- Between arrive and wait, only work that does not read the SLM the barrier protects. It gains only when there is work for the window.
- Do not change barrier count or placement for a fast path: a loop that skips blocks with `continue` keeps its barriers outside the loop.
- DG2 SG8: local float max atomic and split barrier pass.

## 9. Scalar gathers and relayout (ch02 §9)
- A block read puts the innermost axis on lanes; if the DPAS operand needs the other axis, the kernel degrades to SIMD-1 scalar gathers. Usual exits can be closed: transpose is 32b only, the innermost axis may be too short, swapping A / B turns free in-register reductions into `sub_group_reduce`.
- Fix with a reinterpreted surface (ch02 §4.4, §4.5) or a relayout with the lane axis innermost; pre-Xe2 support needs an arch gate and a non-2D fallback.
- A relayout must reach every writer and reader: enumerate them from the single place the layout is decided. A green suite is not evidence: some test must read the written buffer back.
- Compare message kind and touched lines, not counts: `load.ugm.d32x8t (1|M0)` is a block load (already optimal); `vload16` of per-lane rows is a scatter of 16 `load.ugm.d32 (16|M0)`.

> **Case (attention kernel, B70 estimated, MEASURED):** after a cache relayout a rotation kernel paired different tokens and corrupted all 512 pairs while all 59 default tests passed; a test that read the cache back failed 4/4, and a reorder kernel's 8/8 green test shared the old layout assumption, so kernel and test were fixed together.

- **Per-row scale / zp and table lookups (ch02 §9.4):** lane-uniform loads in the innermost loop become one SIMD-1 message per value. Use one cooperative wide load (lane = row) at the tile top + `sub_group_broadcast` with a compile-time lane; hoist indirection-table lookups to one per block (read once per lane if the work covers `SUBGROUP_SIZE` entries).

## 10. Write path (ch02 §10)
- **Packed 4-bit writes along a strided axis:** give each lane a byte and a row parity (`col = sglid % (SG/2)`, `par = sglid / (SG/2)`), combine with one butterfly (`sglid ^ (SG/2)`; bit-identical for min / max). Keep loop bounds and indices lane-uniform; put uniform guards at the call site, not at the top of an inline helper (unroll lost); preserve type promotion; `reqd_work_group_size(1, 1, SUBGROUP_SIZE)` rejects other local sizes (-54).
- **Store-sector floor:** store cost scales with distinct sectors written; Xe2 does not merge sub-line writes of different threads sharing L1. ISA / message counts cannot see it; find it by ablation (timing-only variants).
- **Private arrays in scratch:** `TPM=` with `//.private memory size` and no `//.spill size` is not spill. Use compile-time indices only (`unroll_for` + uniform `if (it < n)`, select over every slot for a runtime slot, own variables for odd tails); compiler knobs and 256 GRF did not move it.
- **Store order:** many workgroups writing small pieces of the same lines in the same order queue; rotate the start row only where measured faster (shape-dependent).
- Compare the written buffer bytes, not only the downstream output.

## 11. OOB, dynamic shape, padding (ch02 §11)
- 2D OOB is zero-filled; a **global scalar OOB read on Xe2 gives CL_OUT_OF_RESOURCES or garbage**: clamp surfaces, guard scalar reads.
- Unwritten memory: NaN survives masking (`-inf + NaN`, `0 * NaN`): clamp the surface height; for a dequantized operand not overwritten later force scale and zp to 0 on invalid rows.
- Indirect lookups past the valid range: clamp to an always-valid entry; values read there must be finite if their weight is 0.
- Last tile: skip a read with height <= 0 and zero-fill. Column tail: width = valid row bytes.
- Dynamic padding: the host cannot prove pitch % 16 or start alignment: refuse 2D or document the assumptions (residual risk).
- Dynamic broadcast dims: a dim dynamic at JIT time can be 1 at run time: index `D == 1 ? 0 : i`, bound by runtime dims.
- Runtime alignment of a packed view: runtime check + exact fallback reading the same data. Use the layout pitch everywhere; include padded inputs in tests.
- Operands of one tile split across subgroups differently: make any per-subgroup source boundary workgroup-uniform (ch02 §11.1).
- Make test data sensitive to the operand whose read path changes.

## 12. Falsified beliefs (evidence: ch02 §12)
Each of these was wrong: coalescing alone (without cached scales, with shuffles) beats scalar gathers / cutting the read count is a goal / removing work measures its cost (observer effect) / fewer messages is faster / 256 GRF fixes a message- or gather-bound kernel / the minimum static message count beats more threads / prefetching pipelined or cache-resident loads helps / SLM for redundant work pays without the occupancy math / 2D IO outside the hot loop is worth a correctness risk / co-located writers merge sub-line stores / a better ratio is a better absolute time / long-lived private arrays are free / store-order rotation generalises across shapes / workgroup ordering removes a miss-latency knee / a branch around partial-tile zeroing is free / multi-block reads across indirectly addressed blocks are safe / a probe without a sentinel proves a match / every libigc builtin is declared in OpenCL C.
