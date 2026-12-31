# 03. Numerics: quantized-data dequantization, precision and accuracy verification

Scope: numerics of OpenCL kernels on Intel Xe GPUs in OpenVINO intel_gpu (`src/plugins/intel_gpu/src/graph/impls/ocl_v2/`):
accumulator and conversion rules, -inf / NaN handling, cheap int8 / u4 → f16 widening, folding scale / zero point (zp) around
DPAS, bf16 handling, and how to verify accuracy.

Notation: **MEASURED** = measured value with its hardware and conditions, **ASSUMED** = code reading or hypothesis. Hardware
abbreviations: B580 / B70 = Xe2 dGPU, DG2 = Xe-HPG; all B580 numbers predate B70 and are treated as stale. Static ISA numbers
(instruction count, `mov` count) are `ocloc -device bmg` results, not time. GEMM terms: `C[m][n] = sum_k A[m][k] * B[k][n]`,
K is the reduction (depth) axis.

Related chapters: DPAS operand roles / tiling → `01-dpas-and-tiling.md`, 2D block read / prefetch / barriers / OOB reads →
`02-memory-io-prefetch-barriers.md`, spill / ISA / profiling → `04-spill-isa-profiling.md`, general verification methodology →
`05-methodology-and-pitfalls.md`.

---

## 0. One-page summary (numerics rules)

| Rule | Basis |
|---|---|
| Accumulate in f32: the DPAS accumulator is `float8`, reductions (max, sum, row sums for correction terms) are f32. Only the DPAS operands are f16 / bf16 | DPAS builtins take a `float8` acc; error growth of an f16 accumulator is **ASSUMED** (§10 #11) |
| An f16-rounded operand normalized by a sum of the unrounded f32 values: numerator and denominator differ by one rounding (~5e-4 relative). Values in [0, 1] cannot overflow f16 | f16 relative rounding 2^-11 |
| Operation order is part of the result: `exp2(x*s - m*s)` (one fma) and `exp2((x - m)*s)` round differently; so do another summation order and a partial product accumulated in a separate accumulator before it is added. To be bit-close to a reference kernel, reproduce its order exactly; otherwise treat the change as order-changing | §9.3 |
| When rewriting numerics code, preserve the type promotion of the replaced code expression by expression: `(max == min) ? 0.004 : (max - min)` on half operands subtracts in half and widens afterwards, `fabs(max * 0.1f)` is float | — |
| Dequant is affine, so scale / zp can be moved outside DPAS (into A, onto C, or into a correction term) | §5 |
| The f16 integer widen (`0x6480` / `0x6400`) is exact; folding its bias into zp is exact only for an integer zp (ulp = 1 in [1024, 2048)) | §4.5, §4.8 |
| Never-written memory (padding, unused rows, their scale / zp) may hold NaN: `NaN + -inf = NaN`, `0 * NaN = NaN`. Neither an added `-inf` nor a zero weight erases it: assign, clamp the read, or force scale = zp = 0 at load | §0.1, §5.2 |
| bf16 has no widen trick; keep bf16 as `ushort` bits and convert with the bf16 helpers | §8 |
| e4m3 (Xe3p): e4m3 → f16 is exact; f16 → e4m3 turns overflow and Inf into NaN (the clamp form saturates); f32 reaches e4m3 only through f16; a NaN byte in a DPAS operand makes the whole output row NaN | chapter 10 §10.2-§10.3 |
| Do not judge kernel correctness by an end-to-end metric (WWB). Compare the first layer with identical inputs, against the output dtype ULP | §9.2 |
| Classify a toggle before believing its result: bit-preserving ("no change" is not evidence) vs order-changing (a moved metric is a re-roll) | §9.3 |

### 0.1 -inf / NaN in reductions and exponentials

- `-inf - (-inf) = NaN`. The max of a row whose entries are all `-inf` is `-inf`, so `x - max` (and its exp) is NaN for every
  entry of that row. Guard with `ok = isfinite(max)` and use 0 as the exp result when `!ok`.
- A sum that can be 0 (no valid entry) needs a guarded reciprocal: `inv = (l > 0) ? recip(l) : 0` gives output 0 instead of NaN.
  Whether 0 matches what the reference produces for such a row (it may produce NaN) must be checked against the reference.
- `exp2(-inf) = 0` for the full-precision built-in. The extreme-value behavior of OpenCL `native_*` functions is
  implementation-defined: that `native_exp2(-inf)` returns 0 on Xe2 is **ASSUMED** (exercised indirectly by tests, no dedicated check).
- `fmax(x, NaN)` returns `x`: a max reduction silently ignores NaN and only the sum turns NaN, so the symptom appears later
  than the cause.
- Branchless guard: IGC compiled `ok ? native_exp2(x) : (float8)0.0f` as a goto/join around the exp2 of every block, so the
  blocks could not interleave. Compute first, then select:
  ```c
  float8 e = native_exp2(x);
  e = select((float8)0.0f, e, (int8)(ok ? -1 : 0));
  ```
  `select` returns exactly what the ternary returned (bit-identical); the Inf / NaN computed for `!ok` is discarded by the
  select and never reaches a sum.
  > **Case (attention kernel, B70 pinned clock, MEASURED):** switching back to the ternary cost +2.6% (qwen3-8b, 8K tokens, head size 128); −2.9% at maximum head size 512 (gemma-4-e2b, 8K tokens). Lesson: compute-then-select removes a per-block branch without changing a bit.

---

## 4. int8 → f16 conversion trick (`0x6480`)

### 4.1 What / why

Xe2 has no direct byte→half convert. `convert_half16(as_char16(x))` becomes a 3-step staircase of byte deinterleave (`mov :b`),
`:b→:w<2>`, `:w→:hf<2>`, i.e. about 3 movs per element. Instead, use **one XOR + (later) a half subtraction**:

```c
const ushort wbits = (ushort)0x6480 ^ (ushort)(w_byte & 0xFFu);   // w_byte = 2's-complement bits of a signed int8
const half   wide  = as_half(wbits);                              //  == (float)s + 1152.0
```

### 4.2 Bit derivation

f16 = `S(1) E(5) M(10)`, value = `(1 + M/1024) * 2^(E-15)`.

1. `0x6400 = 0 11001 0000000000` → E = 25 → 2^10 = **1024**, M = 0.
2. With E=25 the range is `[1024, 2048)` and ulp = 2^10 / 1024 = **1.0**. So `0x6400 | n` (n ∈ [0,1023]) = **1024 + n**, represented exactly at integer spacing 1.
3. `0x6480 = 0x6400 | 0x0080` → M = 128 → 1024 + 128 = **1152.0**. (`0x6480` is "1152.0h")
4. A signed byte s (2's complement) is the offset binary `s + 128` with **bit 7 inverted**: `u = s & 0xFF`, `u ^ 0x80 = s + 128 ∈ [0,255]`.
   - s ≥ 0: u = s, bit7 = 0 → set → s + 128.
   - s < 0: u = s + 256, bit7 = 1 → cleared → s + 256 − 128 = s + 128.
5. Therefore `0x6480 ^ u` = `0x6400 | (u ^ 0x80)` = `0x6400 | (s+128)` → value = 1024 + s + 128 = **s + 1152**. The XOR does (a) the sign→offset-binary conversion and (b) the exponent-field injection at the same time.
   (The `0x80` bit is a mantissa bit, so the exponent field `0x6400` is untouched: a byte is 0..255 → only the low 8 mantissa bits change.)

The result is an ordinary normal f16 (E = 25), not a denormal reinterpret.

### 4.3 Example (worked)

| s (int8) | u = s&0xFF | u ^ 0x6480 (=h bits) | mantissa | value | s + 1152 |
|---|---|---|---|---|---|
| +5 | 0x05 | 0x6485 | 133 | 1024+133 = 1157 | 1157 |
| 0 | 0x00 | 0x6480 | 128 | 1152 | 1152 |
| −3 | 0xFD | 0x647D | 125 | 1024+125 = 1149 | 1149 |
| −128 | 0x80 | 0x6400 | 0 | 1024 | 1024 |
| +127 | 0x7F | 0x64FF | 255 | 1279 | 1279 |

A C program confirmed that `as_half(0x6480 ^ u) - 1152.0 == (float)s` holds exactly for all 256 int8 values.
IGC compiles this to exactly 2 ops, `xor(:w, 0x6480)` + `add(:hf, 0xE480 = -1152)` (ISA confirmed). This is the same lowering
as oneDNN gemmstone `planInt8ToHF` (`copy_plan.cpp`).

### 4.4 How to fold scale / zp

- **Fold the bias into zp** (`zpb = zp + 1152.0h`): per element `(wide - zpb) * scale` = 1 sub + 1 mul. It only pays off when
  there is no separate bias-subtract add (microbenchmark, B580 static ISA: 145 inst / 62 mov with the bias subtraction kept
  separate and the adds blowing up, 130 / 62 folded).
- The subtraction result is `s - zp`, so **if zp is an integer it is exact in f16** (`1152+s` exact, `zp+1152` exact, difference ∈ ±255 exact). Only 1 rounding, at the scale multiply.
- Byte extraction is `(w >> (8*bb)) & 0xFF` (shift+mask). `as_char4(w)[bb]` produces a `:b` region deinterleave.
- Build the VNNI dwords directly: 4 bytes → 2 dwords:
  ```c
  dst[j*2+0] = as_int(((w & 0xFF) | ((w & 0xFF00) << 8)) ^ 0x64806480u);        // byte0, byte1 → half2
  dst[j*2+1] = as_int((((w >> 16) & 0xFF) | ((w >> 8) & 0x00FF0000)) ^ 0x64806480u);
  ```
  The (2i, 2i+1) pairs of a VNNI half2 dword match the byte order as-is → pure dword arithmetic with no sub-register moves.
- For unsigned u8, use `0x6400 | u` (= 1024+u) instead of the XOR. Only signed bytes need `0x6480 ^` (to invert bit 7).

### 4.5 Measured effect and limits

> **Case (attention kernel, B580 static ISA, MEASURED):** a microbenchmark dequantizing a 32-row asymmetric int8 key tile for DPAS: float dequant 132 inst / 77 `mov` / 48 `:b` → bias trick 100 / 24 / 0 (`mov` −69%). Kernel loop body (head size 128): 2751 → 2534 (key) → 2247 (key + value) instructions, `mov` 1535 → 1055 → 543. Lesson: the widen removes the `:b` byte-region moves entirely.

> **Case (attention kernel, B580 at fixed 2800 MHz, MEASURED):** device time (head size 128, 4096 queries, int8, floor ns) 5,620,520 → 5,406,562 (key, −3.8%) → 5,085,625 (key + value, cumulative −9.5%); ratio to the reference kernel 1.396 → 1.261. Not re-measured on B70. Lesson: a −69% `mov` count in the microbenchmark was −3.8% / −9.5% of whole-kernel time.

> **Case (attention kernel, Xe2 static ISA, MEASURED):** single-query kernel, int8, head size 128, M = 4: dword widen 4045 inst / 2022 `mov` vs `convert_half16(as_char16)` 4431 / 2852. Lesson: the dword widen also cuts `mov`s in a single-query kernel.

**Limits (pitfalls)**
- **Exact only for an integer zp.** `zp + 1152` has f16 ulp = 1, so a non-integer zp is rounded to an integer (`np.float16(7.3+1152)-1152 == 7.0`).
  With a non-integer zp, keep the widen bias as its own exact step (§4.8) or remove it separately in float (§5.3).
  > **Case (attention kernel, XMX devices, ASSUMED):** an int8 cache whose compression stores zp as i8 can fold the bias exactly; an int4 cache (zp in the query dtype) and a cache whose writer computes a non-integer zp cannot. Lesson: check the zp dtype and how the producer computes it before folding.
- bf16 has no such trick (§8). u4 uses a 1024 base (§4.6).
- If the bias added by the widen and the bias removed by a later correction term do not pair up (same value, same rounding),
  the result is silently wrong at a level a 6e-3 test threshold does not catch (§5.3).

### 4.6 u4 nibble

- `as_half(0x6400 | n) == 1024.0 + n` (n ∈ [0,15]), bias = **1024** (int8: 1152).
- **Adjacent packing** (byte b = elements 2b, 2b+1 along the depth axis) matches the (2i, 2i+1) pairs of a VNNI dword → natural depth order:
  ```c
  // byte → dword (half2) = (lo nibble, hi nibble); p = w >> (8*b)
  as_int(((p & 0x0000000Fu) | ((p & 0x000000F0u) << 12)) | 0x64006400u)
  ```
  The hi nibble (bit4..7) is moved to bit16..19 (low mantissa bits of the second half) with `<< 12`, and the `0x6400` exponent is ORed in → the two halves = (1024+lo, 1024+hi).
- The packing is also a producer constraint: if the two nibbles of one byte would be produced by different workgroups, the byte writes race.
  > **Case (attention kernel, any Xe, ASSUMED):** the cache writer splits the channels of a row across workgroups, so the key tensor was forced to adjacent packing (both channels of a byte stay in one workgroup). Lesson: choose the nibble packing together with the producer's work split.
- **Split packing** for an operand whose lanes are the N axis: the 8-bit transform 2D read (`transform_8b_32r16x1c`) has
  lane == byte column, so with adjacent packing lane c would own both columns 2c and 2c+1, which the DPAS N axis cannot express.
  With split packing (byte b = column b and column b + P, P = the packed row width in bytes = N / 2) lane c gets the same column for the low
  and the high nibble → the GEMM tile loop and the output store stay unchanged. Select the nibble with a lane-uniform
  condition, e.g. `cd < READS ? (x & 0xF) : (x >> 4)`.
- With a per-element non-integer zp, use a plain widen without the bias fold: at 1024 the f16 ulp is 1, against a 0..15 value range.
- **Permuted depth axis** when the operand with depth on its lanes (A, lane == k) is adjacent-packed: a byte column becomes a
  depth **pair**, so there is no lane-local unpack. Permute the depth (contraction) axis instead:
  `depth(db, L) = win + 2L + par` with `win = (db >> 1) * 32`, `par = db & 1` — an even tile db takes the even depth indices of
  a 32-wide window, an odd tile the odd ones. The contraction is order-free, so permuting A and B identically costs nothing in
  the GEMM; **only the other operand pays**, once, when it is staged (e.g. in SLM):
  `pack[j] = par ? ((a >> 16) | (b & 0xFFFF0000)) : ((a & 0xFFFF) | (b << 16))`. Active depth tiles then come in pairs, so
  their count is rounded up to even. Like any depth permutation it changes the f32 accumulation order (§9.3).
  Verify it offline: symbolically execute the dword expressions of both operands and check that element i of the staged
  operand carries the same depth index as lane i of the packed one, with negative controls.
  > **Case (attention kernel, offline Python check, MEASURED):** such a check over 9 × 3 head configurations caught all 5 injected negative controls. Lesson: a cheap offline model proves an index permutation before any GPU run.
- When the nibble choice depends only on the tile parity it is lane-uniform and folds into the shift amount. A producer that
  clamps u4 to `[0,15]` leaves no sign / `CHAR_MIN` handling.

### 4.8 Exact widen with a non-integer zp

When zp is not an integer the bias cannot be folded into it, but the widen alone can still replace the convert:

```c
#define U4_TO_HALF(w16, sh) (as_half((ushort)((((w16) >> (sh)) & 0xF) | 0x6400)) - (half)1024.0h)   // == (half)n
#define I8_TO_HALF(w16, sh) (as_half((ushort)((((w16) >> (sh)) & 0xFF) ^ 0x6480)) - (half)1152.0h)  // == (half)(char)b
deq = (q_half - zp) * sc;                                                       // dequant unchanged
```

`1024 + n` / `1152 + s` are exact halves and so is the subtraction, so `q_half` equals the old convert **bit for bit** (and is
+0 for 0): every output is bit-identical, which makes a bitwise dump comparison a complete check. The point is the **operand
form**: the ops run on a 16-bit word of the transform read (`w2.s0` / `w2.s1`, region `<2;1,0>:uw`), so IGC emits `bfn` /
`shr` + `xor` + `add` on packed words, while `(half)(char)((w >> 8b) & 0xFF)` became a byte deinterleave `mov`, `:b -> :w`,
`:w -> <2>:hf` (strided) and a repack `mov` per element.
The extra `- 1152` costs one `add` per element and cannot be folded: `h - (1152 + zp)` rounds zp to the 1.0 ulp at 1152.

> **Case (attention kernel, B70, MEASURED):** replacing the convert by this widen in a quantized-cache read: all 180 test rows bit-identical, and an unsigned widen put in on purpose changed exactly the 18 int8 rows that use the path. qwen3.5-9b int8 loop 7,690 → 5,842 instructions (`mov` 5,147 → 2,003), 894 → 799 us per call. Lesson: an exact rewrite is fully verified by a bitwise comparison plus one negative control.

---

## 5. Dequant identities — scale / zp outside DPAS

Dequant is affine (`x = sc * (q - zp)`), so factor it along the multiplication structure. Where each term folds depends on
which operand has which axis on its lanes (→ `01-dpas-and-tiling.md` operand role table). Two kernels computing the same
product can assign A and B differently: do not copy another kernel's algebra; re-derive it with this kernel's mapping.

For a quantized B (`B[k][n] = sc * (q[k][n] - zp)`); `bias` = the widen bias left in the operand (0 if already removed):

```
sc, zp per n (constant along K): C[m][n] = sc[n] * (sum_k A[m][k]*q[k][n]  -  zp[n] * sum_k A[m][k])
sc, zp per k (constant along N): C[m][n] = sum_k (A[m][k]*sc[k]) * q[k][n]  -  sum_k (A[m][k]*sc[k]) * zp[k]
                             or: C[m][n] = sum_k (A[m][k]*sc[k]) * (q[k][n] - zp[k])
normalizer of A (e.g. a row sum that divides C): from the unscaled A. A B scale folded into A belongs to B, never to the normalizer.
```

### 5.1 Where to fold

| Term | Fold into | Reason |
|---|---|---|
| per-n `sc[n]`, `zp[n]` | post-process C: `c = sc * (c - (zp + bias) * rowsum_A)` | per-lane scalar where lane == n, no broadcast. `rowsum_A = sum_k A[m][k]` is one f32 reduction per A row |
| per-k `sc[k]` | multiply into A: `a * sc` (half) | A has lane == k, so it is a per-lane scalar. If B carries a separate per-k scale for each block of N columns, rebuild the scaled A per block |
| per-k `zp[k]`, correction form | subtract one constant per A row: `corr = sum_k (A*sc)[k] * (zp[k] + bias)` | independent of n, once per block and row; compute it from the f16-rounded `A*sc` (§5.3) |
| per-k `zp[k]`, in-operand form | subtract in the B operand: `widen(q) - zp` | zp varies along the depth axis, the only term that needs a broadcast; with a compile-time-constant lane index it folds into the source region and no shuffle is generated |

### 5.2 Safeguards (NaN / OOB)

- Scale / zp of rows past the valid length may never have been written and can be NaN. A consumer that **assigns** a value to
  the affected result erases it; a zero weight does not (`0 * NaN = NaN`). Force **both** scale and zp to 0 for invalid rows
  (`valid ? comp : 0`): the widened byte is always finite, so the zero weight then erases the contribution.
- On the scale side: `idx < n ? scale : 0` with zp = the bias only → out-of-range rows become 0 through `scale = 0`.
- Clamp 2D block-read heights to the valid rows instead of relying on a later mask: NaN in unused rows survives a masked
  result (`NaN + -inf = NaN`).
- A scalar global OOB read on Xe2 does not return 0 (→ `02-memory-io-prefetch-barriers.md`). With dynamic shapes bound every
  read by the runtime dims, never by a dim guessed on the host.
  > **Case (attention kernel, Xe2, MEASURED):** the host guessed a dynamic input to be full 2D; the runtime input had 1 row and the loader read ~15x past it: `CL_OUT_OF_RESOURCES` or garbage → NaN. Fix: broadcast when a runtime dim is 1 and bound by the runtime dims; with static dims the bounds are literals and fold (codegen byte-identical). Lesson: a guessed dynamic dim is an OOB read waiting for a real shape.

### 5.3 f16 rounding rule for a per-k correction term (where it goes silently wrong)

The A value DPAS sees is the product `A * sc` **rounded to f16**. The widen bias (1152 / 1024) sits inside the B operand as
`q + bias`, and cancels exactly against the `bias` term of the correction only for **that same half**.
→ Rule: compute the term that undoes the bias from the half value DPAS actually saw. Where the bias is removed from the
result, keep `zp + bias` in f32 (`zp_f32 + bias`): folding a non-integer zp into f16 rounds it (§4.5).

> **Case (attention kernel, hardware not recorded, MEASURED):** a correction computed from the f32 product raised the worst-case error from 7.21e-4 to 1.68e-3 (2.3x, bias / signal ratio × half ulp). Below the 6e-3 threshold, so the tests passed and did not protect it. Lesson: a cancellation error can hide under the test tolerance; record the error value.

---

## 6. In-place VNNI-stride dequant of an int8 B operand

The DPAS B operand is VNNI-2 (`half2` pairs contiguous along the depth axis). Reading int8 B with `transform_8b_32r16x1c`
gives lane == n, with each uint holding 4 consecutive depth rows as bytes. Extract the bytes from this uint with shift+mask and
widen with `0x6480 ^` → `deq4 = wide4 - zpb4` → `as_int(deq4.lo)`, `as_int(deq4.hi)` are already dwords in VNNI order
(depth pairs (2i, 2i+1)):

```c
const half4 wide4 = (half4)(as_half((ushort)(0x6480 ^ ((w >>  0) & 0xFFu))), ..., as_half((ushort)(0x6480 ^ ((w >> 24) & 0xFFu))));
const half4 deq4 = wide4 - zpb4[u];
vb[cd][u*2+0] = as_int(deq4.lo);  vb[cd][u*2+1] = as_int(deq4.hi);
```

- With the scale folded into A (§5.1), B dequant is only widen + zp subtraction.
- Microbenchmark (static ISA, B580): the VNNI B-operand pack is the IGC floor — reinterpreting the whole `as_int2(deq4)` and
  splitting into `as_int(.lo)` / `as_int(.hi)` are identical (97 inst / 35 `:uw`); it cannot be reduced through source form.
- A scale / zp broadcast from a compile-time-constant lane folds into the source region of the consuming op (0 `mov`s), so
  "sharing the scale" is not a lever. A `sub_group_broadcast` from a **runtime** lane is an indirect `mov`.
- Per-row scale / zp read inside the depth loop is lane-uniform, so it becomes a SIMD-1 load, 128~256 per outer iteration →
  always hoist.
  > **Case (attention kernel, static ISA, hardware not recorded, MEASURED):** in a kernel that read scale / zp inside the loop, those loads dominated the load count: `d16u32` 272 vs data `d8u32` 128. Lesson: hoist lane-uniform per-row loads out of the depth loop.

> **Case (attention kernel, B580, MEASURED):** the value-side widen gained more than the key-side one: 5,406,562 → 5,085,625 ns (−5.9%) vs 5,620,520 → 5,406,562 ns (−3.8%), because the value operand is dequantized for 8 depth blocks per outer key tile. Lesson: the widen pays most on the operand that is dequantized most often.

> **Case (attention kernel, B580 static ISA, MEASURED):** after both widen changes (head size 128) the second GEMM was 46% of the loop body (1027 / 2247 instructions); the remaining `mov`s were 64 VNNI `.16` reassemblies of the scaled A operand, the widen `shr` / `xor`, and the VNNI B pack. Lesson: once the dequant is cheap, the remaining `mov`s are operand packing.

---

## 8. bf16

| | f16 | bf16 |
|---|---|---|
| Storage | `half` | `ushort` bits (the intel_gpu jitter maps bf16 → `ushort`) |
| DPAS | `intel_sub_group_f16_f16_matrix_mad_k16` | `..._bf16_bf16_matrix_mad_k16` (same packing: `short8` A, `int8` B, `float8` acc) |
| f32 → 16-bit store | `convert_half8` | `_convert_bfloat168_as_ushort8` |
| 16-bit → f32 load | `convert_float*` | `_convert_as_bfloat16*_float*(as_ushort*)` |
| int8 dequant | `0x6480` trick + zp+1152 | **float dequant → bf16 encode**, no bias folding |
| scale / zp tensors | f16 | may still be f16: take their dtype from their own layout (§8.1) |

- bf16 has no trick: the only ulp=1 range is `[128,256)` (7-bit mantissa → 128 slots), so the 256 signed byte values do not
  fit in one binade. Reading the same bits as bf16 gives ~2^74, not 1152.
  A hybrid (f16 widen → float → bf16 encode) was rejected: it cannot fill the DPAS operand with those bits, and it adds converts.
- **Use `as_char((uchar)b)`** to read a stored byte as signed: it states the bit reinterpretation. A plain cast `(char)(uchar)b`
  (= `convert_char`) is not saturating (OpenCL leaves out-of-range integer conversion to the C99 rules, and the compiler truncates),
  but `convert_char_sat` (the i8 `TO_*_TYPE_SAT` jitter macro) **saturates 128–255 to 127** (silent wrong answer).
- Scalar bf16 load: **no numeric `ushort→half` conversion**; copy the bits with `as_ushort(x)`.
- A compile-time bf16 branch must leave the f16 preprocessed output byte-identical; check it.
- A host `supported()` gate that lets bf16 through is not arithmetic support: a kernel can still treat the 16-bit payload as
  f16. Audit every load / convert / store of the payload.

### 8.1 Runtime scale dtype

A runtime scale tensor can be bf16 (or another dtype than the data). Take its type from its own layout, never hardcode it:
scale type = half, float or ushort (bf16); to float: bf16 uses `as_float(((uint)(x)) << 16)`, the rest `convert_float`.
Reject unsupported dtypes on the host.

> **Case (attention kernel, B70, MEASURED):** a scale type hardcoded to `half` read bf16 scale bits as half: error 3.5546 (f16 scale 0.0003, bf16 constant scale 0.0021). Negative control (fix reverted): 4 of the 8 new bf16 tests FAIL; with the fix 8 / 8 PASS. The same pattern was found in two other kernels, one reading an f16 scale as int32 on a path where the scale is a model constant in practice. Lesson: every runtime scalar input needs its own dtype.

---

## 9. Accuracy verification methodology

### 9.1 Test data hides errors

| Pitfall | Symptom | Countermeasure |
|---|---|---|
| Small-variance data (N(0, 0.1)) and one seed for several inputs | near-zero logits make a softmax nearly uniform: a misread of the inputs that only shape the logits barely moves the output | add a copy of the case that makes the sensitive path sharp (e.g. logits scaled up by a constant); never the same seed for different inputs |
| power-of-two LCG period (`InputGenerateData(-1,2,32,seed)`: range × resolution = 64 = the row length) | **every row identical**, identical logits, a softmax ignores the scale → PASS even with buggy code | use a resolution that is not a divisor of the row length (31, 37, 1000); **replay the LCG in ~10 lines of Python** to confirm the spread / bug effect before handing a test over |
| an input whose effect is below the tolerance at the test's data scale | the test passes with the feature removed (vacuous) | size the input to what it competes with; negative control (feature removed → FAIL) |
| 6e-3 threshold | does not catch the 2.3x bias-cancellation error | record the error value and compare with previous values (§5.3) |
| reference built from the **dequantized** values | the quantization error cancels, so the u4 error is 2.5e-5..5.3e-4, the same band as i8 | do not loosen the threshold |
| quantized rows with a relaxed tolerance (25e-3, u4 75e-3 instead of 2e-3) | a wrong change unrelated to quantization PASSes there | test such changes on unquantized rows, with a negative control |

> **Case (attention kernel, hardware not recorded, MEASURED):** N(0, 0.1) data with Q = K = V from one seed gave logits ≈ 0.08; reading Q / K completely wrong changed the output by only 0.003 (f16 tolerance 0.002) while a V misread showed ~0.1. A copy with the logits scaled ×128 showed a query-only stride error as 0.068 vs 0.003. Lesson: add a sharp-data copy of the case so that a misread of every input shows.

> **Case (attention kernel, hardware not recorded, MEASURED):** logit spread 0.00 (resolution 32) vs 13.9 (31) vs 17.1 (1000); a scale misread showed error 0.85 with spread data and 0.000 with the degenerate data. Lesson: replay the generator before trusting a PASS.

> **Case (attention kernel, hardware not recorded, MEASURED):** a deliberately removed term of a masking condition PASSed on the quantized-cache rows and FAILed on unquantized rows. Lesson: quantization tolerances hide non-quantization bugs.

### 9.2 Layer-0 identical-input oracle

In a chained network, **only the ops of the first layer** see identical inputs under the two configurations. Later layers
receive already-perturbed inputs and measure `kernel error + propagation`.
- Compare layer 0 elementwise against the output dtype's rounding granularity: for f16 the unit roundoff is 2^-11 ≈ 4.9e-4
  relative (one ULP is 2^-10 ≈ 9.8e-4 at 1.0). An aggregate (relative L2, mean) at that level only shows that the typical
  difference is rounding-sized: swapping two values 8 ULP apart (1.0 and 1.0078125) in a 512-element f16 vector gives a
  relative L2 of 4.9e-4. To exclude an indexing or coverage defect, check the maximum per-element difference, in ULP,
  against the identical-input reference.
- Self-consistency check: outputs that provably depend only on identical data must be bit-identical under both
  configurations (proof that the dumps are comparable).
- End-to-end similarity (WWB) moves by ±0.05 on last-bit changes → **do not use it as a kernel regression gate**; use a
  per-op exact reference (gtest).

> **Case (attention kernel, B70, MEASURED):** minicpm4-0.5b (24 attention layers, f16 output), relative L2 per (token, head) vs the reference kernel at layer 0: one tiling mean 1e-6 / max 5.07e-4, the default tiling 2.5e-5 / 6.82e-4 — max ≈ 1.0~1.4 × 2^-11 (the f16 unit roundoff), mean ≈ 0.05 × 2^-11 or less: rounding-sized on aggregate, which alone does not exclude a defect confined to a few elements (the per-element check above does). Then `3e-5 (L0) → 7e-3 (L1) → 5e-2 (L2) → 0.08 plateau` (1600x amplification), reached by the correct and the buggy configurations alike. Tokens of the first tile depend only on themselves: their 24-layer mean was 0.0000. Lesson: the WWB −0.070 of this model was not evidence of a kernel bug.

**Iterative models (e.g. diffusion):** the final output is the wrong oracle; any rounding change is amplified over the
iterations. Use one step (one denoiser call) with identical fixed inputs against the CPU plugin in f32 and compare relative
L2. Check the reference arm on the same oracle.

> **Case (attention kernel, B70, MEASURED):** stable-diffusion-3.5 images (20 denoising steps) from the reference kernel, an older and a newer tiling of the kernel under test were 17-20 dB PSNR apart in every pair, reference vs older included. One transformer call vs CPU f32, relative L2 at t = 500: 3.91e-2 reference, 3.88e-2 older, 3.93e-2 newer; the f16 GPU arms differ from each other by 1.9e-2, the GPU in f32 from the CPU by 2.4e-2. At t = 1000 every f16 GPU arm, reference included, was bit-identical to the others and far from f32 (relative 1.0). Lesson: that was an f16 issue outside the kernel under test.

### 9.3 Toggle classification: bit-preserving vs order-changing

| Class | Typical changes | Meaning of "no change" |
|---|---|---|
| bit-preserving | the same values loaded by another path (2D block read vs scalar load), prefetch on / off, the GRF mode (128 / 256), skipping or adding work that contributes exactly 0 (e.g. extra depth tiles that add exactly +0.0 in f32) | the null result a correct kernel predicts. **Not evidence** |
| order-changing | tile size or workgroup split along the reduction axis (accumulation order), a permuted depth axis, splitting a reduction loop at a data-source boundary | even if it moves the metric on a sensitive model, it is just **a re-roll of the dice** |

The examples were classified for an attention kernel; re-check the class for your kernel. "Only the tiling knobs move the
score" is not the signature of a defect but the signature of a correct kernel. Classify a toggle first, before believing it.

### 9.4 Attribution

- Do not attribute a failure from a one-sided control: the A/B must differ in exactly one thing. Before blaming a kernel, run
  the case on another implementation; if it is also wrong, suspect the producer of the kernel's input first.
  > **Case (attention kernel, hardware not recorded, MEASURED):** wrong results at head size 512 with a quantized cache were blamed on the kernel's 8-bit 2D read; the cause was the producer: the optimized quantization kernel rejected row lengths > 256, and its fallback could not append to the cache. Lesson: a run on another implementation would have shown it at once.
- Pair a prediction for a new guard / gate with **a negative control on the old code**.
  > **Case (attention kernel, hardware not recorded, MEASURED):** contrary to the prediction, every 16-byte padding case passed on the old gate; old and new were only distinguishable after sharp data was added (§9.1). Lesson: a prediction is only tested when the old code can fail.
- Confirm which kernel actually ran with cliloader / `get_kernels_dump_info()`: when a gate rejects, execution silently falls
  through to another implementation that is already correct → green ≠ proof.
- Set-equality argument: for a producer-side format switch with a matching consumer, the FAIL→PASS set between a run with only
  the producer switched and a run with the consumer also switched must match the gate's allowed set exactly.
- Check offset / nibble agreement offline before GPU runs: a Python model in which the producer, the test fill and every
  consumer path (2D read and scalar gather) agree, auxiliary (scale / zp) reads never leave their region, and a block read is
  set- and element-equivalent to the scalar gather it replaces (compile-time-constant indices confirmed). Each check with
  negative controls.

---

## 10. Numerics pitfall table (summary)

| # | Pitfall | Symptom | Prevention | Basis |
|---|---|---|---|---|
| 1 | `x - max` on an all-`-inf` row | NaN propagates through the row | `ok = isfinite(max)` guard, exp result 0 | §0.1 |
| 2 | NaN in never-written memory or its scale / zp | not erased by `+ -inf` or a zero weight | clamp the read height, force scale = zp = 0, assign instead of add | §0.1, §5.2 |
| 3 | folding +1152 into a non-integer zp | zp rounded to an integer | keep the bias as its own step or remove it in float | §4.5, §4.8 |
| 4 | correction term from the f32 product | error 2.3x, tests still pass | use the f16-rounded `A*sc` | §5.3 |
| 5 | `convert_char_sat((uchar)b)` (a `_SAT` conversion macro on a stored byte) | 128-255 → 127 saturate | `as_char((uchar)b)` | §8 |
| 6 | B scale folded into A leaking into a normalizer of A | output scale error | the normalizer sums the unscaled A | §5 |
| 7 | runtime scale dtype hardcoded | bf16 scale misread (3.55) | dtype from the layout, bf16 via `<< 16` | §8.1 |
| 8 | bf16 accepted by the host gate | 16-bit payload treated as f16 | audit load / convert / store per dtype | §8 |
| 9 | quantizer range 0 (`max == min`) | division by 0 / inf scale | guard the range (e.g. a small constant such as 0.004), round to nearest even, clamp | — |
| 10 | test data | hides errors | sharp copy case, LCG replay, negative control | §9.1 |
| 11 | switching the accumulator | switching to an f16 acc grows the error with length | keep the f32 acc (no experiment changing it — **ASSUMED**) | §0 |
| 12 | judging by an end-to-end metric | misdiagnosis from chaotic amplification | layer 0 + ULP | §9.2 |
| 13 | quantized-row tolerance (25e-3 / u4 75e-3) | an unrelated bug PASSes | unquantized rows + negative control | §9.1 |
| 14 | `ok ? exp2(..) : 0` per block | IGC goto/join per block, no interleave | exp2 then `select()` (bit-identical) | §0.1 |
| 15 | dynamic dim guessed on the host | OOB read: `CL_OUT_OF_RESOURCES` or NaN | bound reads by the runtime dims | §5.2 |
| 16 | never-written e4m3 bytes (page tail) left in a DPAS operand | NaN row in the output despite a zero weight | clear the bytes in the operand before the DPAS, branch-free | chapter 10 §10.3, §10.6 |
| 17 | test emulation rounds f32 → e4m3 once | kernel and reference differ by one rounding; the tolerance gets loosened and hides layout bugs | emulate f32 → f16 → e4m3, the kernel's scale formula and order | chapter 10 §10.8 |
| 18 | per-tensor or static e4m3 scales "to save work" | larger error per quantized source than per-row scales | per-row multiplier from the exact row max | chapter 10 §10.4 |
