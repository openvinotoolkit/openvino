---
name: ocl-quant-numerics
description: Playbook for numerics of Intel Xe2/Xe-HPG OpenCL DPAS kernels in OpenVINO intel_gpu - f32 accumulation and precision-conversion rules, -inf/NaN guards, int8/u8/u4 to f16 widening with the 0x6480/0x6400 bit trick, exact widen with a non-integer zero point, folding scale/zero point outside DPAS, VNNI-stride dequant, bf16 and runtime scale dtypes, accuracy verification (test data that hides errors, layer-0 oracle, bit-preserving vs order-changing toggles, attribution). Use for dequantization, int8/u4/bf16 data, NaN/Inf, tolerance questions, accuracy regressions.
---

# Xe OpenCL kernel numerics playbook: dequantization, precision, accuracy verification

Source of every rule and number: `src/plugins/intel_gpu/docs/ocl_perf_guide/03-numerics-quantization.md` ("ch03").
DPAS operand roles: `01-dpas-and-tiling.md`; block reads / OOB: `02-memory-io-prefetch-barriers.md`; ISA: `04-spill-isa-profiling.md`; methodology: `05-methodology-and-pitfalls.md`.

## 0. Working rules
- Numerical correctness before performance. Always consider NaN / Inf, accumulator type, precision conversion, dynamic shape.
- No performance claim without a measurement; give hardware, clock, repetitions and metric, and mark MEASURED vs ASSUMED. Static ISA counts (instructions, `mov`s) are not time.
- Get approval before long or heavy runs on shared hardware; propose each run as an exact command block with predicted values (ch05 §5.1).
- One change per A/B. Select the device explicitly on multi-GPU machines.

## 1. Classify before you start
1. Is the change **bit-preserving** or **order-changing** (ch03 §9.3)? Decide what "no change" and "moved metric" will mean before running.
2. Which operand has which axis on its lanes (ch01 operand table)? Re-derive the dequant algebra for this kernel's mapping; never copy another kernel's (ch03 §5).
3. Is the zero point (zp) an integer? Check its dtype and how the producer computes it before folding any bias into it (ch03 §4.5).
4. Data dtype: i8 / u8 / u4 / bf16. bf16 has no widen trick (ch03 §8).

## 2. Precision, accumulator, -inf / NaN (ch03 §0, §0.1)
- Accumulate in f32: DPAS acc is `float8`; max / sum / correction-term row sums are f32. Only DPAS operands are f16 / bf16. (f16-accumulator error growth is ASSUMED; do not switch.)
- An f16-rounded operand normalized by a sum of the unrounded f32 values differs by one rounding (~5e-4 relative). Values in [0, 1] cannot overflow f16.
- Operation order is part of the result: one fma `x*s - m*s` and `(x - m)*s` round differently; so do another summation order and a partial product accumulated separately. Reproduce a reference's order exactly to be bit-close; otherwise treat the change as order-changing.
- Preserve type promotion expression by expression: `(max == min) ? 0.004 : (max - min)` on half operands subtracts in half; `fabs(max * 0.1f)` is float.
- `-inf - (-inf) = NaN`: guard with `ok = isfinite(max)` and use 0 as the result when `!ok`.
- A sum that can be 0 needs `inv = (l > 0) ? recip(l) : 0`; check whether the reference gives 0 or NaN for such a row.
- `exp2(-inf) = 0` for the full-precision built-in; `native_*` extreme values are implementation-defined (`native_exp2(-inf) = 0` on Xe2 is ASSUMED).
- `fmax(x, NaN) = x`: a max reduction hides NaN, the sum turns NaN later than the cause.
- Never-written memory (padding, unused rows, their scale / zp) may hold NaN: `NaN + -inf = NaN`, `0 * NaN = NaN`. Assign, clamp the read, or force scale = zp = 0 at load.
- Branchless guard: IGC turned `ok ? native_exp2(x) : 0` into a goto/join per block. Compute, then select (bit-identical):
  ```c
  float8 e = native_exp2(x);
  e = select((float8)0.0f, e, (int8)(ok ? -1 : 0));
  ```

## 3. int8 / u8 / u4 -> f16 widen (ch03 §4)
- Xe2 has no byte->half convert: `convert_half16(as_char16(x))` is ~3 `mov`s per element. Use one XOR plus a later half subtraction.
- Signed int8: `as_half((ushort)(0x6480 ^ (b & 0xFF))) == (float)s + 1152`. `0x6400` = 1024 with ulp 1 in [1024, 2048); `0x6480` = 1152; `u ^ 0x80 = s + 128`. Result is a normal f16. Exact for all 256 values; IGC emits `xor(:w, 0x6480)` + `add(:hf, -1152)` (same as oneDNN gemmstone `planInt8ToHF`).
- u8: `0x6400 | u` = 1024 + u. u4: `as_half(0x6400 | n) == 1024 + n`.
- Extract bytes with shift + mask `(w >> (8*bb)) & 0xFF`; `as_char4(w)[bb]` produces a `:b` deinterleave.
- Build VNNI dwords directly (pairs (2i, 2i+1) match the byte order):
  ```c
  dst[j*2+0] = as_int(((w & 0xFF) | ((w & 0xFF00) << 8)) ^ 0x64806480u);
  dst[j*2+1] = as_int((((w >> 16) & 0xFF) | ((w >> 8) & 0x00FF0000)) ^ 0x64806480u);
  ```
- **Fold the bias into zp** (`zpb = zp + 1152.0h`, then `(wide - zpb) * scale`): pays off only when no separate bias-subtract add remains. Exact **only for an integer zp** (one rounding, at the scale multiply). A non-integer zp is rounded (`np.float16(7.3+1152)-1152 == 7.0`): use the exact widen (ch03 §4.8) or remove the bias in float (ch03 §5.3).
- A bias added by the widen and removed by a correction term must pair up (same value, same rounding), or the result is silently wrong below a 6e-3 test threshold.

### 3.1 u4 nibbles (ch03 §4.6)
- **Adjacent packing** (byte b = depth elements 2b, 2b+1) matches VNNI pairs: `as_int(((p & 0xFu) | ((p & 0xF0u) << 12)) | 0x64006400u)`.
- Packing is a producer constraint: both nibbles of a byte must come from one workgroup (byte writes race). Choose the packing with the producer's work split.
- **Split packing** for an operand with N on lanes (`transform_8b_32r16x1c`: lane == byte column): byte b = column b and column b + P (P = N / 2), so lane c gets the same column for both nibbles. Select with a lane-uniform condition, e.g. `cd < READS ? (x & 0xF) : (x >> 4)`.
- Per-element non-integer zp: plain widen, no bias fold.
- **Permuted depth axis** when the lane == k operand (A) is adjacent-packed: `depth(db, L) = win + 2L + par`, `win = (db >> 1) * 32`, `par = db & 1`. Apply the same permutation to the other operand once, at staging: `pack[j] = par ? ((a >> 16) | (b & 0xFFFF0000)) : ((a & 0xFFFF) | (b << 16))`. Round active depth tiles up to even. Order-changing (ch03 §9.3).
- Verify such a permutation offline: symbolically execute both operands' dword expressions, check element i of the staged operand has the depth index of lane i of the packed one, with negative controls.
- A nibble choice that depends only on tile parity is lane-uniform and folds into the shift amount. A producer that clamps u4 to [0, 15] needs no sign handling.

### 3.2 Exact widen with a non-integer zp (ch03 §4.8)
```c
#define U4_TO_HALF(w16, sh) (as_half((ushort)((((w16) >> (sh)) & 0xF) | 0x6400)) - (half)1024.0h)   // == (half)n
#define I8_TO_HALF(w16, sh) (as_half((ushort)((((w16) >> (sh)) & 0xFF) ^ 0x6480)) - (half)1152.0h)  // == (half)(char)b
deq = (q_half - zp) * sc;
```
- Bit-identical to the old convert (+0 for 0), so a bitwise dump comparison is a complete check. Apply it to a 16-bit word of the transform read (`<2;1,0>:uw`): IGC emits `bfn`/`shr` + `xor` + `add` instead of a byte deinterleave, `:b -> :w`, strided `:hf` convert and a repack per element.
- The extra `- 1152` (one `add`) cannot be folded: `h - (1152 + zp)` rounds zp to 1.0.

> **Case (attention kernel, B70, MEASURED):** replacing the convert by this widen in a quantized-cache read: all 180 test rows bit-identical, and an unsigned widen put in on purpose changed exactly the 18 int8 rows that use the path. qwen3.5-9b int8 loop 7,690 → 5,842 instructions (`mov` 5,147 → 2,003), 894 → 799 us per call. Lesson: an exact rewrite is fully verified by a bitwise comparison plus one negative control.

## 4. Dequant identities: scale / zp outside DPAS (ch03 §5)
Dequant is affine (`x = sc * (q - zp)`). For a quantized B, `bias` = widen bias left in the operand (0 if removed):
```
sc, zp per n: C[m][n] = sc[n] * (sum_k A[m][k]*q[k][n]  -  zp[n] * sum_k A[m][k])
sc, zp per k: C[m][n] = sum_k (A[m][k]*sc[k]) * q[k][n]  -  sum_k (A[m][k]*sc[k]) * zp[k]
          or: C[m][n] = sum_k (A[m][k]*sc[k]) * (q[k][n] - zp[k])
normalizer of A: from the unscaled A. A B scale folded into A never enters the normalizer.
```

| Term | Fold into | Why |
|---|---|---|
| per-n `sc[n]`, `zp[n]` | C post-process: `c = sc * (c - (zp + bias) * rowsum_A)` | per-lane scalar where lane == n; `rowsum_A` is one f32 reduction per A row |
| per-k `sc[k]` | A: `a * sc` (half) | A has lane == k; rebuild scaled A per block if B has a per-k scale per block of N columns |
| per-k `zp[k]`, correction form | one constant per A row: `corr = sum_k (A*sc)[k] * (zp[k] + bias)` | independent of n; compute from the f16-rounded `A*sc` |
| per-k `zp[k]`, in-operand form | B operand: `widen(q) - zp` | only term needing a broadcast; a compile-time-constant lane folds into the source region |

- **f16 rounding rule (ch03 §5.3):** compute the bias-undoing term from the f16-rounded `A * sc` that DPAS saw. Where the bias is removed from the result, keep `zp + bias` in f32.

> **Case (attention kernel, hardware not recorded, MEASURED):** a correction computed from the f32 product raised the worst-case error from 7.21e-4 to 1.68e-3 (2.3x, bias / signal ratio × half ulp). Below the 6e-3 threshold, so the tests passed and did not protect it. Lesson: a cancellation error can hide under the test tolerance; record the error value.

- **Safeguards (ch03 §5.2):** force **both** scale and zp to 0 for invalid rows (`valid ? comp : 0`); or `idx < n ? scale : 0` with zp = the bias only. Clamp 2D block-read heights to valid rows instead of relying on a later mask. A scalar global OOB read on Xe2 does not return 0; with dynamic shapes bound every read by the runtime dims (broadcast when a runtime dim is 1), never by a dim guessed on the host.

## 5. In-place VNNI-stride dequant of an int8 B (ch03 §6)
- `transform_8b_32r16x1c` gives lane == n, each uint = 4 consecutive depth rows. Shift + mask, `0x6480 ^`, `deq4 = wide4 - zpb4`, then `as_int(deq4.lo)` / `as_int(deq4.hi)` are VNNI dwords.
- With the scale folded into A, B dequant is widen + zp subtraction only.
- The VNNI B pack is an IGC floor: no source form reduces it.
- A broadcast from a compile-time-constant lane folds into the source region (0 `mov`s); a `sub_group_broadcast` from a runtime lane is an indirect `mov`.
- Hoist lane-uniform per-row scale / zp out of the depth loop (otherwise SIMD-1 loads, 128-256 per outer iteration).
- The widen pays most on the operand dequantized most often; once dequant is cheap, the remaining `mov`s are operand packing.

## 6. bf16 (ch03 §8)
| | f16 | bf16 |
|---|---|---|
| Storage | `half` | `ushort` bits |
| DPAS | `intel_sub_group_f16_f16_matrix_mad_k16` | `intel_sub_group_bf16_bf16_matrix_mad_k16` (same packing) |
| f32 -> 16-bit | `convert_half8` | `_convert_bfloat168_as_ushort8` |
| 16-bit -> f32 | `convert_float*` | `_convert_as_bfloat16*_float*(as_ushort*)` |
| int8 dequant | `0x6480` trick + zp + 1152 | float dequant -> bf16 encode, no bias fold |
| scale / zp | f16 | may still be f16: dtype from their own layout |

- No widen trick: the bf16 ulp = 1 range is only [128, 256).
- Use `as_char((uchar)b)`; `(char)(uchar)b` is `convert_char` and saturates 128-255 to 127.
- Scalar bf16 load: copy bits with `as_ushort(x)`, no numeric conversion.
- A compile-time bf16 branch must leave the f16 preprocessed output byte-identical.
- A host `supported()` that admits bf16 is not arithmetic support: audit every load / convert / store of the payload.
- **Runtime scale dtype (ch03 §8.1):** take it from the scale's own layout (half, float or bf16 `ushort`); bf16 -> float is `as_float(((uint)x) << 16)`. Reject unsupported dtypes on the host.

## 7. Accuracy verification (ch03 §9)
### 7.1 Test data that hides errors (ch03 §9.1)
| Pitfall | Countermeasure |
|---|---|
| Small-variance data (N(0, 0.1)), one seed for several inputs: misreads of inputs that only shape a squashed intermediate barely move the output | add a sharp-data copy of the case (e.g. intermediate scaled up by a constant); never one seed for different inputs |
| Power-of-two LCG period (`InputGenerateData(-1, 2, 32, seed)`: range × resolution = 64 = row length) makes every row identical, so a PASS survives buggy code | resolution that does not divide the row length (31, 37, 1000); replay the LCG in ~10 lines of Python before handing a test over |
| Input effect below tolerance at the test's data scale (vacuous test) | size the input to what it competes with; negative control (feature removed -> FAIL) |
| 6e-3 threshold misses a 2.3x cancellation error | record the error value and compare with previous values |
| Reference built from dequantized values (u4 error 2.5e-5..5.3e-4, same band as i8) | do not loosen the threshold |
| Quantized rows with relaxed tolerance (25e-3, u4 75e-3 vs 2e-3) PASS unrelated bugs | test such changes on unquantized rows, with a negative control |

> **Case (attention kernel, hardware not recorded, MEASURED):** N(0, 0.1) data with Q = K = V from one seed gave logits ≈ 0.08; reading Q / K completely wrong changed the output by only 0.003 (f16 tolerance 0.002) while a V misread showed ~0.1. A copy with the logits scaled ×128 showed a query-only stride error as 0.068 vs 0.003. Lesson: add a sharp-data copy of the case so that a misread of every input shows.

### 7.2 Layer-0 identical-input oracle (ch03 §9.2)
- In a chained network only the first layer sees identical inputs; later layers measure kernel error + propagation.
- Compare layer 0 against the output dtype's granularity (f16: ~4.9e-4 relative = 1 ULP).
- Self-check: outputs that depend only on identical data must be bit-identical under both configurations.
- End-to-end similarity (WWB) moves ±0.05 on last-bit changes: never a kernel regression gate; use a per-op exact reference (gtest).
- Iterative models (diffusion): compare one step with identical fixed inputs against the CPU plugin in f32 (relative L2); check the reference arm on the same oracle.

### 7.3 Toggle classification (ch03 §9.3)
| Class | Typical changes | "No change" means |
|---|---|---|
| bit-preserving | same values via another load path, prefetch on / off, GRF mode, skipping or adding work that contributes exactly 0 | the null result a correct kernel predicts: **not evidence** |
| order-changing | tile size / workgroup split along the reduction axis, permuted depth axis, splitting a reduction loop at a data-source boundary | a moved metric is a re-roll of the dice |

Re-check the class for your kernel. "Only the tiling knobs move the score" is the signature of a correct kernel.

### 7.4 Attribution (ch03 §9.4)
- Never attribute from a one-sided control; the A/B differs in one thing. Run the case on another implementation first; if also wrong, suspect the producer of the input.
- Pair a prediction for a new guard / gate with a negative control on the old code.
- Confirm which kernel ran (cliloader / `get_kernels_dump_info()`): a rejecting gate falls through silently to a correct implementation; green is not proof.
- Set equality: for a producer-side format switch with a matching consumer, the FAIL->PASS set must equal the gate's allowed set.
- Check offsets / nibbles offline first: a Python model where producer, test fill and every consumer path agree, auxiliary (scale / zp) reads stay in their region, and a block read is set- and element-equivalent to the gather it replaces; each check with negative controls.

> **Case (attention kernel, hardware not recorded, MEASURED):** wrong results at head size 512 with a quantized cache were blamed on the kernel's 8-bit 2D read; the cause was the producer: the optimized quantization kernel rejected row lengths > 256, and its fallback could not append to the cache. Lesson: a run on another implementation would have shown it at once.

## 8. Pitfalls in one line each (full table: ch03 §10)
all-`-inf` row -> NaN (guard `isfinite`) / NaN in unwritten memory or its scale / zp survives `+ -inf` and `0 *` / +1152 folded into a non-integer zp / correction from the f32 product / `(char)(uchar)b` saturates / B scale leaking into A's normalizer / hardcoded runtime scale dtype / bf16 admitted by the host gate but treated as f16 / quantizer range 0 (`max == min`: guard, round to nearest even, clamp) / degenerate test data / f16 accumulator / judging by an end-to-end metric / quantized-row tolerance hiding bugs / per-block ternary instead of `select()` / dynamic dim guessed on the host -> OOB read.
