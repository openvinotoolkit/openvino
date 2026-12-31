# 10. FP8 (e4m3) kernels on Xe3p

Scope: what changes when a kernel stores or computes in e4m3 on Xe3p: the device gate and the toolchain, the built-ins and
their operand layouts, the format and its traps, choosing scales, the cost of conversions, when e4m3 DPAS pays, and how
to verify such a kernel. The material comes from an fp8 KV-cache attention family: a prefill kernel on e4m3 DPAS, a decode
kernel on f16 DPAS with widened operands, and the cache writer (`docs/sdpa_ocl.md`, "FP8 KV cache"). e5m2 was not used and
is not covered.

Evidence: Xe3p measurements are not published (README conventions). Xe3p cases give the direction of a result and the
lesson, without numbers. Compile results name the compiler (NEO 26.46 with IGC 2.43 unless a row says otherwise); the
format semantics in §10.3 were checked on the device.

Related chapters: DPAS layouts in general → chapter 01, 8-bit 2D reads and OOB → chapter 02, numerics rules → chapter 03,
register allocation and ISA reading → chapter 04 (§4.4.2), injection A/B → chapter 07 (§7.1), inline vISA → chapter 08.

---

## 10.1 Device gate and toolchain

| Fact | Consequence |
|---|---|
| Native e4m3 DPAS and conversions belong to specific IPs. OpenVINO enables its fp8 KV cache only on gfx 35.11 (`paged_attention::fp8_kv_cache_supported()`) | Gate every fp8 kernel in host code by IP version, not by `gpu_arch`: another Xe3p IP (35.10) also builds the code |
| The documented SPIR-V names (§10.2) fail to build where the compiler disables the float8 extension (Xe2 `bmg`, Xe3 `ptl-h`: "uses extension 'SPV_EXT_float8' which were disabled") and build on the Xe3p targets | A build failure is a useful guard; a successful build is not proof of support. Keep the host gate |
| IGC-internal names are not an API. The `__builtin_IB_*` e4m3 conversions were renamed between IGC 2.41 and 2.43; the old names still printed "Build succeeded", stayed unresolved calls in `*_codegen.ll` and became plain byte moves. A hand-declared prototype of the BiF `intel_sub_group_e4m3_e4m3_matrix_mad_k32` also compiled for `ptl-h` and `bmg` (on `bmg` encoded as a bf8 DPAS) | Use only the SPIR-V names. After a compiler change, check the ISA for `:hf8` operands (`dpas.8x8 ... :hf8 :hf8`, `mov ... :hf8`) and that no `call @__builtin_IB_` is left in `*_codegen.ll` |
| An fp8 kernel that runs on a device without native support can produce wrong results without any error | Never run one there; the unit tests must skip on such devices |

Offline check without the device: `ocloc compile -file k.cl -device 35.11.0` with `IGC_ShaderDumpEnable=1` and
`IGC_DumpToCustomDir=<dir>`, then read the `.asm` (chapter 04 §4.3.3).

## 10.2 Built-ins and operand layouts

Hand-declared `overloadable` prototypes, as the product kernels use them (declare the vector widths you need):

```c
char8  __attribute__((overloadable)) __builtin_spirv_ConvertFP16ToE4M3EXT(half8);       // f16 -> e4m3, RNE, overflow -> NaN
char   __attribute__((overloadable)) __builtin_spirv_ClampConvertFP16ToE4M3INTEL(half); // f16 -> e4m3, saturates to +-448
half8  __attribute__((overloadable)) __builtin_spirv_ConvertE4M3ToFP16EXT(char8);       // e4m3 -> f16, exact
float8 __attribute__((overloadable)) __spirv_SubgroupMatrixMultiplyAccumulateINTEL(int k, short8 a, int8 b, float8 c, int operands);

#define MatrixAPackedFloat8E4M3INTEL 0x4000
#define MatrixBPackedFloat8E4M3INTEL 0x8000
// C += A * B over a depth of 32 e4m3 values
c = __spirv_SubgroupMatrixMultiplyAccumulateINTEL(32, a, b, c, MatrixAPackedFloat8E4M3INTEL | MatrixBPackedFloat8E4M3INTEL);
```

- The conversions go only between e4m3 and f16 (or bf16). f32 data goes through f16: two roundings, which a test emulation
  must reproduce (§10.8).
- Accumulate in f32 (`floatN`).

Operand layout (SG16; compare the f16 `k16` layout in chapter 01 §1.2):

| Operand | Type | Lane | Components / dwords |
|---|---|---|---|
| A | `shortN`, N = M rows (1, 2, 4, 8) | lane l = depth `2l, 2l+1` (low byte = `2l`) | component i = row i |
| B | `int8` | lane = column | dword u = depth `4u .. 4u+3` (VNNI-4, low byte first) |
| C | `floatN` | lane = column | component i = row i |

Reading the operands:

- A from row-major 8-bit rows (`[row][depth]`): a plain 8-bit 2D read of 32-byte rows gives lane l the bytes `2l, 2l+1` of
  every row, which is the A layout as read.
- B from token-major 8-bit rows (`[token][depth]`) with tokens as the columns: the 32-bit transposed 2D read of the rows viewed
  as dwords (chapter 02 §4.2) gives lane = token and 8 dwords of 32 depth bytes, which is the B layout as read.
- B whose depth is the token axis (V in an S*V product): the 8-bit VNNI transform read exists only 32 rows high (chapter 02
  §4.1), and on 16-token pages half of each message falls outside the surface, which is not free on Xe3p (chapter 02 §11).
  Let the producer write the operand layout instead: element `(t, j)` at `(j / 16) * 256 + (t / 4) * 64 + (j % 16) * 4 + t % 4`
  in a page, so one 1D block read of a 16-column block gives lane = column and dword u = tokens `4u .. 4u+3`.
- Depth 32 against 16-token pages: one DPAS over keys spans two pages.

## 10.3 The format and its traps

- e4m3 (OCP FP8 E4M3): 1 sign, 4 exponent (bias 7) and 3 mantissa bits; largest value ±448; smallest subnormal 2^-9; no Inf;
  NaN = `S.1111.111` (`0x7F`, `0xFF`).
- e4m3 → f16 is exact: every e4m3 value is an f16 value. A change that only replaces widen code is bit-preserving; prove it
  with a full-output identity check (chapter 05 §5.2).
- f16 → e4m3, plain form: round to nearest even within range, subnormals kept, NaN keeps its sign, and values beyond the range
  and Inf become **NaN**. The clamp form saturates to ±448 and costs extra instructions (an Inf clamp). Use the plain form
  where a scale bounds the values, the clamp form where the input can exceed the range (an operand stored with scale 1).
- A NaN in a DPAS operand turns its whole output row NaN, also against zeros in the other operand (`0 * NaN = NaN`). Bytes that
  were never written (the tail of a page, padding) must be cleared to 0 in the operand before the DPAS. A zero weight or an
  added `-inf` does not remove them (chapter 03 §0). Clear them without branches (§10.6).
- Rounding error: 3 mantissa bits give a relative error up to 2^-4 whatever the scale. The scale granularity only decides the
  range use, the share of subnormals and which elements are exact (§10.4). At the same bytes per element, int8 has an error
  proportional to the row's crest factor (max / RMS): it is more accurate than e4m3 for rows with a low crest factor and less
  accurate for outlier-heavy rows (CPU emulation on model activations; ASSUMED for other data).

## 10.4 Choosing scales and splitting operands

- **Per-row scale from the exact row max.** Multiplier `m = f16(min(448 / amax, 65504))`, codes `e4m3(f16(x * m))`, dequant
  `1 / m` (0 for an all-zero row). The largest element lands exactly on 448 and has no rounding error.
  > **Case (attention kernel, CPU emulation on model activations, MEASURED, no numbers):** per-row scales for Q and K beat per-tensor, per-head and static (1.0) scales; a per-row scale multiplied by a random factor (so that the max is no longer exact) lost the whole advantage. Lesson: the gain comes from the exact max, which for RoPE'd Q / K carries a large share of the dot product; transforms that spread the max (Hadamard rotations) lose it as well.
- Apply a per-row dequant where it is a scalar of the lane or the row: a per-key K scale on the score (`lane == key`), the
  per-query Q scale folded into the softmax scale.
- In a hot kernel, guard the all-zero row without a branch: `fmin(448.0f / fmax(amax, FLT_MIN), 65504.0f)`. A uniform branch
  can change the register allocation of the whole kernel (chapter 04 §4.4.2).
- **An operand whose rounding does not average out.** Rounding Q per query moves every score of that query the same way, so the
  error does not average over the keys and grows with the context; it was the largest error source of the prefill kernel.
  Split such an operand into two e4m3 parts with one scale, `hi = e4m3(f16(x * m))` and `lo = e4m3(fma(x, m, -hi))`, and run
  one DPAS per part into the same accumulator. The element error drops from about 2^-4 to about 2^-8 of the value, for twice
  the DPAS on that operand and the registers or local memory of the second part. Write the `fma` explicitly: IGC contracts
  `f16(x * m) - hi` into an `fma` anyway, so the written form would make the result compiler-dependent.
- **Bounded operands take a fixed scale.** Probabilities in [0, 1] are stored as `exp2(s - max + 8)` in [0, 256], so that small
  values stay normal; the row sum carries the same 2^8, which the final division cancels. The plain convert is enough there.
- Keep an operand in f16 where its DPAS is not the limit (§10.7): the decode kernel keeps f16 Q and P.

## 10.5 Conversion cost

- From OpenCL C, IGC converts packed bytes element by element. A `half8 → char8` conversion of 8 keys leaves each key's 16
  lanes in contiguous bytes, and two byte moves per value then interleave the keys per lane. A `char16 → half16` widen splits the
  bytes of each dword into separate registers and interleaves the halves back into dwords: two extra moves per value. In a loop
  limited by ALU issue (§10.7) these moves are the cost.
- Inline vISA with strided regions converts and places in one instruction (chapter 08 §8.3, patterns 6 and 7):
  - widen: an `hf8` source at byte stride 4 into an `hf` destination at stride 2 turns VNNI-4 dwords into the VNNI-2 f16 B
    operand;
  - pack: f32 → `hf` into a stride-2 destination, then `hf` → `hf8` at byte stride 4, writes the lane-major bytes of a store
    payload.
  The rounding is that of the OpenCL C form, so the change is bit-preserving.
  > **Case (attention decode kernel, Xe3p, MEASURED, no numbers):** replacing the builtin widen of K and V with the strided widen was the largest gain of that change, bit-identical on every model measured. It also moved the head-128 program from graph-coloring to hybrid register allocation, which let IGC issue all K reads back to back.

## 10.6 Masks and register allocation

Page tails are masked per VNNI-4 dword. Nested ternaries (`real >= 4 ? ... : real <= 0 ? ... : ...`) compiled to a uniform
branch per page and dword. Use the branch-free form:

```c
// keep the first `real` keys of VNNI-4 dword u (keys 4u .. 4u+3), clear the bytes of the others
const int r = clamp(real - 4 * u, 0, 4);
const uint m = 0xFFFFFFFFu >> ((32 - 8 * r) & 31);
dword &= select(0u, m, (uint)(r > 0));
```

> **Case (attention prefill kernel, Xe3p, MEASURED, no numbers):** the ternary mask's branches made IGC allocate the whole kernel in graph-coloring mode, which also rescheduled the unmasked loop that runs nearly all tiles; the branch-free mask restored hybrid allocation and was faster.

> **Case (attention decode kernel, Xe3p, static ISA):** the same branches did not decide the mode there: with only the mask made branch-free, the head-128 program stayed in graph-coloring mode, and with only the widen changed (§10.5) it was in hybrid mode with all branches left. The mask still removed the branches and their code.

Lesson: the trigger of the allocation mode is kernel-specific. Change one candidate at a time and read `//.RA type` and
`numGRF` after each (chapter 04 §4.4.2).

## 10.7 When e4m3 DPAS pays

- A faster DPAS does not speed up a kernel that is limited elsewhere. Before predicting a gain, count per tile what the loop
  issues next to the DPAS: conversions, moves, softmax math, address arithmetic (chapter 04 §4.4).
  > **Case (attention prefill kernels, Xe3p, MEASURED, no numbers):** the f16 and the e4m3 kernel were both limited by ALU issue, with the DPAS running alongside; halving the f16 kernel's DPAS barely moved its time. The e4m3 kernel's gains came from fewer bytes and from removing ALU work (the P packing moves of §10.5, the branch-free masks of §10.6), not from the DPAS rate.
  > **Case (attention decode kernel, Xe3p, M = 4 query heads per workgroup, MEASURED, no numbers):** e4m3 DPAS (Q per head and P in e4m3, two pages per S*V DPAS) had fewer instructions and half the DPAS, yet was not faster than f16 DPAS on widened operands at equal GRF; with the compiler's own GRF choice it was slower. It would also add the Q rounding error to every step. The e4m3 cache already brings the byte savings, so f16 DPAS was kept.
- Small M (decode, GEMV-like work): keep f16 DPAS on widened operands, make the widen cheap, and work on the load schedule.
  Large M (prefill, GEMM-like work): e4m3 DPAS can pay, after the ALU work around it is removed.
- Measure the DPAS rates of the device with a register microbenchmark (chapter 07 §7.6), and do not quote a microbenchmark
  ratio as a kernel speedup.

## 10.8 Verifying an fp8 kernel

1. **Exact emulation in the test.** Reproduce every quantization step of the kernel: f32 → f16 → e4m3, the multiplier formula,
   the `hi` / `lo` split, the fixed scale of P and its e4m3 rounding, and the key order of the running max (it decides P's
   rounding). The comparison can then use a tight tolerance; a loose tolerance against an unquantized reference hides layout
   bugs (chapter 03 §9.1). Where the kernel keeps f16 operands (decode), compare against an f32 reference on the dequantized
   cache.
2. **Check the producer.** Compare the written cache bytes and scales with the writer formula row by row (chapter 05 §5.6 #45).
3. **Cover the tails.** Lengths whose last page leaves every byte count of the masked dword (for 16-key pages, last pages of
   3, 7, 11 and 15 keys), every head size, one page and many.
4. **Negative controls by source injection** (chapter 07 §7.1): swap two byte positions in the widen, permute the dwords of the
   K operand, mask one key more and one key fewer. Each must fail exactly the cases that exercise it, and the unmodified
   injected source must pass.
5. **Model-level accuracy.** Teacher-forced KL of the logits against a CPU f32 reference, with the int8 / u4 cache precisions as
   the acceptance baseline. GPU f16 is not a clean reference in prefill mode (its own KL against CPU f32 is of the same order
   as the fp8 kernel's). Mean KL over a few thousand positions is noisy for nearly identical kernels: compare those at the
   first layer (chapter 03 §9.2) or with robust statistics.
6. **Real-model A/B.** Per-kernel device time inside the model run (chapter 07 §7.1), greedy-output MD5 for bit-preserving
   changes, and the check that the kernel delta times the calls per step matches the e2e delta.

## 10.9 Checklist for a new fp8 kernel

1. Host gate by IP version; the tests skip elsewhere; the ISA shows `:hf8` operands (§10.1).
2. SPIR-V names only; f32 accumulators; f32 data converted through f16 (§10.2).
3. Per operand: e4m3 or f16? Is its DPAS the limit, and does its rounding average out (§10.4, §10.7)?
4. Scales: per row from the exact max, branch-free zero guard, a fixed scale for bounded operands, `hi` + `lo` where one
   operand's error dominates (§10.4).
5. Layout: the producer writes the consumer's operand layout; no partially out-of-bounds messages (§10.2).
6. Conversions: strided vISA where the byte moves show in the ISA (§10.5).
7. Masks: branch-free, never-written bytes cleared before the DPAS, `//.RA type` read after each change (§10.6).
8. Verification as in §10.8.
