# 08. Inline vISA assembly: when, how, and what breaks

The DG2 performance target of chapter 06 could not be reached with OpenCL C alone: IGC sank loads to just before their use, unrolled operand packing into word-movs, and semantically equivalent source variants swung by ±40%. The final candidates bundled DPAS, LSC loads, register packing and SLM writes into **vISA inline assembly** to specify the messages and their order directly, leaving only the physical GRF placement to IGC. This chapter records the method and the things that actually broke along the way.

> Scope: this asm belongs to experimental attention kernels on DG2 (standalone, not product code); it was never integrated into a product kernel. The decision was to meet the performance target first and decide on an OpenCL C / intrinsic conversion in a maintainability review. The "what breaks" list below should therefore also be read as a *pre-integration review checklist*.

## 8.1 Why asm was needed (evidence)

| Evidence | Source |
|---|---|
| OpenCL C `block_read`/gather → IGC sinks the loads to just before DPAS: `loads → sync.allwr → dpas` repeats every step, 0 overlap between steps | ISA reading (chapter 07 §7.4) |
| `-cl-intel-no-prera-scheduling` and `__asm__ volatile("":::"memory")` cannot change the schedule (the former gives identical ISA; the latter unrolls the block read into scalars and spills) | — |
| The reference kernel is fused nGEN native: global-next load → SLM operand → DPAS → next rearrangement → SLM write, no separate pre-arranged operand copy | reference final ISA analysis |
| The best raw-only candidate built in pure OpenCL was ~10–30% slower than the reference kernel; the gap closed after native packing + control of the load order | chapter 06 §6.3 |
| The word-movs of VNNI packing are ~80 instructions per operand (OpenCL); reducible to two native `mov <2>:uw` | ISA comparison |

Decision criterion: use asm **only after measurement has confirmed that "schedule/message/packing instructions" are the bottleneck** (source-variant ablation + ISA confirmation). If the bottleneck is memory bandwidth or the algorithm's structure, asm does not help.

## 8.2 Syntax and idioms (from the experimental source)

### Structure: `__asm__ volatile("{ ... }" : outputs : inputs)`

```c
__attribute__((always_inline)) inline uint16 pair_pack(uint8 x, uint8 y) {
    uint16 p;
    __asm__ volatile("{\n"
        ".decl PW v_type=G type=uw num_elts=256 alias=<%0,0>\n"
        ".decl XW v_type=G type=uw num_elts=128 alias=<%1,0>\n"
        ".decl YW v_type=G type=uw num_elts=128 alias=<%2,0>\n"
        "mov (M1_NM,8) PW(0,0)<2> XW(0,0)<16;8,2>\n"      // interleave the halfwords of two rows into one dword
        "mov (M1_NM,8) PW(0,1)<2> YW(0,0)<16;8,2>\n"
        /* ... 16 pairs ... */
        "}\n" : "=rw"(p) : "rw"(x), "rw"(y));
    return p;
}
```

- `.decl NAME v_type=G type=<ud|uw|uq|f|hf...> num_elts=N [align=wordx32] [alias=<%k,offset>]`: virtual register declaration. `alias=<%k,off>` *reinterprets* a byte offset of a C variable (`%k`) as another type. This is the key tool for VNNI/transposed rearrangement.
- A local `.decl` is valid only inside its `{ }` block. `align=wordx32` is GRF alignment (needed when a raw operand is used as a payload).
- Constraints: `"=rw"` output, `"rw"` input, `"+rw"` input/output (accumulator). Values go into virtual registers, and IGC allocates the physical GRFs.
- Region syntax `<vstride;width,hstride>`: `XW(0,0)<16;8,2>` spreads 8 halfwords at stride 2 over 8 lanes. `(M1_NM,8)` is execution size 8, mask ignored (NM).
- Predicate: `.decl P v_type=P num_elts=1` + `cmp.ne (M1_NM,1) P ...` + `(P) jmp (M1_NM,1) LABEL`. Labels (`LABEL:`) are also written directly inside the asm. **A uniform branch inside asm was safer than an OpenCL C branch** (§8.4-4).

### Memory/DPAS instructions

```
lsc_load.ugm.ca.ca (M1,8)  %9:d32x8  flat[%13]:a64           // global, vector of 8 row dwords (per-lane address)
lsc_load.slm       (M1_NM,1) P0:d32x64t flat[%12+0]:a32       // SLM block, transposed(t), 256 B
dpas.hf.hf.8.8     (M1,8) %0.0 %0.0 P0.0 PD0(0,0)             // C = C + A*B, depth 8 repeat 8
dpasw.hf.hf.8.8    ...                                        // "dpas.w." is a syntax error
```

## 8.3 Verified usage patterns

1. **A whole matmul phase in one asm block**: the depth loop (bundle of 8×8 DPAS), the next-operand load and the register transpose sit in one block. Per-chunk asm → whole-phase asm: 179.5 → 171.6 µs (512 tokens, measured on an early candidate).
2. **Second matmul step in one block**: `d32x64t` transposed load of the staged scores from SLM → 8 DPAS and the next operand load (its position toggled by a switch) → next uw packing.
3. **`d64x4` gather + register transpose**: reading an operand with a `d64x4` gather + uq register transpose instead of `d32x8` kept the *same* 32 B/lane and 16×32 DPAS tile while preventing the compiler from chopping the transpose into small pieces. 512 tokens 138.6 → 129.3 µs (reference 136.7). This single change was the turning point that brought the raw-only candidate close to the reference. It is evidence that **native message grouping changes the compiler's lowering**.
4. **Clamped whole-tile matmul**: instead of handling the tail of a partial tile with an OpenCL branch, clamp the address to a valid row (`min(addr, last_valid)`), always run the full DPAS, and make invalid rows contribute 0 through the mask (P=0). Large improvement: head 64 at 1033 tokens 146.3 → 134.4 µs, head 96 at 2048 tokens 323.7 → 232.0 µs (reference 363.7). The effect came not only from the number of tail iterations but from **the code generation of the branch and the operand marshalling itself** (this was not proven separately, so do not write "because of fewer tail iterations").
5. **Address algebra**: computing a clamp and a stride product for every 16 rows was replaced by a shared column/first/last byte address + an unsigned min with fixed offsets. An *address-computation-only* change with asm/DPAS/geometry/barrier/math unchanged: the gap at head 128 (2/2 heads, 256 tokens) went from +4.06% → +1.70%.

## 8.4 What actually broke (recurrence-prevention checklist)

| # | Symptom | Cause | Rule |
|---|---|---|---|
| 1 | Passing the SLM address as `"rw.u"` (forced uniform) gave wrong output (large maxabs). Isolated: the mad-only bundle alone PASS, the SLM-read bundle alone FAIL | An SLM address that differs per subgroup was declared uniform | **Subgroup-varying values use `rw`**. When in doubt, split the asm bundle by function and add/remove one piece at a time to isolate the wrong output. A memory clobber did not fix this wrong output |
| 2 | 64-bit address `uq` ADD gave wrong output (maxabs 1.854) | Native ISA lowers the low word of a varying 64-bit ADD in scalar form — carry handling is missing | For 64-bit address addition use `addc` (carry low/high) or precompute it in C. "explicit ud strided low-word ADD" does not handle the carry and cannot be a product candidate |
| 3 | For a 272-wide row (a partial 16-channel band above 256), changing the vector address computation broke only the upper band (maxabs 2.432) | The exact IGC payload-lowering cause is **unidentified**. A control changing only one operand FAILs; a fixed `+32` upper load PASSes | Do not generalise a variant whose cause is unknown. The variant that keeps the original vector pointer and skips only the *absent* upper band with a uniform native branch PASSes; the earlier variant was discarded |
| 4 | An OpenCL C outer skip guard around the second matmul gave 45 NaN/Inf at length 257; 256 PASSes | Compiler-controlled reordering of control flow around barriers/SLM | Put guards in synchronised regions as a **native uniform branch inside asm**. A PASS at one length does not revive a candidate |
| 5 | Enabling an early exit (skip) of the first matmul gives NaN (small-tile config with the clamped whole-tile pattern) | The skip is unsafe in this lowering | Do not use that skip. Keep the mask and clamp every raw load. A tail-skip variant stays off for the same reason |
| 6 | A candidate that narrowed the producer's WG tile (256→128) made the consumer give NaN/Inf (1008 values, length 255) | When the valid range exceeded 128 the consumer still iterated to the old bound and read **unwritten SLM** | Pass the same tile bound to producer and consumer: `limit = min(WG_TILE, valid - k0)` |
| 7 | Inlining the same asm block twice FAILs to compile | The vISA verifier rejects **duplicate labels** (renaming the labels showed the same symptom) | Asm containing labels appears only once per call site. Structure it so it compiles without labels (remove the tail jump) or merge the calls into one |
| 8 | `lsc_load.slm d32x128t` / `d64x64t` (512 B loads that exist in the reference kernel's native ISA) FAIL to compile: "this message accesses more than 8 registers" | **The inline asm verifier's allowed set is narrower than the nGEN emitter's** | Being in an nGEN-generated final ISA does not mean it works in inline asm. Compile the allowed messages first to confirm |
| 9 | `gather d64x8` rejected (8 GRF message limit), ExecSize 8 transposed gather (`requires 1`), strided mov stride 8 rejected (allowed 0/1/2/4) | The same verifier constraints | Keep the error logs and do not retry the same form |
| 10 | Wrong output because a raw payload operand was not GRF aligned | A scalar raw-address payload must be GRF aligned | Build payloads with an `align=wordx32` decl or an alias |
| 11 | `dpas.w.hf...` syntax FAIL | The correct split-matrix syntax is `dpasw.hf.hf.8.8` | Check the syntax of a new instruction first in a one-line minimal kernel |
| 12 | 64 accumulator-initialisation `mov`s for the first DPAS | Zero-init done with separate movs | Using `%null.0` (`%%null.0` in a C string) as `src0` of the first depth removes the movs (142.7→140.6 µs, same accumulation order) |
| 13 | The first native-pipeline variant gave wrong output + the `memory` clobber had no effect | #1 above (uniform declaration) | Do not use a clobber as a cure. All timings with wrong output are invalid |
| 14 | In a partial tile, *moving the origin* of the 8-row bundle with `min(k0+sg*8, k-8)` FAILs at lengths 129/511/513 | Moving the origin of the last 8-row bundle also shifts the valid row positions | Only full tiles go native; partial tiles take a different, verified path |
| 15 | At a 48-wide row, clamping the start of a 32-wide output group shifts valid channels (length 36, maxabs 3.18) | The group start clamp is safe only when the row width is aligned to the output tile width | Use a 16-wide tile there (4 SG, 1 padded group) |
| 16 | DPAS operand source mapping specified wrongly (which matrix is the first DPAS operand) | The most common mistake in hand-written asm | Discard every result of the wrong mapping; only the corrected files are valid. Check the DPAS operand mapping in chapter 01 first |

## 8.5 Verification protocol for asm changes

1. **Compile in minimal units**: get a new instruction/message/region through syntax and the verifier in a single-instruction kernel before putting it into a large block.
2. **Accuracy first**: NaN poison + CPU double all-rows. After passing, confirm **full-output bit-identical** against the previous OpenCL variant (a change that does not alter the math/accumulation order must be bit-identical). An order-changing change (e.g. a different reduction grouping) may differ in a few halfwords; accept that only within tolerance (always record it).
3. **Hit the boundary lengths first**: partial tile lengths (e.g. 1, 16, 31, 32, 33, 64, 65, 97, 127, 129, 255, 257, 511, 513, 1025, 1033), the last band of a row, odd depth (a row of 5 DPAS depths FAILed by missing the last tile at a `/2` floor), multiple subsequences.
4. **spill=0 / ISA diff**: changing an asm block perturbs IGC's allocation. Always check spill and the send/dpas counts.
5. **One change at a time**: do not interpret the result of a large change to the asm bundle as a single cause. Record the time of a candidate that combines many structural changes only as the "total effect".
6. **Freeze the fixed policy before measuring**: to prevent cherry-picking a candidate that happened to look good after measurement, freeze the policy/source SHA256 before measuring (chapter 09 §9.5).
7. **IGC version and allocation dependence**: physical GRF allocation and scheduling are decided by IGC. The same asm may take a different time when the IGC version changes. Review items after integration: byte pitch/operand shape of virtual register aliases, subgroup mask (`M1_NM`), barrier order, partial row/unused band/multi-iteration paths, clobber/liveness.

## 8.6 When not to use asm

- When the bottleneck is bandwidth/algorithm (e.g. an unnecessary pre-pass, a wrong tile). Fix the structure first with the root-cause procedure of chapter 06.
- When deciding on the basis of one pretty performance number. A large share of the asm/native candidates (about 224 variants and more) were discarded for accuracy or performance.
- When the source is shared and must stay byte-identical for another architecture (SG16/Xe2). Isolate that asm inside an `#if` for the SG8 path and confirm SG16 identity against the base revision with an offline A/B (chapter 04 §4.6.4).
