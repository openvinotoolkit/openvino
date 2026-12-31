# 09. General lessons for developing and optimising new GPU kernels

From the lessons of developing DPAS attention kernels (an Xe2/B70 product path, an Xe-HPG/DG2 standalone prototype and an Xe3p fp8 path), this chapter collects only those **not specific to attention**. If the previous chapters are "what was done", this chapter is "what to do first in the next kernel (another operation, another architecture)". The supporting chapters are given in parentheses. Every quantitative value follows the hardware/MEASURED conditions of its chapter.

## 9.1 Bottleneck diagnosis decision tree

Symptom → what to check first → possible causes → how to confirm. A cause without a "how to confirm" is a hypothesis.

| Symptom | Check first | Possible causes | How to confirm (A/B) |
|---|---|---|---|
| **Several to tens of times** slower than the reference | Does it really do the same work (kernel name, input memory location, reference binary)? | Comparison error (usm_host, wrong binary), silent fallback to another implementation | cliloader name and geometry, `usm_device`, final-linked binary (chapter 07 §7.1) |
| Large gap + XMX active ≈ 2%, large spill | Spill size (SPILL=), XMX active | Register pressure + huge unroll, extra accumulator | Limit the unroll → change in spill/scratch and time. Turn off options that add live accumulators (chapter 06) |
| Gap + low XMX + small spill | Kind/count of load messages in the ISA | Lane gather (16 B), word-mov packing, block IO disabled due to alignment | Separate the gate conditions (legality), replace with block read (9.28× in one case, chapter 02) |
| `sync.allwr` between `dpas` every step | ISA order | IGC load sink → exposed latency | Change the load position/message grouping, then compare the ISA (native may be needed, chapter 08) |
| Wins at long lengths, **slow only at short lengths** | Tile padding ratio per length, WG count, fixed cost | Too few waves, prologue/epilogue, pre-pass fixed cost, waste of a large tile | Standalone A/B of a small per-length geometry (e.g. an 8×64 tile at 128 GRF) (chapter 06 §6.3 "short lengths" section) |
| Wins in queued, **loses only in wait_each** (or the reverse) | Paired ratio per cadence, bimodality | Cold clock/cache, latency of the first operand load | Measure the same kernel with gap 0/200/1000 µs. Do not conclude that power is the cause |
| Accuracy wrong **only at specific lengths/widths** | Partial tile, odd depth, tail band | Producer/consumer bound mismatch, reading unwritten SLM, clamp error | Boundary length scan + all-rows + NaN poison |
| Performance changes by ±tens of % regardless of source meaning | ISA diff | IGC schedule/allocation fluctuation, `inline` vs `always_inline` | Use a "no-op change" as a control via ISA SHA256 comparison (chapter 04 §4.8) |
| 256 GRF removed the spill but is slower | The kernel's dominant cost (e.g. gather) | Halved occupancy + higher load cost | Measure GRF/tile/SG count together (chapter 04 §4.5) |
| The ratio to the reference **drifts with problem size** (e.g. prompt length) | The clock actually reached (`act_freq`, `throttle/reasons`), time normalised by the expected growth | Power throttling (slows both arms), a working set crossing a cache size (e.g. a per-WG working set vs L3) that only one kernel cannot hide | Repeat the size sweep at a fixed clock below the power limit; VTune miss ratio / stall reasons at both ends; a value-preserving prefetch or reorder that should remove the knee (chapter 06 §6.7) |
| **Faster in the bench, slower (or no gap) in the model** | The model's jit constants and kernel variant: stage (`__sa` = shape-agnostic), feature/layout constants | The model runs another stage (dynamic shapes, no static compile) or another variant (a feature passed as a tensor instead of a constant) | Dump the model's sources; bench that exact variant and mode; split the rule by op-level properties (chapter 06 §6.11) |
| A prefetch costs more than it saves | Line requests per prefetched byte | Prefetch granularity below the cache line (64 B wide prefetch on 256 B lines: each line requested 4 times) | Stride sweep 64/128/256 B; L3-only vs L1+L3 at the same stride (chapter 02 §7.6) |
| A lower-precision DPAS (e4m3, int8) gains far less than its DPAS rate | Instructions per tile next to the DPAS (conversions, moves, softmax math), `//.RA type` | Loop limited by ALU issue, conversion moves, graph-coloring allocation | Halve the higher-precision DPAS as a probe (if the time barely moves, the DPAS is not the limit); count the conversion moves in the ISA (chapter 10 §10.5, §10.7) |
| A "removal ceiling" is slower than a real variant, or a small source change swings the whole kernel | `//.RA type` and `numGRF` of both arms | The allocation mode or the GRF count changed | Compare at equal GRF; change one candidate at a time (chapter 04 §4.4.2, §4.11 #9) |
| On a dGPU a kernel is slow in gtests only, or in every layer whatever the shape | Where its inputs live (`cliloader -h` USM allocation calls) | Inputs in USM host / shared memory | `OV_GPU_DISABLE_USM=1` for gtest timing; one device copy of small metadata per execute (chapter 05 E33, E34) |

## 9.2 Where the gains came from (a sense of the ordering of effect sizes)

Attention prefill on DG2 (head 128, 32/8 heads, 4096 tokens, f16, causal; MEASURED): 126.7 ms → 4.25 ms (reference kernel 4.52 ms). Each step is a separate matched A/B, and the values come from different runs.

| Order | Change | Effect | Category |
|---:|---|---|---|
| 1 | Limit the second-matmul loop unroll | 126.8 → 57.6 ms | Register pressure/spill removal |
| 2 | Limit the first-matmul loop unroll | 57.6 → 51.0 ms | Same (spill 7,872 → 704 B) |
| 3 | Move a boundary check outside the full-tile guard and read 64 B rows | 51 → 28.2 ms | Gather → block read |
| 4 | Full-tile guard on the other operand | 28.2 → 19.0 ms | Removed 85.8% dynamic goto/join |
| 5 | Remove a second accumulator set | 18.9 → 11.8 ms | Live range |
| 6 | Tile-major pre-arranged operands (pre-pass) | 11.8 → 5.1 ms | DPAS operands via 256 B block reads |
| 7 | 256 GRF + a larger tile (16×32 and 32×16) | 5.1 → 4.25 ms | Tile/GRF/occupancy |
| 8 | Remove the pre-pass: read the raw operands inside the kernel and pack natively (asm) | Pre-pass fixed cost removed | Structure (chapter 08) |
| 9 | Per-shape and per-length geometry/policy (small tiles, narrower reduction tile, clamped tails, …) | Closed the gap at short lengths/small shapes | chapter 06 §6.3 "short lengths" section |

**Generalisation:** the first two-digit factors came from (a) removing comparison errors, (b) register pressure/spill, (c) the memory message form (gather vs block). "Textbook optimisations" such as tile tuning or prefetch were within the last 10%. For a large gap, look in the order **measurement reliability → spill → message form** rather than textbook tuning.
Once a kernel is faster than its reference, the last 10% can sit at the large-size end:

> **Case (attention kernel, B70, MEASURED):** at head 512 the kernel lost 11% at 32K keys to L3-miss latency that the reference kernel, slower per tile, did not show; a prefetch fixed it only after its cost model was right (one request per cache line; chapter 02 §7.6).

## 9.3 Design principles (repeatedly confirmed in this project)

1. **Message form first, tile later.** Whether the same bytes are read as 4 × 16 B or as one 64 B read mattered more than the tile size (9.28× and 51→28 ms in two cases). The legality conditions (alignment/pitch/width) must be separated precisely to get block IO back (chapter 02).
2. **Design the live ranges.** Even if a large tile is faster, two sets of accumulators lose to spill (a second 64-GRF accumulator set). Draw which values are live across which loop. 256 GRF pays with halved occupancy (4 vs 8 threads/EU), so first check "does the needed tile require 256?".
3. **One value for the producer/consumer bound.** For a tile passed through SLM, if the width the producer wrote differs from the width the consumer reads, unwritten SLM is read (`limit = min(WG_TILE, valid - k0)` for both). Test tails and partial tiles separately.
4. **Where SLM ownership changes, a WG barrier is needed.** When two SLM scratch buffers were aliased, a missing barrier for all readers to finish at the ownership change was a race (maxabs ≈ 0.9). The assumption "the same subgroup writes and reads, so a subgroup barrier is enough" was also checked by A/B first.
5. **With branches/skips, control flow changes code generation.** Reducing the number of tail iterations differs from removing the tail code path. "Always run everything and mask" can be faster, as with the clamped whole-tile matmul (branch and marshalling removed, chapter 08 §8.3). Conversely, an early exit produced NaN in some lowerings. Either way, near synchronisation it was safe to put the uniform branch inside asm.
6. **Small shapes are a separate kernel configuration.** Too few waves, the prologue and the first-load latency dominate, so a small geometry such as an 8×64 tile at 128 GRF, shrunk from the large tile (32×128 at 256 GRF), was needed. Using the long-length configuration as is at short lengths is slower than the reference (the large configuration lost at lengths 1/16/32/64, and at 127 the small one lost by +6.05% — the policy must switch at the boundary) (chapter 06 §6.3 "short lengths" section).
7. **The best geometry differs per shape/dtype/layout.** Instead of choosing one fixed tile, build the policy from explicit selection arguments (e.g. row width, head counts, maximum length). With several sequences in one call, select by **the maximum length, not the summed length**.
8. **Generalise by align/depth/active-group conditions, not by a specific size.** Row widths 80 (5 depths, odd), 48 (unaligned to the output tile width) and 272 (partial band) each broke in a different way. Rules such as "skip padded output subgroups" and "skip the absent upper band with a uniform branch" were the general solutions.
9. **Solving it with a pre-pass is a temporary measure.** An external layout rearrangement of the operands sped up the long-length diagnosis, but its fixed cost (about 44–110 µs) loses at short lengths. If the goal is to replace an existing kernel, solve it inside the kernel without a pre-pass and without a hybrid fallback.
10. **Confirm the hardware facts before writing assumptions.** Values such as 1 DPAS in flight per thread, L1 prefetch being a loss, dpasw ≈ dpas, and SLM 47.7 KB halving occupancy narrowed the design choices a lot. On a new architecture, run the microbenchmarks of chapter 07 §7.6 first.
11. **A static tiling choice is a compromise over runtime shapes.** The best subgroups-per-WG of a kernel that splits its reduction into partitions flipped with the partition count (i8: 16 subgroups 0.85-0.89x at short context, 1.26-1.29x at 4K). Model it (threads per partition against the device's thread count, per-wave time), pick the side with the smaller worst-case loss, and record the per-dispatch variant as the way to get both.
12. **Count a prefetch in cache-line requests.** Issue one request per line (query the line: `clinfo` "Global Memory cache line size", 256 B on B70), into the level that misses (L3 only when L1 is shared by the subgroups that read the tile), and only where the working set exceeds that cache: the same prefetch that removed a knee at row width 512 cost 1-5% at widths <= 256 (chapter 02 §7.6).
13. **A faster kernel exposes more latency.** Re-check the large-size end after overtaking the reference: a miss the reference hid in its longer per-tile time showed up as a knee in ours (chapter 06 §6.7).
14. **"Fewer messages, more ALU" is regime-dependent, and a default reaches every variant.** A 512 B SLM read halves the SLM messages but adds 8 movs per read: it won where the loop was Send/memory-bound (row width 512, long inputs at width 64) and lost where the operands stay in cache (short inputs, a small sliding window: +10-12%). Combined changes did not add up, and a paired read changed sign with the kernel variant (+1.2-1.8% on one variant). Measure a per-tiling default at short and long lengths and on every variant it reaches (every feature combination and model that compiles to it), split per kernel hash, and gate on compile-time features of the primitive when the mechanism supports it (chapter 02 §5.4).
15. **When the data layout does not fit the read, permute the contraction axis instead of the data.** A sub-64 B row (32 B in a cache page) can still be block-read by re-declaring the buffer as a wider-pitch surface (two rows per surface row) and transposing 32-bit pairs; the lane order that falls out is a permutation of the depth (contraction) axis, which costs nothing if the other operand is staged in the same order once per workgroup. It reached the speed of the alternative layout (406 vs 401 us) without changing the data layout every other reader shares (chapter 02 §4.5). Probe the builtin's lane layout on the device first.
16. **Write each DPAS operand row once on every path.** A conditional fix-up after the read (zero a partial block under an `if`) made IGC copy the operand at the branch merge (16 `mov`s per depth tile, 565 vs 508 us); fold it into the instruction that produces the row (`row & sub_group_broadcast(mask, r)`).
17. **Keep the hot loop free of code the workload never needs.** A branch that read a few tiles from a second source (the raw input instead of the cache) ran on ~3% of the tiles yet cost 5-14% per call; for an f16 cache it was unnecessary (the cache holds the same bits) and was turned off for that configuration. Re-check whether a path exists for a reason that applies to this configuration.
18. **A skip is a branch that every iteration pays.** Skipping the masked half of diagonal tiles halved the time at 32 tokens and closed the gap at 1K, but the same uniform branches made a smaller tiling 6.8% slower at 4K and another stage 4.7% slower. Measure a skip over lengths and stages per tiling, and ship it only where it wins (chapter 06 §6.8).
19. **Read the instruction mix against the reference before the stall mix.** Equal XVE activity and XMX-busy share with 35% more XMX instructions meant redundant work, not a schedule problem (chapter 06 §6.8).
20. **Index private arrays with compile-time constants only.** A subgroup-uniform runtime index was promoted to registers by IGC 2.36 and left in scratch by 2.41 (a KV-cache writer: `TPM=576`, 1.4x the baseline build's time, 0.77x after the fix). Write unrolled full-range loops with a uniform guard and select a runtime slot over all slots; a compiler upgrade is a reason to re-read `TPM=` on every kernel (chapter 02 §10.3).
21. **Threads that write the same cache lines should not write them in the same order.** 16 partitions storing 8 B each into the same 128 B rows queued on the lines; starting each at a different row took the dispatch from 5.75 to 5.03 us. Co-locating them in one workgroup had not helped (chapter 02 §10.2-10.3).
22. **Do not let a register cap shrink the amortization factor.** Capping the rows per workgroup to avoid spill kept the spill at 0 but made every input block be read (group size / rows) times, a cost that grows with the problem size (an attention decode kernel at head 512: 1 row, 1.13x the reference at 133K). What filled the registers was invariant data (one operand, per-channel scales); moving it to SLM and streaming the scales let 8 rows fit with no spill, bit-identical, 0.84-0.99x the reference (chapter 01 §8.4). A ratio to the reference that grows with the problem size points at work that scales with it.
23. **A load every subgroup repeats inside the inner loop is a latency chain, whatever the instruction count says.** Each subgroup loaded each block's scale/zp per chunk, outside the data prefetch; loading it once in the subgroup that owns the block and staging it in SLM took a latency-bound workgroup from 38 to 24 us (chapter 01 §8.4).
24. **Count what the loop issues before choosing a lower-precision DPAS.** A faster DPAS helps only a loop limited by the DPAS. In the fp8 attention kernels on Xe3p the loops were limited by ALU issue, and the gains came from removed moves and fewer bytes; at small M, e4m3 DPAS was not faster than f16 DPAS on widened operands and would have cost accuracy (chapter 10 §10.7).
25. **Let the producer write the consumer's operand layout.** A cache writer that stores 8-bit V VNNI-blocked lets one 1D block read give the DPAS operand, instead of a 32-row transform read that is half outside 16-row pages, which is not free (chapter 10 §10.2, chapter 02 §11). The writer pays once per element; every reader saves on every read.
26. **Write masks and guards branch-free, then read the allocation mode.** Use clamp, shift and select instead of nested ternaries: a uniform branch per tile can move the whole kernel to graph-coloring allocation. The trigger is kernel-specific (in one kernel the branches set the mode, in another the conversion temporaries did), so read `//.RA type` after each change instead of assuming (chapter 04 §4.4.2).
27. **Make conversions land in place.** When the operand layout after a conversion differs from the one the conversion produces, IGC adds moves per element; a strided vISA `mov` converts and places in one instruction, bit-identically (chapter 08 §8.3, patterns 6-7).

## 9.4 Accuracy verification discipline

- **Accuracy before timing.** A wrong kernel also gets "benchmarked" fast (pre-arranged operands with wrong addresses). Discard the times of FAIL variants.
- **All-rows, NaN poison, fixed tolerance.** Sample-row verification (sampling with replacement) is not "fullrow". Filling the output buffer with NaN exposes unwritten regions immediately. Do not relax the tolerance for performance (`maxabs < 1e-2`).
- **Bit-identical comparison.** A change that does not alter the math must produce the same full output as the previous kernel. If it does not, the order changed, so check whether that was intended (a different reduction grouping differed in a few halfwords — recorded, then accepted).
- **Sharp input stress.** Smooth data hides operand misreads and errors in nonlinear steps (in an attention kernel, N(0,0.1) inputs hid Q/K misreads and softmax errors). Always use inputs (or a gain) that match the value distribution of the real workload (chapter 03, chapter 05).
- **Check for degenerate data.** If the LCG period `range × resolution` is a power of 2 that divides the row length, every row has the same values. Confirm offline first that the data has meaningful variance.
- **Boundary scan.** Lengths: 1, 16, 31–33, 63–65, 96/97, 127–129, 255–257, 511–513, 1024/1025/1033, 2048, 4096, 8192. Widths: odd depth, unaligned band. Also several sequences per call and padding (before/after, NaN in the physical pad).
- **A PASS at one length does not revive a candidate.** There really was a candidate that passed only length 256 and gave NaN at 257.
- **Check the producer's bytes, not only the consumer's output.** A KV-cache writer that corrupted 13 rows of its cache passed every downstream attention check within tolerance; dump the produced buffer and compare it byte for byte (chapter 05 §5.6 #45).

## 9.5 Experiment and result management discipline

1. **Freeze the fixed policy first, measure afterwards.** Picking only the candidates that looked good after measuring them (cherry-pick) makes the gate meaningless. Fix the selection policy and the source SHA256 before measuring, and stop at the first FAIL.
2. **Change only one thing at a time.** The time of a candidate combining many structural changes is only a total effect, not evidence of a single cause. Attribute only with controls on both sides ("no attribution from a one-sided control", chapter 05). Avoid the double change of changing the source but missing a compile flag, and the mistake of comparing builds that only share a name.
3. **No-op/branch-only control.** Keep a control that only adds the branch without reducing work, and a control whose source changed but whose feature is off (confirm the final ISA SHA256 is identical).
4. **Repeats must be independent.** Change the seed, the arm order (reverse) and the cadence. Do not adopt a small improvement (≤2%) before confirming it with repeats.
5. **Do not pass by rounding.** Against a 1.03 criterion, 1.0306 is a FAIL. One tiny win does not replace the whole gate.
6. **Record failures.** For a discarded candidate, leave *why* it was discarded and *what must not be retried* in a dead-end list kept with the results (e.g. spill-block variants, sweeps, skips, wide SLM loads). Retry when new evidence appears.
7. **Do not hide overlap accidents.** If GPU jobs may have overlapped, exclude those measurements, close with a clean repeat, and record the accident too.
8. **Distinguish the layers of evidence when you speak.** (a) standalone harness PASS (b) product dispatch confirmed (c) product accuracy gtest (d) e2e latency (e) regression gate on the other architectures (e.g. SG16/Xe2) are different proofs. Do not write a harness PASS as "product replacement complete". Write coverage holes (shapes checked, head counts, padding, features) in the same document as the PASS table.
9. **Metrics are clues; the verdict is the A/B.** Spill bytes, occupancy, XMX active, bandwidth, instruction count and IPC are each independent clues, and a conclusion that a change in one of them caused a speed change must be supported by a matched device-time A/B. Example: the kernel with fewer instructions (920) was not always faster than the larger one (1585, the reference), and IPC was low at 0.22–0.24, so the time came from *latency/dependencies*.

## 9.6 Collected tool/environment pitfalls

| Pitfall | Result | Rule |
|---|---|---|
| dGPU input in `usm_host` | Read over PCIe, so the kernel is slower (about 38% in an A770 attention prefill test: 151.8 vs 110 ms) | Copy to `usm_device` (chapter 07 §7.1) |
| Recompiled source wrapper of a oneDNN-microkernel kernel / initial clBuildProgram binary | nGEN GEMM missing → accuracy FAIL, time invalid | Final-linked binary, check the ELF kernel name |
| A sibling kernel's binary from the same hash file measured | Argument error `argument-52` | The harness refuses to launch when the expected kernel's bytes are missing |
| `--device_suffix` missing on 2 GPUs | The iGPU (possibly with another implementation) runs, so it is not a measurement of your kernel | Select the dGPU (`--device_suffix=<n>`), check the dispatch name |
| `setupvars.sh` wipes `"$@"` | Script arguments disappear | Save the arguments in a variable before sourcing |
| `ocloc compile` writes `*.bin`/`*.spv` into the cwd | Stray files in the repository | Run it in a temporary directory |
| GTPin without `-allow_sregs 1` can exit 0 with no data (seen on low-spill variants) | Mistaken for a successful collection | After collecting, confirm that events/PCs exist |
| Parent of the VTune result dir missing | The redirection fails before the GPU starts | `mkdir -p` |
| Editing a running script | bash resumes at the old byte offset | Check whether it is running before editing |
| Debug host + DEBUG_CAPS | e2e/host overhead values are unreliable | Use only device kernel time, or re-measure with Release |
| Instrumentation (phase timer/GTPin) used for acceptance | The ISA changes, so the time differs | Instrumentation is for generating hypotheses |
| a default configuration not checked (e.g. a cache precision chosen by the model) | a rule measured with a u4 KV cache was shipped for i8 and regressed it | state the configuration actually used; measure each variant |
| a knob moved a derived parameter (subgroups per WG -> rows per WG through a register estimate) | a confounded A/B credited one knob with the other's effect | read LWS/GWS/SLM back for every arm |
| arm names that are prefixes of each other in result globs | one arm's statistics included another arm | glob `<arm>_r[0-9]*`, check the sample counts |
| trusting the clock pin in long runs | PL2 held a 2800 MHz pin at ~2150 MHz in 32K prefills: size-dependent ratios and "variant" gaps were partly clock | sample `act_freq`/`throttle/reasons`; pin below the power limit for scaling questions (chapter 07 §7.8) |
| the same arm order in every e2e round | a sub-1% TTFT "regression" that followed the order | reverse the order in a repeat; check the kernel time |
| VTune target arguments | double quotes stripped (inline JSON breaks) | pass JSON through a file (chapter 07 §7.3) |
| an experiment env knob emitted for every kernel of a stage | its `#error` guard broke kernels it did not fit; a type definition in a kernel file without its own bodyless include guard was defined again by the next kernel of the batch (the codegen `#undef`s every other kernel-file macro between kernels) | downgrade the knob where it does not fit; put shared types under a bodyless include guard or repeat compatible prototypes (chapter 04 §4.7, chapter 05 E22, E23) |
| a shared machine (another user's build during an e2e run) | TTFT pairs taken under a foreign compile are invalid; kernel device times were not affected | log the load during the run and drop overlapped pairs (chapter 05 E27) |
| a sweep script that overwrote its own arguments | it ran every size instead of the two asked for | check the first size/model header of the output right after launch (chapter 05 E28) |
| a splice whose saved dumps were deleted or are stale | the kernel body boundary is not found | take a fresh IGC dump; a ShaderDump `.cl` can hold several kernels (`//====`), cut out the target's jit section and re-check that HEAD reproduces the runtime ISA |
| a driver upgrade between baseline and experiment | every older number is stale (IGC 2.36 -> 2.41 made the reference attention kernel ~40% faster at one shape and turned a KV-cache writer from 0.75-0.86x the baseline build into 1.3-1.6x) | re-measure the baseline under the installed driver; read `SPILL=`/`TPM=` on every kernel first |
| the final image of a diffusion model as an accuracy oracle | 17-20 dB PSNR between any two kernels (baseline vs old development build too): chaotic amplification, no information | one denoiser call on identical inputs vs CPU f32 (chapter 03 §9.2) |
| a test baseline older than a rebase | upstream tests that assert a removed kernel's name look like new FAILs | rerun the filter on HEAD, compare failure names (chapter 05 E31) |
| fp8 code built for a device without native e4m3 | it can build (another IP of the same family) and compute wrong results; IGC-internal built-in names miscompiled silently after a rename | host gate by IP version, documented SPIR-V names, `:hf8` operands in the ISA (chapter 10 §10.1) |
| cliloader source injection with stale dumps | no program matches, the run silently uses the built-in kernel | count the "Injecting source file" lines; re-dump after every plugin rebuild and per model (chapter 07 §7.1) |
| gtest kernel times on a dGPU | inputs read from host memory: times invalid | `OV_GPU_DISABLE_USM=1` or a device copy (chapter 05 E34) |

## 9.7 Checklist for starting the next kernel

1. Define one call: operation, dtype, shape, layout, mask, device/driver, build, timing API, cadence. Fix the reference kernel (binary).
2. Confirm that the comparison does the same work (kernel name, memory location, useful FLOPs and the real element count/padding).
3. Collect runtime evidence first: device time + geometry, SPILL/TPM, SIMD/GRF/SLM. Build a length/shape scan table, normalised by the expected growth, with the clock actually reached recorded for each run.
4. If the gap is several-fold, follow §9.1 from the top. Use a profiler tied to one question (chapter 07 §7.0).
5. Write a falsifiable prediction: "replacing this reader's gather with a block read lowers the time for the same bytes".
6. One change, controls in both directions, accuracy → performance. Confirm that the JIT constants, the final binary and the ISA signature before/after the change differ as intended.
7. Widen the performance gate: short/long, boundaries, shape variety, two cadences.
8. Leave the results, failures, coverage holes and reproduction commands in the project notes, together with the source hashes.
9. Product integration is a separate step: dispatch confirmation (census), accuracy gtest (including sharp inputs), SG16/other-architecture byte-identity, e2e.
10. If asm/native is needed, put chapter 08's checklist and a post-integration maintainability review into the plan.
11. For an fp8 (e4m3) kernel, also go through chapter 10 §10.9 (device gate, scales, layouts, conversions, masks, verification).
