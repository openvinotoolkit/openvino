# 06. Performance gap investigation: procedure and cases

## 6.0 Scope

This chapter is a kernel-agnostic guide to investigating a performance gap of an OpenCL kernel on Intel Xe GPUs in OpenVINO intel_gpu. It covers how to make a comparison trustworthy (§6.1), a reusable procedure (§6.4) and what each tool can and cannot answer (§6.5), and gives short cases (§6.2, §6.3, §6.6-§6.11). The cases come from attention kernels (prefill and decode, several head sizes, plain and paged KV cache) compared against a reference kernel or against the master build, on Arc Pro B70 (Xe2) and Arc A770 (Xe-HPG/DG2). Each case has four parts: the question, what was measured, what the evidence showed, and the lesson. The numbers belong to the stated device, clock and workload. The B70 cases ran on the product path; the DG2 case (§6.3) is a standalone kernel experiment. Do not splice their numbers into one time series or generalize them to other GPUs.

Tool commands and interpretation limits are in [chapter 07](07-profiling-tool-cookbook.md), inline vISA in [chapter 08](08-inline-visa-asm.md), lessons for new kernels in [chapter 09](09-general-lessons-for-new-kernels.md), benchmark discipline in [chapter 05](05-methodology-and-pitfalls.md), spill and ISA mechanics in [chapter 04](04-spill-isa-profiling.md).

| § | Case | Lesson |
|---|---|---|
| 6.2 | B70: several gaps between an attention kernel and the reference | Not one problem: a different cause per workload |
| 6.3 | DG2: a 24x prefill gap to a within-3% standalone gate | A ladder of single-change A/Bs; the scope limits of a standalone gate |
| 6.6 | lfm2.5-1.2b decode, branch vs reference build | Locate the gap with a per-step kernel census before kernel analysis |
| 6.7 | head-512 prefill ratio drifting with prompt length | Separate clock throttling (PL2) from a cache-size knee |
| 6.8 | short-prompt prefill slower at equal utilisation | Equal utilisation with more instructions means redundant work |
| 6.9 | KV-cache writer slower after a compiler upgrade | A private array in scratch, not register pressure; calibrate the probe, sweep every shape |
| 6.10 | decode gap growing with the prompt | Per-decode-token kernel time by subtracting two runs |
| 6.11 | diffusion model slower than master | Benchmark in the model's real run mode and variant |

## 6.1 The first step that makes a performance comparison trustworthy

Before optimizing a large gap, confirm that what you measure is really the comparison you intend.

1. **Confirm the kernel that actually ran.** Use the `OV_VERBOSE=4` dispatch census (a debug option: needs a `-DENABLE_DEBUG_CAPS=ON` build) or the cliloader kernel names to confirm which arm ran: the candidate, the reference, or a fallback implementation. If an op rejected by the candidate's applicability gate fell back to another kernel, that run is not a measurement of the candidate. Paths that swallowed a build failure are also caught by the dispatch census.
2. **Pin the GPU and the memory location.** On a 2-GPU system, check the OpenVINO device suffix and the VTune GPU BDF separately. The A770 experiments used OpenVINO `GPU.1` / `--device_suffix=1` and VTune target `0:3:0.0`. Unit-test inputs can default to `usm_host` on a dGPU. A 151.8 ms result with `usm_host` inputs had the PCIe path mixed in and was discarded; only results with the inputs copied to `usm_device` were used for comparison.
3. **Use the real native binary of the reference kernel.** An OpenCL source wrapper or an early `clBuildProgram` dump alone can miss a reference whose nGEN GEMM microkernel is fused only at final link. Confirm the final-linked binary and the kernel name. With the wrong binary, neither accuracy nor time is valid.
4. **Give both the same work.** Match input values and dtypes, shape, layout, op attributes (such as masking and causality), index ranges, subgroup/WG placement, warm-up, and enqueue cadence. If the two kernels actually processed a different amount of work or padding, compute that difference before comparing FLOP efficiency.
5. **Separate the kinds of time.** cliloader device kernel time, primitive pipeline time, and end-to-end first-token latency are different metrics. If the op is 10–15% of first-token latency, a 7% kernel improvement may show up as only about 1% in first-token. When there is a pre-pass, measure the main kernel time and the total time including the pre-pass separately.
6. **Fix the repetitions and the arm order.** With a small number of calls, do not trust a single mean. The B70 comparisons used a pinned 2800 MHz clock, several passes with low variance, and ABBA or independent re-measurement. The pin is not the clock: under a sustained load (long prefills) the PL2 power limit lowers it (§6.7), so sample `act_freq`/`throttle/reasons` and, for comparisons across sizes, pin below the limit. The DG2 standalone gate computed the candidate/reference paired ratio within the same round and checked the queued32 and wait-each cadences separately. Do not pass a threshold by rounding.

cliloader `-d -dv`/`-ko` confirms the executed kernels, launch geometry, and device time. A run can be host-bound, so do not confuse small device-time differences with end-to-end results. The execution environment and A/B rules are in chapter 05.

## 6.2 Case: B70, a different cause per workload

**Question.** On Arc Pro B70 (Xe2) an attention kernel was up to 8.11x slower than the reference kernel on some head sizes and paths, and its default f16 prefill configuration was 13% slower on the representative case. Is this one performance problem?

**Measured.** VTune GPU Hotspots, cliloader device time and runtime spill per workload; device-time A/B on identical inputs with an output check (MD5); B70 at a pinned 2800 MHz clock.

**Evidence.**
- *The profile only narrowed the direction.* On one prefill workload the kernel had occupancy 99.0%, XVE active 47.8%, stalled 52.2%; against the reference, SBID stall 59.1% vs 34.2% and barrier stall 10.6% vs 2.5%. That supported a dependency/barrier-wait hypothesis, but the collection had 0 stall PCs: even with source/DWARF mapping working, no source line or ISA instruction could be blamed. A V-operand prefetch tried on that hypothesis gave 388.04 → 381.54 ms (re-verification mean 381.17 ms, same output MD5), a small single-workload gain.
- *Head 72 (gemma-4 vision prefill, f16): the memory path, not spill.* The kernel was 8.11x slower than the reference. One head row was 144 B with a 2304 B pitch, but the host gate folded the width/pitch/base alignment conditions into a single `row_bytes % 64 == 0` test and turned 2D block IO off, although only the base alignment was violated. The loads fell back to 256 scalar gathers per subgroup per loop iteration. Relaxing the gate to the %16 rule and adding a base fixup (lower the base to a 64 B boundary, correct the x coordinate and width) gave 6.96x; processing only the `ceil(head / DPAS K)` depth tiles the head needs instead of the maximum head size (8 → 5 tiles) gave another 1.33x. Device time went from 9,570,971 to 1,030,869 ns (9.28x), 1.14x faster than the reference. 256 GRF removed the 2688 B spill but was 47% slower (9.57 → 14.12 ms): fewer resident threads made the scalar-gather path even more expensive. The spill disappeared as a side effect of the block reads, so it was not the root cause.
- *Default f16 prefill (llama-3.1-8b, q = 4096): spill and tile as a pair.* Reference 1,930,454 ns, default 2,181,376 ns (13% slower). 256 GRF together with a larger tile and a re-matched WG key/query placement: 1,796,200 ns, 7% faster than the reference; first-token latency 466.98 → 462.85 ms. Turning on 256 GRF alone does not win.
- *u4 KV cache, head 64, mixed prefill/decode (gpt-oss).* The cache rows could not take the 64 B 2D block path and scalar gathers increased; a whole-page read plus a tile adjustment gave 3.92x, 6.3% faster than the reference.

**Lesson.** The workloads had different causes (an over-strict legality gate, a spill/tile trade-off, a cache-row layout). GPU Hotspots active/stalled/occupancy choose the next experiment; with no stall PCs, or with addresses not mapped to the exact zebin, do not conclude an ISA/source-level cause. Do not use 256 GRF or spill bytes as the sole objective. Adoption is decided by a device-time A/B on the same input plus correctness. Not proven: that the same tile is best for every shape and model.

## 6.3 Case: DG2, from a 24x gap to a standalone 3% gate

**Question.** On Arc A770 (Xe-HPG/DG2, SG8), an OpenCL paged-attention prefill kernel (f16, head 128, Q/KV heads 32/8, seq 4096, no past tokens, causal, uncompressed cache, one subsequence) was far slower than the reference. Why, and can a single kernel without a separate pre-pass reach the reference?

**Measured.** cliloader device kernel time with `usm_device` inputs and ABBA (the host library was a Debug build; the Release re-measurement was not completed); VTune 2026.4 GPU Hotspots and source-analysis with GTPin (driver 26.27.39122.14, GPU pinned by BDF); IGC ShaderDump + ocloc + iga64; then runtime source injection and a standalone native-kernel harness for the diagnostic and acceptance A/Bs. `__builtin_IB_read_cycle_counter` phase probes and component microbenchmarks only generated hypotheses. GTPin needed `AMPLXE_MORE_GTPIN_OPTIONS='-allow_sregs 1'` to produce real events (without it some runs gave "kernels not found" with exit 0), and the reference's fused native needed a profiling-only binary copy with the ELF symbol size fixed (its `st_size` was smaller than the fused `.text`). The accuracy gate passed from the start, so the gap was a performance problem.

**Evidence.** The first controlled ABBA gave 110.42–113.27 ms vs about 4.616 ms (about 24x); a later run gave 126.74 vs 4.543 ms (27.90x). These come from different runs. The steps below are matched A/Bs whose shape, harness and arm differ per step (product build → source injection → standalone harness), so do not add them up.

| # | Evidence or change | Result → next step |
|---:|---|---|
| 1 | VTune: XVE active 15.6% vs 44.2%, stalled 81.8% vs 55.6%, occupancy 47.9% vs 49.7–49.8%, XMX active 2.0% vs 24.4–24.5%, L3 read 246.86 vs 783.61–857.93 GB/s; runtime spill 7,872 B vs 0 B | Execution units and DPAS underused, large scratch; occupancy cannot explain the gap and the L3 number alone does not prove saturation → read the ISA |
| 2 | ISA: dominated by scratch fill/reload; V was lane gather + packing, K was already a 32 B dword block read | Corrected the early "K and V are both gathers" guess → A/B the unroll and each reader separately |
| 3 | Limit the unroll of the two inner loops | 126.8 → 57.6 → 51.0 ms, spill 704 B: spill/reload was more than half of the time |
| 4 | V boundary check moved outside a full-tile guard, 64 B row reads | 51.0 → 28.2 ms, V sends cut to 1/4 |
| 5 | K full-tile guard | 28.2 → 19.0 ms at the same send count (dynamic goto/join −85.8%): 33% from control flow alone |
| 6 | Turn off an option that kept an extra output accumulator live (standalone) | 18.9 → 11.8 ms, spill 1,376 → 0 B |
| 7 | GTPin BB latency + load ablation: V loader 49%, K loader 28% of BB cycles | About 70% was operand load (16 loads of 32 B per key row + word-mov VNNI packing) |
| 8 | Tile-major K/V relayout pre-pass (one 256 B block read per operand) | 11.8 → 5.1 ms |
| 9 | Tile/GRF sweep → a 256 GRF tile | 5.1 → 4.25 ms vs reference 4.52 ms; further sweeps gave diminishing returns |
| 10 | Length scan: 10–30% slower than the reference at seq 128–1024, pre-pass 44–47 µs | Short lengths and the fixed pre-pass cost became the problem → no pre-pass, no reference fallback |
| 11 | One raw kernel: original K/V read and packed inside the kernel, vISA inline assembly fixing message order and operand mapping (chapter 08), GRF allocation left to IGC | Per-head, per-length geometry policy |
| 12 | Gate matrix | PASS within the scope below |

The short-length causes were tested one at a time and mostly refuted. Skipping tail work gave only a partial gain and made long lengths worse. Changing only the enqueue cadence (wait-per-call vs 32 queued) showed that the large delay under wait-per-call was not normal hot-loop latency, but 512/1024 stayed about 10% behind. Occupancy at seq 128 was 21.7% vs 42.6% (a wave shortage) but identical at 512/1024, so those lengths had a different cause. Swapping only the DPAS/DPASW opcode gave 222.60 vs 222.63 µs. The reference's final ISA showed that it also packs operands, through a single SLM buffer with barriers, with no separate pre-pass. Raw cooperative staging lost to a spill explosion, added packing cost, or more barriers; the turning point was a different grouping of the native load messages, which changed the compiler's transpose lowering. The residual 1–5% defects were latency/scheduling differences, not functional defects: an improvement on one shape hid a new defect on another, and each head-count expansion brought new blockers.

Gate scope:
- A770, device-USM inputs. The control was the reference's final-linked native binary; wrappers or early-compile binaries lacking the fused GEMM were not accepted.
- Same-round candidate/reference paired ratio from OpenCL device events, not the ratio of separate medians. queued32/gap0 and batch1/wait-each/gap200 µs were measured separately, serially, with stated warm-up and repetitions.
- Output poisoned with NaN, every row/channel compared against a CPU double reference, `maxabs < 1e-2`, accuracy failures stopped before timing. The stress input matched the logit distribution of the product test fixture but not its fp16 bytes, so an accuracy gate on the product fixture is still needed.
- Input range: f16, equal K and V head sizes, causal paged prefill, no past tokens, uncompressed cache, page block 16, the 32 multiples of 16 from 16 to 512. 24 head sizes were verified mainly at Q/KV = 2/2 only; the head-count matrix was checked only for some sizes. Not every padding, subsequence arrangement, feature, or cache format is covered.
- Gate `candidate <= reference × 1.03`, the approval criterion of that experiment, not a default tolerance for every kernel. 2,642 PASS records matching the policy and source hash, 2,434 unique conditions; the slowest passing condition was head 128, Q/KV 16/2, seq 65, queued32: 10.8975 / 10.616 µs = +2.6234%.

The gate is kernel-only. Product integration, confirmation of the actual dispatch, the product accuracy gate, end-to-end measurement, and SG16/B70 regressions are separate steps. Neither this kernel nor the earlier pre-pass prototype became the product path; the product uses a separate OpenCL kernel without inline assembly, and the 3% result does not transfer to it.

**Lesson.**
- Chain bottleneck candidate → prediction → one change → bidirectional A/B. The executed ISA, not the selected source path, corrected the hypothesis (step 2).
- A pre-pass that wins at the representative length can lose at short lengths: scan lengths before calling a result done.
- Close a gate by freezing the candidate first, then require that it never once exceeds the threshold over every boundary length × cadence. Treat head size and head count as independent axes.
- Discard every "good time" that came from a wrong result; verify the full output of every candidate before timing.
- Failed candidates left rules: 256 GRF can lose by reducing resident threads; prefetch or SLM double buffering added on rationale alone got slower; a producer/consumer tile-bound mismatch read unwritten SLM (NaN/Inf); control flow near synchronization/SLM that looks uniform in the source still needs re-verification; record failures whose cause is unclear and do not generalize them.
- A standalone gate proves only its matrix; state the scope with the result.

## 6.4 A performance investigation procedure reusable for other GPU kernels

1. **Define the performance problem as one exact call.** Fix the operation, the actual dispatch, shape/layout/dtype, op attributes, data placement, device/driver, build, timing API, and execution cadence.
2. **First confirm that the measurements are comparable.** Check the correct native competitor, source/hash, the executed variant and GPU, warm/cold state, host/device memory, and identical useful work. Mark whether the problem is on the real product path or in a standalone probe. When the comparison is a branch against a reference build, diff the per-step kernel sequence and the host-API census before any kernel analysis; a difference of base (a missing upstream commit) is a suspect too (§6.6).
3. **Gather runtime evidence at low cost.** Save device time and geometry, SPILL/TPM, SIMD/GRF/SLM, and report the call count and min/median or the paired ratio. Occupancy is part of explaining utilization, not a verdict on speed.
4. **Tie each profiler to one question.** GPU Hotspots answers "where does stall/underuse show up", ISA answers "which memory/DPAS/control instructions are actually there", and GTPin answers "which events occur at the exact native PC/basic block". If the question and the tool output do not match, do not add a heavier profile.
5. **Make the single most plausible cause falsifiable.** Instead of "memory-bound", record a prediction such as "replacing this reader's lane gather with a 64 B block read lowers device time at the same bytes read". Also set up the needed controls, such as a bit-identical/no-op arm.
6. **An A/B differs in one change only.** Avoid double changes such as changing only the source and missing the compile flags. Confirm, before and after, that the actual JIT config, final binary, and ISA signature changed as intended.
7. **Check the accuracy of a fast kernel first.** Check every output row/channel, NaN/Inf, tails, partial tiles, and dynamic/padded layouts. Confirm that the test data does not hide input-read errors.
8. **Widen the performance gate.** Check sequentially not only the long representative model but also short/long, boundary, odd tail, multiple head counts, and execution cadences. Report the experiment harness, the product dispatch, and end-to-end as different stages of proof.
9. **Leave the results reproducible.** Record measured/predicted, device/driver/clock, options/JIT constants, source/native hash, the exact comparison arms and commands, warm-up/repetitions, failed/excluded runs, coverage holes, and the next conditions.
10. **If the ratio changes with problem size, separate the clock from the kernel first.** Sample the actual clock and the throttle reasons during the run; repeat the size sweep at a fixed clock below the power limit; normalise time by the expected growth and look for a knee, then for a working set that crosses a cache size at that knee. Falsify reuse hypotheses with value-preserving changes (order, prefetch) so a bit-identical output check covers correctness (§6.7).
11. **Serialize GPU measurements.** Do not overlap separate benchmarks, compiler dumps, or VTune/GTPin collections on the same GPU. Create new tag/result directories, and if overlap or a wrong arm is suspected, discard that run and re-measure under clean conditions.

## 6.5 Questions the performance tools answer

| Tool | Good question | What that tool alone cannot tell |
|---|---|---|
| cliloader / CLIntercept | Which kernels actually ran how many times, and what are the device event time/dispatch geometry? | Overall end-to-end latency, source-level cause |
| VTune GPU Hotspots | Which candidate do the GPU active/stalled/occupancy/XMX/memory metrics point to? | A specific source line/instruction when there are no stall PCs; converting stall ratios directly into wall time |
| VTune source-analysis + GTPin | At the exact native PC/BB, where are load, latency, and instruction events concentrated? | The exact latency of the product native when the mapping/trace is incomplete or the instrumented scheduling changed |
| IGC ShaderDump / ocloc / iga64 | What are the memory messages, DPAS, spill/scratch, and control flow in the ISA the compiler produced? | Execution frequency, cache hits, latency hiding, device time. Cross-check offline ISA against the runtime build first |
| component microbench | What are the approximate ceilings and message costs of DPAS/load/SLM/ALU on that device? | Whether the whole kernel is limited by the same bottleneck |
| phase cycle counter | In one diagnostic build, how do the relative costs of the kernel's phases look? | Uninstrumented acceptance timing after the instrumentation changed the ISA and scheduling |

The exact commands, environment variables, collection modes, and failure cases of each tool are in chapter 07. Interpret every timing result only after correctness and confirmation of the actual dispatch. Spill bytes, instruction count, bandwidth, and occupancy are independent clues. A conclusion that a change in one of them caused a speed change must be supported by a matched device-time A/B.

## 6.6 Case: branch vs reference build decode gap (lfm2.5-1.2b, B70)

**Question.** Why was the branch's 2nd-token latency slower than a reference build (master plus a host-cost PR) for lfm2.5-1.2b (INT4 weights, u4 KV cache): +3.5%/+2.7% on the B70 Linux box, about 20% reported on a Windows B60 machine?

**Measured.** An LD_PRELOAD shim that recorded every `clEnqueueNDRangeKernel`/`clFinish`/`clFlush` with timestamps and kernel names; the cliloader `-h` host-API census; cliloader device time; controls on both arms; a run pinned to the E-cores.

**Evidence.**
1. *Per-step census first.* Splitting the stream at syncs and taking the most common decode step gave 196 kernels (branch) vs 184 (reference). The difference was 12 `rms_gpu_bfyx_opt` kernels: the per-head q/k RMSNorm of the 6 attention layers, which the reference folds into `rope_opt`. The host-API census per token was otherwise identical (same `clSetKernelArg` count) plus 2 extra `clFlush` per token.
2. *Name the mechanism, then control both sides.* The reference had the upstream `FuseRMSRoPE` pass (option `GPU_ENABLE_RMS_ROPE_FUSION`), which the branch base predated. The reference with the option off reproduced the branch's kernel sequence exactly; the branch with the pass ported and its own decode attention kernel off reproduced the reference's MD5 exactly. Only then was the fusion credited (about +0.04 ms per token).
3. *Split the remainder by kernel.* With the fusion on both sides, only the decode attention kernel differed: 20.9-22.7 us vs 14-20 us per call. It ran 8 workgroups per partition (8 KV heads, M = 4, 8 subgroups) and was latency-bound; 16 subgroups made it 0.45-0.51x.
4. *Test the platform hypothesis.* "Windows is host-bound, so extra kernels cost more" was checked by pinning the run to the E-cores (decode became host-bound at 3.4 ms per token): the branch was only 1% slower, so host-boundness alone does not explain 20%. The Windows magnitude stayed unexplained; the control switches for measuring it there were handed over.
5. *Side effects are part of the result.* The upstream fused rope uses a 2-work-item workgroup and made a 1024-token prefill 0.36 ms slower (q 121.5 vs 71.8 us per layer) while a 32-token prefill got 0.2 ms faster; this was reported, not changed.
6. *Pre-existing failures need a one-variable control.* 13 test failures matched the failed and skipped sets of a test binary built from the pre-change source, which is what made them pre-existing.

Result: after the rebase and 16 subgroups the branch is 1.3-1.8% faster.

**Lesson.** For a branch vs reference build gap, diff the per-step kernel sequence and the host-API census before any kernel analysis; a missing upstream commit in the base is a suspect. Credit a cause only when both controls reproduce it (reference without the feature = branch, branch with the feature = reference). Test a platform hypothesis by forcing the condition instead of assuming it.

## 6.7 Case: ratio drifting with prompt length (head-512 prefill, gemma-4, B70)

**Question.** A head-512 paged prefill kernel was 0.644x the reference at 8K keys but 0.694x at 32K (gemma-4-e2b; gemma-4-26b 0.730x → 0.743x), and every tile tried showed the same shape. What moves the ratio?

**Measured.** Prompts cut from one 32K text (8.1K to 33.4K tokens in 7 steps), per-call time divided by keys²; a 5 ms sampler of `act_freq` and `throttle/reasons`; length sweeps at the "2800 MHz" pin and at a fixed 1800 MHz; VTune overview at the fixed clock (needed `dev.xe.observation_paranoid=0`); value-preserving prefetch variants with bit-identical output checks.

**Evidence.**
1. *Locate the knee.* Both kernels rose from 16K-20K at the "2800 MHz" pin. One KV head's K+V (2 KiB per token) outgrowing the 24 MiB L3 (12K tokens) fit, but was only a hypothesis.
2. *Falsify the cheapest reuse hypothesis.* If concurrent workgroups thrash L3, putting the 8 heads of a KV group into the same wave should cut the misses 8x. It was 4-7% slower at every length and the knee stayed: not reuse.
3. *Check the clock, not the setting.* `pl2` held the GT at 2133-2167 MHz for most of a 32K run, rarely at 8K. Pinned at 1800 MHz (0 `pl2`), the reference was flat, the kernel still had a +9.6% knee, and the ratio drifted exactly as before: the clock slowed both, the knee alone moved the ratio. A gap between two kernel variants (6-10% at 32K) vanished at the fixed clock too.
4. *Profile at the fixed clock.* L3 miss 3% → 18%, Send stall 20% → 30%, DRAM read 64 GB/s (far under peak), L3 read per call = the computed one read per workgroup. The reference read 2.8x more from L3 without stalling. Reading: miss latency on the V reads, not bandwidth.
5. *Prove the latency reading with a value-preserving switch.* An existing V prefetch flattened the knee but cost 14% at 8K. Prefetch to L3 only cost the same as L1+L3 (not L1 pollution); 4x fewer demand messages for the same lines was slower (not the message count); the prefetch stride decided it: 64 / 128 / 256 B = +17.0 / +4.4 / -0.5% at 8K. Cost = line requests; the L3 line is 256 B.
6. *Adopt the narrow form, measure where it does not apply.* One request per line, L3 only, head 512 only: -0.4..-1.6% at 2K-8K and -11.2% at 32K at 1800 MHz, flat time / keys² from 12K, ratio flat at 0.61-0.63x; at the 2800 pin with PL2, 32K 111.8 → 100.1 ms and TTFT -1.3..-1.9%. At head <= 256, where one KV head's K/V fits L3, the same prefetch was 1-5% slower and is kept off.
7. *Verify cheaply because nothing changes value.* 173 test outputs bit-identical with the switch forced on and off at every head size; failure sets unchanged. A 4K TTFT +0.8% was arm order (reversed: +0.4% / 0.0%; kernel -1.2%).

Not proven: other Xe2 devices; why the reference hides its misses.

**Lesson.** When a ratio changes with problem size, separate the clock from the kernel first: sample the clock actually reached and the throttle reasons, repeat the sweep at a fixed clock below the power limit, normalise time by the expected growth, then look for a working set that crosses a cache size at the knee. Falsify reuse and latency hypotheses with value-preserving changes so a bit-identical check covers correctness, and cost a prefetch in line requests.

## 6.8 Case: slower at equal utilisation (short-prompt prefill, qwen3-8b, B70 1800 MHz)

**Question.** A paged prefill kernel (head size 128, same workgroup as the reference) took 24.7 against 12.6 us per call at 32 tokens and 253 against 214 at 1K, level from 4K. The gap had been called a fixed cost. Is it?

**Measured.** VTune overview at 1K for both kernels; a hand count of the work per workgroup; cliloader per-call time; bit-identical output checks plus a deliberately wrong bound as a negative control.

**Evidence.**
1. *Same efficiency, more work.* XVE active 63.3 / 63.7%, XMX busy 57.8 / 59.1%, the same stall mix, but XMX instructions 2.49 G against 1.85 G (+35%) and ALU instructions +37%: the kernel computed something the reference skips.
2. *Count the work by hand.* At 1K with 128-query × 256-key workgroups, the diagonal tile was computed whole and masked afterwards; keys past the workgroup's last query were 1.25x the needed key rows.
3. *Skip exactly-zero work.* A workgroup-level bound: 32 tokens 24.4 → 16.9 us, 1K unchanged (253 → 247). A subgroup-level bound: 14.1 / 216 us. 186 test rows bit-identical; a bound 16 keys early fails exactly the 11 prefill rows at head size >= 128.
4. *Breadth before the default.* The same skip cost head size 64 6.8% at 4K and the f16 mixed prefill/decode stage 4.7% at 8K (the uniform branch costs every tile, the saving is on one), so it ships for prefill at head sizes 128 / 256 / 512 only.

**Lesson.** Equal utilisation with more instructions of one type means redundant work, not scheduling: compare per-type totals (XMX, ALU, Send) against the reference before reading the stall mix. A skip is a branch that every tile pays; measure it per configuration and length before a default. A second gap in the same session (f16 mixed stage, 1,465 against 522 us per call) added two rules: bound a candidate with the ideal layout before tuning (a token-major cache layout gave 441 us), and remove a confound shared by both arms before attributing the rest (removing a code path that an f16 cache does not need moved both arms by ~10%, 406 / 401 us; part of the apparent gap had been that code).

## 6.9 Case: a compiler upgrade regressed a writer kernel (B70 1800 MHz)

**Question.** After the IGC 2.36 → 2.41 upgrade, the KV-cache writer kernel (u4, token-major cache) in prefill went from 0.75-0.86x master's writer to 1.3-1.6x (qwen3-8b 8K 322 vs 224 us), with `TPM=576` on every head size; master's kernel had none. Why?

**Measured.** The baseline re-measured under the installed driver; a runtime IGC dump of the kernel (`NEO_CACHE_PERSISTENT=0`; it sits in a batch with other kernels); offline splice + ocloc variants (no build); a standalone probe calibrated against cliloader; a per-row cache dump comparison.

**Evidence.**
1. *Re-measure the baseline.* Same numbers as the day before: the task was still needed.
2. *Name the memory.* `//.private memory size 576`, no `//.spill size`; `*_optimized.ll` keeps one `alloca [2 x [9 x half]]`. A private array, not register pressure, so 256 GRF and IGC knobs were tried once and changed nothing.
3. *Attribute with variants.* Reshaping one array split the slot into two (1216 B); dropping one helper left the other's 576: two helpers, one merged slot. Static indices in both removed it.
4. *Calibrate the probe before trusting it.* A 512-block prefill dispatch in the probe matched cliloader (313 vs 322 us before, 168 vs 172 after); its decode times were about half the real ones and small ratios did not carry over.
5. *Sweep every shape after the fix.* Head-256 decode got 7% slower than with the scratch. A timing-only ablation (stores removed) put the cost on the store tail: 16 partitions writing the same 128 B rows in the same order. Rotating the start row per partition fixed it; the same rotation cost 3-8% at head 128 / 512, so it is gated to head 256.
6. *Prove bytes, not tolerance.* The basic gtest passed two deliberately broken writers; the per-row cache dump comparison caught both and showed the fix identical.

Result: prefill 0.49-0.77x master, decode at or below master except head 256 (+3-4%, a store-sector floor; chapter 02).

**Lesson.** After a compiler upgrade, read `TPM=`/`SPILL=` and the dump before tuning: a private array in scratch is not register pressure, so GRF modes and compiler knobs do not fix it; offline variants attribute it without a build. Trust a standalone probe only where it matches the real dispatch. Sweep every shape after a fix, and judge a writer by its bytes, not by a tolerance test.

## 6.10 Case: decode gap growing with the prompt (gemma-4-26b, B70 1800 MHz)

**Question.** Daily logs showed gemma-4-26b's 2nd token at 0.99x master for 278 tokens and 1.13x for 133K. Where does a decode gap that grows with context come from?

**Measured.** Both arms under one clock, interleaved, with CPU load logged; two cliloader runs at 32K that differ only in the number of generated tokens; runtime knob sweeps (needs a build with the debug knobs compiled in; the default build compiles them out); a standalone probe with a 256 MB fill between launches; ocloc ISA comparisons; end-to-end runs with a valid oracle; a negative-control build.

**Evidence.**
1. *Reproduce the trend with both arms under one clock.* Branch/master 0.985 → 1.126.
2. *Per-decode-token kernel time.* Two cliloader runs at 32K, `-ic 1` and `-ic 129`, subtracted per kernel family and divided by runs × 128. Everything matched except the head-512 decode attention call (712.8 vs 441.9 us); the sliding-window layers were faster than master. The dispatch line gave the cause directly: `GWS dim 1 / LWS dim 1` = 16 head groups = M = 1, i.e. at KV group 8 each KV page is read 8x per KV head.
3. *Knob sweep before code.* Larger M at 128 / 256 GRF (spill and all): amortization wins, registers are the limit.
4. *Standalone probe as the bench.* With the 256 MB fill it reproduced the in-model per-call times (679 vs 714 us at M = 1, 630 vs 624 at M = 8), so every variant was timed and checked bitwise without rebuilding the plugin.
5. *Data-movement-only changes, one at a time,* each bitwise identical to the baseline on all 177 probe cases: spill 17.7 KB → 0, then the unprefetched per-chunk V `comp` load turned out to be the short-context latency item. The resulting bit-identical low-register layout runs M = 8: 712.8 → 161.5 us per call at 32K.
6. *Every shape the rule touches.* The probe benched all capped decode shapes of the daily models (u4 and i8), which found and excluded a head-64 / i8 short-context loss; unchanged shapes were proven ISA-identical with ocloc.
7. *Model checks with a valid oracle.* End-to-end on all switched models with `--disable_prompt_permutation` and only prompts whose MD5 is stable inside each arm; one +1% short-prompt reading went away when re-measured interleaved with `-n 5`.
8. *Tests that can fail.* New u4 decode rows plus a negative-control build (a swapped store, a dropped zero-point bias): only the sharp-distribution stress rows failed, so those are the rows that guard the path.

Result: 2nd token 0.84-0.99x master over 278-133K tokens (was 0.99-1.13x); the other switched models 0.99-1.00x at short and 0.80-0.96x at long prompts against the branch before. Not proven: the i8-cache shapes were measured on the probe only.

**Lesson.** Get per-decode-token kernel time by subtracting two runs that differ only in the generated token count, and read the dispatch geometry before guessing. When a decode gap grows with context, check how often each KV page is read per token. A standalone probe is a valid bench only after it reproduces the in-model per-call times; keep changes data-movement-only so bitwise checks cover them, and keep a test that a negative control proves can fail.

## 6.11 Case: benchmarking in the model's real run mode (stable-diffusion-3.5, B70 1800 MHz)

**Question.** SD3.5-large-turbo's transformer step was 119.22 vs 114.13 ms (+4.5%) against master while flux and SD1.5 were faster. Where is the gap, and what must the bench measure?

**Measured** (all MEASURED). One `cliloader -d -dv` run per arm of the daily command on the master and branch installs; the model's dumped kernel sources (`OV_GPU_DUMP_SOURCES_PATH`); a microbenchmark in the model's mode swept with env overrides of one build; end-to-end runs of the other affected models; output checksums; one transformer call on identical inputs against the CPU plugin in f32.

**Evidence.**
1. *Attribute in one run per arm, with the rest of the model as the control.* Transformer SDPA 468.8 vs 603.1 us × 912 calls; 134 us × 38 layers = 5.1 ms per step = the whole end-to-end gap, and the sum of every other kernel 2712.6 vs 2715.2 ms. One kernel, no further suspects.
2. *Find the stage the model really runs.* The model is dynamic (llm_bench without `--static_reshape`) and SDPA is not in `primitive_inst::use_async_compilation()`, so no static kernel is ever compiled: the shape-agnostic kernel serves every call on both arms. Every tiling rule keyed on a static size is out of reach, and the reference also runs its dynamic-shape configuration. At the SD3.5 shape the reference takes 450.7 us dynamic and 361.7 static; a static bench would have measured a different gap.
3. *Bench in the model's mode* (dynamic Q and K, non-causal, no mask, 1/1024-resolution data) over 17 head-64 shapes, then the other models of the same head size: a 32 × 32 subgroup tile at 256 GRF with loop changes beat the existing table on all of them and was 0.60-0.83x the reference from ~300 tokens.
4. *End-to-end runs of the other affected models found what the bench did not.* llama-3.2-1b on the SDPA attention backend got 5.1% slower at 4K. Its dumped jit showed a non-causal compile with a mask input: the prompt is causal through a mask tensor, so every key tile is computed and a q × k mask streamed (7.9 ms per layer at 4K against 1.2 ms with the causal flag). There every tile other than the old table was 1.06-1.21x it. The rule was split by an op-level property (whether a mask input exists): masked stages keep the table with the loop changes (0.69-1.00x on every masked shape).
5. *Prove the code is what was measured.* After hard-coding, every bench case's output checksum equals the swept side's, the off switch reproduces HEAD's bits, and the head sizes not touched are bit-identical.
6. *Accuracy with an oracle that can see it.* The generated images of any two arms (master and the old branch included) differ by PSNR 17-20 dB, so one transformer call on identical inputs against the CPU plugin in f32 decided it.

Result: SD3.5 step 108.8 ms (0.954x master, 0.913x before), SD1.5 0.911x master, the SDPA-backend 4K prompt back to 1.00x. The VAE's one-head head-512 attention (the table spilled at 128 GRF) followed the same route: 865 → 420 us per call (bench), VAE decode at 1024 × 1024 281.9 → 278.1 ms; gemma-4-e2b on the SDPA backend (masked head-512 layers) 4K TTFT 0.949x.

**Lesson.** Attribute an end-to-end gap in one profiled run per arm, with the rest of the model as the control (kernel delta × calls = end-to-end delta). Before sweeping, read the stage and the variant the model really runs (a dynamic model may only ever run the shape-agnostic kernel; causality may arrive as a mask tensor), bench exactly that, and key rules on op-level properties. Choose an accuracy oracle that can see the change: here the generated images of any two arms, master included, differed by PSNR 17-20 dB.
