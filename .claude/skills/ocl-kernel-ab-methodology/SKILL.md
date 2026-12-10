---
name: ocl-kernel-ab-methodology
description: Playbook for proving and measuring changes to OpenCL/DPAS GPU kernels in OpenVINO intel_gpu - offline proof levels (L0 text, L1 tokens, L2 ISA grade, jit set, built binary, output checksum), proof recipe per kind of change, A/B attribution with both controls, negative controls, oracle design, benchmark and performance-claim discipline, environment pitfalls. Use when A/B testing, proving behaviour preserved, bisecting a kernel failure, claiming a speedup, or reviewing kernel results.
---

# OCL kernel A/B, attribution and benchmark methodology

Source: `src/plugins/intel_gpu/docs/ocl_perf_guide/05-methodology-and-pitfalls.md` (ch05). Investigating an unexplained gap: `ocl-kernel-performance-investigation` (ch06). Tools: `xe-profiling-tools-cookbook` (ch07).

## 0. Working style (ch05 §5.1)

- Builds, full gtest sweeps, source/tensor dumps and benchmarks on shared hardware run only after approval; approve workload, budget, arm order, warm-up and repetitions per run.
- Propose every run as an exact command block with predicted values.
- Plan -> approval -> implementation. Record out-of-scope findings in a known-issues list; do not fix them in passing.
- One change per A/B. No "faster" without a measurement and its methodology (hardware / clock / repetitions / metric, MEASURED vs ASSUMED).
- Code comments keep a short why; measurements, derivations and history go in the PR description.
- Do not edit a running script (bash resumes at the old byte offset): check `ps -eo pid,etime,args` first.

## 1. Kind of change -> proof (ch05 §5.2.6)

| Change | Proof |
|---|---|
| Behaviour-preserving `.cl` refactor | L0 / L1 / L2 over all dumped configs; where L1 / L1' differ, grade A alone is no proof (add an exact ISA or bitwise output comparison); extracted helpers must be `always_inline` (plain `inline` changes the whole kernel's ISA, §5.6 #17) |
| Kernel bug fix | Only the target configs may leave grade A |
| Host-only change | New source dump -> jit-set comparison (+ L1) + gtest result-set diff; only the intended transitions |
| Adding a test | On the code before the fix the negative control FAILs as predicted |
| Behaviour / performance change | A/B differing is expected: measure it; prove only that untouched configs are unchanged |
| Value-preserving default with a gate | Bitwise output dumps identical for off / default / each bit forced on every config; then a temporary broken variant as a **two-sided** control: the default changes exactly the rows it covers and no gated row, forcing the switch changes the gated rows too |
| Data-movement-only change | Outputs bitwise identical on every case; configs that do not switch compile to identical ISA (only IGC's source-hash `mov null` lines may differ) (01 §8.4, 06 §6.10) |
| Skip of exactly-zero work | All rows bit-identical, and a deliberately wrong bound fails exactly the rows that run the path (06 §6.8) |
| Producer change (a writer kernel) | Dump the produced bytes per row; two runs of the same binary identical first, then compare; a deliberately broken writer must change the bytes (§5.6 #45, 06 §6.9) |

- "Identical to the reference" = gtest result-set diff (including SKIPs) against the reference run's logs.
- Negative-control test groups (feature switched off) must FAIL; a PASS means the suite does not observe the feature.

## 2. Offline proof levels (ch05 §5.2.2-§5.2.5)

- **L0** embedded text (comments/indentation stripped). **L1** `clang -E` token list per dumped config (not a string: `const int` != `constint`). **L1'** front-end IR (tautology for token-identical text). **L2** `ocloc -device bmg` ISA metrics: grade A = matching metrics, not identical ISA (operands, immediates and order are not compared; identity needs an exact disassembly comparison); B heavy ops identical + no scratch increase + inst ±0.5% (needs a measurement); C anything else.
- Also: cross-dump ISA, jit-set multiset, built-binary check (`.inc` + plugin `.so` + statically linked `ov_gpu_unit_tests`; false negative during linking), offline compile for a device you lack (`-device dg2` / `arl-h`, not execution), output checksum (hard-coded default == swept config, off switch == HEAD bits).
- Workflow: freeze a snapshot (never overwrite it), reference by explicit SHA (never `HEAD`), 0 base mismatches when indexing dumps, rerun the tool's self-test (negative controls must DIFF) after changing it, built-binary check only after the build finished.
- False-proof traps: strip the appended `/* Build Log ... */`; `grep spill` is meaningless (`-abortOnSpill` in every .asm) - read zeinfo `*scratch*/*spill*/*private*` and `numGRF`; a `sync` ± alone gives C and clears if send/dpas/math/load/store/CALL did not move and no barrier was added; `disable_mid_thread_preemption` flips at IGC's ~600-inst threshold; synthetic single-macro variants are valid only without host-dependent jit; compile with the kernel's runtime build options (`-device xe2` is the lnl-m iGPU).
- ocloc output matched the runtime IGC dump (dpas, send, inst, hash), **except spill** (§5.6 #9).
- Knob A/B without a rebuild: dump one kernel (`OV_GPU_DUMP_SOURCES_PATH=./ OV_GPU_MAX_KERNELS_PER_BATCH=1`), edit its jit `#define`, `ocloc compile`, `iga64 -d` (ocloc splice, §5.2.5).

## 3. Attribution (ch05 §5.4, §5.6)

1. One difference per A/B; a provably no-op toggle (byte-identical ISA) is a good control. If a failure appears only in long runs, the execution context is the variable: compare sweep vs sweep.
2. A heterogeneous failure list is evidence: diff the failure **sets** across configurations first.
3. Check that the control is real: a fallback that cannot read the new data is not a control.
4. Run the negative control before the fix: it shows the gap between prediction and reality first.
5. A metric that moves is not the metric that matters (spill 2688 -> 0 yet 47% slower; occupancy % inversely correlated with speed). Validate static models on the device.
6. Producer before consumer: run the same test on another backend and check the data producer first (§5.6 #1).
7. Match the work before comparing efficiency (§5.6 #7); fewer iterations != proportionally less time (#6).
8. After setting a knob, read every derived parameter back from the dispatch (LWS/GWS/SLM, #30). State the data type the model uses and measure each type (#31).
9. Branch vs reference gap: diff the per-step kernel sequence and host-API census first (#29); attribute against the same branch before the change (#33).
10. Record the measurement, not an unanalysed explanation (#51).

> **Case (attention kernel, hardware not recorded, MEASURED):** a full functional sweep died with `CL_OUT_OF_RESOURCES` on one large case; run alone with a feature toggle off it passed, which looked like proof against the feature, but run alone with the toggle on it passed too: the variable was inside vs outside the sweep (suite-level GPU memory pressure), and correct code was very nearly "fixed".

## 4. Oracle design (ch05 §5.4, §5.5.1, §5.6)

- In a chained network only the first layer has identical inputs; compare its error to the output dtype ULP (f16 ~4.9e-4 relative). Self-check: an output range that depends only on identical inputs must be bit-identical.
- Classify the toggle: "no change" from a bit-preserving toggle is no evidence; an order-changing toggle moving a chaos-sensitive metric is a re-roll.
- An e2e text metric (WWB, ±0.05) is not a kernel gate; use per-op tests against an exact reference.
- gtest tolerances are loose: equivalence evidence is L1/L2, ISA and jit set; diff gtest result sets. Compute whether the tolerance would accept an all-zero output (§5.6 #19).
- Data that hides errors: smooth random inputs (use a gain), degenerate LCG data (`range*resolution` a power of 2 <= row length -> identical rows; replay offline, #20), output buffer not reset (NaN-poison fixture).
- Equivalence without new golden: a run split in two == a single run. Exhaustive integer models of index logic where feasible (#21).
- A PASS is not evidence your kernel ran: dispatch census (`OV_VERBOSE=4`, `Enqueue stage <kernel>` >= 1); SKIP or fallback is not success.
- Real-model output oracle: llm_bench `--disable_prompt_permutation`, only prompts whose MD5 is stable in each arm, every other kernel identical; needs a positive control and a reference-vs-reference run first (§5.5.1).
- In an amplifying pipeline (diffusion) the final output is not the oracle: one call on identical inputs vs CPU f32 (#50).

## 5. Performance-claim discipline (ch05 §5.5, §5.3)

- Kernel time: cliloader `-d -dv` "Device Performance Timing". Label kernel device time vs primitive vs e2e; say whether a value is a total or per call.
- A kernel's share bounds the e2e effect (at 10-15% of the first token, 7% on the kernel ~0.9% e2e). A share that grows with problem size turns a constant kernel gap into a growing e2e gap (share 13% -> 66% from 2K to 32K tokens: a constant 1.4x kernel gap -> +2..+24% e2e): sweep sizes.
- Clock: pin it, read the pin every session (a reboot drops it, E17), and for cross-size ratios pin below PL2 and sample `act_freq`/`throttle/reasons` (B70: 2800 pin sat at 2133-2167 MHz in a 32K prefill; 1800 MHz had 0 `pl2`, E20).
- Few calls: MIN/median over N runs; arms in separate processes (env cached per process, E7), ABBA; reverse the arm order before reading a sub-1% e2e difference (E24); if the variance exceeds the difference, withhold judgement.
- Scaling: cut inputs from one source, normalise time by the expected growth of work, find the knee, compare the working set with the cache (L3 24 MiB on B70).
- Bench what the model runs: shape mode and kernel variant (`__sa` = shape-agnostic, E30); an env override hits every instance of the kernel (classify cliloader lines by GWS/LWS, E19); state the e2e scheduler (chunked prompts run another variant, E26); llm_bench prints sub-model times in whole ms (E32).
- Shared machine: check `uptime`, log the load, rerun overlapped pairs (E27). Check a sweep's first size header a minute after launch (E28). Compare failure names against a HEAD build after a rebase (E31).
- Record a reference-check PASS with every performance A/B; a performance-only mode needs a separate accuracy gate. A wrong variant is never the baseline.
- After a hardware move absolute times and ratios are stale; ISA, layout and accuracy stay valid.

> **Case (attention kernel, Arc Pro B70 2800 MHz pinned, MEASURED):** a tuned prefill configuration (256 GRF + larger tiles) took the per-call device time from the reference kernel's 1,930,454 ns to 1,796,200 ns (7.0% faster; the untuned default was 2,181,376 ns, 13% slower), while the e2e first token of llama-3.1-8b at 4096 tokens moved only 466.98 -> 462.85 ms (3 passes, variance <0.5%): optimize at the kernel level, report e2e separately.

## 6. Environment pitfalls (ch05 §5.3, skim)

E1 `--device_suffix` on multi-GPU (else iGPU, `//.platform TGLLP`) · E2 wrong gtest binary = `0 tests` · E3 `setupvars.sh` wipes `"$@"`: capture args before sourcing · E4 `env NAME=VALUE cmd` · E5 kernels are embedded at build time (`.inc` under `build/src/plugins/intel_gpu/graph/impls/ocl_v2/codegen/include/`) · E6 Release for performance, Debug for accuracy/dumps · E8 `NEO_CACHE_PERSISTENT=0`, no shared model cache across kernel arms · E9 tensor dump env · E11-E12 one mutation per build, keep variables (`&& false`) · E14 env switches compiled out: confirm with `strings` / a unique string · E15 arm globs `<arm>_r[0-9]*` · E18 parse cliloader stderr · E21 VTune strips quotes · E22-E23 downgrade experiment knobs where they do not fit, no type definitions in kernel files · E25 never `env -`.

## 7. Wrap-up (ch05 §5.9)

1. Report the proof level, the controls and negative controls, and each predicted value next to its result.
2. State regression risks: NaN/Inf, dynamic shape / shape inference, precision conversion, accumulator type, quantization, kernel selection, memory.
3. Record results with conditions and labels, including rejected changes; out-of-scope findings go to the known-issues list.
