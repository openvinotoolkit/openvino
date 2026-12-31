# 05. Methodology, performance-claim discipline and pitfall catalogue

This chapter collects working methods for developing, optimizing and debugging OpenCL kernels on Intel Xe GPUs in OpenVINO intel_gpu:
how to prove that a change preserves behaviour, how to attribute an effect to one cause, how to measure, and which environment traps cost time.
Kernel techniques are in the other chapters: DPAS/tiling (→ 01-dpas-and-tiling.md), memory IO/prefetch/barrier (→ 02-memory-io-prefetch-barriers.md),
numerics/quantization (→ 03-numerics-quantization.md), spill/ISA/profiling (→ 04-spill-isa-profiling.md).

Notation: **MEASURED** = measured on hardware. **PREDICTED/ASSUMED** = a prediction from reading code or from a model.
Hardware: **B580** = Arc B580 (Xe2, earliest measurements), **B70** = Arc Pro B70 (Xe2; `GPU.1` / `--device_suffix=1` on a machine that also has an iGPU),
**iGPU** = TGLLP UHD (no XMX, `GPU.0`), **DG2** = Arc A770 (Xe-HPG).
The case boxes come from attention-kernel work and are kept only where the number carries the lesson.

---

## 5.1 Working style

| Rule | Content |
|---|---|
| Approval before long or heavy runs | Builds, full gtest sweeps, source/tensor dumps and benchmarks on shared hardware run only after approval; the workload, budget, arm order, warm-up and repetitions of each run are approved individually |
| Exact commands and predicted values | Every proposed run comes as an exact command block together with the predicted values, so a mismatch is visible at once |
| Plan before code changes | Detailed plan -> approval -> implementation. Out-of-scope findings are recorded in a known-issues list, not fixed in passing |
| One change per A/B | The two arms differ in exactly one thing (→ 5.4 #1) |
| No performance claim without measurement | No "faster" without a measurement; state the methodology (hardware / pinned clock / repetitions / metric) and distinguish MEASURED from ASSUMED (→ 5.5.1) |
| Where explanations go | Code comments keep a short why; measurements, derivations and history go in the PR description, not in code comments |
| Do not edit a running script | bash keeps reading a running script from the old byte offset, so if the length changes it executes the tail of the file as commands. Check with `ps -eo pid,etime,args` first; if unavoidable, keep the byte length identical |

---

## 5.2 Proving "behaviour preserved" without a GPU

Kernel `.cl` sources are embedded at build time and specialised per configuration by host jit `#define`s (E5), so a kernel or host change can be compared offline,
from the embedded text down to the ISA, before any GPU run. The levels below need only the dumped kernel sources (`OV_GPU_DUMP_SOURCES_PATH` in a `-DENABLE_DEBUG_CAPS=ON` build), `clang -E`, `ocloc` and the built binaries.

### 5.2.2 Proof levels (what "identical" means at each level)

| Level | Compared | If identical, it means | Limits |
|---|---|---|---|
| **L0** embedded text | Embedded text of the kernel source (comments and indentation stripped) | The bytes that go into the `.inc` / `.so` are identical | Only comment and indentation changes are L0. Line breaks inside code or whitespace around `* / ( ) ? :` are L1 |
| **L1** preprocessed tokens | `clang -E` **token list** of each dumped config | Tokens identical after preprocessing (whitespace-insensitive) | clang runs without the OpenCL default headers, so driver-defined macros are not expanded. Not an oracle for what IGC sees |
| **L1'** front-end IR | IGC front-end `.ll` | FE IR identical (added parentheses, etc.) | If the tool reuses compiles for token-identical text, L1' of such text is a copy of the base (tautology). The verdict comes from L1/L2 |
| **L2** ISA metrics | ISA metrics of the `ocloc -device bmg` output (`instCount`, `numGRF`, opcode histogram, zeinfo, call/ret) | **ISA grade A = matching ISA metrics, not identical ISA**: operands, immediates, predicates, addresses and instruction order are not compared | B = heavy ops identical + no scratch increase + inst ±0.5% (needs a performance measurement), C = everything else. "Identical ISA" needs an exact comparison of the disassembly, operands and control flow included |
| Cross-dump ISA | ISA of two source dumps (e.g. before and after a host jit cleanup), compared after removing the retired jit names | Same kernel even after the host jit cleanup | The list of retired names must be extended at each step |
| Jit set | **Multiset** of the host jit `(name, value)` pairs of two source dumps | A host-only change does not alter the jit set | Reordering is allowed (the prelude is only `#define`s; 0 duplicates is re-checked every time) |
| Built binary | Is the base text present in the built `.inc` (raw-string chunks joined), the linked plugin `.so` and `ov_gpu_unit_tests` | The verified kernel went into the **actual binary** | False negative if run during linking |
| Offline compile for another target | Compile of the dumped configs with `ocloc -device dg2` / `arl-h` | Static check of compile / DPAS count / spill / SLM on a device you do not have | Not execution |
| Output checksum | Per-case output checksum printed by a bench: the side swept with env overrides vs the hard-coded default, and the new build with its off switch vs HEAD | The default implements exactly the swept configuration, the off switch restores the old bits, and untouched configurations are unchanged (one use: 0 mismatches over 20 + 13 cases) | Only for order-changing configurations is a mismatch informative; a bit-preserving flag (e.g. a prefetch) gives the same checksum with or without it |

### 5.2.3 Workflow order

1. Freeze the base kernel sources under a name (a snapshot). Never overwrite a snapshot: that breaks the proof chain.
2. L0 between the working tree and the snapshot.
3. Dump the kernel sources of a gtest run and index them against an explicit base SHA; 0 base mismatches are required.
4. Per-config L1 / L1' / L2 between two snapshots over the dumped configs.
5. Cross-dump ISA and jit-set comparisons of two dumps (the jit set optionally with L1).
6. After fixing the comparison tool, always rerun its self-test (negative controls that must report a DIFF).
7. Built-binary check, only after the build has finished.
8. gtest result-set diff of the new run against the reference run (5.4 #9).

Scale (MEASURED, 32 cores, 28 jobs): 2332 dumped configs + 6110 synthetic jobs took ~30 min cold for L1 + L2, ~10 min with one side cached, 2-3 min for L1 only.
ocloc compile time per config: 0.2-2 s.

### 5.2.4 Why "identical" can be a false proof

- **Build Log removal**: the runtime appends `/* Build Log: <dump path> ... */` to the end of the dumped source **after** compiling. If it is not removed, 6177 dumps become 6177 "configs".
- **Store the base as a SHA**. A reference recorded as `HEAD` silently changes after the next commit (committing moves HEAD), so the reference is always an explicit SHA.
- **dump == embed(base) minus the `#include batch_headers` line, byte-identical**: so the index proves which build a dump came from.
- **L1 is a token list, not a string**: a whitespace-stripped comparison judged `const int` == `constint` and `a - -b` == `a--b` to be equal. The tool's self-test must contain a case that produces an L1 DIFF.
- **Matching L2 metrics are not identical ISA**: changing only a load offset or an immediate keeps every L2 metric. Only an exact disassembly comparison may give an identity verdict; the tool's self-test needs a negative control that changes only an operand or an immediate and must not receive one.
- **Token-key cache**: text with identical tokens reuses the compile, so a new snapshot compiles only the configs whose tokens changed (in one case 1462 of 8448).
- **Skipping the work-side compile when L1 is identical** is valid because ocloc is deterministic in its input tokens, but wrong for an edit that adds an `#if` on a macro that only the driver predefines.
- **`grep spill` is meaningless**: every .asm has `-abortOnSpill` in `//.full_options`. The real signals are zeinfo's `*scratch*/*spill*/*private*` and `numGRF`.
- **`sync` is a heavy op**: SWSB `sync.nop/allrd/allwr` ±1..5 alone produces a C (74 of 86 C grades in one review). It can be cleared if the send/dpas/math/load/store/CALL counts did not move and the source has no barrier. `disable_mid_thread_preemption true->None` is IGC's **~600-inst threshold** (true for instCount<=598, None for >=601, exhaustive over 109,802 compiles) and not a functional change.
- **Synthetic variants** that flip a single macro are valid only for macros without host-dependent jit. A toggle for which the host also changes other jits appears only in real env dumps.
- **Compile with the runtime build options** (used for L2). One kernel family uses `-Dcl_intel_dot_accumulate -Dcl_intel_global_float_atomic -Dcl_intel_subgroup_matrix_multiply_accumulate -Dcl_intel_subgroup_split_matrix_multiply_accumulate -cl-mad-enable -cl-std=CL3.0`, another only `-cl-mad-enable -cl-std=CL3.0`: read the options of your kernel. The driver internal options are `-internal_options '-cl-intel-greater-than-4GB-buffer-required -cl-intel-has-buffer-offset-arg -cl-store-cache-default=2 -cl-load-cache-default=4'`.
  `-device bmg` is the B70/B580 target (`-device xe2` is interpreted as the lnl-m iGPU). `-cl-mad-enable` must be inside `-options`.
- **ocloc result == runtime IGC dump** (MEASURED, one attention-kernel config): dpas 32=32, send.ugm 98=98, total inst 3039=3039, spill 0=0, identical hash. So ocloc figures are the ground truth for the runtime kernel. **Spill is the exception** (5.6 #9).

### 5.2.5 Knob A/B without a rebuild (editing the jit `#define` directly)

Tile sizes and similar parameters are not baked into the source but injected as jit `#define`s, so a structural knob can be compared in ISA without rebuilding OpenVINO ("ocloc splice"):
dump a single kernel with `OV_GPU_DUMP_SOURCES_PATH=./ OV_GPU_MAX_KERNELS_PER_BATCH=1 <test> --device_suffix=<N>` (in a `-DENABLE_DEBUG_CAPS=ON` build) -> edit the knob's `#define` in the dumped `.cl` -> `ocloc compile -device bmg` (with the runtime options, 5.2.4)
-> find the `.text.<kernel>` offset with `readelf -S -W X_bmg.bin` -> `iga64 -p=xe2 -d kernel.gen`.
SLM/GRF/spill come from the `*.zeinfo` of `IGC_ShaderDumpEnable=1 IGC_DumpToCustomDir=./occ` + `//.thread_config numGRF=`.
`OV_GPU_MAX_KERNELS_PER_BATCH=1` puts 1 kernel per program, which makes the dump a single entry.

### 5.2.6 Proof recipe by kind of code change

| Change | Proof |
|---|---|
| Behaviour-preserving refactor of kernel `.cl` | L0 / L1 / L2 over all dumped configs; where L1 / L1' differ, grade A alone is no proof: add an exact ISA comparison or a bitwise output comparison; helper extraction requires `always_inline` (5.6 #17) |
| Kernel bug fix | At L1 / L2, **only the target configs** may leave A. All others stay A |
| Host-only change | New source dump -> jit-set comparison (+ L1) against the reference dump + a gtest result-set diff; only the intended state transitions are allowed (in one case: one jit flag 1->0 in exactly 105 configs) |
| Adding a test | First check on the code **before** the fix that the negative control FAILs as predicted (in one case: of 8, f16 4 PASS / bf16 4 FAIL) |
| Behaviour or performance change | A/B differing is expected. It is a subject of **measurement**, not of proof. Prove only that untouched configs are unchanged |
| Value-preserving default change with a gate | Bitwise output dumps identical for the switch off / the default / each bit forced, on every configuration; then a temporary broken variant (two halves of a load pair swapped) as a **two-sided** negative control: the default must change exactly the rows the default covers and none of the gated rows, and forcing the switch must change the gated rows too (this proves the gate, not the path, kept them). Only 16 of the 32 changed rows failed the gtest tolerance, so the tolerance is not the oracle |
| Data-movement-only change | Bitwise-identical outputs on every case, and identical ISA for the configurations that do not switch (chapter 01 §8.4) |
| Skip of work that contributes exactly 0 | All rows bit-identical, and a deliberately wrong bound fails exactly the rows that run the path (chapter 06 §6.8) |
| Producer (writer kernel) change | Compare the produced bytes per row, not only a consumer test (5.6 #45, chapter 06 §6.9) |

"Identical to the reference" always means a gtest result-set diff (including SKIPs) against the reference run's logs.
Negative-control test groups run the suite with a deliberately broken variant (a wrong mapping, a required step removed) and **must FAIL**: a PASS means the suite does not observe the feature.
Switching off a value-preserving optimization or forcing a correct fallback is a positive control instead: the suite must still PASS.

---

## 5.3 Execution/environment pitfalls

Numbers are stable references; gaps are retired entries.

| # | Pitfall | Symptom | Remedy |
|---|---|---|---|
| E1 | **2 GPUs** (iGPU `GPU.0` + B70 `GPU.1`) | Without `--device_suffix=1` the gtests run on the iGPU and select a non-XMX implementation: dumps of two backend arms are byte-identical, the ISA says `//.platform TGLLP` | `--device_suffix=1` on every gtest (B70=1, iGPU=0 on that machine). Check the numbering per machine: on a DG2 PC OV `GPU.1` = OpenCL HWQ `0` |
| E2 | **Wrong gtest binary** | `0 tests from 0 test suites` (no error; looks like a stale build) | `src/plugins/intel_gpu/tests/unit/**` -> `ov_gpu_unit_tests`, `tests/functional/**` -> `ov_gpu_func_tests`. Location `bin/intel64/{Debug,Release}/` (not `build/`) |
| E3 | **`setupvars.sh` wipes the arguments with `set --`** | In a script, `for kv in "$@"; do export "$kv"; done` after `source setupvars.sh` exports nothing -> 3 "different" configs were all measured at the defaults | Capture the arguments (`ARGS=("$@")`) **before** sourcing. Sign: different configs but identical SLM/GWS/LWS. Confirm that a toggle took effect with a source dump. For python items, do conda activate + setupvars **outside** the script |
| E4 | **`NAME=VALUE` in shell helpers** | `P=x cmd` passed via `"$@"` is an expanded word, so it becomes the command name -> "command not found" | `env NAME=VALUE ... cmd` |
| E5 | **Kernel embedding** | `.cl` is not loaded from disk at runtime but embedded at build time into `gpu_ocl_kernel_sources.inc`. Real path `build/src/plugins/intel_gpu/graph/impls/ocl_v2/codegen/include/` (no `src/`; the `.../intel_gpu/src/graph/...` copy is stale); long kernels are split into raw-string chunks, so grep misses tokens | The built-binary check (5.2.2). `ov_gpu_unit_tests` links the graph library **statically**, so it has its own copy of the kernels: if the unit-test relink is stale, it runs the old kernel |
| E6 | **Debug vs Release confusion** | A build reported as done had rebuilt only the Release plugin (tests OFF); the binary about to be measured was stale | Check the binary mtime / the built-binary level. Performance measurement on Release/RelWithDebInfo, accuracy on Debug. Source/tensor dumps and `OV_VERBOSE` are debug options: they need `-DENABLE_DEBUG_CAPS=ON` (OFF by default) in any build type and are silently ignored without it (ch04 §4.3.2) |
| E7 | **In-process env caching** | An env switch read once (raw `std::getenv`, at host compile time) cannot be flipped within the same process | Compare arms in separate processes |
| E8 | **Driver build cache** | On a cache hit the build log is empty, so build-log/dump analysis is impossible. The model blob cache key does not include an env-selected kernel choice, so it reuses a blob compiled with the old kernel | `NEO_CACHE_PERSISTENT=0`; no shared model cache across kernel arms |
| E9 | **Tensor dump env** | `OV_` prefix, `OV_GPU_DUMP_TENSORS_PATH` needs a trailing `/`, `OV_GPU_DUMP_LAYER_NAMES` is a **full regex_match on upper-case names** (wrap in `.*`), `OV_VERBOSE` (not `OV_GPU_VERBOSE`)=4 prints `Enqueue stage <kernel>`, `OV_GPU_DUMP_ITERATIONS=0` is the warm-up infer. `stream.finish()` is called before the dump, so it is not racing | All of these are debug options: they need a `-DENABLE_DEBUG_CAPS=ON` build (E6) |
| E10 | **`-fsyntax-only` blind spot** | Does not catch unused functions in an anonymous namespace (-Wunused-function belongs to the codegen stage) | Check the call sites by hand. Extract the flags from `CXX_(DEFINES\|INCLUDES\|FLAGS)` in `flags.make` with `sed`. `-Wall -Werror -Wmissing-declarations` |
| E11 | **Removing a variable in a mutation check** | The build fails on `-Werror` unused -> the results of the old binary are read | Keep the variable and add `&& false` |
| E12 | **Combining mutations** | Two mutations in one build -> FAILs outside the union of the predictions | Build each mutation alone |
| E13 | **Clock during performance measurement** | If the B70 clock fluctuates, the sign flips | Pin the clock (e.g. 2800 MHz; needs root: the user pins it, an agent only after the user's explicit approval, ch07 §7.8); separate processes in ABBA interleaving. The pin does not hold under sustained load (E20) |
| E14 | **A build option compiles the env switches out** | Every env knob of the kernel is a silent no-op; a sweep measures the default N times | Build a separate install with the option off (`cmake --install <build> --prefix <dir>`), then switch it back; confirm what a production install contains by `strings <plugin .so> \| grep <knob prefix>` matching the baseline, and a new `.cl` by a unique string such as a changed `#error` text |
| E15 | **Arm names that are prefixes of each other** in result globs | `tgt_r*.log` also matched `tgt_rebaseB_r*.log`, so one arm's statistics silently contained the other arm (sample count doubled) | Match `<arm>_r[0-9]*`; check the per-arm sample count |
| E16 | **git-lfs post-commit hook during a rebase** | About 7 s per replayed commit; a 98-commit rebase took about 10 min and outlived a 300 s command timeout | Run it in the background; keep a backup branch; drop uncommitted work first (save it as a patch and check that the save path exists) |
| E17 | **A reboot drops the clock pin** | `min_freq` back to 400; every number of the next 3 hours was unpinned and had to be re-measured | Read `/sys/class/drm/card<N>/device/tile0/gt0/freq0/{min,max}_freq` before each session and append it to every summary |
| E18 | **The dumped `clintercept_report.txt` is truncated** when a second process of the same run writes the same dump dir | Per-kernel totals silently low | Parse the "Device Performance Timing" block of cliloader's **stderr** in the run log |
| E19 | **An env override hits every instance of the kernel** | On a model whose layers have different shapes, a sweep also changes the other layers, and the e2e/total moves the wrong way | Classify the cliloader lines (shape groups by GWS/LWS, per-hash call counts = layers x calls) and read only the target group |
| E20 | **A 2800 MHz pin does not hold under sustained load** | `min_freq` = `max_freq` = 2800 reads back, but in a 32K-token prefill `act_freq` sat at 2133-2167 MHz with `throttle/reasons` = `pl2` in 68-78% of the busy samples (8K: 4%). Size-dependent ratios and "variant" gaps (two kernel hashes 6-10% apart at 32K, 0.2% at a fixed clock) were partly clock | Sample `tile0/gt0/freq0/{act_freq,throttle/status,throttle/reasons}` during the run; for scaling questions pin **below** the PL2 point (B70: 1800 MHz: 0 `pl2`, flat clock; set `min_freq` first when lowering, `max_freq` first when raising; root, as in E13) and verify; e2e TTFT stays valid as measured (real use is power-limited too) |
| E21 | **VTune strips the double quotes of target arguments** | llm_bench `--cb_config '{"k":v}'` arrives as `{k:v}`: "json format is incorrect", rc 1 after 3 s | Pass JSON through a file (`get_config` accepts a path); `-ic 1` to keep decode out of the result; `computing-tasks-of-interest=<kernel name>*` |
| E22 | **An env knob emitted for every kernel of a stage meets kernels it does not fit** | An `#error` guard for a tile requirement fired in another kernel of the same model (another shape): `CL_BUILD_PROGRAM_FAILURE`, every run "NO DATA" | For an experiment knob, downgrade (`#undef X` / `#define X 0`) where the kernel does not qualify; keep `#error` for the production flag, which the host sets only where it fits |
| E23 | **Kernel-file macros do not survive to the next kernel of the batch** | The codegen appends `#undef` for every `#define` of a kernel file except a bodyless include guard (`kernels_db_gen.py add_missing_undefs` for `ocl_v2`, `primitive_db_gen.py append_undefs` for kernel_selector), and a batch holds several kernels of one file in one program, so an `enum` under a condition without its own bodyless guard (or under a guard with a body, `#define X 1`) is defined again by the second kernel: "redefinition of 'LSC_LDCC'" | Put a shared JIT-independent type under a bodyless include guard (chapter 04 §4.7), or repeat a compatible prototype instead (a builtin's enum parameter as `uint`) |
| E24 | **Arm order in e2e** | "new" ran after "HEAD" in every round: TTFT +0.8% at 4K twice, while the kernel was 1.2% faster and the other kernels unchanged; with the order reversed +0.4% / 0.0% | Reverse the arm order in a repeat before reading a sub-1% e2e difference; check the kernel time at the same size |
| E25 | **`env -` is an empty environment** | Scripts used `env $E cmd` with `E=-` as the "no extra env" arm; `env -` = `env -i`, so the default arm ran with no PATH/LD_LIBRARY_PATH/HOME (it still worked: ICD from `/etc`, execvp default PATH) | Use `env ${E:+$E} cmd` or a harmless placeholder (`E=X_UNUSED=1`); never `-` |
| E26 | **The e2e scheduler chunks the prompt** | With llm_bench `--cb_config '{"enable_prefix_caching":false}'` (GenAI's default scheduler, 256-token chunks) an 8K prompt ran the whole-prompt kernel variant for the first chunk only (64 calls x 20 us) and the chunked variant for the rest (1,984 calls x 675 us): a gain in the whole-prompt variant alone is ~0 there | Pass `max_num_batched_tokens` 99999999 (whole prompt in one step); state which scheduler a TTFT claim used, and check the chunked variant for serving-style claims |
| E27 | **Another user builds on the same PC** | An e2e A/B (TTFT, interleaved) overlapped a colleague's compile (load average 15-18 for ~15 min). The cliloader kernel times re-measured on an idle machine came out identical, the TTFT is not trustworthy | Check `uptime` / foreign processes first; log the load during the run (5 s samples of load1 + the busiest foreign process), match it to each pair's timestamps, rename overlapped result files `*.contaminated` and rerun them |
| E28 | **A sweep script silently ran other sizes** | A sweep asked for 8K and 32K ran default..128K: an imported bench module reset `sys.argv` before the script read its arguments | Check the first "Running:" / size header of the output a minute after launch, before waiting on an ETA |
| E30 | **The bench runs a different kernel variant than the model** | A dynamic-shape model never compiles static kernels for a primitive that is not async-compiled (the attention primitive in the observed case), so the model runs the shape-agnostic kernel on both arms while a static bench measures the static one; even the reference implementation changes config (dynamic vs static: 450.7 vs 361.7 us at one model's shape) | Bench in the model's shape mode (dynamic inputs); read the kernel row of the model run (`__sa` suffix = shape-agnostic) |
| E31 | **A pre-rebase baseline makes upstream tests look like regressions** | 11 FAILs were "new" against the last baseline; they came with the rebase and assert the name of a removed kernel | Before attributing a FAIL, run the same filter on the HEAD build and compare failure names (`GetParam()` byte dumps differ in padding; strip them) |
| E32 | **llm_bench prints sub-model times in whole ms** | A VAE decoder at "68.00 ms/step" on both arms hid a 0.33 ms change | Time the sub-model alone (a small script: compile, first infer, 2 s settle, 5 warm-ups, median of 30) |
| E33 | **Small model inputs in host memory on a dGPU** | GenAI fills the paged-attention metadata (block indices, past lengths, subsequence begins) through the plugin's own input tensors, which are USM host memory, and the plugin hands them to the kernels without a copy: every kernel load of them crossed the bus, in every attention kernel of every layer (Xe3p dGPU, cliloader call log: `clHostMemAllocINTEL` for these buffers). Prefetching earlier did not hide it | Before tuning a slow kernel on a dGPU, check where each of its inputs lives (`cliloader -h` USM allocation calls); copy small metadata once per execute into one device buffer that every kernel reads |
| E34 | **Unit-test buffers are host memory on a dGPU** | `engine::allocate_memory(layout)` picks the lockable preferred type, USM shared or host, on a dGPU, so a gtest kernel reads its inputs over the bus: its device time was many times the time of the same shape in the model (Xe3p) | Kernel times from gtests on a dGPU need `OV_GPU_DISABLE_USM=1` (debug caps; device buffers, but very slow host setup, so filter to one case) or a test-side copy to device memory (chapter 07 §7.1); correctness runs are unaffected |

---

## 5.4 Attribution and verification rules

1. **An A/B differs in exactly one thing.** A one-sided control (toggle on only, or off only) is a hypothesis, not a conclusion.
   - If a crash happens only in long runs, **the execution context is the variable**: compare sweep vs sweep.
   - A provably no-op toggle (confirmed byte-identical with HEAD by ocloc splice, 5.2.5) is a useful control.
   - **A heterogeneous failure list is itself evidence**: if graph-transformation tests are mixed in with kernel tests, at least one of them is unrelated to the kernel. Diff the **failure sets** between configurations before building a theory (in one case 85 vs 70 failures -> 0 failures specific to the new kernel).

   > **Case (attention kernel, hardware not recorded, MEASURED):** a full functional sweep died with `CL_OUT_OF_RESOURCES` on one large case; run alone with a feature toggle off it passed, which looked like proof against the feature, but run alone with the toggle on it passed too: the variable was inside vs outside the sweep (suite-level GPU memory pressure), and correct code was very nearly "fixed".
2. **Check that the control is a real control.** A fallback switch is not a control when the fallback cannot read the data the new code produced (it FAILed on its own). The real control was a switch that changed the data layout for every reader, or "same test, before vs after the fix".
3. **Run the negative control before the fix.** It shows the gap between prediction and reality first. A functional test whose data was degenerate (5.6 #20) would have passed on the old code too; the control found it.

   > **Case (attention kernel, Arc Pro B70, MEASURED):** before fixing a 2D block-read padding gate, the negative control refuted the predicted rule "wrong unless the base is 64 B aligned": the rule is a row stride that is a multiple of 16 B, and a base misalignment of 4/16/32/48 B is fine with such a stride.
4. **A metric that moves is not necessarily a metric that matters.** Spill 2688->0 (256 GRF mode), yet the kernel got **47% slower**: the spill was a symptom and the LSC message count was the real cost. cliloader occupancy% is **inversely correlated** with speed (the slowest config had occ 70%) -> do not use it as a performance proxy.
5. **Oracle location**: in a chained network only **the first layer** has identical inputs. The per-layer average error is propagated error, and a correct kernel and a buggy kernel saturate to the same value (minicpm4: `L0 3e-5 -> L1 7e-3 -> L2 5e-2 -> plateau 0.08`). Compare the first-layer error with the **output dtype's rounding granularity** (f16 unit roundoff 2^-11 ≈ 4.9e-4 relative): a max relL2 near it means rounding-sized differences on aggregate, not the absence of a defect; confirm with a per-element comparison (chapter 03 §9.2). Self-check: find an output range that depends only on identical inputs (e.g. a first tile whose outputs depend only on inputs that are identical in both runs); if it is bit-identical, the dumps are proven comparable.
6. **Classify the toggle before believing the result**: for a *bit-preserving* toggle (same values and order: load-path, block-skip, GRF-mode toggles), "no change" is a consequence of a correct kernel and therefore **no evidence at all**. For an *order-changing* toggle (accumulation-order changes such as tile sizes along the reduction axis), moving an end-to-end metric on a chaos-sensitive model is just a re-roll of the dice. "Only the tile knobs move the score" is the signature of a correct kernel (7 runs wasted on minicpm4).
7. **An end-to-end text metric (WWB) is not a kernel accuracy gate.** On small models it is ±0.05 sensitive to last-bit changes and bimodal per prompt. Use a per-op comparison (gtest) against an exact reference, and re-measure the reference implementation's score in the same environment as the reference value.
8. **Equivalence oracle without new golden data**: e.g. "a run that splits the work range in two is identical to a single run". Extend the reference implementation to the new feature as well.
9. **gtest tolerances are loose** -> the main evidence of equivalence is L1/L2, cross-dump ISA and the jit set (5.2.2). For gtests, diff the **set**, including skips.
10. **Check whether the harness data hides errors** (5.6 #19-#20): smooth random data can make the output insensitive to a whole class of errors (in an attention kernel N(0,0.1) inputs made Q/K misreads invisible; only V misreads were large); use a gain on the inputs or the scale. The output buffer is not reset, so use a **NaN-poison fixture** (fill the output with NaN and rerun, which catches unwritten elements from index 0).
11. **A PASS is not evidence that your kernel ran**: an op whose `supported()` refuses silently runs another implementation. Judge by the dispatch census (`OV_VERBOSE=4` in a `-DENABLE_DEBUG_CAPS=ON` build, `Enqueue stage <kernel>` >= 1). Do not count a SKIP or a fallback as a success.
12. **Independent review is worth its cost**: a read-only review from several perspectives found a requantize bug and degenerate test data that the tests missed; run it **before** long builds/dumps, and dedupe the findings across perspectives before verifying them.

---

## 5.5 Performance-claim discipline

### 5.5.1 Measurement methodology

| Item | Method |
|---|---|
| Kernel time | "Device Performance Timing" of `cliloader -d -dv` (CLIntercept), with `SPILL=` shown on the kernel name line |
| Bottleneck candidates | Check GPU active/stalled, SBID and barrier stalls with VTune GPU Hotspots, and compare before/after on the same GPU, workload and build. If VTune has no stall PCs, withhold source/ISA line attribution and decide by cliloader device time + a correctness A/B (chapter 04) |
| Clock | **Pinned** (B70: 2800 MHz at first, 1800 MHz for kernel A/Bs since, below PL2, E20). Unpinned, the variance is large (one reference-kernel max went 16458 -> 10000). Under sustained load PL2 overrides the pin (E20), and the two arms of a same-size A/B can run at different clocks (32K prefill: 2321 vs 2238 MHz, chapter 07 §7.8). Such an A/B measures power-limited performance; to attribute a difference to the kernel change, check `act_freq` in both arms or pin below PL2, which a ratio **across sizes** needs anyway |
| Scaling with size | Change only the size (e.g. cut every prompt from **one** text); normalise the per-call time by the expected growth of the work (e.g. quadratic in the sequence length); a rise of time / work is a knee. Locate it and compare the working set with the L3 (24 MiB on B70) |
| Repetitions | For kernels with few calls per run the mean is noise -> **MIN/median over N runs** (e.g. 8) |
| Real-model harness | Wrap llm_bench `benchmark.py -d GPU.<N> -m <model> -n 1 -ic 4 -pf <jsonl>` in `cliloader` and filter the kernel names of interest. e2e first token uses `-n 3 -ic 256` |
| Interpreting results | A kernel's share bounds the e2e effect: attention prefill was ~10-15% of the first-token latency (llama-3.1-8b: 69.8/475 ms) -> a 7% kernel improvement = ~0.9% e2e. **The kernel level is the optimization metric; e2e barely moves** |
| Problem size vs share | A kernel whose work grows faster than the rest of the model changes its e2e share with size: qwen3-8b attention was 13% of the first token at 2K and 66% at 32K, so a **constant** 1.4x kernel gap became +2% .. +24% e2e. Sweep sizes (e.g. 2K/4K/8K/16K/32K), per kernel and e2e |
| Output oracle for real models | Pass `--disable_prompt_permutation`: by default llm_bench permutes the prompt per iteration and the MD5 changes inside one arm. Then trust only prompts whose MD5 is stable across the iterations of **each** arm (some prompts varied from iteration to iteration in every build, the reference included). On stable prompts llm_bench `Result MD5` per iteration is deterministic across runs (seeded). Keep every other kernel identical to the reference build so that the changed kernel alone decides: equal to the reference 20/20 = identical. Needs a positive control (an old variant differed 15/20) and a reference-vs-reference run first (if the reference varies between runs, the oracle is void; then check new ⊆ the reference's set) |
| Is a value a "total" or "per call" | Values in the hundreds of millions of ns are the **sum of device time** over the whole run; thousands to millions of ns are per call. State which one per table |
| Accuracy | Record a reference-check PASS with every performance A/B. When a performance-only mode skips the reference check, accuracy is a separate gate |
| Comparing against another implementation | Same Release build / device / driver / inputs / cache state; compare the current new kernel with the **actually dispatched** reference (check the executed kernel, not the name), in separate processes that differ only in the backend switch. Standalone kernel benches: device-USM inputs, same-round paired ratios, both queued and wait-each timing. Distinguish device kernel time / the whole primitive pipeline / e2e. Separate diagnostic runs (dump/verbose) from timing runs. If the variance is larger than the difference, withhold judgement. Static values (ocloc spill, tile, SLM) are not time or actual spill |

> **Case (attention kernel, Arc Pro B70 2800 MHz pinned, MEASURED):** a tuned prefill configuration (256 GRF + larger tiles) took the per-call device time from the reference kernel's 1,930,454 ns to 1,796,200 ns (7.0% faster; the untuned default was 2,181,376 ns, 13% slower), while the e2e first token of llama-3.1-8b at 4096 tokens moved only 466.98 -> 462.85 ms (3 passes, variance <0.5%): optimize at the kernel level, report e2e separately.

> **Case (attention kernel, hardware not recorded, MEASURED):** a legacy split variant ran in 152,432 ns vs 158,661 ns for the first correct variant but produced wrong output in two regression tests: a wrong variant is never the performance baseline, however fast.

> **Case (attention kernel, Arc B580 -> Arc Pro B70, MEASURED):** after the move between two Xe2 boards the ISA instruction mix, layout probes, builtin availability, the `-device bmg` target and accuracy stayed valid, but every absolute time and ratio had to be re-measured: a B580 ratio of 1.23x vs the reference became history, and on B70 a small microbench (head 64, 7 queries) gave 1.055x mean / 1.117x floor while head 128 at 4096 queries gave 1.40x: re-measure after a hardware move, at real sizes.

---

## 5.6 Pitfall and refutation catalogue

General lessons, numbered for reference (gaps are retired entries). Tool and environment traps are in 5.3, attribution rules in 5.4.

### A. Attribution errors (wrong suspect)

1. **The evidence proves less than the theory.** A failure that proved only "this step is wrong" was blamed on the newest kernel. Run the first bisection step (the same test on another backend) and check the producer of the data before suspecting the consumer kernel.

   > **Case (attention kernel, hardware not recorded, MEASURED):** a head-512 failure with a compressed KV cache was blamed on the attention kernel's 8-bit read path; the real cause was the KV-cache quantization kernel rejecting a last dimension > 256, so the fallback could not append and the cache was corrupt, and the bisection step on another backend had not been run.
5. **A static model must be validated by a hardware measurement.** An ISA-based occupancy explanation (more SLM -> fewer resident workgroups) was refuted on the device: the real effect was two independent axes (workgroup size and workgroup tile along the reduction axis), both "bigger is slower". Splitting the reduction axis over more subgroups adds atomics, barriers and SLM round trips and no useful work; the workgroup count was the same for all configurations, so it was not under-fill. Check models of the hardware layout too: a subgroup block read is **strided** (component i of lane L = `p[i*sub_group_size + L]`), and a coverage/conflict analysis cannot tell the two bijections apart.
6. **Fewer loop iterations != proportionally less time.** Cutting the iterations 1.78x gave 1.04x; the kernel was dominated by per-iteration overhead (7.76x more iterations than the reference kernel), not by work.
7. **Match the amount of work before comparing efficiency.** The "inefficient" kernel did **1.60x more work** than the reference (a missing loop bound), and per unit of work it was already 1.41x faster.
8. **The spill number is a symptom; 256 GRF is not free.** 256 GRF removed the spill but was 47% slower (LSC message count, halved resident threads), and 25% slower with the default tiles; it paid off only when tuned **as a pair** with the large tiles that previously spilled.
9. **ocloc spill predictions are not runtime spill.** 4 candidates with spill=0 at `-device bmg` spilled 3.3k-19k B at runtime. Choose candidates **by runtime measurement only** (cliloader `SPILL=`). The candidate with the fewest loop iterations was 2.2x slower due to spill: the iteration count is not the objective function.
10. **"Fewer reads make it faster" is a hypothesis.** The ISA showed the cost in the **load geometry** (SIMD-1 scalar scale/zero-point loads + medium-size data messages), not in the count. Halving the reads by reuse across iterations was still **slower**, 22,812 vs 21,666 ns (a parity branch and a cross-loop value disturbed IGC scheduling).
12. **IGC may flatten a branch instead of taking it.** A block-level skip copied from the reference kernel was correct (brute force over 9.3M elements), but IGC flattened the branch (cmp 20->36, net inst +16) and the ceiling was small anyway. Read the ISA and bound the ceiling before investing.
14. **A probe's prediction is not the result.** A standalone probe predicted -4.4% for a mode that came out exactly tied, and elsewhere -1% vs -9% real (-5% vs 0% at another size). Measure in the model. Recording a measured conclusion without a code change (every candidate fix rejected after measurement) is a valid closure.

### B. Correctness and gate holes

15. **Key a layout gate on what the data looks like, not on which kernel reads it.** A gate on "which kernel reads it" let a fallback reader read data in a layout it did not support. On hardware where both conditions always agree, every test passes: that hardware is a blind spot for the gate.
17. **A plain `inline` helper changes the whole kernel's ISA** (ocloc 26.22.38646.4, bmg): the pipeline changes even though IGC inlines the helper. **Only `__attribute__((always_inline))`** gives ISA identical to the hand-written code. Helper rules that kept the ISA identical: every helper always_inline; pass the lane as `size_t lane` + `int lane_i` (no `(int)lane` inside a helper); no branching inside a helper on an argument that becomes a constant in some configs; no array declarations inside a helper (declare at the call site and pass a `__private` pointer); pass leaf variables for coordinates and compute them inside the helper; loop-carried outputs are call-site variables (out-params). Isolating a non-A cause: apply the call-site hunks one at a time -> L2 on the target configs only -> a normalised per-IR-stage diff of the kept IGC dumps (`_beforeUnification -> _afterUnification -> _optimized -> ISA`).
18. **A tiling-invariant violation is silently wrong output** (→ 01-dpas-and-tiling.md): changing one tiling parameter by env broke an invariant, so non-existent subgroups owned output columns and the output was not written. The "fast-looking" timings of that sweep were invalid.
19. **Check that the test can fail.** A tolerance of 0.025/0.075 on a reference with std ~0.005 **accepts an all-zero output**; the output buffer was not reset (0 or stale data); and the input distribution claimed from reading the code was wrong (the generator read had no callers). Read the generator the test actually calls; rely on value-based detectors (a NaN-poison fixture, a tight-tolerance test such as 0.002).
20. **Degenerate generator data**: `InputGenerateData(start, range, resolution, seed)` with `range*resolution` a power of 2 that divides the row length makes **every row identical** (the values repeat with exactly that period; with period 64, rows of 80 or 96 elements start at different phases), so row-dependent errors and a scale error are invisible and the test passes even on the old code. `(-1, 2, 32)` with 64-element rows is exactly that case; resolution 31 fixed it (value spread ~14). **Replay the generator offline before trusting a test.**
21. **Two stages that pick the output buffer from different length variables leave outputs unwritten.** One stage chose the temporary or final buffer by the full length, the finalization by the valid length. The fix was confirmed by an exhaustive integer model of the index logic (10.2M cases, 0 violations).
27. **Subgroup block read/write addresses and broadcast indices must be subgroup-uniform**: use `sub_group_broadcast(get_local_id(1), 0)`, not the raw `get_local_id(1)`. Parenthesise expression macros: an unparenthesised one was safe by accident and truncates to 1 at another size.
28. **Prove in units of observable behaviour, not code changes.** Reference by SHA instead of `HEAD`; never overwrite a snapshot or re-index a reference dump with a different base (that destroys the proof's reference point).

### D. Measurement and attribution lessons

29. **For a branch-vs-reference gap, diff the per-step kernel sequence and the host-API census before touching kernels**; a missing upstream commit is a suspect.

    > **Case (attention kernel, Arc Pro B70, MEASURED):** a branch's second token was slower than a reference build; the per-decode-step enqueue sequence showed 196 vs 184 kernels (12 extra normalization kernels because the branch predated an upstream fusion pass), and controls on both sides (pass off on the reference reproduced the branch's sequence; pass ported to the branch gave the reference's exact MD5) closed it without a kernel change.
30. **After setting a knob, read every derived parameter back from the dispatch (LWS/GWS/SLM).** A subgroup-count knob also changed the rows per subgroup through the register estimate; separate sweeps showed that the subgroup count alone was 1.18x slower where the row count could not grow.
31. **State the data type the model actually uses, and measure each type before generalising a rule.** Every measured model used one cache type; a rule measured on it was shipped for all types and made another type 1.26x slower.
33. **Attribute against the same branch before the change.** Against a different build the e2e ratio was 0.73-0.91 and not monotonic, because that build also ran an unrelated extra kernel (82 ms .. 775 ms per prefill); against the branch before the change it was 0.992 .. 0.874.
35. **Separate clock effects from a cache knee.** At a fixed 1800 MHz the reference kernel's time / work was flat, but the new kernel still rose 9.6% from 16K to 32K and the ratio drifted exactly as at the 2800 MHz pin: the clock slowed both alike; the drift was the kernel's own L3-miss knee.
36. **A bit-preserving reorder is a cheap falsifier.** A workgroup reorder for L3 reuse was 4-7% slower at every size and the knee stayed: not L3 capacity / reuse.
37. **Measure the cost mechanism of a prefetch.** "The prefetched tile pollutes L1" (ASSUMED) was refuted: L3-only and L1+L3 prefetch cost the same (+17.0 / +15.0%), the stride decided it (64 / 128 / 256 B = +17.0 / +4.4 / -0.5%); the cost was line requests.
38. **Fewer load messages do not by themselves relieve Send stalls.** Reads with 4x fewer messages for the same lines were 4-14% slower; VTune's Send stall pointed at the memory path, not at the message count.
40. **Compare per-type instruction totals against the reference before tuning.** A short-size gap blamed on fixed cost showed the same XVE activity and XMX-busy share as the reference but 35% more XMX instructions: redundant work, not schedule (chapter 06).
41. **Cold code inside the hot loop is not free.** Dropping a boundary-only branch where it was not needed (same bits) was 5-14% faster per call although the boundary tiles are ~3% of the iterations.
42. **A skip that wins on one shape costs every shape.** The same uniform skip branches that won at short sizes made two other configurations 6.8% and 4.7% slower: the branch costs every tile, the saving exists on one. Sweep size and variant per configuration.
44. **`TPM=` scratch is not necessarily register spill.** No `//.spill size`; one `alloca` left in `*_optimized.ll` was a private array with a (uniform) runtime index, which IGC 2.41 no longer promotes. 256 GRF and IGC knobs left it; compile-time indices removed it (chapter 04).
45. **A passing consumer test does not check the producer.** For a producer change, dump the produced bytes per row and compare them, after checking that two runs of the same binary dump identical bytes.

    > **Case (attention kernel, Arc Pro B70, MEASURED):** two deliberately broken KV-cache writer kernels changed the K cache of 13 and 10 rows (and the output of 8), and all 186 rows of the basic functional test still passed.
46. **Removing a cost can slow another shape.** Removing scratch traffic made one configuration 7% slower, because the reloads had spaced out the stores of 16 partitions to the same 128 B rows. Re-measure every shape after a fix (chapter 02).
49. **A configuration that wins every bench shape is not yet a safe default.** 17 shapes won, then one model lost 5.1% TTFT: its op used an input variant (an extra optional input tensor) that no bench row had. Dump the jit of each affected model before the sweep and bench that exact variant; split a rule by op-level properties that compile time and dispatch agree on.
50. **In an amplifying pipeline the final output is not the oracle.** 20 denoising steps amplify rounding (two builds of the reference were already 19.9 dB apart); one call on identical inputs against CPU f32 was the oracle (chapter 03).
51. **Record the measurement, not an unanalysed explanation.** A plausible cause that was not analysed (and that two other configurations contradicted) does not go into the rule.

---

## 5.9 Checklist

1. First classify the kind of change (behaviour-preserving / bug fix / host-only / performance / new feature) -> the proof recipe in 5.2.6.
2. State the hypothesis in one line, write the predicted value as a number, design **controls on both sides**, then run (one variable at a time).
3. Run the negative control **before** the fix to see the gap between prediction and reality first.
4. Check the setup: `--device_suffix`, gtest binary, Debug/Release, embedding confirmed in the built binaries, env switches not compiled out (E14), the kernel actually dispatched (`OV_VERBOSE=4`, which needs a `-DENABLE_DEBUG_CAPS=ON` build), clock pin, and for long runs the clock actually reached (`act_freq`, `throttle/reasons`, E20).
5. Oracle: first layer, dtype ULP, bit-preserving vs order-changing classification, NaN-poison, non-degenerate data (check the spread of the values the kernel combines).
6. Correctness and regression risks: check, and report whether each was checked: NaN / Inf, accumulator type, precision conversion, quantization (scale / zero point, dtypes), dynamic shape and shape inference, kernel selection (the kernel actually dispatched), memory use. Time a variant only after it passes (chapter 09 §9.4).
7. Performance claims: metric (kernel device time vs e2e), pinned clock (below PL2 for scaling questions), MIN/median, matched arms from the same source/build, arm order reversed in a repeat, MEASURED/ASSUMED labels, re-measure after a hardware move.
8. Closure: report the proof level reached (5.2.2), the controls and negative controls that were run, each predicted value next to its result, the hardware, the exact command and the metric (a static metric labelled static); report a check that was not run as not done. Record the result with its conditions and labels, including a rejected change; out-of-scope findings go to a known-issues list, not into the change.
