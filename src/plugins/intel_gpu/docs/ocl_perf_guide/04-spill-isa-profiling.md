# 04. Register spill, GEN ISA analysis, profiling

> Full per-tool commands (cliloader/VTune/GTPin/harness) and the interpretation limits of the DG2 cases are in [chapter 07](07-profiling-tool-cookbook.md); inline vISA is in [chapter 08](08-inline-visa-asm.md).

Scope: register pressure / spill (scratch, TPM) diagnosis, GEN ISA dumping and reading, the 256 GRF trade-off, A/B without rebuilding (ocloc splice), IGC pipeline traps (`inline` vs `always_inline`, unroll), the kernel embedding path, microbenchmarks, cliloader usage.
(→ 01-dpas-and-tiling.md: tile selection / 02-memory-io-prefetch-barriers.md: memory messages / 03-numerics-quantization.md: dequant numerics / 05-methodology-and-pitfalls.md: measurement methodology)

Notation: **MEASURED** = a measurement with the hardware and source stated, **ASSUMED** = hypothesis/estimate. Hardware abbreviations: B580 = Arc B580 (Xe2), B70 = Arc Pro B70 (Xe2, `ocloc -device bmg`), DG2 = Xe-HPG, iGPU = TGLLP etc.
The numbers come from development measurements of DPAS attention kernels and KV-cache writer kernels; they were not re-measured for this guide.

---

## 4.0 One-page summary

1. **Spill is often a symptom, not the end result.** In one kernel, SPILL=2688 B was a by-product of 128 scalar gathers; changing the load method gave spill 0 and 6.96x faster (B70 MEASURED). Conversely, turning on 256 GRF to reach spill 0 made the same kernel 47% slower.
2. **The ground-truth metric is `SPILL=` / `TPM=` / `SLM=` / `REG` on the runtime cliloader kernel-name line.** `ocloc` offline spill is exactly right in some cases (one splice matched 2688 B) and wrongly 0 in others (4 cases of a tiling sweep). Choose candidates only by runtime measurement.
3. **Static ISA and runtime timing play different roles.** The ISA dump shows the machine-code structure; cliloader device time judges performance. Attributing by removing a specific operation with a code toggle can change what is being observed, because IGC reschedules/reallocates the whole program (removing only the dequant of an int8 operand path made it slower, 28.1 -> 32.9 us, B580 MEASURED).
4. **A/B without rebuilding**: compile the runtime-dumped jit prelude (`OV_GPU_DUMP_SOURCES_PATH`, needs a `-DENABLE_DEBUG_CAPS=ON` build) + the working-tree `.cl` with `ocloc` (an ocloc splice). The ISA was confirmed byte-identical to the runtime IGC dump (§4.6).
5. **A plain `inline` helper changes the IGC optimization pipeline itself.** Only `__attribute__((always_inline))` gives ISA identical to the inlined code (§4.8).
6. **Read the register allocation mode of every arm.** IGC falls back from hybrid to graph-coloring allocation for the whole kernel (uniform branches, long live ranges, conversion temporaries), which also reschedules unchanged loops; compare `//.RA type` and `numGRF` before attributing a change (§4.4.2).

---

## 4.1 Kinds of spill and terminology

| Term | Where it shows up | Meaning |
|---|---|---|
| spill (fill/store) | IGC `.asm` header `//.spill size N`, `//.spill flag store`; cliloader `SPILL=N` (runtime kernel-name line) | bytes the register allocator could not fit in GRF and moved to scratch (= thread private memory) |
| private memory / TPM | `.asm` header `//.private memory size N`, `.zeinfo` `*private*/*scratch*`; cliloader `TPM=N` | **A private array in the source is allocated in scratch.** It can be caused not by a register shortage but by *accessing a private array with a runtime index* (§4.9-A). In that case it is separate from spill |
| numGRF | `.asm` `//.thread_config numGRF=128\|256`, cliloader `REG128/REG256`, `.zeinfo grf_count` | GRFs per thread. 128 vs 256 trades off against thread/EU occupancy (§4.5) |
| SIMD | cliloader `SIMD16` etc. | subgroup size |
| `-abortOnSpill 4` | `.asm` `//.full_options` line (present in every dump) | IGC vISA option. **Do not judge spill with `grep spill`**: every dump matches because of this option string (a script that counts it reports spill everywhere). Read the spill size from the `//.spill size` header and `.zeinfo` |

It can also be queried with `CL_KERNEL_SPILL_MEM_SIZE_INTEL` (clGetKernelWorkGroupInfo); on DG2 it reported spill > 0 at 128 GRF and less at 256 GRF than at 128 GRF for the same kernel, as expected (DG2 MEASURED).

`TPM=N` was matched against `//.private memory size N` on one kernel (cliloader `TPM=576` = runtime IGC dump `//.private memory size 576`); it was not verified against the cliloader source.

### 4.1.1 VTune GPU Hotspots: actual use and interpretation limits

VTune was used for analysis on a real B70 (Xe2, `GPU.1`, PCI device `0xe223`). The following are observations confirmed from saved results, kept distinct from confirming a source-level cause.

| Case | Observation | Scope of interpretation |
|---|---|---|
| B70 GPU Hotspots collection, an attention prefill kernel | occupancy 99.0%, XVE active 47.8%, stalled 52.2%, average 5.581 ms / 2 instances | Even with high occupancy, about half of the XVE time was stalled. A real example that occupancy alone cannot determine throughput or the cause. |
| Follow-up comparison of the OpenCL kernel with the reference kernel | SBID stall 59.1% vs 34.2%, barrier stall 10.6% vs 2.5% | Formed the bottleneck hypothesis that dependency/barrier waits weighed more in the OpenCL kernel. SBID is a scoreboard dependency stall, not a direct measure of memory-bandwidth saturation. |
| Follow-up source correlation | source/DWARF mapping was fine, 0 stall PC records in the VTune result DB | Even with correct mapping, without sampled stall PCs a stall cannot be attributed to a specific OpenCL line or ISA instruction. This collection is not source-line bottleneck evidence. |

#### Collection environment and checks when reproducing

- With VTune 2026.2/2026.3 on the B70 Xe driver, the system `intel-metrics-discovery` 1.13.545 failed to initialize. Building Metrics Discovery 1.16.190 and putting its `lib` at the front of `LD_LIBRARY_PATH` made counter collection work. This was a workaround with a temporary build, not a general install location.
- On a 2-GPU system, specify the OpenVINO workload with `-d GPU.1` and give VTune the confirmed dGPU PCI BDF with `-knob target-gpu=...`. The recorded collection used `target-gpu=0:3:0.0`. Device ordinals differ per system, so re-check the BDF.
- Collection form (replace the target workload and BDF for the current machine):
  ```bash
  vtune -collect gpu-hotspots -knob target-gpu=0:3:0.0 -- \
    python <workload> <args>
  ```
  Verify the OpenVINO `GPU.1` selection and the VTune BDF selection separately. For a performance A/B, collect the same workload into separate result directories, and verify in the results that GPU metrics and the actually selected kernel were recorded.
- Xe/i915 counter collection can be blocked by kernel security settings: `dev.xe.observation_paranoid` and, on older i915, `dev.i915.perf_stream_paranoid` were needed. `kernel.yama.ptrace_scope` also affected source attach (Ubuntu setup commands: chapter 07 §7.3). Use privileged sysctl changes only when needed, check the organization's security policy, and restore the original settings after collection. They need root: the user runs them; an agent runs them only after the user's explicit approval.
- To preserve the JIT kernel sources generated by OpenVINO, set `OV_GPU_DUMP_SOURCES_PATH=<dir>` (a debug option: needs a `-DENABLE_DEBUG_CAPS=ON` build, §4.3.2) together with `OV_GPU_MAX_KERNELS_PER_BATCH=1`. The latter guarantees a separate source file per kernel. These files are not a compile option that enables VTune source mapping itself; they are used to identify the mapped kernel and cross-check it against the ISA.
- Even though a `GTPin` instrumentation failure warning was printed, that collection still produced GPU metrics for the target B70. Do not judge the whole collection as failed from the warning alone; check the result's GPU/device data and the actual metric rows.
- Map the `InternalAddress` in VTune results only to `.text.<kernel>` of the **exact zebin** stored in that result archive. A separate IGC dump can differ in `.text` size (observed case: 128 B), so do not apply addresses across them as is.

#### From observation to a verified optimization

Stall shares point at candidates; only a device-time A/B with an output check confirms one.

> **Case (attention kernel, B70, MEASURED):** after the high SBID/barrier share, a prefetch that puts independent work between a load and the next barrier took a model run from 388.04 to 381.54 ms (re-verification average 381.17 ms, output MD5 identical); a 32-row prefetch was no better than 16 rows and was dropped.

> **Case (attention kernel, B70, MEASURED):** merging two f16 reads into one gained 3.33 ms (0.64%, 521.01 vs 524.34 ms, same build, output MD5 identical) and moved VTune with it (kernel span -2.9%/-5.2%, Send stall 22.0–24.8% -> 21.0–22.7%, SBID stall 43.9–45.5% -> 41.5–43.5%); a single small gain, no guarantee for other GPUs or models (chapter 05 §5.5).

When re-collecting, the minimum items to record are the VTune version, driver and Metrics Discovery versions, GPU BDF, workload/repetitions, the actually selected kernel, collection knobs, metric definitions, and the result archive identifier. GPU Hotspots active/stalled ratios are for finding bottleneck candidates. Confirm optimization attribution with before/after collections under the same conditions, a device-time A/B and a correctness check; without stall PCs, withhold conclusions at the ISA/source-line level.

> **Case (attention kernel, A770/DG2, MEASURED):** the original OpenCL kernel showed XVE active 15.6% / stalled 81.8%, occupancy 47.9%, XMX active 2.0%, spill 7,872 B, while the reference kernel had similar occupancy but XMX active 24.4–24.5%; this showed underuse but did not by itself prove a bandwidth bottleneck, and each candidate narrowed with VTune/GTPin (loop unroll, gather/packing, bounds checks) was confirmed with a source-injection ABBA on device time (chapter 06 §6.3).

The B70 and DG2 numbers above come from different devices and workloads.

---

## 4.2 Diagnostic tool 1: cliloader (runtime ground truth)

Usage (B70, an OpenVINO GenAI `llm_bench` run):
```bash
# setupvars.sh wipes "$@" with `set --`, so save the args before source (see chapter 05)
ARGS=("$@")
source <build>/ov_install/setupvars.sh
cliloader -d -dv \
  python <llm_bench>/benchmark.py -d GPU.1 -m <model> -n 1 -ic 4 -pf <prompt.jsonl> 2>&1 \
  | grep -E "<kernel_pattern>"
```
- `-d` = device performance timing, `-dv` = attach SIMD/REG/SPILL/TPM/SLM/GWS/LWS to the kernel name (`cliloader` is built from opencl-intercept-layer). `-n 1 -ic 4` is enough for kernel timing (~2 min); for the e2e 1st token use `-n 3 -ic 256`.
- Example output:
  `<kernel_name>__<hash>_sa SIMD16 REG256 SLM=107008 GWS[ 112 x 1024 x 1 ] LWS[ 16 x 32 x 1 ], calls, time_ns, %, avg, min, max`
  `<kernel_name>__<hash>_sa SIMD16 REG128 SLM=1152 GWS[ 16 x 128 x 2 ] LWS[ 16 x 8 x 1 ]`
  When spill is 0, `SPILL=` does not appear on the line.
- Report files: a reference-build vs development-build report pair over a full LLM decode run (gemma-4-26b, 2040 tokens) gave per-kernel-group device-time totals (16.5 s total).
- Limit: cliloader `-d -dv` is host-bound and hides a 2.2 ms kernel gain in the total time. Compare by the sum of per-kernel device times and do not confuse it with e2e. In the same reports, wall 23.3 s vs device 16.6 s: 29% is not device time.
- **occupancy% is not a speed metric**: in one tiling sweep the highest occ% (70%) was the slowest (6.86M ns, B70 MEASURED, §4.11-3).
- Verification trap: if "measurements that look like different configs are byte-identical", the toggle was not applied (args lost to setupvars `set --`, or the model path never launched the kernel under test). First check whether SLM/GWS/LWS are identical.

---

## 4.3 Diagnostic tool 2: IGC dump (static ISA, no observer effect)

### 4.3.1 Dumping at runtime
```bash
IGC_ShaderDumpEnable=1 IGC_DumpToCustomDir=<dir> \
OV_GPU_MAX_KERNELS_PER_BATCH=1 \
<ov_gpu_func_tests> --gtest_filter=<case> --device_suffix=<n>
```
- `OV_GPU_MAX_KERNELS_PER_BATCH=1`: each kernel is compiled as a separate program, so there is 1 entry per dump (`*_simd16_entry_0001.asm`). Without it, several kernels share `entry_0002.asm` and identification is hard. Side effect: it hides `FUNC()` name collisions under batching (§4.7).
- File names are hashes, not kernel names. Identify by content: `grep -lE 'kernel <kernel_name>' <dir>/*.asm`.
- On a multi-GPU system select the device explicitly with `--device_suffix=<n>`: without it the test runs on the iGPU, possibly with another implementation, and the comparison is invalid.
- Dump outputs: `.asm` (final GEN), `.visaasm`, `.ll` (`*_beforeUnification.ll`, `*_afterUnification.ll`, `*_optimized.ll`), reg info, `*_options.txt`, `*_internal_options.txt`, `.zeinfo`.
- **Do not use `cliloader --dump-kernel-isa-binaries`**: the output is raw GEN, not a zebin ELF, so `ocloc disasm` fails with "Invalid or missing ELF header".

### 4.3.2 Runtime source dump (getting the jit prelude)
`OV_GPU_DUMP_SOURCES_PATH=./` (+ `OV_GPU_MAX_KERNELS_PER_BATCH=1`) dumps each kernel as a **standalone `.cl` with all `#define`s prepended** (`clDNN_program_*.cl`). This is the input to the §4.6 splice. This env var is the `GPU_DUMP_SOURCES_PATH` property (`internal_properties.hpp`) and needs the `OV_` prefix + an `ENABLE_DEBUG_CAPS` build. The runtime appends `/* Build Log: ... */` at the end of the dump, so strip it before comparing.

### 4.3.3 Offline compile with ocloc
```bash
IGC_ShaderDumpEnable=1 IGC_DumpToCustomDir=./occ \
ocloc compile -file X.cl -device bmg \
  -options "-cl-mad-enable -cl-std=CL3.0 -Dcl_intel_dot_accumulate -Dcl_intel_global_float_atomic \
            -Dcl_intel_subgroup_matrix_multiply_accumulate -Dcl_intel_subgroup_split_matrix_multiply_accumulate" \
  -internal_options '-cl-intel-greater-than-4GB-buffer-required -cl-intel-has-buffer-offset-arg -cl-store-cache-default=2 -cl-load-cache-default=4'
```
- `-device bmg` = B70/B580 (Xe2). **`xe2` is interpreted as the lnl-m iGPU**, so do not use it. DG2 is `-device dg2`.
- `-cl-mad-enable` must be inside `-options`. At top level it is ignored.
- The authoritative source for build options is the dumped `*_options.txt` / `*_internal_options.txt` (in code: the kernel generator's `get_build_options()`). They differ per kernel: one DPAS kernel used the 4 `-D` above + `-cl-mad-enable -cl-std=CL3.0`, a sibling kernel only `-cl-mad-enable -cl-std=CL3.0`. Pass the internal options too, as production does; a splice with `-cl-std=CL2.0` and no internal options is not the production build.
- What to read in the `.asm` header: `//.instCount`, `//.thread_config numGRF=`, `//.spill size`, `//.private memory size`, `//.full_options`. Useful greps: `grep -oE '^//\.instCount [0-9]+'`, `'^//\.spill size [0-9]+'`.
- Mistake to avoid: the `open(p,'w').write(f(open(p).read()))` pattern empties the file before reading -> the kernel compiles empty: "Build succeeded, `kernels: []`", no `.asm`.

### 4.3.4 Disassembly (`iga64`)
Extract the kernel `.text` from the zebin ELF, then disassemble it with `iga64`:
```bash
readelf -S -W X_bmg.bin | grep '] .text.<kernel_name>'   # check offset/size
dd if=X_bmg.bin of=kernel.gen bs=1 skip=<off> count=<size>
iga64 -p=xe2 -d kernel.gen > x.asm                        # Xe2/Battlemage; a raw nGEN blob also works as is
```
- Usually the `.asm` in the IGC dump is already text, so `iga64` is only needed (a) when extracting directly from a zebin, and (b) for a oneDNN microkernel's nGEN blob (`micro::Package::binary`, below).
- **The GEMM of a kernel built on oneDNN microkernels is not visible in the IGC dump** (e.g. the reference attention kernel). The dump only has the wrapper; the GEMM is a `dpas.8x1 ... null` dummy + a `0xFADECAFE` sentinel placeholder, and the real GEMM is spliced in after compilation (chapter 07 §7.1). Compiling such a `.cl` with ocloc yields a `DUMMY_DPAS` clobber and ~709 fake instructions -> do not quote numbers from it. The real blob was obtained by temporarily adding an env hook to the kernel generator that writes the GEMM's `micro::Package::binary` to a file right after the microkernels are generated, and was read with `iga64 -p=xe2 -d <blob>.bin` (the hook was reverted after use).

---

## 4.4 Reading ISA: signature -> meaning

Xe2 ISA syntax (B70/B580): memory uses LSC opcodes, not `send` (`load.ugm.d8u32.a64`, `store.ugm...`, `load_block2d.ugm.d8v`); `send` shows up for messages that are not LSC memory opcodes (barrier/fence/EOT etc.) (SLM access uses the `load.slm`/`store.slm` LSC opcodes). `(16|M0)` = all lanes, `(1|M0)` = SIMD-1 (only 1 of 16 lanes used). Line format `(pred) opcode (exec|Mask) dst src... {deps}`.

| ISA signature | Meaning | Remedy / measured case (hardware, source) |
|---|---|---|
| many `load.ugm.d8u32/d16u32 (1\|M0)` | SIMD-1 scalar gather wasting 15/16 lanes. Usually a per-row scale/zero-point load | one wide load with one row per lane, then `sub_group_broadcast`: 128 -> 0, instr 4154 -> 3504 (int8 attention kernel, B580 MEASURED) |
| `load.ugm.d8u32 (16\|M0)` x72 + `d16u32` x24 | mid-size per-lane gather (no wasted lanes, too many messages) | the reference kernel used 27 `d32x16t/d32x32t` wide transposed block loads (B580, static ISA) |
| `load.ugm.d32xKt` (K=16,32) | wide transposed block load in 1 message | target form |
| `load_block2d.ugm.d8v` / `load_block2d.ugm.*` | 2D block read (incl. VNNI transform) | 144 B rows after relaxing a block-IO alignment gate: 256 scalar gathers -> ~13 block reads (B70 MEASURED, §4.9-B) |
| `dpas.8x8` count / density | systolic matmul | count per loop body; a body with 26 dpas / 13 block2d showed 52 = 2 x 26 because IGC peels the first loop iteration (§4.10-7) |
| `dpas.8x1 ... null:f` + `0xFADECAFE` | **microkernel placeholder dummy**. Not actual compute | §4.3.4 above |
| many wide `mov` (`<2>`, `<4;1,0>` strided) | int8 -> f16 widen + VNNI repack mov-storm | an int8 attention loop body: 1250 mov (1181 wide) vs 352 in the reference kernel's wrapper; of 679 mov in one matmul region, 609 were strided reshapes, 0 pure renames (B580). The VNNI repack is IGC's floor; the convert part is not (next row) |
| per element: `mov rA.n<1>:b rB.k<4;1,0>:b`, `mov <2>:w <- :b`, `mov <2>:hf <- :w`, `mov :uw <- <2;1,0>:uw` | `(half)(char)((w >> 8b) & 0xFF)` / `(half)nibble`: byte deinterleave, widen, convert landing strided, repack = 4-5 `mov`s per element before the `(q - zp) * sc` | exact widen on a 16-bit word of the read (`as_half(0x6480 ^ b) - 1152`): `bfn`/`shr`/`xor` + `add`, packed. An i8 attention loop at d=256: 7,690 -> 5,842 instr, `mov` 5,147 -> 2,003, -11% per call (B70 MEASURED, chapter 03 §4.8) |
| 16 `mov rX:hf <- rY:hf` (or `:w`) right after a branch merge, feeding `dpas` | phi copies: a DPAS operand written on two paths (e.g. read, then conditionally zeroed) gets one copy per row | write each row once on every path, e.g. AND the extraction with a `sub_group_broadcast` mask instead of an `if` (a cache-block read: 565 -> 508 us, chapter 02 §4.5) |
| `load_block2d.ugm.d32t` | 32b **transposed** 2D block read (`read_transpose_32b_*`) | used where an operand must be transposed on load |
| `load.slm.d64x64t` followed by 8 `mov (16\|M0) rX<1>:d rY<2;1,0>:d` | a `ulong4` block read (`intel_sub_group_block_read_ul4`) reinterpreted as `int8` (`as_int8`): a SIMD16 ulong vector and an int8 vector sit differently in the GRF, so every read is deinterleaved | a wide SLM read of a staged operand: +256 movs per tile at d=128, +128 at d=64; won only where the loop was memory-bound (d=512: -21..-31% together with other changes; d=128: +1.4..+4.0%) (B70 MEASURED, chapter 02 §5.4) |
| `mov rX<2>:hf ...:w` followed by `:uw<2>` repack | a half intermediate forces the dword-stride (`<2>`) layout | half dequant 144 instr/93 mov vs float 134/83 (microbench). **Do the dequant arithmetic in float, `(half)` once at the end** in new code. In existing half code this changes the rounding (q = 1, zp = scale = 0.300048828125: 0.2100830 with half intermediates vs 0.2099609 in float, one f16 ULP), so it is a precision-changing change that needs an accuracy check, not a bitwise one (chapter 03 §0, §9.3) |
| `r[a0]` (indirect register addressing) | private array accessed by a lane-varying loop variable/runtime index | `r[a0]` 2 -> 274, **1.8x slower** (a u4 KV-cache writer kernel, B70 MEASURED, §4.10-1) |
| `//.private memory size N` / cliloader `TPM=N` + scratch store/load in the hot loop | runtime-indexed private array -> scratch. ISA proof: scratch stores/loads inside the hot loop next to the code that produces / indexes the array (here a store right after `math.exp` -> `cmp lt 0x7F800000` -> `sel 0x3F800000`, a load right after `asr 4` (/SG) + `mul 64` (float x 16 lane stride); store 2 + load 2 per iteration) | an attention kernel, `TPM=128`. Replaced with a select chain -> private ops 4 -> 0, inst 3646 -> 3628, device 0.8% (§4.9-A) |
| the same `TPM=N` at **every shape**, appearing after a compiler upgrade, no `//.spill size` | a private array whose (uniform) runtime index the new IGC no longer promotes; `*_optimized.ll` still holds the `alloca` (LLVM may merge two helpers' arrays into one slot) | a KV-cache writer kernel: `TPM=576` = `[2 x [9 x half]]` x 16 lanes under IGC 2.41; compile-time indices -> no private memory, 322 -> 172 us (§4.9-A) |
| `//.spill size` > 0 / SPILL= | register spill. Common when many individual gathers are live at the same time | §4.9 |
| backward branch (goto/jmpi target label on a **smaller line number**) | a real rolled loop. A forward `goto` is a lane-predicated skip | awk to find loop body boundaries. Two tilings of one kernel: body lines 620-2981 (2361 lines) vs 629-5201 (4572) (B70) |
| sharp drop in `goto`/`join` count + `load.ugm.d32x8t` 51 -> 27 | the unroll is lost (the loop goes back to rolled) | §4.10 guard shape |
| change in `sync.nop/allrd/allwr` count | SWSB dependency annotation. +-1..5 jitter is common. A sync increase unrelated to barriers is usually a schedule change | An ISA A/B grade that counts `sync` as a heavy op downgraded 74 of 86 cases on jitter alone (§4.6.4). Can be ignored if the send/dpas/math/load/store/CALL counts do not change and no barrier was added in the source |
| `//.thread_config numGRF=256` / `-TotalGRFNum 256` | 256 GRF mode | §4.5 |
| zeinfo `disable_mid_thread_preemption` true -> None | **an IGC size threshold (~600 instr)**, not a functional change. Across 109,802 cached compilations, true if instCount <= 598, absent if >= 601 (none at 599/600) | When a small kernel crosses ~600, this key flips |
| `call`/`ret` present | a helper was not inlined | 0 call/ret is the normal state when every helper is inlined |
| `math.exp`/`math.inv` count | transcendental cost (e.g. softmax) | an attention loop body (head 128, f16): of 379 instr, softmax 180 (47.5%), dpas 32 (8.4%) (B70 MEASURED) |

### 4.4.1 Region profile (splitting the ISA into regions)
Split the loop body into regions using landmark instructions (first dpas, `math.exp`, SLM barrier `send`, `store.slm`) and compute instruction ratios (e.g. in an attention loop: first matmul dpas L4119-4661, exp L5161-5252, second matmul dpas L5459-6433). This is a **static instruction count**, not time. As in §4.11 below, there are cases where static counts and time disagree, so always confirm with ablation/measurement.

### 4.4.2 Register allocation mode (`//.RA type`)

The header of the IGC `.asm` dump names the register allocator that produced the kernel (`//.RA type`) and the GRF count
(`numGRF` in `//.thread_config`). IGC tries its hybrid allocator first (`HYBRID_BC_RA`) and falls back to graph coloring
(`GRAPH_COLORING_FF_BC_RA`, `GRAPH_COLORING_FF_RA`, `..._SPILL` with spill) **for the whole kernel**. The fallback also changes
the schedule of loops that did not change.

| Seen trigger (Xe3p, IGC 2.43) | Fix that restored hybrid allocation |
|---|---|
| Many uniform branches: a page-tail mask written as nested ternaries gave a branch per page and dword in every masked tile | Branch-free mask (clamp, shift, select; chapter 10 §10.6) |
| Operands live across two loops (loop-carried pressure), even after the peak pressure was lowered | Keep them only through the loop that needs them; reread them from local memory in the other loop |
| The byte-split and interleave temporaries of builtin e4m3 conversions | Strided vISA conversions (chapter 08 §8.3, pattern 6) |

- The trigger is kernel-specific: the same branch shape set the mode in one kernel and not in another (chapter 10 §10.6).
  Change one candidate at a time and read the line after each change, on every program the change reaches (head sizes, M).
- Read `numGRF` with it. Automatic GRF selection can pick a different count for each variant; force it with
  `-cl-intel-128-GRF-per-thread` / `-cl-intel-256-GRF-per-thread` (for an injected program through its options file, chapter 07
  §7.1) to compare variants at equal GRF as well as with the compiler's own choice.
- `IGC_VISAOptions=-dumpRPE` writes the per-instruction register pressure (`.rpe`), but only when graph coloring runs.

> **Case (attention prefill kernel, Xe3p, MEASURED, no numbers):** the slow builds of the kernel were the graph-coloring ones, and every fix that restored hybrid allocation (a branch-free mask, a shorter live range of extra operands) was faster; a variant with lower peak pressure but operands still live across both loops stayed in graph-coloring mode.

---

## 4.5 256 GRF mode and the occupancy trade-off

### 4.5.1 Method
`-cl-intel-256-GRF-per-thread` build option, added by the kernel generator's `get_build_options()`. Doubling GRF halves threads/EU (Xe2 GRF is 64 B: 128 GRF = 8 KB/thread, 256 GRF = 16 KB; Xe-HPG GRF is 32 B: 4 KB / 8 KB). A per-architecture default is legitimate when measurement supports it:

> **Case (attention kernel, DG2, MEASURED):** every measured tile spilled at 128 GRF, so the kernel always compiles with 256 GRF on Xe-HPG.

The reference (oneDNN-microkernel based) attention kernel compiles as REG256 when its GEMM needs more than 128.

### 4.5.2 Decision table (all MEASURED, attention kernels)

| Case | Effect of 128 -> 256 GRF | spill | Verdict | Notes |
|---|---|---|---|---|
| f16 prefill q=4096 (llama-3.1-8b), **default tiles** | 2.18M -> 2.73M ns (**25% slower**) | 0 -> 0 | 256 is not free | B70, fixed at 2800 MHz |
| same model, **large tiles + 256 GRF** (larger query/key tiles, 8 subgroups per WG, 64 x 64 WG tile) | 1,796,200 ns vs the reference kernel's 1,930,454 (**7.0% faster**; 17.7% vs the default tiles) | large tiles spill at 128 GRF | gains only when **tuned as a pair with the tiles** | same conditions. The configs with the largest subgroup tiles all spill 3.8-19 KB at 128 GRF |
| prefill at head 72 (scalar-gather state) | 9.57 -> 14.12 ms (**47% slower**) | 2688 -> 0 | removing spill is not a gain. The bottleneck is the LSC message count | B70 |
| u4 cache, head 64, gather-bound (gpt-oss-20b) | 1,474,574,702 -> 2,502,030,737 ns (**+70% worse**) | 5952 -> 0 | for a kernel that hides gather latency with thread count, 256 GRF is a loss. The fix that finally won *increased* spill from 5952 -> 13760 B | — |
| decode at head 512 | 256 GRF on par with doubling the subgroups per WG (157.1 vs 158.6M), a loss at head 256 | - | not the answer | — |
| DG2 (SG8) prefill tile sweep | 256 GRF + 16x16 tile + 4 subgroups along the reduction axis: spill 0. 128 GRF spills 3.8-11 KB in every config. 16x32 / 32x32 tiles spill even at 256 | - | Xe-HPG default 256 | small DG2 prototype, not a proof of optimality for a product kernel |

### 4.5.3 Rules
- **Do not make spill bytes the objective function.** Scratch is L1-resident, so it is cheap compared with 192 scattered messages. First look at *why* many values are live at once (128 independent gathers).
- 256 GRF wins only "when large tiles spill at 128 + the tiles are grown together". Turning on 256 alone with the default tiles is a loss.
- Occupancy has two axes (WG count vs threads/WG). Doubling the subgroups per WG (8 -> 16) was 2.07x faster in an attention decode kernel at head 512 (1.26x at head 256), while the same knob was neutral/worse at head 128; the discriminator was the number of output tiles per subgroup (>= 16) (B70 MEASURED). A knob that was "neutral" on one shape is not a dead knob.
- A GRF-mode debug switch can be overridden by a per-architecture force (the DG2 case above) or compiled out of the default build. Check the build option string (`*_options.txt`) before trusting a 128/256 comparison; a real comparison may need a separate code change.
- SLM occupancy: Xe2 Xe-core SLM 128 KB, DG2 64 KB. The hypothesis that a larger tile lowered occupancy by growing SLM 17536 -> 25728 B was **refuted by device measurement** (§4.11-3).

---

## 4.6 A/B without rebuilding: ocloc splice

### 4.6.1 Principle
jit constants (tile sizes, feature switches, shape constants ...) are `#define`s prepended to the source, so they can be changed without rebuilding OpenVINO. Take the prelude of the runtime source dump (everything before the kernel file's own body; pick a stable marker line such as its first `#pragma OPENCL EXTENSION` or its first own `#define`), delete the `#define`s to be swept from the prelude with `sed` and supply them again via `-D`/`#define`, append `#include "<worktree>/<kernel>.cl"`, and compile with ocloc (§4.3.3).

### 4.6.2 Splice tools worth building (none ship with the repository)

| Tool | Purpose |
|---|---|
| splice table | one table of HEAD vs working tree x a few jit settings (`inst spill dpas block2d load.ugm` + any feature-specific counter) |
| mode-sweep ISA A/B (`{dump,compile,ab,all} [case]`) | sweeps every mode of a kernel (data type, layout, feature). Modes not targeted by the change must have an **identical instCount and opcode histogram** |
| splice with a typo guard (`{splice,check}`) | `NAME=VALUE` (replace), `+NAME=VALUE` (add a constant not in the dump), `-UNAME` (undefine; for `#ifdef` tests). A name not in the dump is an error. `check` first proves that the HEAD `.cl` reproduces the dumped ISA exactly |
| batch-dump splice | cuts one kernel's jit section out of an IGC ShaderDump **batch** `.cl` (several kernels separated by `//====`) and appends the working-tree `.cl`; compiles with the runtime `-options`/`-internal_options` and prints instCount / private memory / spill; can synthesize other shape constants from one dump |
| standalone probe (`.cl` + host `.cpp`) | reproduces the runtime-generated jit prelude by hand, compiles it with `ocloc` (+ISA inspection), and runs a synthetic problem on the GPU for numerical verification (§4.12) |
| builtin form probe (`.cl`) | checks whether M=1/2/4 `intel_sub_group_f16_f16_matrix_mad_k16` is accepted by IGC, the dpas rep-count, and the 2D block transpose/transform forms (ocloc only) |
| microbenchmarks | §4.12 |

A splice that depends on saved dumps breaks when they are deleted or a driver upgrade makes them stale: take a fresh dump and rerun `check`.

### 4.6.3 Proof of reliability (mandatory procedure)
To trust a splice result, **first reproduce a known reference**.
- Spill: in one kernel the HEAD splice reproduced **spill 2688 B**, the value cliloader reported on the device (B70). The same table showed that switching a jit feature off (`=0`) matched HEAD on every counted metric (instCount/spill/dpas/block2d/load.ugm): a metrics match, not a proof of identical code, which only an exact disassembly comparison gives (§4.6.4, chapter 05 §5.2.4).
- `ocloc` ISA == runtime IGC dump, exact match for one tiling: dpas 32=32, load_block2d 16=16, send.ugm 98=98, total instr 3039=3039, spill 0=0, identical ISA hash (B70).
- A dump from another build (e.g. a reference build) cannot be reproduced with the current `.cl`: use a dump of the build whose source you splice. On a fresh IGC 2.41 batch dump, a KV-cache writer's HEAD `.cl` reproduced the runtime kernel exactly (instCount 4554, private memory 576, B70).
- Limit: ocloc build options differ from OV, so **compare absolute instCount/spill only between rows of the same table**. dpas / block2d / load.ugm counts are structural and meaningful.

### 4.6.4 Offline A/B system
An offline A/B harness (build your own; it is not part of the repository) compares a base revision with the working tree at these levels, keeping snapshots and a compile cache:
| Level | Compared object | Meaning |
|---|---|---|
| L0 | source text to be embedded (`embed()`: reproduces `kernels_db_gen.py`, §4.7) | comment/indentation changes are L0-identical (comments never reach the runtime) |
| L1 | `clang -E` token list | same tokens apart from whitespace rearrangement. Compare token lists so that `const int` vs `constint` are distinguished |
| L1' | IGC front-end IR (`*_beforeUnification.ll`) | adding parentheses is L1'-identical/L1-different |
| L2 | ocloc ISA metrics: `//.instCount`, `numGRF`, opcode histogram (predicates stripped), `.zeinfo` execution_env (`slm_size`, `grf_count`, `barrier_count`, `eu_thread_count`, scratch/spill/private) | grade A=matching metrics, not identical ISA (operands, immediates and instruction order are not compared; identity needs an exact disassembly comparison), B=heavy ops identical + no scratch increase + inst +-0.5% (needs measurement), C=everything else |
| `pset` | host-only change: jit (name,value) multiset equality | proof that the kernel is unchanged |
| `built` | after the build, whether the text is in the `.inc` (chunks joined), the linked `.so`, and `ov_gpu_unit_tests` | §4.7 |
| other device | ocloc compile TSV for another device such as DG2 (`rc, sg, dpas, dpas_forms, simd, numGRF, spill, slm, inst`) | spill is **the ocloc compiler's reported value, not the device's runtime value** |

Cost in one such harness: 2332 configs + 6110 synthetic jobs, 32 cores `-j 28`: cold L1+L2 ~30 min, one side cached ~10 min, L1 only 2-3 min. A token-key cache skips compiling configs with identical tokens, and L1-identical jobs can reuse the base compile (valid because ocloc is deterministic in its input tokens; provided no `#if` was added on macros that only the driver front-end predefines). After modifying the harness, rerun its self-test (negative controls).
C-grade diagnosis: keep the IGC dumps of both compiles, normalize `%name`/labels, and diff in the order `beforeUnification -> afterUnification -> optimized -> ISA` to find the **first stage that differs** (§4.8).

---

## 4.7 Kernel embedding path (.cl -> .inc) and verification

- `ocl_v2/*.cl` is not read from disk at runtime. The codegen embeds it at build time into `build/src/plugins/intel_gpu/graph/impls/ocl_v2/codegen/include/gpu_ocl_kernel_sources.inc` (**no `src/` after `intel_gpu/`**; an `.../intel_gpu/src/graph/...` copy in an old build tree is stale).
- **Add every new `ocl_v2` `.cl` (kernel entry or sibling header) to `GPU_OCL_V2_KERNEL_SOURCES` in `ocl_v2/sources.cmake`.** That list is the codegen's dependency list (there is no GLOB). The generator itself lists the directory, so an unlisted file is embedded whenever the codegen runs for another reason, but adding or editing it alone does not rerun the codegen: the build silently keeps its old contents or none.
- The `.inc` splits long kernels into adjacent raw-string chunks (`)__krnl"` newline `R"__krnl(`), so grep misses tokens at chunk boundaries. Exact check: join the chunks before comparing, and search the linked `bin/intel64/<cfg>/libopenvino_intel_gpu_plugin.so` and `ov_gpu_unit_tests` (which statically links the graph library and so has **its own kernel copy**: if only the unit-test relink is stale, the old kernel runs). Run it after linking finishes (a .so that is still being written gives a false negative). Under 1 s with mmap.
- With several build trees (e.g. Debug and Release), the `.inc` and `.so` can get out of sync after an interrupted build. Check the `.so`.
- Codegen rules (`src/plugins/intel_gpu/src/graph/common_utils/kernels_db_gen.py`):
  - Only **top-level** `ocl_v2/*.cl` are kernel entries (not recursive). Sibling headers are also top-level `.cl` and are included by name.
  - A non-batch `#include "x.cl"` is inlined at build time, **1 time** per kernel (a second include is silently ignored unless it has `[[no_opt]]`). An include that fails to resolve is **silently replaced with `''`**. Batch-header includes are hoisted to the top and resolved at runtime.
  - Strips comments, minimizes whitespace, removes unused `#define`s, adds an `#undef` for every `#define`. Except for an include guard **with no body** (`#ifndef X`, `#if !defined(X)` or `#if !defined X` directly followed by `#define X`; `detect_guard_patterns()`, also used by the kernel_selector `primitive_db_gen.py`): it stays defined for the rest of the batched program, so the second kernel skips the guarded block.
    - Code that depends on per-kernel JIT macros (helpers, tile sizes): a classic include guard is wrong there. Use a sentinel with a body (`#define X_INL 1`), which is `#undef`'d after each kernel.
    - JIT-independent declarations shared by several kernels (an `enum`, a `struct`): a bodyless guard defines them once per program, which is what they need. A guard with a body, or a condition without its own guard (`#if FOO && !defined(OTHER_H)`), lets the second kernel define them again: "redefinition of ...". Batch headers are placed above every kernel of the program, so a `!defined(<batch header guard>)` check also sees a header pulled in by another kernel of the batch.
  - Several kernels share one OpenCL program (batching), so helpers/types use `FUNC(name)`/`FUNC_CALL(name)`. `OV_GPU_MAX_KERNELS_PER_BATCH=1` hides collisions.
- **Comments never reach the runtime, so a comment-only edit can be proven a no-op at L0** (§4.6.4).
- Runtime source dump == `embed(base)` minus only the `#include "include/batch_headers/..."` lines (byte-level proof). So splitting a dump into prelude/suffix and comparing the suffix with `embed()` of a revision also proves *which build the dump came from*. Record that revision as a full SHA, not `HEAD` (so the base does not silently change at the next commit).
- Host-only (C++) compile check: `c++ ... -fsyntax-only <file>` using `CXX_DEFINES/INCLUDES/FLAGS` from `<build>/.../ocl_v2_obj.dir/flags.make` (~3 s). The target uses `-Wall -Werror -Wmissing-declarations`, but `-fsyntax-only` does not report unused functions in an anonymous namespace (only codegen gives -Wunused-function).

---

## 4.8 `inline` vs `always_inline`: IGC pipeline switch

**Facts** (ocloc 26.22.38646.4, bmg, MEASURED):
- A plain `inline` helper is inlined by IGC, but the **whole module** goes through a different optimization pipeline. Extracting a 1-line `inline` address helper from an attention kernel made 121 of 122 configs of one kernel mode grade C (inst -72..+17).
- Control experiment: using an unrelated identity helper `inline int FUNC(id)(int x){return x;}` once -> **the same deltas reproduced** (three configs: -72, -28, +4), and configs of another kernel mode that never call that helper also moved (+18, +4). So the cause is not the helper's content but "the existence of a function that is not alwaysinline".
- IR evidence: `*_afterUnification.ll` is identical except for value names; the difference starts at `*_optimized.ll` (`nocapture readonly` is inferred on kernel args only in the helper build).
- Fix: `__attribute__((always_inline)) inline`, e.g. behind one project macro (`#define MY_INLINE __attribute__((always_inline)) inline`). The front-end IR still contains the helper and its calls (clang does not inline them), but IGC treats alwaysinline functions differently. Other intel_gpu kernels do not use always_inline, so they are already on the "other pipeline".

Cases where the ISA moves even with `always_inline` (because the LLVM inliner first simplifies the clone body with the argument values):
| Trap | Cause | Remedy |
|---|---|---|
| widened parameter cast | the kernel's `size_t lane` (= `zext(get_sub_group_local_id())`) becomes `(int)lane` in the helper -> at clone time `trunc(zext x) -> x` reuses the entry-block lane id, while the inlined code does a fresh zext at each use. mov -2/-4 | the helper takes both `size_t lane` (for size_t arithmetic) and `int lane_i` (for int arithmetic), and the caller does the conversion. **Switching to `uint lane` makes the size_t uses worse (more spill)** |
| branch on a parameter that becomes constant | with a feature switch off, a helper's `bool` parameter is the constant `true` -> the branch is removed at clone time -> different CFG, +16 `sync` | put that test at the call site or in an `#if` |
| passing combined coordinates | passing `x0 + sg_off` as one argument hoists it out of the unrolled loop and changes the order (+23 sync) | pass the leaves (`x0`, `sg_off`) separately and sum them inside the helper |
| **array inside the helper** | the inliner wraps the helper's own array in lifetime markers, changing stack allocation in a way the inlined code did not have. A spill-bound u4 attention config: scratch 7680 -> 7552 B | scratch arrays are declared by the caller and passed as `__private` pointers |
| loop-carried output | with a packed vector as a caller loop variable, SROA keeps the previous value as a phi; a helper-local vector drops it, shifting register allocation in a spill-bound config | use an out-parameter |

Principles: helper argument types match the caller exactly, unroll trip counts are macros, private arrays are indexed only by unroll constants, pointers carry an explicit `__private/__global`, no structs/globals. Helpers that use jit macros reading `shape_info` (dynamic-shape offsets and sizes) take `OPTIONAL_SHAPE_INFO_ARG`.

---

## 4.9 How spill / scratch was removed (only cases with evidence)

### A. Runtime-indexed private array -> select chain (TPM removed)
Symptom `TPM=128`: a small `float a[N]` (2 float x 16 lane x 4 B) is accessed with a runtime index `idx` (derived from the subgroup id) and moves to scratch: store 2/load 2 inside the hot loop.
```c
float sel = a[0];
#pragma unroll
for (int t = 1; t < N; ++t)
    sel = (t == idx) ? a[t] : sel;               // N is a compile-time constant
#pragma unroll
for (int rr = 0; rr < 8; ++rr)
    v[rr] = sub_group_broadcast(sel, lane0 + rr); // a runtime lane is an indirect reg move
```
Effect: private memory 128 -> none, in-loop private ops 4 -> 0, inst 3646 -> 3628, **device 0.8%** (an attention kernel on llama-3.2-1b).
General rule: **index private arrays only by unroll constants.** To select by a runtime value, use a select chain / `sub_group_broadcast`.

Second case, **uniform indices under IGC 2.41** (a u4 KV-cache writer): two `[2][9]` arrays indexed by subgroup-uniform runtime values (loop counts, `t / 2`, and `for (it < n)` loops) were promoted by IGC 2.36 and left in scratch by 2.41 (`TPM=576` at every shape; LLVM had merged the two helpers' arrays into one `alloca`). 256 GRF and IGC knobs (`ByPassAllocaSizeHeuristic`, `DisablePromotePrivMem=0`, `-disable-inlined-alloca-merging`) changed nothing. Fix: `unroll_for (it < 8) if (it < n)` loops, writes `if (s == slot) a[s] = v` over every slot, reads as a select chain, a separate tail variable. 322 -> 172 us per prefill call (qwen3-8b 8K). A `half16` with a runtime subscript also avoids scratch but costs 353 `r[a0]` accesses and was slower (chapter 02 §12 #14).

### B. Replace scalar gathers with block reads (spill disappears as a by-product)
A block-IO legality gate folded the 3 width/pitch/base alignment rules into a single `row_bytes % 64 == 0`, so 144 B rows fell back to **256 scalar gathers per subgroup per loop iteration**. Relaxing it to `%16` (+ moving the base down to the 64 B boundary and correcting with `x += prem/elem, w += prem`) gave spill 2688 -> 0. Details → 02-memory-io-prefetch-barriers.md.

> **Case (attention kernel at head 72, B70, MEASURED):** 9,570,971 -> 1,030,869 ns, 9.28x overall; the block-read change alone 6.96x; legality gates must keep each alignment rule separate.

### C. Better load geometry (scale/zp hoist)
Reading a per-row scale/zp inside the dequant loop gave 128 `(1|M0)` loads (int8, 64-wide rows). Use 1 wide load with one row per lane + `sub_group_broadcast` (a simple reg move when the source lane is a compile-time constant). **Keep the broadcast outside any per-lane guard** (it is collective). Out-of-range rows get scale/zp=0 (dequant result 0). 128 -> 0, instr 4154 -> 3504 (B580 MEASURED; a meaningful speedup was also confirmed on a real model).

### D. Tile/thread-count adjustment (MEASURED)
- Large tiles spill at 128 GRF -> the `256GRF + tile retuning` pair (§4.5).
- A host-side live-register estimate (count the arrays live across the hot loop: operand registers, per-channel scales/zero-points, scores, softmax state, accumulators; cap them at a **budget of 112**, below 128 GRF, compiler temporaries not included) is a coarse gate, not a predictor:

  > **Case (attention decode kernel at head 512, B70, MEASURED):** 8 rows per WG spilled 34432 B and ran 3.14x slower than the reference kernel, 1 row had no spill; estimate scores 136/164/220/332 matched spill 0/6400/15936/34432 B monotonically, but differences under ~15 GRF were not separated (136 had no spill, 126 had 640 B), so use it as a gate only.

- **Move invariant data out of registers instead of shrinking the rows per WG.** If the spill comes from data invariant across the hot loop, stage it in SLM or reload it per use; shrinking the rows per WG keeps the spill at 0 but multiplies the reads of everything else (01 §8.4).

  > **Case (attention decode kernel at head 512, B70, MEASURED):** the query operands and per-channel K scales/zero-points filled the registers; staging the query in SLM (read back per DPAS A operand) and loading the scales with each K read took 8 rows per WG from SPILL=17,408 B to 0 at 128 GRF, bit-identical, 630 -> 191 us/call at 33K keys (standalone probe); 256 GRF was no better once the spill was gone.

- Shrinking a tile vs shrinking the thread count (an attention kernel, B70): the narrower tile ran 146,417 ns (default 153,227); the config with fewer subgroups (8) and a 128-wide WG tile spilled 11776 B at 372,628 ns — "shrinking the tile wins, shrinking the threads collapses". For two of these configs **ocloc predicted spill 0 but spill occurred at runtime**.

  > **Case (u4 attention kernel, B70, MEASURED):** skipping the dead blocks of an unrolled loop gave 151,677 vs 158,422 ns, and placing a prefetch right after a reduction barrier 145,603 vs 151,866 ns (4.124%), reference kernel 147,825 ns; do not conclude spill or the cause of a regression from REG128 alone.

### E. Array lifetime / recompute vs keep
- With evidence: declare helper-internal arrays in the caller (§4.8). A KV-cache writer kept its arrays in registers only with uniform loop variables (§4.10) and, under IGC 2.41, compile-time indices (§4.9-A second case).
- Limiting the unroll count cut spill in the DG2 case (7,872 -> 704 B, chapter 07 §7.4, chapter 09 §9.2). On the Xe2 kernels behind this guide it was not tried (their `#pragma unroll` loops are argument-less full unrolls; `unroll_for` = `__attribute__((opencl_unroll_hint)) for`, from `batch_headers/common.cl`), and kernel *splitting* was used only for performance (§4.10), not for spill.

---

## 4.10 unroll traps and guard shape

(→ 01-dpas-and-tiling.md: DPAS loop structure)

Cases from a per-channel u4/i8 KV-cache writer kernel (B70 MEASURED):
1. **A lane-varying loop variable takes registers away from arrays.** `for (t = par; t < n; t += 2)` with a lane-dependent `par` -> it cannot be proven that `t>>1` is uniform, so the private array moves to indirect register addressing (`r[a0]` 2 -> 274), **1.8x slower** than the shuffle version. Fix: subgroup-uniform bounds and a uniform tail. A lane-varying *address* is fine (just a gather). Under IGC 2.41 uniform runtime bounds/indices no longer suffice (scratch, §4.9-A second case): full-range `unroll_for` + uniform `if`.
2. **The shape of a uniform guard decides whether the inner loop is unrolled.** Prefill-stage i8 writer (baseline 8.2 us), 3 variants:

   | guard shape | static instr / ISA | time |
   |---|---|---|
   | loop bound set to 0 | unroll disappears (7850 -> 2590) | - |
   | `if (skip) return;` at the top of the inline helper | unroll disappears (`load.ugm.d32x8t` 51 -> 27, goto/join 24/17 -> 3/3) | **18.7 us (2.3x slower)** |
   | the same test **at the call site** | unroll kept | **5.6 us** |

   Rule: put guards at the call site, not in the helper body/loop bound. For an inner loop too, the guard *wraps the loop*, not the body. In general, a runtime or select-based bound, or a helper's early `return`, can lose the unroll.
3. **Preserve per-expression type promotion**: `range = (max==min) ? 0.004 : (max-min)` subtracts in **half** and then widens, while `fabs(max*0.1f)` is float. One quantization helper narrowed scale/zp to half and then quantized; another stayed in float. When replacing code, follow the arm being replaced exactly to get the same numerics (→ 03-numerics-quantization.md).
4. **For ablation, set the loop bound to 0** rather than wrapping the body in `if (0)`: there, `if (0)` made a derived index (`j - start`) negative in a shared loop -> an OOB read, CL error -14. To turn off only part of a range, move the loop start instead (`for (int j = start; ...)`).
5. With `__attribute__((reqd_work_group_size(1,1,SUBGROUP_SIZE)))`, every enqueue with `lws[2] != 16` gets `CL_INVALID_WORK_GROUP_SIZE(-54)`. Diagnosis: `clGetKernelWorkGroupInfo(CL_KERNEL_COMPILE_WORK_GROUP_SIZE)` (a 40-line standalone query).
6. **Static instCount is not the metric**: the fixed u4 kernel has +643 static instructions and is faster. The dynamic count is the metric — pinning the runtime position argument to a literal so that all loop bounds are compile-time predicted the real-model decode ratio within 0.7 pp.
7. IGC **peels** the first iteration of a loop (52 dpas = 2 x 26 in one kernel). When counting dpas, the steady-state body is half.
8. **Full unroll has a size limit.** `#pragma unroll` on a loop whose unrolled body is large is silently not honoured: no warning, the loop stays rolled. A key loop with three pass-specialised copies (masked, clear, masked) under `#pragma unroll` stayed one rolled loop with the mask code in every tile, while two copies unrolled (Xe3p, IGC 2.43). Fix: keep big specialised bodies at two copies and wrap them in a rolled outer loop (`#pragma unroll 1`) over the segments, each segment running only its copy. After a change that grows the body or the trip count, count the loops and their instruction sizes in the `.asm` dump (backward branches, §4.4).

---

## 4.11 Falsified / counterintuitive cases (all MEASURED)

1. **observer effect** (an int8 attention kernel, B580): removing only the dequant of one operand path: 28,124 -> 32,916 ns (slower). Removing the scale/zp loads shakes the IGC schedule/allocation. Only removing the whole operand path was consistent (~9 us drop). -> Trust only static ISA analysis + structural changes.
2. **Reading an int8 operand as a 2D block (non-transform 8b)**: spill went up to 5888/2944 and 30.8/30.3 us, slower than scalar (26.1 us). A later two-step redesign using the **transform (VNNI) read + hoisted scale/zp** gave 15.1 -> 12.8 us (B580). Lesson: the bottleneck was not the *number* of reads but the *geometry* (SIMD-1 scale/zp, mid-size messages). Halving another operand's reads by pairing (8 -> 4 reads) had no effect/was worse in all 3 implementations (22.8 vs 21.7 us) -> that read count is not a lever.
3. **Why a larger subgroup tile along the reduction axis was slower** (attention prefill, head 128, compressed cache, q=4096, B70 fixed at 2800 MHz): the first hypothesis (SLM 17536 -> 25728 B lowering occupancy 7 -> 5 WG/Xe-core) was **refuted by device measurement**. The real cause is that both axes, (a) the WG tile along the reduction axis (= subgroup tile x subgroups along it) and (b) the subgroups per WG, are "slower when larger":

   | SG tile (reduction axis) | SGs along it per WG | SGs per WG | SLM | occ% | min ns |
   |---|---|---|---|---|---|
   | 16 | 4 | 8 | 12928 | 54.7 | **3,526,979** (reported faster than the reference kernel's 4.17M; validity in doubt, see the caution below) |
   | 32 | 4 | 8 | 17024 | 58.5 | 4,346,666 |
   | 16 (default) | 8 | 16 | 17536 | 63.6 | 5,102,600 |
   | 32 | 8 | 16 | 25728 | 65.3 | 5,587,600 |
   | 16 | 16 | 32 | 26752 | 70.2 | 6,864,687 |

   ⚠ Timings with 4 (or 2) subgroups along the reduction axis may come from invalid configs that overrode only one of two coupled tiling parameters (violating a tiling invariant), so "the first row beats the reference kernel" is **unconfirmed** (chapter 01 §6, which also has the valid-config re-sweep).

   Ruled out by ISA: spill (all 0, GRF 128), total instr (the 32 tile has ~2% fewer), sync (fewer with 32), load latency hiding, dispatch (GWS/LWS identical), dpas parallelism. **Nothing in the static ISA is unfavorable, yet it is slower** -> ISA alone is not enough; device measurement is mandatory. Mechanism hypothesis (ASSUMED): more subgroups along a reduction axis mean more cross-subgroup reduction (SLM atomic max, SLM partial sums, barriers). (The WG count is 2048 in every config, so this is not a grid-underfill story.)
4. **Branch intent in the source != IGC codegen.**

   > **Case (attention kernel, B70, MEASURED):** a block-level skip of fully masked tiles was implemented and verified (9.3M elements, zero change), but IGC flattened the branch: cmp 20 -> 36, net instr +16; removing a mask remainder add took add 60 -> 20 but mov 59 -> 82, net -3.
5. **Dequant arithmetic in half**: slower on the real model too. float 134 instr/83 mov vs half 144/93 (because of the `<2>` dst, `:uw` repack +52). A value used only as a per-lane scalar multiplier (no word->half widen array) can still be cached as half, so do not "unify" the two cases.
6. **store sector floor: equal ISA, slower stores.** A KV-cache writer kernel (head 256, u4) was +12.1% slower with a token-major cache than with a channel-major one (6312 -> 7074 ns, B70), although **ISA/message count/indirect addressing count were all equal or better (instr 4249 vs 4448, `r[a0]` 125 vs 188, store.ugm 50 vs 51), yet in time the store loop alone was 4.8x**. The cause is dirty cache sectors per thread (16 vs 2). Ablation table (probe, ns/dispatch):

   | | floor | old-value loads | data stores | total |
   |---|---|---|---|---|
   | channel-major | 2201 | 723 | 423 | 3353 |
   | token-major | 1283 | 889 | 2014 | 3700 |

   4 candidate fixes were **falsified by measurement**: (1) co-locating the threads that share sectors in one workgroup (1/2/4/8/16 subgroups per WG): no gain at all (2 subgroups +479 ns): **Xe2 does not merge sub-line writes from different threads**, (2) compile-time unroll+predication 3700 -> 3618 (2%), (3) 16 -> 8 partitions improves the ratio (0.90) but worsens the absolute (4337 vs 3700), (4) a partition-tiled layout was rejected because every reader would need rewriting. The ceiling is 986 ns/dispatch (0.024 ms/token): reaching it needs SLM staging + barrier, so the practical gain is parity, and no production code was changed. Lessons: "an improving ratio can hide a worsening absolute" (8 partitions); when the access *pattern* changes, the metric is sectors per thread, which ISA counts do not show.
7. **Fewer instructions can mean more spill**: lowering a jit depth parameter 8/6/5 dropped instCount 7043 -> 5808 -> 5631 while spill *increased* monotonically 2688 -> 13568 -> 16064 (a scalar-fallback path only). These are **ocloc static values, not measured on the device** (an ASSUMED risk).
8. **The reliability of ocloc spill prediction is inconsistent** (see §4.2): one splice matched 2688 B exactly, whereas 4 candidates of a 256-GRF tiling sweep had ocloc spill=0 but 3.3k-19k B runtime spill, and likewise two configs of §4.9-D. The cause of the mismatch was not determined (ASSUMED: possibly build option/internal option differences; not re-verified for spill with the production internal options). Rule: trust only the runtime `SPILL=`.
9. **A removal "ceiling" can be slower than a real variant.** To bound the gain of a cheaper conversion, a variant with the conversion removed entirely (wrong numbers, loads kept alive) was measured as the ceiling. It was slower than the cheaper real conversion: the removal left the kernel in graph-coloring mode at a lower GRF count, while the real variant got hybrid allocation at a higher one, with all loads issued back to back (Xe3p, attention decode kernel). Before reading a removal as a ceiling, compare `//.RA type` and `numGRF` of the arms (§4.4.2); a ceiling in another allocation mode bounds nothing.

---

## 4.12 Microbenchmarks

A tool without observer effect. Compile isolated .cl files with ocloc `-device bmg` without editing/building the real kernel, and compare the instruction mix/mov counts (build your own set; none ships with the repository).
- Static ISA comparison of isolated variants. Results (int8 dequant): float 134 instr/83 mov vs half 144/93; for a second dequant, baseline 93 mov per block, variants char16 load 93, no zp 68, char2 packing 68, reinterpret 68, vector zp 93 (only removing zp helps = symmetric int8; asymmetric is the common case, so its use is narrow). Further variants: the 0x6480 xor bias trick and variants connected to DPAS.
- On-device layout probes — confirm by GPU execution which (row, column) each lane/byte holds after a block read (an 8b transform read of a row-major matrix gave lane == column, no shuffle needed; a transform read of the other operand was already VNNI-aligned). A DPAS API probe checks which DPAS/2D-block builtins exist on bmg (int8 yes; mixed-precision `hf_i8`/`bf_i8`/`u8_hf` no -> an intermediate widen is mandatory).
- Limits: the set was compiled for `bmg` (B580/B70) only.

> **Case (KV-cache writer kernel, B70, MEASURED):** a standalone probe (the real kernel + a differential oracle, >= 500 iterations reproducible to +-1 ns) matched a large ratio on the real model within 1 pp (+13.2% vs +12.1%) but not a small one (decode: probe -4.4%, real model parity at 6080 vs 6080), and its absolute time was ~2.2x lower than reality; judge small tunings on the real model.

---

## 4.13 DG2 / GPU hang diagnosis notes

- A `CL_OUT_OF_RESOURCES` abort in DG2 f32 tests was confirmed as a **GPU hang** by dmesg `i915 ... GPU HANG: ecode ... context reset due to GPU hang` with a matching PID. NEO reports a hang-reset context as `CL_OUT_OF_RESOURCES`, and the hanging kernel was not the one under development. So a `clFinish` error is a symptom of the hang; check `dmesg` along with it.
- Unusual shapes (head 486/387) gave `CL_OUT_OF_RESOURCES` + core dump only in the full sweep (max ~41 KB WG SLM), not alone (estimated to be resource pressure, not determined). Initially blaming a jit feature switch was an error: there was only a switch-off control and no matching negative control (→ 05-methodology-and-pitfalls.md).
- DG2 (xe_hpg) offline check without a DG2: an xe_hpg jit dump needs a local architecture-override debug patch (not in the repository); compile it with `ocloc -device dg2` (256 GRF, §4.6.4 other-device level). The spill it reports (one attention kernel: 7,968 / 12,128 / 28,064 B at head 64/128/256) is **the ocloc compiler's reported value**, not a DG2 runtime value or time. A large static spill is an "investigation candidate", not a confirmed regression.
- Small DG2 prototype: at 128 GRF every measured tile spills 3.8-11 KB; IGC sometimes optimizes even hand-written kernels with many registers down to 0 spill, so compare the same kernel at 128 vs 256 GRF on the device rather than predicting.
- On DG2 SG8, SIMD16 `short8` silently drops DPAS without an error. Always check that the compiled DG2 ISA has a nonzero `dpas` count.

---

## 4.14 Spill triage playbook (step by step)

1. **Observe**: get the target kernel's name line with cliloader `-d -dv`. `SPILL=`, `TPM=`, `REG`, `SLM=`, GWS/LWS, device time. (On a multi-GPU machine select the dGPU explicitly, e.g. `--device_suffix=1` / `-d GPU.1`.)
2. **Check the path**: first confirm that the kernel actually launches and that the configs were really applied differently (compare SLM/GWS/LWS). (A model path can skip the kernel entirely; setupvars wipes the args.)
3. **Separate the kinds of spill**: `TPM`>0 and spill=0 -> runtime-indexed private array (§4.9-A; under IGC 2.41 a uniform index is enough to cause it). `SPILL>0` -> register pressure. Cross-check both in the .asm header (`//.private memory size`, `//.spill size`; `grep spill` is meaningless), and list the `alloca`s left in `*_optimized.ll` to name the array.
4. **Get the ISA** (no rebuild): runtime source dump (§4.3.2; needs a `-DENABLE_DEBUG_CAPS=ON` build) + `OV_GPU_MAX_KERNELS_PER_BATCH=1`, ocloc splice. First **prove reproduction**: whether the ocloc result matches the runtime spill/instCount/dpas (otherwise see the §4.6.3 limits).
5. **Isolate the loop body**: fix the hot loop body boundaries by the backward branch (label on a smaller line number), and tally dpas / block2d / `load.ugm` kinds (SIMD-1, d8u32, d32xKt) / wide mov / sync / `r[a0]` (§4.4).
6. **Cause hypothesis -> lever**:
   - many SIMD-1 gathers, N independent loads live at once -> load geometry (block read, one row per lane + broadcast) (§4.9-B/C)
   - runtime-indexed array -> select chain / broadcast (§4.9-A)
   - lane-varying loop variable, indirect addressing -> uniform bound (§4.10-1)
   - the loop was unrolled / not unrolled -> move the guard to the call site (§4.10-2)
   - live set exceeds 128 GRF -> shrink the tile (rows per WG, tile) or 256 GRF + tile retuning; try the option that preserves the thread count first (§4.5)
7. **ISA A/B**: modes not targeted by the change must have an **identical** instCount + opcode histogram (§4.6.2 mode sweep, §4.6.4 L2). If grade C, diff the IR stages (§4.6.4).
8. **Judge by device measurement**: an env toggle (A/B within one binary without rebuilding, if the build exposes the kernel's debug knobs); 8 runs, min/median; when a test runs the kernel more than once per invocation, use min instead of avg; cliloader per-kernel time. Do not claim it got faster because the ISA improved. Judge against the production baseline (absolute value) on the same shape.
9. **Confirm the metric with ablation**: turn off the suspected phase with bound=0 (no `if(0)`) and break down the cost. If static counts are equal but time differs, suspect sector/cache patterns.
10. **negative control**: check whether the result reverts when the same change is *reverted*; do not attribute without a matching control.
11. **Correctness gate**: check NaN/Inf, the accumulator type (f32), the precision conversion order, and the dynamic shape (shape_info argument) impact. A tile override can produce *silently wrong output* (the tiling invariants of chapter 01; accuracy fails with no crash and no spill).
12. **Confirm embedding**: after the build, check that the intended source made it into the .inc/.so/ov_gpu_unit_tests (§4.7).
