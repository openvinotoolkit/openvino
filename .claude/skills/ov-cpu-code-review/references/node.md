# CPU Nodes and Executors Review

Applies to `src/plugins/intel_cpu/src/nodes/`, `nodes/executors/`,
`nodes_factory.cpp`, `cpu_types.*`, and `shape_inference/`.

## Query-time support contract

- **Mandatory.** When the diff adds a throw or assert
  (`OPENVINO_THROW_NOT_IMPLEMENTED`, `CPU_NODE_THROW`, `CPU_NODE_ASSERT`,
  ...) in `initSupportedPrimitiveDescriptors()` or `createPrimitive()` for
  a condition that is visible on the `ov::Node` at query time (element
  types, constant vs non-constant inputs, attributes, static ranks), the
  same condition must also be rejected in `isSupportedOperation()`.
  Otherwise `query_model()` accepts the op and `compile_model()` fails,
  which breaks AUTO/HETERO fallback. Exceptions: conditions that are only
  final after the CPU transformation pipeline runs (e.g. a cache precision
  decided by a later pass), and asserts on invariants of an internal op
  that the fusion creating it always guarantees (e.g. attribute
  combinations the fusion never emits). Fix: move or duplicate the check
  into `isSupportedOperation()`.
- **Check.** `isSupportedOperation()` rejects every configuration that has
  no implementation on the current build and host: modes, precisions,
  weight forms (constant vs non-constant, compressed type, scale and zero
  point layouts), and ISA requirements. Trace each accepted configuration
  to at least one `Executor::supports()` that accepts it, and to an
  executor whose construction or `update()` doesn't throw for it. Watch for
  checks that run only in one branch (e.g. only inside `if (compressed)`).
- **Check.** If the node needs a specific ISA (e.g. AMX),
  `isSupportedOperation()` rejects other hosts itself, even when the fusion
  that creates the op is registered only on that ISA. The op can also reach
  the node through IR import of an extension op, which bypasses the pipeline
  gate.
- **Check.** If the node is registered for x86 only in `nodes_factory.cpp`,
  its sources are listed in `CPU_PLUGIN_X64_SRCS` in `sources.cmake`, which
  is appended to `CPU_PLUGIN_SRCS` only under `if(X86_64)`. They must not be
  in the initial platform-common `set(CPU_PLUGIN_SRCS ...)` list. Headers
  that are x64-only don't need `OPENVINO_ARCH_X86_64` guards (dead macros).

## Precision negotiation

### Which precisions the plugin selects

This is the single description of the defaults. Other files link here.

- `PERFORMANCE` mode, no explicit hint: bf16 only with native AVX512_BF16
  (`ov::with_cpu_x86_bfloat16()`); on ARM, f16 on fp16-capable hosts;
  otherwise f32.
- `ACCURACY` mode, no explicit hint: `inferencePrecision` is `dynamic`
  (each node keeps its original precision). Functional tests that set
  `ACCURACY` mode also skip the f32 override in `core_config.cpp`, which
  checks the test's `execution_mode` directly (see [tests.md](tests.md)).
- An explicit `hint::inference_precision=bf16` is also honored on plain
  `avx512_core` (bf16 is converted in software, e.g. by the emitters) and on
  AVX2_VNNI_2.
- f16 needs `avx512_core_fp16`, AVX2_VNNI_2, or ARM fp16. Plain AVX2 never
  runs bf16/f16.

Source of truth: `config.cpp` and `utils/precision_support.cpp`.

### Rules

- **Mandatory.** When the diff adds or changes a node built on
  `ExecutorFactory` (one with a `nodes/executors/*_implementations.cpp`
  list), choose its port precisions with the executor `TypeMapping`
  mechanism (`TypeMaskAlias`, `bypass()`, `use<N>()`, `just<T>()`), as in
  `fullyconnected_implementations.cpp`, not by hard-coding a uniform
  precision from one port in the node. Exception: nodes that don't use
  `ExecutorFactory` and set precisions in `initSupportedPrimitiveDescriptors()`
  directly. Fix: move the precision choice into the type mapping.
- **Check.** When no available executor supports the requested bf16/f16
  (natively or through software conversion), the node falls back to f32
  instead of failing with "no supported implementation".
- **Check.** Compressed integer weights with an f16 source, or with bf16 on
  a host without native bf16: oneDNN FC enables weight decompression only on
  AVX2+ hosts with f32/bf16 sources. Route these cases to an f32 source while
  keeping the compressed weights, as the non-native bf16 row of
  `dnnlFCTypeMapping` does. Check that the case doesn't fall into a
  catch-all mapping that converts the weights to f32 too. `dnnlFCTypeMapping`
  itself has such gaps: its non-native bf16 row omits `_u2`, and f16 sources
  with integer weights reach the catch-all.
- **Check.** Float weights can be stored as f16 or bf16 independently of
  the compute precision, so a node that keeps the decompression `Convert`
  sees weight types that differ from its source type. Handle each pair
  explicitly, as the `dnnlFCTypeMapping` rows `{_f32, _half_float}`,
  `{_bf16, _f16}`, and `{_f16, _bf16}` do, or map it to a type the
  executor supports. Backends with a narrower mapping (e.g.
  `aclFCTypeMapping` has no bf16) send bf16 weights to the catch-all,
  which converts them to f32.
- **Check.** Each bf16/f16 path either computes with native instructions where
  the host has them (e.g. AVX512_BF16 or AMX for bf16, `avx512_core_fp16` or
  ARM fp16 for f16), or converts to f32 on load, computes in f32, and converts
  back on store through the load/store emitters. Choose the path by host ISA,
  and cover every host where the plugin selects that precision (see "Which
  precisions the plugin selects" above). For example, bf16 on plain
  `avx512_core` or AVX2_VNNI_2, and f16 on AVX2_VNNI_2, have only conversion
  instructions, so they need the f32 path or a `TypeMapping` rejection. Code
  for combinations the plugin never selects is dead complexity.
- **Check.** If the node keeps a precision in the graph optimizer or the
  pipeline (e.g. keeps f16), confirm that the node supports it.
- **Check.** A KV/state cache precision taken from `inferencePrecision` can
  disagree with the op's "all float inputs share one type" rule when the data
  is f32 and the hint is bf16. Take the type from the data input when it is
  static.
- **Check.** Prefer `ov::with_cpu_x86_*()` (`system_conf.hpp`) for node-level
  support queries and in tests where a helper matches the ISA the code
  needs. Keep `mayiuse()` in emitters, JIT-internal ISA checks, and checks
  of oneDNN implementation availability, because the two obey independent
  ISA caps. For bf16/f16 support, no single helper matches:
  `with_cpu_x86_bfloat16()` means native AVX512_BF16 only, while the plugin
  also runs bf16 on plain `avx512_core` and AVX2_VNNI_2 (see "Which
  precisions the plugin selects" above and the bf16 filter rule in
  [tests.md](tests.md)).
  Don't change `cpuUtils` from PRIVATE to PUBLIC just to reach ISA helpers
  from tests.

## Shape inference

- **Mandatory.** When the diff adds a node that passes
  `InternalDynShapeInferFactory`, or `NgraphShapeInferFactory` for an op that
  has no entry in `shape_inference.cpp` (the clone-based
  `ShapeInferFallback`), use a proper shape inference instead: register the
  op in `shape_inference.cpp`, or write a small custom factory like
  `QSAIndexerShapeInferFactory`. Both rejected options mark all ports as
  data-dependent (`FULL_PORT_MASK`), which makes the node a sync point in
  dynamic graphs, and the fallback also clones and re-validates the op for
  every new shape. Exceptions: ops where any output shape depends on input
  values (e.g. NonZero, Unique, Range, the NMS family, GenerateProposals,
  StringTensorUnpack, PagedAttention scores), even if other outputs depend
  only on shapes, and ops with bodies or control flow (If, TensorIterator,
  Composite).
- **Check.** A node with a full port mask (`InternalDynShapeInferFactory`
  or the fallback) computes its output shapes in `executeDynamicImpl()`
  (`redefineOutputMemory`). The default `isExecutable()` skips that call
  when an input is empty, so the outputs keep the previous inference's
  shapes. Such a node must handle empty inputs, e.g. by overriding
  `isExecutable()` as NonZero and the NMS nodes do.
- **Check.** Prefer `getOutputShapeAtPort` and shape inference results over
  hard-coding output dims from a particular input index.

## Input validation at execution

- **Check.** Kernels index raw memory without bounds checks. The node must
  validate, once per inference and before the kernel runs, every cross-input
  shape relation that the kernel relies on. This covers: batch and head dims
  across inputs and states, cache ranks and page/head sizes for plain and
  quantized caches, ranks before `dims[i]` is read, and page-table and
  `subsequence_begins` coverage (`token_begins[0] == 0`, last entry equals
  `num_tokens`). If the core op checks only `compatible()` at compile time,
  dynamic batch changes can still cause heap overflows, which you rate by
  their demonstrated impact.
- **Check.** Runtime values that a kernel uses as sizes or indices (frame
  sizes, lengths, ids read from inputs) are validated when shape inference
  doesn't run. Two common gaps:
  - a `needShapeInfer()` override skips shape inference when only input
    values change, so the core op's checks on those values never run;
  - a runtime value yields a zero output dim, but the kernel still writes
    through a default path (`isExecutable()` checks only inputs).
- **Check.** Put the checks in one validation point. Don't add them per
  token or per page inside kernels. If the core op spec or `shape_infer`
  guarantees an invariant, don't duplicate it in the kernel. Reference
  kernels can be more defensive, but optimized paths should drop the
  redundant guards.
- **Check.** Arithmetic on attributes or indices can overflow or narrow:
  `int64` products such as `C*D` (use `ov::util::mul_overflow`), flattened
  slot indices narrowed to `int32`, and signed/unsigned page ids.

## Node lifecycle and memory binding

- **Check.** Bind edge memory once in `createPrimitive()`, as MatMul does.
  Edge memory objects don't change after `Graph::Allocate()`: reshapes
  update the descriptor in place, and user tensors swap the memory block.
  Re-binding in `execute()` or `prepareParams()` is redundant work, but not
  wrong. Several existing nodes do it (GatherMatmul, GatedDeltaNet,
  SelectiveSSM), and FullyConnected re-binds the destination on purpose for
  tensor parallel. Flag it in new code only on hot paths, or when the PR
  claims it is needed without explaining why.
- **Check.** Put shape-dependent setup in `prepareParams()`, not
  `execute()`. Don't override `needPrepareParams()` when the base class
  check for changed input shapes is enough.
- **Check.** Remove a buffer member that is declared but actually allocated
  on the scratchpad.

## Errors and diagnostics

- **Mandatory.** When the diff adds `OPENVINO_ASSERT` or `OPENVINO_THROW`
  inside a non-static `Node` member function
  (`initSupportedPrimitiveDescriptors`, `createPrimitive`, `prepareParams`,
  `execute`, ...), use `CPU_NODE_ASSERT` and `CPU_NODE_THROW` (`node.h`)
  instead. They add the node type and name. Check every node the PR adds, not
  just the first one. Exceptions: the macros call `getTypeStr()` and
  `getName()`, so they can't be used in the static `isSupportedOperation()`
  (which reports through `errorMessage`), in executors, or in kernels.
  Existing `OPENVINO_*` calls that the PR doesn't touch are not findings.
- **Check.** In executor `supports()` checks, use the `VERIFY` macro
  (`nodes/executors/debug_messages.hpp`) so the rejection reason is logged.
- **Check.** Error messages match their condition and print the operands
  that were compared.

## Executors and reuse of established abstractions

- **Check.** Compose GEMM-like projections from the existing FC executors
  (`ExecutorFactory<FCAttrs>`, `DnnlFCPrimitive`) instead of calling oneDNN
  matmul directly. Direct calls lose dynamic quantization, compressed-weight
  packing, and decompression attributes. If the PR doesn't compose them,
  ask for benchmark evidence against the decomposed path.
- **Check.** Nested FC executors receive the config's FC attributes
  (`dynamicQuantizationGroupSize`, `modelType`). Default `FCAttrs` silently
  disable them.
- **Check.** Duplicated helpers (decompression group dims and masks, row
  bucketing) should be shared through a common internal header. For row
  bucketing, reuse `utils::normalizeRowsBucket` (`dnnl/dnnl_utils.hpp`).
- **Check.** Packed-weight layouts from `format_tag::any` must not depend
  on whichever M value arrives first. Pick a fixed reference M, or keep a
  fallback if pd creation picks a different layout.
- **Check.** `implType()` reflects the implementation that actually runs.
  Don't report `jit_avx512` when oneDNN runs AMX brgemm underneath.
- **Check.** Executor cache keys hold everything that changes the generated
  code. Prefer storing the target ISA in each key.
- **Check.** Don't create primitives or allocate placeholder buffers just
  to query a scratchpad size. Compute the size directly and request it from
  the shared scratchpad.
- **Check.** Buffers on the shared scratchpad follow the scratchpad rules
  in [kernels.md](kernels.md) ("Scratchpad and memory footprint"): extra
  live regions use `child(idx)`, and raw pointers are re-read in
  `execute()` (or wrapped as `Memory` objects), because a later request can
  reallocate the block.
- **Check.** Explain executor-variant selection criteria (e.g. in-place vs
  separate state) in a comment.
- **Check.** Follow the existing executor pattern of comparable ops:
  `gdn_implementations.cpp` lists a JIT executor and a reference executor
  of type Common (`ref/gdn_ref_executor`). A
  "Common" implementation is portable code with reasonable performance, but
  it shouldn't be hand-unrolled scalar code.

## Non-x86 executors

- **Check.** Executors in `acl/`, `aarch64/`, `kleidiai/`, `riscv64/`, and
  `mlas/` have their own per-backend type mappings and priorities. The
  mappings are defined next to `dnnl*TypeMapping` in
  `nodes/executors/*_implementations.cpp` (e.g. `aclFCTypeMapping` and
  `kleidiaiFCTypeMapping` in `fullyconnected_implementations.cpp`). Check
  that a change to the x86 mapping or support conditions has a matching
  change, or an explicit rejection, there. Remember that ARM
  defaults to f16 on fp16-capable hosts.

## Weights, in-place memory, and dynamic shapes

- **Check.** Packed or repacked weights go through the shared weights cache
  (`context->getWeightsCache()`), which is shared across streams. Their key
  covers the layout, precision, and ISA. Don't duplicate constant buffers for
  each stream.
- **Check.** In-place port configs, `resolveInPlaceEdges` overrides, and
  `isInPlace()` are correct. They change memory allocation and sync-point
  logic.
- **Check.** Dynamic-shape handling covers:
  - zero-dim and empty tensors: the default `isExecutable()` skips both
    `prepareParams()` and `execute()` when an input is empty, but an
    `isExecutable()` override that checks fewer ports, or an empty output,
    can reach `execute()` with zero dims;
  - `needShapeInfer` overrides;
  - `executeDynamicImpl` delegating to `execute`;
  - the first inference after a shape change.
- **Check.** The node declares or rejects fusion correctly (`canFuse`, fused
  post-ops). Check whether Snippets can tokenize the op, because an op that
  Snippets wraps never reaches the node.

## Model caching and op attributes

- **Check.** Attributes that affect execution must survive
  `clone_with_new_inputs` and `visit_attributes`, so that model cache export
  and import work.
