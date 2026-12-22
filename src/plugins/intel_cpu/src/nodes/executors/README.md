# CPU Plugin Executor Framework

The executor framework is the standard architecture for any CPU node more complex
than portable C++. A node holds an attributes struct and an `ExecutorFactory`; the
factory filters and ranks a list of `ExecutorImplementation` entries by ISA,
precision, and memory layout, then produces an `ExecutorPtr` that the node drives.
JIT kernels, oneDNN primitives, ACL/MLAS/KleidiAI backends, and a portable
reference all coexist as separate implementations of the same op.

This is the reference for the framework itself; for the node side (lifecycle,
registration) see [../README.md](../README.md).

## Contents

- [Architecture](#architecture)
- [ExecutorImplementation](#executorimplementation)
- [getImplementations and the OV_CPU_INSTANCE macros](#getimplementations-and-the-ov_cpu_instance-macros)
- [Concrete executors](#concrete-executors)
- [Wiring a node to an ExecutorFactory](#wiring-a-node-to-an-executorfactory)
- [Framework utilities](#framework-utilities)
- [CpuParallel multithreading](#cpuparallel-multithreading)
- [oneDNN executors](#onednn-executors)
- [Guidelines for executors](#guidelines-for-executors)
- [Guidelines for kernels](#guidelines-for-kernels)

Study these canonical implementations in order: `eltwise_implementations.cpp`
(simplest — Jit + ACL + Reference), `fullyconnected_implementations.cpp`
(full-featured — MLAS, 1x1conv, ACL, KleidiAI, oneDNN),
`convolution_implementations.cpp` (layout-aware with `MemoryFormatFilter`).

## Architecture

```
Node (e.g. Eltwise, FullyConnected, Convolution)
 ├── OpNameAttrs           (op config struct: <op_name>_config.hpp)
 ├── MemoryArgs memory     (maps ARG_SRC/ARG_DST/... → MemoryPtr)
 ├── ExecutorFactoryPtr<OpNameAttrs> factory
 │    ├── filters ExecutorImplementation<Attrs> list by:
 │    │    ├── supports(config, memoryFormatFilter)   — ISA, precision, layout
 │    │    ├── createOptimalConfig(config)             — preferred memory format
 │    │    └── acceptsShape(attrs, memory)             — shape-dependent heuristics
 │    └── make(memory) → returns ExecutorPtr or VariableExecutor
 └── ExecutorPtr executor
      ├── update(memory)   — called in prepareParams()
      └── execute(memory)  — called in execute()
```

The `ExecutorFactory` handles runtime selection between JIT / oneDNN / ACL /
Reference based on hardware, precision matching, and memory-format preferences.
When several implementations match, `VariableExecutor` handles fallback.

## ExecutorImplementation

Each `ExecutorImplementation<Attrs>` has these fields:

1. **name** — unique human-readable string (e.g. `"op_name_jit_ncsp"`).
2. **ExecutorType** — `Jit`, `Dnnl`, `Acl`, `Common`, `Reference`, etc.
3. **OperationType** — `OperationType::OpName`.
4. **supports** — lambda returning `bool`. Use the `VERIFY(condition, MESSAGE)`
   macro for debuggable rejection. Can take `(const Config&)` or
   `(const Config&, const MemoryFormatFilter&)`.
5. **createOptimalConfig** — lambda returning `std::optional<Config>`. Return `{}`
   (nullopt) if the current memory config is already acceptable; otherwise use
   `createOptimalConfigCommon()` with a `TypeMapping` and `LayoutConfig`.
6. **acceptsShape** — lambda `(const Attrs&, const MemoryArgs&) -> bool`. Pass
   `AcceptsAnyShape<Attrs>` for shape-agnostic implementations.
7. **create** — lambda returning `ExecutorPtr`. Use `CreateDefault<Executor, Attrs>{}`
   for simple cases, or `CreateDnnlDefault<Primitive, Attrs>{}` / a custom lambda.

## getImplementations and the OV_CPU_INSTANCE macros

A `getImplementations<OpNameAttrs>()` specialisation returns the implementation
list in **priority order** (highest first). Each entry is wrapped in an
`OV_CPU_INSTANCE_*` macro (defined in [../../utils/arch_macros.h](../../utils/arch_macros.h))
that conditionally compiles it for the target architecture, so code for
unavailable platforms is compiled away (see
[selective_build.md](../../../docs/selective_build.md#in-code-conditional-compilation)).

| Macro | Active When |
|-------|-------------|
| `OV_CPU_INSTANCE_COMMON(...)` | Always (portable code) |
| `OV_CPU_INSTANCE_X64(...)` | x86-64 (`OPENVINO_ARCH_X86_64`) |
| `OV_CPU_INSTANCE_ARM64(...)` | AArch64 (`OPENVINO_ARCH_ARM64`) |
| `OV_CPU_INSTANCE_ACL(...)` | ARM Compute Library, AArch32 or AArch64 |
| `OV_CPU_INSTANCE_ACL32(...)` | ARM Compute Library, AArch32 only |
| `OV_CPU_INSTANCE_ACL64(...)` | ARM Compute Library, AArch64 only |
| `OV_CPU_INSTANCE_DNNL(...)` | oneDNN available, any architecture |
| `OV_CPU_INSTANCE_DNNL_X64(...)` | oneDNN available on x86-64 |
| `OV_CPU_INSTANCE_DNNL_ARM64(...)` | oneDNN available on AArch64 |
| `OV_CPU_INSTANCE_MLAS_X64(...)` | MLAS available on x86-64 |
| `OV_CPU_INSTANCE_MLAS_ARM64(...)` | MLAS available on AArch64 |
| `OV_CPU_INSTANCE_RISCV64(...)` | RISC-V 64 (`OPENVINO_ARCH_RISCV64`) |
| `OV_CPU_INSTANCE_KLEIDIAI(...)` | KleidiAI available |

```cpp
using LayoutConfig = std::vector<LayoutType>;

// TypeMapping defines precision transformations per implementation.
// Each row: {input precisions, output precisions} → {transform functions}.
// Helpers: bypass() = keep, just<T>() = force to T, use<N>() = match arg N.
static const TypeMapping opNameTypeMapping {
    {{_f32, _f32},           {bypass(), bypass()}},
    {{_bf16, _bf16 | _f32},  {bypass(), bypass()}},
    {{_any, _any},           {just<f32>(), just<f32>()}},  // fallback
};

static const MappingNotation opNameMappingNotation { {ARG_SRC, 0}, {ARG_DST, 1} };

// clang-format off
template <>
const std::vector<ExecutorImplementation<OpNameAttrs>>& getImplementations() {
    static const std::vector<ExecutorImplementation<OpNameAttrs>> implementations {
        OV_CPU_INSTANCE_X64(
            "op_name_jit_ncsp",
            ExecutorType::Jit,
            OperationType::OpName,
            [](const OpNameConfig& config) -> bool {
                VERIFY(dnnl::impl::cpu::x64::mayiuse(
                    dnnl::impl::cpu::x64::avx2), UNSUPPORTED_ISA);
                return true;
            },
            [](const OpNameConfig& config) -> std::optional<OpNameConfig> {
                return createOptimalConfigCommon(config, opNameTypeMapping,
                    LayoutConfig{LayoutType::ncsp, LayoutType::ncsp}, opNameMappingNotation);
            },
            AcceptsAnyShape<OpNameAttrs>,
            CreateDefault<JitOpNameExecutor, OpNameAttrs>{}
            )
        OV_CPU_INSTANCE_COMMON(
            "op_name_ref_ncsp",
            ExecutorType::Reference,
            OperationType::OpName,
            [](const OpNameConfig& config) -> bool { return true; },
            [](const OpNameConfig& config) -> std::optional<OpNameConfig> {
                return createOptimalConfigCommon(config, opNameTypeMapping,
                    LayoutConfig{LayoutType::ncsp, LayoutType::ncsp}, opNameMappingNotation);
            },
            AcceptsAnyShape<OpNameAttrs>,
            CreateDefault<RefOpNameExecutor, OpNameAttrs>{}
            )
    };
    return implementations;
}
// clang-format on
```

For an AVX-512 variant, add a **second** `OV_CPU_INSTANCE_X64` entry **before** the
AVX2 one (higher priority first) with `mayiuse(avx512_core)` in `supports` and a
correspondingly wider implementation.

The attributes struct and `Config` alias live in `<op_name>_config.hpp`:

```cpp
struct OpNameAttrs {
    // Op-specific attributes needed by all implementations.
    PostOps postOps;  // include if the op supports post-op fusion
};
using OpNameConfig = executor::Config<OpNameAttrs>;
```

## Concrete executors

Each executor implements the `Executor` base class from `executor.hpp`:

```cpp
class Executor {
public:
    virtual bool update(const MemoryArgs& memory);          // reshape / re-init
    virtual void execute(const MemoryArgs& memory);          // run computation
    [[nodiscard]] virtual impl_desc_type implType() const = 0;  // report impl type
    virtual ~Executor() = default;
};
```

Only `implType()` is pure virtual; `update()`/`execute()` have default bodies that
throw `OPENVINO_THROW_NOT_IMPLEMENTED` so a concrete executor only needs to
override the overload(s) it actually uses.

A reference executor returns `impl_desc_type::ref`; a JIT executor wraps a kernel
(see [Writing a JIT kernel](#writing-a-jit-kernel) below and the
[emitters README](../../emitters/README.md)) and returns e.g.
`impl_desc_type::jit_avx2`. ISA dispatch (`mayiuse(avx512_core)` vs `mayiuse(avx2)`)
happens in the implementation's `supports()` predicate, **not** in the node or the
executor. This applies when ISA changes executor eligibility, descriptors, or
selection priority. An executor may choose between internal kernel variants
with the same contract, such as SDOT and SUDOT for the ARM64 INT8 convolution,
after `supports()` has established that the baseline variant is available.

```cpp
class JitOpNameExecutor : public Executor {
public:
    JitOpNameExecutor(const OpNameAttrs& attrs, const MemoryArgs& memory,
                      const ExecutorContext::CPtr& context);
    bool update(const MemoryArgs& memory) override;
    void execute(const MemoryArgs& memory) override;
    impl_desc_type implType() const override { return impl_desc_type::jit_avx2; }
private:
    OpNameAttrs m_attrs;
    ExecutorContext::CPtr m_context;
    std::shared_ptr<kernel::JitKernelBase> m_kernel;
};
```

The constructor compiles the JIT kernel; `update()` recompiles on shape change;
`execute()` sets up call args and invokes the kernel inside a `CpuParallel` loop.

## Wiring a node to an ExecutorFactory

In the node header, hold the attrs, memory, factory, and executor:

```cpp
private:
    OpNameAttrs m_attrs;
    MemoryArgs m_memory;
    ExecutorFactoryPtr<OpNameAttrs> m_factory;
    ExecutorPtr m_executor = nullptr;
```

In `initSupportedPrimitiveDescriptors()` (follows `conv.cpp`): populate `m_attrs`,
build per-port `MemoryDescArgs`, create the factory, and let it pick the optimal
memory descriptors:

```cpp
auto executionContext = std::make_shared<ExecutorContext>(context, getImplPriority());
m_factory = std::make_shared<ExecutorFactory<OpNameAttrs>>(m_attrs, executionContext, descs);
const auto nodeDescList = m_factory->getProperMemoryDescriptors(descs);
// emplace one supportedPrimitiveDescriptor per returned descriptor set
```

In `createPrimitive()`: bind the selected memories, create the executor, and record
its implementation type:

```cpp
m_memory[ARG_SRC] = getSrcMemoryAtPort(0);
m_memory[ARG_DST] = getDstMemoryAtPort(0);
m_executor = m_factory->make(m_memory);
getSelectedPrimitiveDescriptor()->setImplementationType(m_executor->implType());
```

In `prepareParams()`: refresh `m_memory`, then update the existing executor:

```cpp
m_memory[ARG_SRC] = getSrcMemoryAtPort(0);
m_memory[ARG_DST] = getDstMemoryAtPort(0);
m_executor->update(m_memory);
```

In `execute()`: `m_executor->execute(m_memory);`

## Framework utilities

| Utility | Location | Purpose |
|---------|----------|---------|
| `VERIFY(cond, msg)` | `debug_messages.hpp` | Debug-logged rejection in `supports()` |
| `TypeMapping` / `MappingNotation` | `precision_translation.hpp` | Precision transform rules |
| `createOptimalConfigCommon()` | `implementation_utils.hpp` | Standard config optimisation |
| `AcceptsAnyShape<Attrs>` | `implementation_utils.hpp` | Shape-agnostic stub |
| `HasNoOptimalConfig<Attrs>` | `implementation_utils.hpp` | No config override stub |
| `SupportsAnyConfig<Attrs>` | `implementation_utils.hpp` | Unconditional support stub |
| `CreateDefault<Executor, Attrs>` | `implementation_utils.hpp` | Simple `make_shared` factory |
| `CreateDnnlDefault<Prim, Attrs>` | `implementation_utils.hpp` | `DnnlExecutor` wrapper factory |
| `OV_CPU_INSTANCE_*` macros | `../../utils/arch_macros.h` | Conditional compilation per arch |

## CpuParallel multithreading

New operations use `CpuParallel` (via `context->getCpuParallel()`, defined in
[../../cpu_parallel.hpp](../../cpu_parallel.hpp)) for all their parallel
sections, in Reference, JIT, and oneDNN executors alike. The plugin creates it
from the compiled model's `tbbPartitioner` setting, and the `GraphContext` hands
it to every node.

| Method | Signature | Use Case |
|--------|-----------|----------|
| `parallel_for` | `(D0, func(i))` | 1D iteration |
| `parallel_for2d` | `(D0, D1, func(i, j))` | 2D iteration |
| `parallel_for3d` | `(D0, D1, D2, func(i, j, k))` | 3D (batch × spatial) |
| `parallel_for4d` | `(D0, D1, D2, D3, func(...))` | 4D (batch × channels × H × W) |
| `parallel_for5d` | `(D0, D1, D2, D3, D4, func(...))` | 5D tensors |
| `parallel_for6d` | `(D0, ..., D5, func(...))` | 6D tensors |
| `parallel_sum` | `(D0, init, func(i))` | Parallel reduction |
| `parallel_sum2d` | `(D0, D1, init, func(i, j))` | 2D parallel reduction |
| `parallel_sum3d` | `(D0, D1, D2, init, func(i, j, k))` | 3D parallel reduction |
| `parallel_simple` | `(nthr, func(ithr, nthr))` | Manual thread partitioning |

`get_num_threads()` returns how many threads a parallel section can use. It is
`parallel_get_max_threads()` with the `STATIC` partitioner, and that value times
`get_multiplier()` (default 32) with the `AUTO` partitioner.

If you allocate one buffer per thread and index it with the thread index from
`parallel_simple(nthr, func)`, allocate `nthr` entries. When you pass
`get_num_threads()` as `nthr`, allocate `get_num_threads()` entries, not
`parallel_get_max_threads()`: with the `AUTO` partitioner the first is larger.

```cpp
void RefOpNameExecutor::execute(const MemoryArgs& memory) {
    auto* src = memory.at(ARG_SRC)->getDataAs<const float>();
    auto* dst = memory.at(ARG_DST)->getDataAs<float>();
    auto total = memory.at(ARG_SRC)->getShape().getElementsCount();

    m_context->getCpuParallel()->parallel_for(total, [&](size_t i) {
        dst[i] = /* element-wise computation on */ src[i];
    });
}
```

### Writing a JIT kernel

A JIT kernel lives under [kernels/x64/](../kernels/x64/) with compile-params and
call-args structs and a `jit_<op_name>_kernel<isa>` template; the executor above
wraps it. For emitter internals (xbyak, register allocation, debugging) see the
[emitters README](../../emitters/README.md); for the portable SIMD abstraction
(`vec<T, isa>`) see the [SIMD README](../kernels/simd/README.md).

| ISA | Vector Width | Key Features |
|-----|-------------|--------------|
| AVX2 | 256-bit (8×f32) | `ymm` registers, FMA; the baseline most new JIT executors gate on |
| AVX-512 (Core) | 512-bit (16×f32) | `zmm` registers, mask registers, wider SIMD |
| AVX-512 BF16 | 512-bit | `avx512_core_bf16` — native BF16 arithmetic |
| AVX-512 VNNI | 512-bit | `vpdpbusd` for INT8 dot products |
| AMX | Tile-based | `tdpbf16ps` / `tdpbssd` for matrix ops |

> SSE4.1 is still used as the last-resort ISA fallback in some existing JIT
> kernels (e.g. the generic eltwise JIT executor in `jit/eltwise.cpp`), but new
> executor implementations should gate on AVX2 as the minimal JIT baseline and
> fall back to the portable reference executor below that.

Reference JIT executor implementations to study:

| Op | Executor | Key Pattern |
|----|----------|-------------|
| Eltwise | `EltwiseStatefulExecutor` (Jit + Ref) | Element-wise, multiple layouts |
| RMSNorm | [`kernels/x64/rms_kernel.hpp`](../kernels/x64/rms_kernel.hpp) | Reduction + normalize |
| RoPE | [`kernels/x64/rope_kernel.hpp`](../kernels/x64/rope_kernel.hpp) | Element-wise with indexing |

## oneDNN executors

For ops that map to oneDNN primitives (convolution, matmul, pooling, softmax,
layer norm, …), register an `ExecutorType::Dnnl` implementation built with
`CreateDnnlDefault<Primitive, Attrs>`. `convolution_implementations.cpp` registers
several oneDNN variants differentiated by memory layout (nspc, ncsp, nCsp16c,
nCsp8c).

```cpp
OV_CPU_INSTANCE_DNNL_X64(
    "op_name_dnnl_nspc",
    ExecutorType::Dnnl,
    OperationType::OpName,
    [](const OpNameConfig& config, const MemoryFormatFilter& filter) -> bool {
        VERIFY(filter.isSuitableMemoryFormatFilter(
            MemoryFormatFilter::nspc), UNSUPPORTED_MEMORY_FORMAT);
        return true;
    },
    [](const OpNameConfig& config) -> std::optional<OpNameConfig> {
        return createOptimalConfigCommon(config, opNameDnnlTypeMapping,
            LayoutConfig{LayoutType::nspc, LayoutType::nspc}, opNameMappingNotation);
    },
    AcceptsAnyShape<OpNameAttrs>,
    CreateDnnlDefault<DnnlOpNamePrimitive, OpNameAttrs>{}
    )
```

The `DnnlExecutor<Primitive, Attrs, ShapeAgnosticData>` template uses a two-phase
lifecycle. Its constructor calls `Primitive::createShapeAgnosticData()` up front
to build shape-agnostic data (and, from it, the primitive descriptor). On each
`update()`, `CreateDnnlDefault` calls `Primitive::create(memory, attrs, context,
shapeAgnosticData)` to instantiate the executable primitive, then updates its
memory arguments. It manages primitive caching via `ExecutorContext` and
implements `execute()` around the oneDNN primitive. `CreateDnnlDefault` accepts
optional flags `{cacheWeights, fc3Das2D}`.
`MemoryFormatFilter` (in the extended `supports` predicate) expresses required
layouts. For convolution-specific post-op and zero-point mechanisms see
[convolution_post_ops.md](../../../docs/convolution_post_ops.md).

## Guidelines for executors

- Compose GEMM-like projections from the existing FC executors (`ExecutorFactory<FCAttrs>`,
  `DnnlFCPrimitive`) instead of calling oneDNN matmul directly. A direct call loses dynamic
  quantization, compressed-weight packing, and decompression attributes; if a node doesn't
  compose them, compare it with the decomposed path. Nested FC executors need the config's
  FC attributes (`dynamicQuantizationGroupSize`, `modelType`), because default `FCAttrs`
  disable them.
- Share duplicated helpers (decompression group dims and masks, row bucketing) through a
  common internal header.
- A packed-weight layout chosen with `format_tag::any` must not depend on whichever M value
  arrives first. Use a fixed reference M, or keep a fallback.
- Explain in a comment the criteria for choosing between executor variants (for example
  in-place or separate state). Follow comparable ops: a JIT or oneDNN executor plus a
  portable one. `ExecutorFactory` drops `Reference` implementations when a suitable
  shape-agnostic implementation of another type (other than ACL) exists
  (`executor_factory.hpp`), so use
  `Reference` for a fallback that should run only when nothing else fits, and `Common` for
  portable code that should stay in the selection (see `eltwise_implementations.cpp` and
  `selective_ssm_implementations.cpp`). Portable code should have reasonable performance, not
  be hand-unrolled scalar code.
- When the x86 type mapping or support conditions change, change the ARM executors to match
  or reject explicitly.
- Add a new ISA, precision, or backend as another `ExecutorImplementation` entry with its own
  `supports()` predicate, not as another ISA branch in the node.

## Guidelines for kernels

### Memory safety

- Don't use a stack buffer for data whose size depends on a runtime dim: a fixed
  `float buf[128]` overflows when the head size is above 128. Allocate it in advance as a
  scratch buffer (see below).
- Don't let tail lanes put NaN or Inf into accumulators. The x64 load emitter zeroes the
  lanes it doesn't load, zero isn't neutral for every reduction (max, min, product), and
  `0 * inf` is NaN.
- Handle early exits such as `rows == 0` before dereferencing scratch pointers.

### Threading and scratchpad

- Don't divide by a value derived from the thread count without checking that it can't be
  0 (`nthr / 2` with one thread, `inference_num_threads=1`). Don't index arrays sized at
  `createPrimitive()` with a thread count that is read again in `execute()`.
- Avoid nested parallel regions: TBB tolerates them, but OMP builds need explicit handling.
  Merge adjacent parallel loops.
- Changing `CpuParallel` semantics (partitioner, multiplier) affects every node, so it needs
  a justification and test coverage, or a separate PR.
- Size a scratch buffer for the range the kernel actually indexes, including every buffer it
  uses. The scratchpad only grows, so each stream keeps the largest request it has seen:
  cap the size of a request that can be large, and fall back above the cap.
- Choose tile sizes and scratch budgets for the CPU's L1/L2 cache sizes, or document the
  measured trade-off.
- Use `DnnlScratchPad::child(idx)` for additional scratch buffers.

### Implementation

- For a simple memory-bound loop, prefer intrinsics through `nodes/kernels/simd`
  (`load`/`store`, `simd_loop`; AVX2, AVX-512, scalar; cross-compiled sources only), or a
  graph rewrite to `Multiply`/`Add` that Eltwise fusion handles, over JIT.
- In intrinsic and C++ kernels, reuse `scaled_attn/common.hpp` (`cvt_copy`, `cvt_add`,
  `dot_product`, `multiply_scalar`), the `ov::float16`/`ov::bfloat16` conversions, and
  `utils/general_utils.h` (`any_of`, `none_of`, `all_of`) instead of writing new helpers.
  Put a helper that other micro-kernels could use (l2norm, dot products, horizontal sums)
  in a shared header.
- In JIT code, read and write memory with precision conversion or tails through
  `jit_load_emitter` and `jit_store_emitter`: use one emitter instance per distinct element
  count, and set `is_fill=true` (x64 only) with a neutral `fill_value` when tail lanes feed reductions.
  Don't hand-roll bf16/f16 to f32 bit manipulation, scalar tails, or masking of
  inactive tail lanes, except for values that stay in registers (for
  example a scaled state). Merge "full vector" and "tail" branches that differ only in the
  element count.
- Write JIT code as one `load -> compute -> store` workflow with the ISA differences
  confined to helpers (`if constexpr`), named registers, and the emitter-reserved vmm range
  in one named constant. Unrolling over the state or head dimension with a large cap (for
  example 4096) makes huge kernels and long JIT times; use runtime loops above a threshold
  or justify the cap.
- A single chain of dependent FMAs is latency-bound: alternate accumulators and fold them
  before the reduction. Prefer shuffle reductions to `vhaddps`. Hoist constant loads, and
  work that doesn't depend on the parallel index, out of loops and out of the parallel body.
