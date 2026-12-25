# CPU Plugin Nodes

A *node* is the CPU plugin's executable representation of an OpenVINO operation.
Every node derives from the `Node` base class ([node.h](../node.h)) and is created
by the node factory ([nodes_factory.cpp](../nodes_factory.cpp)) from an
`ov::Node`. This document is the reference for how a CPU node is structured — its
lifecycle methods, factory registration, shape inference, and type dispatch. It is
general background for anyone working on CPU nodes, independent of the op-specific
workflow for adding a *new* op.

## Contents

- [Node lifecycle](#node-lifecycle)
- [Factory registration](#factory-registration)
- [Shape inference factories](#shape-inference-factories)
- [Dynamic shapes](#dynamic-shapes)
- [Error reporting in nodes](#error-reporting-in-nodes)
- [Type dispatch with OV_SWITCH](#type-dispatch-with-ov_switch)
- [Supporting bf16 and f16](#supporting-bf16-and-f16)
- [Guidelines for nodes](#guidelines-for-nodes)
- [Node header and source skeleton](#node-header-and-source-skeleton)
- [See also](#see-also)

## Node lifecycle

The `Node` base class declares the virtual methods a concrete node overrides. They
are called by the graph in roughly this order — once at compile time
(descriptors), then per inference (params + execute):

| Method | When called | Purpose |
|--------|-------------|---------|
| constructor `OpName(op, context)` | graph build | Validate the op via `isSupportedOperation`, extract attributes, pass a shape-infer factory to the `Node` base. |
| `getSupportedDescriptors()` | compile | Pure virtual. CPU-specific validation / descriptor preparation (often empty when the core op already validated). |
| `initSupportedPrimitiveDescriptors()` | compile | Register the supported `{layout, precision}` combinations per port via `addSupportedPrimDesc`, or build them from an `ExecutorFactory`. |
| `created()` | compile | Pure virtual. Return `getType() == Type::OpName`. |
| `needPrepareParams()` | compile/runtime | Return `true` if internal state (e.g. a JIT kernel) must be rebuilt when shapes change. |
| `createPrimitive()` | after shapes resolved | Allocate primitives/kernels once shapes are known (with caching). |
| `prepareParams()` | per inference (if `needPrepareParams`) | Refresh memory pointers and `update()` the executor. |
| `execute(strm)` | per inference (static) | Pure virtual. Run the computation. |
| `executeDynamicImpl(strm)` | per inference (dynamic) | Run under dynamic shapes; usually delegates to `execute(strm)`. |
| `needShapeInfer()` | per inference | Override if the output shape depends on input **data**, not just input shapes. |
| `updatesDependOnInputsOnly()` | graph build | Opt in to skipping `needShapeInfer()` / `needPrepareParams()` while the inputs are unchanged (see [Dynamic shapes](#dynamic-shapes)). |

`isSupportedOperation(op, errorMessage)` is a `static noexcept` method used both by
the constructor and by the graph to decide whether the node can handle a given
`ov::Node`. It must never throw.

`Plugin::query_model()` creates a node with `Node::factory().create(op, context)` for
each op and reports the op as unsupported when that call throws an `ov::Exception`.
If the constructor throws `ov::NotImplemented`, the factory first retries with the
`Reference` node, and the op is unsupported only if that fails too.
The constructor therefore decides what the plugin tells the caller about
support, so checks on configurations that have no implementation belong there
(through `isSupportedOperation`), not in later stages.

## Factory registration

A node type is registered in three places so the factory can instantiate it from an
`ov::Node`:

1. **`Type` enum** in [cpu_types.h](../cpu_types.h) — add `OpName`.
2. **String ↔ `Type` mapping** in [cpu_types.cpp](../cpu_types.cpp): add
   `{"OpName", Type::OpName}` to `type_to_name_tbl`, and a `CASE(OpName)` in the
   `NameFromType()` switch. The string key must match the core op's
   `get_type_name()` (the `OPENVINO_OP("...")` macro) exactly.
3. **Factory entry** in [nodes_factory.cpp](../nodes_factory.cpp): include the node
   header and add `INTEL_CPU_NODE(OpName, Type::OpName);`. For nodes that do not
   build on every architecture (e.g. JIT-only), guard both the include and the
   entry with the condition matching the node's actual support — both
   `#if defined(OPENVINO_ARCH_X86_64)` and
   `#if defined(OPENVINO_ARCH_X86) || defined(OPENVINO_ARCH_X86_64)` are in use.

## Shape inference factories

The `Node` constructor takes a shape-inference factory:

- **`NgraphShapeInferFactory(op)`** — the default. Delegates to a per-opset static
  shape-inference implementation registered in `shape_inference.cpp`, falling back
  to the op's generic `validate_and_infer_types()`-based path when no specialized
  implementation is registered. Use it whenever the core/generic shape inference is
  sufficient. The fallback (`ShapeInferFallback`) clones the op with the current
  input shapes and calls `validate_and_infer_types()` each time shape inference runs,
  that is, when the input shapes changed (the default `needShapeInfer()`). For ops whose
  shapes change often, prefer registering a static implementation.
- **`InternalDynShapeInferFactory`** — for ops whose output shapes cannot be
  computed ahead of execution. Its inference returns `ShapeInferStatus::skip` and
  all ports are marked data-dependent (`FULL_PORT_MASK`), so `Node::updateShapes()`
  does not re-size the outputs. The node sets the output shapes itself while it
  runs, with `redefineOutputMemory()` (for example in `executeDynamicImpl()` or in
  a function it calls).
- **Custom `ShapeInferFactory`** — when the core inference is insufficient or the
  output shape depends on runtime data. Implemented under
  [shape_inference/custom/](../shape_inference/custom/) as an
  `OpNameShapeInferFactory : public ShapeInferFactory` whose `makeShapeInfer()`
  returns the op-specific `ShapeInferPtr`.

## Dynamic shapes

Dynamic shapes are mandatory for CPU nodes. The relevant overrides:

- `executeDynamicImpl(strm)` — entry point under dynamic shapes; delegate to
  `execute(strm)` unless the dynamic path differs.
- `needPrepareParams()` — `true` when shape changes require rebuilding kernels.
- `needShapeInfer()` — override only for **data-dependent** output shapes; compare
  the relevant inputs against cached values and return `true` when they changed
  (see `SegmentMax` for an example).
- `createPrimitive()` — allocate the kernel after shapes are resolved.
- `updatesDependOnInputsOnly()` — return `true` only if `updateShapes()` and `updateDynamicParams()` do nothing and
  the output shapes stay the same while the input shapes, and the values of the inputs in the shape-inference port
  mask, are unchanged (for a node with internal dynamism: the output shapes it sets in `execute()` depend on the input
  shapes only). The graph then calls them only when a graph input or a producer changed; a node whose shape or
  parameters depend on any other state (values of inputs outside the port mask, outputs it chooses at run time, its
  own counters) must keep the default `false`. Derived classes inherit the answer: restrict it to the node types it
  was checked for (`Input` returns `true` for `Type::Input` / `Type::Output` only).

```cpp
bool OpName::needShapeInfer() const {
    if (inputShapesModified()) {
        return true;
    }
    // Output shape depends on input data: compare against cached values.
    return false;
}
```

## Error reporting in nodes

`CPU_NODE_ASSERT` and `CPU_NODE_THROW` ([node.h](../node.h)) wrap `OPENVINO_ASSERT` and
`OPENVINO_THROW` and prefix the message with the node type and name
(`getTypeStr()`, `getName()`). Nodes use them in their member functions. They
need `getTypeStr()` and `getName()` in scope, so they cannot be used in static
functions or in code that is not a `Node` member; use `OPENVINO_ASSERT` /
`OPENVINO_THROW` there. `isSupportedOperation()` doesn't throw at all: it sets
`errorMessage` and returns `false`. An error message states the condition that failed and
prints the operands that were compared.

For diagnostics, use `DEBUG_LOG` ([logging.md](../../docs/debug_capabilities/logging.md)),
which compiles to nothing without `CPU_DEBUG_CAPS`; don't print with `std::cout` or
`printf`. Guard other debug-only code with `CPU_DEBUG_CAPS` (for example
`CPU_DEBUG_CAP_ENABLE(...)`), and document a new debug capability in
[debug_capabilities/](../../docs/debug_capabilities/README.md).

## Type dispatch with OV_SWITCH

For nodes that handle multiple element types, **always** dispatch with the
`OV_SWITCH` macro rather than a manual `if/else` or `switch` on the element type.
`OV_SWITCH` lets conditional compilation eliminate unused type specialisations at
compile time, reducing binary size; manual chains defeat it. See
[selective_build.md](../../docs/selective_build.md#in-code-conditional-compilation)
for the macro reference.

```cpp
namespace {
struct OpNameContext {
    OpName& node;
};
}  // namespace

template <class T>
struct OpName::OpNameExecute {
    void operator()(OpNameContext& ctx) {
        ctx.node.executeImpl<T>();
    }
};

void OpName::execute([[maybe_unused]] const dnnl::stream& strm) {
    auto precision = getParentEdgeAt(0)->getMemory().getDesc().getPrecision();
    OpNameContext ctx = {*this};
    OV_SWITCH(intel_cpu,
              OpNameExecute,
              ctx,
              precision,
              OV_CASE(ov::element::f32, float),
              OV_CASE(ov::element::bf16, ov::bfloat16),
              OV_CASE(ov::element::f16, ov::float16),
              OV_CASE(ov::element::i32, int32_t))
}
```

## Supporting bf16 and f16

f32 runs on every supported host. A node supports bf16 or f16 in one of two
ways: with native instructions, or by converting the data to f32 and back.
How a precision is chosen for a model is described in the
[CPU device article](../../../../../docs/articles_en/openvino-workflow/running-inference/inference-devices-and-modes/cpu-device.rst).

### Native instructions

| Precision | Native support on x86 | Native support on ARM |
| --- | --- | --- |
| bf16 | AVX512_BF16 (`avx512_core_bf16`), AMX (`avx512_core_amx`) | - |
| f16 | AVX512_FP16 (`avx512_core_fp16`), AMX-FP16 (`avx512_core_amx_fp16`) | NEON fp16 |

CPUs with AVX2_VNNI_2 are not in this table. They have instructions that
convert bf16 and f16 to f32 and back, but no instructions that do bf16 or f16
arithmetic. On these CPUs bf16 and f16 run through the conversion described
below.

### Conversion to f32

Without native instructions, a node can still support bf16 or f16 by
converting the data to f32, computing in f32, and converting the result back.
Whether a node has such a conversion path is up to the node.

If the user sets the inference precision to bf16, the plugin accepts it on
x86_64 hosts with `avx512_core` or AVX2_VNNI_2, and otherwise keeps f32. f16 is
accepted on hosts with `avx512_core_fp16` or AVX2_VNNI_2, and on ARM with NEON
fp16.

## Guidelines for nodes

### Query-time support

- Make sure every configuration that `isSupportedOperation()` accepts has an
  implementation: trace it to an `ExecutorImplementation::supports()` that accepts it, and to an executor
  that doesn't throw in its constructor or in `update()`. A check that sits in only one
  branch (for example inside `if (compressed)`) leaves the other branches unchecked.
- A node that needs a specific ISA (for example AMX) rejects other hosts in
  `isSupportedOperation()` itself, even when the fusion that creates the op is registered
  only for that ISA. An extension op imported from an IR doesn't go through the pipeline
  gate.

### Precision and ISA

- When no executor supports bf16 or f16, fall back to f32 instead of failing with "no
  supported implementation".
- When the graph optimizer or the pipeline keeps a precision (for example f16), the node
  must support it.
- Use `ov::with_cpu_x86_*()` for node-level support queries and in tests. Use `mayiuse()`
  in emitters, in JIT-internal checks, and to check oneDNN implementation availability (the
  two are capped independently, see
  [max_isa.md](../../docs/debug_capabilities/max_isa.md)). `with_cpu_x86_bfloat16()` is
  true only with native AVX512_BF16, so it is not a general "bf16 is supported" test.
  Don't make `cpuUtils` PUBLIC just to reach ISA helpers from tests.

### Shapes

- A node that uses `InternalDynShapeInferFactory` sets its output shapes while it runs
  (see [Shape inference factories](#shape-inference-factories)). The default
  `isExecutable()` returns false when an input is empty, and then `executeDynamicImpl()` is
  not called. If a dynamic node must still run when an input is empty, override
  `isExecutable()` to return true for dynamic nodes, as `NonMaxSuppression`, `MatrixNms`,
  and `MultiClassNms` do (`isDynamicNode() || Node::isExecutable()`). A node that does this
  must handle zero-sized inputs in `executeDynamicImpl()`.
- Take output dims from the outputs (`getOutputShapeAtPort()` for static shapes, the
  destination memory after shape inference for dynamic ones), not from a fixed input index.

### Validation and arithmetic

- Kernels read raw memory without bounds checks, so the node validates the inputs before
  the kernel runs, once per inference. Check every relation between inputs that the kernel
  depends on: batch and head sizes across inputs and states, cache ranks and page and head
  sizes (plain and quantized), the rank before `dims[i]` is read, and that the page table
  and `subsequence_begins` cover all tokens (`token_begins[0] == 0`, the last entry equals
  `num_tokens`).
- Validate runtime values that the kernel uses as sizes or indices, such as frame sizes,
  lengths, and ids. Shape inference may not validate them: the default `needShapeInfer()`
  skips it when only values change, and a value can produce a zero output dim that the
  kernel still writes through its default path.
- Validate in one place, not per token or per page inside the kernel, and don't repeat what
  the core op spec or `shape_infer` already guarantees. Reference kernels may be more
  defensive.
- Watch size arithmetic: `int64` products such as `C*D` (use `ov::util::mul_overflow`), slot
  indices narrowed to `int32`, and signed/unsigned mixing in page ids.

### Memory and fusion

- Put packed or repacked weights in the shared weights cache (`context->getWeightsCache()`),
  keyed by the source weights and every attribute that changes the packing (layout,
  precision, ISA), as `DnnlExtensionUtils::computeWeightsStringHash` does.
- Check in-place port configs, `resolveInPlaceEdges` overrides, and `isInPlace()`: they change
  memory allocation and synchronization.
- Attributes that affect execution must survive `clone_with_new_inputs` and
  `visit_attributes`, otherwise model cache export and import breaks.
- Declare or reject fusion correctly in `canFuse` and for fused post-ops. An op that Snippets
  tokenizes never reaches the node.

## Node header and source skeleton

Files use `snake_case` names and `CamelCase` classes, in the
`ov::intel_cpu::node` namespace. Sources are listed explicitly in
[sources.cmake](../../sources.cmake): add new files to `CPU_PLUGIN_SRCS`, or to
the list for the configuration they are built for, such as `CPU_PLUGIN_X64_SRCS`
or `CPU_PLUGIN_ARM_SRCS`.

```cpp
// <op_name>.h
#pragma once

#include <memory>
#include <oneapi/dnnl/dnnl_common.hpp>
#include <string>

#include "graph_context.h"
#include "node.h"
#include "openvino/core/node.hpp"

namespace ov::intel_cpu::node {

class OpName : public Node {
public:
    OpName(const std::shared_ptr<ov::Node>& op, const GraphContext::CPtr& context);

    static bool isSupportedOperation(const std::shared_ptr<const ov::Node>& op,
                                     std::string& errorMessage) noexcept;
    void getSupportedDescriptors() override;
    void initSupportedPrimitiveDescriptors() override;
    void execute(const dnnl::stream& strm) override;
    [[nodiscard]] bool created() const override;
    [[nodiscard]] bool needPrepareParams() const override;
    void executeDynamicImpl(const dnnl::stream& strm) override;

private:
    // Op-specific attributes; template helpers for type dispatch.
};

}  // namespace ov::intel_cpu::node
```

**Key decisions for the header:**

| Question | If yes | If no |
|----------|--------|-------|
| Does the op need ISA-specific or multi-backend paths? | Use the Executor framework (`ExecutorFactory` + `ExecutorPtr`) — see [executors/README.md](executors/README.md) | Use direct `execute()` with `OV_SWITCH` type dispatch |
| Does the op need custom shape inference? | Add custom `ShapeInferFactory` | Use `NgraphShapeInferFactory` |
| Does the op need `prepareParams()`? | Override `needPrepareParams` → `true` | Override → `false` |
| Does the op have a data-dependent output shape? | Override `needShapeInfer()` | Don't override |

```cpp
// <op_name>.cpp
// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "<op_name>.h"

#include "cpu_types.h"
#include "openvino/core/except.hpp"
#include "openvino/op/<op_name>.hpp"          // core op
#include "shape_inference/shape_inference_cpu.hpp"

namespace ov::intel_cpu::node {

OpName::OpName(const std::shared_ptr<ov::Node>& op, const GraphContext::CPtr& context)
    : Node(op, context, NgraphShapeInferFactory(op)) {
    std::string errorMessage;
    if (!isSupportedOperation(op, errorMessage)) {
        OPENVINO_THROW_NOT_IMPLEMENTED(errorMessage);
    }
    // const auto typed_op = ov::as_type_ptr<const ov::op::vX::OpName>(op);
    // m_attribute = typed_op->get_attribute();
}

bool OpName::isSupportedOperation(const std::shared_ptr<const ov::Node>& op,
                                  std::string& errorMessage) noexcept {
    try {
        if (!ov::is_type<ov::op::vX::OpName>(op)) {
            errorMessage = "Only opsetX OpName operation is supported";
            return false;
        }
        // Additional checks: shape constraints, attribute values, etc.
    } catch (...) {
        return false;
    }
    return true;
}

void OpName::getSupportedDescriptors() {
    // CPU-specific validation if needed (core op already validated).
}

void OpName::initSupportedPrimitiveDescriptors() {
    if (!supportedPrimitiveDescriptors.empty()) {
        return;
    }
    auto inputPrecision = getOriginalInputPrecisionAtPort(0);
    auto outputPrecision = getOriginalOutputPrecisionAtPort(0);
    if (none_of(inputPrecision, ov::element::f32, ov::element::bf16,
                ov::element::f16, ov::element::i32)) {
        inputPrecision = ov::element::f32;
    }
    addSupportedPrimDesc({{LayoutType::ncsp, inputPrecision}},    // inputs
                         {{LayoutType::ncsp, outputPrecision}},   // outputs
                         impl_desc_type::ref);
}

bool OpName::created() const {
    return getType() == Type::OpName;
}

bool OpName::needPrepareParams() const {
    return false;
}

void OpName::executeDynamicImpl(const dnnl::stream& strm) {
    execute(strm);
}

void OpName::execute([[maybe_unused]] const dnnl::stream& strm) {
    // Option A: call the reference implementation directly.
    // Option B: dispatch element type with OV_SWITCH (see above).
}

}  // namespace ov::intel_cpu::node
```

For nodes more complex than portable C++ (JIT, oneDNN, multi-ISA), the body of
`initSupportedPrimitiveDescriptors`/`prepareParams`/`execute` is driven by the
executor framework — see [executors/README.md](executors/README.md).

## See also

- [executors/README.md](executors/README.md) — executor framework for non-trivial ops.
- [kernels/simd/README.md](kernels/simd/README.md) — SIMD abstraction for kernels.
- [../../docs/selective_build.md](../../docs/selective_build.md#in-code-conditional-compilation) — `OV_SWITCH` / `OV_CPU_INSTANCE_*` and conditional compilation.
