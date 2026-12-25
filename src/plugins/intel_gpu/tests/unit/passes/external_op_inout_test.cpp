// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// ArgKind::INOUT: an input of a runtime extension kernel that the kernel also writes in place. The plugin records the
// INOUT inputs in the external_op primitive, and rejects the model at three layers:
//  Layer 1 (compile time, ProgramBuilder): the producer must be a Parameter or a ReadValue, and the write must be ordered
//          against every other reader of that data, and the producer must be bound to that one input index only (R31-1,
//          R31-7, R31-9: no tautological type assertion, no producer shared by two inputs);
//  Layer 2 (final graph, external_op_inst constructor): the input must be bound to an input_layout or an optimized
//          read_value, and must be dense - on the compile path and on the cache import path alike;
//  Layer 3 (inference, SyncInferRequest): a tensor the plugin would copy into a separate device buffer (a plain host
//          tensor, a merged batch tensor, a tensor that needs a type conversion) is rejected (R31-2 for batching).

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <functional>
#include <optional>
#include <sstream>

#if defined(_WIN32)
#    include <process.h>
#    define ov_gpu_getpid _getpid
#else
#    include <unistd.h>
#    define ov_gpu_getpid getpid
#endif

#include "intel_gpu/graph/serialization/binary_buffer.hpp"
#include "intel_gpu/graph/serialization/utils.hpp"
#include "intel_gpu/op/read_value.hpp"
#include "intel_gpu/plugin/remote_context.hpp"
#include "intel_gpu/plugin/variable_state.hpp"
#include "intel_gpu/primitives/assign.hpp"
#include "intel_gpu/primitives/eltwise.hpp"
#include "intel_gpu/primitives/external_op.hpp"
#include "intel_gpu/primitives/read_value.hpp"
#include "intel_gpu/primitives/reorder.hpp"
#include "intel_gpu/runtime/device_query.hpp"
#include "intel_gpu/runtime/extension_registry.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/assign.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/if.hpp"
#include "openvino/op/op.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/read_value.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/util/variable.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/extension/gpu_extension_api.hpp"
#include "openvino/runtime/intel_gpu/ocl/ocl.hpp"
#include "openvino/runtime/intel_gpu/properties.hpp"
#include "openvino/runtime/make_tensor.hpp"
#include "primitive_inst.h"
#include "test_utils.h"

using namespace cldnn;
using namespace ::tests;

// The operation is declared outside of an anonymous namespace: OPENVINO_OP needs external linkage.
namespace inout_test {

// out = x + cache; cache += 1 (the cache is written in place)
class InoutTestOp : public ov::op::Op {
public:
    OPENVINO_OP("InoutTestOp", "test");

    InoutTestOp() = default;
    InoutTestOp(const ov::Output<ov::Node>& x, const ov::Output<ov::Node>& cache) : Op({x, cache}) {
        constructor_validate_and_infer_types();
    }
    void validate_and_infer_types() override {
        set_output_type(0, get_input_element_type(0), get_input_partial_shape(0));
    }
    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector& args) const override {
        return std::make_shared<InoutTestOp>(args.at(0), args.at(1));
    }
    bool visit_attributes(ov::AttributeVisitor&) override {
        return true;
    }
};

// out = state + x, where the output is an alias of `state` (input 1): the kernel updates the output in place
class AliasTestOp : public ov::op::Op {
public:
    OPENVINO_OP("AliasTestOp", "test");

    AliasTestOp() = default;
    AliasTestOp(const ov::Output<ov::Node>& x, const ov::Output<ov::Node>& state) : Op({x, state}) {
        constructor_validate_and_infer_types();
    }
    void validate_and_infer_types() override {
        set_output_type(0, get_input_element_type(1), get_input_partial_shape(1));
    }
    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector& args) const override {
        return std::make_shared<AliasTestOp>(args.at(0), args.at(1));
    }
    bool visit_attributes(ov::AttributeVisitor&) override {
        return true;
    }
};

}  // namespace inout_test

namespace {

using namespace ov::intel_gpu::ext;
using inout_test::AliasTestOp;
using inout_test::InoutTestOp;

constexpr size_t kN = 16;

/// The device of the test engine (--device_suffix) for tests that compile through ov::Core.
std::string test_device_name() {
    const int id = cldnn::device_query::device_id;
    return id >= 0 ? "GPU." + std::to_string(id) : "GPU";
}

const char* const kInoutKernelSource =
    "__kernel void KERNEL_NAME(const __global float* restrict x, __global float* restrict cache, __global float* restrict y, uint n) {\n"
    "    const uint i = get_global_id(0);\n"
    "    if (i < n) {\n"
    "        y[i] = x[i] + cache[i];\n"
    "        cache[i] = cache[i] + 1.0f;\n"
    "    }\n"
    "}\n";

class InoutProvider final : public IGpuKernelProvider {
public:
    std::string provider_id() const override {
        return "InoutTest@test";
    }
    std::string content_hash() const override {
        return "inout-test-1";
    }
    bool validate(const NodeView& view) const override {
        return view.inputs.size() == 2 && view.inputs[0].type == ov::element::f32 && view.inputs[1].type == ov::element::f32;
    }
    std::vector<TensorDesc> infer_outputs(const NodeView& view) const override {
        return {view.inputs.at(0)};
    }
    std::vector<uint32_t> inout_inputs(const NodeView&) const override {
        return {1};
    }
    std::vector<StageSpec> make_stages(const NodeView&) const override {
        StageSpec stage;
        stage.name = "update";
        stage.language = KernelLanguage::OCL;
        stage.source = kInoutKernelSource;
        stage.args = {{ArgKind::INPUT, 0}, {ArgKind::INOUT, 1}, {ArgKind::OUTPUT, 0}, {ArgKind::SCALAR, 0}};
        return {stage};
    }
    void dispatch(uint32_t, const RuntimeView& view, DispatchSpec& out) const override {
        const size_t n = view.outputs.at(0).element_count();
        out.lws = {16, 1, 1};
        out.gws = {(n + 15) / 16 * 16, 1, 1};
        out.scalars = {Scalar::make_u32(static_cast<uint32_t>(n))};
    }
};

// Writes input 1 in place like InoutProvider, but never declares it: inout_inputs() is empty, so the primitive records
// no INOUT input, while make_stages() binds input 1 as ArgKind::INOUT (the binding is only created in create_impl()).
class CreateImplOnlyInoutProvider final : public IGpuKernelProvider {
public:
    std::string provider_id() const override {
        return "CreateImplOnlyInout@test";
    }
    std::string content_hash() const override {
        return "create-impl-only-inout-test-1";
    }
    bool validate(const NodeView& view) const override {
        return view.inputs.size() == 2 && view.inputs[0].type == ov::element::f32 && view.inputs[1].type == ov::element::f32;
    }
    std::vector<TensorDesc> infer_outputs(const NodeView& view) const override {
        return {view.inputs.at(0)};
    }
    std::vector<StageSpec> make_stages(const NodeView&) const override {
        StageSpec stage;
        stage.name = "update";
        stage.language = KernelLanguage::OCL;
        stage.source = kInoutKernelSource;
        stage.args = {{ArgKind::INPUT, 0}, {ArgKind::INOUT, 1}, {ArgKind::OUTPUT, 0}, {ArgKind::SCALAR, 0}};
        return {stage};
    }
    void dispatch(uint32_t, const RuntimeView& view, DispatchSpec& out) const override {
        const size_t n = view.outputs.at(0).element_count();
        out.lws = {16, 1, 1};
        out.gws = {(n + 15) / 16 * 16, 1, 1};
        out.scalars = {Scalar::make_u32(static_cast<uint32_t>(n))};
    }
};

class InoutExtension final : public GpuExtension {
public:
    bool bind(IGpuExtensionRegistry& registry, std::string& error) const override {
        return registry.register_provider(ov::DiscreteTypeInfo{"InoutTestOp", "test"}, std::make_shared<InoutProvider>(), error);
    }
};

// Declares both inputs INOUT: the same producer then feeds two INOUT indices.
class BothInputsInoutProvider final : public IGpuKernelProvider {
public:
    std::string provider_id() const override {
        return "BothInputsInout@test";
    }
    std::string content_hash() const override {
        return "both-inputs-inout-test-1";
    }
    bool validate(const NodeView& view) const override {
        return view.inputs.size() == 2 && view.inputs[0].type == ov::element::f32 && view.inputs[1].type == ov::element::f32;
    }
    std::vector<TensorDesc> infer_outputs(const NodeView& view) const override {
        return {view.inputs.at(0)};
    }
    std::vector<uint32_t> inout_inputs(const NodeView&) const override {
        return {0, 1};
    }
    std::vector<StageSpec> make_stages(const NodeView&) const override {
        StageSpec stage;
        stage.name = "update";
        stage.language = KernelLanguage::OCL;
        stage.source = kInoutKernelSource;
        stage.args = {{ArgKind::INPUT, 0}, {ArgKind::INOUT, 1}, {ArgKind::OUTPUT, 0}, {ArgKind::SCALAR, 0}};
        return {stage};
    }
    void dispatch(uint32_t, const RuntimeView& view, DispatchSpec& out) const override {
        const size_t n = view.outputs.at(0).element_count();
        out.lws = {16, 1, 1};
        out.gws = {(n + 15) / 16 * 16, 1, 1};
        out.scalars = {Scalar::make_u32(static_cast<uint32_t>(n))};
    }
};

class BothInputsInoutExtension final : public GpuExtension {
public:
    bool bind(IGpuExtensionRegistry& registry, std::string& error) const override {
        return registry.register_provider(ov::DiscreteTypeInfo{"InoutTestOp", "test"}, std::make_shared<BothInputsInoutProvider>(), error);
    }
};

class CreateImplOnlyInoutExtension final : public GpuExtension {
public:
    bool bind(IGpuExtensionRegistry& registry, std::string& error) const override {
        return registry.register_provider(ov::DiscreteTypeInfo{"InoutTestOp", "test"}, std::make_shared<CreateImplOnlyInoutProvider>(), error);
    }
};

const char* const kAliasKernelSource =
    "__kernel void KERNEL_NAME(const __global float* restrict x, __global float* restrict y, uint n) {\n"
    "    const uint i = get_global_id(0);\n"
    "    if (i < n) {\n"
    "        y[i] = y[i] + x[i];\n"
    "    }\n"
    "}\n";

// Output 0 is declared as an alias of input 1: the kernel reads and writes only the output.
class AliasProvider final : public IGpuKernelProvider {
public:
    std::string provider_id() const override {
        return "AliasTest@test";
    }
    std::string content_hash() const override {
        return "alias-test-1";
    }
    bool validate(const NodeView& view) const override {
        return view.inputs.size() == 2 && view.inputs[0].type == ov::element::f32 && view.inputs[1].type == ov::element::f32;
    }
    std::vector<TensorDesc> infer_outputs(const NodeView& view) const override {
        return {view.inputs.at(1)};
    }
    std::vector<OutputAlias> output_aliases(const NodeView&) const override {
        return {OutputAlias{0, 1}};
    }
    std::vector<StageSpec> make_stages(const NodeView&) const override {
        StageSpec stage;
        stage.name = "accumulate";
        stage.language = KernelLanguage::OCL;
        stage.source = kAliasKernelSource;
        stage.args = {{ArgKind::INPUT, 0}, {ArgKind::OUTPUT, 0}, {ArgKind::SCALAR, 0}};
        return {stage};
    }
    void dispatch(uint32_t, const RuntimeView& view, DispatchSpec& out) const override {
        const size_t n = view.outputs.at(0).element_count();
        out.lws = {16, 1, 1};
        out.gws = {(n + 15) / 16 * 16, 1, 1};
        out.scalars = {Scalar::make_u32(static_cast<uint32_t>(n))};
    }
};

class AliasExtension final : public GpuExtension {
public:
    bool bind(IGpuExtensionRegistry& registry, std::string& error) const override {
        return registry.register_provider(ov::DiscreteTypeInfo{"AliasTestOp", "test"}, std::make_shared<AliasProvider>(), error);
    }
};

// An extension that fails with a specific reason (UT-REG: the plugin reports the root cause of a binding failure).
class FailingInoutExtension final : public GpuExtension {
public:
    bool bind(IGpuExtensionRegistry&, std::string& error) const override {
        error = "injected kernel binding failure";
        return false;
    }
};

// A cache directory unique to the process that runs the test, removed on every exit path (RAII): two test runs must never
// share a compiled blob.
struct TempCacheDir {
    explicit TempCacheDir(std::string name) : path(std::filesystem::temp_directory_path() / (std::move(name) + "_" + std::to_string(ov_gpu_getpid()))) {
        std::filesystem::remove_all(path);
        std::filesystem::create_directories(path);
    }
    ~TempCacheDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
    TempCacheDir(const TempCacheDir&) = delete;
    TempCacheDir& operator=(const TempCacheDir&) = delete;
    std::filesystem::path path;
};

enum class Cache {
    PARAMETER,              // the cache is a Parameter
    CONVERTED_PARAMETER,    // f16 Parameter -> Convert -> cache (the plugin private ReadValue is not usable either)
    RELU_OF_PARAMETER,      // Parameter -> Relu -> cache
    SIBLING_NOT_ANCESTOR,   // the Parameter is also read by an operation that is not an ancestor of the writer
    SIBLING_ANCESTOR,       // the Parameter is also read by an ancestor of the writer
    READ_VALUE,             // the cache is the output of a ReadValue
    READ_VALUE_SHAPE_ONLY,  // a ReadValue with the writer and a ShapeOf as consumers
    READ_VALUE_MULTI_USE,   // a ReadValue whose value also reaches a second, unrelated consumer
    INIT_SUBGRAPH_READER,   // a Parameter read by the init subgraph of a ReadValue
};

std::shared_ptr<ov::Model> make_model(Cache kind, bool batched = false) {
    // A batchable model needs a dynamic batch: the batch is given per set_tensors() call.
    const ov::PartialShape x_shape = batched ? ov::PartialShape{-1, kN} : ov::PartialShape{1, kN};
    const ov::Shape const_shape = {1, kN};
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, x_shape);
    x->set_friendly_name("x");
    x->output(0).set_names({"x"});
    if (batched) {
        x->set_layout("N...");
    }
    ov::ParameterVector params{x};
    ov::SinkVector sinks;
    std::shared_ptr<ov::Node> cache;
    ov::ResultVector results;
    std::shared_ptr<ov::Node> x_input = x;

    switch (kind) {
    case Cache::PARAMETER:
    case Cache::CONVERTED_PARAMETER:
    case Cache::RELU_OF_PARAMETER:
    case Cache::SIBLING_NOT_ANCESTOR:
    case Cache::SIBLING_ANCESTOR: {
        const auto type = kind == Cache::CONVERTED_PARAMETER ? ov::element::f16 : ov::element::f32;
        auto p = std::make_shared<ov::op::v0::Parameter>(type, batched ? ov::PartialShape{-1, kN} : ov::PartialShape{1, kN});
        p->set_friendly_name("cache");
        p->output(0).set_names({"cache"});
        if (batched) {
            p->set_layout("N...");
        }
        params.push_back(p);
        cache = p;
        if (kind == Cache::CONVERTED_PARAMETER) {
            cache = std::make_shared<ov::op::v0::Convert>(p, ov::element::f32);
        } else if (kind == Cache::RELU_OF_PARAMETER) {
            cache = std::make_shared<ov::op::v0::Relu>(p);
        } else if (kind == Cache::SIBLING_NOT_ANCESTOR) {
            results.push_back(std::make_shared<ov::op::v0::Result>(std::make_shared<ov::op::v0::Relu>(p)));
        } else if (kind == Cache::SIBLING_ANCESTOR) {
            x_input = std::make_shared<ov::op::v1::Add>(x, std::make_shared<ov::op::v0::Relu>(p));
        }
        break;
    }
    case Cache::READ_VALUE:
    case Cache::READ_VALUE_SHAPE_ONLY:
    case Cache::READ_VALUE_MULTI_USE: {
        auto variable = std::make_shared<ov::op::util::Variable>(ov::op::util::VariableInfo{const_shape, ov::element::f32, "cache"});
        auto init = ov::op::v0::Constant::create(ov::element::f32, const_shape, std::vector<float>(kN, 0.0f));
        cache = std::make_shared<ov::op::v6::ReadValue>(init, variable);
        if (kind == Cache::READ_VALUE_SHAPE_ONLY) {
            // A ShapeOf only reads the shape: it does not make the ReadValue degenerate into a temporary copy.
            results.push_back(std::make_shared<ov::op::v0::Result>(std::make_shared<ov::op::v3::ShapeOf>(cache)));
        } else if (kind == Cache::READ_VALUE_MULTI_USE) {
            // A second, unrelated reader of the value: the write would be lost (R31-1).
            results.push_back(std::make_shared<ov::op::v0::Result>(std::make_shared<ov::op::v0::Relu>(cache)));
        }
        auto op = std::make_shared<InoutTestOp>(x_input, cache);
        sinks.push_back(std::make_shared<ov::op::v6::Assign>(op, variable));
        results.push_back(std::make_shared<ov::op::v0::Result>(op));
        return std::make_shared<ov::Model>(results, sinks, params);
    }
    case Cache::INIT_SUBGRAPH_READER: {
        // `cache` (a Parameter) is also read by the init subgraph of a ReadValue. Initialization is not ordered against
        // the kernel by a data dependency of the operation, but it happens before the graph runs, so this is accepted.
        auto init = std::make_shared<ov::op::v0::Relu>(x);
        auto variable = std::make_shared<ov::op::util::Variable>(ov::op::util::VariableInfo{const_shape, ov::element::f32, "state"});
        cache = std::make_shared<ov::op::v6::ReadValue>(init, variable);
        auto op = std::make_shared<InoutTestOp>(x_input, cache);
        sinks.push_back(std::make_shared<ov::op::v6::Assign>(op, variable));
        results.push_back(std::make_shared<ov::op::v0::Result>(op));
        return std::make_shared<ov::Model>(results, sinks, params);
    }
    }

    auto op = std::make_shared<InoutTestOp>(x_input, cache);
    results.push_back(std::make_shared<ov::op::v0::Result>(op));
    return std::make_shared<ov::Model>(results, params);
}

// An If whose then-body runs the INOUT operation on the body's own Parameters; the else-body passes `x` through.
std::shared_ptr<ov::Model> make_if_model() {
    const ov::PartialShape shape{1, kN};
    auto cond = std::make_shared<ov::op::v0::Parameter>(ov::element::boolean, ov::Shape{});
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);
    auto cache = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);

    auto then_x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);
    auto then_cache = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);
    auto then_result = std::make_shared<ov::op::v0::Result>(std::make_shared<InoutTestOp>(then_x, then_cache));
    auto else_x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);
    auto else_cache = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);
    auto else_result = std::make_shared<ov::op::v0::Result>(else_x);

    auto if_op = std::make_shared<ov::op::v8::If>(cond);
    if_op->set_then_body(std::make_shared<ov::Model>(ov::ResultVector{then_result}, ov::ParameterVector{then_x, then_cache}));
    if_op->set_else_body(std::make_shared<ov::Model>(ov::ResultVector{else_result}, ov::ParameterVector{else_x, else_cache}));
    if_op->set_input(x, then_x, else_x);
    if_op->set_input(cache, then_cache, else_cache);
    auto out = if_op->set_output(then_result, else_result);
    return std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(out)}, ov::ParameterVector{cond, x, cache});
}

enum class AliasInput {
    PARAMETER,           // the aliased input is a Parameter: the caller's buffer
    READ_VALUE,          // the aliased input is the output of a ReadValue whose only consumer is the operation
    READ_VALUE_SIBLING,  // a ReadValue that also feeds a second consumer (output 1 of the model)
};

// The same producer feeding two inputs of the INOUT operation: the kernel binds one buffer, so the INOUT index it
// declares cannot be distinguished from the other index bound to the same buffer.
enum class DoubleBound {
    PARAMETER,                       // the same Parameter feeds input 0 (regular) and input 1 (INOUT)
    READ_VALUE,                      // the same ReadValue feeds input 0 (regular) and input 1 (INOUT), as in make_model()
    READ_VALUE_BOTH_INOUT_INPUTS,    // the same ReadValue feeds input 0 and input 1, both declared INOUT
};

std::shared_ptr<ov::Model> make_double_bound_model(DoubleBound kind) {
    const ov::Shape shape = {1, kN};
    ov::ParameterVector params;
    ov::SinkVector sinks;
    std::shared_ptr<ov::Node> op;
    if (kind == DoubleBound::PARAMETER) {
        auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);
        x->output(0).set_names({"x"});
        params.push_back(x);
        // Input 0 and input 1 are the same output: one producer, two input indices.
        op = std::make_shared<InoutTestOp>(x, x);
    } else {
        // Built like make_model(READ_VALUE): the op is the only consumer of the ReadValue and the state is written back
        // through Assign(op, variable), so the check does not depend on the order in which the lowerings run.
        auto variable = std::make_shared<ov::op::util::Variable>(ov::op::util::VariableInfo{shape, ov::element::f32, "cache"});
        auto read_value = std::make_shared<ov::op::v6::ReadValue>(
            ov::op::v0::Constant::create(ov::element::f32, shape, std::vector<float>(kN, 0.0f)),
            variable);
        op = std::make_shared<InoutTestOp>(read_value, read_value);
        sinks.push_back(std::make_shared<ov::op::v6::Assign>(op, variable));
    }
    ov::ResultVector results{std::make_shared<ov::op::v0::Result>(op)};
    return std::make_shared<ov::Model>(results, sinks, params);
}

// Output 0 of the model is the aliased output; the ReadValue variants assign it back to the state.
std::shared_ptr<ov::Model> make_alias_model(AliasInput kind) {
    const ov::Shape shape = {1, kN};
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);
    x->output(0).set_names({"x"});
    ov::ParameterVector params{x};
    ov::SinkVector sinks;
    std::shared_ptr<ov::Node> state;
    std::shared_ptr<ov::op::util::Variable> variable;
    if (kind == AliasInput::PARAMETER) {
        auto p = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);
        p->output(0).set_names({"state"});
        params.push_back(p);
        state = p;
    } else {
        variable = std::make_shared<ov::op::util::Variable>(ov::op::util::VariableInfo{shape, ov::element::f32, "state"});
        state = std::make_shared<ov::op::v6::ReadValue>(ov::op::v0::Constant::create(ov::element::f32, shape, std::vector<float>(kN, 0.0f)), variable);
    }
    auto op = std::make_shared<AliasTestOp>(x, state);
    ov::ResultVector results{std::make_shared<ov::op::v0::Result>(op)};
    if (variable) {
        sinks.push_back(std::make_shared<ov::op::v6::Assign>(op, variable));
    }
    if (kind == AliasInput::READ_VALUE_SIBLING) {
        results.push_back(std::make_shared<ov::op::v0::Result>(std::make_shared<ov::op::v0::Relu>(state)));
    }
    return std::make_shared<ov::Model>(results, sinks, params);
}

ov::AnyMap f32_config() {
    return {ov::hint::inference_precision(ov::element::f32)};
}

class ExternalOpInout : public ::testing::Test {
protected:
    void SetUp() override {
        m_core.add_extension(std::make_shared<InoutExtension>());
    }

    ov::Core m_core;
};

// The Layer 1 error of a violated INOUT rule names the operation, the input and the reason.
void expect_inout_error(ov::Core& core, const std::shared_ptr<ov::Model>& model, const std::string& what) {
    try {
        core.compile_model(model, test_device_name(), f32_config());
        ADD_FAILURE() << "compile_model unexpectedly succeeded, expected an error about " << what;
    } catch (const ov::Exception& e) {
        const std::string message = e.what();
        EXPECT_NE(message.find("input 1"), std::string::npos) << message;
        EXPECT_NE(message.find(what), std::string::npos) << message;
    }
}

// The primitive named `id`, whose input index 1 is written in place (ArgKind::INOUT).
static external_op inout_copy_op(const primitive_id& id, const std::vector<input_info>& inputs) {
    return external_op(id, inputs, "InoutTest@test", {}, 1, {data_types::f32}, {}, {1});
}

// The primitive named `id`, whose output 0 is an alias of input 1.
static external_op alias_op(const primitive_id& id, const std::vector<input_info>& inputs) {
    return external_op(id, inputs, "AliasTest@test", {}, 1, {data_types::f32}, {}, {}, {{0, 1}});
}

// Copying host data into a remote tensor goes through the remote tensor interface (a remote tensor created by
// create_tensor() of the context), not through ov::Tensor.
// Reads the cache parameter back from a device tensor.
std::vector<float> read_back(const ov::Tensor& device_tensor) {
    ov::Tensor host(device_tensor.get_element_type(), device_tensor.get_shape());
    device_tensor.copy_to(host);
    const auto* data = host.data<const float>();
    return {data, data + host.get_size()};
}

}  // namespace

// The INOUT inputs are part of the primitive: they take part in hash and comparison and survive serialization.
TEST(external_op_inout_primitive, inout_inputs_take_part_in_hash_compare_and_serialization) {
    const std::vector<input_info> inputs = {input_info("x"), input_info("cache")};
    const external_op plain("ext", inputs, "InoutTest@test", {}, 1, {data_types::f32}, {});
    const external_op inout("ext", inputs, "InoutTest@test", {}, 1, {data_types::f32}, {}, {1});
    EXPECT_TRUE(plain.inout_inputs.empty());
    EXPECT_EQ(inout.inout_inputs, (std::vector<uint32_t>{1}));
    EXPECT_NE(plain.hash(), inout.hash());
    EXPECT_FALSE(plain == inout);
    EXPECT_TRUE(inout == external_op("ext", inputs, "InoutTest@test", {}, 1, {data_types::f32}, {}, {1}));

    auto& engine = get_test_engine();
    std::stringstream storage;
    BinaryOutputBuffer ob(storage);
    inout.save(ob);
    BinaryInputBuffer ib(storage, engine);
    external_op loaded;
    loaded.load(ib);
    EXPECT_EQ(loaded.inout_inputs, (std::vector<uint32_t>{1}));
    EXPECT_EQ(loaded.hash(), inout.hash());
    EXPECT_TRUE(loaded == inout);
}

// Layer 1/2/3 positive path: the compliant graph compiles and the kernel's write reaches the caller's device tensor.
TEST_F(ExternalOpInout, compliant_graph_writes_the_callers_device_tensor) {
    auto compiled = m_core.compile_model(make_model(Cache::PARAMETER), test_device_name(), f32_config());
    auto request = compiled.create_infer_request();

    std::vector<float> x(kN), cache0(kN);
    for (size_t i = 0; i < kN; ++i) {
        x[i] = static_cast<float>(i);
        cache0[i] = 10.0f + static_cast<float>(i);
    }
    ov::Tensor x_host(ov::element::f32, ov::Shape{1, kN}, x.data());
    request.set_input_tensor(0, x_host);
    // The tensor the request allocates is the one the kernel writes: it is read back after every call.
    auto cache_dev = request.get_input_tensor(1);
    std::copy(cache0.begin(), cache0.end(), cache_dev.data<float>());

    for (size_t step = 0; step < 2; ++step) {
        request.infer();
        const auto* out = request.get_output_tensor(0).data<const float>();
        for (size_t i = 0; i < kN; ++i) {
            ASSERT_FLOAT_EQ(out[i], x[i] + cache0[i] + static_cast<float>(step)) << "step " << step << " index " << i;
        }
    }
    const auto cache_after = read_back(cache_dev);
    for (size_t i = 0; i < kN; ++i) {
        ASSERT_FLOAT_EQ(cache_after[i], cache0[i] + 2.0f) << "index " << i;
    }
}

// The declaration of the INOUT inputs and the stages that bind them must agree: a provider that omits input 1 from
// inout_inputs() hands a primitive without INOUT inputs to create_impl(), which binds input 1 as ArgKind::INOUT there.
// The in-place write of such a binding would never reach the caller's buffer, so the implementation creation rejects it.
TEST_F(ExternalOpInout, stage_binding_an_undeclared_inout_input_is_rejected) {
    ov::Core core;
    core.add_extension(std::make_shared<CreateImplOnlyInoutExtension>());
    try {
        core.compile_model(make_model(Cache::PARAMETER), test_device_name(), f32_config());
        ADD_FAILURE() << "a stage that binds an input as ArgKind::INOUT without declaring it in inout_inputs() is accepted";
    } catch (const ov::Exception& e) {
        const std::string message = e.what();
        EXPECT_NE(message.find("CreateImplOnlyInout@test"), std::string::npos) << message;
        EXPECT_NE(message.find("inout_inputs() does not declare it"), std::string::npos) << message;
    }
}

// A runtime extension that is loaded but cannot bind (here: its binder fails) reports the root cause when the model is
// compiled: the unsupported operation alone would hide why the provider is missing.
TEST_F(ExternalOpInout, binding_failure_root_cause_reaches_the_compile_error) {
    ov::Core core;
    core.add_extension(std::make_shared<FailingInoutExtension>());
    try {
        core.compile_model(make_model(Cache::PARAMETER), test_device_name(), f32_config());
        ADD_FAILURE() << "a model whose provider failed to bind is compiled";
    } catch (const ov::Exception& e) {
        const std::string message = e.what();
        EXPECT_NE(message.find("is not supported"), std::string::npos) << message;
        EXPECT_NE(message.find("binding failed"), std::string::npos) << message;
        EXPECT_NE(message.find("injected kernel binding failure"), std::string::npos) << message;
    }
}

// Layer 1 (frontend, ProgramBuilder::is_inner_program()): the in-place write of an operation inside an If body cannot be
// bound to the caller's buffer, so the model is rejected at compile time.
TEST_F(ExternalOpInout, inout_input_inside_an_if_body_is_rejected) {
    try {
        m_core.compile_model(make_if_model(), test_device_name(), f32_config());
        ADD_FAILURE() << "an operation with INOUT inputs inside an If body is accepted";
    } catch (const ov::Exception& e) {
        const std::string message = e.what();
        EXPECT_NE(message.find("not allowed inside subgraph bodies"), std::string::npos) << message;
    }
}

// Layer 1: only a Parameter or a ReadValue is the memory of the caller / of a state. A Convert in between makes the
// kernel write a temporary tensor (R31-7: the old element type assertion was tautological and is gone; the type change is
// caught by the producer rule and by Layer 3's conversion check).
TEST_F(ExternalOpInout, converted_producer_is_rejected) {
    expect_inout_error(m_core, make_model(Cache::CONVERTED_PARAMETER), "Parameter or a ReadValue");
}

// Layer 1: any other producer (here a Relu) is a temporary.
TEST_F(ExternalOpInout, non_parameter_producer_is_rejected) {
    expect_inout_error(m_core, make_model(Cache::RELU_OF_PARAMETER), "Parameter or a ReadValue");
}

// Layer 1: another reader of the Parameter that is not ordered before the write would see either value.
TEST_F(ExternalOpInout, sibling_consumer_that_is_not_an_ancestor_is_rejected) {
    expect_inout_error(m_core, make_model(Cache::SIBLING_NOT_ANCESTOR), "does not run before the write");
}

// Layer 1: a reader that is an ancestor of the writer runs before it by its data dependency: accepted.
TEST_F(ExternalOpInout, sibling_consumer_that_is_an_ancestor_is_accepted) {
    EXPECT_NO_THROW(m_core.compile_model(make_model(Cache::SIBLING_ANCESTOR), test_device_name(), f32_config()));
}

// Layer 1: the output of a ReadValue is the memory of a state: accepted, and the write is visible through get_state().
TEST_F(ExternalOpInout, read_value_producer_is_accepted_and_the_write_is_visible_in_the_state) {
    const auto model = make_model(Cache::READ_VALUE);
    auto compiled = m_core.compile_model(model, test_device_name(), f32_config());
    auto request = compiled.create_infer_request();
    std::vector<float> x(kN, 1.0f);
    request.set_input_tensor(0, ov::Tensor(ov::element::f32, ov::Shape{1, kN}, x.data()));
    ASSERT_NO_THROW(request.infer());

    // Each execution adds one to every element of the state (the init value is 0).
    std::optional<ov::VariableState> found;
    for (auto& s : request.query_state()) {
        if (s.get_name() == "cache") {
            found = s;
        }
    }
    ASSERT_TRUE(found.has_value()) << "the state of the ReadValue is not reported by query_state()";
    auto& state = *found;
    const auto values = read_back(state.get_state());
    for (size_t i = 0; i < kN; ++i) {
        ASSERT_FLOAT_EQ(values[i], 1.0f) << "index " << i;
    }
    request.infer();
    const auto values_after_second_run = read_back(state.get_state());
    for (size_t i = 0; i < kN; ++i) {
        ASSERT_FLOAT_EQ(values_after_second_run[i], 2.0f) << "index " << i;
    }
}

// Layer 1: a ShapeOf consumer is allowed (it only reads the shape) ...
TEST_F(ExternalOpInout, read_value_with_a_shape_of_consumer_is_accepted) {
    EXPECT_NO_THROW(m_core.compile_model(make_model(Cache::READ_VALUE_SHAPE_ONLY), test_device_name(), f32_config()));
}

// ... any other consumer of a ReadValue is rejected (R31-1: the read would degenerate into a temporary buffer).
TEST_F(ExternalOpInout, read_value_with_a_second_value_consumer_is_rejected) {
    expect_inout_error(m_core, make_model(Cache::READ_VALUE_MULTI_USE), "must be the only consumer of a ReadValue");
}

// Layer 1: a producer of an INOUT input is bound to that one input only. The same Parameter feeds input 0 (regular) and
// input 1 (INOUT): the kernel binds one buffer for both, so the declared INOUT index cannot be told from the other one.
TEST_F(ExternalOpInout, parameter_shared_by_an_inout_and_a_regular_input_is_rejected) {
    try {
        m_core.compile_model(make_double_bound_model(DoubleBound::PARAMETER), test_device_name(), f32_config());
        ADD_FAILURE() << "a Parameter feeding both an INOUT and a regular input is accepted";
    } catch (const ov::Exception& e) {
        const std::string message = e.what();
        EXPECT_NE(message.find("input 1 is written in place"), std::string::npos) << message;
        EXPECT_NE(message.find("input 0"), std::string::npos) << message;
        EXPECT_NE(message.find("same buffer though it is not declared INOUT"), std::string::npos) << message;
        EXPECT_NE(message.find("bound to that one input only"), std::string::npos) << message;
    }
}

// Layer 1: same rule for a ReadValue producer. Both inputs are bound to the state when it is optimized away, and the
// copy otherwise would still make the kernel write a buffer the declaration does not describe.
TEST_F(ExternalOpInout, read_value_shared_by_an_inout_and_a_regular_input_is_rejected) {
    try {
        m_core.compile_model(make_double_bound_model(DoubleBound::READ_VALUE), test_device_name(), f32_config());
        ADD_FAILURE() << "a ReadValue feeding both an INOUT and a regular input is accepted";
    } catch (const ov::Exception& e) {
        const std::string message = e.what();
        EXPECT_NE(message.find("input 1 is written in place"), std::string::npos) << message;
        EXPECT_NE(message.find("input 0"), std::string::npos) << message;
        EXPECT_NE(message.find("bound to that one input only"), std::string::npos) << message;
    }
}

// Layer 1: two inputs declared INOUT may not share a producer either: the plugin would record two INOUT indices for one
// buffer.
TEST_F(ExternalOpInout, read_value_shared_by_two_inout_inputs_is_rejected) {
    ov::Core core;
    core.add_extension(std::make_shared<BothInputsInoutExtension>());
    try {
        core.compile_model(make_double_bound_model(DoubleBound::READ_VALUE), test_device_name(), f32_config());
        ADD_FAILURE() << "a ReadValue feeding two INOUT inputs is accepted";
    } catch (const ov::Exception& e) {
        const std::string message = e.what();
        // check_inout_inputs() iterates the sorted {0, 1}: input 0 is the index reported as written in place.
        EXPECT_NE(message.find("input 0 is written in place"), std::string::npos) << message;
        EXPECT_NE(message.find("input 1 is bound to the same buffer"), std::string::npos) << message;
    }
}

// Layer 1: an init subgraph of a ReadValue is not a data dependency of the operation, so its readers do not count as
// "another consumer" (the traversal never enters it).
TEST_F(ExternalOpInout, reader_inside_an_init_subgraph_is_not_treated_as_a_sibling_consumer) {
    auto model = make_model(Cache::INIT_SUBGRAPH_READER);
    // The op reads the ReadValue, so the Parameter is only read by the init subgraph: it must not reach the writer.
    EXPECT_NO_THROW(m_core.compile_model(model, test_device_name(), f32_config()));
}

// Layer 1: the GPU private ov::intel_gpu::op::ReadValue is deliberately not a ReadValueBase (it pairs with kv_cache, not
// with Assign), so it is not recognized as the memory of a state: the kernel would write the plugin's copy of the state.
TEST_F(ExternalOpInout, gpu_private_read_value_producer_is_rejected) {
    const auto const_shape = ov::Shape{1, kN};
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, kN});
    auto variable = std::make_shared<ov::op::util::Variable>(ov::op::util::VariableInfo{const_shape, ov::element::f32, "gpu_cache"});
    auto init = ov::op::v0::Constant::create(ov::element::f32, const_shape, std::vector<float>(kN, 0.0f));
    auto cache = std::make_shared<ov::intel_gpu::op::ReadValue>(init, variable);
    ASSERT_FALSE(ov::is_type<ov::op::util::ReadValueBase>(cache)) << "the invariant of this test assumes no ReadValueBase";
    auto op = std::make_shared<InoutTestOp>(x, cache);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{op}, ov::ParameterVector{x});

    expect_inout_error(m_core, model, "Parameter or a ReadValue");
}

// Layer 3: a plain host tensor bound to an INOUT input is copied into a separate device buffer, so the in-place write
// would be lost: infer() rejects it. A tensor that is not INOUT may still be a host tensor.
TEST_F(ExternalOpInout, plain_host_tensor_on_an_inout_input_is_rejected) {
    auto compiled = m_core.compile_model(make_model(Cache::PARAMETER), test_device_name(), f32_config());
    auto request = compiled.create_infer_request();
    std::vector<float> x(kN, 1.0f), cache(kN, 2.0f);
    request.set_input_tensor(0, ov::Tensor(ov::element::f32, ov::Shape{1, kN}, x.data()));
    request.set_input_tensor(1, ov::Tensor(ov::element::f32, ov::Shape{1, kN}, cache.data()));
    try {
        request.infer();
        ADD_FAILURE() << "a plain host tensor bound to an INOUT input is accepted";
    } catch (const ov::Exception& e) {
        const std::string message = e.what();
        EXPECT_NE(message.find("cache"), std::string::npos) << message;
        EXPECT_NE(message.find("written in place"), std::string::npos) << message;
        EXPECT_NE(message.find("copied"), std::string::npos) << message;
    }
    EXPECT_EQ(cache, std::vector<float>(kN, 2.0f));
}

// Layer 3: tensors the plugin uses directly are accepted - a same-context RemoteTensor, a USM host tensor of the same
// context (both written back in place) and the tensor the infer request allocated itself.
TEST_F(ExternalOpInout, remote_and_usm_host_tensors_are_written_back_in_place) {
    auto compiled = m_core.compile_model(make_model(Cache::PARAMETER), test_device_name(), f32_config());
    auto context = compiled.get_context();
    std::vector<float> x(kN, 1.0f);

    {
        // RemoteTensor: the kernel writes the device memory the caller holds. A freshly created device tensor starts at
        // 0.0f, so adding x (1.0f) writes 1.0f in place into the caller's remote tensor.
        auto request = compiled.create_infer_request();
        auto cache_remote = context.create_tensor(ov::element::f32, ov::Shape{1, kN});
        request.set_input_tensor(0, ov::Tensor(ov::element::f32, ov::Shape{1, kN}, x.data()));
        request.set_input_tensor(1, cache_remote);
        request.get_input_tensor(1);  // plugin tensor of the binding: the kernel's target memory
        ASSERT_NO_THROW(request.infer());
        EXPECT_FLOAT_EQ(request.get_output_tensor(0).data<const float>()[0], 1.0f);
        // the request tensor holds the written value
        const auto values = read_back(request.get_input_tensor(1));
        for (size_t i = 0; i < kN; ++i) {
            ASSERT_FLOAT_EQ(values[i], 1.0f) << "index " << i;
        }
    }
    {
        // USM host tensor: the memory the caller reads is the memory the kernel writes.
        auto request = compiled.create_infer_request();
        auto x_usm = context.create_host_tensor(ov::element::f32, ov::Shape{1, kN});
        auto cache_usm = context.create_host_tensor(ov::element::f32, ov::Shape{1, kN});
        for (size_t i = 0; i < kN; ++i) {
            x_usm.data<float>()[i] = 1.0f;
            cache_usm.data<float>()[i] = 2.0f;
        }
        request.set_input_tensor(0, x_usm);
        request.set_input_tensor(1, cache_usm);
        ASSERT_NO_THROW(request.infer());
        EXPECT_FLOAT_EQ(request.get_output_tensor(0).data<const float>()[0], 3.0f);
        for (size_t i = 0; i < kN; ++i) {
            ASSERT_FLOAT_EQ(cache_usm.data<const float>()[i], 3.0f) << "index " << i;
        }
    }
    {
        // The tensor of the request itself: allocated in the plugin and used without a copy.
        auto request = compiled.create_infer_request();
        std::fill_n(request.get_input_tensor(0).data<float>(), kN, 1.0f);
        std::fill_n(request.get_input_tensor(1).data<float>(), kN, 2.0f);
        EXPECT_NO_THROW(request.infer());
    }
}

// Layer 3: a USM host tensor of another RemoteContext is not shared with the kernel (the plugin would copy it), so it must
// be rejected on an INOUT input like a plain host tensor, never copied silently.
TEST_F(ExternalOpInout, usm_host_tensor_of_another_context_on_an_inout_input_is_rejected) {
    auto compiled = m_core.compile_model(make_model(Cache::PARAMETER), test_device_name(), f32_config());
    auto cl_ctx = compiled.get_context().as<ov::intel_gpu::ocl::ClContext>();
    cl::Context raw_ctx(cl_ctx.get(), true);
    cl::Context second_cl_ctx(raw_ctx.getInfo<CL_CONTEXT_DEVICES>());
    ov::intel_gpu::ocl::ClContext other_context(m_core, second_cl_ctx.get());
    auto x_usm = compiled.get_context().create_host_tensor(ov::element::f32, ov::Shape{1, kN});
    auto cache_usm = other_context.create_host_tensor(ov::element::f32, ov::Shape{1, kN});
    std::fill_n(x_usm.data<float>(), kN, 1.0f);
    std::fill_n(cache_usm.data<float>(), kN, 2.0f);

    auto request = compiled.create_infer_request();
    try {
        request.set_input_tensor(0, x_usm);
        request.set_input_tensor(1, cache_usm);
        request.infer();
        ADD_FAILURE() << "a USM host tensor of another context bound to an INOUT input is accepted";
    } catch (const ov::Exception&) {
    }
    for (size_t i = 0; i < kN; ++i) {
        ASSERT_FLOAT_EQ(cache_usm.data<const float>()[i], 2.0f) << "index " << i;
    }
}

// Layer 2: the final-graph invariant of external_op_inst, checked directly on constructed topologies (no device compiler
// needed to feed it an arbitrary final graph, and no optimization can run in between).
class ExternalOpInoutGraph : public ::testing::Test {
protected:
    void SetUp() override {
        m_registry = ov::intel_gpu::GpuExtensionRegistry::create({std::make_shared<InoutExtension>()});
        ASSERT_NE(m_registry, nullptr);
    }

    ExecutionConfig config() {
        auto& engine = get_test_engine();
        ExecutionConfig cfg = get_test_default_config(engine);
        cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        cfg.set_property(ov::intel_gpu::optimize_data(false));
        return cfg;
    }

    ov::intel_gpu::ExtensionContext ext_ctx() const {
        return {m_registry, {}, {}};
    }

    cldnn::program::ptr build_program(const topology& topology,
                                      const ExecutionConfig& cfg,
                                      bool is_internal = false,
                                      bool no_optimizations = false,
                                      bool is_body_program = false) {
        return cldnn::program::build_program(get_test_engine(), topology, cfg, is_internal, no_optimizations, is_body_program, ext_ctx());
    }

    ov::intel_gpu::GpuExtensionRegistry::Ptr m_registry;
};

// Layer 2 fires on a graph the optimizer left alone, as the cache import path hands the topology over: an inserted
// reorder in front of the INOUT input is not bound to the memory of a Parameter, and a read_value that keeps a copy
// (the plugin private ov::intel_gpu::op::ReadValue included) is not an optimized read_value. Both are rejected by the
// external_op_inst constructor, on the compile path and on the import path.
TEST_F(ExternalOpInoutGraph, unoptimized_read_value_and_inserted_reorder_are_rejected) {
    // What add_required_reorders() inserts when a consumer needs another format than its producer provides. Built with
    // no_optimizations=true so remove_redundant_reorders does not fold the reorder before external_op_inst runs.
    {
        topology inserted_reorders;
        inserted_reorders.add(input_layout("x", layout{{1, kN}, data_types::f32, format::bfyx}));
        inserted_reorders.add(input_layout("init", layout{{1, kN}, data_types::f32, format::bfyx}));
        inserted_reorders.add(read_value("cache", {input_info("init")}, "cache_var", {layout{{1, kN}, data_types::f32, format::bfyx}}));
        inserted_reorders.add(reorder("cache_reordered", input_info("cache"), format::bfyx, data_types::f32));
        inserted_reorders.add(inout_copy_op("ext", {input_info("x"), input_info("cache_reordered")}));
        auto prog = build_program(inserted_reorders, config(), false, true);
        try {
            cldnn::network net{prog};
            (void)net;
            ADD_FAILURE() << "a reorder between the read_value and the INOUT input is accepted";
        } catch (const ov::Exception& e) {
            EXPECT_NE(std::string(e.what()).find("must be bound to the memory of a Parameter"), std::string::npos) << e.what();
        }
    }

    // A read_value with a second value consumer keeps a copy: can_read_value_be_optimize() is false.
    {
        topology unoptimized;
        unoptimized.add(input_layout("x", layout{{1, kN}, data_types::f32, format::bfyx}));
        unoptimized.add(input_layout("init", layout{{1, kN}, data_types::f32, format::bfyx}));
        unoptimized.add(read_value("cache", {input_info("init")}, "cache_var", {layout{{1, kN}, data_types::f32, format::bfyx}}));
        unoptimized.add(eltwise("also_reads_cache", {input_info("cache"), input_info("x")}, eltwise_mode::sum));
        unoptimized.add(inout_copy_op("ext", {input_info("x"), input_info("cache")}));
        try {
            network(build_program(unoptimized, config()));
            ADD_FAILURE() << "a copy-keeping read_value is accepted as an INOUT producer";
        } catch (const ov::Exception& e) {
            EXPECT_NE(std::string(e.what()).find("must be bound to the memory of a Parameter"), std::string::npos) << e.what();
        }
    }

    // Cache import path: the constructor runs there as well (no optimizer in between). A blob whose final graph feeds the
    // INOUT input from a reordered copy fails the import instead of losing the write.
    {
        // Build a program with no_optimizations=true so the reorder stays in front of the INOUT input in the serialized
        // blob (build_program does not construct external_op_inst, so Layer 2 runs only when a network is created from
        // the imported program).
        topology saved;
        saved.add(input_layout("x", layout{{1, kN}, data_types::f32, format::bfyx}));
        saved.add(input_layout("cache", layout{{1, kN}, data_types::f32, format::bfyx}));
        saved.add(reorder("cache_reordered", input_info("cache"), format::bfyx, data_types::f32));
        saved.add(inout_copy_op("ext", {input_info("x"), input_info("cache_reordered")}));
        auto program = build_program(saved, config(), false, true);
        ASSERT_NE(program, nullptr);
        cldnn::membuf mem_buf;
        {
            std::ostream out_mem(&mem_buf);
            cldnn::BinaryOutputBuffer ob(out_mem);
            ob.set_stream(get_test_stream_ptr().get());
            program->save(ob);
        }

        // A fresh program loaded directly from the blob: constructing cldnn::network triggers external_op_inst Layer 2
        // validation on the imported graph itself (no topology rebuild or optimizer in between).
        auto imported_prog = std::make_shared<cldnn::program>(get_test_engine(), config(), ext_ctx());
        {
            std::istream in_mem(&mem_buf);
            cldnn::BinaryInputBuffer ib(in_mem, get_test_engine(), false, ext_ctx());
            imported_prog->load(ib);
        }
        const auto loaded_ext = imported_prog->get_node("ext").get_primitive();
        ASSERT_NE(loaded_ext, nullptr);
        ASSERT_EQ(std::static_pointer_cast<const external_op>(loaded_ext)->inout_inputs, (std::vector<uint32_t>{1}))
            << "the INOUT inputs did not survive the blob";
        try {
            cldnn::network network_under_test{imported_prog};
            (void)network_under_test;
            ADD_FAILURE() << "an imported final graph that copies the INOUT input is accepted";
        } catch (const ov::Exception& e) {
            EXPECT_NE(std::string(e.what()).find("must be bound to the memory of a Parameter"), std::string::npos) << e.what();
        }
    }
}

// A Parameter producer (an input_layout in the GPU graph): the kernel writes the caller's buffer. Accepted.
TEST_F(ExternalOpInoutGraph, input_layout_dependency_is_accepted) {
    topology topology;
    topology.add(input_layout("x", layout{{1, kN}, data_types::f32, format::bfyx}));
    topology.add(input_layout("cache", layout{{1, kN}, data_types::f32, format::bfyx}));
    topology.add(inout_copy_op("ext", {input_info("x"), input_info("cache")}));
    EXPECT_NO_THROW(network(build_program(topology, config())));
}

// A reorder in between makes the kernel write a temporary copy: rejected by the constructor.
TEST_F(ExternalOpInoutGraph, reorder_dependency_is_rejected) {
    topology topology;
    topology.add(input_layout("x", layout{{1, kN}, data_types::f32, format::bfyx}));
    topology.add(input_layout("cache", layout{{1, kN}, data_types::f32, format::bfyx}));
    topology.add(reorder("cache_reordered", input_info("cache"), format::bfyx, data_types::f32));
    topology.add(inout_copy_op("ext", {input_info("x"), input_info("cache_reordered")}));
    auto prog = build_program(topology, config(), false, true);
    try {
        cldnn::network net{prog};
        (void)net;
        ADD_FAILURE() << "a reorder in front of an INOUT input is accepted";
    } catch (const ov::Exception& e) {
        const std::string message = e.what();
        EXPECT_NE(message.find("must be bound to the memory of a Parameter"), std::string::npos) << message;
    }
}

// Layer 2: the same topology that input_layout_dependency_is_accepted accepts is rejected as the body of an If/Loop
// (is_body_program()), e.g. when it arrives from the cache import path.
TEST_F(ExternalOpInoutGraph, body_program_is_rejected) {
    topology body;
    body.add(input_layout("x", layout{{1, kN}, data_types::f32, format::bfyx}));
    body.add(input_layout("cache", layout{{1, kN}, data_types::f32, format::bfyx}));
    body.add(inout_copy_op("ext", {input_info("x"), input_info("cache")}));
    auto prog = build_program(body, config(), false, true, true);
    ASSERT_TRUE(prog->is_body_program());
    try {
        cldnn::network net{prog};
        (void)net;
        ADD_FAILURE() << "an INOUT input inside a body program is accepted";
    } catch (const ov::Exception& e) {
        const std::string message = e.what();
        EXPECT_NE(message.find("not allowed inside subgraph bodies"), std::string::npos) << message;
    }
}

// A padding makes the kernel write the wrong elements: rejected by the same invariant (one check_dense() predicate).
TEST_F(ExternalOpInoutGraph, padded_dependency_is_rejected) {
    topology topology;
    topology.add(input_layout("x", layout{{1, kN}, data_types::f32, format::bfyx}));
    auto padded = layout{{1, kN}, data_types::f32, format::bfyx};
    padded.data_padding = padding({0, 0, 0, 0}, {0, 0, 0, 4});
    topology.add(input_layout("cache", padded));
    topology.add(inout_copy_op("ext", {input_info("x"), input_info("cache")}));
    auto prog = build_program(topology, config(), false, true);
    try {
        cldnn::network net{prog};
        (void)net;
        ADD_FAILURE() << "a padded INOUT input is accepted";
    } catch (const ov::Exception& e) {
        const std::string message = e.what();
        EXPECT_NE(message.find("must be dense"), std::string::npos) << message;
    }
}

// A read_value dependency: the state memory is written in place when the primitive can be optimized away. Accepted.
TEST_F(ExternalOpInoutGraph, optimized_read_value_dependency_is_accepted) {
    topology topology;
    topology.add(input_layout("x", layout{{1, kN}, data_types::f32, format::bfyx}));
    topology.add(input_layout("init", layout{{1, kN}, data_types::f32, format::bfyx}));
    topology.add(read_value("cache", {input_info("init")}, "cache_var", {layout{{1, kN}, data_types::f32, format::bfyx}}));
    topology.add(inout_copy_op("ext", {input_info("x"), input_info("cache")}));
    auto cfg = config();
    cfg.set_property(ov::intel_gpu::optimize_data(true));
    EXPECT_NO_THROW(network(build_program(topology, cfg)));
}

// Layer 2/3 together for the compile + cache round trip: the INOUT inputs are part of the blob and the imported model
// still writes in place.
TEST_F(ExternalOpInout, model_cache_round_trip_keeps_the_in_place_write) {
    const TempCacheDir cache_dir("ov_gpu_external_op_inout_cache");
    auto config = f32_config();
    config.emplace(ov::cache_dir.name(), cache_dir.path.string());

    const auto write_once = [&](bool expect_cached) {
        auto compiled = m_core.compile_model(make_model(Cache::PARAMETER), test_device_name(), config);
        EXPECT_EQ(compiled.get_property(ov::loaded_from_cache), expect_cached);
        auto request = compiled.create_infer_request();
        std::vector<float> x(kN, 1.0f), cache0(kN, 2.0f);
        ov::Tensor x_host(ov::element::f32, ov::Shape{1, kN}, x.data());
        request.set_input_tensor(0, x_host);
        auto cache_dev = request.get_input_tensor(1);
        std::copy(cache0.begin(), cache0.end(), cache_dev.data<float>());
        request.infer();
        EXPECT_FLOAT_EQ(request.get_output_tensor(0).data<const float>()[0], 3.0f);
        EXPECT_FLOAT_EQ(read_back(cache_dev)[0], 3.0f);
    };
    write_once(false);
    write_once(true);
}

// Layer 3 for batched set_tensors (R31-2): the batch tensor is merged by the plugin, so every internal tensor of the
// port is checked before the merge - for the host merge branch and for the remote merge branch.
TEST_F(ExternalOpInout, batched_set_tensors_on_an_inout_input_is_rejected) {
    auto compiled = m_core.compile_model(make_model(Cache::PARAMETER, /*batched=*/true), test_device_name(), f32_config());
    auto request = compiled.create_infer_request();
    constexpr size_t batch = 2;

    const auto expect_batched_rejection = [&](const std::vector<ov::Tensor>& tensors, const char* what) {
        try {
            request.set_tensors(compiled.input(1), tensors);
            // Some hosts reject the batch later, at infer(): both rejections are fine, an accepted write is not.
            request.infer();
            ADD_FAILURE() << "a batched " << what << " tensor on an INOUT input is accepted";
        } catch (const ov::Exception& e) {
            const std::string message = e.what();
            EXPECT_NE(message.find("cache"), std::string::npos) << message;
        }
    };

    std::vector<ov::Tensor> host_tensors;
    for (size_t i = 0; i < batch; ++i) {
        std::vector<float> values(kN, 2.0f);
        host_tensors.emplace_back(ov::element::f32, ov::Shape{1, kN}, values.data());
    }
    expect_batched_rejection(host_tensors, "host");

    auto context = compiled.get_context();
    std::vector<ov::Tensor> remote_tensors;
    for (size_t i = 0; i < batch; ++i) {
        // The content is irrelevant: the call must be rejected before the merge.
        remote_tensors.push_back(context.create_tensor(ov::element::f32, ov::Shape{1, kN}));
    }
    expect_batched_rejection(remote_tensors, "remote");
}

// Output aliases (IGpuKernelProvider::output_aliases()): the output starts as the value of the aliased input and the kernel
// updates it in place. The output shares the memory of the input when that is the memory of a variable (no copy, and an
// Assign of the same variable skips its copy), and starts as a copy of the input otherwise.
TEST(external_op_alias_primitive, output_aliases_take_part_in_hash_compare_and_serialization) {
    const std::vector<input_info> inputs = {input_info("x"), input_info("state")};
    const external_op plain("ext", inputs, "AliasTest@test", {}, 1, {data_types::f32}, {});
    const auto aliased = alias_op("ext", inputs);
    EXPECT_TRUE(plain.output_aliases.empty());
    EXPECT_EQ(aliased.output_aliases, (std::vector<std::pair<uint32_t, uint32_t>>{{0, 1}}));
    EXPECT_NE(plain.hash(), aliased.hash());
    EXPECT_FALSE(plain == aliased);
    EXPECT_TRUE(aliased == alias_op("ext", inputs));

    auto& engine = get_test_engine();
    std::stringstream storage;
    BinaryOutputBuffer ob(storage);
    aliased.save(ob);
    BinaryInputBuffer ib(storage, engine);
    external_op loaded;
    loaded.load(ib);
    EXPECT_EQ(loaded.output_aliases, aliased.output_aliases);
    EXPECT_TRUE(loaded == aliased);
}

// ReadValue -> external_op(OutputAlias) -> Assign on the graph level: the output of the operation is the memory of the
// variable, so the kernel updates the state in place and the Assign has nothing to copy.
TEST(external_op_alias_graph, read_value_output_is_the_variable_memory_and_assign_skips_the_copy) {
    auto registry = ov::intel_gpu::GpuExtensionRegistry::create({std::make_shared<AliasExtension>()});
    ASSERT_NE(registry, nullptr);
    auto context = std::make_shared<ov::intel_gpu::RemoteContextImpl>("GPU", std::vector<cldnn::device::ptr>{get_test_engine().get_device()});
    auto& engine = context->get_engine();

    const auto lay = layout{{1, kN}, data_types::f32, format::bfyx};
    topology topology;
    topology.add(input_layout("x", lay));
    topology.add(input_layout("init", lay));
    topology.add(read_value("state", {input_info("init")}, "alias_var", {lay}));
    topology.add(alias_op("ext", {input_info("x"), input_info("state")}));
    topology.add(assign("assign", {input_info("ext")}, "alias_var", lay));

    ExecutionConfig cfg = get_test_default_config(engine);
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    cfg.set_property(ov::intel_gpu::optimize_data(true));
    auto program = cldnn::program::build_program(engine, topology, cfg, false, false, false, ov::intel_gpu::ExtensionContext{registry, {}, {}});
    auto net = std::make_shared<cldnn::network>(program);
    ASSERT_TRUE(net->get_primitive("state")->can_be_optimized());
    ov::intel_gpu::VariableStateInfo var_info{"alias_var", lay};
    auto variable = std::make_shared<ov::intel_gpu::VariableState>(var_info, context, net->get_shape_predictor());
    net->set_variable("alias_var", variable);

    std::vector<float> x(kN), state0(kN);
    for (size_t i = 0; i < kN; ++i) {
        x[i] = static_cast<float>(i);
        state0[i] = 10.0f + static_cast<float>(i);
    }
    auto x_mem = engine.allocate_memory(lay);
    auto init_mem = engine.allocate_memory(lay);
    set_values(x_mem, x);
    set_values(init_mem, state0);
    set_values(variable->get_memory(), state0);
    variable->set();
    net->set_input_data("x", x_mem);
    net->set_input_data("init", init_mem);

    for (size_t step = 1; step <= 2; ++step) {
        net->execute();
        EXPECT_TRUE(engine.is_the_same_buffer(*net->get_primitive("ext")->output_memory_ptr(), *variable->get_memory())) << "step " << step;
        mem_lock<float, mem_lock_type::read> values(variable->get_memory(), net->get_stream());
        for (size_t i = 0; i < kN; ++i) {
            ASSERT_FLOAT_EQ(values[i], state0[i] + static_cast<float>(step) * x[i]) << "step " << step << " index " << i;
        }
    }
}

class ExternalOpAlias : public ::testing::Test {
protected:
    void SetUp() override {
        m_core.add_extension(std::make_shared<AliasExtension>());
        m_x.assign(kN, 1.0f);
    }

    ov::InferRequest make_request(AliasInput kind) {
        m_request = m_core.compile_model(make_alias_model(kind), test_device_name(), f32_config()).create_infer_request();
        m_request.set_input_tensor(0, ov::Tensor(ov::element::f32, ov::Shape{1, kN}, m_x.data()));
        return m_request;
    }

    ov::VariableState state() {
        for (auto& s : m_request.query_state()) {
            if (s.get_name() == "state") {
                return s;
            }
        }
        OPENVINO_THROW("the state of the ReadValue is not reported by query_state()");
    }

    ov::Core m_core;
    ov::InferRequest m_request;
    std::vector<float> m_x;
};

// The ReadValue -> operation -> Assign loop accumulates x in the state; the output is the updated state.
TEST_F(ExternalOpAlias, read_value_to_assign_accumulates_in_the_state) {
    auto request = make_request(AliasInput::READ_VALUE);
    for (size_t step = 1; step <= 2; ++step) {
        request.infer();
        const auto* out = request.get_output_tensor(0).data<const float>();
        const auto in_state = read_back(state().get_state());
        for (size_t i = 0; i < kN; ++i) {
            ASSERT_FLOAT_EQ(out[i], static_cast<float>(step)) << "step " << step << " index " << i;
            ASSERT_FLOAT_EQ(in_state[i], static_cast<float>(step)) << "step " << step << " index " << i;
        }
    }
}

// A Parameter is the buffer of the caller: the output is a copy, the kernel must never write the input.
TEST_F(ExternalOpAlias, parameter_input_is_copied_and_never_modified) {
    auto request = make_request(AliasInput::PARAMETER);
    auto state_dev = request.get_input_tensor(1);
    std::vector<float> state0(kN);
    for (size_t i = 0; i < kN; ++i) {
        state0[i] = 10.0f + static_cast<float>(i);
    }
    std::copy(state0.begin(), state0.end(), state_dev.data<float>());

    for (size_t step = 0; step < 2; ++step) {
        request.infer();
        const auto* out = request.get_output_tensor(0).data<const float>();
        for (size_t i = 0; i < kN; ++i) {
            ASSERT_FLOAT_EQ(out[i], state0[i] + m_x[i]) << "step " << step << " index " << i;
        }
    }
    EXPECT_EQ(read_back(state_dev), state0);
}

// A sibling consumer must keep reading the value the state had before the operation.
TEST_F(ExternalOpAlias, read_value_with_a_sibling_consumer_is_copied) {
    auto request = make_request(AliasInput::READ_VALUE_SIBLING);
    std::vector<float> state0(kN);
    for (size_t i = 0; i < kN; ++i) {
        state0[i] = 10.0f + static_cast<float>(i);
    }
    state().set_state(ov::Tensor(ov::element::f32, ov::Shape{1, kN}, state0.data()));

    request.infer();
    const auto* out = request.get_output_tensor(0).data<const float>();
    const auto* sibling = request.get_output_tensor(1).data<const float>();
    const auto in_state = read_back(state().get_state());
    for (size_t i = 0; i < kN; ++i) {
        ASSERT_FLOAT_EQ(out[i], state0[i] + m_x[i]) << "index " << i;
        ASSERT_FLOAT_EQ(sibling[i], state0[i]) << "index " << i;
        ASSERT_FLOAT_EQ(in_state[i], state0[i] + m_x[i]) << "index " << i;
    }
}

// ReadValue(X) -> op(alias) -> Assign(Y): X is not assigned and must remain unmodified via the copy fallback.
TEST_F(ExternalOpAlias, read_value_to_different_assign_does_not_mutate_source_state) {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, kN});
    auto init_x = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, kN}, std::vector<float>(kN, 5.0f));
    auto init_y = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, kN}, std::vector<float>(kN, 0.0f));
    auto var_x = std::make_shared<ov::op::util::Variable>(ov::op::util::VariableInfo{ov::PartialShape{1, kN}, ov::element::f32, "state_x"});
    auto var_y = std::make_shared<ov::op::util::Variable>(ov::op::util::VariableInfo{ov::PartialShape{1, kN}, ov::element::f32, "state_y"});
    auto rv_x = std::make_shared<ov::op::v6::ReadValue>(init_x, var_x);
    auto rv_y = std::make_shared<ov::op::v6::ReadValue>(init_y, var_y);
    auto op = std::make_shared<inout_test::AliasTestOp>(x, rv_x);
    auto assign_y = std::make_shared<ov::op::v6::Assign>(op, var_y);
    auto y_out = std::make_shared<ov::op::v0::Relu>(rv_y);
    auto model = std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(op),
                                                              std::make_shared<ov::op::v0::Result>(y_out)},
                                             ov::SinkVector{assign_y},
                                             ov::ParameterVector{x});
    auto compiled = m_core.compile_model(model, "GPU", f32_config());
    auto req = compiled.create_infer_request();
    req.set_input_tensor(0, ov::Tensor(ov::element::f32, ov::Shape{1, kN}, m_x.data()));
    req.infer();
    req.infer();

    for (auto&& s : req.query_state()) {
        const auto vals = read_back(s.get_state());
        if (s.get_name() == "state_x") {
            for (size_t i = 0; i < kN; ++i) {
                ASSERT_FLOAT_EQ(vals[i], 5.0f) << "state_x was corrupted at index " << i;
            }
        } else if (s.get_name() == "state_y") {
            for (size_t i = 0; i < kN; ++i) {
                ASSERT_FLOAT_EQ(vals[i], 6.0f) << "state_y mismatch at index " << i;
            }
        }
    }
}

// ReadValue(X) -> op(alias) -> Relu -> Result (no Assign): X must remain unmodified via the copy fallback.
TEST_F(ExternalOpAlias, read_value_without_assign_does_not_mutate_source_state) {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, kN});
    auto init_x = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, kN}, std::vector<float>(kN, 7.0f));
    auto var_x = std::make_shared<ov::op::util::Variable>(ov::op::util::VariableInfo{ov::PartialShape{1, kN}, ov::element::f32, "state_x"});
    auto rv_x = std::make_shared<ov::op::v6::ReadValue>(init_x, var_x);
    auto op = std::make_shared<inout_test::AliasTestOp>(x, rv_x);
    auto relu = std::make_shared<ov::op::v0::Relu>(op);
    auto model = std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(relu)},
                                             ov::ParameterVector{x});
    auto compiled = m_core.compile_model(model, "GPU", f32_config());
    auto req = compiled.create_infer_request();
    req.set_input_tensor(0, ov::Tensor(ov::element::f32, ov::Shape{1, kN}, m_x.data()));
    for (int step = 0; step < 2; ++step) {
        req.infer();
        const auto* out = req.get_output_tensor(0).data<const float>();
        for (size_t i = 0; i < kN; ++i) {
            ASSERT_FLOAT_EQ(out[i], 8.0f) << "step " << step << " index " << i;
        }
    }
    const auto vals = read_back(req.query_state().at(0).get_state());
    for (size_t i = 0; i < kN; ++i) {
        ASSERT_FLOAT_EQ(vals[i], 7.0f) << "state_x was corrupted at index " << i;
    }
}
