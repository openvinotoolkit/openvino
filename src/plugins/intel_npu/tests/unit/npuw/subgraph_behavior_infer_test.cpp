// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <algorithm>
#include <any>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <ranges>
#include <set>
#include <sstream>
#include <tuple>
#include <vector>

// Parse OpenVINO's exported classes before the private-access test shim;
// changing Constant's access specifiers changes imported symbol names on MSVC.
#include "common_test_utils/test_assertions.hpp"
#include "openvino/op/ops.hpp"
#include "openvino/openvino.hpp"

#define private public
#include "compiled_model.hpp"
#undef private
#include "attn/attn_subgraph.hpp"
#include "common_test_utils/test_assertions.hpp"
#include "embedding/redirect_new_kv_to_output.hpp"
#include "intel_npu/ops/flash_attention_tile.hpp"
#include "just_sync_infer_request.hpp"
#include "llm_test_helpers.hpp"
#include "model_builder.hpp"
#include "moe/moe_subgraph.hpp"
#include "npuw_transformations/optimize_value_tensors.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/pass/stateful_to_stateless.hpp"
#include "openvino/runtime/make_tensor.hpp"
#include "partitioning/patterns/sdpa.hpp"
#include "pyramid_attention.hpp"
#include "unfold_sync_infer_request.hpp"
#include "unit_test_utils/mocks/openvino/runtime/mock_icore.hpp"

namespace {

using ov::test::npuw::build_llm_test_model;

constexpr std::size_t kSeqLen = 4u;
constexpr std::size_t kPastKvLen = 4u;
constexpr std::size_t kKVCacheSize = kSeqLen + kPastKvLen;
struct BehaviorHits {
    std::mutex mutex;
    std::vector<std::pair<std::size_t, std::size_t>> values;
};

struct EvaluationLog {
    std::mutex mutex;
    std::map<const ov::ICompiledModel*, std::vector<const ov::ISyncInferRequest*>> executions;
    std::vector<float> hfa_initial_max;
    std::map<std::string, std::shared_ptr<ov::Model>> exported_models;
    size_t next_export_id = 0;
    std::atomic<size_t> pending{0};
};

class TestPlugin final : public ov::IPlugin {
public:
    std::shared_ptr<ov::ICompiledModel> compile_model(const std::shared_ptr<const ov::Model>&,
                                                      const ov::AnyMap&) const override {
        OPENVINO_THROW("Unexpected TestPlugin::compile_model call in subgraph behavior test");
    }
    std::shared_ptr<ov::ICompiledModel> compile_model(const std::shared_ptr<const ov::Model>&,
                                                      const ov::AnyMap&,
                                                      const ov::SoPtr<ov::IRemoteContext>&) const override {
        OPENVINO_THROW("Unexpected TestPlugin::compile_model(context) call in subgraph behavior test");
    }
    std::shared_ptr<ov::ICompiledModel> import_model(std::istream&, const ov::AnyMap&) const override {
        OPENVINO_THROW("Unexpected TestPlugin::import_model(stream) call in subgraph behavior test");
    }
    std::shared_ptr<ov::ICompiledModel> import_model(std::istream&,
                                                     const ov::SoPtr<ov::IRemoteContext>&,
                                                     const ov::AnyMap&) const override {
        OPENVINO_THROW("Unexpected TestPlugin::import_model(stream, context) call in subgraph behavior test");
    }
    std::shared_ptr<ov::ICompiledModel> import_model(const ov::Tensor&, const ov::AnyMap&) const override {
        OPENVINO_THROW("Unexpected TestPlugin::import_model(blob) call in subgraph behavior test");
    }
    std::shared_ptr<ov::ICompiledModel> import_model(const ov::Tensor&,
                                                     const ov::SoPtr<ov::IRemoteContext>&,
                                                     const ov::AnyMap&) const override {
        OPENVINO_THROW("Unexpected TestPlugin::import_model(blob, context) call in subgraph behavior test");
    }
    ov::SupportedOpsMap query_model(const std::shared_ptr<const ov::Model>&, const ov::AnyMap&) const override {
        OPENVINO_THROW("Unexpected TestPlugin::query_model call in subgraph behavior test");
    }
    void set_property(const ov::AnyMap&) override {}
    ov::Any get_property(const std::string&, const ov::AnyMap&) const override {
        OPENVINO_THROW("Test plugin does not expose properties");
    }
    bool is_property_supported(const std::string&, const ov::AnyMap&) const override {
        return false;
    }
    ov::SoPtr<ov::IRemoteContext> create_context(const ov::AnyMap&) const override {
        OPENVINO_THROW("Unexpected TestPlugin::create_context call in subgraph behavior test");
    }
    ov::SoPtr<ov::IRemoteContext> get_default_context(const ov::AnyMap&) const override {
        OPENVINO_THROW("Unexpected TestPlugin::get_default_context call in subgraph behavior test");
    }
};

std::shared_ptr<ov::Model> build_static_llm_model() {
    auto model = build_llm_test_model();
    ov::pass::StatefulToStateless().run_on_model(model);
    model = model->clone();

    std::map<std::string, ov::PartialShape> new_shapes;
    for (const auto& input : model->inputs()) {
        const auto& name = input.get_any_name();
        const auto& pshape = input.get_partial_shape();

        if (name.find("input_ids") != std::string::npos || name.find("token_type_ids") != std::string::npos) {
            new_shapes[name] = ov::PartialShape{1, kSeqLen};
        } else if (name.find("attention_mask") != std::string::npos) {
            new_shapes[name] = ov::PartialShape{1, kKVCacheSize};
        } else if (name.find("position_ids") != std::string::npos) {
            new_shapes[name] = ov::PartialShape{1, kSeqLen};
        } else {
            auto static_shape = pshape;
            static_shape[0] = 1;
            static_shape[2] = kPastKvLen;
            new_shapes[name] = static_shape;
        }
    }

    model->reshape(new_shapes);
    model->validate_nodes_and_infer_types();
    return model;
}

std::size_t count_sdpa_nodes(const std::shared_ptr<ov::Model>& model) {
    const auto& ordered_ops = model->get_ordered_ops();
    return std::count_if(ordered_ops.begin(), ordered_ops.end(), [](const std::shared_ptr<ov::Node>& op) {
        return ov::is_type<ov::op::v13::ScaledDotProductAttention>(op);
    });
}

std::size_t count_runtime_behaviors(const std::shared_ptr<ov::npuw::CompiledModel>& compiled_model) {
    return std::count_if(compiled_model->m_compiled_submodels.begin(),
                         compiled_model->m_compiled_submodels.end(),
                         [](const auto& desc) {
                             return desc.pipeline.runtime_behavior.has_value();
                         });
}

// Count subgraphs where the attention runtime behavior was attached.  The test keys off the
// behavior's registered attn identity rather than only handles_function_prologue, since that
// callback flag is not unique to attention behaviors.
std::size_t count_dyn_attn_behaviors(const std::shared_ptr<ov::npuw::CompiledModel>& compiled_model) {
    return std::count_if(compiled_model->m_compiled_submodels.begin(),
                         compiled_model->m_compiled_submodels.end(),
                         [](const auto& desc) {
                             if (!desc.pipeline.runtime_behavior.has_value()) {
                                 return false;
                             }
                             const auto& spec = *desc.pipeline.runtime_behavior;
                             return spec.handles_function_prologue &&
                                    spec.registration.group == ov::npuw::patterns::attn::SDPA::group_name() &&
                                    spec.registration.name == ov::npuw::patterns::attn::SDPA::pattern_name();
                         });
}

class FakeSubCompiledModel;

class FakeSubInferRequest final : public ov::ISyncInferRequest {
public:
    explicit FakeSubInferRequest(std::shared_ptr<const FakeSubCompiledModel> compiled_model);

    void infer() override;
    ov::SoPtr<ov::ITensor> get_tensor(const ov::Output<const ov::Node>& port) const override {
        check_port(port);
        return ov::ISyncInferRequest::get_tensor(port);
    }
    void set_tensor(const ov::Output<const ov::Node>& port, const ov::SoPtr<ov::ITensor>& tensor) override {
        check_port(port);
        ov::ISyncInferRequest::set_tensor(port, tensor);
    }
    void check_tensors() const override {}
    std::vector<ov::SoPtr<ov::IVariableState>> query_state() const override {
        return {};
    }
    std::vector<ov::ProfilingInfo> get_profiling_info() const override {
        return {};
    }

private:
    void check_port(const ov::Output<const ov::Node>& port) const;
};

class FakeSubAsyncInferRequest final : public ov::IAsyncInferRequest {
public:
    explicit FakeSubAsyncInferRequest(const std::shared_ptr<ov::ISyncInferRequest>& request,
                                      std::shared_ptr<EvaluationLog> evaluation = {})
        : ov::IAsyncInferRequest(nullptr, nullptr, nullptr),
          m_request(request),
          m_evaluation(std::move(evaluation)) {}

    void start_async() override {
        if (m_evaluation) {
            OPENVINO_ASSERT(!m_pending, "Test request is still pending");
            m_pending = true;
            ++m_evaluation->pending;
            return;
        }
        complete();
    }

    void complete() {
        try {
            m_request->infer();
            if (m_callback) {
                m_callback(nullptr);
            }
        } catch (...) {
            if (m_callback) {
                m_callback(std::current_exception());
                return;
            }
            throw;
        }
    }

    void wait() override {
        if (m_pending) {
            m_pending = false;
            --m_evaluation->pending;
            complete();
        }
    }

    bool wait_for(const std::chrono::milliseconds&) override {
        wait();
        return true;
    }

    void cancel() override {}

    void set_callback(std::function<void(std::exception_ptr)> callback) override {
        m_callback = std::move(callback);
    }

    void infer() override {
        OPENVINO_ASSERT(!m_pending, "Test request is still pending");
        m_request->infer();
    }

    std::vector<ov::ProfilingInfo> get_profiling_info() const override {
        return m_request->get_profiling_info();
    }

    ov::SoPtr<ov::ITensor> get_tensor(const ov::Output<const ov::Node>& port) const override {
        return m_request->get_tensor(port);
    }

    void set_tensor(const ov::Output<const ov::Node>& port, const ov::SoPtr<ov::ITensor>& tensor) override {
        OPENVINO_ASSERT(!m_pending, "Cannot rebind a pending test request");
        m_request->set_tensor(port, tensor);
    }

    std::vector<ov::SoPtr<ov::ITensor>> get_tensors(const ov::Output<const ov::Node>& port) const override {
        return m_request->get_tensors(port);
    }

    void set_tensors(const ov::Output<const ov::Node>& port,
                     const std::vector<ov::SoPtr<ov::ITensor>>& tensors) override {
        m_request->set_tensors(port, tensors);
    }

    std::vector<ov::SoPtr<ov::IVariableState>> query_state() const override {
        return m_request->query_state();
    }

    const std::shared_ptr<const ov::ICompiledModel>& get_compiled_model() const override {
        return m_request->get_compiled_model();
    }

    const std::vector<ov::Output<const ov::Node>>& get_inputs() const override {
        return m_request->get_inputs();
    }

    const std::vector<ov::Output<const ov::Node>>& get_outputs() const override {
        return m_request->get_outputs();
    }

private:
    std::shared_ptr<ov::ISyncInferRequest> m_request;
    std::function<void(std::exception_ptr)> m_callback;
    std::shared_ptr<EvaluationLog> m_evaluation;
    bool m_pending = false;
};

class FakeSubCompiledModel final : public ov::ICompiledModel {
public:
    FakeSubCompiledModel(const std::shared_ptr<ov::Model>& model,
                         const std::shared_ptr<const ov::IPlugin>& plugin,
                         bool own_ports_only = false,
                         std::shared_ptr<EvaluationLog> evaluation = {})
        : ov::ICompiledModel(model, plugin, nullptr, nullptr),
          m_model(model),
          m_own_ports_only(own_ports_only),
          m_evaluation(std::move(evaluation)) {}

    bool own_ports_only() const {
        return m_own_ports_only;
    }

    const std::shared_ptr<EvaluationLog>& evaluation_log() const {
        return m_evaluation;
    }

    void export_model(std::ostream& stream) const override {
        if (m_evaluation) {
            std::lock_guard<std::mutex> lock(m_evaluation->mutex);
            const auto id = std::to_string(m_evaluation->next_export_id++);
            m_evaluation->exported_models.emplace(id, m_model->clone());
            stream << id;
        }
    }
    std::shared_ptr<const ov::Model> get_runtime_model() const override {
        return m_model;
    }
    void set_property(const ov::AnyMap&) override {}
    ov::Any get_property(const std::string& name) const override {
        if (name == ov::execution_devices.name()) {
            return std::vector<std::string>{"CPU"};
        }
        OPENVINO_THROW("Unsupported property: ", name);
    }
    std::shared_ptr<ov::ISyncInferRequest> create_sync_infer_request() const override {
        auto self = std::static_pointer_cast<const FakeSubCompiledModel>(shared_from_this());
        return std::make_shared<FakeSubInferRequest>(std::move(self));
    }
    std::shared_ptr<ov::IAsyncInferRequest> create_infer_request() const override {
        return std::make_shared<FakeSubAsyncInferRequest>(create_sync_infer_request(), m_evaluation);
    }

private:
    std::shared_ptr<ov::Model> m_model;
    bool m_own_ports_only = false;
    std::shared_ptr<EvaluationLog> m_evaluation;
};

// When the compiled submodels are imported from a cache, each blob gets its own I/O nodes
// rebuilt from the blob metadata, so a port of one compiled model is not guaranteed to be
// resolved by an infer request created from another one. own_ports_only models exactly that.
void FakeSubInferRequest::check_port(const ov::Output<const ov::Node>& port) const {
    const auto& compiled_model = get_compiled_model();
    if (!std::static_pointer_cast<const FakeSubCompiledModel>(compiled_model)->own_ports_only()) {
        return;
    }
    const auto& inputs = compiled_model->inputs();
    const auto& outputs = compiled_model->outputs();
    OPENVINO_ASSERT(std::find(inputs.begin(), inputs.end(), port) != inputs.end() ||
                        std::find(outputs.begin(), outputs.end(), port) != outputs.end(),
                    "Cannot find tensor for port ",
                    port);
}

// Some ports (e.g. the Dynamic-attention sub-model's past-KV input) are intentionally dynamic;
// substitute a placeholder for preallocation, since set_tensor() rebinds the real shape later.
ov::Shape resolve_placeholder_shape(const ov::Output<const ov::Node>& port) {
    const auto& pshape = port.get_partial_shape();
    ov::Shape shape(pshape.rank().get_length());
    for (std::size_t i = 0; i < shape.size(); ++i) {
        shape[i] =
            pshape[i].is_static() ? pshape[i].get_length() : static_cast<std::size_t>(pshape[i].get_min_length());
    }
    return shape;
}

FakeSubInferRequest::FakeSubInferRequest(std::shared_ptr<const FakeSubCompiledModel> compiled_model)
    : ov::ISyncInferRequest(std::move(compiled_model)) {
    for (const auto& input : get_compiled_model()->inputs()) {
        ov::ISyncInferRequest::set_tensor(
            input,
            ov::get_tensor_impl(ov::Tensor(input.get_element_type(), resolve_placeholder_shape(input))));
    }
    for (const auto& output : get_compiled_model()->outputs()) {
        ov::ISyncInferRequest::set_tensor(
            output,
            ov::get_tensor_impl(ov::Tensor(output.get_element_type(), resolve_placeholder_shape(output))));
    }
    // Sparse request pools run a warmup before bindings are populated.
    for (const auto& input : get_compiled_model()->inputs()) {
        auto tensor = ov::ISyncInferRequest::get_tensor(input);
        std::memset(tensor->data(), 0, tensor->get_byte_size());
    }
}

void FakeSubInferRequest::infer() {
    const auto compiled = std::static_pointer_cast<const FakeSubCompiledModel>(get_compiled_model());
    if (const auto& log = compiled->evaluation_log()) {
        ov::TensorVector inputs, outputs;
        for (const auto& port : compiled->inputs()) {
            inputs.push_back(ov::make_tensor(ov::ISyncInferRequest::get_tensor(port)));
            if (port.get_names().count("PAST_MAX")) {
                const auto& tensor = inputs.back();
                const float value = tensor.get_element_type() == ov::element::f16
                                        ? static_cast<float>(tensor.data<const ov::float16>()[0])
                                        : tensor.data<const float>()[0];
                std::lock_guard<std::mutex> lock(log->mutex);
                log->hfa_initial_max.push_back(value);
            }
        }
        for (const auto& port : compiled->outputs())
            outputs.push_back(ov::make_tensor(ov::ISyncInferRequest::get_tensor(port)));
        OPENVINO_ASSERT(compiled->get_runtime_model()->evaluate(outputs, inputs), "Test model evaluation failed");
        std::lock_guard<std::mutex> lock(log->mutex);
        log->executions[compiled.get()].push_back(this);
        return;
    }
    for (const auto& output : get_compiled_model()->outputs()) {
        auto tensor = ov::ISyncInferRequest::get_tensor(output);
        std::memset(tensor->data(), 0, tensor->get_byte_size());
    }
}

class SubgraphBehaviorInferTest : public ::testing::Test {
protected:
    ov::AnyMap base_props() const {
        return {{"NPU_USE_NPUW", "YES"},
                {"NPUW_DEVICES", "CPU"},
                {"NPUW_UNFOLD_IREQS", "NO"},
                {"NPUW_ATTN", "DYNAMIC"},
                {"NPUW_FOLD", "YES"},
                {"NPUW_ONLINE_PIPELINE", "REP"},
                {"NPUW_ONLINE_ISOLATE", "ATTN"},
                // The test model has only 2 layers so repeated blocks appear only twice.
                // Lower the thresholds so they survive cleanUpUniquesImpl and ens.repeated
                // stays non-empty (required for the FOLD pass to run at all).
                {"NPUW_ONLINE_KEEP_BLOCKS", "2"},
                {"NPUW_ONLINE_KEEP_BLOCK_SIZE", "1"}};
    }

    ov::AnyMap unfold_props() const {
        auto props = base_props();
        props["NPUW_UNFOLD_IREQS"] = "YES";
        return props;
    }
    std::shared_ptr<testing::NiceMock<ov::MockICore>> make_core(const std::shared_ptr<const ov::IPlugin>& plugin,
                                                                bool own_ports_only = false,
                                                                std::shared_ptr<EvaluationLog> evaluation = {}) const {
        auto core = std::make_shared<testing::NiceMock<ov::MockICore>>();

        ON_CALL(*core, get_supported_property(testing::_, testing::_, testing::_))
            .WillByDefault([](const std::string&, const ov::AnyMap& properties, const bool) {
                return properties;
            });
        ON_CALL(*core, get_property(testing::_, testing::_, testing::_))
            .WillByDefault([](const std::string&, const std::string& name, const ov::AnyMap&) -> ov::Any {
                if (name == ov::available_devices.name()) {
                    return std::vector<std::string>{};
                }
                if (name == ov::intel_npu::compiler_version.name()) {
                    return int64_t{0};
                }
                if (name == ov::device::architecture.name()) {
                    return std::string{};
                }
                if (name == ov::supported_properties.name() || name == ov::internal::supported_properties.name()) {
                    return std::vector<ov::PropertyName>{};
                }
                return {};
            });
        ON_CALL(*core, get_property(testing::_, testing::_))
            .WillByDefault([](const std::string&, const std::string& name) -> ov::Any {
                if (name == ov::available_devices.name()) {
                    return std::vector<std::string>{};
                }
                if (name == ov::supported_properties.name()) {
                    return std::vector<ov::PropertyName>{};
                }
                if (name == ov::intel_npu::compiler_version.name()) {
                    return static_cast<int64_t>(0);
                }
                if (name == ov::device::architecture.name()) {
                    return std::string{};
                }
                return {};
            });
        ON_CALL(*core,
                compile_model(testing::Matcher<const std::shared_ptr<const ov::Model>&>(testing::_),
                              testing::Matcher<const std::string&>(testing::StrEq("CPU")),
                              testing::Matcher<const ov::AnyMap&>(testing::_)))
            .WillByDefault([plugin, own_ports_only, evaluation](const std::shared_ptr<const ov::Model>& submodel,
                                                                const std::string&,
                                                                const ov::AnyMap&) {
                return ov::SoPtr<ov::ICompiledModel>{
                    std::make_shared<FakeSubCompiledModel>(std::const_pointer_cast<ov::Model>(submodel),
                                                           plugin,
                                                           own_ports_only,
                                                           evaluation)};
            });
        ON_CALL(*core,
                import_model(testing::Matcher<std::istream&>(testing::_),
                             testing::Matcher<const std::string&>(testing::StrEq("CPU")),
                             testing::Matcher<const ov::AnyMap&>(testing::_)))
            .WillByDefault(
                [plugin, own_ports_only, evaluation](std::istream& stream, const std::string&, const ov::AnyMap&) {
                    OPENVINO_ASSERT(evaluation != nullptr, "Test model import requires an evaluation log");
                    std::string id;
                    stream >> id;
                    std::lock_guard<std::mutex> lock(evaluation->mutex);
                    return ov::SoPtr<ov::ICompiledModel>{
                        std::make_shared<FakeSubCompiledModel>(evaluation->exported_models.at(id)->clone(),
                                                               plugin,
                                                               own_ports_only,
                                                               evaluation)};
                });

        return core;
    }
};

std::shared_ptr<ov::Model> build_moe_dispatch_test_model(size_t tokens, bool weight_offsets = false) {
    size_t experts = 4;  // non-const: the weight lambda below must actually capture it
    constexpr size_t hidden = 8, intermediate = 16, k = 2;
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{tokens, hidden});
    auto router = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{tokens, experts});
    auto scores = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{tokens, k});
    x->output(0).set_names({"hidden"});
    router->output(0).set_names({"logits"});
    scores->output(0).set_names({"scores"});
    auto hidden_state = std::make_shared<ov::op::v0::Tanh>(x);
    hidden_state->set_friendly_name("upstream_hidden");
    auto topk = std::make_shared<ov::op::v11::TopK>(router,
                                                    ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {k}),
                                                    1,
                                                    ov::op::v11::TopK::Mode::MAX,
                                                    ov::op::v11::TopK::SortType::SORT_VALUES);
    ov::OutputVector outputs;
    for (size_t layer = 0; layer < 2; ++layer) {
        auto weight = [layer, experts, weight_offsets](size_t out, size_t in, size_t seed) -> ov::Output<ov::Node> {
            std::vector<float> values(experts * out * in);
            for (size_t i = 0; i < values.size(); ++i)
                values[i] = (static_cast<float>((i + seed + layer + i / (out * in)) % 11) - 5.0f) / 16.0f;
            if (!weight_offsets)
                return ov::op::v0::Constant::create(ov::element::f32, ov::Shape{experts, out, in}, values);

            const ov::Shape grouped_shape{experts, out, in / 4, 4};
            std::vector<int8_t> packed_values(values.size());
            for (size_t i = 0; i < packed_values.size(); ++i)
                packed_values[i] = static_cast<int8_t>((i + seed + layer + i / (out * in)) % 8) - 4;
            auto packed = ov::op::v0::Constant::create(ov::element::i4, grouped_shape, packed_values);
            const ov::Shape offset_shape{1, out, in / 4, 1};
            const ov::Shape scale_shape{experts, out, in / 4, 1};
            std::vector<float> offsets(ov::shape_size(offset_shape)), scales(ov::shape_size(scale_shape));
            for (size_t i = 0; i < offsets.size(); ++i)
                offsets[i] = static_cast<float>(1 + (i + layer) % 5) / 8.0f;
            for (size_t i = 0; i < scales.size(); ++i)
                scales[i] = static_cast<float>(1 + (i + seed) % 7) / 32.0f;
            auto zero_point = ov::op::v0::Constant::create(ov::element::f32, offset_shape, offsets);
            auto shifted =
                std::make_shared<ov::op::v1::Subtract>(std::make_shared<ov::op::v0::Convert>(packed, ov::element::f32),
                                                       zero_point);
            auto scaled = std::make_shared<ov::op::v1::Multiply>(
                shifted,
                ov::op::v0::Constant::create(ov::element::f32, scale_shape, scales));
            auto biased = std::make_shared<ov::op::v1::Add>(scaled, zero_point);
            return std::make_shared<ov::op::v1::Reshape>(
                biased,
                ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, {experts, out, in}),
                false);
        };
        auto tile = std::make_shared<ov::op::v0::Tile>(
            hidden_state,
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, {experts, size_t{1}}));
        auto expanded = std::make_shared<ov::op::v1::Reshape>(
            tile,
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, {experts, tokens, hidden}),
            false);
        auto gate = std::make_shared<ov::op::v0::MatMul>(expanded, weight(intermediate, hidden, 1), false, true);
        auto up = std::make_shared<ov::op::v0::MatMul>(expanded, weight(intermediate, hidden, 2), false, true);
        auto activated = std::make_shared<ov::op::v1::Multiply>(std::make_shared<ov::op::v4::Swish>(gate), up);
        auto down = std::make_shared<ov::op::v0::MatMul>(activated, weight(hidden, intermediate, 3), false, true);
        auto expert = std::make_shared<ov::op::v1::Reshape>(
            down,
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, {experts, tokens, hidden}),
            false);
        auto scatter = std::make_shared<ov::op::v12::ScatterElementsUpdate>(
            ov::op::v0::Constant::create(ov::element::f32, ov::Shape{tokens, experts}, {0.0f}),
            topk->output(1),
            scores,
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {1}));
        auto transposed = std::make_shared<ov::op::v1::Transpose>(
            scatter,
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, {1, 0}));
        auto mixing = std::make_shared<ov::op::v1::Reshape>(
            transposed,
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, {experts, tokens, size_t{1}}),
            false);
        outputs.push_back(
            std::make_shared<ov::op::v1::ReduceSum>(std::make_shared<ov::op::v1::Multiply>(expert, mixing),
                                                    ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {0}),
                                                    false));
    }
    return std::make_shared<ov::Model>(outputs, ov::ParameterVector{x, router, scores}, "moe_dispatch_regression");
}

class MoEWeightChainDispatchTest : public SubgraphBehaviorInferTest, public ::testing::WithParamInterface<bool> {};

TEST_P(MoEWeightChainDispatchTest, MoESparseDispatchPreservesScoresUpstreamInputsAndCachedRequests) {
    for (const size_t tokens : {size_t{1}, size_t{7}}) {
        SCOPED_TRACE(tokens);
        auto model = build_moe_dispatch_test_model(tokens, GetParam());
        auto evaluation = std::make_shared<EvaluationLog>();
        auto plugin = std::make_shared<TestPlugin>();
        auto core = make_core(plugin, false, evaluation);
        plugin->set_core(core);
        ov::AnyMap props{{"NPUW_DEVICES", "CPU"},
                         {"NPUW_FALLBACK_EXEC", "NO"},
                         {"NPUW_FOLD", "YES"},
                         {"NPUW_FUNCALL_FOR_ALL", "YES"},
                         {"NPUW_UNFOLD_IREQS", "NO"},
                         {"NPUW_ONLINE_PIPELINE", "REP"},
                         {"NPUW_ONLINE_ISOLATE", "MOE"},
                         {"NPUW_ONLINE_KEEP_BLOCKS_TAGGED", "expert"},
                         {"NPUW_ONLINE_KEEP_BLOCK_SIZE", "4"},
                         {"NPUW_F16IC", "NO"},
                         {"NPUW_DQ", "NO"},
                         {"NPUW_MOE_POOL_SIZE", "2"},
                         {"NPUW_MOE_TOKEN_CHUNK_SIZE", "3"}};
        auto compiled = std::make_shared<ov::npuw::CompiledModel>(model->clone(), plugin, props);
        std::set<const ov::ICompiledModel*> expert_models;
        size_t expert_calls = 0;
        for (const auto& desc : compiled->m_compiled_submodels) {
            const auto real = desc.replaced_by ? &compiled->m_compiled_submodels.at(*desc.replaced_by) : &desc;
            if (const auto* state = ov::npuw::moe::get_compiled_experts(real->pipeline.context)) {
                ++expert_calls;
                EXPECT_EQ(state->num_active_experts, 2u);
                EXPECT_EQ(state->input_token_count, tokens);
                ASSERT_TRUE(state->_expert_input.original.has_value());
                const auto call_idx = static_cast<size_t>(&desc - compiled->m_compiled_submodels.data());
                EXPECT_TRUE(compiled->m_submodels_input_to_prev_output.count(
                    {call_idx, state->_expert_input.original.value()}));
                for (const auto& [chunk, submodel] : state->_compiled_models)
                    expert_models.insert(submodel._ptr.get());
            }
        }
        ASSERT_EQ(expert_calls, 2u) << "Must test the actual sparse executor, not a dense fallback";
        auto request = compiled->create_infer_request();
        evaluation->executions.clear();  // Exclude request-pool warmups.
        const auto history = [&]() {
            std::vector<const ov::ISyncInferRequest*> result;
            std::lock_guard<std::mutex> lock(evaluation->mutex);
            for (const auto* submodel : expert_models) {
                const auto& calls = evaluation->executions[submodel];
                result.insert(result.end(), calls.begin(), calls.end());
            }
            return result;
        };
        ov::TensorVector inputs;
        for (const auto& port : model->inputs())
            inputs.emplace_back(port.get_element_type(), port.get_shape());
        const auto check = [&]() {
            ov::TensorVector expected;
            for (const auto& port : model->outputs())
                expected.emplace_back(port.get_element_type(), port.get_shape());
            ASSERT_TRUE(model->evaluate(expected, inputs));
            for (size_t i = 0; i < inputs.size(); ++i)
                request->set_tensor(compiled->inputs()[i], ov::get_tensor_impl(inputs[i]));
            request->infer();
            EXPECT_EQ(evaluation->pending.load(), 0u);
            for (size_t i = 0; i < expected.size(); ++i) {
                const auto actual = request->get_tensor(compiled->outputs()[i]);
                ASSERT_EQ(actual->get_shape(), expected[i].get_shape());
                for (size_t element = 0; element < expected[i].get_size(); ++element)
                    EXPECT_NEAR(actual->data<float>()[element], expected[i].data<float>()[element], 1e-5f);
            }
        };
        const std::vector<std::array<float, 2>> scores{{0.7f, 0.3f},
                                                       {0.0f, 0.9f},
                                                       {-0.4f, 0.8f},
                                                       {0.0f, 0.0f},
                                                       {0.6f, 0.0f},
                                                       {0.7f, 0.3f},
                                                       {0.0f, 0.9f},
                                                       {1e-7f, -2e-8f}};
        for (size_t iteration = 0; iteration < scores.size(); ++iteration) {
            for (size_t i = 0; i < inputs[0].get_size(); ++i)
                inputs[0].data<float>()[i] = (static_cast<float>((i + iteration) % 9) - 4.0f) / 8.0f;
            std::fill_n(inputs[1].data<float>(), inputs[1].get_size(), -2.0f);
            for (size_t token = 0; token < tokens; ++token) {
                const size_t first = (iteration % 2 == 0 ? 0 : 1) + token;
                const size_t second = (iteration % 2 == 0 ? 1 : 3) + token;
                inputs[1].data<float>()[4 * token + first % 4] = 2.0f;
                inputs[1].data<float>()[4 * token + second % 4] = 1.0f;
                inputs[2].data<float>()[2 * token] = scores[iteration][0];
                inputs[2].data<float>()[2 * token + 1] = scores[iteration][1];
            }
            const auto before = history().size();
            check();
            if (scores[iteration][0] == 0.0f && scores[iteration][1] == 0.0f) {
                EXPECT_EQ(history().size(), before);
                for (const auto& port : compiled->outputs()) {
                    const auto tensor = request->get_tensor(port);
                    for (size_t i = 0; i < ov::shape_size(tensor->get_shape()); ++i)
                        EXPECT_FLOAT_EQ(tensor->data<float>()[i], 0.0f);
                }
            } else if (tokens == 1) {
                EXPECT_EQ(history().size() - before, 2u);  // One K-expert inference per layer.
            } else {
                EXPECT_GT(history().size(), before);
            }
        }
        if (tokens == 1) {
            const auto calls = history();
            ASSERT_EQ(calls.size(), 14u);
            // The first and third iterations select the same expert set with
            // different scores, separated by a different cached selection.
            EXPECT_EQ(calls[0], calls[4]);
            EXPECT_EQ(calls[1], calls[5]);
            EXPECT_NE(calls[0], calls[2]);
        } else {
            // Expert 0 starts before parse-ahead sees expert 1's invalid score.
            std::fill_n(inputs[1].data<float>(), inputs[1].get_size(), -2.0f);
            for (size_t token = 0; token < tokens; ++token) {
                inputs[1].data<float>()[4 * token] = 2.0f;
                inputs[1].data<float>()[4 * token + 1] = 1.0f;
                inputs[2].data<float>()[2 * token] = 0.7f;
                inputs[2].data<float>()[2 * token + 1] = std::numeric_limits<float>::quiet_NaN();
            }
            EXPECT_THROW(request->infer(), ov::Exception);
            EXPECT_EQ(evaluation->pending.load(), 0u) << "Exceptional prefill must drain outstanding chunks";
            for (size_t token = 0; token < tokens; ++token)
                inputs[2].data<float>()[2 * token + 1] = 0.3f;
            check();  // The same request remains usable after validation failure.
        }
    }
}

INSTANTIATE_TEST_SUITE_P(PlainAndOffsetWeights, MoEWeightChainDispatchTest, ::testing::Bool());

TEST_F(SubgraphBehaviorInferTest, SdpaBehaviorCanOverrideStaticLlmSubgraphExecution) {
    auto baseline_model = build_static_llm_model();
    ASSERT_GT(count_sdpa_nodes(baseline_model), 0u) << "The synthesized LLM model must contain SDPA nodes";
    auto hits = std::make_shared<BehaviorHits>();

    auto plugin = std::make_shared<TestPlugin>();
    auto core = make_core(plugin);
    plugin->set_core(core);

    auto baseline_compiled = std::make_shared<ov::npuw::CompiledModel>(baseline_model, plugin, base_props());
    EXPECT_EQ(count_runtime_behaviors(baseline_compiled), 0u);
    auto baseline_request = baseline_compiled->create_infer_request();
    ASSERT_NE(baseline_request, nullptr);
    baseline_request->infer();
    EXPECT_TRUE(hits->values.empty());

    auto behavior_model = build_static_llm_model();
    ASSERT_GT(count_sdpa_nodes(behavior_model), 0u);
    ov::npuw::v1::subgraphs::PatternRegistry behavior_registry;
    auto behavior_compiled =
        std::make_shared<ov::npuw::CompiledModel>(behavior_model, plugin, base_props(), &behavior_registry);
    bool attached_behavior = false;
    for (auto& desc : behavior_compiled->m_compiled_submodels) {
        if (!desc.compiled_model) {
            continue;
        }

        ov::npuw::v1::subgraphs::RuntimeBehaviorSpec spec;
        spec.registration.group = "test";
        spec.registration.name = "record-hit";
        spec.context.put<std::shared_ptr<BehaviorHits>>(hits);
        spec.factory =
            [](const ov::npuw::v1::subgraphs::Context& ctx) -> ov::npuw::v1::subgraphs::ISubgraphBehavior::Ptr {
            const auto recorder = ctx.get<std::shared_ptr<BehaviorHits>>();
            return std::make_unique<ov::npuw::v1::subgraphs::DirectBehavior>(
                [recorder](ov::npuw::v1::subgraphs::InferContext& infer_ctx) {
                    infer_ctx.legacy_infer();
                    std::lock_guard<std::mutex> lock(recorder->mutex);
                    recorder->values.emplace_back(infer_ctx.subgraph_idx, infer_ctx.real_subgraph_idx);
                });
        };
        desc.pipeline.runtime_behavior = std::move(spec);
        attached_behavior = true;
    }
    ASSERT_TRUE(attached_behavior) << "No compiled subgraph was available for runtime behavior injection";
    auto behavior_request = behavior_compiled->create_infer_request();
    ASSERT_NE(behavior_request, nullptr);
    behavior_request->infer();

    ASSERT_FALSE(hits->values.empty()) << "The SDPA stub behavior was not invoked during inference";
}

TEST_F(SubgraphBehaviorInferTest, RuntimeBehaviorForcesJustInferRequestWhenUnfoldIsEnabled) {
    auto plugin = std::make_shared<TestPlugin>();
    auto core = make_core(plugin);
    plugin->set_core(core);

    auto baseline_model = build_static_llm_model();
    auto baseline_compiled = std::make_shared<ov::npuw::CompiledModel>(baseline_model, plugin, unfold_props());
    auto baseline_request = baseline_compiled->create_sync_infer_request();
    ASSERT_NE(baseline_request, nullptr);
    EXPECT_NE(std::dynamic_pointer_cast<ov::npuw::UnfoldInferRequest>(baseline_request), nullptr);

    auto behavior_model = build_static_llm_model();
    auto hits = std::make_shared<BehaviorHits>();
    ov::npuw::v1::subgraphs::PatternRegistry behavior_registry;
    auto behavior_compiled =
        std::make_shared<ov::npuw::CompiledModel>(behavior_model, plugin, unfold_props(), &behavior_registry);

    bool attached_behavior = false;
    for (auto& desc : behavior_compiled->m_compiled_submodels) {
        if (!desc.compiled_model) {
            continue;
        }

        ov::npuw::v1::subgraphs::RuntimeBehaviorSpec spec;
        spec.registration.group = "test";
        spec.registration.name = "record-hit";
        spec.context.put<std::shared_ptr<BehaviorHits>>(hits);
        spec.factory =
            [](const ov::npuw::v1::subgraphs::Context& ctx) -> ov::npuw::v1::subgraphs::ISubgraphBehavior::Ptr {
            const auto recorder = ctx.get<std::shared_ptr<BehaviorHits>>();
            return std::make_unique<ov::npuw::v1::subgraphs::DirectBehavior>(
                [recorder](ov::npuw::v1::subgraphs::InferContext& infer_ctx) {
                    infer_ctx.legacy_infer();
                    std::lock_guard<std::mutex> lock(recorder->mutex);
                    recorder->values.emplace_back(infer_ctx.subgraph_idx, infer_ctx.real_subgraph_idx);
                });
        };
        desc.pipeline.runtime_behavior = std::move(spec);
        attached_behavior = true;
    }
    ASSERT_TRUE(attached_behavior);

    auto behavior_request = behavior_compiled->create_sync_infer_request();
    ASSERT_NE(behavior_request, nullptr);
    EXPECT_NE(std::dynamic_pointer_cast<ov::npuw::JustInferRequest>(behavior_request), nullptr);
    EXPECT_EQ(std::dynamic_pointer_cast<ov::npuw::UnfoldInferRequest>(behavior_request), nullptr);
}

// --- Dynamic-attention behavior gating tests ---
//
// These tests verify two properties:
//
//  1. When NPUW_ATTN=DYNAMIC + NPUW_ONLINE_ISOLATE=ATTN are set and the model has SDPA nodes
//     with dynamic KV-cache dimensions, the attn runtime behavior IS attached to the attention
//     subgraphs.
//
//  2. When either condition is absent (STATIC mode or no isolation), NO DynAttnBehavior is
//     attached.  This proves the gate is working correctly.
//
// build_dynamic_llm_model() produces a stateful→stateless-converted LLM whose KV-cache
// parameters retain dynamic dimensions — the exact shape that function::Attention::from()
// requires to succeed in DYNAMIC mode.

TEST_F(SubgraphBehaviorInferTest, DynAttnBehaviorAttachedWhenDynamicAttentionRequested) {
    auto model = ov::test::npuw::build_dynamic_attention_llm_model();
    ASSERT_GT(count_sdpa_nodes(model), 0u) << "Dynamic LLM model must contain SDPA nodes";

    auto plugin = std::make_shared<TestPlugin>();
    auto core = make_core(plugin);
    plugin->set_core(core);

    // base_props() has NPUW_ATTN=DYNAMIC and NPUW_ONLINE_ISOLATE=ATTN
    auto compiled = std::make_shared<ov::npuw::CompiledModel>(model, plugin, base_props());
    EXPECT_GT(count_dyn_attn_behaviors(compiled), 0u)
        << "DynAttnBehavior must be attached when NPUW_ATTN=DYNAMIC and NPUW_ONLINE_ISOLATE=ATTN";
}

TEST_F(SubgraphBehaviorInferTest, DynAttnBehaviorNotAttachedWithStaticAttentionMode) {
    auto model = ov::test::npuw::build_dynamic_attention_llm_model();

    auto plugin = std::make_shared<TestPlugin>();
    auto core = make_core(plugin);
    plugin->set_core(core);

    auto props = base_props();
    props["NPUW_ATTN"] = std::string("STATIC");
    auto compiled = std::make_shared<ov::npuw::CompiledModel>(model, plugin, props);
    EXPECT_EQ(count_dyn_attn_behaviors(compiled), 0u) << "DynAttnBehavior must NOT be attached when NPUW_ATTN=STATIC";
}

TEST_F(SubgraphBehaviorInferTest, DynAttnBehaviorNotAttachedWithoutAttnIsolation) {
    auto model = ov::test::npuw::build_dynamic_attention_llm_model();

    auto plugin = std::make_shared<TestPlugin>();
    auto core = make_core(plugin);
    plugin->set_core(core);

    // Remove NPUW_ONLINE_ISOLATE so no "attn" functions are created by the online partitioner.
    ov::AnyMap props = {{"NPU_USE_NPUW", "YES"},
                        {"NPUW_DEVICES", "CPU"},
                        {"NPUW_UNFOLD_IREQS", "NO"},
                        {"NPUW_ATTN", std::string("DYNAMIC")},
                        {"NPUW_FOLD", "YES"},
                        {"NPUW_ONLINE_PIPELINE", "REP"},
                        {"NPUW_ONLINE_KEEP_BLOCKS", "2"},
                        {"NPUW_ONLINE_KEEP_BLOCK_SIZE", "1"}};
    auto compiled = std::make_shared<ov::npuw::CompiledModel>(model, plugin, props);
    EXPECT_EQ(count_dyn_attn_behaviors(compiled), 0u)
        << "DynAttnBehavior must NOT be attached when NPUW_ONLINE_ISOLATE=ATTN is not set";
}

TEST_F(SubgraphBehaviorInferTest, HfaRequestPreservesDistinctSinkValuesForRepeatedLayers) {
    ov::ParameterVector parameters;
    ov::ResultVector results;
    for (size_t layer = 0; layer < 2; ++layer) {
        const auto suffix = std::to_string(layer);
        const auto make_param =
            [&](const std::string& name, const ov::Shape& shape, const ov::element::Type& type = ov::element::f32) {
                auto parameter = std::make_shared<ov::op::v0::Parameter>(type, shape);
                parameter->set_friendly_name(name + suffix);
                parameter->output(0).set_names({name + suffix});
                parameters.push_back(parameter);
                return parameter;
            };
        auto query = make_param("query.", {1, 4, 4, 16});
        auto past_key = make_param("past_key_values.key.", {1, 4, 8, 16}, ov::element::f16);
        auto past_value = make_param("past_key_values.value.", {1, 4, 8, 16}, ov::element::f16);
        auto new_key = make_param("new_key.", {1, 4, 4, 16});
        auto new_value = make_param("new_value.", {1, 4, 4, 16});
        auto mask = make_param("mask.", {1, 1, 4, 12});
        auto key = std::make_shared<ov::op::v0::Concat>(
            ov::OutputVector{std::make_shared<ov::op::v0::Convert>(past_key, ov::element::f32), new_key},
            2);
        auto value = std::make_shared<ov::op::v0::Concat>(
            ov::OutputVector{std::make_shared<ov::op::v0::Convert>(past_value, ov::element::f32), new_value},
            2);
        auto scores = std::make_shared<ov::op::v0::MatMul>(query, key, false, true);
        auto masked = std::make_shared<ov::op::v1::Add>(scores, mask);
        auto sink = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, 4, 1, 1}, {layer == 0 ? -2.0f : 2.0f});
        auto sink_shape = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {1, 4, 4, 1});
        auto sink_broadcast = std::make_shared<ov::op::v3::Broadcast>(sink, sink_shape);
        auto logits = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{masked, sink_broadcast}, -1);
        auto softmax = std::make_shared<ov::op::v8::Softmax>(logits, -1);
        auto probabilities =
            std::make_shared<ov::op::v8::Slice>(softmax,
                                                ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {0}),
                                                ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {12}),
                                                ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1}),
                                                ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1}));
        auto output = std::make_shared<ov::op::v0::MatMul>(probabilities, value);
        auto transposed = std::make_shared<ov::op::v1::Transpose>(
            output,
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {0, 2, 1, 3}));
        auto reshaped = std::make_shared<ov::op::v1::Reshape>(
            transposed,
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, {1, 4, 64}),
            false);
        results.push_back(std::make_shared<ov::op::v0::Result>(key));
        results.push_back(std::make_shared<ov::op::v0::Result>(value));
        results.push_back(std::make_shared<ov::op::v0::Result>(reshaped));
    }
    auto model = std::make_shared<ov::Model>(results, parameters, "repeated_sink_attention");

    auto evaluation = std::make_shared<EvaluationLog>();
    auto plugin = std::make_shared<TestPlugin>();
    auto core = make_core(plugin, /*own_ports_only=*/true, evaluation);
    plugin->set_core(core);
    auto props = base_props();
    props["NPUW_ATTN"] = std::string("HFA");
    props["NPUW_ONLINE_ISOLATE"] = std::string("P:SDPADecomposed/attn");
    props["NPUW_ATTN_HFA_FUSED"] = std::string("NO");
    props["NPUW_FALLBACK_EXEC"] = std::string("NO");
    props["NPUW_F16IC"] = std::string("NO");
    auto compiled = std::make_shared<ov::npuw::CompiledModel>(model->clone(), plugin, props);

    size_t repeated_calls = 0;
    for (size_t idx = 0; idx < compiled->m_compiled_submodels.size(); ++idx) {
        const auto& desc = compiled->m_compiled_submodels[idx];
        if (!desc.replaced_by) {
            continue;
        }
        const auto& body = compiled->m_compiled_submodels[*desc.replaced_by];
        EXPECT_EQ(ov::npuw::attn::get_compiled_hfa(body.pipeline.context), nullptr);
        repeated_calls += *desc.replaced_by != idx;
    }
    ASSERT_GT(repeated_calls, 0u);

    auto request = compiled->create_infer_request();
    ov::TensorVector inputs;
    for (const auto& input : model->inputs()) {
        ov::Tensor tensor(input.get_element_type(), input.get_shape());
        std::memset(tensor.data(), 0, tensor.get_byte_size());
        if (input.get_any_name().find("past_key_values.value.") == 0) {
            std::fill_n(tensor.data<ov::float16>(), tensor.get_size(), ov::float16{1.0f});
        } else if (input.get_any_name().find("new_value.") == 0) {
            std::fill_n(tensor.data<float>(), tensor.get_size(), 1.0f);
        }
        inputs.push_back(tensor);
        request->set_tensor(compiled->inputs()[inputs.size() - 1], ov::get_tensor_impl(tensor));
    }
    ov::TensorVector expected;
    for (const auto& output : model->outputs()) {
        expected.emplace_back(output.get_element_type(), output.get_shape());
    }
    ASSERT_TRUE(model->evaluate(expected, inputs));
    ASSERT_NO_THROW(request->infer());
    for (size_t output_index = 0; output_index < expected.size(); ++output_index) {
        const auto actual = request->get_tensor(compiled->outputs()[output_index]);
        ASSERT_EQ(actual->get_shape(), expected[output_index].get_shape());
        for (size_t element_index = 0; element_index < expected[output_index].get_size(); ++element_index) {
            EXPECT_NEAR(actual->data<const float>()[element_index],
                        expected[output_index].data<const float>()[element_index],
                        1e-5f);
        }
    }
    EXPECT_GT(expected[2].data<const float>()[0], expected[5].data<const float>()[0]);
}

TEST_F(SubgraphBehaviorInferTest, CwaiWithoutFoldRunsNoSinkAttention) {
    auto model = ov::test::npuw::build_dynamic_attention_llm_model();
    ov::npuw::util::OptimizeValueTensors(true).run_on_model(model);
    ov::npuw::RedirectNewKvToOutput().run_on_model(model);

    auto plugin = std::make_shared<TestPlugin>();
    auto core = make_core(plugin, /*own_ports_only=*/true);
    plugin->set_core(core);
    auto props = base_props();
    props["NPUW_FOLD"] = std::string("NO");
    props["NPUW_CWAI"] = std::string("YES");
    props["NPUW_ATTN"] = std::string("HFA");
    props["NPUW_ATTN_HFA_FUSED"] = std::string("NO");
    props["NPUW_FALLBACK_EXEC"] = std::string("NO");
    auto compiled = std::make_shared<ov::npuw::CompiledModel>(model, plugin, props);
    ASSERT_TRUE(
        std::any_of(compiled->m_compiled_submodels.begin(), compiled->m_compiled_submodels.end(), [](const auto& desc) {
            return desc.replaced_by.has_value();
        }));
    size_t hfa_functions = 0;
    for (const auto& desc : compiled->m_compiled_submodels) {
        if (ov::npuw::attn::get_compiled_hfa(desc.pipeline.context)) {
            ++hfa_functions;
            EXPECT_TRUE(desc.pipeline.runtime_behavior.has_value());
        }
    }
    ASSERT_GT(hfa_functions, 0u);

    auto request = compiled->create_infer_request();
    for (const auto& input : compiled->inputs()) {
        ov::Tensor tensor(input.get_element_type(), input.get_shape());
        std::memset(tensor.data(), 0, tensor.get_byte_size());
        if (input.get_names().count("position_ids")) {
            std::iota(tensor.data<int64_t>(), tensor.data<int64_t>() + tensor.get_size(), int64_t{0});
        }
        request->set_tensor(input, ov::get_tensor_impl(tensor));
    }
    EXPECT_NO_THROW(request->infer());
}

TEST_F(SubgraphBehaviorInferTest, CustomSinkDecompositionSelectsAttentionModes) {
    for (const auto& mode : {std::make_pair(std::string("HFA"), false),
                             std::make_pair(std::string("HFA"), true),
                             std::make_pair(std::string("PYRAMID"), false)}) {
        const auto& attention_mode = mode.first;
        const bool fused = mode.second;
        SCOPED_TRACE(attention_mode);
        SCOPED_TRACE(fused);
        auto model = ov::test::npuw::build_dynamic_attention_llm_model();
        size_t sink_layers = 0;
        for (const auto& node : model->get_ordered_ops()) {
            auto sdpa = ov::as_type_ptr<ov::op::v13::ScaledDotProductAttention>(node);
            if (!sdpa) {
                continue;
            }
            ASSERT_EQ(sdpa->get_input_size(), 5u);
            auto sink = ov::op::v0::Constant::create(ov::element::f32,
                                                     ov::Shape{1, 4, 1, 1},
                                                     {sink_layers++ == 0 ? -2.0f : 2.0f});
            auto with_sink = std::make_shared<ov::op::v13::ScaledDotProductAttention>(sdpa->input_value(0),
                                                                                      sdpa->input_value(1),
                                                                                      sdpa->input_value(2),
                                                                                      sdpa->input_value(3),
                                                                                      sdpa->input_value(4),
                                                                                      sink,
                                                                                      sdpa->get_causal());
            with_sink->set_friendly_name(sdpa->get_friendly_name());
            ov::replace_node(sdpa, with_sink);
        }
        ASSERT_EQ(sink_layers, 2u);
        ov::npuw::util::OptimizeValueTensors(true).run_on_model(model);
        ov::npuw::RedirectNewKvToOutput().run_on_model(model);
        auto reference = model->clone();

        auto evaluation = std::make_shared<EvaluationLog>();
        auto plugin = std::make_shared<TestPlugin>();
        auto core = make_core(plugin, /*own_ports_only=*/true, evaluation);
        plugin->set_core(core);
        auto props = base_props();
        props["NPUW_ATTN"] = attention_mode;
        props["NPUW_ATTN_HFA_FUSED"] = fused ? std::string("YES") : std::string("NO");
        props["NPUW_FALLBACK_EXEC"] = std::string("NO");
        auto compiled = std::make_shared<ov::npuw::CompiledModel>(model, plugin, props);
        size_t attention_calls = 0;
        for (const auto& desc : compiled->m_compiled_submodels) {
            if (!desc.replaced_by) {
                continue;
            }
            const auto& body = compiled->m_compiled_submodels[*desc.replaced_by];
            const auto* hfa = ov::npuw::attn::get_compiled_hfa(body.pipeline.context);
            if ((hfa && hfa->_sdpa_attention_info._sdpa_indices.attention_sink) ||
                (attention_mode == "PYRAMID" && ov::npuw::attn::get_compiled_pyramid(body.pipeline.context))) {
                ++attention_calls;
            }
            if (hfa) {
                for (const auto& op : hfa->_compiled_tile_model->get_runtime_model()->get_ordered_ops()) {
                    if (auto tile = ov::as_type_ptr<ov::intel_npu::op::FlashAttentionTile>(op)) {
                        EXPECT_LE(tile->get_input_size(), 7u);
                    }
                }
            }
        }
        if (fused) {
            EXPECT_EQ(attention_calls, 0u);
        } else {
            ASSERT_GE(attention_calls, 2u);
        }
        auto request = compiled->create_infer_request();
        ov::TensorVector inputs;
        for (const auto& input : compiled->inputs()) {
            ov::Tensor tensor(input.get_element_type(), input.get_shape());
            std::memset(tensor.data(), 0, tensor.get_byte_size());
            if (input.get_names().count("position_ids")) {
                std::iota(tensor.data<int64_t>(), tensor.data<int64_t>() + tensor.get_size(), int64_t{0});
            }
            inputs.push_back(tensor);
            request->set_tensor(input, ov::get_tensor_impl(tensor));
        }
        ov::TensorVector expected;
        for (const auto& output : reference->outputs()) {
            expected.emplace_back(output.get_element_type(), output.get_shape());
        }
        ASSERT_TRUE(reference->evaluate(expected, inputs));
        ASSERT_NO_THROW(request->infer());
        for (size_t output_idx = 0; output_idx < expected.size(); ++output_idx) {
            const auto actual = request->get_tensor(compiled->outputs()[output_idx]);
            ASSERT_EQ(actual->get_element_type(), ov::element::f32);
            ASSERT_EQ(actual->get_shape(), expected[output_idx].get_shape());
            for (size_t element_idx = 0; element_idx < expected[output_idx].get_size(); ++element_idx) {
                EXPECT_NEAR(actual->data<const float>()[element_idx],
                            expected[output_idx].data<const float>()[element_idx],
                            1e-3f);
            }
        }
    }
}

TEST_F(SubgraphBehaviorInferTest, PostQKScaleUsesStaticExecution) {
    for (const std::string mode : {"HFA", "PYRAMID"}) {
        SCOPED_TRACE(mode);
        auto model = ov::test::npuw::build_dynamic_attention_llm_model();
        ov::npuw::util::OptimizeValueTensors(true).run_on_model(model);
        ov::npuw::RedirectNewKvToOutput().run_on_model(model);
        auto unscaled_reference = model->clone();
        size_t scaled_attention_count = 0;
        for (const auto& node : model->get_ordered_ops()) {
            auto softmax = ov::as_type_ptr<ov::op::v8::Softmax>(node);
            if (!softmax) {
                continue;
            }
            auto add = ov::as_type_ptr<ov::op::v1::Add>(softmax->get_input_node_shared_ptr(0));
            ASSERT_NE(add, nullptr);
            const auto scores = add->input_value(0);
            ASSERT_TRUE(ov::is_type<ov::op::v0::MatMul>(scores.get_node_shared_ptr()));
            auto scale = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {0.5f});
            add->input(0).replace_source_output(std::make_shared<ov::op::v1::Multiply>(scores, scale));
            ++scaled_attention_count;
        }
        ASSERT_EQ(scaled_attention_count, 2u);
        model->validate_nodes_and_infer_types();
        auto reference = model->clone();

        auto evaluation = std::make_shared<EvaluationLog>();
        auto plugin = std::make_shared<TestPlugin>();
        auto core = make_core(plugin, true, evaluation);
        plugin->set_core(core);
        auto props = base_props();
        props["NPUW_ATTN"] = mode;
        props["NPUW_FALLBACK_EXEC"] = std::string("NO");
        auto compiled = std::make_shared<ov::npuw::CompiledModel>(model, plugin, props);
        for (const auto& desc : compiled->m_compiled_submodels) {
            EXPECT_EQ(ov::npuw::attn::get_compiled_hfa(desc.pipeline.context), nullptr);
            EXPECT_EQ(ov::npuw::attn::get_compiled_pyramid(desc.pipeline.context), nullptr);
        }

        auto request = compiled->create_infer_request();
        ov::TensorVector inputs;
        for (const auto& input : compiled->inputs()) {
            ov::Tensor tensor(input.get_element_type(), input.get_shape());
            std::memset(tensor.data(), 0, tensor.get_byte_size());
            if (input.get_names().count("position_ids")) {
                std::iota(tensor.data<int64_t>(), tensor.data<int64_t>() + tensor.get_size(), int64_t{0});
            } else if (tensor.get_element_type() == ov::element::f32) {
                for (size_t idx = 0; idx < tensor.get_size(); ++idx) {
                    tensor.data<float>()[idx] = static_cast<float>(static_cast<int>(idx % 11) - 5) * 0.2f;
                }
            }
            inputs.push_back(tensor);
            request->set_tensor(input, ov::get_tensor_impl(tensor));
        }
        ov::TensorVector expected;
        for (const auto& output : reference->outputs()) {
            expected.emplace_back(output.get_element_type(), output.get_shape());
        }
        ASSERT_TRUE(reference->evaluate(expected, inputs));
        ov::TensorVector unscaled_outputs;
        for (const auto& output : unscaled_reference->outputs()) {
            unscaled_outputs.emplace_back(output.get_element_type(), output.get_shape());
        }
        ASSERT_TRUE(unscaled_reference->evaluate(unscaled_outputs, inputs));
        bool scale_changes_output = false;
        for (size_t output_idx = 0; output_idx < expected.size(); ++output_idx) {
            for (size_t element_idx = 0; element_idx < expected[output_idx].get_size(); ++element_idx) {
                scale_changes_output |= std::abs(expected[output_idx].data<const float>()[element_idx] -
                                                 unscaled_outputs[output_idx].data<const float>()[element_idx]) > 1e-3f;
            }
        }
        ASSERT_TRUE(scale_changes_output);
        ASSERT_NO_THROW(request->infer());
        for (size_t output_idx = 0; output_idx < expected.size(); ++output_idx) {
            const auto actual = request->get_tensor(compiled->outputs()[output_idx]);
            ASSERT_EQ(actual->get_element_type(), ov::element::f32);
            ASSERT_EQ(actual->get_shape(), expected[output_idx].get_shape());
            for (size_t element_idx = 0; element_idx < expected[output_idx].get_size(); ++element_idx) {
                EXPECT_NEAR(actual->data<const float>()[element_idx],
                            expected[output_idx].data<const float>()[element_idx],
                            1e-3f);
            }
        }
    }
}

class HfaClosureInferTest : public SubgraphBehaviorInferTest,
                            public ::testing::WithParamInterface<std::tuple<bool, bool, bool>> {};

TEST_P(HfaClosureInferTest, ReadsDistinctSinkClosuresForRepeatedCalls) {
    auto model = ov::test::npuw::build_dynamic_attention_llm_model();
    ov::npuw::util::OptimizeValueTensors(true).run_on_model(model);
    ov::npuw::RedirectNewKvToOutput().run_on_model(model);
    auto reference_model = model->clone();
    size_t reference_layer = 0;
    for (const auto& node : reference_model->get_ordered_ops()) {
        auto softmax = ov::as_type_ptr<ov::op::v8::Softmax>(node);
        if (!softmax) {
            continue;
        }
        const auto consumers = softmax->output(0).get_target_inputs();
        auto sink = ov::op::v0::Constant::create(ov::element::f16,
                                                 ov::Shape{1, 4, 4, 1},
                                                 {reference_layer++ == 0 ? -2.0f : 2.0f});
        auto converted_sink = std::make_shared<ov::op::v0::Convert>(sink, ov::element::f32);
        auto logits =
            std::make_shared<ov::op::v0::Concat>(ov::OutputVector{softmax->input_value(0), converted_sink}, -1);
        softmax->input(0).replace_source_output(logits);
        auto probabilities =
            std::make_shared<ov::op::v8::Slice>(softmax,
                                                ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {0}),
                                                ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {12}),
                                                ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1}),
                                                ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1}));
        for (auto consumer : consumers) {
            consumer.replace_source_output(probabilities);
        }
    }
    ASSERT_EQ(reference_layer, 2u);
    reference_model->validate_nodes_and_infer_types();

    auto evaluation = std::make_shared<EvaluationLog>();
    auto plugin = std::make_shared<TestPlugin>();
    auto core = make_core(plugin, /*own_ports_only=*/true, evaluation);
    plugin->set_core(core);
    auto props = base_props();
    props["NPUW_ATTN"] = std::string("HFA");
    props["NPUW_ATTN_HFA_FUSED"] = std::get<2>(GetParam()) ? std::string("YES") : std::string("NO");
    props["NPUW_FALLBACK_EXEC"] = std::string("NO");
    props["NPUW_FUNCALL_ASYNC"] = std::get<0>(GetParam()) ? std::string("YES") : std::string("NO");
    props["NPUW_UNFOLD_IREQS"] = std::get<1>(GetParam()) ? std::string("YES") : std::string("NO");

    auto sink_model = reference_model->clone();
    auto sink_compiled = std::make_shared<ov::npuw::CompiledModel>(sink_model, plugin, props);
    size_t sink_hfa_calls = 0;
    for (const auto& desc : sink_compiled->m_compiled_submodels) {
        if (!desc.replaced_by) {
            continue;
        }
        const auto& sink_body = sink_compiled->m_compiled_submodels[*desc.replaced_by];
        const auto* sink_hfa = ov::npuw::attn::get_compiled_hfa(sink_body.pipeline.context);
        if (sink_hfa && sink_hfa->_sdpa_attention_info._sdpa_indices.attention_sink &&
            *sink_hfa->_sdpa_attention_info._sdpa_indices.attention_sink >= desc.param_base) {
            ++sink_hfa_calls;
        }
    }
    ASSERT_GE(sink_hfa_calls, 2u);

    ov::TensorVector inputs;
    for (const auto& input : reference_model->inputs()) {
        ov::Tensor tensor(input.get_element_type(), input.get_shape());
        std::memset(tensor.data(), 0, tensor.get_byte_size());
        if (input.get_names().count("position_ids")) {
            std::iota(tensor.data<int64_t>(), tensor.data<int64_t>() + tensor.get_size(), int64_t{0});
        }
        inputs.push_back(tensor);
    }
    ov::TensorVector expected;
    for (const auto& output : reference_model->outputs()) {
        expected.emplace_back(output.get_element_type(), output.get_shape());
    }
    ASSERT_TRUE(reference_model->evaluate(expected, inputs));

    auto sink_request = sink_compiled->create_infer_request();
    for (const auto& input : sink_compiled->inputs()) {
        const auto name = input.get_any_name();
        const auto reference_inputs = reference_model->inputs();
        const auto match = std::find_if(reference_inputs.begin(), reference_inputs.end(), [&](const auto& candidate) {
            return candidate.get_names().count(name) != 0;
        });
        ASSERT_NE(match, reference_inputs.end());
        const auto input_idx = static_cast<size_t>(std::distance(reference_inputs.begin(), match));
        sink_request->set_tensor(input, ov::get_tensor_impl(inputs[input_idx]));
    }
    for (size_t iteration = 0; iteration < 2; ++iteration) {
        evaluation->hfa_initial_max.clear();
        ASSERT_NO_THROW(sink_request->infer());
        ASSERT_GE(evaluation->hfa_initial_max.size(), 2u);
        EXPECT_FLOAT_EQ(evaluation->hfa_initial_max[0], -2.0f);
        EXPECT_FLOAT_EQ(evaluation->hfa_initial_max[1], 2.0f);
        for (size_t output_idx = 0; output_idx < expected.size(); ++output_idx) {
            const auto actual = sink_request->get_tensor(sink_compiled->outputs()[output_idx]);
            ASSERT_EQ(actual->get_element_type(), ov::element::f32);
            ASSERT_EQ(actual->get_shape(), expected[output_idx].get_shape());
            for (size_t element_idx = 0; element_idx < expected[output_idx].get_size(); ++element_idx) {
                EXPECT_NEAR(actual->data<const float>()[element_idx],
                            expected[output_idx].data<const float>()[element_idx],
                            1e-3f);
            }
        }
    }

    for (auto& desc : sink_compiled->m_compiled_submodels) {
        if (!desc.compiled_model && !desc.replaced_by) {
            auto placeholder = std::make_shared<ov::Model>(
                ov::OutputVector{ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {0.0f})},
                ov::ParameterVector{});
            desc.compiled_model = ov::SoPtr<ov::ICompiledModel>{
                std::make_shared<FakeSubCompiledModel>(placeholder, plugin, true, evaluation)};
        }
    }
    std::stringstream cache(std::ios::in | std::ios::out | std::ios::binary);
    ASSERT_NO_THROW(sink_compiled->export_model(cache));
    auto imported = ov::npuw::CompiledModel::import_model(cache, plugin, props);
    ASSERT_NE(imported, nullptr);
    auto imported_request = imported->create_infer_request();
    for (const auto& input : imported->inputs()) {
        const auto name = input.get_any_name();
        const auto reference_inputs = reference_model->inputs();
        const auto match = std::find_if(reference_inputs.begin(), reference_inputs.end(), [&](const auto& candidate) {
            return candidate.get_names().count(name) != 0;
        });
        ASSERT_NE(match, reference_inputs.end());
        const auto input_idx = static_cast<size_t>(std::distance(reference_inputs.begin(), match));
        imported_request->set_tensor(input, ov::get_tensor_impl(inputs[input_idx]));
    }
    evaluation->hfa_initial_max.clear();
    ASSERT_NO_THROW(imported_request->infer());
    ASSERT_GE(evaluation->hfa_initial_max.size(), 2u);
    EXPECT_FLOAT_EQ(evaluation->hfa_initial_max[0], -2.0f);
    EXPECT_FLOAT_EQ(evaluation->hfa_initial_max[1], 2.0f);
    for (size_t output_idx = 0; output_idx < expected.size(); ++output_idx) {
        const auto actual = imported_request->get_tensor(imported->outputs()[output_idx]);
        ASSERT_EQ(actual->get_element_type(), ov::element::f32);
        ASSERT_EQ(actual->get_shape(), expected[output_idx].get_shape());
        for (size_t element_idx = 0; element_idx < expected[output_idx].get_size(); ++element_idx) {
            EXPECT_NEAR(actual->data<const float>()[element_idx],
                        expected[output_idx].data<const float>()[element_idx],
                        1e-3f);
        }
    }
}

INSTANTIATE_TEST_SUITE_P(ClosureModes,
                         HfaClosureInferTest,
                         ::testing::Combine(::testing::Bool(), ::testing::Bool(), ::testing::Bool()));

TEST_F(SubgraphBehaviorInferTest, DynAttnPrologueRejectsOutOfRangeMaskIdx) {
    auto model = ov::test::npuw::build_dynamic_attention_llm_model();

    auto plugin = std::make_shared<TestPlugin>();
    auto core = make_core(plugin);
    plugin->set_core(core);

    auto compiled = std::make_shared<ov::npuw::CompiledModel>(model, plugin, base_props());

    bool corrupted = false;
    for (auto& desc : compiled->m_compiled_submodels) {
        if (auto* dynamic = ov::npuw::attn::get_compiled_dynamic(desc.pipeline.context)) {
            dynamic->mask_idx = std::numeric_limits<std::size_t>::max();
            corrupted = true;
        }
    }
    ASSERT_TRUE(corrupted) << "No compiled submodel carried a Dynamic attention state to corrupt";

    auto request = compiled->create_infer_request();
    ASSERT_NE(request, nullptr);
    for (const auto& input : compiled->inputs()) {
        ov::Tensor tensor(input.get_element_type(), input.get_shape());
        std::memset(tensor.data(), 0, tensor.get_byte_size());
        request->set_tensor(input, ov::get_tensor_impl(tensor));
    }
    OV_EXPECT_THROW_HAS_SUBSTRING(request->infer(), ov::Exception, "mask_idx");
}

TEST_F(SubgraphBehaviorInferTest, DynAttnPrologueRejectsMaskIdxInClosureGap) {
    auto model = ov::test::npuw::build_dynamic_attention_llm_model();

    auto plugin = std::make_shared<TestPlugin>();
    auto core = make_core(plugin);
    plugin->set_core(core);

    auto compiled = std::make_shared<ov::npuw::CompiledModel>(model, plugin, base_props());
    // The constructor finalizes the weights bank on a background thread that walks the compiled
    // submodels and their closures. The test below rewrites both (closure vectors, compiled_model),
    // so wait for that thread first - otherwise a closure reallocation races with it and may crash.
    if (compiled->m_eval_future.valid()) {
        compiled->m_eval_future.wait();
    }

    ov::npuw::compiled::Attention* dynamic = nullptr;
    std::size_t body_idx = 0;
    for (std::size_t idx = 0; idx < compiled->m_compiled_submodels.size(); ++idx) {
        auto& desc = compiled->m_compiled_submodels[idx];
        if (desc.compiled_model) {
            if (auto* found = ov::npuw::attn::get_compiled_dynamic(desc.pipeline.context)) {
                dynamic = found;
                body_idx = idx;
                break;
            }
        }
    }
    ASSERT_NE(dynamic, nullptr) << "No compiled submodel carried a Dynamic attention state";

    auto& body = compiled->m_compiled_submodels[body_idx];
    const auto param_base = body.param_base;
    auto extended_model = body.compiled_model->get_runtime_model()->clone();
    ov::test::npuw::ModelBuilder mb;
    auto extra_param = mb.parameter(ov::element::f32, ov::PartialShape{1}, "__closure_gap_probe__");
    extended_model->add_parameters({extra_param});
    body.compiled_model = ov::SoPtr<ov::ICompiledModel>{std::make_shared<FakeSubCompiledModel>(extended_model, plugin)};

    ov::Tensor fake_closure_tensor(ov::element::f32, ov::Shape{1});
    for (auto& desc : compiled->m_compiled_submodels) {
        if (ov::npuw::attn::get_compiled_dynamic(desc.pipeline.context) == dynamic) {
            auto& closure = desc.closure.get();
            closure.closure.push_back(fake_closure_tensor);
            closure.closure_uid.push_back(-1);
            closure.is_remote.push_back(false);
            // closure and lazy_closure must stay the same size (see CompiledModelDesc). Forgetting
            // this is a latent race: finalize_weights_bank() validates that invariant on a background
            // thread (std::async in finalize_weights_bank()), so whether a mismatch here is caught
            // depends on scheduling - it was missed on this machine but surfaced on CI as an unrelated
            // "Malformed ORC blob" failure instead of the mask_idx assertion this test targets.
            desc.lazy_closure.emplace_back();
        }
    }

    // Valid mask_idx must stay within [0, param_base); param_base itself is out of range and
    // should trigger the assertion.
    dynamic->mask_idx = param_base;

    auto request = compiled->create_infer_request();
    ASSERT_NE(request, nullptr);
    for (const auto& input : compiled->inputs()) {
        ov::Tensor tensor(input.get_element_type(), input.get_shape());
        std::memset(tensor.data(), 0, tensor.get_byte_size());
        request->set_tensor(input, ov::get_tensor_impl(tensor));
    }
    OV_EXPECT_THROW_HAS_SUBSTRING(request->infer(), ov::Exception, "mask_idx");
}

// Regression test for "Cannot find tensor for port" on the first inference of an LLM imported
// from CACHE_DIR with chunked prefill (PYRAMID prefill attention). The pyramid variants are
// separate compiled models with their own infer requests; every port bound on a variant request
// must come from that variant's compiled model, not from the main (last) one.
TEST_F(SubgraphBehaviorInferTest, PyramidBehaviorBindsOnlyActiveVariantPorts) {
    auto model = ov::test::npuw::build_dynamic_attention_llm_model();
    // Same transformations as the chunked LLM prefill pipeline: decompose SDPA so the PYRAMID
    // pattern can match, and output the new chunk KV only.
    ov::npuw::util::OptimizeValueTensors(true).run_on_model(model);
    ov::npuw::RedirectNewKvToOutput().run_on_model(model);

    auto plugin = std::make_shared<TestPlugin>();
    auto core = make_core(plugin, /*own_ports_only=*/true);
    plugin->set_core(core);

    auto props = base_props();
    props["NPUW_ATTN"] = std::string("PYRAMID");
    props["NPUW_UNFOLD_IREQS"] = std::string("YES");
    // No Failsafe wrappers - they are not created for imported blobs either.
    props["NPUW_FALLBACK_EXEC"] = std::string("NO");
    auto compiled = std::make_shared<ov::npuw::CompiledModel>(model, plugin, props);

    std::size_t num_pyramid_models = 0u;
    for (const auto& desc : compiled->m_compiled_submodels) {
        if (const auto* pyramid = ov::npuw::attn::get_compiled_pyramid(desc.pipeline.context)) {
            num_pyramid_models = std::max(num_pyramid_models, pyramid->_compiled_models.size());
        }
    }
    ASSERT_GT(num_pyramid_models, 1u) << "The test model must produce more than one pyramid attention variant";

    auto request = compiled->create_infer_request();
    ASSERT_NE(request, nullptr);
    for (const auto& input : compiled->inputs()) {
        ov::Tensor tensor(input.get_element_type(), input.get_shape());
        std::memset(tensor.data(), 0, tensor.get_byte_size());
        if (input.get_names().count("position_ids")) {
            // A first chunk without history selects the smallest (non-main) pyramid variant
            std::iota(tensor.data<int64_t>(), tensor.data<int64_t>() + tensor.get_size(), int64_t{0});
        }
        request->set_tensor(input, ov::get_tensor_impl(tensor));
    }
    EXPECT_NO_THROW(request->infer());
}

// The history size reaches the base infer request only through the npuw_history_size variable
// state, which a caller holding nothing but the public request can find via query_state().
// Dynamic attention uses it to pick the pyramid variant for a prefill chunk, so driving that
// state from the outside must change which variant executes.
TEST_F(SubgraphBehaviorInferTest, PyramidSelectionFollowsHistorySizeStateSetThroughRequest) {
    auto model = ov::test::npuw::build_dynamic_attention_llm_model();
    ov::npuw::util::OptimizeValueTensors(true).run_on_model(model);
    ov::npuw::RedirectNewKvToOutput().run_on_model(model);

    auto evaluation = std::make_shared<EvaluationLog>();
    auto plugin = std::make_shared<TestPlugin>();
    auto core = make_core(plugin, /*own_ports_only=*/true, evaluation);
    plugin->set_core(core);

    auto props = base_props();
    props["NPUW_ATTN"] = std::string("PYRAMID");
    props["NPUW_FALLBACK_EXEC"] = std::string("NO");
    auto compiled = std::make_shared<ov::npuw::CompiledModel>(model, plugin, props);

    const ov::npuw::compiled::PyramidAttention* pyramid = nullptr;
    for (const auto& desc : compiled->m_compiled_submodels) {
        if (const auto* candidate = ov::npuw::attn::get_compiled_pyramid(desc.pipeline.context)) {
            pyramid = candidate;
            break;
        }
    }
    ASSERT_NE(pyramid, nullptr);
    ASSERT_GT(pyramid->_compiled_models.size(), 1u) << "Need more than one pyramid variant to tell them apart";
    const ov::ICompiledModel* smallest = pyramid->_compiled_models.front()._ptr.get();
    const ov::ICompiledModel* largest = pyramid->_compiled_models.back()._ptr.get();
    ASSERT_NE(smallest, largest);

    // Exactly what an external framework sees: the request's states, nothing else.
    auto request = compiled->create_infer_request();
    ASSERT_NE(request, nullptr);
    const auto find_history_state = [&]() {
        for (const auto& state : request->query_state()) {
            if (state->get_name() == ov::npuw::HistorySizeState::name) {
                return state;
            }
        }
        ADD_FAILURE() << ov::npuw::HistorySizeState::name << " is not exposed by the request";
        return ov::SoPtr<ov::IVariableState>{};
    };
    const auto set_history = [&](int64_t history) {
        ov::Tensor tensor(ov::element::i64, ov::Shape{1});
        tensor.data<int64_t>()[0] = history;
        find_history_state()->set_state(ov::get_tensor_impl(tensor));
    };

    for (const auto& input : compiled->inputs()) {
        ov::Tensor tensor(input.get_element_type(), input.get_shape());
        std::memset(tensor.data(), 0, tensor.get_byte_size());
        if (input.get_names().count("position_ids")) {
            std::iota(tensor.data<int64_t>(), tensor.data<int64_t>() + tensor.get_size(), int64_t{0});
        }
        request->set_tensor(input, ov::get_tensor_impl(tensor));
    }

    const auto executed = [&](const ov::ICompiledModel* variant) {
        std::lock_guard<std::mutex> lock(evaluation->mutex);
        const auto it = evaluation->executions.find(variant);
        return it != evaluation->executions.end() && !it->second.empty();
    };
    const auto run = [&]() {
        {
            std::lock_guard<std::mutex> lock(evaluation->mutex);
            evaluation->executions.clear();  // Drop warmups and the previous run.
        }
        ASSERT_NO_THROW(request->infer());
    };

    EXPECT_EQ(find_history_state()->get_state()->data<int64_t>()[0], -1) << "No history until a caller provides it";
    run();
    EXPECT_TRUE(executed(smallest)) << "An unset history behaves as an empty one";
    EXPECT_FALSE(executed(largest));

    set_history(0);
    run();
    EXPECT_TRUE(executed(smallest)) << "A first chunk without history runs the smallest variant";
    EXPECT_FALSE(executed(largest));

    // Enough history to need the largest context.
    const auto history = static_cast<int64_t>(pyramid->_context_lengths.back());
    set_history(history);
    EXPECT_EQ(find_history_state()->get_state()->data<int64_t>()[0], history);
    run();
    EXPECT_TRUE(executed(largest)) << "History set through the request state must reach attention selection";
    EXPECT_FALSE(executed(smallest));

    // Resetting the request's states marks history unset, which behaves as an empty history.
    for (const auto& state : request->query_state()) {
        state->reset();
    }
    EXPECT_EQ(find_history_state()->get_state()->data<int64_t>()[0], -1);
    run();
    EXPECT_TRUE(executed(smallest));
    EXPECT_FALSE(executed(largest));
}

TEST_F(SubgraphBehaviorInferTest, HostGatherRejectsSrcIdxUnderflowingParamBase) {
    auto plugin = std::make_shared<TestPlugin>();
    auto core = make_core(plugin);
    plugin->set_core(core);

    auto model = build_static_llm_model();
    auto compiled = std::make_shared<ov::npuw::CompiledModel>(model, plugin, base_props());

    bool mutated = false;
    for (auto& desc : compiled->m_compiled_submodels) {
        if (desc.compiled_model && desc.compiled_model->inputs().size() >= 2) {
            desc.host_gather.dst_idx = 0;
            desc.host_gather.idx_idx = 1;
            desc.host_gather.src_idx = 0;
            desc.param_base = 4;
            desc.closure.get().closure.resize(4);
            desc.closure.get().closure_uid.resize(4, -1);
            desc.closure.get().is_remote.resize(4, false);
            mutated = true;
            break;
        }
    }
    ASSERT_TRUE(mutated) << "No compiled submodel with >=2 inputs was available to inject host_gather into";

    auto request = compiled->create_infer_request();
    ASSERT_NE(request, nullptr);
    OV_EXPECT_THROW_HAS_SUBSTRING(request->infer(), ov::Exception, "host_gather.src_idx >= param_base_idx");
}

TEST_F(SubgraphBehaviorInferTest, HostGatherRejectsSrcIdxBeyondClosure) {
    auto plugin = std::make_shared<TestPlugin>();
    auto core = make_core(plugin);
    plugin->set_core(core);

    auto model = build_static_llm_model();
    auto compiled = std::make_shared<ov::npuw::CompiledModel>(model, plugin, base_props());

    bool mutated = false;
    for (auto& desc : compiled->m_compiled_submodels) {
        if (desc.compiled_model && desc.compiled_model->inputs().size() >= 2) {
            constexpr std::size_t closure_size = 4;
            desc.host_gather.dst_idx = 0;
            desc.host_gather.idx_idx = 1;
            desc.host_gather.src_idx = static_cast<int64_t>(closure_size);
            desc.param_base = 0;
            desc.closure.get().closure.resize(closure_size);
            desc.closure.get().closure_uid.resize(closure_size, -1);
            desc.closure.get().is_remote.resize(closure_size, false);
            mutated = true;
            break;
        }
    }
    ASSERT_TRUE(mutated) << "No compiled submodel with >=2 inputs was available to inject host_gather into";

    auto request = compiled->create_infer_request();
    ASSERT_NE(request, nullptr);
    OV_EXPECT_THROW_HAS_SUBSTRING(request->infer(), ov::Exception, "closure.size()");
}

TEST_F(SubgraphBehaviorInferTest, QuantUnpackGatherRejectsNonI64LookupTensor) {
    auto plugin = std::make_shared<TestPlugin>();
    auto core = make_core(plugin);
    plugin->set_core(core);

    auto model = build_static_llm_model();
    auto compiled = std::make_shared<ov::npuw::CompiledModel>(model, plugin, base_props());

    bool mutated = false;
    for (auto& desc : compiled->m_compiled_submodels) {
        if (!desc.compiled_model) {
            continue;
        }
        const auto& inputs = desc.compiled_model->inputs();
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            if (inputs[i].get_element_type() != ov::element::i64) {
                desc.quant_unpack_gather.dst_idx = 0;
                desc.quant_unpack_gather.src_w_idx = 0;
                desc.quant_unpack_gather.src_z_idx = -1;
                desc.quant_unpack_gather.src_s_idx = -1;
                desc.quant_unpack_gather.idx_idx = static_cast<int64_t>(i);
                mutated = true;
                break;
            }
        }
        if (mutated) {
            break;
        }
    }
    ASSERT_TRUE(mutated) << "No compiled submodel with a non-i64 input was available to inject "
                            "quant_unpack_gather.idx_idx into";

    OV_EXPECT_THROW_HAS_SUBSTRING(compiled->create_infer_request(), ov::Exception, "ids_shape[0] == 1");
}

bool append_malformed_lookup_input(std::shared_ptr<ov::npuw::CompiledModel>& compiled,
                                   const std::shared_ptr<TestPlugin>& plugin,
                                   const ov::element::Type& type,
                                   const ov::Shape& shape) {
    for (auto& desc : compiled->m_compiled_submodels) {
        if (!desc.compiled_model) {
            continue;
        }
        auto submodel_clone = desc.compiled_model->get_runtime_model()->clone();
        auto malformed_lookup = std::make_shared<ov::op::v0::Parameter>(type, shape);
        auto malformed_result = std::make_shared<ov::op::v0::Result>(malformed_lookup);
        submodel_clone->add_parameters({malformed_lookup});
        submodel_clone->add_results({malformed_result});
        const auto new_idx = submodel_clone->inputs().size() - 1;

        desc.compiled_model =
            ov::SoPtr<ov::ICompiledModel>{std::make_shared<FakeSubCompiledModel>(submodel_clone, plugin)};
        desc.quant_unpack_gather.dst_idx = 0;
        desc.quant_unpack_gather.src_w_idx = 0;
        desc.quant_unpack_gather.src_z_idx = -1;
        desc.quant_unpack_gather.src_s_idx = -1;
        desc.quant_unpack_gather.idx_idx = static_cast<int64_t>(new_idx);
        return true;
    }
    return false;
}

bool append_valid_lookup_and_weight_input(std::shared_ptr<ov::npuw::CompiledModel>& compiled,
                                          const std::shared_ptr<TestPlugin>& plugin,
                                          const ov::Shape& weight_shape) {
    for (auto& desc : compiled->m_compiled_submodels) {
        if (!desc.compiled_model) {
            continue;
        }
        auto submodel_clone = desc.compiled_model->get_runtime_model()->clone();
        auto lookup = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{1, kSeqLen});
        auto weight = std::make_shared<ov::op::v0::Parameter>(ov::element::u8, weight_shape);
        submodel_clone->add_parameters({lookup, weight});
        submodel_clone->add_results(
            {std::make_shared<ov::op::v0::Result>(lookup), std::make_shared<ov::op::v0::Result>(weight)});
        const auto new_idx = submodel_clone->inputs().size() - 2;

        desc.compiled_model =
            ov::SoPtr<ov::ICompiledModel>{std::make_shared<FakeSubCompiledModel>(submodel_clone, plugin)};
        desc.quant_unpack_gather.dst_idx = 0;
        desc.quant_unpack_gather.idx_idx = static_cast<int64_t>(new_idx);
        desc.quant_unpack_gather.src_w_idx = static_cast<int64_t>(new_idx + 1);
        desc.quant_unpack_gather.src_z_idx = -1;
        desc.quant_unpack_gather.src_s_idx = -1;
        return true;
    }
    return false;
}

TEST_F(SubgraphBehaviorInferTest, QuantUnpackGatherRejectsInvalidSourceRankWithValidLookup) {
    for (const auto& weight_shape : {ov::Shape{8}, ov::Shape{1, 2, 3, 4}}) {
        auto plugin = std::make_shared<TestPlugin>();
        auto core = make_core(plugin);
        plugin->set_core(core);

        auto model = build_static_llm_model();
        auto compiled = std::make_shared<ov::npuw::CompiledModel>(model, plugin, base_props());

        ASSERT_TRUE(append_valid_lookup_and_weight_input(compiled, plugin, weight_shape))
            << "No compiled submodel was available to append lookup and weight inputs to";

        OV_EXPECT_THROW_HAS_SUBSTRING(compiled->create_infer_request(),
                                      ov::Exception,
                                      "shape.size() == 2 || shape.size() == 3");
    }
}

TEST_F(SubgraphBehaviorInferTest, QuantUnpackGatherRejectsRankBelowTwoLookupTensor) {
    auto plugin = std::make_shared<TestPlugin>();
    auto core = make_core(plugin);
    plugin->set_core(core);

    auto model = build_static_llm_model();
    auto compiled = std::make_shared<ov::npuw::CompiledModel>(model, plugin, base_props());

    ASSERT_TRUE(append_malformed_lookup_input(compiled, plugin, ov::element::i64, ov::Shape{kSeqLen}))
        << "No compiled submodel was available to append a malformed lookup input to";

    OV_EXPECT_THROW_HAS_SUBSTRING(compiled->create_infer_request(), ov::Exception, "ids_shape.size() == 2");
}

TEST_F(SubgraphBehaviorInferTest, QuantUnpackGatherRejectsBatchOtherThanOneLookupTensor) {
    auto plugin = std::make_shared<TestPlugin>();
    auto core = make_core(plugin);
    plugin->set_core(core);

    auto model = build_static_llm_model();
    auto compiled = std::make_shared<ov::npuw::CompiledModel>(model, plugin, base_props());

    ASSERT_TRUE(append_malformed_lookup_input(compiled, plugin, ov::element::i64, ov::Shape{2, kSeqLen}))
        << "No compiled submodel was available to append a malformed lookup input to";

    OV_EXPECT_THROW_HAS_SUBSTRING(compiled->create_infer_request(), ov::Exception, "ids_shape[0] == 1");
}

}  // namespace
