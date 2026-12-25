// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/frontend/onnx/graph_iterator.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <onnx/onnx_pb.h>

#include <cctype>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "../frontend/src/core/graph_iterator_proto.hpp"
#include "common_test_utils/common_utils.hpp"
#include "common_test_utils/file_utils.hpp"
#include "common_test_utils/graph_comparator.hpp"
#include "common_test_utils/test_assertions.hpp"
#include "common_test_utils/test_case.hpp"
#include "graph_iterator_c_client.h"
#include "openvino/frontend/manager.hpp"
#include "openvino/frontend/onnx/decoder.hpp"
#include "openvino/frontend/onnx/graph_iterator.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/depth_to_space.hpp"
#include "openvino/util/file_util.hpp"
#include "onnx_utils.hpp"

namespace {

using ov::frontend::onnx::GraphIterator;

constexpr int32_t onnx_float = ONNX_NAMESPACE::TensorProto_DataType_FLOAT;
constexpr int32_t onnx_bool = ONNX_NAMESPACE::TensorProto_DataType_BOOL;
constexpr int32_t onnx_int64 = ONNX_NAMESPACE::TensorProto_DataType_INT64;
constexpr int32_t onnx_string = ONNX_NAMESPACE::TensorProto_DataType_STRING;

/// Keeps arbitrary objects alive at stable addresses for the C structs that point into them.
class Storage {
public:
    template <class T>
    T* keep(T value) {
        auto object = std::make_shared<T>(std::move(value));
        T* ptr = object.get();
        m_objects.push_back(std::move(object));
        return ptr;
    }

    const char* str(std::string value) {
        return keep(std::move(value))->c_str();
    }

    ov_onnx_gi_string_t bytes(std::string value) {
        const auto* stored = keep(std::move(value));
        return {stored->data(), stored->size()};
    }

    template <class T>
    const T* array(std::vector<T> values) {
        return keep(std::move(values))->data();
    }

private:
    std::vector<std::shared_ptr<void>> m_objects;
};

ov::frontend::FrontEnd::Ptr onnx_frontend() {
    static ov::frontend::FrontEndManager manager;
    return manager.load_by_framework("onnx");
}

// ============================================================================
// TestGraph: an in-memory C client built from C structs
// ============================================================================

struct CallCounters {
    int released = 0;
    int acquired_nodes = 0;
    int released_nodes = 0;
};

class TestGraph {
public:
    explicit TestGraph(std::shared_ptr<CallCounters> counters = std::make_shared<CallCounters>())
        : m_counters(std::move(counters)) {}

    const std::shared_ptr<CallCounters>& counters() const {
        return m_counters;
    }

    Storage& storage() {
        return m_storage;
    }

    ov_onnx_gi_tensor_t tensor(const std::string& name, int32_t element_type, std::vector<int64_t> dims) {
        ov_onnx_gi_tensor_t result{};
        result.name = m_storage.str(name);
        result.element_type = element_type;
        result.rank = static_cast<int64_t>(dims.size());
        result.dims = m_storage.array(std::move(dims));
        return result;
    }

    template <class T>
    ov_onnx_gi_tensor_t raw_tensor(const std::string& name,
                                   int32_t element_type,
                                   std::vector<int64_t> dims,
                                   const std::vector<T>& values) {
        auto result = tensor(name, element_type, std::move(dims));
        std::vector<uint8_t> bytes(values.size() * sizeof(T));
        if (!bytes.empty()) {
            std::memcpy(bytes.data(), values.data(), bytes.size());
        }
        const auto size = bytes.size();
        result.data_kind = OV_ONNX_GI_DATA_RAW;
        result.data.raw.data = m_storage.array(std::move(bytes));
        result.data.raw.size = size;
        return result;
    }

    void add_input(const ov_onnx_gi_tensor_t& tensor) {
        m_inputs.push_back(tensor);
    }

    void add_output(const ov_onnx_gi_tensor_t& tensor) {
        m_outputs.push_back(tensor);
    }

    void add_node(const std::string& op_type,
                  std::vector<ov_onnx_gi_tensor_t> inputs,
                  std::vector<ov_onnx_gi_tensor_t> outputs,
                  std::vector<ov_onnx_gi_attribute_t> attributes = {},
                  int64_t opset_version = 13,
                  const std::string& domain = "") {
        ov_onnx_gi_node_t node{};
        node.op_type = m_storage.str(op_type);
        node.name = m_storage.str(op_type + "_" + std::to_string(m_nodes.size()));
        node.domain = m_storage.str(domain);
        node.opset_version = opset_version;
        node.input_count = inputs.size();
        node.inputs = m_storage.array(std::move(inputs));
        node.output_count = outputs.size();
        node.outputs = m_storage.array(std::move(outputs));
        node.attribute_count = attributes.size();
        node.attributes = m_storage.array(std::move(attributes));
        m_nodes.push_back(node);
    }

    /// A nested graph for a GRAPH attribute; owned by this graph, never released by the frontend.
    ov_onnx_gi_attribute_t graph_attribute(const std::string& name, std::unique_ptr<TestGraph> graph) {
        ov_onnx_gi_attribute_t result{};
        result.name = m_storage.str(name);
        result.type = OV_ONNX_GI_ATTR_GRAPH;
        result.value.graph = m_storage.keep(graph->handle());
        m_subgraphs.push_back(std::move(graph));
        return result;
    }

    ov_onnx_graph_iterator_t handle() {
        return {OV_ONNX_GRAPH_ITERATOR_VERSION, sizeof(ov_onnx_graph_iterator_t), this, &api()};
    }

    static const ov_onnx_graph_iterator_api_t& api();

    std::string model_dir;
    std::map<std::string, int64_t> opsets{{"", 13}};
    std::vector<ov_onnx_gi_metadata_entry_t> metadata;
    std::optional<size_t> fail_acquire_at;

private:
    std::shared_ptr<CallCounters> m_counters;
    Storage m_storage;
    std::vector<ov_onnx_gi_tensor_t> m_inputs;
    std::vector<ov_onnx_gi_tensor_t> m_outputs;
    std::vector<ov_onnx_gi_node_t> m_nodes;
    std::vector<std::unique_ptr<TestGraph>> m_subgraphs;
    std::string m_last_error;
};

TestGraph& self(void* ctx) {
    return *static_cast<TestGraph*>(ctx);
}

const ov_onnx_graph_iterator_api_t& TestGraph::api() {
    static const ov_onnx_graph_iterator_api_t table = [] {
        ov_onnx_graph_iterator_api_t t{};
        t.version = OV_ONNX_GRAPH_ITERATOR_VERSION;
        t.struct_size = sizeof(ov_onnx_graph_iterator_api_t);
        t.release = [](void* ctx) {
            ++self(ctx).m_counters->released;
            delete static_cast<TestGraph*>(ctx);
        };
        t.get_last_error = [](void* ctx) -> const char* {
            return self(ctx).m_last_error.c_str();
        };
        t.get_model_dir = [](void* ctx) -> const char* {
            return self(ctx).model_dir.c_str();
        };
        t.get_opset_version = [](void* ctx, const char* domain) -> int64_t {
            const auto it = self(ctx).opsets.find(domain != nullptr ? domain : "");
            return it != self(ctx).opsets.end() ? it->second : -1;
        };
        t.get_metadata = [](void* ctx, const ov_onnx_gi_metadata_entry_t** entries, size_t* count) -> int32_t {
            *entries = self(ctx).metadata.data();
            *count = self(ctx).metadata.size();
            return OV_ONNX_GI_OK;
        };
        t.get_input_count = [](void* ctx) -> size_t {
            return self(ctx).m_inputs.size();
        };
        t.get_input = [](void* ctx, size_t index, const ov_onnx_gi_tensor_t** tensor) -> int32_t {
            if (index >= self(ctx).m_inputs.size()) {
                return OV_ONNX_GI_OUT_OF_RANGE;
            }
            *tensor = &self(ctx).m_inputs[index];
            return OV_ONNX_GI_OK;
        };
        t.get_output_count = [](void* ctx) -> size_t {
            return self(ctx).m_outputs.size();
        };
        t.get_output = [](void* ctx, size_t index, const ov_onnx_gi_tensor_t** tensor) -> int32_t {
            if (index >= self(ctx).m_outputs.size()) {
                return OV_ONNX_GI_OUT_OF_RANGE;
            }
            *tensor = &self(ctx).m_outputs[index];
            return OV_ONNX_GI_OK;
        };
        t.get_node_count = [](void* ctx) -> size_t {
            return self(ctx).m_nodes.size();
        };
        t.acquire_node = [](void* ctx, size_t index, const ov_onnx_gi_node_t** node) -> int32_t {
            auto& graph = self(ctx);
            if (graph.fail_acquire_at == index) {
                graph.m_last_error = "injected acquire_node failure";
                return OV_ONNX_GI_FAIL;
            }
            if (index >= graph.m_nodes.size()) {
                return OV_ONNX_GI_OUT_OF_RANGE;
            }
            ++graph.m_counters->acquired_nodes;
            *node = &graph.m_nodes[index];
            return OV_ONNX_GI_OK;
        };
        t.release_node = [](void* ctx, const ov_onnx_gi_node_t*) {
            ++self(ctx).m_counters->released_nodes;
        };
        return t;
    }();
    return table;
}

/// Passes the graph to FrontEnd::load(), which takes ownership of it, and converts it.
std::shared_ptr<ov::Model> load_and_convert(std::unique_ptr<TestGraph> graph) {
    const auto frontend = onnx_frontend();
    const ov_onnx_graph_iterator_t handle = graph->handle();
    static_cast<void>(graph.release());
    const auto input_model = frontend->load(&handle);
    return frontend->convert(input_model);
}

ov_onnx_gi_attribute_t int_attribute(Storage& storage, const std::string& name, int64_t value) {
    ov_onnx_gi_attribute_t result{};
    result.name = storage.str(name);
    result.type = OV_ONNX_GI_ATTR_INT;
    result.value.i = value;
    return result;
}

ov_onnx_gi_attribute_t float_attribute(Storage& storage, const std::string& name, float value) {
    ov_onnx_gi_attribute_t result{};
    result.name = storage.str(name);
    result.type = OV_ONNX_GI_ATTR_FLOAT;
    result.value.f = value;
    return result;
}

ov_onnx_gi_attribute_t ints_attribute(Storage& storage, const std::string& name, std::vector<int64_t> values) {
    ov_onnx_gi_attribute_t result{};
    result.name = storage.str(name);
    result.type = OV_ONNX_GI_ATTR_INTS;
    result.value.ints.count = values.size();
    result.value.ints.data = storage.array(std::move(values));
    return result;
}

ov_onnx_gi_attribute_t floats_attribute(Storage& storage, const std::string& name, std::vector<float> values) {
    ov_onnx_gi_attribute_t result{};
    result.name = storage.str(name);
    result.type = OV_ONNX_GI_ATTR_FLOATS;
    result.value.floats.count = values.size();
    result.value.floats.data = storage.array(std::move(values));
    return result;
}

ov_onnx_gi_attribute_t string_attribute(Storage& storage, const std::string& name, const std::string& value) {
    ov_onnx_gi_attribute_t result{};
    result.name = storage.str(name);
    result.type = OV_ONNX_GI_ATTR_STRING;
    result.value.s = storage.bytes(value);
    return result;
}

/// Y = Add(A, B) with A a graph input and B a constant initializer given as `b`.
std::unique_ptr<TestGraph> make_add_graph(const std::function<ov_onnx_gi_tensor_t(TestGraph&)>& make_b) {
    auto graph = std::make_unique<TestGraph>();
    const auto a = graph->tensor("A", onnx_float, {2});
    const auto y = graph->tensor("Y", onnx_float, {2});
    graph->add_input(a);
    graph->add_output(y);
    graph->add_node("Add", {a, make_b(*graph)}, {y});
    return graph;
}

std::unique_ptr<TestGraph> make_add_graph() {
    return make_add_graph([](TestGraph& graph) {
        return graph.raw_tensor<float>("B", onnx_float, {2}, {1.f, 2.f});
    });
}

}  // namespace

// ============================================================================
// Conversion through the C interface
// ============================================================================

TEST(FrontEndGraphIteratorCTest, converts_graph_with_raw_initializer) {
    auto graph = make_add_graph();
    const auto counters = graph->counters();
    {
        const auto frontend = onnx_frontend();
        const ov_onnx_graph_iterator_t handle = graph->handle();
        ASSERT_TRUE(frontend->supported(&handle));
        static_cast<void>(graph.release());
        auto input_model = frontend->load(&handle);
        ASSERT_NE(input_model, nullptr);
        auto model = frontend->convert(input_model);
        ASSERT_NE(model, nullptr);

        ov::test::TestCase test_case(model);
        test_case.add_input<float>({10.f, 20.f});
        test_case.add_expected_output<float>(ov::Shape{2}, {11.f, 22.f});
        test_case.run();
    }
    EXPECT_EQ(counters->released, 1);
    EXPECT_GT(counters->acquired_nodes, 0);
    EXPECT_EQ(counters->acquired_nodes, counters->released_nodes);
}

TEST(FrontEndGraphIteratorCTest, converts_graph_from_client_written_in_c) {
    int released = 0;
    ov_onnx_graph_iterator_t handle{};
    ASSERT_EQ(c_client_create_identity_graph(&released, &handle), OV_ONNX_GI_OK);
    {
        const auto frontend = onnx_frontend();
        const auto model = frontend->convert(frontend->load(static_cast<const ov_onnx_graph_iterator_t*>(&handle)));
        ov::test::TestCase test_case(model);
        test_case.add_input<float>({1.f, 2.f});
        test_case.add_expected_output<float>(ov::Shape{2}, {1.f, 2.f});
        test_case.run();
    }
    EXPECT_EQ(released, 1);
}

TEST(FrontEndGraphIteratorCTest, converts_empty_raw_initializer_without_data_pointer) {
    auto graph = std::make_unique<TestGraph>();
    const auto a = graph->tensor("A", onnx_float, {2});
    auto empty = graph->tensor("Empty", onnx_float, {0});
    empty.data_kind = OV_ONNX_GI_DATA_RAW;
    const auto y = graph->tensor("Y", onnx_float, {2});
    graph->add_input(a);
    graph->add_output(y);
    // Concat with an empty initializer keeps A unchanged.
    graph->add_node("Concat", {a, empty}, {y}, {int_attribute(graph->storage(), "axis", 0)});

    const auto model = load_and_convert(std::move(graph));
    ov::test::TestCase test_case(model);
    test_case.add_input<float>({3.f, 4.f});
    test_case.add_expected_output<float>(ov::Shape{2}, {3.f, 4.f});
    test_case.run();
}

TEST(FrontEndGraphIteratorCTest, accepts_ai_onnx_as_default_domain) {
    auto graph = std::make_unique<TestGraph>();
    const auto x = graph->tensor("X", onnx_float, {2});
    const auto y = graph->tensor("Y", onnx_float, {2});
    graph->add_input(x);
    graph->add_output(y);
    graph->add_node("Relu", {x}, {y}, {}, 13, "ai.onnx");

    const auto model = load_and_convert(std::move(graph));
    ov::test::TestCase test_case(model);
    test_case.add_input<float>({-1.f, 2.f});
    test_case.add_expected_output<float>(ov::Shape{2}, {0.f, 2.f});
    test_case.run();
}

TEST(FrontEndGraphIteratorCTest, reports_dynamic_rank_and_dimensions) {
    auto graph = std::make_unique<TestGraph>();
    auto a = graph->tensor("A", onnx_float, {});
    a.rank = -1;
    const auto b = graph->tensor("B", onnx_float, {-1, 3});
    auto y = graph->tensor("Y", onnx_float, {});
    y.rank = -1;
    graph->add_input(a);
    graph->add_input(b);
    graph->add_output(y);
    graph->add_node("Add", {a, b}, {y});

    const auto model = load_and_convert(std::move(graph));
    ASSERT_EQ(model->inputs().size(), 2);
    EXPECT_TRUE(model->input(0).get_partial_shape().rank().is_dynamic());
    EXPECT_EQ(model->input(1).get_partial_shape(), ov::PartialShape({ov::Dimension::dynamic(), 3}));
    EXPECT_EQ(model->input(1).get_element_type(), ov::element::f32);
}

TEST(FrontEndGraphIteratorCTest, reads_external_data_relative_to_model_dir) {
    const auto dir = std::filesystem::temp_directory_path() /
                     ("ov_onnx_gi_c_" + std::string(::testing::UnitTest::GetInstance()->current_test_info()->name()));
    std::filesystem::create_directories(dir);
    {
        const std::vector<float> file_values{-1.f, -1.f, 5.f, 7.f};
        std::ofstream file(dir / "weights.bin", std::ios::binary);
        file.write(reinterpret_cast<const char*>(file_values.data()), file_values.size() * sizeof(float));
    }

    auto graph = make_add_graph([](TestGraph& g) {
        auto b = g.tensor("B", onnx_float, {2});
        b.data_kind = OV_ONNX_GI_DATA_EXTERNAL;
        b.data.external.location = "weights.bin";
        b.data.external.offset = 2 * sizeof(float);
        b.data.external.size = 2 * sizeof(float);
        return b;
    });
    graph->model_dir = ov::util::path_to_string(dir);

    {
        const auto model = load_and_convert(std::move(graph));
        ov::test::TestCase test_case(model);
        test_case.add_input<float>({1.f, 1.f});
        test_case.add_expected_output<float>(ov::Shape{2}, {6.f, 8.f});
        test_case.run();
    }
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}

TEST(FrontEndGraphIteratorCTest, converts_string_tensor_data) {
    auto graph = std::make_unique<TestGraph>();
    auto s = graph->tensor("S", onnx_string, {2});
    s.data_kind = OV_ONNX_GI_DATA_STRINGS;
    s.data.strings.count = 2;
    s.data.strings.data = graph->storage().array(
        std::vector<ov_onnx_gi_string_t>{graph->storage().bytes("ab"), graph->storage().bytes(std::string("c\0d", 3))});
    const auto y = graph->tensor("Y", onnx_string, {2});
    graph->add_output(y);
    graph->add_node("Identity", {s}, {y});

    const auto model = load_and_convert(std::move(graph));
    std::shared_ptr<ov::op::v0::Constant> constant;
    for (const auto& op : model->get_ordered_ops()) {
        if (auto c = ov::as_type_ptr<ov::op::v0::Constant>(op); c && c->get_element_type() == ov::element::string) {
            constant = c;
        }
    }
    ASSERT_NE(constant, nullptr);
    EXPECT_THAT(constant->get_value_strings(), ::testing::ElementsAre("ab", std::string("c\0d", 3)));
}

TEST(FrontEndGraphIteratorCTest, passes_metadata_to_model_rt_info) {
    auto graph = make_add_graph();
    graph->metadata = {{"producer_name", "c_client"}, {"custom_key", "custom_value"}};

    const auto model = load_and_convert(std::move(graph));
    EXPECT_EQ(model->get_rt_info<std::string>("framework", "producer_name"), "c_client");
    EXPECT_EQ(model->get_rt_info<std::string>("framework", "custom_key"), "custom_value");
}

TEST(FrontEndGraphIteratorCTest, converts_float_attribute) {
    auto graph = std::make_unique<TestGraph>();
    const auto x = graph->tensor("X", onnx_float, {2});
    const auto y = graph->tensor("Y", onnx_float, {2});
    graph->add_input(x);
    graph->add_output(y);
    graph->add_node("LeakyRelu", {x}, {y}, {float_attribute(graph->storage(), "alpha", 0.5f)});

    const auto model = load_and_convert(std::move(graph));
    ov::test::TestCase test_case(model);
    test_case.add_input<float>({-2.f, 3.f});
    test_case.add_expected_output<float>(ov::Shape{2}, {-1.f, 3.f});
    test_case.run();
}

TEST(FrontEndGraphIteratorCTest, converts_ints_attribute) {
    auto graph = std::make_unique<TestGraph>();
    const auto x = graph->tensor("X", onnx_float, {2, 3});
    const auto y = graph->tensor("Y", onnx_float, {3, 2});
    graph->add_input(x);
    graph->add_output(y);
    graph->add_node("Transpose", {x}, {y}, {ints_attribute(graph->storage(), "perm", {1, 0})});

    const auto model = load_and_convert(std::move(graph));
    ov::test::TestCase test_case(model);
    test_case.add_input<float>({1.f, 2.f, 3.f, 4.f, 5.f, 6.f});
    test_case.add_expected_output<float>(ov::Shape{3, 2}, {1.f, 4.f, 2.f, 5.f, 3.f, 6.f});
    test_case.run();
}

TEST(FrontEndGraphIteratorCTest, converts_int_and_string_attributes) {
    auto graph = std::make_unique<TestGraph>();
    const auto x = graph->tensor("X", onnx_float, {1, 4, 1, 1});
    const auto y = graph->tensor("Y", onnx_float, {1, 1, 2, 2});
    graph->add_input(x);
    graph->add_output(y);
    graph->add_node("DepthToSpace",
                    {x},
                    {y},
                    {int_attribute(graph->storage(), "blocksize", 2), string_attribute(graph->storage(), "mode", "CRD")});

    const auto model = load_and_convert(std::move(graph));
    std::shared_ptr<ov::op::v0::DepthToSpace> depth_to_space;
    for (const auto& op : model->get_ordered_ops()) {
        if (auto d = ov::as_type_ptr<ov::op::v0::DepthToSpace>(op)) {
            depth_to_space = d;
        }
    }
    ASSERT_NE(depth_to_space, nullptr);
    EXPECT_EQ(depth_to_space->get_block_size(), 2u);
    EXPECT_EQ(depth_to_space->get_mode(), ov::op::v0::DepthToSpace::DepthToSpaceMode::DEPTH_FIRST);
}

TEST(FrontEndGraphIteratorCTest, converts_floats_attribute) {
    auto graph = std::make_unique<TestGraph>();
    const auto y = graph->tensor("Y", onnx_float, {3});
    graph->add_output(y);
    graph->add_node("Constant", {}, {y}, {floats_attribute(graph->storage(), "value_floats", {1.f, 2.f, 3.f})});

    const auto model = load_and_convert(std::move(graph));
    ov::test::TestCase test_case(model);
    test_case.add_expected_output<float>(ov::Shape{3}, {1.f, 2.f, 3.f});
    test_case.run();
}

TEST(FrontEndGraphIteratorCTest, converts_tensor_attribute) {
    auto graph = std::make_unique<TestGraph>();
    const auto y = graph->tensor("Y", onnx_float, {2, 2});
    const auto* value = graph->storage().keep(graph->raw_tensor<float>("value", onnx_float, {2, 2}, {1.f, 2.f, 3.f, 4.f}));
    ov_onnx_gi_attribute_t attribute{};
    attribute.name = "value";
    attribute.type = OV_ONNX_GI_ATTR_TENSOR;
    attribute.value.tensor = value;
    graph->add_output(y);
    graph->add_node("Constant", {}, {y}, {attribute});

    const auto model = load_and_convert(std::move(graph));
    ov::test::TestCase test_case(model);
    test_case.add_expected_output<float>(ov::Shape{2, 2}, {1.f, 2.f, 3.f, 4.f});
    test_case.run();
}

TEST(FrontEndGraphIteratorCTest, converts_sparse_tensor_attribute) {
    auto graph = std::make_unique<TestGraph>();
    const auto y = graph->tensor("Y", onnx_float, {4});
    ov_onnx_gi_sparse_tensor_t sparse{};
    sparse.values = graph->raw_tensor<float>("values", onnx_float, {2}, {5.f, 6.f});
    sparse.indices = graph->raw_tensor<int64_t>("indices", onnx_int64, {2}, {1, 3});
    sparse.rank = 1;
    sparse.dims = graph->storage().array(std::vector<int64_t>{4});
    ov_onnx_gi_attribute_t attribute{};
    attribute.name = "sparse_value";
    attribute.type = OV_ONNX_GI_ATTR_SPARSE_TENSOR;
    attribute.value.sparse_tensor = graph->storage().keep(sparse);
    graph->add_output(y);
    graph->add_node("Constant", {}, {y}, {attribute});

    const auto model = load_and_convert(std::move(graph));
    ov::test::TestCase test_case(model);
    test_case.add_expected_output<float>(ov::Shape{4}, {0.f, 5.f, 0.f, 6.f});
    test_case.run();
}

class FrontEndGraphIteratorCIfTest : public ::testing::TestWithParam<bool> {};

TEST_P(FrontEndGraphIteratorCIfTest, converts_graph_attributes) {
    auto graph = std::make_unique<TestGraph>();
    const auto cond = graph->tensor("cond", onnx_bool, {});
    const auto x = graph->tensor("X", onnx_float, {2});
    const auto y = graph->tensor("Y", onnx_float, {2});
    graph->add_input(cond);
    graph->add_input(x);
    graph->add_output(y);

    // Branches read the outer-scope tensor X.
    const auto make_branch = [&](const std::string& op_type, float operand) {
        auto branch = std::make_unique<TestGraph>(graph->counters());
        const auto out = branch->tensor(op_type + "_out", onnx_float, {2});
        branch->add_output(out);
        branch->add_node(op_type,
                         {x, branch->raw_tensor<float>(op_type + "_operand", onnx_float, {2}, {operand, operand})},
                         {out});
        return branch;
    };
    auto then_attr = graph->graph_attribute("then_branch", make_branch("Add", 1.f));
    auto else_attr = graph->graph_attribute("else_branch", make_branch("Mul", 2.f));
    graph->add_node("If", {cond}, {y}, {then_attr, else_attr});
    const auto counters = graph->counters();

    {
        const auto model = load_and_convert(std::move(graph));
        ov::test::TestCase test_case(model);
        test_case.add_input<bool>({GetParam()});
        test_case.add_input<float>({3.f, 4.f});
        test_case.add_expected_output<float>(ov::Shape{2}, GetParam() ? std::vector<float>{4.f, 5.f}
                                                                       : std::vector<float>{6.f, 8.f});
        test_case.run();
    }
    EXPECT_EQ(counters->released, 1);
    EXPECT_EQ(counters->acquired_nodes, counters->released_nodes);
}

INSTANTIATE_TEST_SUITE_P(FrontEndGraphIteratorCTest,
                         FrontEndGraphIteratorCIfTest,
                         ::testing::Bool(),
                         [](const ::testing::TestParamInfo<bool>& info) {
                             return info.param ? std::string("then_branch") : std::string("else_branch");
                         });

// In partial conversion an op without a translator keeps its decoder in the model. Inside an If body, that decoder
// has to keep the If node and the top-level context alive after the input model is gone.
TEST(FrontEndGraphIteratorCTest, nested_decoders_keep_enclosing_graphs_alive) {
    auto graph = std::make_unique<TestGraph>();
    const auto cond = graph->tensor("cond", onnx_bool, {});
    const auto x = graph->tensor("X", onnx_float, {2});
    const auto y = graph->tensor("Y", onnx_float, {2});
    graph->add_input(cond);
    graph->add_input(x);
    graph->add_output(y);

    auto then_branch = std::make_unique<TestGraph>(graph->counters());
    const auto then_out = then_branch->tensor("then_out", onnx_float, {2});
    then_branch->add_output(then_out);
    then_branch->add_node("OpWithoutTranslator", {x}, {then_out});
    auto else_branch = std::make_unique<TestGraph>(graph->counters());
    const auto else_out = else_branch->tensor("else_out", onnx_float, {2});
    else_branch->add_output(else_out);
    else_branch->add_node("Identity", {x}, {else_out});

    auto then_attr = graph->graph_attribute("then_branch", std::move(then_branch));
    auto else_attr = graph->graph_attribute("else_branch", std::move(else_branch));
    graph->add_node("If", {cond}, {y}, {then_attr, else_attr});
    const auto counters = graph->counters();

    std::shared_ptr<ov::Model> model;
    {
        const auto frontend = onnx_frontend();
        const ov_onnx_graph_iterator_t handle = graph->handle();
        static_cast<void>(graph.release());
        const auto input_model = frontend->load(&handle);
        model = frontend->convert_partially(input_model);
    }
    ASSERT_NE(model, nullptr);
    EXPECT_GT(counters->acquired_nodes, counters->released_nodes) << "No decoder outlived the input model";
    EXPECT_EQ(counters->released, 0) << "The top-level context was released while a nested decoder was alive";

    model.reset();
    EXPECT_EQ(counters->released, 1);
    EXPECT_EQ(counters->acquired_nodes, counters->released_nodes);
}

TEST(FrontEndGraphIteratorCTest, accepts_valid_source_provenance) {
    auto graph = make_add_graph([](TestGraph& g) {
        auto b = g.raw_tensor<float>("B", onnx_float, {2}, {1.f, 2.f});
        b.source_location = OV_ONNX_GI_SOURCE_EXTERNAL;
        b.source_external.location = "model.onnx.data";
        b.source_external.offset = 4096;
        b.source_external.size = 8;
        return b;
    });
    EXPECT_NO_THROW(load_and_convert(std::move(graph)));
}

// ============================================================================
// Validation and error propagation
// ============================================================================

TEST(FrontEndGraphIteratorCTest, rejects_null_handle) {
    const auto frontend = onnx_frontend();
    const ov_onnx_graph_iterator_t* handle = nullptr;
    EXPECT_FALSE(frontend->supported(handle));
    OV_EXPECT_THROW_HAS_SUBSTRING(frontend->load(handle), ov::Exception, "the handle is NULL");
}

TEST(FrontEndGraphIteratorCTest, rejects_unsupported_version_and_releases_context) {
    auto graph = make_add_graph();
    const auto counters = graph->counters();
    ov_onnx_graph_iterator_t handle = graph->handle();
    handle.version = OV_ONNX_GRAPH_ITERATOR_VERSION + 1;

    const auto frontend = onnx_frontend();
    EXPECT_FALSE(frontend->supported(&handle));
    EXPECT_EQ(counters->released, 0);
    static_cast<void>(graph.release());
    OV_EXPECT_THROW_HAS_SUBSTRING(frontend->load(&handle), ov::Exception, "is not supported");
    EXPECT_EQ(counters->released, 1);
}

TEST(FrontEndGraphIteratorCTest, rejects_incomplete_function_table_and_releases_context) {
    auto graph = make_add_graph();
    const auto counters = graph->counters();
    ov_onnx_graph_iterator_api_t table = TestGraph::api();
    table.get_input = nullptr;
    ov_onnx_graph_iterator_t handle = graph->handle();
    handle.api = &table;

    const auto frontend = onnx_frontend();
    EXPECT_FALSE(frontend->supported(&handle));
    static_cast<void>(graph.release());
    OV_EXPECT_THROW_HAS_SUBSTRING(frontend->load(&handle), ov::Exception, "NULL entry");
    EXPECT_EQ(counters->released, 1);
}

TEST(FrontEndGraphIteratorCTest, propagates_callback_error_message) {
    auto graph = make_add_graph();
    graph->fail_acquire_at = 0;
    const auto counters = graph->counters();

    OV_EXPECT_THROW_HAS_SUBSTRING(load_and_convert(std::move(graph)),
                                  ov::Exception,
                                  "injected acquire_node failure");
    EXPECT_EQ(counters->released, 1);
    EXPECT_EQ(counters->acquired_nodes, counters->released_nodes);
}

struct InvalidGraphCase {
    std::string name;
    std::function<void(TestGraph&, ov_onnx_gi_tensor_t&)> corrupt;
    std::string expected_message;
};

class FrontEndGraphIteratorCInvalidTest : public ::testing::TestWithParam<InvalidGraphCase> {};

TEST_P(FrontEndGraphIteratorCInvalidTest, rejects_invalid_tensor) {
    const auto& param = GetParam();
    auto graph = make_add_graph([&](TestGraph& g) {
        auto b = g.raw_tensor<float>("B", onnx_float, {2}, {1.f, 2.f});
        param.corrupt(g, b);
        return b;
    });
    const auto counters = graph->counters();

    OV_EXPECT_THROW_HAS_SUBSTRING(load_and_convert(std::move(graph)), ov::Exception, param.expected_message);
    EXPECT_EQ(counters->released, 1);
    EXPECT_EQ(counters->acquired_nodes, counters->released_nodes);
}

INSTANTIATE_TEST_SUITE_P(
    FrontEndGraphIteratorCTest,
    FrontEndGraphIteratorCInvalidTest,
    ::testing::Values(
        InvalidGraphCase{"unknown_data_kind",
                         [](TestGraph&, ov_onnx_gi_tensor_t& t) {
                             t.data_kind = 99;
                         },
                         "unknown data_kind"},
        InvalidGraphCase{"raw_data_without_pointer",
                         [](TestGraph&, ov_onnx_gi_tensor_t& t) {
                             t.data.raw.data = nullptr;
                         },
                         "no data pointer"},
        InvalidGraphCase{"strings_for_non_string_type",
                         [](TestGraph& g, ov_onnx_gi_tensor_t& t) {
                             t.data_kind = OV_ONNX_GI_DATA_STRINGS;
                             t.data.strings.count = 2;
                             t.data.strings.data = g.storage().array(
                                 std::vector<ov_onnx_gi_string_t>{g.storage().bytes("a"), g.storage().bytes("b")});
                         },
                         "has STRINGS data but element type"},
        InvalidGraphCase{"reserved_memory_location",
                         [](TestGraph&, ov_onnx_gi_tensor_t& t) {
                             t.data_kind = OV_ONNX_GI_DATA_EXTERNAL;
                             t.data.external.location = "*/_ORT_MEM_ADDR_/*";
                             t.data.external.offset = 0;
                             t.data.external.size = 8;
                         },
                         "reserved location"},
        InvalidGraphCase{"unknown_source_location",
                         [](TestGraph&, ov_onnx_gi_tensor_t& t) {
                             t.source_location = 7;
                         },
                         "unknown source_location"},
        InvalidGraphCase{"source_external_location_not_external",
                         [](TestGraph&, ov_onnx_gi_tensor_t& t) {
                             t.source_location = OV_ONNX_GI_SOURCE_INTERNAL;
                             t.source_external.location = "model.onnx.data";
                         },
                         "declares a source external data location"},
        InvalidGraphCase{"invalid_dimension",
                         [](TestGraph& g, ov_onnx_gi_tensor_t& t) {
                             t.dims = g.storage().array(std::vector<int64_t>{-2});
                             t.rank = 1;
                         },
                         "invalid dimension"},
        InvalidGraphCase{"unsupported_element_type",
                         [](TestGraph&, ov_onnx_gi_tensor_t& t) {
                             t.element_type = 1000;
                         },
                         "Unsupported data type"}),
    [](const ::testing::TestParamInfo<InvalidGraphCase>& info) {
        return info.param.name;
    });

TEST(FrontEndGraphIteratorCTest, rejects_duplicate_attributes) {
    auto graph = std::make_unique<TestGraph>();
    const auto x = graph->tensor("X", onnx_float, {2});
    const auto y = graph->tensor("Y", onnx_float, {2});
    graph->add_input(x);
    graph->add_output(y);
    graph->add_node("LeakyRelu",
                    {x},
                    {y},
                    {float_attribute(graph->storage(), "alpha", 0.5f), float_attribute(graph->storage(), "alpha", 0.1f)});

    OV_EXPECT_THROW_HAS_SUBSTRING(load_and_convert(std::move(graph)), ov::Exception, "duplicate attribute 'alpha'");
}

// ============================================================================
// Equivalence with the C++ interface on real models
// ============================================================================

namespace {

int32_t to_onnx_element_type(const ov::element::Type& type) {
    using namespace ONNX_NAMESPACE;
    static const std::map<ov::element::Type_t, int32_t> types{
        {ov::element::Type_t::dynamic, TensorProto_DataType_UNDEFINED},
        {ov::element::Type_t::f32, TensorProto_DataType_FLOAT},
        {ov::element::Type_t::u8, TensorProto_DataType_UINT8},
        {ov::element::Type_t::i8, TensorProto_DataType_INT8},
        {ov::element::Type_t::u16, TensorProto_DataType_UINT16},
        {ov::element::Type_t::i16, TensorProto_DataType_INT16},
        {ov::element::Type_t::i32, TensorProto_DataType_INT32},
        {ov::element::Type_t::i64, TensorProto_DataType_INT64},
        {ov::element::Type_t::string, TensorProto_DataType_STRING},
        {ov::element::Type_t::boolean, TensorProto_DataType_BOOL},
        {ov::element::Type_t::f16, TensorProto_DataType_FLOAT16},
        {ov::element::Type_t::f64, TensorProto_DataType_DOUBLE},
        {ov::element::Type_t::u32, TensorProto_DataType_UINT32},
        {ov::element::Type_t::u64, TensorProto_DataType_UINT64},
        {ov::element::Type_t::bf16, TensorProto_DataType_BFLOAT16},
        {ov::element::Type_t::f8e4m3, TensorProto_DataType_FLOAT8E4M3FN},
        {ov::element::Type_t::f8e5m2, TensorProto_DataType_FLOAT8E5M2},
        {ov::element::Type_t::u4, TensorProto_DataType_UINT4},
        {ov::element::Type_t::i4, TensorProto_DataType_INT4},
    };
    const auto it = types.find(type);
    OPENVINO_ASSERT(it != types.end(), "No ONNX element type for ", type);
    return it->second;
}

/// Re-encodes typed (non-raw) TensorProto data from the protobuf iterator as raw bytes.
std::vector<uint8_t> to_raw_bytes(const ov::frontend::onnx::TensorMetaInfo& info) {
    const auto count = info.m_tensor_data_size;
    const auto& type = info.m_element_type;
    const auto copy_as = [&](auto source_tag, auto target_tag) {
        using Source = decltype(source_tag);
        using Target = decltype(target_tag);
        const auto* source = reinterpret_cast<const Source*>(info.m_tensor_data);
        std::vector<uint8_t> bytes(count * sizeof(Target));
        for (size_t i = 0; i < count; ++i) {
            const auto value = static_cast<Target>(source[i]);
            std::memcpy(bytes.data() + i * sizeof(Target), &value, sizeof(Target));
        }
        return bytes;
    };
    if (type == ov::element::f32) {
        return copy_as(float{}, float{});
    } else if (type == ov::element::f64) {
        return copy_as(double{}, double{});
    } else if (type == ov::element::i64) {
        return copy_as(int64_t{}, int64_t{});
    } else if (type == ov::element::u64) {
        return copy_as(uint64_t{}, uint64_t{});
    } else if (type == ov::element::u32) {
        return copy_as(uint64_t{}, uint32_t{});
    } else if (type == ov::element::i32) {
        return copy_as(int32_t{}, int32_t{});
    } else if (type == ov::element::i16) {
        return copy_as(int32_t{}, int16_t{});
    } else if (type == ov::element::u16 || type == ov::element::f16 || type == ov::element::bf16) {
        return copy_as(int32_t{}, uint16_t{});
    } else if (type == ov::element::i8) {
        return copy_as(int32_t{}, int8_t{});
    } else if (type == ov::element::u8 || type == ov::element::boolean) {
        return copy_as(int32_t{}, uint8_t{});
    }
    OPENVINO_THROW("Typed tensor data of type ", type, " is not supported by the test bridge");
}

/// Fills a C tensor from a TensorMetaInfo; storage keeps the converted name, dims and data alive.
ov_onnx_gi_tensor_t to_c_tensor(const ov::frontend::onnx::TensorMetaInfo& info, Storage& storage) {
    ov_onnx_gi_tensor_t tensor{};
    tensor.name = storage.str(info.m_tensor_name != nullptr ? *info.m_tensor_name : std::string{});
    tensor.element_type = to_onnx_element_type(info.m_element_type);
    if (info.m_partial_shape.rank().is_dynamic()) {
        tensor.rank = -1;
    } else {
        std::vector<int64_t> dims;
        for (const auto& dim : info.m_partial_shape) {
            dims.push_back(dim.is_static() ? dim.get_length() : -1);
        }
        tensor.rank = static_cast<int64_t>(dims.size());
        tensor.dims = storage.array(std::move(dims));
    }

    if (info.m_external_location != nullptr) {
        tensor.data_kind = OV_ONNX_GI_DATA_EXTERNAL;
        tensor.data.external.location = storage.str(*info.m_external_location);
        tensor.data.external.offset = reinterpret_cast<uintptr_t>(info.m_tensor_data);
        tensor.data.external.size = info.m_tensor_data_size;
    } else if (!info.m_tensor_data_any.empty() && info.m_tensor_data_any.is<std::vector<std::string>>()) {
        std::vector<ov_onnx_gi_string_t> strings;
        for (const auto& str : info.m_tensor_data_any.as<std::vector<std::string>>()) {
            strings.push_back(storage.bytes(str));
        }
        tensor.data_kind = OV_ONNX_GI_DATA_STRINGS;
        tensor.data.strings.count = strings.size();
        tensor.data.strings.data = storage.array(std::move(strings));
    } else if (info.m_tensor_data != nullptr) {
        tensor.data_kind = OV_ONNX_GI_DATA_RAW;
        if (info.m_is_raw) {
            tensor.data.raw.data = info.m_tensor_data;
            tensor.data.raw.size = info.m_tensor_data_size;
        } else {
            auto bytes = to_raw_bytes(info);
            tensor.data.raw.size = bytes.size();
            tensor.data.raw.data = storage.array(std::move(bytes));
        }
    }
    return tensor;
}

/// Serves a C++ GraphIterator (the protobuf iterator) through the C interface, so that real models can be converted
/// through both interfaces and compared.
class ProtoBridge {
public:
    explicit ProtoBridge(GraphIterator::Ptr iterator) : m_iterator(std::move(iterator)) {
        // The C++ interface orders inputs/outputs by index, which may have gaps; the C interface is positional.
        std::multimap<int64_t, ov_onnx_gi_tensor_t> inputs;
        std::multimap<int64_t, ov_onnx_gi_tensor_t> outputs;
        m_iterator->reset();
        for (; !m_iterator->is_end(); m_iterator->next()) {
            auto decoder = m_iterator->get_decoder();
            if (auto tensor = std::dynamic_pointer_cast<ov::frontend::onnx::DecoderBaseTensor>(decoder)) {
                if (tensor->get_input_idx() >= 0) {
                    inputs.emplace(tensor->get_input_idx(), to_c_tensor(tensor->get_tensor_info(), m_storage));
                    m_storage.keep(tensor);
                } else if (tensor->get_output_idx() >= 0) {
                    outputs.emplace(tensor->get_output_idx(), to_c_tensor(tensor->get_tensor_info(), m_storage));
                    m_storage.keep(tensor);
                }
            } else {
                auto operation = std::dynamic_pointer_cast<ov::frontend::onnx::DecoderBaseOperation>(decoder);
                OPENVINO_ASSERT(operation != nullptr, "Unexpected decoder type");
                m_operations.push_back(std::move(operation));
            }
        }
        for (const auto& [index, tensor] : inputs) {
            m_inputs.push_back(tensor);
        }
        for (const auto& [index, tensor] : outputs) {
            m_outputs.push_back(tensor);
        }
        m_model_dir = ov::util::path_to_string(m_iterator->get_model_dir());
        for (const auto& [key, value] : m_iterator->get_metadata()) {
            m_metadata.push_back({m_storage.str(key), m_storage.str(value)});
        }
    }

    ov_onnx_graph_iterator_t handle() {
        return {OV_ONNX_GRAPH_ITERATOR_VERSION, sizeof(ov_onnx_graph_iterator_t), this, &api()};
    }

private:
    struct Node {
        Storage storage;
        ov_onnx_gi_node_t view{};
    };

    std::unique_ptr<Node> make_node(const ov::frontend::onnx::DecoderBaseOperation& op) {
        auto node = std::make_unique<Node>();
        auto& storage = node->storage;
        std::vector<ov_onnx_gi_tensor_t> inputs;
        for (size_t i = 0; i < op.get_input_size(); ++i) {
            inputs.push_back(to_c_tensor(op.get_input_tensor_info(i), storage));
        }
        std::vector<ov_onnx_gi_tensor_t> outputs;
        for (size_t i = 0; i < op.get_output_size(); ++i) {
            outputs.push_back(to_c_tensor(op.get_output_tensor_info(i), storage));
        }

        const void* node_def = nullptr;
        op.experimental_get_internal_structures(&node_def);
        OPENVINO_ASSERT(node_def != nullptr, "The protobuf decoder exposes no NodeProto");
        std::vector<ov_onnx_gi_attribute_t> attributes;
        for (const auto& proto_attr : static_cast<const ONNX_NAMESPACE::NodeProto*>(node_def)->attribute()) {
            attributes.push_back(to_c_attribute(proto_attr.name(), op.get_attribute(proto_attr.name()), storage));
        }

        node->view.op_type = storage.str(op.get_op_type());
        node->view.name = storage.str(op.get_name());
        node->view.domain = storage.str(op.get_domain());
        node->view.opset_version = static_cast<int64_t>(op.get_op_set());
        node->view.input_count = inputs.size();
        node->view.inputs = storage.array(std::move(inputs));
        node->view.output_count = outputs.size();
        node->view.outputs = storage.array(std::move(outputs));
        node->view.attribute_count = attributes.size();
        node->view.attributes = storage.array(std::move(attributes));
        return node;
    }

    static const ov_onnx_gi_tensor_t* to_c_tensor_ptr(const ov::frontend::onnx::DecoderBase::Ptr& decoder,
                                                      Storage& storage) {
        auto tensor = std::dynamic_pointer_cast<ov::frontend::onnx::DecoderBaseTensor>(decoder);
        OPENVINO_ASSERT(tensor != nullptr, "Expected a tensor decoder");
        storage.keep(tensor);
        return storage.keep(to_c_tensor(tensor->get_tensor_info(), storage));
    }

    static ov_onnx_gi_attribute_t to_c_attribute(const std::string& name, const ov::Any& value, Storage& storage) {
        ov_onnx_gi_attribute_t attr{};
        attr.name = storage.str(name);
        if (value.is<float>()) {
            attr.type = OV_ONNX_GI_ATTR_FLOAT;
            attr.value.f = value.as<float>();
        } else if (value.is<int64_t>()) {
            attr.type = OV_ONNX_GI_ATTR_INT;
            attr.value.i = value.as<int64_t>();
        } else if (value.is<std::string>()) {
            attr.type = OV_ONNX_GI_ATTR_STRING;
            attr.value.s = storage.bytes(value.as<std::string>());
        } else if (value.is<std::vector<float>>()) {
            auto floats = value.as<std::vector<float>>();
            attr.type = OV_ONNX_GI_ATTR_FLOATS;
            attr.value.floats.count = floats.size();
            attr.value.floats.data = storage.array(std::move(floats));
        } else if (value.is<std::vector<int64_t>>()) {
            auto ints = value.as<std::vector<int64_t>>();
            attr.type = OV_ONNX_GI_ATTR_INTS;
            attr.value.ints.count = ints.size();
            attr.value.ints.data = storage.array(std::move(ints));
        } else if (value.is<std::vector<std::string>>()) {
            std::vector<ov_onnx_gi_string_t> strings;
            for (const auto& str : value.as<std::vector<std::string>>()) {
                strings.push_back(storage.bytes(str));
            }
            attr.type = OV_ONNX_GI_ATTR_STRINGS;
            attr.value.strings.count = strings.size();
            attr.value.strings.data = storage.array(std::move(strings));
        } else if (value.is<ov::frontend::onnx::DecoderBase::Ptr>()) {
            attr.type = OV_ONNX_GI_ATTR_TENSOR;
            attr.value.tensor = to_c_tensor_ptr(value.as<ov::frontend::onnx::DecoderBase::Ptr>(), storage);
        } else if (value.is<ov::frontend::onnx::SparseTensorInfo>()) {
            const auto& info = value.as<ov::frontend::onnx::SparseTensorInfo>();
            ov_onnx_gi_sparse_tensor_t sparse{};
            sparse.values = *to_c_tensor_ptr(info.m_values, storage);
            sparse.indices = *to_c_tensor_ptr(info.m_indices, storage);
            std::vector<int64_t> dims;
            for (const auto& dim : info.m_partial_shape) {
                dims.push_back(dim.get_length());
            }
            sparse.rank = static_cast<int64_t>(dims.size());
            sparse.dims = storage.array(std::move(dims));
            attr.type = OV_ONNX_GI_ATTR_SPARSE_TENSOR;
            attr.value.sparse_tensor = storage.keep(sparse);
        } else if (value.is<GraphIterator::Ptr>()) {
            auto* nested = storage.keep(std::make_shared<ProtoBridge>(value.as<GraphIterator::Ptr>()))->get();
            attr.type = OV_ONNX_GI_ATTR_GRAPH;
            attr.value.graph = storage.keep(nested->handle());
        } else {
            OPENVINO_THROW("Attribute '", name, "' has a type the test bridge does not support");
        }
        return attr;
    }

    static ProtoBridge& bridge(void* ctx) {
        return *static_cast<ProtoBridge*>(ctx);
    }

    static const ov_onnx_graph_iterator_api_t& api() {
        static const ov_onnx_graph_iterator_api_t table = [] {
            ov_onnx_graph_iterator_api_t t{};
            t.version = OV_ONNX_GRAPH_ITERATOR_VERSION;
            t.struct_size = sizeof(ov_onnx_graph_iterator_api_t);
            t.release = [](void* ctx) {
                delete static_cast<ProtoBridge*>(ctx);
            };
            t.get_last_error = [](void* ctx) -> const char* {
                return bridge(ctx).m_last_error.c_str();
            };
            t.get_model_dir = [](void* ctx) -> const char* {
                return bridge(ctx).m_model_dir.c_str();
            };
            t.get_opset_version = [](void* ctx, const char* domain) -> int64_t {
                return bridge(ctx).m_iterator->get_opset_version(domain);
            };
            t.get_metadata = [](void* ctx, const ov_onnx_gi_metadata_entry_t** entries, size_t* count) -> int32_t {
                *entries = bridge(ctx).m_metadata.data();
                *count = bridge(ctx).m_metadata.size();
                return OV_ONNX_GI_OK;
            };
            t.get_input_count = [](void* ctx) -> size_t {
                return bridge(ctx).m_inputs.size();
            };
            t.get_input = [](void* ctx, size_t index, const ov_onnx_gi_tensor_t** tensor) -> int32_t {
                *tensor = &bridge(ctx).m_inputs.at(index);
                return OV_ONNX_GI_OK;
            };
            t.get_output_count = [](void* ctx) -> size_t {
                return bridge(ctx).m_outputs.size();
            };
            t.get_output = [](void* ctx, size_t index, const ov_onnx_gi_tensor_t** tensor) -> int32_t {
                *tensor = &bridge(ctx).m_outputs.at(index);
                return OV_ONNX_GI_OK;
            };
            t.get_node_count = [](void* ctx) -> size_t {
                return bridge(ctx).m_operations.size();
            };
            t.acquire_node = [](void* ctx, size_t index, const ov_onnx_gi_node_t** node) -> int32_t {
                auto& self = bridge(ctx);
                try {
                    auto created = self.make_node(*self.m_operations.at(index));
                    *node = &created->view;
                    self.m_live_nodes.emplace(*node, std::move(created));
                    return OV_ONNX_GI_OK;
                } catch (const std::exception& e) {
                    self.m_last_error = e.what();
                    return OV_ONNX_GI_FAIL;
                }
            };
            t.release_node = [](void* ctx, const ov_onnx_gi_node_t* node) {
                bridge(ctx).m_live_nodes.erase(node);
            };
            return t;
        }();
        return table;
    }

    GraphIterator::Ptr m_iterator;
    Storage m_storage;
    std::vector<ov_onnx_gi_tensor_t> m_inputs;
    std::vector<ov_onnx_gi_tensor_t> m_outputs;
    std::vector<std::shared_ptr<ov::frontend::onnx::DecoderBaseOperation>> m_operations;
    std::unordered_map<const ov_onnx_gi_node_t*, std::unique_ptr<Node>> m_live_nodes;
    std::string m_model_dir;
    std::vector<ov_onnx_gi_metadata_entry_t> m_metadata;
    std::string m_last_error;
};

GraphIterator::Ptr make_proto_iterator(const std::filesystem::path& model_path) {
    auto iterator = std::make_shared<ov::frontend::onnx::GraphIteratorProto>(
        ov::frontend::onnx::GraphIteratorProtoMemoryManagementMode::Internal_MMAP);
    iterator->initialize(model_path);
    iterator->reset();
    return iterator;
}

}  // namespace

class FrontEndGraphIteratorCEquivalenceTest : public ::testing::TestWithParam<std::string> {};

TEST_P(FrontEndGraphIteratorCEquivalenceTest, matches_cpp_interface) {
    if (!ov::frontend::onnx::tests::is_graph_iterator_enabled()) {
        GTEST_SKIP() << "This test requires GraphIterator (ONNX_ITERATOR=1)";
    }
    const auto model_path =
        ov::util::path_join({ov::test::utils::getExecutableDirectory(), TEST_ONNX_MODELS_DIRNAME, GetParam()});
    const auto frontend = onnx_frontend();

    const auto reference = frontend->convert(frontend->load(make_proto_iterator(model_path)));

    auto bridge = std::make_unique<ProtoBridge>(make_proto_iterator(model_path));
    const ov_onnx_graph_iterator_t handle = bridge->handle();
    static_cast<void>(bridge.release());
    const auto converted = frontend->convert(frontend->load(&handle));

    ASSERT_NE(reference, nullptr);
    ASSERT_NE(converted, nullptr);
    const auto result = FunctionsComparator::no_default()
                            .enable(FunctionsComparator::NODES)
                            .enable(FunctionsComparator::PRECISIONS)
                            .enable(FunctionsComparator::CONST_VALUES)
                            .enable(FunctionsComparator::ATTRIBUTES)
                            .enable(FunctionsComparator::TENSOR_NAMES)
                            .compare(converted, reference);
    EXPECT_TRUE(result.valid) << result.message;
}

INSTANTIATE_TEST_SUITE_P(FrontEndGraphIteratorCTest,
                         FrontEndGraphIteratorCEquivalenceTest,
                         ::testing::Values("add_abc.onnx",
                                           "add_abc_initializers.onnx",
                                           "addmul_abc.onnx",
                                           "matmul.onnx",
                                           "gemm_abc.onnx",
                                           "conv2d_dilation_assym_pads_strides.onnx",
                                           "batchnorm_default.onnx",
                                           "softmax_axis_1.onnx",
                                           "split_equal_parts_default.onnx",
                                           "reshape_negative_dim.onnx",
                                           "uint16_raw_initializer.onnx",
                                           "bfloat16_raw_initializer.onnx",
                                           "external_data/external_data.onnx",
                                           "constant_sparse_tensor.onnx",
                                           "controlflow/loop_2d_add.onnx",
                                           "controlflow/if_branches_with_same_inputs.onnx",
                                           "controlflow/if_inside_loop.onnx"),
                         [](const ::testing::TestParamInfo<std::string>& info) {
                             std::string name = info.param;
                             for (auto& ch : name) {
                                 if (!std::isalnum(static_cast<unsigned char>(ch))) {
                                     ch = '_';
                                 }
                             }
                             return name;
                         });
