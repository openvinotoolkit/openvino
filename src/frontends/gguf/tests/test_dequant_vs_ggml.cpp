// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Dequantization correctness tests with REAL ggml as the oracle.
//
// The reference data was produced offline by linking real ggml from llama.cpp
// (captured from real ggml): ggml quantizes smooth, asymmetric synthetic
// data into real GGUF-format blocks (_qbytes) and dequantizes those exact bytes
// (_deq).  The committed .npy files mean the tests need no ggml / llama.cpp at
// build or run time.
//
// Here we feed the SAME bytes through the frontend's fill + make_weight_node dequant
// subgraph and require it to match ggml's to_float output.
//
// Tolerance: ggml stores K-quant scales as f16 and the dequant subgraph runs in f16,
// so allow ~3e-3 (matching llama.cpp's MAX_QUANTIZATION_TOTAL_ERROR-class thresholds).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_set>
#include <vector>

#include "common_test_utils/file_utils.hpp"
#include "common_test_utils/graph_comparator.hpp"
#include "gtest/gtest.h"
#include "op_test_utils.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info/weightless_caching_attributes.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/pass/constant_folding.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/pass/serialize.hpp"
#include "openvino/runtime/compilation_context.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/iplugin.hpp"
#include "openvino/runtime/properties.hpp"
#include "quant/gguf.hpp"
#include "quant/weights.hpp"

using namespace ov::frontend::gguf;
using ov_gguf_test::load_npy;

TEST(GGUFDequant, PackedWeightSizeUsesDiskBlocks) {
    EXPECT_EQ(gguf_packed_byte_size(GGUF_TYPE_Q4_K, {2, 256}), 288);
    EXPECT_EQ(gguf_packed_byte_size(GGUF_TYPE_Q8_1, {0, 32}), 0);
    EXPECT_THROW(gguf_packed_byte_size(GGUF_TYPE_Q4_K, {2, 128}), ov::Exception);
    EXPECT_THROW(gguf_packed_byte_size(GGUF_TYPE_Q4_K, {std::numeric_limits<size_t>::max(), 256}), ov::Exception);
    EXPECT_THROW(gguf_packed_byte_size(GGUF_TYPE_F32, {std::numeric_limits<size_t>::max()}), ov::Exception);
}

TEST(GGUFDequant, FileWeightUnpackRejectsTruncatedPayload) {
    const ov::Tensor bytes(ov::element::u8, {143});
    const ov::Shape shape{1, 256};
    const std::string name = "blk.0.ffn_down.weight";
    const GgufWeightView source{bytes, shape, GGUF_TYPE_Q4_K, name};
    auto destination = allocate_gguf_weight(source, shape);
    EXPECT_THROW(unpack_gguf_weight_into(source, destination), ov::Exception);
}

TEST(GGUFDequant, FileWeightRejectsInvalidPayload) {
    const auto bytes = ov::op::v0::Constant::create(ov::element::u8, {33}, {0});
    EXPECT_THROW((ov::op::internal::GGUFFileWeight(bytes, {1, 32}, GGUF_TYPE_Q8_0, "weight")), ov::Exception);
    const auto wrong_type = ov::op::v0::Constant::create(ov::element::i8, {34}, {0});
    EXPECT_THROW((ov::op::internal::GGUFFileWeight(wrong_type, {1, 32}, GGUF_TYPE_Q8_0, "weight")), ov::Exception);
}

TEST(GGUFDequant, ConversionPolicyDistinguishesWeightRoles) {
    const std::string projection = "blk.0.ffn_down.weight";
    const std::string embedding = "token_embd.weight";
    const std::string output = "output.weight";
    EXPECT_EQ(gguf_zero_point_type(projection, GGUF_TYPE_Q5_K, false), ov::element::u8);
    EXPECT_EQ(gguf_zero_point_type(projection, GGUF_TYPE_Q5_K, true), ov::element::f16);
    EXPECT_EQ(gguf_zero_point_type(embedding, GGUF_TYPE_Q5_K, false), ov::element::f16);
    EXPECT_EQ(gguf_zero_point_type(output, GGUF_TYPE_Q5_K, false), ov::element::f16);
    EXPECT_EQ(gguf_zero_point_type(output, GGUF_TYPE_Q2_0, true), ov::element::u8);
    EXPECT_TRUE(needs_q8_0_c_requant(projection, GGUF_TYPE_Q5_K));
    EXPECT_TRUE(needs_q8_0_c_requant(embedding, GGUF_TYPE_Q4_0));
    EXPECT_FALSE(needs_q8_0_c_requant(projection, GGUF_TYPE_Q4_0));
    EXPECT_FALSE(needs_q8_0_c_requant(output, GGUF_TYPE_Q8_1));
    EXPECT_TRUE(same_weight_conversion_policy(embedding, output));
    EXPECT_FALSE(same_weight_conversion_policy(projection, output));
}

TEST(GGUFDequant, ChannelwiseQ8ZeroRowRemainsZero) {
    const std::vector<float> row(32, 0.0f);
    std::vector<int8_t> weights(row.size(), 1);
    ov::float16 scale(1.0f);
    quantize_row_q8_0_c(row.data(), row.size(), weights.data(), scale);
    EXPECT_FLOAT_EQ(static_cast<float>(scale), 0.0f);
    EXPECT_EQ(weights, std::vector<int8_t>(row.size(), 0));
}

TEST(GGUFDequant, ChannelwiseQ8TinyRowsHaveFiniteQuantizedWeights) {
    for (const float maximum : {std::numeric_limits<float>::min(), std::numeric_limits<float>::denorm_min()}) {
        SCOPED_TRACE(maximum);
        const std::vector<float> row{maximum, -maximum, 0.0f};
        std::vector<int8_t> weights(row.size());
        ov::float16 scale;
        quantize_row_q8_0_c(row.data(), row.size(), weights.data(), scale);
        EXPECT_EQ(weights, (std::vector<int8_t>{127, -127, 0}));
        EXPECT_FLOAT_EQ(static_cast<float>(scale), 0.0f);
    }
}

namespace {

std::vector<float> eval_as_f32(const std::shared_ptr<ov::Node>& node) {
    auto result = std::make_shared<ov::op::v0::Result>(node);
    auto model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{});
    ov::pass::Manager pm;
    pm.register_pass<ov::pass::ConstantFolding>();
    pm.run_passes(model);
    auto folded =
        std::dynamic_pointer_cast<ov::op::v0::Constant>(model->get_results()[0]->get_input_node_shared_ptr(0));
    EXPECT_NE(folded, nullptr) << "dequant graph did not constant-fold to a single Constant";
    if (!folded)
        return {};
    const float* d = folded->get_data_ptr<float>();
    return std::vector<float>(d, d + ov::shape_size(folded->get_shape()));
}

TEST(GGUFDequant, FileWeightMaterializesSharedWeightOnClone) {
    std::vector<uint8_t> payload(34, 3);
    payload[0] = 0;
    payload[1] = 0x38;
    auto bytes = ov::op::v0::Constant::create(ov::element::u8, {payload.size()}, payload);
    auto weight = std::make_shared<ov::op::internal::GGUFFileWeight>(bytes,
                                                                     ov::Shape{1, 32},
                                                                     GGUF_TYPE_Q8_0,
                                                                     "blk.0.ffn_down.weight");
    weight->set_friendly_name("shared");
    weight->get_rt_info()["test_provenance"] = std::string("file_weight");
    ASSERT_EQ(weight->get_output_shape(0), (ov::Shape{1, 32}));
    ASSERT_EQ(weight->get_output_element_type(0), ov::element::f32);
    auto first = std::make_shared<ov::op::v0::Result>(weight);
    auto second = std::make_shared<ov::op::v0::Result>(weight);
    auto model = std::make_shared<ov::Model>(ov::ResultVector{first, second}, ov::ParameterVector{});
    auto clone = model->clone();

    ov::TensorVector evaluated{ov::Tensor(ov::element::f32, {1, 32}), ov::Tensor(ov::element::f32, {1, 32})};
    ASSERT_TRUE(model->evaluate(evaluated, {}));
    for (const auto& tensor : evaluated) {
        const auto* values = tensor.data<const float>();
        EXPECT_EQ(std::vector<float>(values, values + tensor.get_size()), std::vector<float>(32, 1.5f));
    }
    ov::pass::ConstantFolding().run_on_model(model);
    EXPECT_EQ(first->get_input_node_shared_ptr(0), weight);

    ov::pass::ConvertGGUFFileWeights pass(true);
    ASSERT_TRUE(pass.run_on_model(clone));
    EXPECT_FALSE(pass.run_on_model(clone));
    using Constant = ov::op::v0::Constant;
    using Convert = ov::op::v0::Convert;
    const auto codes = Constant::create(ov::element::i8, {1, 1, 32}, {3});
    const auto scale = Constant::create(ov::element::f16, {1, 1, 1}, {0.5f});
    const auto scaled =
        std::make_shared<ov::op::v1::Multiply>(std::make_shared<Convert>(codes, ov::element::f16), scale);
    const auto reshaped =
        std::make_shared<ov::op::v1::Reshape>(scaled, Constant::create(ov::element::i64, {2}, {1, 32}), false);
    const auto output = std::make_shared<Convert>(reshaped, ov::element::f32);
    const auto reference = std::make_shared<ov::Model>(ov::OutputVector{output, output}, ov::ParameterVector{});
    auto comparator = FunctionsComparator::with_default();
    comparator.enable(FunctionsComparator::ATTRIBUTES)
        .enable(FunctionsComparator::CONST_VALUES)
        .enable(FunctionsComparator::CONSUMERS_COUNT);
    const auto comparison = comparator.compare(clone, reference);
    ASSERT_TRUE(comparison.valid) << comparison.message;
    EXPECT_EQ(model->get_results()[0]->get_input_node_shared_ptr(0), weight);
    const auto converted = clone->get_results()[0]->get_input_node_shared_ptr(0);
    EXPECT_EQ(converted, clone->get_results()[1]->get_input_node_shared_ptr(0));
    EXPECT_EQ(converted->get_friendly_name(), "shared");
    EXPECT_FALSE(ov::is_type<ov::op::internal::GGUFFileWeight>(converted));
    ov::traverse_nodes(ov::NodeVector{converted}, [&](const std::shared_ptr<ov::Node>& created) {
        const auto& rt_info = created->get_rt_info();
        EXPECT_EQ(rt_info.count(DecodedGGUFConstant::get_type_info_static()) != 0,
                  ov::is_type<ov::op::v0::Constant>(created));
        const auto tag = rt_info.find("test_provenance");
        ASSERT_NE(tag, rt_info.end()) << created->get_type_name();
        EXPECT_EQ(tag->second.as<std::string>(), "file_weight");
    });
    EXPECT_EQ(bytes->get_rt_info().count(DecodedGGUFConstant::get_type_info_static()), 0);
    EXPECT_EQ(bytes->get_rt_info().count("test_provenance"), 0);
    EXPECT_EQ(eval_as_f32(converted), std::vector<float>(32, 1.5f));
}

TEST(GGUFDequant, FileWeightQueryMapsMaterializedNodesToOriginalNames) {
    std::vector<uint8_t> payload(34, 0);
    const auto scale = ov::float16(0.5f).to_bits();
    std::memcpy(payload.data(), &scale, sizeof(scale));
    auto bytes = ov::op::v0::Constant::create(ov::element::u8, {payload.size()}, payload);
    bytes->set_friendly_name("packed");
    auto weight = std::make_shared<ov::op::internal::GGUFFileWeight>(bytes, ov::Shape{1, 32}, GGUF_TYPE_Q8_0, "weight");
    weight->set_friendly_name("native_weight");
    auto result = std::make_shared<ov::op::v0::Result>(weight);
    result->set_friendly_name("result");
    auto model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{});

    const auto supported = ov::get_supported_nodes(
        model,
        [](std::shared_ptr<ov::Model>& transformed) {
            ov::pass::ConvertGGUFFileWeights().run_on_model(transformed);
        },
        [](const std::shared_ptr<ov::Node>&) {
            return true;
        });

    const std::unordered_set<std::string> original_names{"packed", "native_weight", "result"};
    EXPECT_EQ(supported, original_names);

    size_t rejected_internal_nodes = 0;
    const auto partially_supported = ov::get_supported_nodes(
        model,
        [](std::shared_ptr<ov::Model>& transformed) {
            ov::pass::ConvertGGUFFileWeights().run_on_model(transformed);
        },
        [&](const std::shared_ptr<ov::Node>& node) {
            if (node->get_friendly_name() != "native_weight" && ov::is_type<ov::op::v0::Convert>(node)) {
                ++rejected_internal_nodes;
                return false;
            }
            return true;
        });
    EXPECT_GT(rejected_internal_nodes, 0);
    EXPECT_EQ(partially_supported.count("native_weight"), 0);
}

TEST(GGUFDequant, FileWeightDoesNotReusePackedWeightlessOffset) {
    std::vector<uint8_t> payload(34, 0);
    auto bytes = ov::op::v0::Constant::create(ov::element::u8, {payload.size()}, payload);
    using Attribute = ov::WeightlessCacheAttribute;
    bytes->get_rt_info()[Attribute::get_type_info_static()] =
        Attribute(bytes->get_byte_size(), 123, bytes->get_element_type());
    auto weight = std::make_shared<ov::op::internal::GGUFFileWeight>(bytes, ov::Shape{1, 32}, GGUF_TYPE_Q8_0, "weight");
    auto result = std::make_shared<ov::op::v0::Result>(weight);
    auto model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{});

    ov::pass::ConvertGGUFFileWeights().run_on_model(model);

    size_t decoded_constants = 0;
    for (const auto& node : model->get_ordered_ops()) {
        if (ov::is_type<ov::op::v0::Constant>(node)) {
            ++decoded_constants;
            EXPECT_EQ(node->get_rt_info().count(Attribute::get_type_info_static()), 0);
        }
    }
    EXPECT_GT(decoded_constants, 0);
}

TEST(GGUFDequant, FileWeightZeroPointPolicySurvivesCloneAndIRAndChangesCacheHash) {
    using FileWeight = ov::op::internal::GGUFFileWeight;
    const ov::Shape shape{1, 32};
    std::vector<uint8_t> payload(gguf_packed_byte_size(GGUF_TYPE_Q4_1, shape), 0xF0);
    const auto scale = ov::float16(0.5f).to_bits();
    const auto minimum = ov::float16(-0.25f).to_bits();
    std::memcpy(payload.data(), &scale, sizeof(scale));
    std::memcpy(payload.data() + sizeof(scale), &minimum, sizeof(minimum));
    const auto bytes = std::make_shared<ov::op::v0::Constant>(ov::element::gguf_q4_1, shape, payload.data());

    const auto make_model = [&](bool fractional) {
        const auto weight = std::make_shared<FileWeight>(bytes->output(0),
                                                         shape,
                                                         GGUF_TYPE_Q4_1,
                                                         "projection.weight",
                                                         std::vector<int64_t>{},
                                                         fractional);
        return std::make_shared<ov::Model>(ov::OutputVector{weight}, ov::ParameterVector{});
    };
    const auto decode = [](const std::shared_ptr<ov::Model>& model) {
        EXPECT_TRUE(ov::pass::ConvertGGUFFileWeights().run_on_model(model));
        return eval_as_f32(model->get_results()[0]->get_input_node_shared_ptr(0));
    };
    const auto integer = make_model(false);
    const auto fractional = make_model(true);
    EXPECT_NE(ov::ModelCache::compute_hash(integer, ov::AnyMap{}),
              ov::ModelCache::compute_hash(fractional, ov::AnyMap{}));
    const auto integer_values = decode(integer->clone());
    const auto fractional_values = decode(fractional->clone());
    ASSERT_EQ(fractional_values.size(), 32);
    EXPECT_EQ(fractional_values.front(), -0.25f);
    EXPECT_EQ(fractional_values.back(), 7.25f);
    EXPECT_NE(integer_values, fractional_values);

    for (const auto& model : {integer, fractional}) {
        std::ostringstream xml;
        std::ostringstream bin;
        ov::pass::Serialize(xml, bin).run_on_model(model);
        const auto raw = bin.str();
        ov::Tensor weights(ov::element::u8, {raw.size()});
        std::memcpy(weights.data(), raw.data(), raw.size());
        const auto restored = ov::Core().read_model(xml.str(), weights);
        EXPECT_EQ(decode(restored), model == integer ? integer_values : fractional_values);
    }
}

TEST(GGUFDequant, FileWeightSelectsCompatibilityGroupsFromReorderedRowFragments) {
    using FileWeight = ov::op::internal::GGUFFileWeight;
    using Constant = ov::op::v0::Constant;
    const ov::Shape shape{2, 256};
    const std::string source_name = "output.weight";
    constexpr size_t row_bytes = 176;
    std::vector<uint8_t> payload(2 * row_bytes);
    for (size_t index = 0; index < payload.size(); ++index)
        payload[index] = static_cast<uint8_t>(index);
    const auto scale = ov::float16(0.125f).to_bits();
    for (size_t offset : {0, 2, 176, 178})
        std::memcpy(payload.data() + offset, &scale, sizeof(scale));

    const auto first = std::make_shared<Constant>(ov::element::gguf_q5_k, ov::Shape{1, 256}, payload.data());
    const auto second = std::make_shared<Constant>(ov::element::u8, ov::Shape{row_bytes}, payload.data() + row_bytes);
    const ov::OutputVector fragments{second, first};
    const ov::Tensor data(ov::element::u8, {payload.size()}, payload.data());
    const GgufWeightView source{data, shape, GGUF_TYPE_Q5_K, source_name};
    auto components = allocate_gguf_weight(source, shape);
    unpack_gguf_weight_into(source, components);
    const auto reference = eval_as_f32(make_weight_node(components, source.qtype, source.source_name));
    ASSERT_EQ(reference.size(), 512);

    auto full = std::make_shared<FileWeight>(fragments, shape, GGUF_TYPE_Q5_K, source_name);
    auto reordered = eval_as_f32(full->materialize());
    ASSERT_EQ(reordered.size(), reference.size());
    std::rotate(reordered.begin(), reordered.begin() + 256, reordered.end());
    EXPECT_EQ(reordered, reference);

    std::vector<int64_t> columns;
    for (int64_t start : {160, 32, 160})
        for (auto column = start; column < start + 32; ++column)
            columns.push_back(column);
    const auto weight = std::make_shared<FileWeight>(fragments, shape, GGUF_TYPE_Q5_K, source_name, columns);
    const auto clone = ov::as_type_ptr<FileWeight>(weight->clone_with_new_inputs(fragments));
    ASSERT_NE(clone, nullptr);
    EXPECT_EQ(clone->input_value(0), second->output(0));
    EXPECT_EQ(clone->input_value(1), first->output(0));
    EXPECT_EQ(clone->get_output_shape(0), (ov::Shape{2, columns.size()}));
    const auto actual = eval_as_f32(clone->materialize());
    ASSERT_EQ(actual.size(), 2 * columns.size());
    for (size_t row = 0; row < 2; ++row)
        for (size_t index = 0; index < columns.size(); ++index)
            EXPECT_EQ(actual[row * columns.size() + index], reference[(1 - row) * 256 + columns[index]]);

    const auto model = std::make_shared<ov::Model>(ov::OutputVector{weight}, ov::ParameterVector{});
    ov::TensorVector evaluated{ov::Tensor(ov::element::f32, weight->get_output_shape(0))};
    ASSERT_TRUE(model->evaluate(evaluated, {}));
    const auto* values = evaluated[0].data<const float>();
    EXPECT_EQ(std::vector<float>(values, values + evaluated[0].get_size()), actual);
    std::ostringstream xml;
    std::ostringstream bin;
    ov::pass::Serialize(xml, bin).run_on_model(model);
    const auto serialized_bytes = bin.str();
    ASSERT_EQ(serialized_bytes.size(), payload.size());
    ov::Tensor bin_tensor(ov::element::u8, {serialized_bytes.size()});
    std::memcpy(bin_tensor.data<uint8_t>(), serialized_bytes.data(), serialized_bytes.size());
    const auto restored = ov::Core().read_model(xml.str(), bin_tensor);
    const auto restored_weight = ov::as_type_ptr<FileWeight>(restored->get_results()[0]->get_input_node_shared_ptr(0));
    ASSERT_NE(restored_weight, nullptr);
    ASSERT_EQ(restored_weight->get_input_size(), fragments.size());
    for (size_t index = 0; index < fragments.size(); ++index) {
        const auto before = ov::as_type_ptr<Constant>(fragments[index].get_node_shared_ptr());
        const auto after = ov::as_type_ptr<Constant>(restored_weight->get_input_node_shared_ptr(index));
        ASSERT_NE(after, nullptr);
        EXPECT_EQ(after->get_element_type(), before->get_element_type());
        ASSERT_EQ(after->get_shape(), before->get_shape());
        EXPECT_EQ(std::memcmp(after->get_data_ptr(), before->get_data_ptr(), row_bytes), 0);
    }
    EXPECT_EQ(restored_weight->get_output_shape(0), weight->get_output_shape(0));
    ASSERT_TRUE(ov::pass::ConvertGGUFFileWeights().run_on_model(restored));
    EXPECT_EQ(eval_as_f32(restored->get_results()[0]->get_input_node_shared_ptr(0)), actual);

    std::swap(columns[1], columns[2]);
    EXPECT_THROW(
        static_cast<void>(std::make_shared<FileWeight>(fragments, shape, GGUF_TYPE_Q5_K, source_name, columns)),
        ov::Exception);
    const auto partial = std::make_shared<Constant>(ov::element::u8, ov::Shape{row_bytes - 1}, payload.data());
    const auto rest =
        std::make_shared<Constant>(ov::element::u8, ov::Shape{row_bytes + 1}, payload.data() + row_bytes - 1);
    EXPECT_THROW(static_cast<void>(
                     std::make_shared<FileWeight>(ov::OutputVector{partial, rest}, shape, GGUF_TYPE_Q5_K, source_name)),
                 ov::Exception);
}

void check_file_weight_query_and_compile(ov::Core& core,
                                         const std::string& device,
                                         const ov::AnyMap& cache_config = {},
                                         const std::filesystem::path& model_path = {},
                                         bool deferred = true) {
    const bool npu = device == "NPU";
    const bool vary_weights = npu && !cache_config.empty();
    const size_t rows = npu ? 32 : 64;
    const size_t columns = npu ? 32 : 128;
    const ov::Shape weight_shape{rows, columns};
    std::vector<uint8_t> payload(rows * (columns / 32) * 34, 3);
    for (size_t block = 0; block < payload.size(); block += 34) {
        payload[block] = 0;
        payload[block + 1] = vary_weights && block / 34 % 2 != 0 ? 0x3c : 0x38;
        if (vary_weights) {
            for (size_t element = 0; element < 32; ++element) {
                payload[block + 2 + element] = (block / 34 + element) % 32 + 1;
            }
        }
    }
    auto bytes = std::make_shared<ov::op::v0::Constant>(ov::element::gguf_q8_0, weight_shape, payload.data());
    if (npu) {
        using Attribute = ov::WeightlessCacheAttribute;
        bytes->get_rt_info()[Attribute::get_type_info_static()] =
            Attribute(bytes->get_byte_size(), 0, bytes->get_element_type());
    }
    auto weight = std::make_shared<ov::op::internal::GGUFFileWeight>(bytes,
                                                                     weight_shape,
                                                                     GGUF_TYPE_Q8_0,
                                                                     "blk.0.ffn_down.weight");
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, columns});
    std::shared_ptr<ov::Node> projection_weight = weight;
    if (!deferred) {
        std::vector<float> values(rows * columns);
        for (size_t row = 0; row < rows; ++row) {
            for (size_t col = 0; col < columns; ++col) {
                values[row * columns + col] = ((row + col) % 32 + 1) * (row % 2 == 0 ? 0.5f : 1.f);
            }
        }
        projection_weight = ov::op::v0::Constant::create(ov::element::f32, weight_shape, values);
    }
    auto projection = std::make_shared<ov::op::v0::MatMul>(input, projection_weight, false, true);
    projection->set_friendly_name("projection");
    auto model = std::make_shared<ov::Model>(ov::OutputVector{projection}, ov::ParameterVector{input});
    if (!npu) {
        EXPECT_EQ(core.query_model(model, device).count("projection"), 1);
    }
    EXPECT_EQ(projection->get_input_node_shared_ptr(1), projection_weight);
    auto check_inference = [&](ov::CompiledModel& compiled) {
        auto request = compiled.create_infer_request();
        auto input_tensor = request.get_input_tensor();
        std::fill_n(input_tensor.data<float>(), columns, 1.f);
        request.infer();
        const auto output = request.get_output_tensor();
        ASSERT_EQ(output.get_size(), rows);
        const auto* values = output.data<const float>();
        for (size_t row = 0; row < rows; ++row) {
            const float expected = vary_weights ? 528.f * (row % 2 == 0 ? 0.5f : 1.f) : 1.5f * columns;
            EXPECT_FLOAT_EQ(values[row], expected);
        }
    };
    auto weights_path = model_path;
    if (!model_path.empty()) {
        ov::serialize(model, model_path);
        weights_path.replace_extension(".bin");
        if (deferred) {
            std::filesystem::resize_file(weights_path, 4096);
        }
    }
    const auto compile = [&]() {
        return model_path.empty() ? core.compile_model(model, device, cache_config)
                                  : core.compile_model(model_path.string(), device, cache_config);
    };
    auto compiled = compile();
    check_inference(compiled);
    if (!cache_config.empty()) {
        EXPECT_FALSE(compiled.get_property(ov::loaded_from_cache));
        auto cached = compile();
        EXPECT_TRUE(cached.get_property(ov::loaded_from_cache));
        check_inference(cached);
        std::stringstream blob(std::ios::in | std::ios::out | std::ios::binary);
        compiled.export_model(blob);
        blob.seekg(0);
        ov::AnyMap import_config = model_path.empty() ? ov::AnyMap{ov::hint::model(model)}
                                                      : ov::AnyMap{ov::weights_path(weights_path.string())};
        if (!npu) {
            import_config.emplace(ov::cache_mode(ov::CacheMode::OPTIMIZE_SIZE));
        }
        auto imported = core.import_model(blob, device, import_config);
        if (!npu) {
            EXPECT_EQ(imported.get_property(ov::cache_mode), ov::CacheMode::OPTIMIZE_SIZE);
        }
        check_inference(imported);
    }
    EXPECT_EQ(projection->get_input_node_shared_ptr(1), projection_weight);
}

TEST(GGUFDequant, TemplateQueriesAndCompilesFileWeightWithoutMutatingModel) {
    const auto library =
        ov::util::make_plugin_library_name(ov::util::make_path(ov::test::utils::getExecutableDirectory()),
                                           std::string("openvino_template_plugin") + OV_BUILD_POSTFIX);
    if (!std::filesystem::exists(library)) {
        GTEST_SKIP() << "TEMPLATE plugin is not available";
    }

    ov::Core core;
    core.register_plugin(library, "GGUF_TEMPLATE");
    check_file_weight_query_and_compile(core, "GGUF_TEMPLATE");
}

TEST(GGUFDequant, CpuQueriesAndCompilesFileWeightWithoutMutatingModel) {
    ov::Core core;
    check_file_weight_query_and_compile(core, "CPU");
}

TEST(GGUFDequant, GpuQueriesAndCompilesFileWeightWithoutMutatingModel) {
    ov::Core core;
    const auto devices = core.get_available_devices();
    if (std::none_of(devices.begin(), devices.end(), [](const auto& device) {
            return device == "GPU" || device.find("GPU.") == 0;
        }))
        GTEST_SKIP() << "GPU device is not available";
    check_file_weight_query_and_compile(core, "GPU");
}

TEST(GGUFDequant, GpuReloadsFileWeightFromWeightlessCache) {
    ov::Core core;
    const auto devices = core.get_available_devices();
    if (std::none_of(devices.begin(), devices.end(), [](const auto& device) {
            return device == "GPU" || device.find("GPU.") == 0;
        }))
        GTEST_SKIP() << "GPU device is not available";

    const auto cache_dir = std::filesystem::temp_directory_path() / ov::test::utils::generateTestFilePrefix();
    ASSERT_TRUE(std::filesystem::create_directory(cache_dir));
    EXPECT_NO_THROW(check_file_weight_query_and_compile(
        core,
        "GPU",
        {ov::cache_dir(cache_dir.string()), ov::cache_mode(ov::CacheMode::OPTIMIZE_SIZE)}));
    std::filesystem::remove_all(cache_dir);
}

TEST(GGUFDequant, NpuReloadsFileWeightFromWeightlessCache) {
    ov::Core core;
    const auto devices = core.get_available_devices();
    if (std::none_of(devices.begin(), devices.end(), [](const auto& device) {
            return device == "NPU" || device.find("NPU.") == 0;
        })) {
        GTEST_SKIP() << "NPU device is not available";
    }

    const auto cache_dir = std::filesystem::temp_directory_path() / ov::test::utils::generateTestFilePrefix();
    ASSERT_TRUE(std::filesystem::create_directory(cache_dir));
    EXPECT_NO_THROW(check_file_weight_query_and_compile(
        core,
        "NPU",
        {ov::cache_dir(cache_dir.string()), ov::cache_mode(ov::CacheMode::OPTIMIZE_SIZE)}));
    std::filesystem::remove_all(cache_dir);
}

TEST(GGUFDequant, NpuReloadsFileWeightFromWeightlessCacheByFilename) {
    ov::Core core;
    const auto devices = core.get_available_devices();
    if (std::none_of(devices.begin(), devices.end(), [](const auto& device) {
            return device == "NPU" || device.find("NPU.") == 0;
        })) {
        GTEST_SKIP() << "NPU device is not available";
    }

    const auto cache_dir = std::filesystem::temp_directory_path() / ov::test::utils::generateTestFilePrefix();
    ASSERT_TRUE(std::filesystem::create_directory(cache_dir));
    EXPECT_NO_THROW(check_file_weight_query_and_compile(
        core,
        "NPU",
        {ov::cache_dir(cache_dir.string()), ov::cache_mode(ov::CacheMode::OPTIMIZE_SIZE)},
        cache_dir / "projection.xml"));
    std::filesystem::remove_all(cache_dir);
}

TEST(GGUFDequant, NpuReloadsOrdinaryIRFromWeightlessCacheByFilename) {
    ov::Core core;
    const auto devices = core.get_available_devices();
    if (std::none_of(devices.begin(), devices.end(), [](const auto& device) {
            return device == "NPU" || device.find("NPU.") == 0;
        })) {
        GTEST_SKIP() << "NPU device is not available";
    }

    const auto cache_dir = std::filesystem::temp_directory_path() / ov::test::utils::generateTestFilePrefix();
    ASSERT_TRUE(std::filesystem::create_directory(cache_dir));
    EXPECT_NO_THROW(check_file_weight_query_and_compile(
        core,
        "NPU",
        {ov::cache_dir(cache_dir.string()), ov::cache_mode(ov::CacheMode::OPTIMIZE_SIZE)},
        cache_dir / "projection.xml",
        false));
    std::filesystem::remove_all(cache_dir);
}

// Map the test's ggml type id to the quant-type name string the frontend API expects.
const char* type_name(uint32_t type) {
    switch (type) {
    case GGUF_TYPE_Q4_0:
        return "Q4_0";
    case GGUF_TYPE_Q4_1:
        return "Q4_1";
    case GGUF_TYPE_Q5_0:
        return "Q5_0";
    case GGUF_TYPE_Q5_1:
        return "Q5_1";
    case GGUF_TYPE_Q8_0:
        return "Q8_0";
    case GGUF_TYPE_Q8_1:
        return "Q8_1";
    case GGUF_TYPE_Q2_K:
        return "Q2_K";
    case GGUF_TYPE_Q3_K:
        return "Q3_K";
    case GGUF_TYPE_Q4_K:
        return "Q4_K";
    case GGUF_TYPE_Q5_K:
        return "Q5_K";
    case GGUF_TYPE_Q6_K:
        return "Q6_K";
    case GGUF_TYPE_Q2_0:
        return "Q2_0";
    case GGUF_TYPE_Q1_0:
        return "Q1_0";
    default:
        return "";
    }
}

// Build the frontend dequant of `rows x cols` weights from raw ggml block bytes `qbytes`
// via the public make_weight_node(data, quant_type, shape) entry point, then constant-fold
// it to f32 values (row-major, rows*cols).
std::vector<float> frontend_dequant(uint32_t type, const std::vector<uint8_t>& qbytes, uint64_t rows, uint64_t cols) {
    ov::Tensor data(ov::element::u8, ov::Shape{qbytes.size()});
    std::memcpy(data.data(), qbytes.data(), qbytes.size());
    auto node = make_weight_node(data, type_name(type), ov::Shape{rows, cols});
    return eval_as_f32(node);
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    EXPECT_EQ(a.size(), b.size());
    float m = 0.f;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i)
        m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

float mean_squared_error(const std::vector<float>& a, const std::vector<float>& b) {
    EXPECT_EQ(a.size(), b.size());
    double sum = 0.0;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
        const double diff = static_cast<double>(a[i]) - b[i];
        sum += diff * diff;
    }
    return static_cast<float>(sum / a.size());
}

// One case: stem (test_data file prefix) + ggml quant enum + tolerance. rows/cols match the
// generator. Q5_K/Q6_K go through the channel-wise Q8_0_C requantization (matching the
// llama.cpp ggml-openvino CPU/GPU backend), so they diverge from ggml's faithful to_float by
// the Q8_0_C round-off (~1e-2) rather than by f16 noise (~3e-3).
struct DeqCase {
    const char* stem;
    uint32_t type;
    float tol;
};

constexpr uint64_t kRows = 4;
constexpr uint64_t kCols = 256;
constexpr float kTolFaithful = 3e-3f;   // f16-scale dequant noise
constexpr float kTolRequant = 1.5e-2f;  // channel-wise Q8_0_C requant round-off
// Q4_K is faithfully decoded and then requantized in its native 32-value groups to OpenVINO u4.
// Keep its worst error below the former rounded-zero-point path's 5e-2 tolerance.
constexpr float kTolU4Requant = 4e-2f;
// Q2_0: (code - 1) * d on both sides and the zero-point of 1 is exact, so hold it to bit-equality.
constexpr float kTolExact = 0.0f;

}  // namespace

class DequantVsGGML : public ::testing::TestWithParam<DeqCase> {};

TEST_P(DequantVsGGML, MatchesGgmlToFloat) {
    const DeqCase c = GetParam();
    const auto qbytes = load_npy<uint8_t>(std::string(c.stem) + "_qbytes");
    const auto ref = load_npy<float>(std::string(c.stem) + "_deq");
    ASSERT_EQ(ref.size(), kRows * kCols);

    const auto ours = frontend_dequant(c.type, qbytes, kRows, kCols);
    ASSERT_EQ(ours.size(), ref.size());

    if (c.tol == 0.f) {
        for (size_t i = 0; i < ref.size(); ++i)
            EXPECT_EQ(ours[i], ref[i]) << "element " << i;
        return;
    }
    EXPECT_LE(max_abs_diff(ours, ref), c.tol)
        << c.stem << ": frontend dequant diverges from ggml to_float beyond tolerance";
}

// Guard both aggregate quality and the worst outlier against the real ggml CPU oracle. The
// previous SSE-only candidate selection lowered MSE but raised max error above 5e-2.
TEST(DequantVsGGML, Q4KRequantizationImprovesWithoutOutliers) {
    const auto qbytes = load_npy<uint8_t>("q4_k_qbytes");
    const auto ref = load_npy<float>("q4_k_deq");
    const auto ours = frontend_dequant(GGUF_TYPE_Q4_K, qbytes, kRows, kCols);

    ASSERT_EQ(ours.size(), ref.size());
    EXPECT_LE(mean_squared_error(ours, ref), 2.8e-4f);
    EXPECT_LE(max_abs_diff(ours, ref), kTolU4Requant);
}

TEST(DequantVsGGML, Q4KRejectsNonFiniteScaleMetadata) {
    const auto valid = load_npy<uint8_t>("q4_k_qbytes");
    constexpr uint16_t inf_f16 = 0x7c00;
    constexpr uint16_t nan_f16 = 0x7e00;

    for (const auto& [offset, bits] : {std::pair<size_t, uint16_t>{0, inf_f16}, {2, nan_f16}}) {
        auto malformed = valid;
        std::memcpy(malformed.data() + offset, &bits, sizeof(bits));
        EXPECT_ANY_THROW(frontend_dequant(GGUF_TYPE_Q4_K, malformed, kRows, kCols));
    }
}

// The faithful per-row K-quant dequant used as the Q8_0_C requant source must match ggml's
// to_float almost exactly (f16 super-scale widening only): assert tight agreement with the ggml
// reference. A loose result here means a byte-layout/index bug (which would silently corrupt the
// requant of token_embd/output/Q6_K/Q5_K and break swap-vs-master parity).
struct FaithfulCase {
    const char* stem;
    uint32_t type;
    void (*dq)(const uint8_t*, size_t, float*);
};

class FaithfulDequantVsGGML : public ::testing::TestWithParam<FaithfulCase> {};

TEST_P(FaithfulDequantVsGGML, MatchesGgmlToFloat) {
    const FaithfulCase c = GetParam();
    const auto qbytes = load_npy<uint8_t>(std::string(c.stem) + "_qbytes");
    const auto ref = load_npy<float>(std::string(c.stem) + "_deq");
    ASSERT_EQ(ref.size(), kRows * kCols);
    // Reference is row-major [kRows, kCols]; the raw blocks for a row are contiguous.
    const size_t bytes_per_row = qbytes.size() / kRows;
    std::vector<float> ours(kRows * kCols);
    for (size_t r = 0; r < kRows; ++r) {
        c.dq(qbytes.data() + r * bytes_per_row, kCols, ours.data() + r * kCols);
    }
    EXPECT_LE(max_abs_diff(ours, ref), 3e-3f) << c.stem << ": faithful per-row dequant diverges from ggml to_float";
}

INSTANTIATE_TEST_SUITE_P(
    FaithfulKQuant,
    FaithfulDequantVsGGML,
    ::testing::Values(FaithfulCase{"q4_k", GGUF_TYPE_Q4_K, ov::frontend::gguf::dequant_row_q4_k_f32_for_test},
                      FaithfulCase{"q5_k", GGUF_TYPE_Q5_K, ov::frontend::gguf::dequant_row_q5_k_f32_for_test},
                      FaithfulCase{"q6_k", GGUF_TYPE_Q6_K, ov::frontend::gguf::dequant_row_q6_k_f32_for_test}),
    [](const ::testing::TestParamInfo<FaithfulCase>& i) {
        return std::string(i.param.stem);
    });

INSTANTIATE_TEST_SUITE_P(AllQuantTypes,
                         DequantVsGGML,
                         ::testing::Values(DeqCase{"q4_0", GGUF_TYPE_Q4_0, kTolFaithful},
                                           DeqCase{"q4_1", GGUF_TYPE_Q4_1, kTolFaithful},
                                           DeqCase{"q5_0", GGUF_TYPE_Q5_0, kTolFaithful},
                                           DeqCase{"q5_1", GGUF_TYPE_Q5_1, kTolFaithful},
                                           DeqCase{"q8_0", GGUF_TYPE_Q8_0, kTolFaithful},
                                           DeqCase{"q8_1", GGUF_TYPE_Q8_1, kTolExact},
                                           DeqCase{"q2_k", GGUF_TYPE_Q2_K, kTolFaithful},
                                           DeqCase{"q3_k", GGUF_TYPE_Q3_K, kTolFaithful},
                                           DeqCase{"q4_k", GGUF_TYPE_Q4_K, kTolU4Requant},
                                           DeqCase{"q5_k", GGUF_TYPE_Q5_K, kTolRequant},
                                           DeqCase{"q6_k", GGUF_TYPE_Q6_K, kTolRequant},
                                           // Q2_0 is bit-exact: both sides compute (code - 1) * d
                                           // from the same f16 scale, and the u8 zero-point of 1 is
                                           // represented exactly, so no dequant noise is introduced.
                                           DeqCase{"q2_0", GGUF_TYPE_Q2_0, kTolExact},
                                           // Q1_0 is bit-exact: both sides compute bit ? +d : -d from
                                           // the same f16 scale, with no zero-point rounding at all.
                                           DeqCase{"q1_0", GGUF_TYPE_Q1_0, kTolExact}),
                         [](const ::testing::TestParamInfo<DeqCase>& i) {
                             return std::string(i.param.stem);
                         });

// Gemma4 global attention can reuse one quantized tensor for both K and V.
// Constructing its first decompression graph must not reshape the shared scales.
TEST(GGUFDequant, SharedExtractedWeightsKeepGroupLayout) {
    constexpr size_t rows = 4, cols = 256, groups = cols / 32;
    for (const auto type : {GGUF_TYPE_Q4_0, GGUF_TYPE_Q4_K}) {
        const bool asymmetric = type == GGUF_TYPE_Q4_K;
        const std::string stem = asymmetric ? "q4_k" : "q4_0";
        SCOPED_TRACE(stem);
        const auto bytes = load_npy<uint8_t>(stem + "_qbytes");
        const auto reference = load_npy<float>(stem + "_deq");
        GgufTensor source{};
        source.type = type;
        source.ndim = 2;
        source.dim[0] = cols;
        source.dim[1] = rows;
        source.num_weights = rows * cols;
        source.bsize = bytes.size();
        source.weights_data = bytes.data();
        WeightTensors tensors;
        tensors.weight =
            ov::Tensor(asymmetric ? ov::element::u32 : ov::element::i4, {rows, asymmetric ? cols / 8 : cols});
        tensors.scales = ov::Tensor(ov::element::f16, {rows, groups});
        if (asymmetric) {
            tensors.zero_point = ov::Tensor(ov::element::f16, {rows, groups});
            gguf_fill_asym(source, tensors.weight, tensors.scales, tensors.zero_point);
        } else {
            gguf_fill_sym(source, tensors.weight, tensors.scales);
        }
        const auto first = make_weight_node(tensors, type, "key");
        EXPECT_EQ(tensors.scales.get_shape(), (ov::Shape{rows, groups}));
        if (asymmetric) {
            EXPECT_EQ(tensors.zero_point.get_shape(), (ov::Shape{rows, groups}));
        }
        const auto second = make_weight_node(tensors, type, "value");
        const auto a = eval_as_f32(first);
        const auto b = eval_as_f32(second);
        ASSERT_EQ(a.size(), reference.size());
        ASSERT_EQ(b.size(), reference.size());
        for (size_t i = 0; i < reference.size(); ++i) {
            EXPECT_EQ(a[i], b[i]);
            EXPECT_NEAR(a[i], reference[i], 3e-3f);
        }
    }
}

// Matmul weights take an integer zero-point, so Q4_1 is requantized to u4 and Q5_K to u8.
// The public byte-level entry point decodes Q4_1 and sends Q5_K through Q8_0_C instead, so
// fill as the loader does. Each 32-value group lands on a grid spanning [min(lo,0), max(hi,0)]:
// every value is within half a step of it, up to f16 scale rounding.
TEST(GGUFDequant, IntegerZeroPointRequantizationTracksGgml) {
    constexpr size_t rows = kRows, cols = kCols, groups = cols / 32;
    for (const auto& [type, stem, levels] :
         {std::tuple{GGUF_TYPE_Q4_1, "q4_1", 15.f}, std::tuple{GGUF_TYPE_Q5_K, "q5_k", 255.f}}) {
        SCOPED_TRACE(stem);
        const auto bytes = load_npy<uint8_t>(std::string(stem) + "_qbytes");
        const auto reference = load_npy<float>(std::string(stem) + "_deq");
        GgufTensor source{};
        source.type = type;
        source.ndim = 2;
        source.dim[0] = cols;
        source.dim[1] = rows;
        source.num_weights = rows * cols;
        source.bsize = bytes.size();
        source.weights_data = bytes.data();
        const auto qtype = static_cast<GgufTensorType>(type);
        ASSERT_EQ(gguf_zero_point_type("blk.0.ffn_up.weight", qtype), ov::element::u8);
        const bool packed = type == GGUF_TYPE_Q4_1;
        WeightTensors tensors;
        tensors.weight = ov::Tensor(packed ? ov::element::u32 : ov::element::u8, {rows, packed ? cols / 8 : cols});
        tensors.scales = ov::Tensor(ov::element::f16, {rows, groups});
        tensors.zero_point = ov::Tensor(ov::element::u8, {rows, groups});
        gguf_fill_asym(source, tensors.weight, tensors.scales, tensors.zero_point);
        const auto values = eval_as_f32(make_weight_node(tensors, qtype, "blk.0.ffn_up.weight"));
        ASSERT_EQ(values.size(), reference.size());
        for (size_t group = 0; group < rows * groups; ++group) {
            const auto begin = reference.begin() + group * 32;
            const auto [lo, hi] = std::minmax_element(begin, begin + 32);
            const float range = std::max(*hi, 0.f) - std::min(*lo, 0.f);
            for (size_t k = group * 32; k < group * 32 + 32; ++k)
                ASSERT_LE(std::fabs(values[k] - reference[k]), range * (0.5f / levels + 1e-3f)) << "group " << group;
        }
    }
}

TEST(DequantVsGGML, Q8_1PreservesFiniteScaleRangeAndIgnoresSum) {
    const std::vector<uint16_t> scale_bits{0, 0x8000, 0xbc00, 1, 0x7bff, 0x3555};
    std::vector<uint8_t> bytes(scale_bits.size() * 36);
    std::vector<float> reference(scale_bits.size() * 32);
    for (size_t group = 0; group < scale_bits.size(); ++group) {
        std::memcpy(bytes.data() + group * 36, &scale_bits[group], sizeof(uint16_t));
        const uint16_t sum_bits = group % 2 == 0 ? 0x7c00 : 0x7e00;
        std::memcpy(bytes.data() + group * 36 + 2, &sum_bits, sizeof(sum_bits));
        const float scale = static_cast<float>(ov::float16::from_bits(scale_bits[group]));
        for (size_t k = 0; k < 32; ++k) {
            const int8_t code = k == 0 ? -128 : k == 1 ? 127 : static_cast<int8_t>(static_cast<int>(k) - 16);
            std::memcpy(bytes.data() + group * 36 + 4 + k, &code, sizeof(code));
            reference[group * 32 + k] = static_cast<float>(code) * scale;
        }
    }
    const auto values = frontend_dequant(GGUF_TYPE_Q8_1, bytes, 1, reference.size());
    ASSERT_EQ(values.size(), reference.size());
    for (size_t i = 0; i < reference.size(); ++i) {
        EXPECT_TRUE(std::isfinite(values[i]));
        EXPECT_EQ(values[i], reference[i]) << "element " << i;
    }
    const size_t rounding_trap = (scale_bits.size() - 1) * 32 + 1;
    EXPECT_NE(reference[rounding_trap], static_cast<float>(ov::float16(reference[rounding_trap])));
}

TEST(DequantVsGGML, Q8_1RejectsInvalidDimensionsAndPayloadSizes) {
    const std::vector<uint8_t> block(36);
    for (const uint64_t cols : {0, 31, 33}) {
        SCOPED_TRACE(cols);
        EXPECT_THROW(frontend_dequant(GGUF_TYPE_Q8_1, block, 1, cols), ov::Exception);
    }
    for (const size_t size : {35, 37, 40, 71, 73, 80}) {
        SCOPED_TRACE(size);
        const uint64_t rows = size < 64 ? 1 : 2;
        EXPECT_THROW(frontend_dequant(GGUF_TYPE_Q8_1, std::vector<uint8_t>(size), rows, 32), ov::Exception);
    }
}

TEST(GGUFQ5KRequant, SymmetricGroupsTrackRealGgml) {
    const auto bytes = load_npy<uint8_t>("q5_k_qbytes");
    const auto reference = load_npy<float>("q5_k_deq");
    ASSERT_EQ(reference.size(), kRows * kCols);
    GgufTensor source{};
    source.type = GGUF_TYPE_Q5_K;
    source.num_weights = reference.size();
    source.bsize = bytes.size();
    source.weights_data = bytes.data();
    constexpr size_t group_size = 32;
    WeightTensors tensors{ov::Tensor(ov::element::i8, {kRows, kCols}),
                          ov::Tensor(ov::element::f16, {kRows, kCols / group_size}),
                          {}};
    gguf_fill_q5_k_i8(source, tensors.weight, tensors.scales);
    ASSERT_FALSE(tensors.zero_point);
    const auto node = make_weight_node(tensors, GGUF_TYPE_Q5_K);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{node}, ov::ParameterVector{});
    bool has_i8 = false;
    for (const auto& op : model->get_ops()) {
        EXPECT_STRNE(op->get_type_name(), "Subtract");
        if (auto constant = ov::as_type_ptr<ov::op::v0::Constant>(op))
            has_i8 |= constant->get_element_type() == ov::element::i8;
    }
    EXPECT_TRUE(has_i8);
    const auto expanded = eval_as_f32(node);
    ASSERT_EQ(expanded.size(), reference.size());
    for (size_t group = 0; group < reference.size() / group_size; ++group) {
        float maxabs = 0.0f;
        for (size_t k = group * group_size; k < (group + 1) * group_size; ++k)
            maxabs = std::max(maxabs, std::fabs(reference[k]));
        const ov::float16 expected_scale(maxabs / 127.0f);
        EXPECT_EQ(tensors.scales.data<ov::float16>()[group].to_bits(), expected_scale.to_bits());
        const float scale = static_cast<float>(expected_scale);
        for (size_t k = group * group_size; k < (group + 1) * group_size; ++k) {
            const int code = tensors.weight.data<int8_t>()[k];
            EXPECT_GE(code, -127);
            EXPECT_LE(code, 127);
            const float expected_code = scale > 0.0f ? std::round(reference[k] / scale) : 0.0f;
            EXPECT_EQ(code, static_cast<int>(std::clamp(expected_code, -127.0f, 127.0f)));
            EXPECT_LE(std::fabs(expanded[k] - reference[k]), scale * 0.501f + maxabs * 1e-3f + 1e-7f);
        }
    }
}

TEST(GGUFQ5KRequant, ZeroAndUnderflowGroupsStayFinite) {
    auto bytes = load_npy<uint8_t>("q5_k_qbytes");
    GgufTensor source{};
    source.type = GGUF_TYPE_Q5_K;
    source.num_weights = kRows * kCols;
    source.bsize = bytes.size();
    source.weights_data = bytes.data();
    for (bool tiny : {false, true}) {
        std::fill(bytes.begin(), bytes.end(), uint8_t{0});
        if (tiny) {
            for (size_t block = 0; block < bytes.size() / 176; ++block) {
                bytes[block * 176] = 1;
                std::fill_n(bytes.begin() + block * 176 + 4, 4, uint8_t{1});
                std::fill_n(bytes.begin() + block * 176 + 48, 128, uint8_t{0x11});
            }
        }
        constexpr size_t group_size = 32;
        WeightTensors tensors{ov::Tensor(ov::element::i8, {kRows, kCols}),
                              ov::Tensor(ov::element::f16, {kRows, kCols / group_size}),
                              {}};
        gguf_fill_q5_k_i8(source, tensors.weight, tensors.scales);
        for (size_t k = 0; k < tensors.weight.get_size(); ++k)
            EXPECT_EQ(tensors.weight.data<int8_t>()[k], 0);
        for (size_t k = 0; k < tensors.scales.get_size(); ++k)
            EXPECT_EQ(tensors.scales.data<ov::float16>()[k].to_bits(), 0);
    }
}

TEST(GGUFQ5KRequant, RejectsNonFiniteSource) {
    auto bytes = load_npy<uint8_t>("q5_k_qbytes");
    const uint16_t infinity = 0x7c00;
    std::memcpy(bytes.data(), &infinity, sizeof(infinity));
    GgufTensor source{};
    source.type = GGUF_TYPE_Q5_K;
    source.num_weights = kRows * kCols;
    source.bsize = bytes.size();
    source.weights_data = bytes.data();
    ov::Tensor weights(ov::element::i8, {kRows, kCols});
    ov::Tensor scales(ov::element::f16, {kRows, kCols / 32});
    EXPECT_THROW(gguf_fill_q5_k_i8(source, weights, scales), ov::Exception);
}
