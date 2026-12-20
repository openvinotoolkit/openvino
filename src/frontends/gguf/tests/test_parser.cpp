// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <tuple>
#include <utility>

#include "builder/graph_emitter.hpp"
#include "common_test_utils/common_utils.hpp"
#include "common_test_utils/graph_comparator.hpp"
#include "common_test_utils/ov_test_utils.hpp"
#include "common_test_utils/test_assertions.hpp"
#include "gguf_writer.hpp"
#include "helper_ops/gguf_constant.hpp"
#include "op_test_utils.hpp"
#include "openvino/core/type/element_type_info.hpp"
#include "openvino/frontend/gguf/frontend.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/slice.hpp"
#include "pass/materialize_weights.hpp"
#include "quant/weights.hpp"

using namespace ov_gguf_test;

namespace {

class GGUFParser : public ::testing::Test {
protected:
    void SetUp() override {
        m_path = ov::test::utils::generateTestFilePrefix() + ".gguf";
    }

    void TearDown() override {
        ov::test::utils::removeFile(m_path);
    }

    // One tensor, no metadata. Dimensions use GGUF order (columns first).
    void write_tensor(const std::string& name,
                      GgufTensorType type,
                      uint64_t cols,
                      uint64_t rows,
                      const std::vector<uint8_t>& data = {},
                      const std::string& architecture = {},
                      const std::vector<uint64_t>& extra_dims = {}) {
        std::ofstream out(m_path, std::ios::binary);
        ASSERT_TRUE(out);
        const auto put = [&out](auto value) {
            out.write(reinterpret_cast<const char*>(&value), sizeof(value));
        };
        put(uint32_t{0x46554747});
        put(uint32_t{3});
        put(uint64_t{1});                               // tensor count
        put(uint64_t{architecture.empty() ? 0u : 1u});  // metadata count
        if (!architecture.empty()) {
            const std::string key = "general.architecture";
            put(uint64_t{key.size()});
            out.write(key.data(), key.size());
            put(uint32_t(ov_gguf_test::GGUF_TYPE_STRING));
            put(uint64_t{architecture.size()});
            out.write(architecture.data(), architecture.size());
        }
        put(uint64_t{name.size()});
        out.write(name.data(), name.size());
        put(static_cast<uint32_t>(2 + extra_dims.size()));
        put(cols);
        put(rows);
        for (const auto dim : extra_dims)
            put(dim);
        put(static_cast<uint32_t>(type));
        put(uint64_t{0});  // tensor offset
        while (static_cast<size_t>(out.tellp()) % 32 != 0) {
            out.put('\0');
        }
        if (!data.empty()) {
            out.write(reinterpret_cast<const char*>(data.data()), data.size());
        }
        ASSERT_TRUE(out);
    }

    void check_file_weight_parity(ov::Core& core, const std::string& device);

    std::string m_path;
};

void GGUFParser::check_file_weight_parity(ov::Core& core, const std::string& device) {
    constexpr size_t width = 32;
    constexpr size_t row_bytes = 34;
    const std::string name = "blk.0.attn_q.weight";
    std::vector<uint8_t> bytes(2 * row_bytes, 3);
    std::fill(bytes.begin() + row_bytes, bytes.end(), 6);
    bytes[0] = bytes[row_bytes] = 0;
    bytes[1] = bytes[row_bytes + 1] = 0x38;
    ASSERT_NO_FATAL_FAILURE(write_tensor(name, GGUF_TYPE_Q8_0, width, 2, bytes));

    std::shared_ptr<GGUFConstant> weight;
    {
        const auto loaded = get_gguf_data(m_path);
        weight = std::make_shared<GGUFConstant>(std::get<1>(loaded).at(name));
    }
    const auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, width});
    const auto eager_projection = std::make_shared<ov::op::v0::MatMul>(input, weight, false, true);
    eager_projection->set_friendly_name("projection");
    const auto eager = std::make_shared<ov::Model>(ov::OutputVector{eager_projection}, ov::ParameterVector{input});
    ASSERT_TRUE(pass::MaterializeGGUFWeights().run_on_model(eager));
    auto decoder = std::make_shared<SingleOpDecoder>("GGML_OP_NONE",
                                                     std::vector<TensorDesc>{},
                                                     std::vector<TensorDesc>{},
                                                     TensorDesc{name, ov::element::f32, weight->source().shape},
                                                     std::map<std::string, ov::Any>{{"gguf_source", weight->source()}});
    ov::frontend::gguf::FrontEnd frontend;
    const auto converted = frontend.convert(frontend.load(std::shared_ptr<GgufDecoder>(decoder)));
    const auto preserved = converted->get_results().front()->get_input_node_shared_ptr(0);
    ASSERT_TRUE(ov::is_type<ov::op::internal::GGUFFileWeight>(preserved));
    ASSERT_EQ(preserved->get_input_element_type(0), ov::element::ggufq80);
    const auto projection = std::make_shared<ov::op::v0::MatMul>(input, preserved, false, true);
    projection->set_friendly_name("projection");
    const auto deferred = std::make_shared<ov::Model>(ov::OutputVector{projection}, ov::ParameterVector{input});
    EXPECT_EQ(count_ops_of_type<ov::op::internal::GGUFFileWeight>(eager), 0);

    const std::array<float, 2> expected{48.f, 96.f};
    for (const auto& model : {eager, deferred}) {
        SCOPED_TRACE(model == eager ? "eager" : "deferred");
        EXPECT_EQ(core.query_model(model, device).count("projection"), 1);
        auto request = core.compile_model(model, device).create_infer_request();
        std::fill_n(request.get_input_tensor().data<float>(), width, 1.f);
        request.infer();
        const auto output = request.get_output_tensor();
        ASSERT_EQ(output.get_shape(), (ov::Shape{1, expected.size()}));
        EXPECT_TRUE(std::equal(expected.begin(), expected.end(), output.data<const float>()));
        EXPECT_EQ(projection->get_input_node_shared_ptr(1), preserved);
    }
}

TEST_F(GGUFParser, FileWeightEagerDeferredCpuParity) {
    ov::Core core;
    check_file_weight_parity(core, "CPU");
}

TEST_F(GGUFParser, AllRecognizedBlockFormatsSurviveDefaultConversion) {
    using namespace ov::frontend::gguf;
    size_t tested = 0;
    for (uint32_t id = 0; id < GGUF_TYPE_COUNT; ++id) {
        const auto layout = gguf_block_layout(id);
        if (layout.items_per_block <= 1)
            continue;
        SCOPED_TRACE(id);
        const auto type = static_cast<GgufTensorType>(id);
        const auto element = gguf_native_element_type(id);
        ASSERT_TRUE(ov::element::is_gguf_block(element));
        ASSERT_EQ(ov::element::gguf_block_elem_count(element), layout.items_per_block);
        ASSERT_EQ(ov::element::gguf_block_byte_size(element), layout.bytes_per_block);
        const ov::Shape shape{1, layout.items_per_block};
        std::vector<uint8_t> bytes(layout.bytes_per_block);
        for (size_t index = 0; index < bytes.size(); ++index)
            bytes[index] = static_cast<uint8_t>(id + index);
        ASSERT_NO_FATAL_FAILURE(write_tensor("projection.weight", type, shape.back(), 1, bytes));
        const auto source = std::get<1>(get_gguf_data(m_path)).at("projection.weight");
        auto decoder = std::make_shared<SingleOpDecoder>("GGML_OP_NONE",
                                                         std::vector<TensorDesc>{},
                                                         std::vector<TensorDesc>{},
                                                         TensorDesc{"weight", ov::element::f32, shape},
                                                         std::map<std::string, ov::Any>{{"gguf_source", source}});
        FrontEnd frontend;
        const auto model = frontend.convert(frontend.load(std::shared_ptr<GgufDecoder>(decoder)));
        const auto weight = model->get_results().front()->get_input_node_shared_ptr(0);
        ASSERT_TRUE(ov::is_type<ov::op::internal::GGUFFileWeight>(weight));
        const auto block = ov::as_type_ptr<ov::op::v0::Constant>(weight->get_input_node_shared_ptr(0));
        ASSERT_TRUE(block);
        EXPECT_EQ(block->get_element_type(), element);
        EXPECT_EQ(block->get_shape(), shape);
        ASSERT_EQ(block->get_byte_size(), bytes.size());
        EXPECT_EQ(std::memcmp(block->get_data_ptr(), bytes.data(), bytes.size()), 0);
        ++tested;
    }
    EXPECT_GE(tested, 17u);
}

TEST_F(GGUFParser, DefaultConversionKeepsFileBackedQ4KConstant) {
    const auto bytes = load_npy<uint8_t>("q4_k_qbytes");
    const auto reference = load_npy<float>("q4_k_deq");
    ASSERT_NO_FATAL_FAILURE(write_tensor("projection.weight", GGUF_TYPE_Q4_K, 256, 4, bytes));
    const auto source = std::get<1>(get_gguf_data(m_path)).at("projection.weight");
    auto decoder = std::make_shared<SingleOpDecoder>("GGML_OP_NONE",
                                                     std::vector<TensorDesc>{},
                                                     std::vector<TensorDesc>{},
                                                     TensorDesc{"weight", ov::element::f32, source.shape},
                                                     std::map<std::string, ov::Any>{{"gguf_source", source}});
    ov::frontend::gguf::FrontEnd frontend;
    const auto model = frontend.convert(frontend.load(std::shared_ptr<GgufDecoder>(decoder)));
    const auto weight = model->get_results().front()->get_input_node_shared_ptr(0);
    ASSERT_TRUE(ov::is_type<ov::op::internal::GGUFFileWeight>(weight));
    const auto block = ov::as_type_ptr<ov::op::v0::Constant>(weight->get_input_node_shared_ptr(0));
    ASSERT_TRUE(block);
    EXPECT_EQ(block->get_element_type(), ov::element::ggufq4k);
    EXPECT_EQ(block->get_shape(), (ov::Shape{4, 256}));
    ASSERT_EQ(block->get_byte_size(), bytes.size());
    EXPECT_EQ(std::memcmp(block->get_data_ptr(), bytes.data(), bytes.size()), 0);
    const auto output = run_on_cpu(model, {});
    ASSERT_EQ(output.get_size(), reference.size());
    for (size_t index = 0; index < reference.size(); ++index)
        EXPECT_NEAR(output.data<float>()[index], reference[index], 5e-2f);
}

TEST_F(GGUFParser, FileWeightEagerDeferredGpuParity) {
    ov::Core core;
    const auto devices = core.get_available_devices();
    if (std::none_of(devices.begin(), devices.end(), [](const auto& device) {
            return device == "GPU" || device.find("GPU.") == 0;
        }))
        GTEST_SKIP() << "GPU device is not available";
    check_file_weight_parity(core, "GPU");
}

TEST_F(GGUFParser, Q8_1PreservesCodesScalesAndIgnoresSumForAllWeightNames) {
    auto bytes = load_npy<uint8_t>("q8_1_qbytes");
    const auto reference = load_npy<float>("q8_1_deq");
    ASSERT_EQ(bytes.size(), 4 * 256 / 32 * 36);
    ASSERT_EQ(reference.size(), 4 * 256);
    for (size_t group = 0; group < bytes.size() / 36; ++group) {
        const uint16_t sum_bits = 0x7c00;
        std::memcpy(bytes.data() + group * 36 + 2, &sum_bits, sizeof(sum_bits));
    }
    for (const std::string name : {"blk.0.attn_q", "token_embd", "output"}) {
        SCOPED_TRACE(name);
        ASSERT_NO_FATAL_FAILURE(write_tensor(name + ".weight", GGUF_TYPE_Q8_1, 256, 4, bytes));
        const auto loaded = get_gguf_data(m_path);
        const auto& source = std::get<1>(loaded).at(name + ".weight");
        EXPECT_EQ(source.qtype, GGUF_TYPE_Q8_1);
        const auto unpacked = unpack_gguf_weight(source);
        const auto& weights = unpacked.weight;
        const auto& scales = unpacked.scales;
        ASSERT_EQ(weights.get_element_type(), ov::element::i8);
        ASSERT_EQ(scales.get_element_type(), ov::element::f16);
        EXPECT_EQ(weights.get_shape(), (ov::Shape{4, 256}));
        EXPECT_EQ(scales.get_shape(), (ov::Shape{4, 8}));
        EXPECT_EQ(weights.get_byte_size() + scales.get_byte_size(), 4 * 256 / 32 * 34);
        EXPECT_FALSE(unpacked.zero_point);
        for (size_t group = 0; group < scales.get_size(); ++group) {
            uint16_t bits;
            std::memcpy(&bits, bytes.data() + group * 36, sizeof(bits));
            EXPECT_EQ(scales.data<const ov::float16>()[group].to_bits(), bits);
            EXPECT_EQ(std::memcmp(weights.data<const int8_t>() + group * 32, bytes.data() + group * 36 + 4, 32), 0);
        }
        const auto node = make_weight_node({weights, scales, {}}, GGUF_TYPE_Q8_1, name + ".weight");
        const auto model = std::make_shared<ov::Model>(ov::OutputVector{node}, ov::ParameterVector{});
        const auto output = run_on_cpu(model, {});
        ASSERT_EQ(output.get_size(), reference.size());
        for (size_t i = 0; i < reference.size(); ++i)
            EXPECT_EQ(output.data<const float>()[i], reference[i]);
    }
}

TEST_F(GGUFParser, QuantizedLoaderKeepsOneRawDescriptorPerTensor) {
    const auto bytes = load_npy<uint8_t>("q8_1_qbytes");
    ASSERT_NO_FATAL_FAILURE(write_tensor("output.weight", GGUF_TYPE_Q8_1, 256, 4, bytes));
    const auto loaded = get_gguf_data(m_path);
    const auto& weights = std::get<1>(loaded);
    ASSERT_EQ(weights.size(), 1);
    const auto& weight = weights.at("output.weight");
    EXPECT_EQ(weight.source_name, "output.weight");
    EXPECT_EQ(weight.qtype, GGUF_TYPE_Q8_1);
    EXPECT_EQ(weight.shape, (ov::Shape{4, 256}));
    EXPECT_TRUE(weight.native);
    ASSERT_EQ(weight.data.get_byte_size(), bytes.size());
    EXPECT_EQ(std::memcmp(weight.data.data<const uint8_t>(), bytes.data(), bytes.size()), 0);
}

TEST_F(GGUFParser, Q8_1KeepsHigherRankGroups) {
    const auto bytes = load_npy<uint8_t>("q8_1_qbytes");
    const auto reference = load_npy<float>("q8_1_deq");
    ASSERT_NO_FATAL_FAILURE(write_tensor("experts.weight", GGUF_TYPE_Q8_1, 256, 2, bytes, {}, {2}));
    const auto unpacked = unpack_gguf_weight(std::get<1>(get_gguf_data(m_path)).at("experts.weight"));
    const auto& weights = unpacked.weight;
    const auto& scales = unpacked.scales;
    EXPECT_EQ(weights.get_shape(), (ov::Shape{2, 2, 256}));
    EXPECT_EQ(scales.get_shape(), (ov::Shape{2, 2, 8}));
    const auto node = make_weight_node({weights, scales, {}}, GGUF_TYPE_Q8_1, "experts.weight");
    const auto model = std::make_shared<ov::Model>(ov::OutputVector{node}, ov::ParameterVector{});
    const auto output = run_on_cpu(model, {});
    EXPECT_EQ(output.get_shape(), (ov::Shape{2, 2, 256}));
    ASSERT_EQ(output.get_size(), reference.size());
    for (size_t i = 0; i < reference.size(); ++i)
        EXPECT_EQ(output.data<const float>()[i], reference[i]);
}

TEST_F(GGUFParser, Q8_1ExtractedBuffersPreserveFiniteScaleRangeAfterParserRelease) {
    const std::array<uint16_t, 6> scale_bits{0, 0x8000, 0xbc00, 1, 0x7bff, 0x3555};
    std::vector<uint8_t> bytes(scale_bits.size() * 36);
    std::vector<float> reference(scale_bits.size() * 32);
    for (size_t group = 0; group < scale_bits.size(); ++group) {
        std::memcpy(bytes.data() + group * 36, &scale_bits[group], sizeof(uint16_t));
        const uint16_t sum_bits = 0x7c00;
        std::memcpy(bytes.data() + group * 36 + 2, &sum_bits, sizeof(sum_bits));
        const float scale = static_cast<float>(ov::float16::from_bits(scale_bits[group]));
        for (size_t k = 0; k < 32; ++k) {
            const int8_t code = k % 2 == 0 ? -128 : 127;
            std::memcpy(bytes.data() + group * 36 + 4 + k, &code, sizeof(code));
            reference[group * 32 + k] = static_cast<float>(code) * scale;
        }
    }
    ASSERT_NO_FATAL_FAILURE(write_tensor("output.weight", GGUF_TYPE_Q8_1, reference.size(), 1, bytes));
    WeightTensors tensors;
    {
        tensors = unpack_gguf_weight(std::get<1>(get_gguf_data(m_path)).at("output.weight"));
        ASSERT_EQ(tensors.scales.get_size(), scale_bits.size());
        for (size_t group = 0; group < scale_bits.size(); ++group)
            EXPECT_EQ(tensors.scales.data<const ov::float16>()[group].to_bits(), scale_bits[group]);
    }
    const auto node = make_weight_node(tensors, GGUF_TYPE_Q8_1, "output.weight");
    tensors = {};
    const auto model = std::make_shared<ov::Model>(ov::OutputVector{node}, ov::ParameterVector{});
    const auto output = run_on_cpu(model, {});
    ASSERT_EQ(output.get_size(), reference.size());
    for (size_t i = 0; i < reference.size(); ++i) {
        EXPECT_TRUE(std::isfinite(output.data<const float>()[i]));
        EXPECT_EQ(output.data<const float>()[i], reference[i]);
    }
    EXPECT_NE(reference.back(), static_cast<float>(ov::float16(reference.back())));
}

TEST_F(GGUFParser, Q8_1RejectsInvalidDimensionsAndTruncatedPayload) {
    for (const uint64_t cols : {31, 33}) {
        SCOPED_TRACE(cols);
        ASSERT_NO_FATAL_FAILURE(write_tensor("invalid.weight", GGUF_TYPE_Q8_1, cols, 1, std::vector<uint8_t>(36)));
        EXPECT_THROW(get_gguf_data(m_path), ov::Exception);
    }
    for (const uint64_t rows : {1, 2}) {
        SCOPED_TRACE(rows);
        ASSERT_NO_FATAL_FAILURE(
            write_tensor("truncated.weight", GGUF_TYPE_Q8_1, 32, rows, std::vector<uint8_t>(rows * 36 - 1)));
        EXPECT_THROW(get_gguf_data(m_path), ov::Exception);
    }
}

TEST_F(GGUFParser, Q1_0PreservesBinaryStorageAndScaleValues) {
    const auto bytes = load_npy<uint8_t>("q1_0_qbytes");
    const auto reference = load_npy<float>("q1_0_deq");
    ASSERT_NO_FATAL_FAILURE(write_tensor("token_embd.weight", GGUF_TYPE_Q1_0, 256, 4, bytes));
    const auto unpacked = unpack_gguf_weight(std::get<1>(get_gguf_data(m_path)).at("token_embd.weight"));
    const auto& weights = unpacked.weight;
    const auto& scales = unpacked.scales;
    ASSERT_EQ(weights.get_element_type(), ov::element::u1);
    EXPECT_EQ(weights.get_shape(), (ov::Shape{4, 256}));
    EXPECT_EQ(weights.get_byte_size(), 128);
    EXPECT_EQ(scales.get_byte_size(), 16);
    EXPECT_FALSE(unpacked.zero_point);
    for (size_t group = 0; group < scales.get_size(); ++group) {
        uint16_t bits;
        std::memcpy(&bits, bytes.data() + group * 18, sizeof(bits));
        EXPECT_EQ(scales.data<ov::float16>()[group].to_bits(), bits);
    }
    const auto node = make_weight_node({weights, scales, {}}, GGUF_TYPE_Q1_0);
    const auto model = std::make_shared<ov::Model>(ov::OutputVector{node}, ov::ParameterVector{});
    const auto output = run_on_cpu(model, {});
    ASSERT_EQ(output.get_size(), reference.size());
    for (size_t i = 0; i < reference.size(); ++i)
        EXPECT_FLOAT_EQ(output.data<const float>()[i], reference[i]);
}

TEST_F(GGUFParser, Q3_KStorageAndSplitRows) {
    const auto bytes = load_npy<uint8_t>("q3_k_qbytes");
    const auto reference = load_npy<float>("q3_k_deq");
    for (const std::string name : {"blk.0.attn_qkv", "token_embd", "output"}) {
        SCOPED_TRACE(name);
        ASSERT_NO_FATAL_FAILURE(write_tensor(name + ".weight", GGUF_TYPE_Q3_K, 256, 4, bytes));
        const auto loaded = get_gguf_data(m_path);
        const auto& source = std::get<1>(loaded).at(name + ".weight");
        const auto unpacked = unpack_gguf_weight(source);
        const auto& weights = unpacked.weight;
        const auto& scales = unpacked.scales;
        const auto storage = name == "token_embd" ? ov::element::i4 : ov::element::u3;
        ASSERT_EQ(weights.get_element_type(), storage);
        EXPECT_EQ(weights.get_shape(), (ov::Shape{4, 256}));
        EXPECT_EQ(weights.get_byte_size(), storage == ov::element::i4 ? 512 : 384);
        EXPECT_EQ(scales.get_shape(), (ov::Shape{4, 16}));
        EXPECT_FALSE(unpacked.zero_point);
        const auto node = make_weight_node(unpacked, GGUF_TYPE_Q3_K);
        const auto model = std::make_shared<ov::Model>(ov::OutputVector{node}, ov::ParameterVector{});
        const auto output = run_on_cpu(model, {});
        ASSERT_EQ(output.get_size(), reference.size());
        for (size_t i = 0; i < reference.size(); ++i)
            EXPECT_NEAR(output.data<const float>()[i], reference[i], 3e-3f);
        size_t offset = 0;
        for (const auto& [start, stop] : {std::pair<int64_t, int64_t>{0, 2}, {2, 3}, {3, 4}}) {
            const auto bound = [](int64_t value) {
                return ov::op::v0::Constant::create(ov::element::i64, {1}, {value});
            };
            const auto rows = std::make_shared<ov::op::v8::Slice>(std::make_shared<GGUFConstant>(source),
                                                                  bound(start),
                                                                  bound(stop),
                                                                  bound(1),
                                                                  bound(0));
            const auto split_model = std::make_shared<ov::Model>(ov::OutputVector{rows}, ov::ParameterVector{});
            ASSERT_TRUE(pass::MaterializeGGUFWeights().run_on_model(split_model));
            EXPECT_EQ(count_ops_of_type<ov::op::v8::Slice>(split_model), 0);
            bool packed = false;
            for (const auto& op : split_model->get_ordered_ops())
                if (const auto constant = ov::as_type_ptr<ov::op::v0::Constant>(op))
                    packed |= constant->get_element_type() == storage;
            EXPECT_TRUE(packed);
            const auto split_output = run_on_cpu(split_model, {});
            ASSERT_EQ(split_output.get_size(), static_cast<size_t>(stop - start) * 256);
            for (size_t i = 0; i < split_output.get_size(); ++i)
                EXPECT_NEAR(split_output.data<const float>()[i], reference[offset + i], 3e-3f);
            offset += split_output.get_size();
        }
        EXPECT_EQ(offset, reference.size());
    }
}

TEST_F(GGUFParser, Q2_0KeepsIntegerZeroPointsForAllWeightNames) {
    const auto bytes = load_npy<uint8_t>("q2_0_qbytes");
    const auto reference = load_npy<float>("q2_0_deq");
    for (const std::string name : {"blk.0.attn_q", "token_embd", "output"}) {
        SCOPED_TRACE(name);
        ASSERT_NO_FATAL_FAILURE(write_tensor(name + ".weight", GGUF_TYPE_Q2_0, 256, 4, bytes));
        const auto unpacked = unpack_gguf_weight(std::get<1>(get_gguf_data(m_path)).at(name + ".weight"));
        const auto& weights = unpacked.weight;
        const auto& scales = unpacked.scales;
        const auto& zp = unpacked.zero_point;
        ASSERT_EQ(zp.get_element_type(), ov::element::u8);
        ASSERT_EQ(zp.get_shape(), (ov::Shape{4, 4}));
        for (size_t i = 0; i < zp.get_size(); ++i) {
            EXPECT_EQ(zp.data<uint8_t>()[i], 1);
        }
        const auto node = make_weight_node({weights, scales, zp}, GGUF_TYPE_Q2_0, name);
        const auto model = std::make_shared<ov::Model>(ov::OutputVector{node}, ov::ParameterVector{});
        const auto output = run_on_cpu(model, {});
        ASSERT_EQ(output.get_size(), reference.size());
        for (size_t i = 0; i < reference.size(); ++i) {
            EXPECT_FLOAT_EQ(output.data<float>()[i], reference[i]);
        }
    }
}

TEST_F(GGUFParser, PrismTernaryFormatsMatchGgmlIncludingLegacyGroup128) {
    for (const auto& [stem, file_type, expected_type] : {std::tuple{"pq2_0", GGUF_TYPE_PQ2_0, GGUF_TYPE_PQ2_0},
                                                         std::tuple{"ptq1_0", GGUF_TYPE_PTQ1_0, GGUF_TYPE_PTQ1_0},
                                                         std::tuple{"pq2_0", GGUF_TYPE_Q2_0, GGUF_TYPE_PQ2_0}}) {
        SCOPED_TRACE(stem);
        const auto bytes = load_npy<uint8_t>(std::string(stem) + "_qbytes");
        const auto reference = load_npy<float>(std::string(stem) + "_deq");
        ASSERT_NO_FATAL_FAILURE(write_tensor("token_embd.weight", file_type, 256, 4, bytes));
        const auto loaded = get_gguf_data(m_path);
        const auto& source = std::get<1>(loaded).at("token_embd.weight");
        EXPECT_EQ(source.qtype, expected_type);
        const auto unpacked = unpack_gguf_weight(source);
        EXPECT_EQ(unpacked.scales.get_shape(), (ov::Shape{4, 2}));
        const auto node = make_weight_node(unpacked, expected_type, "token_embd");
        const auto model = std::make_shared<ov::Model>(ov::OutputVector{node}, ov::ParameterVector{});
        const auto output = run_on_cpu(model, {});
        ASSERT_EQ(output.get_size(), reference.size());
        for (size_t i = 0; i < reference.size(); ++i)
            EXPECT_FLOAT_EQ(output.data<const float>()[i], reference[i]);
    }
}

TEST(GGUFHadamardMetadata, RejectsInvalidBlocksWidthsAndUnusedWeights) {
    GgufWeightTable weights{{"output.weight", ov::Tensor(ov::element::f32, {4, 16})},
                            {"token_embd.weight", ov::Tensor(ov::element::f32, {4, 12})}};
    const auto scalar = [](uint32_t value) {
        ov::Tensor tensor(ov::element::u32, {});
        *tensor.data<uint32_t>() = value;
        return tensor;
    };
    const std::string p = "prism.hadamard.";
    std::map<std::string, GGUFMetaData> config{{p + "version", scalar(1)},
                                               {p + "block_size", scalar(8)},
                                               {p + "transform", std::string("normalized-sylvester-walsh-hadamard")},
                                               {p + "axis", std::string("input-last-dimension")},
                                               {p + "sign_mode", std::string("identity")},
                                               {p + "weight_names", std::vector<std::string>{"output.weight"}}};
    for (uint32_t block : {0, 3, 8192}) {
        auto invalid = config;
        invalid[p + "block_size"] = scalar(block);
        ov::frontend::gguf::GraphEmitter emitter(weights, "qwen35");
        EXPECT_ANY_THROW(emitter.configure_hadamard(invalid));
    }
    auto inverse = config;
    inverse[p + "inverse_weight_names"] = std::vector<std::string>{"token_embd.weight"};
    ov::frontend::gguf::GraphEmitter bad_inverse(weights, "qwen35");
    EXPECT_ANY_THROW(bad_inverse.configure_hadamard(inverse));
    ov::frontend::gguf::GraphEmitter unused(weights, "qwen35");
    ASSERT_NO_THROW(unused.configure_hadamard(config));
    EXPECT_ANY_THROW(unused.validate_hadamard());

    auto empty = config;
    empty[p + "weight_names"] = std::vector<std::string>{};
    ov::frontend::gguf::GraphEmitter untied(weights, "qwen35");
    EXPECT_ANY_THROW(untied.configure_hadamard(empty));
    auto inverse_only = empty;
    inverse_only[p + "inverse_weight_names"] = std::vector<std::string>{"token_embd.weight"};
    GgufWeightTable draft_weights{{"output.weight", ov::Tensor(ov::element::f32, {4, 16})},
                                  {"token_embd.weight", ov::Tensor(ov::element::f32, {4, 16})}};
    ov::frontend::gguf::GraphEmitter full_checkpoint(draft_weights, "qwen35");
    EXPECT_ANY_THROW(full_checkpoint.configure_hadamard(inverse_only));
    ov::frontend::gguf::GraphEmitter filtered_draft(draft_weights, "qwen35");
    EXPECT_NO_THROW(filtered_draft.configure_hadamard(inverse_only, true));

    // A filtered MTP draft of a tied v2 checkpoint keeps only the latent embedding, which is also its LM head.
    GgufWeightTable tied_weights{{"token_embd.weight", ov::Tensor(ov::element::f32, {4, 16})}};
    auto tied = empty;
    tied[p + "version"] = scalar(2);
    tied[p + "tied_output"] = [] {
        ov::Tensor tensor(ov::element::boolean, {});
        *tensor.data<char>() = 1;
        return tensor;
    }();
    tied[p + "inverse_weight_names"] = std::vector<std::string>{"token_embd.weight"};
    ov::frontend::gguf::GraphEmitter draft(tied_weights, "qwen35");
    ASSERT_NO_THROW(draft.configure_hadamard(tied));
    EXPECT_ANY_THROW(draft.validate_hadamard());
}

// Q4_K uses an integer zero-point by default and the faithful f16 one under OV_GGUF_Q4_K_ZP_F16,
// for language and projector models alike.
TEST_F(GGUFParser, Q4KZeroPointModeAppliesToLanguageAndProjectorModels) {
    const auto bytes = load_npy<uint8_t>("q4_k_qbytes");
    const auto reference = load_npy<float>("q4_k_deq");
    const auto expected_zp = gguf_zero_point_type("v.blk.0.attn_q.weight", GGUF_TYPE_Q4_K);
    // The integer zero-point requantizes each group onto a u4 grid: up to half a step of error (~0.04 here).
    const float tolerance = expected_zp == ov::element::f16 ? 3e-3f : 5e-2f;
    for (const std::string architecture : {"clip", "qwen35", "qwen35moe", "gemma4", "muse-glimmer", ""}) {
        SCOPED_TRACE(architecture);
        ASSERT_NO_FATAL_FAILURE(write_tensor("v.blk.0.attn_q.weight", GGUF_TYPE_Q4_K, 256, 4, bytes, architecture));
        const auto unpacked = unpack_gguf_weight(std::get<1>(get_gguf_data(m_path)).at("v.blk.0.attn_q.weight"));
        ASSERT_EQ(unpacked.zero_point.get_element_type(), expected_zp);
        const auto node = make_weight_node(unpacked, GGUF_TYPE_Q4_K, "v.blk.0.attn_q.weight");
        const auto model = std::make_shared<ov::Model>(ov::OutputVector{node}, ov::ParameterVector{});
        const auto output = run_on_cpu(model, {});
        ASSERT_EQ(output.get_size(), reference.size());
        for (size_t i = 0; i < reference.size(); ++i)
            EXPECT_NEAR(output.data<float>()[i], reference[i], tolerance);
    }
}

TEST_F(GGUFParser, AcceptsEmptyQuantizedTensors) {
    constexpr std::array types{
        std::pair{"Q4_0", GGUF_TYPE_Q4_0},
        std::pair{"Q4_1", GGUF_TYPE_Q4_1},
        std::pair{"Q5_0", GGUF_TYPE_Q5_0},
        std::pair{"Q5_1", GGUF_TYPE_Q5_1},
        std::pair{"Q8_0", GGUF_TYPE_Q8_0},
        std::pair{"Q8_1", GGUF_TYPE_Q8_1},
        std::pair{"Q2_K", GGUF_TYPE_Q2_K},
        std::pair{"Q2_0", GGUF_TYPE_Q2_0},
        std::pair{"Q3_K", GGUF_TYPE_Q3_K},
        std::pair{"Q4_K", GGUF_TYPE_Q4_K},
        std::pair{"Q5_K", GGUF_TYPE_Q5_K},
        std::pair{"Q6_K", GGUF_TYPE_Q6_K},
        std::pair{"Q8_K", GGUF_TYPE_Q8_K},
    };
    for (const auto& [name, type] : types) {
        SCOPED_TRACE(name);
        ASSERT_NO_FATAL_FAILURE(write_tensor("empty.weight", type, 0, 2));
        const auto unpacked = unpack_gguf_weight(std::get<1>(get_gguf_data(m_path)).at("empty.weight"));
        EXPECT_EQ(unpacked.weight.get_shape(), (ov::Shape{2, 0}));
        EXPECT_EQ(unpacked.scales.get_shape(), (ov::Shape{2, 0}));
        for (const auto& tensor : {unpacked.weight, unpacked.scales, unpacked.zero_point}) {
            if (tensor) {
                EXPECT_EQ(tensor.get_size(), 0);
            }
        }
    }
}

TEST_F(GGUFParser, RejectsMXFP4WithZeroColumns) {
    ASSERT_NO_FATAL_FAILURE(write_tensor("empty.weight", GGUF_TYPE_MXFP4, 0, 2));
    try {
        get_gguf_data(m_path);
        FAIL() << "MXFP4 with zero columns must be rejected";
    } catch (const ov::Exception& e) {
        EXPECT_NE(std::string(e.what()).find("zero-sized dimension"), std::string::npos);
    }
}

class GGUFShards : public ::testing::Test {
protected:
    void SetUp() override {
        m_base = ov::test::utils::generateTestFilePrefix();
    }

    void TearDown() override {
        for (const auto& path : m_paths) {
            if (std::filesystem::exists(path)) {
                EXPECT_TRUE(std::filesystem::is_regular_file(path)) << path;
                std::filesystem::remove(path);
            }
        }
    }

    std::string path(size_t index) const {
        return m_base + "-0000" + std::to_string(index + 1) + "-of-00002.gguf";
    }

    void write_shard(size_t index,
                     uint16_t number,
                     uint16_t count = 2,
                     int32_t total = 2,
                     const std::string& name = {},
                     const std::string& architecture = {}) {
        GgufWriter writer;
        writer.kv_u16("split.no", number);
        writer.kv_u16("split.count", count);
        writer.kv_i32("split.tensors.count", total);
        if (index == 0 || !architecture.empty()) {
            writer.kv_str("general.architecture", architecture.empty() ? "qwen3" : architecture);
        }
        writer.tensor(name.empty() ? "weight" + std::to_string(index) + ".weight" : name,
                      {2},
                      {float(index + 1), float(index + 2)});
        const auto file = path(index);
        m_paths.push_back(file);
        ASSERT_TRUE(writer.write(file));
    }

    std::string m_base;
    std::vector<std::filesystem::path> m_paths;
};

TEST_F(GGUFShards, DiscoversSiblingsFromEitherShardAndKeepsMappingsAlive) {
    ASSERT_NO_FATAL_FAILURE(write_shard(0, 0));
    ASSERT_NO_FATAL_FAILURE(write_shard(1, 1));
    ov::frontend::gguf::GgufWeight retained;
    for (size_t index : {0, 1}) {
        const auto loaded = get_gguf_data(path(index));
        EXPECT_EQ(std::get<2>(loaded).size(), 2);
        EXPECT_EQ(std::get<std::string>(std::get<0>(loaded).at("general.architecture")), "qwen3");
        const auto& arrays = std::get<1>(loaded);
        ASSERT_EQ(arrays.size(), 2);
        EXPECT_FLOAT_EQ(arrays.at("weight0.weight").data.data<const float>()[0], 1.f);
        EXPECT_FLOAT_EQ(arrays.at("weight1.weight").data.data<const float>()[0], 2.f);
        retained = arrays.at("weight1.weight");
    }
    EXPECT_FLOAT_EQ(retained.data.data<const float>()[1], 3.f);
}

TEST_F(GGUFShards, ExplicitListAllowsRenamedFilesInDifferentDirectoriesAndReversedOrder) {
    ASSERT_NO_FATAL_FAILURE(write_shard(0, 0));
    ASSERT_NO_FATAL_FAILURE(write_shard(1, 1));
    const auto renamed =
        (std::filesystem::temp_directory_path() / (std::filesystem::path(m_base).filename().string() + "_renamed.gguf"))
            .string();
    m_paths.push_back(renamed);
    ASSERT_TRUE(std::filesystem::copy_file(path(1), renamed));
    const auto loaded = get_gguf_data(std::vector<std::filesystem::path>{renamed, path(0)});
    EXPECT_EQ(std::get<1>(loaded).size(), 2);
    EXPECT_EQ(std::get<std::string>(std::get<0>(loaded).at("general.architecture")), "qwen3");
    OV_EXPECT_THROW(get_gguf_data(renamed), ov::Exception, testing::HasSubstr("explicit list"));
}

TEST_F(GGUFShards, LegacyGroup128PackingMatchesMergedFileAcrossShards) {
    const auto oracle_bytes = load_npy<uint8_t>("pq2_0_qbytes");
    const auto oracle_values = load_npy<float>("pq2_0_deq");
    ASSERT_GE(oracle_bytes.size(), 34);
    ASSERT_GE(oracle_values.size(), 128);
    const std::vector<uint8_t> block(oracle_bytes.begin(), oracle_bytes.begin() + 34);
    std::vector<uint8_t> large;
    for (size_t i = 0; i < 16; ++i) {
        large.insert(large.end(), block.begin(), block.end());
    }
    const auto merged_path = m_base + ".gguf";
    m_paths.push_back(merged_path);
    for (bool ambiguous_first : {false, true}) {
        SCOPED_TRACE(ambiguous_first);
        GgufWriter merged;
        for (size_t index : {0, 1}) {
            GgufWriter shard;
            shard.kv_u16("split.no", static_cast<uint16_t>(index));
            shard.kv_u16("split.count", 2);
            shard.kv_i32("split.tensors.count", 2);
            const bool ambiguous = (index == 0) == ambiguous_first;
            const auto name = ambiguous ? "small.weight" : "large.weight";
            const std::vector<uint64_t> dims{128, ambiguous ? 1u : 16u};
            const auto& data = ambiguous ? block : large;
            shard.raw_tensor(name, dims, GGUF_TYPE_Q2_0, data);
            merged.raw_tensor(name, dims, GGUF_TYPE_Q2_0, data);
            m_paths.push_back(path(index));
            ASSERT_TRUE(shard.write(path(index)));
        }
        ASSERT_TRUE(merged.write(merged_path));
        const auto reference = get_gguf_data(merged_path);
        for (const auto& loaded : {get_gguf_data(path(0)),
                                   get_gguf_data(path(1)),
                                   get_gguf_data(std::vector<std::filesystem::path>{path(1), path(0)})}) {
            for (const std::string stem : {"small", "large"}) {
                const auto& source = std::get<1>(loaded).at(stem + ".weight");
                EXPECT_EQ(source.qtype, GGUF_TYPE_PQ2_0);
                auto actual = unpack_gguf_weight(source);
                auto expected = unpack_gguf_weight(std::get<1>(reference).at(stem + ".weight"));
                for (const auto& [lhs, rhs] : {std::pair{actual.weight, expected.weight},
                                               std::pair{actual.scales, expected.scales},
                                               std::pair{actual.zero_point, expected.zero_point}}) {
                    ASSERT_EQ(lhs.get_element_type(), rhs.get_element_type());
                    ASSERT_EQ(lhs.get_shape(), rhs.get_shape());
                    EXPECT_EQ(std::memcmp(lhs.data(), rhs.data(), lhs.get_byte_size()), 0);
                }
                const auto node = make_weight_node(actual, GGUF_TYPE_PQ2_0);
                const auto model = std::make_shared<ov::Model>(ov::OutputVector{node}, ov::ParameterVector{});
                const auto output = run_on_cpu(model, {});
                for (size_t i = 0; i < output.get_size(); ++i) {
                    EXPECT_FLOAT_EQ(output.data<float>()[i], oracle_values[i % 128]);
                }
            }
        }
    }
}

TEST_F(GGUFShards, ReportsMissingSibling) {
    ASSERT_NO_FATAL_FAILURE(write_shard(0, 0));
    OV_EXPECT_THROW(get_gguf_data(path(0)), ov::Exception, testing::HasSubstr("missing GGUF shard"));
}

TEST_F(GGUFShards, RejectsIncompleteExplicitList) {
    ASSERT_NO_FATAL_FAILURE(write_shard(0, 0));
    OV_EXPECT_THROW(get_gguf_data(std::vector<std::filesystem::path>{path(0)}),
                    ov::Exception,
                    testing::HasSubstr("expected 2 GGUF shards"));
    ov::frontend::gguf::FrontEnd frontend;
    OV_EXPECT_THROW(frontend.load(std::vector<std::string>{path(0)}),
                    ov::Exception,
                    testing::HasSubstr("expected 2 GGUF shards"));
}

TEST_F(GGUFShards, RejectsDuplicateShardIndices) {
    ASSERT_NO_FATAL_FAILURE(write_shard(0, 0));
    ASSERT_NO_FATAL_FAILURE(write_shard(1, 0));
    OV_EXPECT_THROW(get_gguf_data(std::vector<std::filesystem::path>{path(0), path(1)}),
                    ov::Exception,
                    testing::HasSubstr("duplicate GGUF shard index"));
    OV_EXPECT_THROW(get_gguf_data(path(0)), ov::Exception, testing::HasSubstr("split.no does not match"));
}

TEST_F(GGUFShards, RejectsInconsistentShardCounts) {
    ASSERT_NO_FATAL_FAILURE(write_shard(0, 0));
    ASSERT_NO_FATAL_FAILURE(write_shard(1, 1, 3));
    OV_EXPECT_THROW(get_gguf_data(path(0)), ov::Exception, testing::HasSubstr("inconsistent split.count"));
}

TEST_F(GGUFShards, RejectsInconsistentTensorCounts) {
    ASSERT_NO_FATAL_FAILURE(write_shard(0, 0));
    ASSERT_NO_FATAL_FAILURE(write_shard(1, 1, 2, 3));
    OV_EXPECT_THROW(get_gguf_data(path(0)), ov::Exception, testing::HasSubstr("inconsistent split.tensors.count"));
}

TEST_F(GGUFShards, RejectsMissingTensors) {
    ASSERT_NO_FATAL_FAILURE(write_shard(0, 0, 2, 3));
    ASSERT_NO_FATAL_FAILURE(write_shard(1, 1, 2, 3));
    OV_EXPECT_THROW(get_gguf_data(path(0)), ov::Exception, testing::HasSubstr("declares 3 tensors, found 2"));
}

TEST_F(GGUFShards, RejectsDuplicateTensorNames) {
    ASSERT_NO_FATAL_FAILURE(write_shard(0, 0));
    ASSERT_NO_FATAL_FAILURE(write_shard(1, 1, 2, 2, "weight0.weight"));
    OV_EXPECT_THROW(get_gguf_data(path(0)), ov::Exception, testing::HasSubstr("duplicate tensor name"));
}

TEST_F(GGUFShards, RejectsConflictingModelMetadata) {
    ASSERT_NO_FATAL_FAILURE(write_shard(0, 0));
    ASSERT_NO_FATAL_FAILURE(write_shard(1, 1, 2, 2, {}, "llama"));
    OV_EXPECT_THROW(get_gguf_data(path(0)), ov::Exception, testing::HasSubstr("inconsistent metadata"));
}

TEST_F(GGUFShards, ComparesRepeatedNumericAndStringArrayMetadata) {
    for (size_t index : {0, 1}) {
        GgufWriter writer;
        writer.kv_u16("split.no", static_cast<uint16_t>(index));
        writer.kv_u16("split.count", 2);
        writer.kv_i32("split.tensors.count", 2);
        writer.kv_str("general.architecture", "qwen3");
        writer.kv_f32("test.scalar", 1.5f);
        writer.kv_u32_array("test.array", {1, 2});
        writer.kv_u32_array("test.empty", {});
        writer.kv_str_array("test.strings", {"one", "two"});
        writer.tensor("weight" + std::to_string(index), {2});
        m_paths.push_back(path(index));
        ASSERT_TRUE(writer.write(path(index)));
    }
    EXPECT_EQ(std::get<1>(get_gguf_data(path(0))).size(), 2);
}

TEST_F(GGUFShards, RejectsConflictingNumericMetadata) {
    enum class Difference { ScalarValue, ScalarType, ArrayValue, ArrayType, ArrayShape };
    for (auto difference : {Difference::ScalarValue,
                            Difference::ScalarType,
                            Difference::ArrayValue,
                            Difference::ArrayType,
                            Difference::ArrayShape}) {
        SCOPED_TRACE(static_cast<int>(difference));
        for (size_t index : {0, 1}) {
            GgufWriter writer;
            writer.kv_u16("split.no", static_cast<uint16_t>(index));
            writer.kv_u16("split.count", 2);
            writer.kv_i32("split.tensors.count", 2);
            writer.kv_str("general.architecture", "qwen3");
            if (index == 1 && difference == Difference::ScalarType) {
                writer.kv_u32("test.scalar", 1);
            } else {
                writer.kv_f32("test.scalar", index == 1 && difference == Difference::ScalarValue ? 2.f : 1.f);
            }
            if (index == 1 && difference == Difference::ArrayType) {
                writer.kv_u16_array("test.array", {1, 2});
            } else {
                std::vector<uint32_t> values{1, 2};
                if (index == 1 && difference == Difference::ArrayValue) {
                    values[1] = 3;
                } else if (index == 1 && difference == Difference::ArrayShape) {
                    values.resize(1);
                }
                writer.kv_u32_array("test.array", values);
            }
            writer.tensor("weight" + std::to_string(index), {2});
            m_paths.push_back(path(index));
            ASSERT_TRUE(writer.write(path(index)));
        }
        OV_EXPECT_THROW(get_gguf_data(path(0)), ov::Exception, testing::HasSubstr("inconsistent metadata"));
    }
}

TEST_F(GGUFShards, RejectsOutOfRangeShardNumber) {
    ASSERT_NO_FATAL_FAILURE(write_shard(0, 2));
    OV_EXPECT_THROW(get_gguf_data(path(0)), ov::Exception, testing::HasSubstr("split.no is out of range"));
}

TEST_F(GGUFShards, RejectsInvalidSplitMetadataType) {
    GgufWriter writer;
    writer.kv_u32("split.count", 2);
    m_paths.push_back(path(0));
    ASSERT_TRUE(writer.write(path(0)));
    OV_EXPECT_THROW(get_gguf_data(path(0)), ov::Exception, testing::HasSubstr("split.count"));
}

TEST_F(GGUFShards, RejectsNegativeTensorCountAndArraySplitMetadata) {
    ASSERT_NO_FATAL_FAILURE(write_shard(0, 0, 2, -1));
    ASSERT_NO_FATAL_FAILURE(write_shard(1, 1, 2, -1));
    OV_EXPECT_THROW(get_gguf_data(path(0)), ov::Exception, testing::HasSubstr("must be nonnegative"));
    GgufWriter invalid;
    invalid.kv_u16("split.count", 2);
    invalid.kv_u16_array("split.no", {0});
    ASSERT_TRUE(invalid.write(path(0)));
    OV_EXPECT_THROW(get_gguf_data(path(0)), ov::Exception, testing::HasSubstr("must be a scalar"));
}

TEST_F(GGUFShards, AcceptsMetadataOnlyFirstShard) {
    GgufWriter writer;
    writer.kv_str("general.architecture", "qwen3");
    writer.kv_u16("split.no", 0);
    writer.kv_u16("split.count", 2);
    writer.kv_i32("split.tensors.count", 1);
    m_paths.push_back(path(0));
    ASSERT_TRUE(writer.write(path(0)));
    ASSERT_NO_FATAL_FAILURE(write_shard(1, 1, 2, 1));
    const auto loaded = get_gguf_data(path(1));
    EXPECT_EQ(std::get<1>(loaded).size(), 1);
    EXPECT_EQ(std::get<std::string>(std::get<0>(loaded).at("general.architecture")), "qwen3");
}

TEST_F(GGUFShards, AcceptsSingleShardAndMergedSplitMetadata) {
    ASSERT_NO_FATAL_FAILURE(write_shard(0, 0, 1, 1));
    EXPECT_EQ(std::get<1>(get_gguf_data(path(0))).size(), 1);
    ASSERT_NO_FATAL_FAILURE(write_shard(0, 0, 0, 1));
    EXPECT_EQ(std::get<1>(get_gguf_data(path(0))).size(), 1);
}

TEST_F(GGUFShards, RejectsUnrelatedModelsAndEmptyLists) {
    GgufWriter writer;
    writer.tensor("weight", {1}, {1.f});
    for (size_t index : {0, 1}) {
        m_paths.push_back(path(index));
        ASSERT_TRUE(writer.write(path(index)));
    }
    OV_EXPECT_THROW(get_gguf_data(std::vector<std::filesystem::path>{path(0), path(1)}),
                    ov::Exception,
                    testing::HasSubstr("one split GGUF model"));
    OV_EXPECT_THROW(get_gguf_data(std::vector<std::filesystem::path>{}), ov::Exception, testing::HasSubstr("empty"));
}

TEST_F(GGUFShards, FrontendConvertsTheSameConstantsFromSingleFileAndShardInputs) {
    GgufWriter complete;
    GgufWriter first;
    GgufWriter second;
    for (auto* writer : {&complete, &first}) {
        writer->kv_str("general.architecture", "qwen3");
        writer->kv_u32("qwen3.block_count", 1);
        writer->kv_u32("qwen3.embedding_length", 8);
        writer->kv_u32("qwen3.attention.head_count", 2);
        writer->kv_u32("qwen3.attention.head_count_kv", 1);
        writer->kv_u32("qwen3.rope.dimension_count", 4);
        writer->kv_u32("qwen3.context_length", 32);
        writer->kv_f32("qwen3.attention.layer_norm_rms_epsilon", 1e-5f);
    }
    const std::vector<std::pair<std::string, std::vector<uint64_t>>> tensors{
        {"token_embd.weight", {8, 16}},
        {"output_norm.weight", {8}},
        {"blk.0.attn_norm.weight", {8}},
        {"blk.0.attn_q.weight", {8, 8}},
        {"blk.0.attn_k.weight", {8, 4}},
        {"blk.0.attn_v.weight", {8, 4}},
        {"blk.0.attn_output.weight", {8, 8}},
        {"blk.0.attn_q_norm.weight", {4}},
        {"blk.0.attn_k_norm.weight", {4}},
        {"blk.0.ffn_norm.weight", {8}},
        {"blk.0.ffn_gate.weight", {8, 12}},
        {"blk.0.ffn_up.weight", {8, 12}},
        {"blk.0.ffn_down.weight", {12, 8}},
    };
    size_t i = 0;
    for (auto* writer : {&first, &second}) {
        writer->kv_u16("split.no", static_cast<uint16_t>(i++));
        writer->kv_u16("split.count", 2);
        writer->kv_i32("split.tensors.count", static_cast<int32_t>(tensors.size()));
    }
    i = 0;
    for (const auto& [name, shape] : tensors) {
        const auto norm = name.find("norm") != std::string::npos;
        complete.filled_tensor(name, shape, norm);
        (i++ % 2 == 0 ? first : second).filled_tensor(name, shape, norm);
    }
    const auto reference_path = m_base + ".gguf";
    m_paths = {reference_path, path(0), path(1)};
    ASSERT_TRUE(complete.write(reference_path));
    ASSERT_TRUE(first.write(path(0)));
    ASSERT_TRUE(second.write(path(1)));
    ov::frontend::gguf::FrontEnd frontend;
    const auto reference = frontend.convert(frontend.load(reference_path));
    auto comparator = FunctionsComparator::with_default();
    comparator.enable(FunctionsComparator::CONST_VALUES).enable(FunctionsComparator::ATTRIBUTES);
    const std::vector<ov::AnyVector> representations{
        {path(0), true},
        {path(1)},
        {std::vector<std::string>{path(1), path(0)}, true},
        {path(0), path(1)},
        {std::vector<std::filesystem::path>{path(1), path(0)}},
    };
    for (const auto& representation : representations) {
        EXPECT_TRUE(frontend.supported(representation));
        const auto model = frontend.convert(frontend.load(representation));
        EXPECT_EQ(model->get_ordered_ops().size(), reference->get_ordered_ops().size());
        const auto comparison = comparator.compare(model, reference);
        EXPECT_TRUE(comparison.valid) << comparison.message;
    }
    auto unicode_prefix = ov::util::make_path(m_base);
    unicode_prefix += ov::util::make_path(reinterpret_cast<const char*>(u8"_模型_żółć"));
    const auto unicode_first =
        std::filesystem::path(unicode_prefix.native() + std::filesystem::path("-00001-of-00002.gguf").native());
    const auto unicode_second =
        std::filesystem::path(unicode_prefix.native() + std::filesystem::path("-00002-of-00002.gguf").native());
    const auto unicode_single =
        std::filesystem::path(unicode_prefix.native() + std::filesystem::path(".gguf").native());
    std::filesystem::rename(path(0), unicode_first);
    std::filesystem::rename(path(1), unicode_second);
    std::filesystem::rename(reference_path, unicode_single);
    m_paths.insert(m_paths.end(), {unicode_first, unicode_second, unicode_single});
    for (const ov::Any& representation : {ov::Any(unicode_first),
                                          ov::Any(unicode_second),
                                          ov::Any(unicode_single),
                                          ov::Any(std::vector<std::filesystem::path>{unicode_second, unicode_first})}) {
        EXPECT_TRUE(frontend.supported(representation));
        const auto comparison = comparator.compare(frontend.convert(frontend.load(representation)), reference);
        EXPECT_TRUE(comparison.valid) << comparison.message;
    }
    EXPECT_FALSE(frontend.supported(std::vector<std::string>{}));
    EXPECT_FALSE(frontend.supported(std::vector<std::string>{path(0), m_base + "_missing.gguf"}));
}

}  // namespace
