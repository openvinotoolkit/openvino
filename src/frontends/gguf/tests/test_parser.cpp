// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <set>
#include <sstream>
#include <tuple>
#include <utility>
#include <pugixml.hpp>

#include "builder/graph_emitter.hpp"
#include "builder/arch_registry.hpp"
#include "builder/gguf_builder.hpp"
#include "op_table.hpp"
#include "transformations/common_optimizations/convert_gguf_weights.hpp"
#include "builder/gguf_builder_decoder.hpp"
#include "common_test_utils/common_utils.hpp"
#include "common_test_utils/graph_comparator.hpp"
#include "common_test_utils/ov_test_utils.hpp"
#include "common_test_utils/test_assertions.hpp"
#include "gguf_writer.hpp"
#include "helper_ops/gguf_constant.hpp"
#include "op_test_utils.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/frontend/gguf/frontend.hpp"
#include "openvino/core/type/float16.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/gated_delta_net.hpp"
#include "openvino/op/if.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/swish.hpp"
#include "openvino/pass/serialize.hpp"
#include "openvino/runtime/properties.hpp"
#include "openvino/util/hash_util.hpp"
#include "ov_ops/fully_connected_compressed.hpp"
#include "ov_ops/gather_compressed.hpp"
#include "openvino/op/slice.hpp"
#include "pass/materialize_weights.hpp"
#include "quant/weights.hpp"
#include "transformations/utils/gguf_weights.hpp"

using namespace ov_gguf_test;

namespace {

#if defined(GGUF_GPU_NATIVE_TESTS) || defined(GGUF_GPU_RAW_OCL_TESTS)
class GgufScopedEnvironment {
public:
    GgufScopedEnvironment(const char* name, const char* value) : name(name) {
        if (const char* previous = std::getenv(name)) {
            had_previous = true;
            previous_value = previous;
        }
        set(value);
    }

    ~GgufScopedEnvironment() {
        set(had_previous ? previous_value.c_str() : nullptr);
    }

    GgufScopedEnvironment(const GgufScopedEnvironment&) = delete;
    GgufScopedEnvironment& operator=(const GgufScopedEnvironment&) = delete;

private:
    void set(const char* value) {
#ifdef _WIN32
        _putenv_s(name, value ? value : "");
#else
        if (value)
            ::setenv(name, value, 1);
        else
            ::unsetenv(name);
#endif
    }

    const char* name;
    std::string previous_value;
    bool had_previous = false;
};
#endif

struct GgufRawFormat {
    const char* name;
    GgufTensorType type;
};

const std::array<GgufRawFormat, 11> kRawFormats{{
    {"q4_k", GGUF_TYPE_Q4_K}, {"q5_k", GGUF_TYPE_Q5_K},
    {"q6_k", GGUF_TYPE_Q6_K}, {"q8_0", GGUF_TYPE_Q8_0},
    {"q4_0", GGUF_TYPE_Q4_0}, {"q4_1", GGUF_TYPE_Q4_1},
    {"q3_k", GGUF_TYPE_Q3_K}, {"iq2_xs", GGUF_TYPE_IQ2_XS},
    {"iq2_s", GGUF_TYPE_IQ2_S}, {"iq3_xxs", GGUF_TYPE_IQ3_XXS},
    {"iq3_s", GGUF_TYPE_IQ3_S}}};

class GGUFParser : public ::testing::Test {
protected:
    void SetUp() override {
        m_path = ov::test::utils::generateTestFilePrefix() + ".gguf";
    }

    void TearDown() override {
        ov::test::utils::removeFile(m_path);
        ov::test::utils::removeFile(m_path + ".xml");
        ov::test::utils::removeFile(m_path + ".bin");
        std::filesystem::remove(ov::util::make_path(m_path + "_\u6a21\u578b_\u017c\u00f3\u0142\u0107.gguf"));
        ov::test::utils::removeFile(m_path + ".unicode.xml");
        ov::test::utils::removeFile(m_path + ".unicode.bin");
    }

    // One tensor, no metadata. Dimensions use GGUF order (columns first).
    void write_tensor(const std::string& name,
                      GgufTensorType type,
                      uint64_t cols,
                      uint64_t rows,
                      const std::vector<uint8_t>& data = {},
                      const std::string& architecture = {},
                      const std::vector<uint64_t>& extra_dims = {},
                      uint64_t tensor_offset = 0) {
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
        put(tensor_offset);
        while (static_cast<size_t>(out.tellp()) % 32 != 0) {
            out.put('\0');
        }
        if (!data.empty()) {
            out.write(reinterpret_cast<const char*>(data.data()), data.size());
        }
        ASSERT_TRUE(out);
    }

    void serialize_ir(const std::shared_ptr<ov::Model>& model, std::ostream& xml, std::ostream& binary) {
        ov::pass::Serialize(xml, binary).run_on_model(model);
    }

    void serialize_ir(const std::shared_ptr<ov::Model>& model,
                      const std::string& xml_path,
                      const std::string& bin_path) {
        ov::pass::Serialize(xml_path, bin_path).run_on_model(model);
    }

    std::string m_path;
};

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

TEST_F(GGUFParser, RawFormatsPayloadAndOwnerOutliveParserResult) {
    for (const auto& format : kRawFormats) {
        SCOPED_TRACE(format.name);
        const auto bytes = load_npy<uint8_t>(std::string(format.name) + "_qbytes");
        ASSERT_NO_FATAL_FAILURE(write_tensor("blk.0.attn_q.weight", format.type, 256, 4, bytes));
        const GGUFLoadOptions unselected{format.type != GGUF_TYPE_Q4_K, format.type != GGUF_TYPE_Q5_K,
                                         format.type != GGUF_TYPE_Q6_K, format.type != GGUF_TYPE_Q8_0,
                                         format.type != GGUF_TYPE_Q4_0, format.type != GGUF_TYPE_Q4_1,
                                         format.type != GGUF_TYPE_Q3_K, format.type != GGUF_TYPE_IQ2_XS,
                                         format.type != GGUF_TYPE_IQ2_S, format.type != GGUF_TYPE_IQ3_XXS,
                                         format.type != GGUF_TYPE_IQ3_S};
        if (format.type == GGUF_TYPE_IQ2_XS || format.type == GGUF_TYPE_IQ2_S ||
            format.type == GGUF_TYPE_IQ3_XXS || format.type == GGUF_TYPE_IQ3_S) {
            const auto error = "unsupported non-quantized type " + std::to_string(format.type);
            OV_EXPECT_THROW(get_gguf_data(m_path), ov::Exception,
                            testing::HasSubstr(error));
            OV_EXPECT_THROW(get_gguf_data(m_path, GGUFLoadOptions{true}), ov::Exception,
                            testing::HasSubstr(error));
            OV_EXPECT_THROW(get_gguf_data(m_path, unselected), ov::Exception,
                            testing::HasSubstr(error));
        } else {
            const auto legacy = get_gguf_data(m_path);
            EXPECT_FALSE(unpack_gguf_weight(std::get<1>(legacy).at("blk.0.attn_q.weight"))
                             .weight.get_element_type().is_gguf_block());
            const auto original_option = get_gguf_data(m_path, GGUFLoadOptions{true});
            EXPECT_EQ(unpack_gguf_weight(std::get<1>(original_option).at("blk.0.attn_q.weight"))
                          .weight.get_element_type().is_gguf_block(),
                      format.type == GGUF_TYPE_Q4_K);
            const auto decomposed = get_gguf_data(m_path, unselected);
            EXPECT_FALSE(unpack_gguf_weight(std::get<1>(decomposed).at("blk.0.attn_q.weight"))
                             .weight.get_element_type().is_gguf_block());
        }
        const GGUFLoadOptions options{true, true, true, true, true, true, true, true, true, true, true};
        std::shared_ptr<ov::op::v0::Constant> constant;
        std::weak_ptr<ov::MappedMemory> owner;
        {
            const auto loaded = get_gguf_data(m_path, options);
            const auto& arrays = std::get<1>(loaded);
            ASSERT_EQ(arrays.size(), 1);
            const auto raw = unpack_gguf_weight(arrays.at("blk.0.attn_q.weight")).weight;
            ASSERT_EQ(raw.get_element_type(), gguf_raw_element_type(format.type));
            EXPECT_EQ(raw.get_shape(), (ov::Shape{4, 256}));
            ASSERT_EQ(raw.get_byte_size(), bytes.size());
            EXPECT_EQ(std::memcmp(raw.data(), bytes.data(), bytes.size()), 0);
            EXPECT_EQ(arrays.at("blk.0.attn_q.weight").qtype, format.type);
            owner = std::get<2>(loaded).at(0);
            constant = std::make_shared<ov::op::v0::Constant>(raw);
            EXPECT_EQ(constant->get_data_ptr(), raw.data());
        }
        EXPECT_FALSE(owner.expired());
        ASSERT_EQ(constant->get_byte_size(), bytes.size());
        EXPECT_EQ(std::memcmp(constant->get_data_ptr(), bytes.data(), bytes.size()), 0);
        constant.reset();
        EXPECT_TRUE(owner.expired());
    }
}

TEST_F(GGUFParser, Q4KRawIsOptInAndRejectsLegacyWeightGraph) {
    const auto bytes = load_npy<uint8_t>("q4_k_qbytes");
    ASSERT_NO_FATAL_FAILURE(write_tensor("blk.0.attn_q.weight", GGUF_TYPE_Q4_K, 256, 4, bytes));
    const auto legacy = get_gguf_data(m_path);
    const auto unpacked = unpack_gguf_weight(std::get<1>(legacy).at("blk.0.attn_q.weight"));
    EXPECT_EQ(unpacked.weight.get_element_type(), ov::element::u32);
    EXPECT_TRUE(unpacked.scales);
    EXPECT_TRUE(unpacked.zero_point);
    const auto loaded = get_gguf_data(std::vector<std::filesystem::path>{m_path}, GGUFLoadOptions{true});
    const auto raw = unpack_gguf_weight(std::get<1>(loaded).at("blk.0.attn_q.weight")).weight;
    OV_EXPECT_THROW(make_weight_node({raw, {}, {}}, GGUF_TYPE_Q4_K, "blk.0.attn_q"),
                    ov::Exception,
                    testing::HasSubstr("raw GGUF weights require a supported graph boundary"));
}

TEST_F(GGUFParser, Q4KExternalWeightIrRoundTrip) {
    const std::string name = "blk.0.attn_q.weight";
    const auto bytes = load_npy<uint8_t>("q4_k_qbytes");
    ASSERT_NO_FATAL_FAILURE(write_tensor(name, GGUF_TYPE_Q4_K, 256, 4, bytes));
    const auto loaded = get_gguf_data(m_path, GGUFLoadOptions{true});
    const auto weight = make_weight_node(std::get<1>(loaded).at(name));
    const auto model = std::make_shared<ov::Model>(ov::OutputVector{weight}, ov::ParameterVector{});
    const auto xml_path = m_path + ".xml";
    ASSERT_NO_THROW(serialize_ir(model, xml_path, m_path + ".bin"));

    const auto restored = ov::Core().read_model(xml_path);
    const auto constant = ov::as_type_ptr<ov::op::v0::Constant>(
        restored->get_results().at(0)->get_input_node_shared_ptr(0));
    ASSERT_TRUE(constant);
    const auto& info = constant->get_rt_info();
    const auto source = info.find("gguf_ext_source");
    ASSERT_NE(source, info.end());
    EXPECT_EQ(source->second.as<std::string>(), ov::util::path_to_string(std::filesystem::path(m_path).filename()));
    EXPECT_EQ(constant->get_element_type(), ov::element::gguf_q4_k);
    EXPECT_EQ(constant->get_shape(), (ov::Shape{4, 256}));
    ASSERT_EQ(constant->get_byte_size(), bytes.size());
    EXPECT_EQ(std::memcmp(constant->get_data_ptr(), bytes.data(), bytes.size()), 0);
}

TEST_F(GGUFParser, InternalCompressedOpsPublicIrRoundTrip) {
    const auto activation = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 256});
    const auto weights = ov::op::v0::Constant::create(ov::element::u8, {1, 256}, {0});
    const auto absent = ov::op::v0::Constant::create(ov::element::f32, {0}, {});
    const auto scale = ov::op::v0::Constant::create(ov::element::f32, {1}, {1});
    const auto zero_point = ov::op::v0::Constant::create(ov::element::f32, {1}, {0});
    const auto fc = std::make_shared<ov::op::internal::FullyConnectedCompressed>(
        activation, weights, absent, scale, zero_point, ov::element::f32);
    const auto indices = ov::op::v0::Constant::create(ov::element::i32, {1}, {0});
    const auto axis = ov::op::v0::Constant::create(ov::element::i64, {}, {0});
    const auto gather = std::make_shared<ov::op::internal::GatherCompressed>(
        weights, indices, axis, 0, scale, zero_point);
    const ov::OutputVector compressed{fc, gather};
    for (const auto& output : compressed) {
        SCOPED_TRACE(output.get_node()->get_type_name());
        const auto model = std::make_shared<ov::Model>(ov::OutputVector{output},
            output.get_node() == fc.get() ? ov::ParameterVector{activation} : ov::ParameterVector{});
        std::stringstream xml;
        std::stringstream binary;
        ASSERT_NO_THROW(ov::pass::Serialize(xml, binary).run_on_model(model));
        const auto bytes = binary.str();
        ov::Tensor constants(ov::element::u8, {bytes.size()});
        std::memcpy(constants.data(), bytes.data(), bytes.size());
        const auto restored = ov::Core().read_model(xml.str(), constants);
        const auto operation = restored->get_results().at(0)->get_input_node_shared_ptr(0);
        EXPECT_STREQ(operation->get_type_name(), output.get_node()->get_type_name());
        EXPECT_EQ(operation->get_input_size(), output.get_node()->get_input_size());
        EXPECT_EQ(restored->output().get_element_type(), output.get_element_type());
        EXPECT_EQ(restored->output().get_shape(), output.get_shape());
        std::stringstream cache;
        EXPECT_NO_THROW(ov::pass::StreamSerialize(cache).run_on_model(model));
        EXPECT_FALSE(cache.str().empty());
    }
    const auto public_model = std::make_shared<ov::Model>(ov::OutputVector{activation}, ov::ParameterVector{activation});
    std::stringstream xml;
    std::stringstream binary;
    ASSERT_NO_THROW(ov::pass::Serialize(xml, binary).run_on_model(public_model));
    EXPECT_NO_THROW(ov::Core().read_model(xml.str(), ov::Tensor{}));
    const auto public_constant = std::make_shared<ov::Model>(ov::OutputVector{scale}, ov::ParameterVector{});
    std::stringstream constant_xml;
    std::stringstream constant_binary;
    ASSERT_NO_THROW(ov::pass::Serialize(constant_xml, constant_binary).run_on_model(public_constant));
    const auto bytes = constant_binary.str();
    ov::Tensor constants(ov::element::u8, {bytes.size()});
    std::memcpy(constants.data(), bytes.data(), bytes.size());
    const auto restored = ov::Core().read_model(constant_xml.str(), constants);
    EXPECT_EQ(restored->output().get_element_type(), ov::element::f32);
    EXPECT_EQ(restored->output().get_shape(), (ov::Shape{1}));
}

TEST_F(GGUFParser, GatedDeltaNetPublicIrRoundTripWithoutExtension) {
    ov::ParameterVector parameters;
    for (const ov::Shape& shape : {ov::Shape{1, 3, 2, 4}, ov::Shape{1, 3, 2, 4}, ov::Shape{1, 3, 2, 4},
                                  ov::Shape{1, 2, 4, 4}, ov::Shape{1, 3, 2}, ov::Shape{1, 3, 2}}) {
        parameters.push_back(std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape));
    }
    for (const bool fused : {false, true}) {
        SCOPED_TRACE(fused);
        const auto operation = std::make_shared<ov::op::internal::GatedDeltaNet>(
            parameters[0], parameters[1], parameters[2], parameters[3], parameters[4], parameters[5],
            fused, 1e-5f, 1e-4f);
        const auto model = std::make_shared<ov::Model>(
            ov::OutputVector{operation->output(0), operation->output(1)}, parameters);
        std::stringstream xml;
        std::stringstream binary;
        ASSERT_NO_THROW(ov::pass::Serialize(xml, binary).run_on_model(model));
        ov::Core core;
        const auto restored = core.read_model(xml.str(), ov::Tensor{});
        const auto restored_operation = ov::as_type_ptr<ov::op::internal::GatedDeltaNet>(
            restored->get_results().at(0)->get_input_node_shared_ptr(0));
        ASSERT_TRUE(restored_operation);
        EXPECT_EQ(restored_operation->get_fuse_qk_l2norm(), fused);
        EXPECT_FLOAT_EQ(restored_operation->get_q_l2_norm_eps(), 1e-5f);
        EXPECT_FLOAT_EQ(restored_operation->get_k_l2_norm_eps(), 1e-4f);
        ASSERT_EQ(restored->get_output_size(), 2);
        EXPECT_EQ(restored->get_results().at(1)->get_input_node_shared_ptr(0), restored_operation);
        for (size_t output = 0; output < model->get_output_size(); ++output) {
            EXPECT_EQ(restored->output(output).get_element_type(), model->output(output).get_element_type());
            EXPECT_EQ(restored->output(output).get_shape(), model->output(output).get_shape());
        }
        pugi::xml_document invalid;
        ASSERT_TRUE(invalid.load_string(xml.str().c_str()));
        for (auto layer : invalid.child("net").child("layers").children("layer")) {
            if (std::string(layer.attribute("type").value()) == "GatedDeltaNet")
                layer.attribute("version").set_value("ie_internal_opset");
        }
        std::stringstream invalid_xml;
        invalid.save(invalid_xml);
        EXPECT_ANY_THROW(core.read_model(invalid_xml.str(), ov::Tensor{}));
    }
}

TEST_F(GGUFParser, ActivationDqPreservesFp32Input) {
#ifndef GGUF_GPU_NATIVE_TESTS
    GTEST_SKIP() << "Requires the OCL GPU plugin with oneDNN support";
#else
    ov::Core core;
    const auto devices = core.get_available_devices();
    if (std::none_of(devices.begin(), devices.end(), [](const std::string& device) {
            return device == "GPU" || device.rfind("GPU.", 0) == 0;
        })) {
        GTEST_SKIP() << "GPU device unavailable";
    }
    GgufScopedEnvironment shuffle("OV_GPU_GGUF_SHUFFLE", "0");
    GgufScopedEnvironment threshold("OV_GPU_GGUF_PREFILL_THRESHOLD", "32");
    GgufScopedEnvironment prefill_f16("OV_GPU_GGUF_PREFILL_F16", "0");
    GgufScopedEnvironment dq("OV_GPU_GGUF_PREFILL_DQ_ACT", "1");
    GgufScopedEnvironment group("OV_GPU_GGUF_PREFILL_DQ_GROUP_SIZE", "0");
    GgufScopedEnvironment asymmetric("OV_GPU_GGUF_PREFILL_DQ_ASYMMETRIC", "0");
    constexpr size_t rows = 33;
    constexpr size_t columns = 512;
    constexpr size_t channels = 64;
    std::array<uint8_t, 176> block{};
    const ov::float16 scale(0.03125f);
    std::memcpy(block.data(), &scale, sizeof(scale));
    std::fill(block.begin() + 4, block.begin() + 16, 1);
    std::fill(block.begin() + 48, block.end(), 0x11);
    std::vector<uint8_t> payload(channels * columns / 256 * block.size());
    for (size_t offset = 0; offset < payload.size(); offset += block.size())
        std::memcpy(payload.data() + offset, block.data(), block.size());
    auto bytes = ov::op::v0::Constant::create(ov::element::u8, {payload.size()}, payload);
    auto weight = std::make_shared<ov::op::internal::GGUFFileWeight>(bytes, ov::Shape{channels, columns}, GGUF_TYPE_Q5_K, "projection.weight");
    for (const auto& precision : {ov::element::f32, ov::element::f16}) {
        SCOPED_TRACE(precision.get_type_name());
        auto activation = std::make_shared<ov::op::v0::Parameter>(precision, ov::Shape{1, 1, rows, columns});
        auto product = std::make_shared<ov::op::v0::MatMul>(std::make_shared<ov::op::v0::Convert>(activation, ov::element::f32), weight, false, true);
        auto model = std::make_shared<ov::Model>(ov::OutputVector{product}, ov::ParameterVector{activation});
        model->set_rt_info(std::string("GGUF"), "gguf_file", "source");
        auto compiled = core.compile_model(model, "GPU", ov::hint::inference_precision(precision),
                           ov::num_streams(1));
        auto request = compiled.create_infer_request();
        ov::Tensor input(precision, {1, 1, rows, columns});
        if (precision == ov::element::f32)
            std::fill_n(input.data<float>(), input.get_size(), 0.03125f);
        else
            std::fill_n(input.data<ov::float16>(), input.get_size(), scale);
        request.set_input_tensor(input);
        request.infer();
        const auto output = request.get_output_tensor();
        ASSERT_EQ(output.get_size(), rows * channels);
        for (size_t index = 0; index < output.get_size(); ++index) {
            const float actual = output.get_element_type() == ov::element::f32
                                     ? output.data<const float>()[index]
                                     : static_cast<float>(output.data<const ov::float16>()[index]);
            ASSERT_NEAR(actual, 0.5f, 0.001f) << index;
        }
        if (precision == ov::element::f16) {
            for (const bool compile_asymmetric : {true, false}) {
                SCOPED_TRACE(compile_asymmetric);
                GgufScopedEnvironment compile_group("OV_GPU_GGUF_PREFILL_DQ_GROUP_SIZE", "128");
                GgufScopedEnvironment compile_asym("OV_GPU_GGUF_PREFILL_DQ_ASYMMETRIC",
                                                  compile_asymmetric ? "1" : "0");
                GgufScopedEnvironment compile_requant("OV_GPU_GGUF_REQUANT_GROUP", "64");
                auto cached = core.compile_model(model, "GPU", ov::hint::inference_precision(precision),
                                                 ov::num_streams(1));
                std::stringstream blob;
                cached.export_model(blob);
                GgufScopedEnvironment import_group("OV_GPU_GGUF_PREFILL_DQ_GROUP_SIZE", "512");
                GgufScopedEnvironment import_asym("OV_GPU_GGUF_PREFILL_DQ_ASYMMETRIC",
                                                 compile_asymmetric ? "0" : "1");
                GgufScopedEnvironment import_requant("OV_GPU_GGUF_REQUANT_GROUP", "32");
                ov::Core import_core;
                auto imported = import_core.import_model(blob, "GPU", ov::hint::inference_precision(precision),
                                                          ov::num_streams(1));
                for (auto* compiled_model : {&cached, &imported}) {
                    auto restored_request = compiled_model->create_infer_request();
                    for (size_t index = 0; index < input.get_size(); ++index)
                        input.data<ov::float16>()[index] = ov::float16(0.015625f *
                            static_cast<float>(1 << ((index % columns) / 128)));
                    restored_request.set_input_tensor(input);
                    restored_request.infer();
                    const auto restored_output = restored_request.get_output_tensor();
                    ASSERT_EQ(restored_output.get_size(), rows * channels);
                    for (size_t index = 0; index < restored_output.get_size(); ++index) {
                        const float actual = restored_output.get_element_type() == ov::element::f32
                            ? restored_output.data<const float>()[index]
                            : static_cast<float>(restored_output.data<const ov::float16>()[index]);
                        ASSERT_NEAR(actual, 0.9375f, 0.001f) << index;
                    }
                }
            }
        }
    }
#endif
}

TEST_F(GGUFParser, FileQ40FallbackPreservesSingleSignGroups) {
#ifndef GGUF_GPU_NATIVE_TESTS
    GTEST_SKIP() << "Requires the OCL GPU plugin with oneDNN support";
#else
    ov::Core core;
    const auto devices = core.get_available_devices();
    if (std::none_of(devices.begin(), devices.end(), [](const std::string& device) {
            return device == "GPU" || device.rfind("GPU.", 0) == 0;
        })) {
        GTEST_SKIP() << "GPU device unavailable";
    }
    GgufScopedEnvironment shuffle("OV_GPU_GGUF_SHUFFLE", "0");
    GgufScopedEnvironment threshold("OV_GPU_GGUF_PREFILL_THRESHOLD", "32");
    GgufScopedEnvironment prefill_f16("OV_GPU_GGUF_PREFILL_F16", "0");
    GgufScopedEnvironment group("OV_GPU_GGUF_PREFILL_DQ_GROUP_SIZE", "0");
    GgufScopedEnvironment asymmetric("OV_GPU_GGUF_PREFILL_DQ_ASYMMETRIC", "0");
    GgufScopedEnvironment requant_group("OV_GPU_GGUF_REQUANT_GROUP", "32");
    constexpr size_t rows = 33;
    constexpr size_t columns = 512;
    constexpr size_t channels = 64;
    const std::array<uint8_t, 6> codes{0x99, 0x77, 0xb9, 0x75, 0x88, 0xa7};
    const std::array<float, 6> expected{0.5f, -0.5f, 1.f, -1.f, 0.f, 0.25f};
    const ov::float16 scale(0.03125f);
    std::vector<uint8_t> payload(channels * columns / 32 * 18);
    for (size_t channel = 0; channel < channels; ++channel) {
        for (size_t block = 0; block < columns / 32; ++block) {
            auto* destination = payload.data() + (channel * columns / 32 + block) * 18;
            std::memcpy(destination, &scale, sizeof(scale));
            std::fill_n(destination + 2, 16, codes[channel % codes.size()]);
        }
    }
    auto bytes = ov::op::v0::Constant::create(ov::element::u8, {payload.size()}, payload);
    auto weight = std::make_shared<ov::op::internal::GGUFFileWeight>(bytes, ov::Shape{channels, columns}, GGUF_TYPE_Q4_0, "projection.weight");
    auto input_node = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 1, rows, columns});
    auto converted = std::make_shared<ov::op::v0::Convert>(weight, ov::element::f16);
    auto product = std::make_shared<ov::op::v0::MatMul>(input_node, converted, false, true);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{product}, ov::ParameterVector{input_node});
    model->set_rt_info(std::string("GGUF"), "gguf_file", "source");
    for (const char* dq_value : {"0", "1"}) {
        SCOPED_TRACE(dq_value);
        GgufScopedEnvironment dq("OV_GPU_GGUF_PREFILL_DQ_ACT", dq_value);
        auto compiled = core.compile_model(model, "GPU", ov::hint::inference_precision(ov::element::f16),
                                           ov::num_streams(1));
        auto request = compiled.create_infer_request();
        ov::Tensor input(ov::element::f16, {1, 1, rows, columns});
        std::fill_n(input.data<ov::float16>(), input.get_size(), scale);
        request.set_input_tensor(input);
        request.infer();
        const auto output = request.get_output_tensor();
        ASSERT_TRUE(output.get_element_type() == ov::element::f16 ||
                output.get_element_type() == ov::element::f32);
        ASSERT_EQ(output.get_size(), rows * channels);
        std::array<float, 6> max_errors{};
        for (size_t index = 0; index < output.get_size(); ++index) {
            const auto pattern = (index % channels) % codes.size();
            const float actual = output.get_element_type() == ov::element::f32
                         ? output.data<const float>()[index]
                         : static_cast<float>(output.data<const ov::float16>()[index]);
            ASSERT_TRUE(std::isfinite(actual)) << index;
            max_errors[pattern] = std::max(max_errors[pattern], std::abs(actual - expected[pattern]));
        }
        for (size_t pattern = 0; pattern < codes.size(); ++pattern)
            EXPECT_LE(max_errors[pattern], 0.001f) << "pattern=" << pattern;
    }
#endif
}

TEST_F(GGUFParser, FileQ40FallbackSwishPreservesBeta) {
#ifndef GGUF_GPU_NATIVE_TESTS
    GTEST_SKIP() << "Requires the OCL GPU plugin with oneDNN support";
#else
    ov::Core core;
    const auto devices = core.get_available_devices();
    if (std::none_of(devices.begin(), devices.end(), [](const std::string& device) {
            return device == "GPU" || device.rfind("GPU.", 0) == 0;
        })) {
        GTEST_SKIP() << "GPU device unavailable";
    }
    GgufScopedEnvironment shuffle("OV_GPU_GGUF_SHUFFLE", "1");
    GgufScopedEnvironment threshold("OV_GPU_GGUF_PREFILL_THRESHOLD", "32");
    constexpr size_t rows = 33;
    constexpr size_t columns = 512;
    constexpr size_t channels = 64;
    const ov::float16 scale(0.03125f);
    ov::Tensor weights(ov::element::u8, {channels * columns / 32 * 18});
    for (size_t offset = 0; offset < weights.get_byte_size(); offset += 18) {
        auto* block = static_cast<uint8_t*>(weights.data()) + offset;
        std::memcpy(block, &scale, sizeof(scale));
        std::fill_n(block + 2, 16, 0x99);
    }
    const auto weight = std::make_shared<ov::op::internal::GGUFFileWeight>(std::make_shared<ov::op::v0::Constant>(weights),
                                                                           ov::Shape{channels, columns}, GGUF_TYPE_Q4_0, "projection.weight");
    for (const float beta : {0.f, 1.f, 2.f, -1.f}) {
        SCOPED_TRACE(beta);
        const auto activation = std::make_shared<ov::op::v0::Parameter>(ov::element::f16,
                                                                      ov::Shape{rows, columns});
        const auto fc = std::make_shared<ov::op::v0::MatMul>(activation, std::make_shared<ov::op::v0::Convert>(weight, ov::element::f16), false, true);
        const auto swish = std::make_shared<ov::op::v4::Swish>(
            fc, ov::op::v0::Constant::create(ov::element::f16, {}, {beta}));
        const auto model = std::make_shared<ov::Model>(ov::OutputVector{swish}, ov::ParameterVector{activation});
        model->set_rt_info(std::string("GGUF"), "gguf_file", "source");
        auto compiled = core.compile_model(model, "GPU", ov::hint::inference_precision(ov::element::f16),
                                           ov::num_streams(1), ov::enable_profiling(true));
        auto request = compiled.create_infer_request();
        ov::Tensor input(ov::element::f16, {rows, columns});
        std::fill_n(input.data<ov::float16>(), input.get_size(), scale);
        request.set_input_tensor(input);
        request.infer();
        const auto runtime_operations = compiled.get_runtime_model()->get_ordered_ops();
        for (const auto& operation : runtime_operations)
            EXPECT_EQ(operation->get_rt_info().count("gguf_last_executed_kernels"), 0);
        const auto output = request.get_output_tensor();
        ASSERT_EQ(output.get_element_type(), ov::element::f16);
        ASSERT_EQ(output.get_size(), rows * channels);
        const float expected = 0.5f / (1.f + std::exp(-beta * 0.5f));
        for (size_t index = 0; index < output.get_size(); ++index)
            EXPECT_NEAR(static_cast<float>(output.data<const ov::float16>()[index]), expected, 0.001f) << index;
    }
#endif
}

TEST_F(GGUFParser, Q4KRawRejectsInvalidRowsAndTruncatedPayload) {
    const GGUFLoadOptions options{true};
    for (const uint64_t cols : {128, 255, 257}) {
        SCOPED_TRACE(cols);
        ASSERT_NO_FATAL_FAILURE(write_tensor("invalid.weight", GGUF_TYPE_Q4_K, cols, 2, std::vector<uint8_t>(288)));
        OV_EXPECT_THROW(get_gguf_data(m_path, options), ov::Exception, testing::HasSubstr("block size"));
    }
    for (const uint64_t rows : {1, 2}) {
        SCOPED_TRACE(rows);
        ASSERT_NO_FATAL_FAILURE(
            write_tensor("truncated.weight", GGUF_TYPE_Q4_K, 256, rows, std::vector<uint8_t>(rows * 144 - 1)));
        OV_EXPECT_THROW(get_gguf_data(m_path, options), ov::Exception, testing::HasSubstr("past EOF"));
    }
}

TEST_F(GGUFParser, RawFormatsRejectInvalidRowsAndTruncatedPayload) {
    const GGUFLoadOptions options{true, true, true, true, true, true, true, true, true, true, true};
    for (const auto& format : kRawFormats) {
        SCOPED_TRACE(format.name);
        const auto block = gguf_raw_element_type(format.type).block_elem_count();
        for (const auto columns : {block - 1, block + 1}) {
            ASSERT_NO_FATAL_FAILURE(write_tensor("invalid.weight", format.type, columns, 2));
            OV_EXPECT_THROW(get_gguf_data(m_path, options), ov::Exception, testing::HasSubstr("block size"));
        }
        const auto bytes = load_npy<uint8_t>(std::string(format.name) + "_qbytes");
        ASSERT_NO_FATAL_FAILURE(write_tensor("truncated.weight", format.type, 256, 4,
                                             std::vector<uint8_t>(bytes.size() - 1)));
        OV_EXPECT_THROW(get_gguf_data(m_path, options), ov::Exception, testing::HasSubstr("past EOF"));
    }
}

TEST_F(GGUFParser, Q4KRawRejectsOverflowAndInvalidOffsets) {
    const GGUFLoadOptions options{true};
    ASSERT_NO_FATAL_FAILURE(write_tensor("overflow.weight",
                                         GGUF_TYPE_Q4_K,
                                         256,
                                         std::numeric_limits<uint64_t>::max() / 256 + 1));
    OV_EXPECT_THROW(get_gguf_data(m_path, options), ov::Exception, testing::HasSubstr("element count overflows"));
    ASSERT_NO_FATAL_FAILURE(write_tensor("offset.weight",
                                         GGUF_TYPE_Q4_K,
                                         256,
                                         1,
                                         std::vector<uint8_t>(144),
                                         {},
                                         {},
                                         std::numeric_limits<uint64_t>::max()));
    OV_EXPECT_THROW(get_gguf_data(m_path, options), ov::Exception, testing::HasSubstr("offset"));
}

TEST_F(GGUFParser, Q4KRawAcceptsEmptyTensorAndKeepsOtherFormatsDecomposed) {
    ASSERT_NO_FATAL_FAILURE(write_tensor("empty.weight", GGUF_TYPE_Q4_K, 256, 0));
    {
        const auto empty = get_gguf_data(m_path, GGUFLoadOptions{true});
        const auto raw = unpack_gguf_weight(std::get<1>(empty).at("empty.weight")).weight;
        EXPECT_EQ(raw.get_element_type(), ov::element::gguf_q4_k);
        EXPECT_EQ(raw.get_shape(), (ov::Shape{0, 256}));
        EXPECT_EQ(raw.get_byte_size(), 0);
    }
    ASSERT_NO_FATAL_FAILURE(write_tensor("other.weight", GGUF_TYPE_Q8_0, 32, 1, std::vector<uint8_t>(34)));
    const auto other = get_gguf_data(m_path, GGUFLoadOptions{true});
    const auto unpacked = unpack_gguf_weight(std::get<1>(other).at("other.weight"));
    EXPECT_EQ(unpacked.weight.get_element_type(), ov::element::i8);
    EXPECT_TRUE(unpacked.scales);
}

TEST_F(GGUFParser, QuantizedBuffersOutliveParserResult) {
    const auto bytes = load_npy<uint8_t>("q2_k_qbytes");
    const auto reference = load_npy<float>("q2_k_deq");
    ASSERT_NO_FATAL_FAILURE(write_tensor("blk.0.attn_q.weight", GGUF_TYPE_Q2_K, 256, 4, bytes));
    WeightTensors tensors;
    {
        const auto loaded = get_gguf_data(m_path);
        const auto& arrays = std::get<1>(loaded);
        tensors = unpack_gguf_weight(arrays.at("blk.0.attn_q.weight"));
    }
    ov::test::utils::removeFile(m_path);
    const auto node = make_weight_node(tensors, GGUF_TYPE_Q2_K, "blk.0.attn_q");
    tensors = {};
    const auto model = std::make_shared<ov::Model>(ov::OutputVector{node}, ov::ParameterVector{});
    const auto output = run_on_cpu(model, {});
    ASSERT_EQ(output.get_size(), reference.size());
    for (size_t i = 0; i < reference.size(); ++i)
        EXPECT_NEAR(output.data<const float>()[i], reference[i], 3e-3f);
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
                     const std::string& architecture = {},
                     bool raw = false) {
        GgufWriter writer;
        writer.kv_u16("split.no", number);
        writer.kv_u16("split.count", count);
        writer.kv_i32("split.tensors.count", total);
        if (index == 0 || !architecture.empty()) {
            writer.kv_str("general.architecture", architecture.empty() ? "qwen3" : architecture);
        }
        const auto tensor_name = name.empty() ? "weight" + std::to_string(index) + ".weight" : name;
        if (raw) {
            writer.raw_tensor(tensor_name, {256, 4}, GGUF_TYPE_Q4_K, load_npy<uint8_t>("q4_k_qbytes"));
        } else {
            writer.tensor(tensor_name, {2}, {float(index + 1), float(index + 2)});
        }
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
    for (const bool raw : {false, true}) {
        ASSERT_NO_FATAL_FAILURE(write_shard(0, 0, 2, 2, {}, {}, raw));
        ASSERT_NO_FATAL_FAILURE(write_shard(1, 1, 2, 2, {}, {}, raw));
        const auto filename = raw ? std::filesystem::path(path(0)).filename().string()
                                  : std::filesystem::path(m_base).filename().string() + "_renamed.gguf";
        const auto renamed = (std::filesystem::temp_directory_path() / filename).string();
        m_paths.push_back(renamed);
        ASSERT_TRUE(std::filesystem::copy_file(path(1), renamed));
        const auto loaded = get_gguf_data(std::vector<std::filesystem::path>{renamed, path(0)}, GGUFLoadOptions{raw});
        EXPECT_EQ(std::get<1>(loaded).size(), 2);
        EXPECT_EQ(std::get<std::string>(std::get<0>(loaded).at("general.architecture")), "qwen3");
        if (raw) {
            EXPECT_TRUE(std::get<1>(loaded).at("weight0.weight").external_source.empty());
            EXPECT_TRUE(std::get<1>(loaded).at("weight1.weight").external_source.empty());
        }
        EXPECT_EQ(unpack_gguf_weight(std::get<1>(loaded).at("weight0.weight")).weight.get_element_type(),
                  raw ? ov::element::gguf_q4_k : ov::element::f32);
        OV_EXPECT_THROW(get_gguf_data(renamed), ov::Exception, testing::HasSubstr("explicit list"));
    }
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

class GGUFProjection : public GGUFShards {
protected:
    std::string write_projection_model(uint32_t width,
                                       GgufTensorType type,
                                       const std::vector<uint8_t>& payload,
                                       uint32_t ffn_channels = 0);
};

std::string GGUFProjection::write_projection_model(uint32_t width,
                                                   GgufTensorType type,
                                                   const std::vector<uint8_t>& payload,
                                                   uint32_t ffn_channels) {
    GgufWriter writer;
    writer.kv_str("general.architecture", "qwen3");
    writer.kv_u32("qwen3.block_count", 1);
    writer.kv_u32("qwen3.embedding_length", width);
    writer.kv_u32("qwen3.attention.head_count", 2);
    writer.kv_u32("qwen3.attention.head_count_kv", 1);
    writer.kv_u32("qwen3.rope.dimension_count", width / 2);
    writer.kv_u32("qwen3.context_length", 32);
    writer.kv_f32("qwen3.attention.layer_norm_rms_epsilon", 1e-5f);
    const auto intermediate = ffn_channels ? ffn_channels : 12u;
    const std::vector<std::pair<std::string, std::vector<uint64_t>>> tensors{
        {"token_embd.weight", {width, 16}}, {"output_norm.weight", {width}},
        {"blk.0.attn_norm.weight", {width}}, {"blk.0.attn_k.weight", {width, width / 2}},
        {"blk.0.attn_v.weight", {width, width / 2}}, {"blk.0.attn_output.weight", {width, width}},
        {"blk.0.attn_q_norm.weight", {width / 2}}, {"blk.0.attn_k_norm.weight", {width / 2}},
        {"blk.0.ffn_norm.weight", {width}}, {"blk.0.ffn_up.weight", {width, intermediate}},
        {"blk.0.ffn_down.weight", {intermediate, width}},
    };
    for (const auto& [name, shape] : tensors) {
        writer.filled_tensor(name, shape, name.find("norm") != std::string::npos);
    }
    if (ffn_channels) {
        writer.filled_tensor("blk.0.attn_q.weight", {width, width}, false);
        writer.raw_tensor("blk.0.ffn_gate.weight", {width, ffn_channels}, type, payload);
    } else {
        writer.filled_tensor("blk.0.ffn_gate.weight", {width, intermediate}, false);
        writer.raw_tensor("blk.0.attn_q.weight", {width, width}, type, payload);
    }
    const auto model_path = m_base + ".gguf";
    m_paths.push_back(model_path);
    return writer.write(model_path) ? model_path : std::string{};
}

class GGUFQ8Projection : public GGUFProjection {
protected:
    std::string write_projection_model();
};

std::string GGUFQ8Projection::write_projection_model() {
    std::vector<uint8_t> payload(32 * 34, 1);
    for (size_t block = 0; block < 32; ++block) {
        payload[block * 34] = static_cast<uint8_t>(block);
        payload[block * 34 + 1] = 0x3c;
        payload[block * 34 + 2] = static_cast<uint8_t>(240 + block);
    }
    return GGUFProjection::write_projection_model(32, GGUF_TYPE_Q8_0, payload);
}

TEST_F(GGUFQ8Projection, FileReadsPreserveOriginalBlocks) {
    const auto model_path = write_projection_model();
    ASSERT_FALSE(model_path.empty());
    std::vector<uint8_t> payload(32 * 34, 1);
    for (size_t block = 0; block < 32; ++block) {
        payload[block * 34] = static_cast<uint8_t>(block);
        payload[block * 34 + 1] = 0x3c;
        payload[block * 34 + 2] = static_cast<uint8_t>(240 + block);
    }
    FrontEnd frontend;
    for (const auto& model : {frontend.convert(frontend.load(model_path)),
                              frontend.convert(frontend.load(model_path, ov::AnyMap{}))}) {
        size_t raw_constants = 0;
        for (const auto& node : model->get_ordered_ops()) {
            if (const auto file = ov::as_type_ptr<ov::op::internal::GGUFFileWeight>(node)) {
                const auto weight = ov::as_type_ptr<ov::op::v0::Constant>(file->get_input_node_shared_ptr(0));
                ASSERT_NE(weight, nullptr);
                EXPECT_EQ(file->get_gguf_type(), GGUF_TYPE_Q8_0);
                EXPECT_EQ(weight->get_element_type(), ov::element::u8);
                EXPECT_EQ(file->get_output_shape(0), (ov::Shape{32, 32}));
                ASSERT_EQ(weight->get_byte_size(), payload.size());
                EXPECT_EQ(std::memcmp(weight->get_data_ptr(), payload.data(), payload.size()), 0);
                const auto consumers = file->output(0).get_target_inputs();
                ASSERT_EQ(consumers.size(), 1);
                ASSERT_TRUE(ov::is_type<ov::op::v0::MatMul>(consumers.begin()->get_node()));
                EXPECT_EQ(consumers.begin()->get_index(), 1);
                ++raw_constants;
            }
        }
        EXPECT_EQ(raw_constants, 1u);
    }
    EXPECT_THROW(frontend.load(model_path, ov::AnyMap{{"GGUF_NATIVE_WEIGHTS", true}}), ov::Exception);
    EXPECT_THROW(frontend.load(model_path, ov::AnyMap{{"UNKNOWN_GGUF_PROPERTY", true}}), ov::Exception);
}

TEST_F(GGUFQ8Projection, FileIrPreservesQuantizedTypes) {
    const auto model_path = write_projection_model();
    ASSERT_FALSE(model_path.empty());
    FrontEnd frontend;
    const auto legacy = frontend.convert(frontend.load(model_path));
    for (const auto& graph : {legacy, ov_gguf_test::reload_ir_model(legacy->clone())}) {
        EXPECT_EQ(graph->get_rt_info<std::string>("gguf_file", "source"), "GGUF");
        EXPECT_EQ(graph->get_rt_info<std::vector<int64_t>>("gguf_file", "quantized_types"),
                  std::vector<int64_t>{GGUF_TYPE_Q8_0});
    }
}

static std::shared_ptr<ov::Model> file_projection_model(const std::string& path, size_t width) {
    FrontEnd frontend;
    const auto graph = frontend.convert(frontend.load(path));
    for (const auto& node : graph->get_ordered_ops()) {
        if (const auto weight = ov::as_type_ptr<ov::op::internal::GGUFFileWeight>(node)) {
            auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, width});
            auto projection = std::make_shared<ov::op::v0::MatMul>(input, weight, false, true);
            auto model = std::make_shared<ov::Model>(ov::OutputVector{projection}, ov::ParameterVector{input});
            model->get_rt_info() = graph->get_rt_info();
            return model;
        }
    }
    OPENVINO_THROW("Fixture has no GGUF file weight");
}

TEST_F(GGUFQ8Projection, SharedModelCompilesInEitherDeviceOrder) {
    ov::Core core;
    const auto devices = core.get_available_devices();
    if (std::find(devices.begin(), devices.end(), "CPU") == devices.end() ||
        std::find(devices.begin(), devices.end(), "GPU") == devices.end()) {
        GTEST_SKIP() << "CPU and GPU devices are required";
    }
    const auto path = write_projection_model();
    ASSERT_FALSE(path.empty());
    const auto model = file_projection_model(path, 32);
    const auto fc = model->get_results()[0]->get_input_node_shared_ptr(0);
    const auto weights = ov::as_type_ptr<ov::op::internal::GGUFFileWeight>(fc->get_input_node_shared_ptr(1));
    ASSERT_TRUE(weights);
    const auto bytes = weights->packed_bytes();
    const auto* data = static_cast<const uint8_t*>(bytes->get_data_ptr());
    const std::vector<uint8_t> snapshot(data, data + bytes->get_byte_size());
    for (const auto& order : {std::array{"CPU", "GPU"}, std::array{"GPU", "CPU"}}) {
        for (const auto* device : order) {
            SCOPED_TRACE(device);
            auto compiled = core.compile_model(model, device, ov::hint::inference_precision(ov::element::f32),
                                               ov::enable_profiling(true));
            auto request = compiled.create_infer_request();
            ov::Tensor input(ov::element::f32, {1, 32});
            std::fill_n(input.data<float>(), input.get_size(), 1.f);
            request.set_input_tensor(input);
            request.infer();
            const auto output = request.get_output_tensor();
            ASSERT_EQ(output.get_shape(), (ov::Shape{1, 32}));
            ASSERT_EQ(output.get_element_type(), ov::element::f32);
            for (size_t channel = 0; channel < 32; ++channel) {
                const auto scale = static_cast<float>(ov::float16::from_bits(static_cast<uint16_t>(0x3c00 + channel)));
                EXPECT_NEAR(output.data<const float>()[channel], (15.f + static_cast<float>(channel)) * scale, 1e-4f);
            }
#if defined(GGUF_GPU_NATIVE_TESTS) || defined(GGUF_GPU_RAW_OCL_TESTS)
            if (std::string(device) == "GPU") {
                const auto ops = compiled.get_runtime_model()->get_ordered_ops();
                std::vector<std::string> native_kernels;
                for (const auto& op : ops) {
                    const auto& info = op->get_rt_info();
                    const auto precision = info.find("weights_precision");
                    const auto kernels = info.find("gguf_last_executed_kernels");
                    if (kernels != info.end()) {
                        ASSERT_NE(precision, info.end());
                        EXPECT_EQ(precision->second.as<std::string>(), ov::element::gguf_q8_0.get_type_name());
                        native_kernels.push_back(kernels->second.as<std::string>());
                    }
                }
                ASSERT_EQ(native_kernels.size(), 1u);
                EXPECT_FALSE(native_kernels.front().empty());
#ifdef GGUF_GPU_RAW_OCL_TESTS
                EXPECT_EQ(native_kernels.front().find("fc_gguf_opt"), 0u);
#endif
                RecordProperty("gpu_native_kernels", native_kernels.front());
            }
#endif
            EXPECT_EQ(model->get_results()[0]->get_input_node_shared_ptr(0), fc);
            ASSERT_EQ(fc->get_input_node_shared_ptr(1), weights);
            EXPECT_EQ(std::memcmp(weights->packed_bytes()->get_data_ptr(), snapshot.data(), snapshot.size()), 0);
        }
    }
}

#if defined(GGUF_GPU_NATIVE_TESTS) || defined(GGUF_GPU_RAW_OCL_TESTS)
enum class DenseLayout { Raw, Shuffled, RawUnaligned, ShuffledGemmUnaligned };

struct DenseDispatchCase {
    GgufTensorType type;
    const char* fixture;
    const char* kernel_suffix;
    size_t bytes_per_row;
    DenseLayout layout;
};

class GGUFDenseDispatch : public GGUFProjection, public testing::WithParamInterface<DenseDispatchCase> {};

TEST_P(GGUFDenseDispatch, FileExecutesAtMultipleRowCounts) {
    const auto& test_case = GetParam();
    const auto layout_case = test_case.layout;
    const std::string fixture = test_case.fixture;
    const std::string weight_type = "gguf_" + fixture;
    const std::string kernel_suffix = test_case.kernel_suffix;
    const bool shuffled = layout_case == DenseLayout::Shuffled || layout_case == DenseLayout::ShuffledGemmUnaligned;
    const bool gemm_aligned = layout_case == DenseLayout::Shuffled;
    GgufScopedEnvironment shuffle("OV_GPU_GGUF_SHUFFLE", layout_case == DenseLayout::Raw ? "0" : "1");
    GgufScopedEnvironment threshold("OV_GPU_GGUF_PREFILL_THRESHOLD", "32");
    GgufScopedEnvironment prefill_f16("OV_GPU_GGUF_PREFILL_F16", "1");
    GgufScopedEnvironment prefill_dq("OV_GPU_GGUF_PREFILL_DQ_ACT", "0");
    const auto* strict_env = std::getenv("OV_GPU_GGUF_PREFILL_GEMM_STRICT");
    const bool require_gemm = gemm_aligned && strict_env && std::string(strict_env) == "1";
    GgufScopedEnvironment strict("OV_GPU_GGUF_PREFILL_GEMM_STRICT", require_gemm ? "1" : "0");
    ov::Core core;
    const auto devices = core.get_available_devices();
    if (std::find(devices.begin(), devices.end(), "GPU") == devices.end()) {
        GTEST_SKIP() << "GPU device unavailable";
    }
    constexpr size_t width = 256;
    const uint32_t ffn_channels = layout_case == DenseLayout::RawUnaligned            ? 52
                                  : layout_case == DenseLayout::ShuffledGemmUnaligned ? 48
                                                                                      : 0;
    const auto channels = ffn_channels ? ffn_channels : width;
    RecordProperty("device", core.get_property("GPU", ov::device::full_name));
    const auto blocks = load_npy<uint8_t>(fixture + "_qbytes");
    const auto decoded = load_npy<float>(fixture + "_deq");
    ASSERT_EQ(blocks.size(), 4 * test_case.bytes_per_row);
    ASSERT_EQ(decoded.size(), 4 * width);
    std::vector<uint8_t> payload;
    for (size_t group = 0; group < channels / 4; ++group) {
        payload.insert(payload.end(), blocks.begin(), blocks.end());
    }
    const auto path = write_projection_model(width, test_case.type, payload, ffn_channels);
    ASSERT_FALSE(path.empty());
    const auto model = file_projection_model(path, width);
    const auto fc = model->get_results()[0]->get_input_node_shared_ptr(0);
    const auto weights = ov::as_type_ptr<ov::op::internal::GGUFFileWeight>(fc->get_input_node_shared_ptr(1));
    ASSERT_TRUE(weights);
    ASSERT_EQ(weights->packed_bytes()->get_byte_size(), payload.size());
    const auto restored = layout_case == DenseLayout::Raw ? ov_gguf_test::reload_ir_model(model) : nullptr;
    auto compiled = core.compile_model(model, "GPU", ov::hint::inference_precision(ov::element::f32), ov::enable_profiling(true));
    std::stringstream blob;
    compiled.export_model(blob);
    auto imported = [&] {
        GgufScopedEnvironment opposite_shuffle("OV_GPU_GGUF_SHUFFLE", layout_case == DenseLayout::Raw ? "1" : "0");
        return core.import_model(blob, "GPU", ov::hint::inference_precision(ov::element::f32), ov::enable_profiling(true));
    }();
    const auto executed_kernels = [&](const ov::CompiledModel& gpu_model) {
        std::vector<std::string> executed;
        for (const auto& op : gpu_model.get_runtime_model()->get_ordered_ops()) {
            const auto& info = op->get_rt_info();
            const auto kernels = info.find("gguf_last_executed_kernels");
            if (kernels != info.end()) {
                EXPECT_EQ(info.at("weights_precision").as<std::string>(), weight_type);
                executed.push_back(kernels->second.as<std::string>());
            }
        }
        return executed;
    };
    auto request = compiled.create_infer_request();
    auto imported_request = imported.create_infer_request();
    ov::CompiledModel restored_gpu;
    ov::InferRequest restored_request;
    if (restored) {
        restored_gpu = core.compile_model(restored, "GPU", ov::hint::inference_precision(ov::element::f32),
                                          ov::enable_profiling(true));
        restored_request = restored_gpu.create_infer_request();
    }
    for (size_t rows : {1u, 33u, 128u, 257u, 1u}) {
        SCOPED_TRACE(rows);
        ov::Tensor input(ov::element::f32, {rows, width});
        std::fill_n(input.data<float>(), input.get_size(), 0.f);
        for (size_t row = 0; row < rows; ++row) {
            input.data<float>()[row * width + (7 * row + 13) % width] = 1.f;
        }
        request.set_input_tensor(input);
        request.infer();
        const auto output = request.get_output_tensor();
        ASSERT_EQ(output.get_shape(), (ov::Shape{rows, channels}));
        ASSERT_EQ(output.get_element_type(), ov::element::f32);
        const auto executed = executed_kernels(compiled);
        ASSERT_EQ(executed.size(), 1u);
        if (restored) {
            restored_request.set_input_tensor(input);
            restored_request.infer();
            const auto restored_output = restored_request.get_output_tensor();
            ASSERT_EQ(restored_output.get_shape(), output.get_shape());
            ASSERT_EQ(restored_output.get_element_type(), output.get_element_type());
            EXPECT_EQ(std::memcmp(restored_output.data(), output.data(), output.get_byte_size()), 0);
            EXPECT_EQ(executed_kernels(restored_gpu), executed);
        }
        imported_request.set_input_tensor(input);
        imported_request.infer();
        const auto imported_output = imported_request.get_output_tensor();
        ASSERT_EQ(imported_output.get_shape(), output.get_shape());
        ASSERT_EQ(imported_output.get_element_type(), output.get_element_type());
        EXPECT_EQ(std::memcmp(imported_output.data<const float>(), output.data<const float>(), output.get_byte_size()), 0);
        EXPECT_EQ(executed_kernels(imported), executed);
        const auto& kernel = executed.front();
        const bool gemm = kernel.find("fc_gguf_gemm_" + kernel_suffix) == 0;
        const bool sg = kernel.find("fc_gguf_" + kernel_suffix + "_sg") == 0;
        EXPECT_FALSE(gemm && !gemm_aligned) << kernel;
        const bool transcode = kernel.find("fc_gguf_transcode_" + weight_type + "_") == 0;
    #ifdef GGUF_GPU_NATIVE_TESTS
        if (rows > 32 && !gemm) {
            EXPECT_FALSE(require_gemm);
            EXPECT_TRUE(transcode) << kernel;
        } else
    #endif
        if (!shuffled) {
            EXPECT_EQ(kernel.find("fc_gguf_opt_" + weight_type + "_"), 0u);
        } else if (rows == 1) {
            EXPECT_TRUE(sg) << kernel;
        } else if (require_gemm) {
            EXPECT_TRUE(gemm) << kernel;
        } else {
            EXPECT_TRUE(gemm || sg) << kernel;
        }
        for (size_t row = 0; row < rows; ++row) {
            for (size_t channel = 0; channel < channels; ++channel) {
                const auto value = decoded[(channel % 4) * width + (7 * row + 13) % width];
                const auto expected = gemm || transcode ? static_cast<float>(ov::float16(value)) : value;
                EXPECT_NEAR(output.data<const float>()[row * channels + channel], expected, 1e-4f);
            }
        }
        RecordProperty("kernel_m" + std::to_string(rows), executed.front());
        EXPECT_EQ(fc->get_input_node_shared_ptr(1), weights);
        EXPECT_EQ(std::memcmp(weights->packed_bytes()->get_data_ptr(), payload.data(), payload.size()), 0);
    }
}

INSTANTIATE_TEST_SUITE_P(
    OclLayouts,
    GGUFDenseDispatch,
    testing::Values(DenseDispatchCase{GGUF_TYPE_Q4_K, "q4_k", "q4k", 144, DenseLayout::Raw},
                    DenseDispatchCase{GGUF_TYPE_Q4_K, "q4_k", "q4k", 144, DenseLayout::Shuffled},
                    DenseDispatchCase{GGUF_TYPE_Q4_K, "q4_k", "q4k", 144, DenseLayout::RawUnaligned},
                    DenseDispatchCase{GGUF_TYPE_Q4_K, "q4_k", "q4k", 144, DenseLayout::ShuffledGemmUnaligned},
                    DenseDispatchCase{GGUF_TYPE_Q5_K, "q5_k", "q5k", 176, DenseLayout::Raw},
                    DenseDispatchCase{GGUF_TYPE_Q5_K, "q5_k", "q5k", 176, DenseLayout::Shuffled},
                    DenseDispatchCase{GGUF_TYPE_Q6_K, "q6_k", "q6k", 210, DenseLayout::Raw},
                    DenseDispatchCase{GGUF_TYPE_Q6_K, "q6_k", "q6k", 210, DenseLayout::Shuffled},
                    DenseDispatchCase{GGUF_TYPE_Q8_0, "q8_0", "q8_0", 272, DenseLayout::Raw},
                    DenseDispatchCase{GGUF_TYPE_Q8_0, "q8_0", "q8_0", 272, DenseLayout::Shuffled}),
    [](const testing::TestParamInfo<DenseDispatchCase>& info) {
        const auto layout = info.param.layout;
        const char* name = layout == DenseLayout::Raw                 ? "Raw"
                           : layout == DenseLayout::Shuffled          ? "Shuffled"
                           : layout == DenseLayout::RawUnaligned      ? "RawUnaligned"
                                                                      : "ShuffledGemmUnaligned";
        return std::string(info.param.fixture) + "_" + name;
    });
#endif

#ifdef GGUF_GPU_ZE_FALLBACK_TESTS
class GGUFZeDenseFallback : public GGUFProjection,
                            public testing::WithParamInterface<std::pair<GgufTensorType, const char*>> {};

TEST_P(GGUFZeDenseFallback, CompilesNativeFileProjectionWithoutMutatingSource) {
    const auto [type, fixture] = GetParam();
    ov::Core core;
    try {
        RecordProperty("device", core.get_property("GPU", ov::device::full_name));
    } catch (const ov::Exception& error) {
        GTEST_SKIP() << error.what();
    }
    const auto runtime = core.get_property("GPU", "GPU_RUNTIME_TYPE").as<std::string>();
    RecordProperty("runtime", runtime);
    ASSERT_EQ(runtime, "ZE");
    constexpr size_t width = 256;
    constexpr size_t channels = 4;
    const auto payload = load_npy<uint8_t>(std::string(fixture) + "_qbytes");
    const auto path = write_projection_model(width, type, payload, channels);
    ASSERT_FALSE(path.empty());
    const auto model = file_projection_model(path, width);
    const auto fc = model->get_results()[0]->get_input_node_shared_ptr(0);
    const auto weights = ov::as_type_ptr<ov::op::internal::GGUFFileWeight>(fc->get_input_node_shared_ptr(1));
    ASSERT_TRUE(weights);
    const auto restored = ov_gguf_test::reload_ir_model(model);
    const auto precision = ov::hint::inference_precision(ov::element::f32);
    auto compatible = model->clone();
    ASSERT_TRUE(ov::pass::ConvertGGUFFileWeights().run_on_model(compatible));
    auto actual = core.compile_model(model, "GPU", precision).create_infer_request();
    auto from_ir = core.compile_model(restored, "GPU", precision).create_infer_request();
    auto reference = core.compile_model(compatible, "GPU", precision).create_infer_request();
    for (const size_t rows : {1u, 33u}) {
        SCOPED_TRACE(rows);
        ov::Tensor input(ov::element::f32, {rows, width});
        std::fill_n(input.data<float>(), input.get_size(), 0.f);
        for (size_t row = 0; row < rows; ++row) {
            input.data<float>()[row * width + (7 * row + 13) % width] = 1.f;
        }
        actual.set_input_tensor(input);
        from_ir.set_input_tensor(input);
        reference.set_input_tensor(input);
        actual.infer();
        from_ir.infer();
        reference.infer();
        const auto result = actual.get_output_tensor();
        const auto restored_result = from_ir.get_output_tensor();
        const auto expected = reference.get_output_tensor();
        ASSERT_EQ(result.get_shape(), (ov::Shape{rows, channels}));
        ASSERT_EQ(result.get_shape(), expected.get_shape());
        ASSERT_EQ(result.get_shape(), restored_result.get_shape());
        ASSERT_EQ(result.get_element_type(), restored_result.get_element_type());
        EXPECT_EQ(std::memcmp(result.data(), restored_result.data(), result.get_byte_size()), 0);
        EXPECT_EQ(std::memcmp(result.data(), expected.data(), result.get_byte_size()), 0);
    }
    EXPECT_EQ(model->get_results()[0]->get_input_node_shared_ptr(0), fc);
    ASSERT_EQ(fc->get_input_node_shared_ptr(1), weights);
    ASSERT_EQ(weights->packed_bytes()->get_byte_size(), payload.size());
    EXPECT_EQ(std::memcmp(weights->packed_bytes()->get_data_ptr(), payload.data(), payload.size()), 0);
}

INSTANTIATE_TEST_SUITE_P(Ze,
                         GGUFZeDenseFallback,
                         testing::Values(std::make_pair(GGUF_TYPE_Q4_0, "q4_0"),
                                         std::make_pair(GGUF_TYPE_Q4_1, "q4_1"),
                                         std::make_pair(GGUF_TYPE_Q4_K, "q4_k"),
                                         std::make_pair(GGUF_TYPE_Q5_K, "q5_k"),
                                         std::make_pair(GGUF_TYPE_Q6_K, "q6_k"),
                                         std::make_pair(GGUF_TYPE_Q8_0, "q8_0")),
                         [](const testing::TestParamInfo<GGUFZeDenseFallback::ParamType>& info) {
                             return info.param.second;
                         });
#endif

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
        {reference_path, ov::AnyMap{}},
        {path(0), ov::AnyMap{}, true},
        {std::vector<std::filesystem::path>{path(1), path(0)}, true,
         ov::AnyMap{}},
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
