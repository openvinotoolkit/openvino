// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/core/weight_sharing_util.hpp"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "common_test_utils/common_utils.hpp"
#include "common_test_utils/test_assertions.hpp"
#include "openvino/core/model.hpp"
#include "openvino/core/rt_info/weightless_caching_attributes.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/runtime/aligned_buffer.hpp"
#include "openvino/runtime/shared_buffer.hpp"
#include "openvino/util/file_util.hpp"
#include "openvino/util/memory.hpp"
#include "openvino/util/mmap_object.hpp"
#include "openvino/util/variant_visitor.hpp"

namespace ov::test {

using ov::op::v0::Parameter, ov::op::v0::Constant, ov::op::v1::Add;

class WeightShareExtensionTest : public testing::Test {
protected:
    void SetUp() override {
        ov::util::create_directory_recursive(test_dir);
    }

    void TearDown() override {
        if (util::directory_exists(test_dir)) {
            std::filesystem::remove_all(test_dir);
        }
    }

    void store_weights(const std::filesystem::path& path, const void* data, size_t size) {
        if (std::ofstream out_file(path, std::ios::binary); out_file.is_open()) {
            out_file.write(reinterpret_cast<const char*>(data), size);
        } else {
            FAIL() << "Failed to open file for writing: " << path;
        }
    }

    void create_test_weights_file(const std::filesystem::path& path, size_t size = 4000) {
        auto weights = ov::Tensor(ov::element::f32, Shape{size});
        std::generate_n(weights.data<float>(), weights.get_size(), [n = 0.0f]() mutable {
            return n++;
        });
        store_weights(path, weights.data(), weights.get_byte_size());
    }

    std::filesystem::path test_dir = utils::generateTestFilePrefix();
};

const auto read_mmap_into_aligned_buffer = [](const std::filesystem::path& path) -> std::shared_ptr<ov::AlignedBuffer> {
    if (auto mmap_obj = ov::load_mmap_object(path)) {
        return std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::MappedMemory>>>(mmap_obj->data(),
                                                                                     mmap_obj->size(),
                                                                                     mmap_obj);
    } else {
        return nullptr;
    }
};

const auto create_test_model = []() {
    auto weights = ov::Tensor(ov::element::f32, Shape{2, 200});
    std::generate_n(weights.data<float>(), weights.get_size(), [n = 0.0f]() mutable {
        return n++;
    });

    auto param = std::make_shared<Parameter>(ov::element::f32, weights.get_shape());
    auto add = std::make_shared<Add>(param, std::make_shared<Constant>(weights));
    return std::make_shared<ov::Model>(add->outputs(), "TestModel");
};

const auto create_test_model_weights_from_file = [](const std::filesystem::path& weights_path) {
    auto w_buff = ov::load_mmap_object(weights_path);

    auto w1 =
        std::make_shared<SharedBuffer<std::shared_ptr<ov::MappedMemory>>>(w_buff->data(), w_buff->size() / 2, w_buff);
    auto w2 = std::make_shared<SharedBuffer<std::shared_ptr<ov::MappedMemory>>>(w_buff->data() + w_buff->size() / 2,
                                                                                w_buff->size() / 2,
                                                                                w_buff);

    auto param = std::make_shared<Parameter>(ov::element::f32, Shape{2, 2000});
    auto add = std::make_shared<Add>(param, std::make_shared<Constant>(element::f32, Shape{1, 2000}, w1));
    add = std::make_shared<Add>(add, std::make_shared<Constant>(element::f32, Shape{1, 2000}, w2));
    return std::make_shared<ov::Model>(add->outputs(), "Test model weight from file");
};

TEST_F(WeightShareExtensionTest, get_constant_id_no_descriptor) {
    auto constant = Constant(element::i64, Shape{2, 2}, std::vector<int64_t>{1, 2, 3, 4});

    EXPECT_EQ(weight_sharing::Extension::get_constant_source_id(constant), weight_sharing::invalid_source_id);
    EXPECT_EQ(weight_sharing::Extension::get_constant_id(constant), weight_sharing::invalid_constant_id);
}

TEST_F(WeightShareExtensionTest, get_constant_id_with_descriptor) {
    const auto w_path = test_dir / "weights.bin";
    create_test_weights_file(w_path);
    auto w_buffer = ov::load_mmap_object(w_path);
    auto w1 = std::make_shared<SharedBuffer<std::shared_ptr<ov::MappedMemory>>>(w_buffer->data() + 200,
                                                                                sizeof(float) * 200,
                                                                                w_buffer);
    auto constant = Constant(element::f32, Shape{200}, w1);

    EXPECT_NE(weight_sharing::Extension::get_constant_source_id(constant), weight_sharing::invalid_source_id);
    EXPECT_NE(weight_sharing::Extension::get_constant_id(constant), weight_sharing::invalid_constant_id);
}

TEST_F(WeightShareExtensionTest, get_constant_source_buffer_check_id) {
    const auto w_path = test_dir / "weights.bin";
    create_test_weights_file(w_path);

    auto w_buffer = ov::load_mmap_object(w_path);
    auto w1 = std::make_shared<SharedBuffer<std::shared_ptr<ov::MappedMemory>>>(w_buffer->data() + 200,
                                                                                sizeof(float) * 200,
                                                                                w_buffer);
    auto constant = Constant(element::f32, Shape{200}, w1);

    const auto src_buffer = weight_sharing::Extension::get_constant_source_buffer(constant);
    ASSERT_TRUE(src_buffer);
    const auto src_id = src_buffer->get_id();
    ASSERT_TRUE(src_id);
    EXPECT_NE(*src_id, weight_sharing::invalid_source_id);
}

TEST_F(WeightShareExtensionTest, constant_from_mapped_memory_has_identity_of_shared_buffer) {
    const auto w_path = test_dir / "weights.bin";
    constexpr size_t size = 16;
    create_test_weights_file(w_path, size);

    const auto w_buffer = ov::load_mmap_object(w_path);
    const auto wrapped = std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::MappedMemory>>>(w_buffer->data(),
                                                                                               w_buffer->size(),
                                                                                               w_buffer);
    auto constant = Constant(element::f32, Shape{size}, w_buffer);
    auto wrapped_constant = Constant(element::f32, Shape{size}, wrapped);

    EXPECT_EQ(constant.get_data_ptr(), w_buffer->data());
    EXPECT_NE(weight_sharing::Extension::get_constant_source_id(constant), weight_sharing::invalid_source_id);
    EXPECT_EQ(weight_sharing::Extension::get_constant_source_id(constant),
              weight_sharing::Extension::get_constant_source_id(wrapped_constant));
    EXPECT_EQ(weight_sharing::Extension::get_constant_id(constant),
              weight_sharing::Extension::get_constant_id(wrapped_constant));
    EXPECT_NE(weight_sharing::Extension::get_constant_source_buffer(constant), nullptr);
}

TEST_F(WeightShareExtensionTest, constant_from_mapped_memory_source_outlives_lookup) {
    const auto w_path = test_dir / "weights.bin";
    create_test_weights_file(w_path, 16);
    const auto w_buffer = ov::load_mmap_object(w_path);
    const auto constant = std::make_shared<Constant>(element::f32, Shape{16}, w_buffer);
    const auto model = std::make_shared<ov::Model>(constant->outputs(), ParameterVector{});
    const auto source_id = wsh::Extension::get_constant_source_id(*constant);
    wsh::Context ctx;

    ASSERT_TRUE(wsh::set_weight_source(ctx, *constant));
    EXPECT_EQ(wsh::get_source_buffer(ctx, source_id), w_buffer);

    const auto sources = wsh::Extension::get_weight_sources(*model);
    ASSERT_EQ(sources.count(source_id), 1);
    EXPECT_EQ(sources.at(source_id).m_weights.lock(), w_buffer);
}

TEST_F(WeightShareExtensionTest, get_constant_sources_for_model_with_no_source_tags) {
    auto model = create_test_model();
    auto weight_sources = weight_sharing::Extension::get_weight_sources(*model);
    EXPECT_TRUE(weight_sources.empty());
}

TEST_F(WeightShareExtensionTest, get_constant_sources_for_model_with_source_id) {
    const auto weights_path = test_dir / "weights.bin";
    create_test_weights_file(weights_path);

    auto model = create_test_model_weights_from_file(weights_path);
    auto weight_sources = weight_sharing::Extension::get_weight_sources(*model);
    ASSERT_GE(weight_sources.size(), 1);

    const auto& wt_weak_buffer = weight_sources.begin()->second;
    auto buffer = wt_weak_buffer.m_weights.lock();
    ASSERT_TRUE(buffer);
    EXPECT_EQ(buffer->size(), sizeof(float) * 4000);
}

TEST_F(WeightShareExtensionTest, make_constant_map_for_model_with_no_source_tags) {
    auto model = create_test_model();
    auto constant_map = weight_sharing::Extension::get_weight_registry(*model);
    EXPECT_TRUE(constant_map.empty());
}

TEST_F(WeightShareExtensionTest, make_constant_map_model_has_tagged_data_source) {
    const auto weights_path = test_dir / "weights.bin";
    create_test_weights_file(weights_path);

    auto model = create_test_model_weights_from_file(weights_path);
    auto constant_map = weight_sharing::Extension::get_weight_registry(*model);
    EXPECT_GE(constant_map.size(), 1);
}

TEST_F(WeightShareExtensionTest, get_constant_origin_desc_no_wl_set) {
    auto c = Constant(element::f32, Shape{2, 2}, std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f});
    ASSERT_FALSE(weight_sharing::Extension::get_constant_origin(c).has_value());
}

TEST_F(WeightShareExtensionTest, set_mapped_weight_buffer) {
    const auto weights_path = test_dir / "weights.bin";
    create_test_weights_file(weights_path);
    weight_sharing::Context shared_ctx;

    auto buffer = read_mmap_into_aligned_buffer(weights_path);
    ASSERT_TRUE(weight_sharing::set_weight_source(shared_ctx, buffer));
    EXPECT_EQ(shared_ctx.m_cache_sources.size(), 1);
    EXPECT_EQ(shared_ctx.m_runtime_sources.size(), 0);
}

TEST_F(WeightShareExtensionTest, set_mapped_weight_buffer_as_rt_data) {
    const auto weights_path = test_dir / "weights.bin";
    create_test_weights_file(weights_path);
    weight_sharing::Context shared_ctx;

    auto buffer = read_mmap_into_aligned_buffer(weights_path);
    ASSERT_TRUE(weight_sharing::set_runtime_weight_source(shared_ctx, buffer));
    EXPECT_EQ(shared_ctx.m_cache_sources.size(), 0);
    EXPECT_EQ(shared_ctx.m_runtime_sources.size(), 1);
}

TEST_F(WeightShareExtensionTest, set_aligned_weight_buffer) {
    weight_sharing::Context shared_ctx;
    auto buffer = std::make_shared<ov::AlignedBuffer>(4000);
    auto wt_buffer = std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::AlignedBuffer>>>(
        buffer->data_as<char>(),
        buffer->size(),
        buffer,
        ov::create_base_descriptor(12, 0, buffer));

    ASSERT_TRUE(weight_sharing::set_weight_source(shared_ctx, wt_buffer));
    EXPECT_EQ(shared_ctx.m_cache_sources.size(), 1);
    EXPECT_EQ(shared_ctx.m_cache_sources.count(12), 1);
}

TEST_F(WeightShareExtensionTest, set_null_aligned_weight_buffer) {
    weight_sharing::Context shared_ctx;
    std::shared_ptr<ov::AlignedBuffer> buffer = nullptr;
    ASSERT_FALSE(weight_sharing::set_weight_source(shared_ctx, buffer));
}

TEST_F(WeightShareExtensionTest, set_aligned_weight_buffer_no_tag) {
    weight_sharing::Context shared_ctx;
    auto buffer = std::make_shared<ov::AlignedBuffer>(4000);

    ASSERT_FALSE(weight_sharing::set_weight_source(shared_ctx, buffer));
}

TEST_F(WeightShareExtensionTest, set_aligned_weight_buffer_invalid_tag) {
    weight_sharing::Context shared_ctx;
    auto buffer = std::make_shared<ov::AlignedBuffer>(4000);

    ASSERT_FALSE(weight_sharing::set_weight_source(shared_ctx, buffer));
}

TEST_F(WeightShareExtensionTest, set_constant_buffer_with_no_id) {
    weight_sharing::Context shared_ctx;

    auto c = Constant(element::f32, Shape{2, 2}, std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f});
    auto buffer = std::make_shared<ov::AlignedBuffer>(4000);

    ASSERT_FALSE(weight_sharing::set_constant(shared_ctx, c));
}

TEST_F(WeightShareExtensionTest, set_constant_buffer_with_id) {
    weight_sharing::Context shared_ctx;

    auto buffer = std::make_shared<ov::AlignedBuffer>(4000);
    auto wt_buffer = std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::AlignedBuffer>>>(
        buffer->data_as<char>() + 100,
        buffer->size() - 100,
        buffer,
        ov::create_base_descriptor(12, 0, buffer));
    auto c = Constant(element::f32, Shape{975}, wt_buffer);

    ASSERT_TRUE(weight_sharing::set_constant(shared_ctx, c));
    const auto& [const_offset, const_size, const_type] = shared_ctx.m_weight_registry[12][100];
    EXPECT_EQ(const_offset, 100);
    EXPECT_EQ(const_size, 4000 - 100);
    EXPECT_EQ(const_type, element::f32);
}

TEST_F(WeightShareExtensionTest, get_origin_meta_data_from_constant) {
    auto c = Constant(element::f32, Shape{2, 2}, std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f});
    c.get_rt_info()[ov::WeightlessCacheAttribute::get_type_info_static()] =
        ov::WeightlessCacheAttribute{32, 0, element::f64};

    const auto origin_desc = weight_sharing::Extension::get_constant_origin(c);

    ASSERT_TRUE(origin_desc.has_value());
    EXPECT_EQ(origin_desc->m_id, weight_sharing::invalid_source_id);
    EXPECT_EQ(origin_desc->m_offset, 0);
    EXPECT_EQ(origin_desc->m_size, 32);
    EXPECT_EQ(origin_desc->m_type, element::f64);
}

TEST_F(WeightShareExtensionTest, get_constant_buffer_for_null_weights) {
    weight_sharing::Context shared_ctx;

    const auto weights_path = test_dir / "weights.bin";
    create_test_weights_file(weights_path);
    auto wt_buffer = read_mmap_into_aligned_buffer(weights_path);

    EXPECT_TRUE(weight_sharing::set_weight_source(shared_ctx, wt_buffer));
    auto c = Constant(element::f32,
                      Shape{10},
                      std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::AlignedBuffer>>>(wt_buffer->data_as<char>(),
                                                                                             4 * 10,
                                                                                             wt_buffer));
    weight_sharing::set_constant(shared_ctx, c);

    const auto c_id = wsh::Extension::get_constant_id(c);
    auto constant_buffer = weight_sharing::get_buffer(shared_ctx, wt_buffer, c_id);
    ASSERT_TRUE(constant_buffer);

    std::shared_ptr<ov::MappedMemory> wt_null;
    constant_buffer = weight_sharing::get_buffer(shared_ctx, wt_null, c_id);
    ASSERT_FALSE(constant_buffer);
}

TEST_F(WeightShareExtensionTest, rebuild_constant_from_shared_context) {
    const auto weights_path = test_dir / "weights.bin";
    create_test_weights_file(weights_path);

    // create shared context with constant map for model
    uint64_t source_id_a{};
    const weight_sharing::WeightMetaData const_a_1{0, 200, element::f32};
    const weight_sharing::WeightMetaData const_a_2{200, 20, element::f32};

    weight_sharing::Context shared_ctx;

    // create model, which has been stored to blob
    auto [model, ref_data] = [&]() -> std::tuple<std::shared_ptr<ov::Model>, std::vector<float>> {
        auto w_mmap = read_mmap_into_aligned_buffer(weights_path);
        source_id_a = w_mmap->get_descriptor()->get_id();
        // plugin can created shared context for model and store buffer with tag
        ov::wsh::set_weight_source(shared_ctx, w_mmap);
        const auto& [c1_offset, c1_size, c1_type] = const_a_1;
        auto w1 =
            std::make_shared<SharedBuffer<std::shared_ptr<ov::AlignedBuffer>>>(w_mmap->data_as<char>() + c1_offset,
                                                                               c1_size,
                                                                               w_mmap);

        const auto& [c2_offset, c2_size, c2_type] = const_a_2;
        auto w2 =
            std::make_shared<SharedBuffer<std::shared_ptr<ov::AlignedBuffer>>>(w_mmap->data_as<char>() + c2_offset,
                                                                               c2_size,
                                                                               w_mmap);

        auto c1 = std::make_shared<Constant>(c1_type, Shape{5, 10}, w1);
        auto c2 = std::make_shared<Constant>(c2_type, Shape{5, 1}, w2);
        EXPECT_EQ(weight_sharing::Extension::get_constant_source_id(*c1), source_id_a);
        EXPECT_EQ(weight_sharing::Extension::get_constant_id(*c1), c1_offset);
        EXPECT_TRUE(weight_sharing::set_constant(shared_ctx, *c1));
        EXPECT_TRUE(weight_sharing::set_constant(shared_ctx, *c2));

        auto param = std::make_shared<Parameter>(ov::element::f32, Shape{1, 1});
        auto add = std::make_shared<Add>(param, c2);

        return std::make_tuple(std::make_shared<ov::Model>(add->outputs(), "Test model weight from file"),
                               c2->cast_vector<float>());
    }();

    // plugin build constant from shared context, weight buffer exists in memory
    {
        // the constant meta data read from blob (source ID, constant ID, shape)
        const auto const_src_id_from_blob = source_id_a;
        const auto const_id_from_blob = 200;
        const auto shape_from_blob = Shape{5, 1};

        // re-create constant buffer from shared context by IDs
        auto constant_buffer = weight_sharing::get_buffer(shared_ctx, const_src_id_from_blob, const_id_from_blob);
        ASSERT_TRUE(constant_buffer);
        ASSERT_TRUE(constant_buffer->get_id());
        EXPECT_EQ(*constant_buffer->get_id(), const_src_id_from_blob);

        const auto& c_type = shared_ctx.m_weight_registry[const_src_id_from_blob][const_id_from_blob].m_type;
        auto c = std::make_shared<Constant>(c_type, shape_from_blob, constant_buffer);

        EXPECT_EQ(c->cast_vector<float>(), ref_data);
        EXPECT_EQ(weight_sharing::Extension::get_constant_source_id(*c), const_src_id_from_blob);
        EXPECT_EQ(weight_sharing::Extension::get_constant_id(*c), const_id_from_blob);
    }
    // release model the shared context buffer will be not available
    model.reset();
    // plugin build constant from shared context but weight buffer has been released
    {
        // the constant meta data read from blob (source ID, constant ID, shape)
        const auto const_src_id_from_blob = source_id_a;
        const auto const_id_from_blob = 200;
        const auto shape_from_blob = Shape{5, 1};

        // get constant source buffer fail as not exists in memory
        auto weight_buffer = ov::wsh::get_source_buffer(shared_ctx, const_src_id_from_blob);
        ASSERT_FALSE(weight_buffer);
        auto constant_buffer = ov::wsh::get_buffer(shared_ctx, const_src_id_from_blob, const_id_from_blob);
        ASSERT_FALSE(constant_buffer);

        // constant can not be rebuild from shared context by IDs, restore manually
        const auto& c_type = shared_ctx.m_weight_registry[const_src_id_from_blob][const_id_from_blob].m_type;
        // restore weight buffer from file
        auto w_buffer = load_mmap_object(weights_path);
        ASSERT_TRUE(w_buffer);
        // recreate constant buffer with weight_buffer as hint
        constant_buffer = weight_sharing::get_buffer(shared_ctx, w_buffer, const_id_from_blob);
        ASSERT_TRUE(constant_buffer);

        auto c = std::make_shared<Constant>(c_type, shape_from_blob, constant_buffer);
        EXPECT_EQ(c->cast_vector<float>(), ref_data);
        EXPECT_EQ(ov::wsh::Extension::get_constant_source_id(*c), const_src_id_from_blob);
        EXPECT_EQ(ov::wsh::Extension::get_constant_id(*c), const_id_from_blob);
    }
}

TEST_F(WeightShareExtensionTest, get_buffer_by_source_id_oob_throws) {
    weight_sharing::Context ctx;
    const weight_sharing::DataID source_id = 42;
    const weight_sharing::DataID const_id = 0;

    auto raw = std::make_shared<ov::AlignedBuffer>(20);
    auto src_buf = std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::AlignedBuffer>>>(
        raw->data_as<char>(),
        raw->size(),
        raw,
        ov::create_base_descriptor(source_id, 0, raw));
    ctx.m_cache_sources[source_id] = {"test", src_buf};
    ctx.m_weight_registry[source_id][const_id] = {0, 0x1000000000ULL, element::f32};

    OV_EXPECT_THROW(weight_sharing::get_buffer(ctx, source_id, const_id), ov::Exception, testing::_);
}

TEST_F(WeightShareExtensionTest, get_buffer_by_aligned_buffer_oob_throws) {
    weight_sharing::Context ctx;
    const weight_sharing::DataID source_id = 43;
    const weight_sharing::DataID const_id = 0;

    auto raw = std::make_shared<ov::AlignedBuffer>(20);
    auto src_buf = std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::AlignedBuffer>>>(
        raw->data_as<char>(),
        raw->size(),
        raw,
        ov::create_base_descriptor(source_id, 0, raw));
    ctx.m_weight_registry[source_id][const_id] = {0, 0x1000000000ULL, element::f32};

    OV_EXPECT_THROW(weight_sharing::get_buffer(ctx, src_buf, const_id), ov::Exception, testing::_);
}

TEST_F(WeightShareExtensionTest, get_buffer_by_mmap_oob_throws) {
    const auto weights_path = test_dir / "weights.bin";
    create_test_weights_file(weights_path, /*size=*/5);

    weight_sharing::Context ctx;
    auto mmap = ov::load_mmap_object(weights_path);
    ASSERT_TRUE(mmap);
    const auto mmap_id = mmap->get_id();
    ASSERT_TRUE(mmap_id.has_value());
    const weight_sharing::DataID const_id = 0;
    ctx.m_weight_registry[mmap_id.value()][const_id] = {0, 0x1000000000ULL, element::f32};

    OV_EXPECT_THROW(weight_sharing::get_buffer(ctx, mmap, const_id), ov::Exception, testing::_);
}

TEST_F(WeightShareExtensionTest, get_buffer_by_ids_for_raw_mapped_memory_constant) {
    const auto w_path = test_dir / "weights.bin";
    create_test_weights_file(w_path, 16);
    const auto mapped = ov::load_mmap_object(w_path);
    const auto constant = std::make_shared<Constant>(element::f32, Shape{16}, mapped);
    wsh::Context ctx;

    ASSERT_TRUE(wsh::set_weight_source(ctx, *constant));
    ASSERT_TRUE(wsh::set_constant(ctx, *constant));

    const auto buffer = wsh::get_buffer(ctx,
                                        wsh::Extension::get_constant_source_id(*constant),
                                        wsh::Extension::get_constant_id(*constant));
    ASSERT_TRUE(buffer);
    EXPECT_EQ(buffer->data(), mapped->data());
    EXPECT_EQ(buffer->size(), constant->get_byte_size());
    EXPECT_EQ(buffer->get_id(), mapped->get_id());
}

TEST_F(WeightShareExtensionTest, get_buffer_by_raw_mapped_memory_source_and_constant_offset) {
    const auto w_path = test_dir / "weights.bin";
    create_test_weights_file(w_path, 16);
    const auto mapped = ov::load_mmap_object(w_path);
    constexpr size_t offset = 16, size = 32;
    wsh::Context ctx;
    ctx.m_weight_registry[*mapped->get_id()][offset] = {offset, size, element::f32};

    const auto buffer = wsh::get_buffer(ctx, mapped, offset);

    ASSERT_TRUE(buffer);
    EXPECT_EQ(buffer->data(), mapped->data() + offset);
    EXPECT_EQ(buffer->size(), size);
    EXPECT_EQ(buffer->get_id(), mapped->get_id());
    EXPECT_EQ(buffer->get_properties().offset, offset);
}

namespace {
class PlainMutableBuffer : public ov::util::IMutableBuffer {
public:
    explicit PlainMutableBuffer(size_t size, std::optional<uint64_t> id = std::nullopt) : m_data(size), m_id(id) {}

    const std::byte* data() const noexcept override {
        return m_data.data();
    }
    std::byte* data() noexcept override {
        return m_data.data();
    }
    size_t size() const noexcept override {
        return m_data.size();
    }
    const ov::util::MemoryProperties& get_properties() const noexcept override {
        return m_properties;
    }
    std::optional<uint64_t> get_id() const noexcept override {
        return m_id;
    }

    MOCK_METHOD(void, hint_evict, (size_t offset, size_t size), (noexcept, override));
    MOCK_METHOD(ov::util::PrefetchToken, hint_prefetch, (size_t offset, size_t size), (noexcept, override));

private:
    std::vector<std::byte> m_data;
    ov::util::MemoryProperties m_properties;
    std::optional<uint64_t> m_id;
};
}  // namespace

class WeightShareExtensionPlainBufferTest : public testing::Test {
protected:
    static constexpr size_t m_size = 4;
    std::shared_ptr<PlainMutableBuffer> m_buffer = std::make_shared<PlainMutableBuffer>(m_size * sizeof(float));
    std::shared_ptr<Constant> m_constant = std::make_shared<Constant>(element::f32, Shape{m_size}, m_buffer);
};

TEST_F(WeightShareExtensionPlainBufferTest, constant_has_no_source_ids_and_no_source_buffer) {
    EXPECT_EQ(wsh::Extension::get_constant_source_id(*m_constant), wsh::invalid_source_id);
    EXPECT_EQ(wsh::Extension::get_constant_id(*m_constant), wsh::invalid_constant_id);
    EXPECT_EQ(wsh::Extension::get_constant_source_buffer(*m_constant), nullptr);
}

TEST_F(WeightShareExtensionPlainBufferTest, constant_is_not_set_in_weight_registry) {
    wsh::WeightRegistry registry;

    EXPECT_FALSE(wsh::Extension::set_constant_in_weight_registry(registry, *m_constant));
    EXPECT_TRUE(registry.empty());
}

TEST_F(WeightShareExtensionPlainBufferTest, model_has_no_weight_registry_and_sources) {
    const auto param = std::make_shared<Parameter>(element::f32, Shape{m_size});
    const auto model = std::make_shared<ov::Model>(std::make_shared<Add>(param, m_constant)->outputs(), "Plain buffer");

    EXPECT_TRUE(wsh::Extension::get_weight_registry(*model).empty());
    EXPECT_TRUE(wsh::Extension::get_weight_sources(*model).empty());
}

TEST_F(WeightShareExtensionPlainBufferTest, memory_hints_are_not_forwarded_to_buffer) {
    EXPECT_CALL(*m_buffer, hint_evict(testing::_, testing::_)).Times(0);
    EXPECT_CALL(*m_buffer, hint_prefetch(testing::_, testing::_)).Times(0);

    wsh::Extension::hint_evict(*m_constant);
    EXPECT_FALSE(wsh::Extension::hint_prefetch(*m_constant).valid());
}

class WeightShareExtensionIdentifiedBufferTest : public testing::Test {
protected:
    static constexpr uint64_t m_source_id = 42;
    static constexpr size_t m_size = 16;
    std::shared_ptr<PlainMutableBuffer> m_buffer =
        std::make_shared<PlainMutableBuffer>(m_size * sizeof(float), m_source_id);
};

TEST_F(WeightShareExtensionIdentifiedBufferTest, constant_is_registered_by_buffer_id) {
    const auto constant = Constant(element::f32, Shape{m_size}, m_buffer);
    wsh::WeightRegistry registry;

    EXPECT_EQ(wsh::Extension::get_constant_source_id(constant), m_source_id);
    EXPECT_EQ(wsh::Extension::get_constant_source_buffer(constant), nullptr);
    EXPECT_TRUE(wsh::Extension::set_constant_in_weight_registry(registry, constant));
    EXPECT_EQ(registry.count(m_source_id), 1);
}

TEST_F(WeightShareExtensionIdentifiedBufferTest, get_buffer_by_source_buffer_and_constant_offset) {
    constexpr size_t offset = 8, size = 16;
    wsh::Context ctx;
    ctx.m_weight_registry[m_source_id][offset] = {offset, size, element::f32};

    const auto buffer = wsh::get_buffer(ctx, m_buffer, offset);

    ASSERT_TRUE(buffer);
    EXPECT_EQ(buffer->data(), m_buffer->data() + offset);
    EXPECT_EQ(buffer->size(), size);
    EXPECT_EQ(buffer->get_id(), m_source_id);
    EXPECT_EQ(buffer->get_properties().offset, offset);
}

TEST_F(WeightShareExtensionIdentifiedBufferTest, get_buffer_by_ids_from_context_source) {
    constexpr size_t offset = 8, size = 16;
    wsh::Context ctx;
    ctx.m_weight_registry[m_source_id][offset] = {offset, size, element::f32};

    ASSERT_TRUE(wsh::set_weight_source(ctx, m_buffer));
    EXPECT_EQ(wsh::get_source_buffer(ctx, m_source_id), m_buffer);

    const auto buffer = wsh::get_buffer(ctx, m_source_id, offset);
    ASSERT_TRUE(buffer);
    EXPECT_EQ(buffer->data(), m_buffer->data() + offset);
}

TEST_F(WeightShareExtensionIdentifiedBufferTest, memory_hints_are_forwarded_to_buffer) {
    auto constant = Constant(element::f32, Shape{m_size}, m_buffer);
    EXPECT_CALL(*m_buffer, hint_evict(0, std::dynamic_extent)).Times(1);
    EXPECT_CALL(*m_buffer, hint_prefetch(0, std::dynamic_extent)).Times(1);

    wsh::Extension::hint_evict(constant);
    wsh::Extension::hint_prefetch(constant);
}

}  // namespace ov::test
