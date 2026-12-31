// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "serialization.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <system_error>
#include <thread>

#include "attention.hpp"
#include "attn/attn_subgraph.hpp"
#include "common_test_utils/file_utils.hpp"
#include "common_test_utils/test_assertions.hpp"
#include "compiled_model.hpp"
#include "host_flash_attention.hpp"
#include "intel_npu/config/config.hpp"
#include "intel_npu/config/npuw.hpp"
#include "lazy_tensor.hpp"
#include "llm_test_helpers.hpp"
#include "model_builder.hpp"
#include "moe_transformations/moe_transformation.hpp"
#include "openvino/core/memory_util.hpp"
#include "openvino/core/parallel.hpp"
#include "openvino/core/rt_info/weightless_caching_attributes.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/openvino.hpp"
#include "openvino/runtime/iplugin.hpp"
#include "openvino/runtime/shared_buffer.hpp"
#include "openvino/util/mmap_object.hpp"
#include "pyramid_attention.hpp"
#include "spatial.hpp"
#include "unit_test_utils/mocks/openvino/runtime/mock_icore.hpp"
#include "weights_bank.hpp"

using ov::test::npuw::ModelBuilder;
using Gather = ov::npuw::Subgraph::Gather;
using QuantUnpackGather = ov::npuw::Subgraph::QuantUnpackGather;
using Stream = ov::npuw::s11n::Stream;
using ov::test::npuw::MockSubCompiledModel;
using ov::test::npuw::NullPlugin;

namespace {

std::shared_ptr<ov::Model> make_validation_model(std::size_t n_inputs) {
    ov::ParameterVector parameters;
    for (std::size_t i = 0; i < n_inputs; ++i) {
        parameters.push_back(std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1}));
    }
    return std::make_shared<ov::Model>(ov::ResultVector{}, parameters);
}

void expect_serialize_valid(const Gather& hg,
                            const QuantUnpackGather& qug,
                            std::size_t param_base,
                            std::size_t closure_size,
                            std::size_t n_model_inputs) {
    auto writer = ov::npuw::CompiledModelDescTestAccessor::make();
    auto plugin = std::make_shared<NullPlugin>();
    if (n_model_inputs != 0) {
        auto model = make_validation_model(n_model_inputs);
        ov::npuw::CompiledModelDescTestAccessor::compiled_model(writer) =
            ov::SoPtr<ov::ICompiledModel>{std::make_shared<MockSubCompiledModel>(model, plugin, ov::AnyMap{}), {}};
    }
    ov::npuw::CompiledModelDescTestAccessor::host_gather(writer) = hg;
    ov::npuw::CompiledModelDescTestAccessor::quant_unpack_gather(writer) = qug;
    ov::npuw::CompiledModelDescTestAccessor::param_base(writer) = param_base;
    auto& closure = ov::npuw::CompiledModelDescTestAccessor::closure(writer);
    closure.get().closure.resize(closure_size);
    closure.get().closure_uid.resize(closure_size, -1);
    closure.get().is_remote.assign(closure_size, false);

    std::stringstream ss;
    auto stream = Stream::writer(ss);
    writer.serialize(stream, {});
}

void expect_serialize_throws(const Gather& hg,
                             const QuantUnpackGather& qug,
                             std::size_t param_base,
                             std::size_t closure_size,
                             std::size_t n_model_inputs) {
    auto writer = ov::npuw::CompiledModelDescTestAccessor::make();
    auto plugin = std::make_shared<NullPlugin>();
    if (n_model_inputs != 0) {
        auto model = make_validation_model(n_model_inputs);
        ov::npuw::CompiledModelDescTestAccessor::compiled_model(writer) =
            ov::SoPtr<ov::ICompiledModel>{std::make_shared<MockSubCompiledModel>(model, plugin, ov::AnyMap{}), {}};
    }
    ov::npuw::CompiledModelDescTestAccessor::host_gather(writer) = hg;
    ov::npuw::CompiledModelDescTestAccessor::quant_unpack_gather(writer) = qug;
    ov::npuw::CompiledModelDescTestAccessor::param_base(writer) = param_base;
    auto& closure = ov::npuw::CompiledModelDescTestAccessor::closure(writer);
    closure.get().closure.resize(closure_size);
    closure.get().closure_uid.resize(closure_size, -1);
    closure.get().is_remote.resize(closure_size, false);

    std::stringstream ss;
    auto stream = Stream::writer(ss);
    writer.serialize(stream, {});
}

class MockRemoteContext : public ov::IRemoteContext {
    std::string m_name;

public:
    MockRemoteContext(std::string name) : m_name(std::move(name)) {}
    const std::string& get_device_name() const override {
        return m_name;
    }
    MOCK_METHOD(ov::SoPtr<ov::ITensor>,
                create_host_tensor,
                (const ov::element::Type type, const ov::Shape& shape),
                (override));
    MOCK_METHOD(const ov::AnyMap&, get_property, (), (const, override));
    MOCK_METHOD(ov::SoPtr<ov::IRemoteTensor>,
                create_tensor,
                (const ov::element::Type&, const ov::Shape&, const ov::AnyMap&),
                (override));
};

class SerializationNullPlugin : public ov::IPlugin {
public:
    std::shared_ptr<ov::ICompiledModel> compile_model(const std::shared_ptr<const ov::Model>&,
                                                      const ov::AnyMap&) const override {
        return {};
    }
    std::shared_ptr<ov::ICompiledModel> compile_model(const std::shared_ptr<const ov::Model>&,
                                                      const ov::AnyMap&,
                                                      const ov::SoPtr<ov::IRemoteContext>&) const override {
        return {};
    }
    std::shared_ptr<ov::ICompiledModel> import_model(std::istream&, const ov::AnyMap&) const override {
        return {};
    }
    std::shared_ptr<ov::ICompiledModel> import_model(std::istream&,
                                                     const ov::SoPtr<ov::IRemoteContext>&,
                                                     const ov::AnyMap&) const override {
        return {};
    }
    std::shared_ptr<ov::ICompiledModel> import_model(const ov::Tensor&, const ov::AnyMap&) const override {
        return {};
    }
    std::shared_ptr<ov::ICompiledModel> import_model(const ov::Tensor&,
                                                     const ov::SoPtr<ov::IRemoteContext>&,
                                                     const ov::AnyMap&) const override {
        return {};
    }
    ov::SupportedOpsMap query_model(const std::shared_ptr<const ov::Model>&, const ov::AnyMap&) const override {
        return {};
    }
    void set_property(const ov::AnyMap&) override {}
    ov::Any get_property(const std::string&, const ov::AnyMap&) const override {
        return {};
    }
    ov::SoPtr<ov::IRemoteContext> create_context(const ov::AnyMap&) const override {
        return {};
    }
    ov::SoPtr<ov::IRemoteContext> get_default_context(const ov::AnyMap&) const override {
        return {};
    }
};

constexpr char kExpectedOobIndexMessage[] = "CPU closure index is out of range";
constexpr char kExpectedClosureUidSizeMessage[] = "closure_uid size does not match closure size";
constexpr char kExpectedIsRemoteSizeMessage[] = "is_remote size does not match closure size";
constexpr char kExpectedLazyClosureSizeMessage[] = "lazy_closure size does not match closure size";
constexpr char kExpectedScalesSizeMessage[] = "scales size does not match closure size";
constexpr char kExpectedZeropsSizeMessage[] = "zerops size does not match closure size";
constexpr char kExpectedCpuCountMismatchMessage[] = "CPU closure ids count does not match CPU closure tensor count";
constexpr char kExpectedNonCpuCountMismatchMessage[] = "non-CPU closure ids count does not match non-CPU tensor count";
constexpr char kExpectedNonCpuOobIndexMessage[] = "non-CPU closure index is out of range";
constexpr char kExpectedCpuClassificationMismatchMessage[] = "CPU closure id does not match closure_uid classification";
constexpr char kExpectedNonCpuClassificationMismatchMessage[] =
    "non-CPU closure id does not match closure_uid classification";
constexpr char kExpectedDuplicateClosureIndexMessage[] = "duplicate closure index";
constexpr char kExpectedIncompleteClosurePartitionMessage[] = "closure ids do not cover the closure";
constexpr char kExpectedUninitializedCpuTensorMessage[] = "CPU closure tensor is uninitialized";
constexpr char kExpectedUninitializedNonCpuTensorMessage[] = "non-CPU closure tensor is uninitialized";

// Writes the fixed CompiledModelDesc prefix (funcall/spatial metadata) that
// precedes is_remote/closure_uid in every ORC blob, regardless of weightless mode.
void write_compiled_model_desc_prefix(ov::npuw::orc::Stream& writer) {
    std::optional<std::size_t> replaced_by = std::size_t{0};
    std::size_t param_base = 0u;
    bool forced_to_fcall = false;
    int64_t minus_one = -1;
    std::optional<ov::npuw::compiled::Spatial> spatial;
    writer & replaced_by & param_base & forced_to_fcall & minus_one & minus_one & minus_one & minus_one & minus_one &
        minus_one & minus_one & minus_one & spatial;
}

std::string make_blob_with_oob_cpu_closure_id(bool is_weightless) {
    using namespace ov::npuw::s11n;

    ExportWeightsContext ctx{is_weightless, {}};

    ov::Tensor cpu_tensor(ov::element::u8, ov::Shape{1u});
    cpu_tensor.data<uint8_t>()[0] = 0x7F;

    std::stringstream serialized(std::ios::in | std::ios::out | std::ios::binary);
    auto writer = Stream::writer(serialized);

    write_compiled_model_desc_prefix(writer);

    std::vector<bool> is_remote{false};
    std::vector<int64_t> closure_uid{-1};
    writer & is_remote & closure_uid;

    std::vector<ov::Tensor> scales;
    std::vector<ov::Tensor> zerops;
    if (is_weightless) {
        serialize_weightless(writer, scales, ctx);
        serialize_weightless(writer, zerops, ctx);
    } else {
        writer & scales & zerops;
    }

    std::size_t closure_size = 1u;
    writer & closure_size;
    const auto ids_vector_offset = static_cast<std::size_t>(serialized.tellp());

    std::vector<std::size_t> cpu_closure_ids{0u};
    writer & cpu_closure_ids;
    if (is_weightless) {
        std::vector<ov::Tensor> cpu_closures{cpu_tensor};
        serialize_weightless(writer, cpu_closures, ctx);

        std::size_t empty_non_cpu_tensors_ids_size = 0u;
        std::size_t empty_non_cpu_tensors_size = 0u;
        writer & empty_non_cpu_tensors_ids_size & empty_non_cpu_tensors_size;
    } else {
        transfer_tensor(writer, cpu_tensor);
    }

    std::string blob = serialized.str();
    const std::size_t vector_header_size = sizeof(std::size_t);
    const std::size_t vector_first_value_offset = ids_vector_offset + vector_header_size;
    if (blob.size() < vector_first_value_offset + sizeof(std::size_t)) {
        OPENVINO_THROW("Unable to patch serialized cpu_closure_ids: blob is shorter than expected");
    }

    const std::size_t oob_index = closure_size;
    std::memcpy(blob.data() + vector_first_value_offset, &oob_index, sizeof(oob_index));
    return blob;
}

// Builds a blob that stops right after closure_size, with is_remote/closure_uid/scales/zerops sized
// to (mis)match closure_size as requested. The importer is expected to throw before reading
// any further fields, so no closure/cpu-id payload needs to be written.
std::string make_blob_with_metadata_size(bool is_weightless,
                                         std::size_t closure_size,
                                         std::size_t is_remote_size,
                                         std::size_t closure_uid_size,
                                         std::size_t scales_size = 0u,
                                         std::size_t zerops_size = 0u) {
    using namespace ov::npuw::s11n;

    ExportWeightsContext ctx{is_weightless, {}};

    std::stringstream serialized(std::ios::in | std::ios::out | std::ios::binary);
    auto writer = Stream::writer(serialized);

    write_compiled_model_desc_prefix(writer);

    std::vector<bool> is_remote(is_remote_size, false);
    std::vector<int64_t> closure_uid(closure_uid_size, -1);
    writer & is_remote & closure_uid;

    std::vector<ov::Tensor> scales(scales_size, ov::Tensor(ov::element::f32, ov::Shape{1u}));
    std::vector<ov::Tensor> zerops(zerops_size, ov::Tensor(ov::element::f32, ov::Shape{1u}));
    if (is_weightless) {
        serialize_weightless(writer, scales, ctx);
        serialize_weightless(writer, zerops, ctx);
    } else {
        writer & scales & zerops;
    }

    writer & closure_size;

    return serialized.str();
}

// Builds a weightless-mode blob with a mismatch between the CPU closure ids and the number
// of CPU closure tensors actually written (the ids/tensors count check), or a mismatch
// between the non-CPU ids and non-CPU tensors (the second count check), or an out-of-range
// non-CPU closure index.
std::string make_weightless_blob_with_cpu_or_non_cpu_mismatch(std::size_t cpu_ids_count,
                                                              std::size_t cpu_tensors_count,
                                                              std::size_t non_cpu_ids_count,
                                                              std::size_t non_cpu_tensors_count,
                                                              std::size_t non_cpu_index) {
    using namespace ov::npuw::s11n;

    constexpr bool is_weightless = true;
    ExportWeightsContext ctx{is_weightless, {}};

    std::stringstream serialized(std::ios::in | std::ios::out | std::ios::binary);
    auto writer = Stream::writer(serialized);

    write_compiled_model_desc_prefix(writer);

    const std::size_t closure_size = 1u;
    std::vector<bool> is_remote{false};
    std::vector<int64_t> closure_uid{-1};
    writer & is_remote & closure_uid;

    std::vector<ov::Tensor> scales;
    std::vector<ov::Tensor> zerops;
    serialize_weightless(writer, scales, ctx);
    serialize_weightless(writer, zerops, ctx);

    writer & closure_size;

    std::vector<std::size_t> cpu_closure_ids(cpu_ids_count, 0u);
    writer & cpu_closure_ids;

    std::vector<ov::Tensor> cpu_closures;
    for (std::size_t i = 0; i < cpu_tensors_count; ++i) {
        ov::Tensor cpu_tensor(ov::element::u8, ov::Shape{1u});
        cpu_tensor.data<uint8_t>()[0] = 0x7F;
        cpu_closures.push_back(cpu_tensor);
    }
    serialize_weightless(writer, cpu_closures, ctx);

    std::vector<std::size_t> non_cpu_tensors_ids(non_cpu_ids_count, non_cpu_index);
    std::vector<ov::npuw::weights::LazyTensor> non_cpu_tensors(non_cpu_tensors_count);
    writer & non_cpu_tensors_ids & non_cpu_tensors;

    return serialized.str();
}

std::string make_weightless_blob_with_closure_classification(const std::vector<std::size_t>& cpu_closure_ids,
                                                             const std::vector<std::size_t>& non_cpu_tensors_ids,
                                                             bool initialize_cpu = true,
                                                             bool initialize_non_cpu = true) {
    using namespace ov::npuw::s11n;

    ExportWeightsContext ctx{true, {}};

    std::stringstream serialized(std::ios::in | std::ios::out | std::ios::binary);
    auto writer = Stream::writer(serialized);

    write_compiled_model_desc_prefix(writer);

    std::vector<bool> is_remote{false, false};
    std::vector<int64_t> closure_uid{-1, 1};
    writer & is_remote & closure_uid;

    std::vector<ov::Tensor> scales;
    std::vector<ov::Tensor> zerops;
    serialize_weightless(writer, scales, ctx);
    serialize_weightless(writer, zerops, ctx);

    std::size_t closure_size = 2u;
    writer & closure_size;

    writer & cpu_closure_ids;
    std::vector<ov::Tensor> cpu_closures(cpu_closure_ids.size());
    if (initialize_cpu) {
        for (auto& cpu_tensor : cpu_closures) {
            cpu_tensor = ov::Tensor(ov::element::u8, ov::Shape{1u});
            cpu_tensor.data<uint8_t>()[0] = 0x41;
        }
    }
    serialize_weightless(writer, cpu_closures, ctx);

    std::vector<ov::npuw::weights::LazyTensor> non_cpu_tensors(non_cpu_tensors_ids.size());
    if (initialize_non_cpu) {
        auto constant =
            std::make_shared<ov::op::v0::Constant>(ov::element::u8, ov::Shape{1u}, std::vector<uint8_t>{0x42});
        std::fill(non_cpu_tensors.begin(), non_cpu_tensors.end(), ov::npuw::weights::LazyTensor(constant));
    }
    writer & non_cpu_tensors_ids & non_cpu_tensors;

    return serialized.str();
}

void expect_tensors_equal(const ov::Tensor& expected, const ov::Tensor& actual) {
    ASSERT_EQ(static_cast<bool>(expected), static_cast<bool>(actual));
    if (!expected) {
        return;
    }

    EXPECT_EQ(expected.get_element_type(), actual.get_element_type());
    EXPECT_EQ(expected.get_shape(), actual.get_shape());
    ASSERT_EQ(expected.get_byte_size(), actual.get_byte_size());
    EXPECT_EQ(std::memcmp(expected.data(), actual.data(), expected.get_byte_size()), 0);
}

template <typename T>
std::shared_ptr<ov::op::v0::Constant> make_weightless_constant(const ov::element::Type& type,
                                                               const ov::Shape& shape,
                                                               const std::vector<T>& data,
                                                               std::size_t offset) {
    auto constant = std::make_shared<ov::op::v0::Constant>(type, shape, data);
    constant->get_rt_info()[ov::WeightlessCacheAttribute::get_type_info_static()] =
        ov::WeightlessCacheAttribute(constant->get_byte_size(), offset, type);
    return constant;
}

// Like make_weightless_constant(), but takes packed bytes - for sub-byte types they differ from the element count.
std::shared_ptr<ov::op::v0::Constant> make_weightless_constant_from_bytes(const ov::element::Type& type,
                                                                          const ov::Shape& shape,
                                                                          const std::vector<uint8_t>& bytes,
                                                                          std::size_t offset) {
    auto storage = std::make_shared<std::vector<uint8_t>>(bytes);
    auto constant = std::make_shared<ov::op::v0::Constant>(type, shape, storage->data(), storage);
    constant->get_rt_info()[ov::WeightlessCacheAttribute::get_type_info_static()] =
        ov::WeightlessCacheAttribute(constant->get_byte_size(), offset, type);
    return constant;
}

// RAII: a gtest ASSERT_* failure only returns from the enclosing helper, skipping trailing cleanup.
// Declare it before the LazyTensors: on Windows the file can't be removed while a mapping is open.
struct ScopedFile {
    explicit ScopedFile(std::filesystem::path p) : path(std::move(p)) {}
    ScopedFile(ScopedFile&&) = default;
    ScopedFile(const ScopedFile&) = delete;
    ScopedFile& operator=(const ScopedFile&) = delete;
    ~ScopedFile() {
        std::error_code ec;
        std::filesystem::remove(path, ec);  // never throws from a destructor
    }

    std::filesystem::path path;
};

ScopedFile write_binary_file(const std::string& tag, const std::vector<uint8_t>& bytes) {
    std::filesystem::path path = ov::test::utils::generateTestFilePrefix() + "_npuw_lazy_" + tag + "_weights.bin";
    {
        std::ofstream os(path, std::ios::binary);
        os.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    }
    return ScopedFile(std::move(path));
}

// Full import path of one weightless Const: serialize -> deserialize -> read_weight() (lazy-mmap)
// -> eval(). The file is `offset` filler + packed weight + `tail_size` filler: the leading filler
// proves the view starts at `offset`, and `tail_size == 0` is the exact-fit case.
void expect_lazy_weightless_mmap_roundtrip(const ov::element::Type& type,
                                           const ov::Shape& shape,
                                           std::size_t offset,
                                           std::size_t tail_size,
                                           const std::string& tag) {
    using namespace ov::npuw::s11n;

    const auto packed_size = ov::util::get_memory_size(type, ov::shape_size(shape));
    ASSERT_GT(packed_size, 0u);

    std::vector<uint8_t> payload(packed_size);
    for (std::size_t i = 0; i < payload.size(); ++i) {
        payload[i] = static_cast<uint8_t>(0x5Au + i);
    }

    auto constant = make_weightless_constant_from_bytes(type, shape, payload, offset);
    // The invariant the importer relies on: Constant::get_byte_size() is the *packed* size.
    ASSERT_EQ(constant->get_byte_size(), packed_size);

    std::vector<uint8_t> file_bytes(offset, 0xCCu);
    file_bytes.insert(file_bytes.end(), payload.begin(), payload.end());
    file_bytes.insert(file_bytes.end(), tail_size, 0xDDu);

    const ScopedFile weights_file = write_binary_file(tag, file_bytes);

    ov::npuw::weights::LazyTensor var(constant);
    ov::npuw::weights::LazyTensor res;

    std::stringstream ss;
    write(ss, var);
    read(ss, res);

    {
        auto mapped = ov::load_mmap_object(weights_file.path);
        ASSERT_NE(mapped, nullptr);
        auto weights = std::make_shared<Weights>(reinterpret_cast<char*>(mapped->data()), mapped->size(), mapped);

        // Non-null weights + weights_path + empty consts_cache -> lazy-mmap branch.
        ImportWeightsContext import_ctx{true, weights, weights_file.path.string(), {}, {}};
        ASSERT_NO_THROW(res.read_weight(import_ctx));
    }  // import-time mapping released here; eval() maps the file on its own

    ov::Tensor evaluated;
    ASSERT_NO_THROW(evaluated = res.eval());
    EXPECT_EQ(evaluated.get_element_type(), type);
    EXPECT_EQ(evaluated.get_shape(), shape);
    ASSERT_EQ(evaluated.get_byte_size(), packed_size);
    // The view must start exactly at `offset` - i.e. hold the payload, not the filler
    EXPECT_EQ(std::memcmp(static_cast<const ov::Tensor&>(evaluated).data(), payload.data(), packed_size), 0);
    expect_tensors_equal(var.eval(), evaluated);
}

// Same import path, but the weight description is malformed (by default: it does not fit the
// weights file). read_weight() must reject the blob instead of handing out an OOB view.
void expect_lazy_weightless_mmap_rejected(
    const ov::element::Type& type,
    const ov::Shape& shape,
    std::size_t offset,
    std::size_t file_size,
    const std::string& tag,
    const std::string& expected_message = "[NPU] ORC weight offset/size out of range") {
    using namespace ov::npuw::s11n;

    const auto packed_size = ov::util::get_memory_size(type, ov::shape_size(shape));
    auto constant = make_weightless_constant_from_bytes(type, shape, std::vector<uint8_t>(packed_size, 0u), offset);

    const ScopedFile weights_file = write_binary_file(tag, std::vector<uint8_t>(file_size, 0xABu));

    ov::npuw::weights::LazyTensor var(constant);
    ov::npuw::weights::LazyTensor res;

    std::stringstream ss;
    write(ss, var);
    read(ss, res);

    {
        auto mapped = ov::load_mmap_object(weights_file.path);
        ASSERT_NE(mapped, nullptr);
        auto weights = std::make_shared<Weights>(reinterpret_cast<char*>(mapped->data()), mapped->size(), mapped);

        ImportWeightsContext import_ctx{true, weights, weights_file.path.string(), {}, {}};
        // Match the message - read_weight() has several asserts, and ASSERT_THROW would pass on any of them.
        OV_EXPECT_THROW_HAS_SUBSTRING(res.read_weight(import_ctx), ov::AssertFailure, expected_message);
    }
}

// Rewrites one u64 field of an already serialized blob in place - safe because the ORC wire format
// is raw little-endian with no checksum (orc.hpp) and the section length is unchanged. `from` must
// be unique, so a format change turns the test red instead of patching a different field.
void patch_u64_field(std::string& blob, std::uint64_t from, std::uint64_t to) {
    char needle[sizeof(std::uint64_t)] = {};
    char replacement[sizeof(std::uint64_t)] = {};
    for (std::size_t i = 0; i < sizeof(std::uint64_t); ++i) {
        needle[i] = static_cast<char>((from >> (8 * i)) & 0xFFu);
        replacement[i] = static_cast<char>((to >> (8 * i)) & 0xFFu);
    }

    const auto pos = blob.find(needle, 0, sizeof(needle));
    ASSERT_NE(pos, std::string::npos) << "u64 field " << from << " not found in the serialized blob";
    ASSERT_EQ(blob.find(needle, pos + 1, sizeof(needle)), std::string::npos)
        << "u64 field " << from << " is not unique in the serialized blob";
    blob.replace(pos, sizeof(replacement), replacement, sizeof(replacement));
}

// Same path as expect_lazy_weightless_mmap_rejected(), but one u64 field is patched between write()
// and read(): a Constant can't hold a byte_size that disagrees with its shape, so this is the only
// way to reach the metadata-integrity assert.
void expect_lazy_weightless_mmap_crafted_rejected(
    const ov::element::Type& type,
    const ov::Shape& shape,
    std::size_t offset,
    std::size_t file_size,
    std::uint64_t patch_from,
    std::uint64_t patch_to,
    const std::string& tag,
    const std::string& expected_message = "[NPU] ORC weight byte_size does not match tensor shape") {
    using namespace ov::npuw::s11n;

    const auto packed_size = ov::util::get_memory_size(type, ov::shape_size(shape));
    auto constant = make_weightless_constant_from_bytes(type, shape, std::vector<uint8_t>(packed_size, 0u), offset);

    const ScopedFile weights_file = write_binary_file(tag, std::vector<uint8_t>(file_size, 0xABu));

    ov::npuw::weights::LazyTensor var(constant);
    ov::npuw::weights::LazyTensor res;

    std::stringstream out;
    write(out, var);
    std::string blob = out.str();
    ASSERT_NO_FATAL_FAILURE(patch_u64_field(blob, patch_from, patch_to));

    std::stringstream in(blob);
    read(in, res);

    {
        auto mapped = ov::load_mmap_object(weights_file.path);
        ASSERT_NE(mapped, nullptr);
        auto weights = std::make_shared<Weights>(reinterpret_cast<char*>(mapped->data()), mapped->size(), mapped);

        ImportWeightsContext import_ctx{true, weights, weights_file.path.string(), {}, {}};
        OV_EXPECT_THROW_HAS_SUBSTRING(res.read_weight(import_ctx), ov::AssertFailure, expected_message);
    }
}

ov::npuw::s11n::ImportWeightsContext::ConstsCache make_consts_cache(
    const std::vector<std::shared_ptr<ov::op::v0::Constant>>& constants) {
    ov::npuw::s11n::ImportWeightsContext::ConstsCache cache;
    for (const auto& constant : constants) {
        const auto attr = constant->get_rt_info()
                              .at(ov::WeightlessCacheAttribute::get_type_info_static())
                              .as<ov::WeightlessCacheAttribute>();
        cache[{attr.bin_offset, constant->get_byte_size()}] = constant;
    }
    return cache;
}

void expect_attention_equal(const ov::npuw::compiled::Attention& expected,
                            const ov::npuw::compiled::Attention& actual) {
    EXPECT_EQ(expected.query_size, actual.query_size);
    EXPECT_EQ(expected.context_size, actual.context_size);
    EXPECT_EQ(expected.params.size(), actual.params.size());
    for (std::size_t i = 0; i < expected.params.size(); ++i) {
        EXPECT_EQ(expected.params[i].idx, actual.params[i].idx);
        EXPECT_EQ(expected.params[i].dim, actual.params[i].dim);
    }
    EXPECT_EQ(expected.mask_idx, actual.mask_idx);
    expect_tensors_equal(expected.attend_all, actual.attend_all);
}

void expect_pyramid_attention_equal(const ov::npuw::compiled::PyramidAttentionContiguous& expected,
                                    const ov::npuw::compiled::PyramidAttentionContiguous& actual) {
    EXPECT_EQ(expected.original_query_length, actual.original_query_length);
    EXPECT_EQ(expected.full_context_size, actual.full_context_size);
    EXPECT_EQ(expected._context_lengths, actual._context_lengths);
    EXPECT_EQ(expected.global_mask_idx, actual.global_mask_idx);
    EXPECT_EQ(expected._data_left_aligned, actual._data_left_aligned);
    ASSERT_EQ(expected._attention_infos.size(), actual._attention_infos.size());
    for (std::size_t i = 0; i < expected._attention_infos.size(); ++i) {
        const auto& lhs = expected._attention_infos[i];
        const auto& rhs = actual._attention_infos[i];
        EXPECT_EQ(lhs.mask_idx_local, rhs.mask_idx_local);
        EXPECT_EQ(lhs.compiled_query_size, rhs.compiled_query_size);
        EXPECT_EQ(lhs.context_length, rhs.context_length);
        EXPECT_EQ(lhs.params.size(), rhs.params.size());
        for (std::size_t j = 0; j < lhs.params.size(); ++j) {
            EXPECT_EQ(lhs.params[j].idx, rhs.params[j].idx);
            EXPECT_EQ(lhs.params[j].dim, rhs.params[j].dim);
        }
    }
}

void expect_pyramid_attention_equal(const ov::npuw::compiled::PyramidAttentionBlock& expected,
                                    const ov::npuw::compiled::PyramidAttentionBlock& actual) {
    EXPECT_EQ(expected.original_query_length, actual.original_query_length);
    EXPECT_EQ(expected.full_context_size, actual.full_context_size);
    EXPECT_EQ(expected._context_lengths, actual._context_lengths);
    EXPECT_EQ(expected.past_key_block_global_param_indices, actual.past_key_block_global_param_indices);
    EXPECT_EQ(expected.past_value_block_global_param_indices, actual.past_value_block_global_param_indices);
    EXPECT_EQ(expected.global_mask_idx, actual.global_mask_idx);
    EXPECT_EQ(expected._data_left_aligned, actual._data_left_aligned);
    ASSERT_EQ(expected._attention_infos.size(), actual._attention_infos.size());
    for (std::size_t i = 0; i < expected._attention_infos.size(); ++i) {
        const auto& lhs = expected._attention_infos[i];
        const auto& rhs = actual._attention_infos[i];
        EXPECT_EQ(lhs.mask_idx_local, rhs.mask_idx_local);
        EXPECT_EQ(lhs.compiled_query_size, rhs.compiled_query_size);
        EXPECT_EQ(lhs.context_length, rhs.context_length);
        EXPECT_EQ(lhs.param_port_map, rhs.param_port_map);
        EXPECT_EQ(lhs.past_key_block_port_set, rhs.past_key_block_port_set);
        EXPECT_EQ(lhs.past_value_block_port_set, rhs.past_value_block_port_set);
    }
}

void expect_host_flash_attention_equal(const ov::npuw::compiled::HostFlashAttention& expected,
                                       const ov::npuw::compiled::HostFlashAttention& actual) {
    const auto& lhs = expected._sdpa_attention_info;
    const auto& rhs = actual._sdpa_attention_info;
    EXPECT_EQ(lhs._query_size, rhs._query_size);
    EXPECT_EQ(lhs._context_size, rhs._context_size);
    EXPECT_EQ(lhs._k_seq_dim, rhs._k_seq_dim);
    EXPECT_EQ(lhs._v_seq_dim, rhs._v_seq_dim);
    EXPECT_EQ(lhs._sdpa_indices.query, rhs._sdpa_indices.query);
    EXPECT_EQ(lhs._sdpa_indices.past_key_blocks, rhs._sdpa_indices.past_key_blocks);
    EXPECT_EQ(lhs._sdpa_indices.past_value_blocks, rhs._sdpa_indices.past_value_blocks);
    EXPECT_EQ(lhs._sdpa_indices.present_key, rhs._sdpa_indices.present_key);
    EXPECT_EQ(lhs._sdpa_indices.present_value, rhs._sdpa_indices.present_value);
    EXPECT_EQ(lhs._sdpa_indices.attention_mask, rhs._sdpa_indices.attention_mask);
    EXPECT_EQ(lhs._sdpa_indices.past_key_scale_blocks, rhs._sdpa_indices.past_key_scale_blocks);
    EXPECT_EQ(lhs._sdpa_indices.past_key_zp_blocks, rhs._sdpa_indices.past_key_zp_blocks);
    EXPECT_EQ(lhs._sdpa_indices.past_value_scale_blocks, rhs._sdpa_indices.past_value_scale_blocks);
    EXPECT_EQ(lhs._sdpa_indices.past_value_zp_blocks, rhs._sdpa_indices.past_value_zp_blocks);
    EXPECT_EQ(lhs._tile_input_indices.q, rhs._tile_input_indices.q);
    EXPECT_EQ(lhs._tile_input_indices.k, rhs._tile_input_indices.k);
    EXPECT_EQ(lhs._tile_input_indices.v, rhs._tile_input_indices.v);
    EXPECT_EQ(lhs._tile_input_indices.mask, rhs._tile_input_indices.mask);
    EXPECT_EQ(lhs._tile_input_indices.acc, rhs._tile_input_indices.acc);
    EXPECT_EQ(lhs._tile_input_indices.max, rhs._tile_input_indices.max);
    EXPECT_EQ(lhs._tile_input_indices.d, rhs._tile_input_indices.d);
    EXPECT_EQ(lhs._tile_input_indices.k_scale, rhs._tile_input_indices.k_scale);
    EXPECT_EQ(lhs._tile_input_indices.k_zp, rhs._tile_input_indices.k_zp);
    EXPECT_EQ(lhs._tile_input_indices.v_scale, rhs._tile_input_indices.v_scale);
    EXPECT_EQ(lhs._tile_input_indices.v_zp, rhs._tile_input_indices.v_zp);
    EXPECT_EQ(lhs._tile_output_indices.acc, rhs._tile_output_indices.acc);
    EXPECT_EQ(lhs._tile_output_indices.max, rhs._tile_output_indices.max);
    EXPECT_EQ(lhs._tile_output_indices.d, rhs._tile_output_indices.d);
    EXPECT_EQ(expected._past_tile_size, actual._past_tile_size);
    EXPECT_EQ(expected._final_tile_size, actual._final_tile_size);
    EXPECT_EQ(expected._can_use_tensor_view, actual._can_use_tensor_view);
}

void expect_moe_experts_equal(const ov::npuw::compiled::MoEExperts& expected,
                              const ov::npuw::compiled::MoEExperts& actual) {
    EXPECT_EQ(expected.num_experts, actual.num_experts);
    EXPECT_EQ(expected.expert_hidden_dim, actual.expert_hidden_dim);
    EXPECT_EQ(expected.num_active_experts, actual.num_active_experts);
    EXPECT_EQ(expected.input_token_count, actual.input_token_count);
    EXPECT_EQ(expected._router_scores.original, actual._router_scores.original);
    EXPECT_EQ(expected._router_scores.compiled, actual._router_scores.compiled);
    EXPECT_EQ(expected._expert_input.original, actual._expert_input.original);
    EXPECT_EQ(expected._expert_input.compiled, actual._expert_input.compiled);
    EXPECT_EQ(expected._param_mapping, actual._param_mapping);
}

void expect_moe_downstream_equal(const ov::npuw::compiled::MoEDownstream& expected,
                                 const ov::npuw::compiled::MoEDownstream& actual) {
    EXPECT_EQ(expected.total_experts_num, actual.total_experts_num);
    EXPECT_EQ(expected.active_experts_num, actual.active_experts_num);
    EXPECT_EQ(expected.expert_output_param_idx, actual.expert_output_param_idx);
}

void expect_lazy_tensor_transform_types_equal(const ov::npuw::weights::LazyTensor& expected,
                                              const ov::npuw::weights::LazyTensor& actual) {
    const auto expected_transforms = expected.get_transformations();
    const auto actual_transforms = actual.get_transformations();
    ASSERT_EQ(expected_transforms.size(), actual_transforms.size());
    for (std::size_t i = 0; i < expected_transforms.size(); ++i) {
        EXPECT_EQ(expected_transforms[i].index(), actual_transforms[i].index());
    }
}

std::string build_import_blob(ov::npuw::CompiledModelDescTestAccessor::SubmodelVec& descs,
                              bool is_weightless = false,
                              bool encrypted = false) {
    using namespace ov::npuw::orc;
    using ov::npuw::CompiledModel;
    using ov::npuw::CompiledModelDescTestAccessor;

    auto options_desc = std::make_shared<::intel_npu::OptionsDesc>();
    ::intel_npu::registerNPUWOptions(*options_desc);
    ::intel_npu::Config cfg(options_desc);
    cfg.update(std::map<std::string, std::string>{{"NPUW_DEVICES", "CPU"}});

    std::stringstream out(std::ios::in | std::ios::out | std::ios::binary);
    write_file_header(out, schema_npuw::NPUW_ORC_PARTITIONED_SCHEMA);

    auto write_children = [&](std::ostream& body) {
        ov::npuw::s11n::ExportWeightsContext weights_ctx{is_weightless, {}};
        for (auto& desc : descs) {
            with_leaf_section(body,
                              CompiledModelDescTestAccessor::SubmodelDesc::kOrcType,
                              CompiledModelDescTestAccessor::SubmodelDesc::kOrcVersion,
                              [&] {
                                  auto desc_stream = Stream::writer(body);
                                  desc.serialize(desc_stream, weights_ctx, std::size_t{0});
                              });
        }
        with_leaf_section(body, ov::npuw::weights::Bank::kOrcType, ov::npuw::weights::Bank::kOrcVersion, [&] {
            auto bank_stream = Stream::writer(body);
            std::string bank_name;
            bank_stream & bank_name;
            if (!is_weightless) {
                std::size_t bank_size = 0u;
                bank_stream & bank_size;
            }
        });
    };

    const auto flags = encrypted ? static_cast<SectionFlags>(SectionFlag::ENCRYPTED) : 0u;
    with_section(out, CompiledModel::kOrcType, CompiledModel::kOrcVersion, flags, [&] {
        with_leaf_section(out, META_SECTION_TYPE, 0u, [&] {
            auto meta = Stream::writer(out);
            std::string model_name = "import_validation";
            ov::ParameterVector parameters;  // no ports: keeps the routing tables trivially empty
            ov::NodeVector results;
            meta & model_name & parameters & results;

            std::vector<std::pair<std::size_t, std::size_t>> empty_port_links;
            std::map<std::size_t, std::vector<std::pair<std::size_t, std::size_t>>> empty_param_subscribers;
            std::map<std::pair<std::size_t, std::size_t>, std::pair<std::size_t, std::size_t>> empty_prev_output;
            meta & empty_port_links & empty_port_links & empty_param_subscribers & empty_prev_output;

            std::vector<std::string> dev_list{"CPU"};
            meta & dev_list;
            meta & cfg;

            ov::AnyMap non_npuw_props;
            meta & non_npuw_props;

            meta & is_weightless;

            ov::npuw::s11n::BF16Cache bf16_consts;
            meta & bf16_consts;
            if (encrypted) {
                std::stringstream payload;
                write_children(payload);
                auto encrypted_payload = payload.str();
                for (auto& byte : encrypted_payload) {
                    byte ^= 0x5A;
                }
                meta & encrypted_payload;
            }
        });

        if (!encrypted) {
            write_children(out);
        }
    });

    return out.str();
}

class FinalizationSubCompiledModel : public MockSubCompiledModel {
public:
    using MockSubCompiledModel::MockSubCompiledModel;

    ov::Any get_property(const std::string& name) const override {
        if (name == ov::execution_devices.name()) {
            return std::vector<std::string>{"GPU"};
        }
        return MockSubCompiledModel::get_property(name);
    }
};

void expect_weightless_import_finalization_failure(bool encrypted) {
    auto core = std::make_shared<testing::NiceMock<ov::MockICore>>();
    auto plugin = std::make_shared<NullPlugin>();
    plugin->set_core(core);
    auto submodel = std::make_shared<FinalizationSubCompiledModel>(make_validation_model(1), plugin, ov::AnyMap{});

    auto desc = ov::npuw::CompiledModelDescTestAccessor::make();
    ov::npuw::CompiledModelDescTestAccessor::compiled_model(desc) = {submodel, {}};
    desc.replaced_by = 0;  // a function body with a closure refers to itself; is_read_by_host() requires it
    auto& closure = ov::npuw::CompiledModelDescTestAccessor::closure(desc).get();
    closure.closure.resize(1);
    closure.closure_uid = {0};
    closure.is_remote = {false};
    auto constant = make_weightless_constant_from_bytes(ov::element::u8, ov::Shape{1}, {0x7F}, 0);
    desc.lazy_closure.emplace_back(constant);
    ov::npuw::CompiledModelDescTestAccessor::SubmodelVec descs;
    descs.push_back(std::move(desc));

    const auto weights_file = write_binary_file("finalization_failure", {0x7F});
    ov::AnyMap properties{{ov::weights_path.name(), weights_file.path.string()}};
    if (encrypted) {
        auto codec = [](const std::string& input) {
            auto output = input;
            for (auto& byte : output) {
                byte ^= 0x5A;
            }
            return output;
        };
        properties[ov::cache_encryption_callbacks.name()] = ov::EncryptionCallbacks{codec, codec};
    }

    EXPECT_CALL(*core, import_model(testing::A<std::istream&>(), testing::A<const std::string&>(), testing::_))
        .WillOnce(testing::Return(ov::SoPtr<ov::ICompiledModel>{submodel, {}}));
    EXPECT_CALL(*core, get_default_context("GPU")).WillOnce([](const std::string&) -> ov::SoPtr<ov::IRemoteContext> {
        OPENVINO_THROW("Injected weights finalization allocation failure");
    });

    std::stringstream input(build_import_blob(descs, true, encrypted));
    OV_EXPECT_THROW_HAS_SUBSTRING(ov::npuw::CompiledModel::import_model(input, plugin, properties),
                                  ov::Exception,
                                  "Injected weights finalization allocation failure");
}

// The funcall closure is larger than its body's inputs: only validate_submodels() rejects it, and the body's
// bank-tracked closure makes the weights bank consumption fail with a different error if it ran first.
void expect_funcall_closure_overflow_rejected_before_weights_bank(bool encrypted) {
    using Access = ov::npuw::CompiledModelDescTestAccessor;

    auto core = std::make_shared<testing::NiceMock<ov::MockICore>>();
    auto plugin = std::make_shared<NullPlugin>();
    plugin->set_core(core);
    auto body_model = std::make_shared<FinalizationSubCompiledModel>(make_validation_model(1), plugin, ov::AnyMap{});

    Access::SubmodelVec descs;
    auto body = Access::make();
    Access::compiled_model(body) = {body_model, {}};
    body.replaced_by = 0;
    auto& body_closure = Access::closure(body).get();
    body_closure.closure.resize(1);
    body_closure.closure_uid = {5};
    body_closure.is_remote = {false};
    descs.push_back(std::move(body));

    auto funcall = Access::make();
    funcall.replaced_by = 0;
    auto& funcall_closure = Access::closure(funcall).get();
    funcall_closure.closure = {ov::Tensor(ov::element::u8, ov::Shape{1}), ov::Tensor(ov::element::u8, ov::Shape{1})};
    funcall_closure.closure_uid = {-1, -1};
    funcall_closure.is_remote = {false, false};
    descs.push_back(std::move(funcall));

    ov::AnyMap properties;
    if (encrypted) {
        auto codec = [](const std::string& input) {
            auto output = input;
            for (auto& byte : output) {
                byte ^= 0x5A;
            }
            return output;
        };
        properties[ov::cache_encryption_callbacks.name()] = ov::EncryptionCallbacks{codec, codec};
    }

    EXPECT_CALL(*core, import_model(testing::A<std::istream&>(), testing::A<const std::string&>(), testing::_))
        .WillOnce(testing::Return(ov::SoPtr<ov::ICompiledModel>{body_model, {}}));

    std::stringstream input(build_import_blob(descs, false, encrypted));
    OV_EXPECT_THROW_HAS_SUBSTRING(ov::npuw::CompiledModel::import_model(input, plugin, properties),
                                  ov::Exception,
                                  "exceeds n_model_inputs");
}

std::shared_ptr<ov::MockICore> make_host_tensor_core() {
    auto core = std::make_shared<testing::NiceMock<ov::MockICore>>();
    ON_CALL(*core, get_default_context(testing::_)).WillByDefault([](const std::string& device) {
        auto ctx = std::make_shared<testing::NiceMock<MockRemoteContext>>(device);
        ON_CALL(*ctx, create_host_tensor(testing::_, testing::_))
            .WillByDefault([](const ov::element::Type type, const ov::Shape& shape) {
                return ov::make_tensor(type, shape);
            });
        return ctx;
    });
    return core;
}

}  // namespace

namespace ov::npuw {
class CompiledModelDescSerializationAccess {
public:
    static void deserialize_compiled_model_desc(std::stringstream& input,
                                                const ov::npuw::s11n::ImportWeightsContext& ctx) {
        auto reader = ov::npuw::s11n::Stream::reader(input);
        CompiledModel::CompiledModelDesc imported_desc;
        imported_desc.deserialize(reader, ctx);
    }

    static std::shared_ptr<CompiledModel> make_serialized_compiled_model(
        std::shared_ptr<const ov::IPlugin> plugin = std::make_shared<SerializationNullPlugin>()) {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1});
        auto output = std::make_shared<ov::op::v0::Result>(input);
        auto model = std::make_shared<ov::Model>(ov::ResultVector{output}, ov::ParameterVector{input}, "test_model");
        return std::make_shared<CompiledModel>(model, plugin, true);
    }

    static CompiledModel::CompiledModelDesc& append_submodel(CompiledModel& model) {
        model.m_compiled_submodels.emplace_back();
        return model.m_compiled_submodels.back();
    }

    static void run_reconstruct_closure(CompiledModel& model) {
        model.reconstruct_closure();
    }

    static void set_weights_bank(CompiledModel& model, std::shared_ptr<ov::npuw::weights::Bank> bank) {
        model.m_weights_bank = std::move(bank);
    }

    static void run_finalize_and_wait(CompiledModel& model) {
        model.finalize_weights_bank();
        model.m_eval_future.get();
    }

    static void set_dev_list(CompiledModel& model, std::vector<std::string> devices) {
        model.m_dev_list = std::move(devices);
    }
    static std::size_t serialization_device_index(const CompiledModel& model, std::size_t idx) {
        return model.serialization_device_index(idx);
    }
    static std::string compile_platform(const CompiledModel& model) {
        return model.compile_platform();
    }
    static void set_non_npuw_props(CompiledModel& model, ov::AnyMap props) {
        model.m_non_npuw_props = std::move(props);
    }
    static std::string target_device(const CompiledModel& model, std::size_t idx) {
        return model.target_device(idx);
    }
    static std::string weights_bank_device(const CompiledModel& model, std::size_t idx) {
        return model.weights_bank_device(idx);
    }
    static std::string offline_weights_failover_warning(const CompiledModel& model) {
        return model.offline_weights_failover_warning();
    }
    static std::string global_mem_device(const CompiledModel& model) {
        return model.global_mem_device();
    }
    static std::size_t find_device_index_for_test(const std::vector<std::string>& devices, const std::string& name) {
        return CompiledModel::find_device_index(devices, name);
    }
    static std::string offline_target_warning_for_test(const std::string& device, const std::string& platform) {
        return CompiledModel::offline_target_warning(device, platform);
    }
    static bool first_offline_warning_for(CompiledModel& model, const std::string& device) {
        return model.first_offline_warning_for(device);
    }
};
}  // namespace ov::npuw

// FIXME: parametrize all the tests below

TEST(SerializationTest, BasicTypes_string) {
    using namespace ov::npuw::s11n;

    std::string var("NPUW");
    std::string res;

    std::stringstream ss;

    write(ss, var);
    read(ss, res);

    EXPECT_EQ(var, res);
}

TEST(SerializationTest, BasicTypes_bool) {
    using namespace ov::npuw::s11n;

    bool var = true;
    bool res;

    std::stringstream ss;

    write(ss, var);
    read(ss, res);

    EXPECT_EQ(var, res);
}

TEST(SerializationTest, BasicTypes_float) {
    using namespace ov::npuw::s11n;

    float var = 3.1415f;
    float res;

    std::stringstream ss;

    write(ss, var);
    read(ss, res);

    EXPECT_EQ(var, res);
}

TEST(SerializationTest, BasicTypes_streampos) {
    using namespace ov::npuw::s11n;

    std::stringstream buf;
    buf.write("NPUW", 4);

    std::streampos var = buf.tellp();
    std::streampos res;

    std::stringstream ss;

    write(ss, var);
    read(ss, res);

    EXPECT_EQ(var, res);
}

TEST(SerializationTest, OVTypes_Tensor) {
    using namespace ov::npuw::s11n;

    std::vector<uint8_t> data{0, 1, 2, 3};
    ov::Tensor var(ov::element::u8, ov::Shape({2, 2}), data.data());
    ov::Tensor res;

    std::stringstream ss;

    write(ss, var);
    read(ss, res);

    EXPECT_EQ(res.get_element_type(), ov::element::u8);
    EXPECT_EQ(res.get_shape(), ov::Shape({2, 2}));

    std::vector<uint8_t> data_res(4, 0);
    std::memcpy(data_res.data(), res.data(), 4);

    EXPECT_EQ(data, data_res);
}

TEST(SerializationTest, OVTypes_Spatial) {
    using namespace ov::npuw::s11n;

    ov::npuw::compiled::Spatial var;
    var.params = {{0, 1}, {2, 3}};
    var.range = 3;
    var.nway = 5;
    var.out_dim = 1;
    var.nway_iters = 10;
    var.tail_size = 3;

    ov::npuw::compiled::Spatial res;

    std::stringstream ss;

    write(ss, var);
    read(ss, res);

    EXPECT_EQ(var.params[0].idx, res.params[0].idx);
    EXPECT_EQ(var.params[0].dim, res.params[0].dim);
    EXPECT_EQ(var.params[1].idx, res.params[1].idx);
    EXPECT_EQ(var.params[1].dim, res.params[1].dim);
    EXPECT_EQ(var.range, res.range);
    EXPECT_EQ(var.nway, res.nway);
    EXPECT_EQ(var.out_dim, res.out_dim);
    EXPECT_EQ(var.nway_iters, res.nway_iters);
    EXPECT_EQ(var.tail_size, res.tail_size);
}

TEST(SerializationTest, OVTypes_Config) {
    using namespace ov::npuw::s11n;

    auto options_desc(std::make_shared<::intel_npu::OptionsDesc>());
    options_desc->add<::intel_npu::NPUW_LLM_BATCH_DIM>();
    ::intel_npu::Config var(options_desc);
    ::intel_npu::Config res(options_desc);

    std::map<std::string, std::string> tmp;
    tmp["NPUW_LLM_BATCH_DIM"] = "42";
    var.update(tmp);

    std::stringstream ss;

    write(ss, var);
    read(ss, res);

    EXPECT_EQ(res.get<::intel_npu::NPUW_LLM_BATCH_DIM>(), 42);
}

TEST(SerializationTest, OVTypes_Any) {
    using namespace ov::npuw::s11n;

    std::vector<ov::Any> var;
    var.push_back(42);
    var.push_back("42");
    var.push_back(3.14f);
    var.push_back(true);
    std::vector<ov::Any> res;
    res.resize(var.size());

    std::stringstream ss;

    for (std::size_t i = 0; i < var.size(); ++i) {
        write_any(ss, var[i]);
        read_any(ss, res[i]);
        EXPECT_EQ(var[i], res[i]);
    }
}

TEST(SerializationTest, BasicTypes_Indicator) {
    using namespace ov::npuw::s11n;

    IndicatorType res;

    std::stringstream ss;

    write(ss, NPUW_SERIALIZATION_INDICATOR);
    read(ss, res);

    EXPECT_EQ(NPUW_SERIALIZATION_INDICATOR, res);
}

TEST(SerializationTest, BasicTypes_pair) {
    using namespace ov::npuw::s11n;

    std::pair<int, float> var{42, 3.14f};
    std::pair<int, float> res;

    std::stringstream ss;

    write(ss, var);
    read(ss, res);

    EXPECT_EQ(var, res);
}

TEST(SerializationTest, BasicTypes_vector) {
    using namespace ov::npuw::s11n;

    std::vector<int> var{1, 2, 3, 45};
    std::vector<int> res;

    std::stringstream ss;

    write(ss, var);
    read(ss, res);

    EXPECT_EQ(var, res);
}

TEST(SerializationTest, BasicTypes_array) {
    using namespace ov::npuw::s11n;

    std::array<int, 4> var{1, 2, 3, 4};
    std::array<int, 4> res{};

    std::stringstream ss;

    write(ss, var);
    read(ss, res);

    EXPECT_EQ(var, res);
}

TEST(SerializationTest, BasicTypes_vector_bool) {
    using namespace ov::npuw::s11n;

    std::vector<bool> var{true, false, true, true, false};
    std::vector<bool> res;

    std::stringstream ss;

    write(ss, var);
    read(ss, res);

    EXPECT_EQ(var, res);
}

TEST(SerializationTest, BasicTypes_map) {
    using namespace ov::npuw::s11n;

    std::map<int, std::string> var{{1, "a"}, {2, "b"}};
    std::map<int, std::string> res;

    std::stringstream ss;

    write(ss, var);
    read(ss, res);

    EXPECT_EQ(var, res);
}

TEST(SerializationTest, BasicTypes_unordered_set) {
    using namespace ov::npuw::s11n;

    std::unordered_set<std::string> var{"a", "b", "c"};
    std::unordered_set<std::string> res;

    std::stringstream ss;

    write(ss, var);
    read(ss, res);

    EXPECT_EQ(var, res);
}

TEST(SerializationTest, BasicTypes_optional) {
    using namespace ov::npuw::s11n;

    std::optional<int> var = 1;
    std::optional<int> res;

    std::optional<int> var2 = std::nullopt;
    std::optional<int> res2;

    std::stringstream ss;

    write(ss, var);
    write(ss, var2);
    read(ss, res);
    read(ss, res2);

    EXPECT_EQ(var, res);
    EXPECT_EQ(var2, res2);
}

TEST(SerializationTest, OVTypes_AnyMap) {
    using namespace ov::npuw::s11n;

    ov::AnyMap var = {{"NPU_USE_NPUW", std::string("YES")},
                      {"NPUW_FUNCALL_FOR_ALL", true},
                      {"NPUW_ACC_THRESH", 0.125f},
                      {"NPUW_LLM_BATCH_DIM", 7}};
    ov::AnyMap res;

    std::stringstream ss;

    write(ss, var);
    read(ss, res);

    ASSERT_EQ(var.size(), res.size());
    EXPECT_EQ(res.at("NPU_USE_NPUW").as<std::string>(), "YES");
    EXPECT_EQ(res.at("NPUW_FUNCALL_FOR_ALL").as<bool>(), true);
    EXPECT_FLOAT_EQ(res.at("NPUW_ACC_THRESH").as<float>(), 0.125f);
    EXPECT_EQ(res.at("NPUW_LLM_BATCH_DIM").as<int>(), 7);
}

TEST(SerializationTest, OVTypes_ElementType) {
    using namespace ov::npuw::s11n;

    ov::element::Type var = ov::element::f16;
    ov::element::Type res;

    std::stringstream ss;

    write(ss, var);
    read(ss, res);

    EXPECT_EQ(var, res);
}

TEST(SerializationTest, OVTypes_CacheMode) {
    using namespace ov::npuw::s11n;

    ov::CacheMode var = ov::CacheMode::OPTIMIZE_SPEED;
    ov::CacheMode res = ov::CacheMode::OPTIMIZE_SIZE;

    std::stringstream ss;

    write(ss, var);
    read(ss, res);

    EXPECT_EQ(var, res);
}

TEST(SerializationTest, OVTypes_PerformanceMode) {
    using namespace ov::npuw::s11n;

    ov::hint::PerformanceMode var = ov::hint::PerformanceMode::LATENCY;
    ov::hint::PerformanceMode res = ov::hint::PerformanceMode::THROUGHPUT;

    std::stringstream ss;

    write(ss, var);
    read(ss, res);

    EXPECT_EQ(var, res);
}

TEST(SerializationTest, OVTypes_Attention) {
    using namespace ov::npuw::s11n;

    ov::npuw::compiled::Attention var;
    var.query_size = 3;
    var.context_size = 5;
    var.params = {{1, 2}, {3, 4}};
    var.mask_idx = 7;
    var.attend_all = ov::Tensor(ov::element::f32, ov::Shape{1, 1, 3, 5});
    std::vector<float> mask_data(var.attend_all.get_size());
    std::iota(mask_data.begin(), mask_data.end(), -2.0f);
    std::memcpy(var.attend_all.data(), mask_data.data(), var.attend_all.get_byte_size());

    ov::npuw::compiled::Attention res;

    std::stringstream ss;

    write(ss, var);
    read(ss, res);

    expect_attention_equal(var, res);
}

TEST(SerializationTest, OVTypes_PyramidAttention) {
    using namespace ov::npuw::s11n;

    ov::npuw::compiled::PyramidAttentionContiguous var;
    var.original_query_length = 16;
    var.full_context_size = 128;
    var._context_lengths = {16, 32, 64, 128};
    var.global_mask_idx = 4;
    var._data_left_aligned = true;

    ov::npuw::compiled::PyramidAttentionContiguousInfo info1;
    info1.params = {{0, 2}, {1, 3}};
    info1.mask_idx_local = 4;
    info1.compiled_query_size = 16;
    info1.context_length = 32;

    ov::npuw::compiled::PyramidAttentionContiguousInfo info2;
    info2.params = {{2, 1}};
    info2.mask_idx_local = 5;
    info2.compiled_query_size = 16;
    info2.context_length = 64;

    var._attention_infos = {info1, info2};

    ov::npuw::compiled::PyramidAttentionContiguous res;

    std::stringstream ss;

    write(ss, var);
    read(ss, res);

    expect_pyramid_attention_equal(var, res);
}

TEST(SerializationTest, OVTypes_PyramidAttention_BlockMode) {
    using namespace ov::npuw::s11n;

    ov::npuw::compiled::PyramidAttentionBlock var;
    var.original_query_length = 16;
    var.full_context_size = 128;
    var._context_lengths = {16, 32, 64, 128};
    var.past_key_block_global_param_indices = {10, 11, 12};
    var.past_value_block_global_param_indices = {20, 21, 22};
    var.global_mask_idx = 4;
    var._data_left_aligned = true;

    ov::npuw::compiled::PyramidAttentionBlockInfo info1;
    info1.mask_idx_local = 4;
    info1.compiled_query_size = 16;
    info1.context_length = 32;
    // This variant dropped all KV blocks — no entries for global indices 10/11/12/20/21/22.
    info1.param_port_map = {{4, 4}};

    ov::npuw::compiled::PyramidAttentionBlockInfo info2;
    info2.mask_idx_local = 5;
    info2.compiled_query_size = 16;
    info2.context_length = 64;
    // This variant retained one K block (global 10 -> local 0) and one V block (global 20 -> local 1).
    info2.param_port_map = {{4, 5}, {10, 0}, {20, 1}};
    info2.past_key_block_port_set = {0};
    info2.past_value_block_port_set = {1};

    var._attention_infos = {info1, info2};

    ov::npuw::compiled::PyramidAttentionBlock res;

    std::stringstream ss;

    write(ss, var);
    read(ss, res);

    expect_pyramid_attention_equal(var, res);
}

// make_pyramid_from_stream() rebuilds _key_block_global_set / _value_block_global_set from the
// (serialized) ordered global block index vectors rather than serializing them directly. Exercise
// that exact factory path (tag + orc::serialize/make_pyramid_from_stream), which the round-trip
// test above bypasses, and verify the rebuilt sets answer is_key_block_global_idx() /
// is_value_block_global_idx() correctly.
TEST(SerializationTest, OVTypes_PyramidAttention_BlockMode_RebuildsGlobalBlockSets) {
    using namespace ov::npuw::s11n;

    ov::npuw::compiled::PyramidAttentionBlock var;
    var.original_query_length = 16;
    var.full_context_size = 128;
    var._context_lengths = {16, 32, 64, 128};
    var.past_key_block_global_param_indices = {10, 11, 12};
    var.past_value_block_global_param_indices = {20, 21, 22};
    var.global_mask_idx = 4;
    var._data_left_aligned = true;

    std::stringstream ss;
    {
        auto stream_io = Stream::writer(ss);
        ov::npuw::orc::serialize(stream_io, static_cast<ov::npuw::compiled::PyramidAttention&>(var));
    }

    std::shared_ptr<ov::npuw::compiled::PyramidAttention> res;
    {
        auto stream_io = Stream::reader(ss);
        res = ov::npuw::orc::make_pyramid_from_stream(stream_io, /*tag=*/1u);
    }

    ASSERT_TRUE(res);
    ASSERT_TRUE(res->is_block_mode());
    EXPECT_TRUE(res->is_key_block_global_idx(10));
    EXPECT_TRUE(res->is_key_block_global_idx(11));
    EXPECT_TRUE(res->is_key_block_global_idx(12));
    EXPECT_FALSE(res->is_key_block_global_idx(20));  // 20 is a value block, not a key block
    EXPECT_TRUE(res->is_value_block_global_idx(20));
    EXPECT_TRUE(res->is_value_block_global_idx(21));
    EXPECT_TRUE(res->is_value_block_global_idx(22));
    EXPECT_FALSE(res->is_value_block_global_idx(10));  // 10 is a key block, not a value block
    EXPECT_FALSE(res->is_key_block_global_idx(999));
    EXPECT_FALSE(res->is_value_block_global_idx(999));
}

TEST(SerializationTest, OVTypes_HostFlashAttention) {
    using namespace ov::npuw::s11n;

    ov::npuw::compiled::HostFlashAttention var;
    var._sdpa_attention_info._query_size = 8;
    var._sdpa_attention_info._context_size = 32;
    var._sdpa_attention_info._k_seq_dim = 1;
    var._sdpa_attention_info._v_seq_dim = 2;
    var._sdpa_attention_info._sdpa_indices = {3, {4}, {5}, 6, 7, 8};
    var._sdpa_attention_info._tile_input_indices = {9, 10, 11, 12, 13, 14, 15};
    var._sdpa_attention_info._tile_output_indices = {16, 17, 18};
    var._past_tile_size = 64;
    var._final_tile_size = 8;
    var._can_use_tensor_view = true;

    ov::npuw::compiled::HostFlashAttention res;

    std::stringstream ss;

    write(ss, var);
    read(ss, res);

    expect_host_flash_attention_equal(var, res);
}

// int8-compressed past KV: the scale / zero-point block indices and the dequantization inputs of the regular
// tile survive the round trip, including the kNoInput marker of an absent (symmetric) zero-point.
TEST(SerializationTest, OVTypes_HostFlashAttention_CompressedKV) {
    using namespace ov::npuw::s11n;

    ov::npuw::compiled::HostFlashAttention var;
    var._sdpa_attention_info._query_size = 8;
    var._sdpa_attention_info._context_size = 32;
    var._sdpa_attention_info._k_seq_dim = 2;
    var._sdpa_attention_info._v_seq_dim = 3;
    var._sdpa_attention_info._sdpa_indices = {3, {4, 5}, {6, 7}, 8, 9, 10};
    var._sdpa_attention_info._sdpa_indices.past_key_scale_blocks = {11, 12};
    var._sdpa_attention_info._sdpa_indices.past_key_zp_blocks = {13, 14};
    var._sdpa_attention_info._sdpa_indices.past_value_scale_blocks = {15, 16};
    var._sdpa_attention_info._tile_input_indices = {0, 1, 2, 3, 4, 5, 6};
    var._sdpa_attention_info._tile_input_indices.k_scale = 7;
    var._sdpa_attention_info._tile_input_indices.k_zp = 8;
    var._sdpa_attention_info._tile_input_indices.v_scale = 9;
    var._sdpa_attention_info._tile_output_indices = {0, 1, 2};
    var._past_tile_size = 8;
    var._final_tile_size = 8;
    var._can_use_tensor_view = true;

    ov::npuw::compiled::HostFlashAttention res;

    std::stringstream ss;

    write(ss, var);
    read(ss, res);

    expect_host_flash_attention_equal(var, res);
    EXPECT_EQ(res._sdpa_attention_info._tile_input_indices.v_zp, ov::npuw::compiled::HostFlashAttentionInfo::kNoInput);
    EXPECT_TRUE(res._sdpa_attention_info._sdpa_indices.past_value_zp_blocks.empty());
    EXPECT_EQ(res._sdpa_attention_info.quant_input_count(), 3u);
}

/**
 * @brief Raw tile indices deserialize without validation; SIZE_MAX would OOB-index
 * _compiled_tile_model->inputs() at attn_subgraph.cpp:372/915.
 */
TEST(SerializationTest, OVTypes_HostFlashAttention_OOBTileIndexRejected) {
    using namespace ov::npuw::s11n;

    ov::npuw::compiled::HostFlashAttention var;
    var._sdpa_attention_info._query_size = 8;
    var._sdpa_attention_info._context_size = 32;
    var._sdpa_attention_info._k_seq_dim = 1;
    var._sdpa_attention_info._v_seq_dim = 2;
    var._sdpa_attention_info._sdpa_indices = {3, {4}, {5}, 6, 7, 8};
    var._sdpa_attention_info._tile_input_indices = {9, 10, 11, 12, std::numeric_limits<std::size_t>::max(), 14, 15};
    var._sdpa_attention_info._tile_output_indices = {0, 1, 2};
    var._past_tile_size = 64;
    var._final_tile_size = 8;
    var._can_use_tensor_view = true;

    ov::npuw::compiled::HostFlashAttention res;
    std::stringstream ss;
    write(ss, var);
    EXPECT_THROW(read(ss, res), ov::Exception);
}

namespace {

class HFAFakePlugin final : public ov::IPlugin {
public:
    std::shared_ptr<ov::ICompiledModel> compile_model(const std::shared_ptr<const ov::Model>&,
                                                      const ov::AnyMap&) const override {
        OPENVINO_THROW("Unexpected compile_model call");
    }
    std::shared_ptr<ov::ICompiledModel> compile_model(const std::shared_ptr<const ov::Model>&,
                                                      const ov::AnyMap&,
                                                      const ov::SoPtr<ov::IRemoteContext>&) const override {
        OPENVINO_THROW("Unexpected compile_model(context) call");
    }
    std::shared_ptr<ov::ICompiledModel> import_model(std::istream&, const ov::AnyMap&) const override {
        OPENVINO_THROW("Unexpected import_model(stream) call");
    }
    std::shared_ptr<ov::ICompiledModel> import_model(std::istream&,
                                                     const ov::SoPtr<ov::IRemoteContext>&,
                                                     const ov::AnyMap&) const override {
        OPENVINO_THROW("Unexpected import_model(stream, context) call");
    }
    std::shared_ptr<ov::ICompiledModel> import_model(const ov::Tensor&, const ov::AnyMap&) const override {
        OPENVINO_THROW("Unexpected import_model(blob) call");
    }
    std::shared_ptr<ov::ICompiledModel> import_model(const ov::Tensor&,
                                                     const ov::SoPtr<ov::IRemoteContext>&,
                                                     const ov::AnyMap&) const override {
        OPENVINO_THROW("Unexpected import_model(blob, context) call");
    }
    ov::SupportedOpsMap query_model(const std::shared_ptr<const ov::Model>&, const ov::AnyMap&) const override {
        OPENVINO_THROW("Unexpected query_model call");
    }
    void set_property(const ov::AnyMap&) override {}
    ov::Any get_property(const std::string& name, const ov::AnyMap&) const override {
        OPENVINO_THROW("Unsupported property: ", name);
    }
    bool is_property_supported(const std::string&, const ov::AnyMap&) const override {
        return false;
    }
    ov::SoPtr<ov::IRemoteContext> create_context(const ov::AnyMap&) const override {
        OPENVINO_THROW("Unexpected create_context call");
    }
    ov::SoPtr<ov::IRemoteContext> get_default_context(const ov::AnyMap&) const override {
        OPENVINO_THROW("Unexpected get_default_context call");
    }
};

class HFAFakeCompiledModel final : public ov::ICompiledModel {
public:
    HFAFakeCompiledModel(const std::shared_ptr<ov::Model>& model, const std::shared_ptr<const ov::IPlugin>& plugin)
        : ov::ICompiledModel(model, plugin, nullptr, nullptr) {}

    void export_model(std::ostream&) const override {}
    std::shared_ptr<const ov::Model> get_runtime_model() const override {
        OPENVINO_THROW("Unexpected get_runtime_model call");
    }
    void set_property(const ov::AnyMap&) override {}
    ov::Any get_property(const std::string& name) const override {
        OPENVINO_THROW("Unsupported property: ", name);
    }
    std::shared_ptr<ov::ISyncInferRequest> create_sync_infer_request() const override {
        OPENVINO_THROW("Unexpected create_sync_infer_request call");
    }
};

// Model with a fixed number of Parameter inputs/Result outputs, used to stand in for the
// compiled tile models that HostFlashAttention::is_valid() bound-checks against.
std::shared_ptr<ov::Model> make_hfa_stub_model(std::size_t num_inputs, std::size_t num_outputs) {
    ov::ParameterVector params;
    ov::ResultVector results;
    for (std::size_t i = 0; i < num_inputs; ++i) {
        params.push_back(std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 1, 1, 1}));
    }
    for (std::size_t i = 0; i < num_outputs; ++i) {
        auto add = std::make_shared<ov::op::v1::Add>(params.at(0), params.at(0));
        results.push_back(std::make_shared<ov::op::v0::Result>(add));
    }
    return std::make_shared<ov::Model>(results, params);
}

ov::SoPtr<ov::ICompiledModel> make_hfa_fake_compiled_model(const std::shared_ptr<const ov::IPlugin>& plugin,
                                                           std::size_t num_inputs,
                                                           std::size_t num_outputs) {
    auto model = make_hfa_stub_model(num_inputs, num_outputs);
    return ov::SoPtr<ov::ICompiledModel>(std::make_shared<HFAFakeCompiledModel>(model, plugin));
}

ov::npuw::compiled::HostFlashAttention make_deserialized_hfa(std::size_t k_seq_dim,
                                                             std::size_t v_seq_dim,
                                                             std::size_t context_size = 32) {
    using namespace ov::npuw::s11n;

    ov::npuw::compiled::HostFlashAttention source;
    source._sdpa_attention_info._query_size = 8;
    source._sdpa_attention_info._context_size = context_size;
    source._sdpa_attention_info._k_seq_dim = k_seq_dim;
    source._sdpa_attention_info._v_seq_dim = v_seq_dim;
    source._sdpa_attention_info._sdpa_indices = {0, {0}, {0}, 0, 0, 0};
    source._sdpa_attention_info._tile_input_indices = {0, 1, 2, 3, 0, 1, 2};
    source._sdpa_attention_info._tile_output_indices = {0, 1, 2};
    source._past_tile_size = 8;
    source._final_tile_size = 8;

    ov::npuw::compiled::HostFlashAttention result;
    std::stringstream stream;
    write(stream, source);
    read(stream, result);

    auto plugin = std::make_shared<HFAFakePlugin>();
    result._compiled_tile_model = make_hfa_fake_compiled_model(plugin, 3, 3);
    result._compiled_final_tile_model = make_hfa_fake_compiled_model(plugin, 4, 3);
    return result;
}

}  // namespace

// Reproduces an attacker-controlled cache blob carrying an out-of-range tile input index:
// the raw index round-trips through the s11n write()/read() path unchecked, and is_valid()
// must reject it once attached to compiled models whose real input/output counts are known.
TEST(SerializationTest, HostFlashAttention_OutOfRangeTileIndexRejectedAfterDeserialization) {
    using namespace ov::npuw::s11n;

    ov::npuw::compiled::HostFlashAttention var;
    var._sdpa_attention_info._query_size = 8;
    var._sdpa_attention_info._context_size = 32;
    var._sdpa_attention_info._k_seq_dim = 1;
    var._sdpa_attention_info._v_seq_dim = 2;
    var._sdpa_attention_info._sdpa_indices = {0, {0}, {0}, 0, 0, 0};
    // Only 3 inputs will exist on the compiled tile models below, so index 999 is out of range.
    var._sdpa_attention_info._tile_input_indices = {999, 1, 2, 3, 0, 1, 2};
    var._sdpa_attention_info._tile_output_indices = {0, 1, 2};
    var._past_tile_size = 8;
    var._final_tile_size = 8;
    var._can_use_tensor_view = true;

    ov::npuw::compiled::HostFlashAttention res;
    std::stringstream ss;
    write(ss, var);
    read(ss, res);

    // The out-of-range index survives deserialization unchanged - no validation happens in
    // the s11n layer itself.
    EXPECT_EQ(res._sdpa_attention_info._tile_input_indices.q, static_cast<std::size_t>(999));

    auto plugin = std::make_shared<HFAFakePlugin>();
    res._compiled_tile_model = make_hfa_fake_compiled_model(plugin, /*num_inputs=*/3, /*num_outputs=*/3);
    res._compiled_final_tile_model = make_hfa_fake_compiled_model(plugin, /*num_inputs=*/4, /*num_outputs=*/3);

    EXPECT_FALSE(res.is_valid());
}

TEST(SerializationTest, HostFlashAttention_OutOfRangeKSeqDimRejectedAfterDeserialization) {
    auto hfa = make_deserialized_hfa(/*k_seq_dim=*/4, /*v_seq_dim=*/2);

    EXPECT_FALSE(hfa.is_valid());
}

TEST(SerializationTest, HostFlashAttention_OutOfRangeVSeqDimRejectedAfterDeserialization) {
    auto hfa = make_deserialized_hfa(/*k_seq_dim=*/1, /*v_seq_dim=*/4);

    EXPECT_FALSE(hfa.is_valid());
}

// Positive control for the rejection tests above: the baseline configuration they are derived from
// must be accepted. Without it, an over-strict is_valid() - which would break every HFA inference
// at the OPENVINO_ASSERT in ensure_hfa_requests - would still leave those tests green.
TEST(SerializationTest, HostFlashAttention_ValidConfigurationAcceptedAfterDeserialization) {
    auto hfa = make_deserialized_hfa(/*k_seq_dim=*/1, /*v_seq_dim=*/2);

    EXPECT_TRUE(hfa.is_valid());
}

// Mask-skipping optimization: the regular tile model is compiled without a mask input, so the
// mask index deliberately points past its inputs while still addressing the final tile model's
// mask port. is_valid() must accept that, and must still reject an index that is out of range
// for the final tile model as well.
TEST(SerializationTest, HostFlashAttention_MaskSkippingConfigurationAccepted) {
    auto hfa = make_deserialized_hfa(/*k_seq_dim=*/1, /*v_seq_dim=*/2);
    auto plugin = std::make_shared<HFAFakePlugin>();

    // Regular tile model: [acc, max, d, k, v, q]; final tile model additionally has mask at index 6.
    hfa._sdpa_attention_info._tile_input_indices = {/*q=*/5,
                                                    /*k=*/3,
                                                    /*v=*/4,
                                                    /*mask=*/6,
                                                    /*acc=*/0,
                                                    /*max=*/1,
                                                    /*d=*/2};
    hfa._compiled_tile_model = make_hfa_fake_compiled_model(plugin, /*num_inputs=*/6, /*num_outputs=*/3);
    hfa._compiled_final_tile_model = make_hfa_fake_compiled_model(plugin, /*num_inputs=*/7, /*num_outputs=*/3);
    EXPECT_TRUE(hfa.is_valid());

    hfa._compiled_final_tile_model = make_hfa_fake_compiled_model(plugin, /*num_inputs=*/6, /*num_outputs=*/3);
    EXPECT_FALSE(hfa.is_valid());
}

// A forged blob with K/V index == regular tile input count (still in range for the 7-input final
// tile model) must be rejected, otherwise process_tile reads _compiled_tile_model->inputs()[k] OOB.
TEST(SerializationTest, HostFlashAttention_KVIndexOutOfRangeForRegularTileRejected) {
    auto plugin = std::make_shared<HFAFakePlugin>();
    auto make_hfa = [&](std::size_t k, std::size_t v) {
        auto hfa = make_deserialized_hfa(/*k_seq_dim=*/1, /*v_seq_dim=*/2);
        hfa._sdpa_attention_info._tile_input_indices = {/*q=*/5, k, v, /*mask=*/6, /*acc=*/0, /*max=*/1, /*d=*/2};
        hfa._compiled_tile_model = make_hfa_fake_compiled_model(plugin, /*num_inputs=*/6, /*num_outputs=*/3);
        hfa._compiled_final_tile_model = make_hfa_fake_compiled_model(plugin, /*num_inputs=*/7, /*num_outputs=*/3);
        return hfa;
    };

    EXPECT_TRUE(make_hfa(/*k=*/3, /*v=*/4).is_valid());
    EXPECT_FALSE(make_hfa(/*k=*/6, /*v=*/4).is_valid());
    EXPECT_FALSE(make_hfa(/*k=*/3, /*v=*/6).is_valid());
}

// _context_size feeds the mask tile buffer allocation loop in
// HFARuntimeContext::initialize_mask_cache (ceil(context_size / past_tile_size) device allocations),
// so zero and absurdly large values must be rejected while a partial final interval remains valid.
TEST(SerializationTest, HostFlashAttention_InvalidContextSizeRejectedAfterDeserialization) {
    EXPECT_FALSE(make_deserialized_hfa(/*k_seq_dim=*/1, /*v_seq_dim=*/2, /*context_size=*/0).is_valid());
    EXPECT_TRUE(make_deserialized_hfa(/*k_seq_dim=*/1, /*v_seq_dim=*/2, /*context_size=*/33).is_valid());
    // Would request nearly 2^61 mask tile buffers.
    EXPECT_FALSE(make_deserialized_hfa(/*k_seq_dim=*/1,
                                       /*v_seq_dim=*/2,
                                       /*context_size=*/std::numeric_limits<std::size_t>::max() - 7)
                     .is_valid());
}

TEST(SerializationTest, OVTypes_MoEExperts) {
    using namespace ov::npuw::s11n;

    ov::npuw::compiled::MoEExperts var;
    var.num_experts = 16;
    var.expert_hidden_dim = 128;
    var.num_active_experts = 2;
    var.input_token_count = 64;
    var._router_scores.original = 5;
    var._router_scores.compiled = 7;
    var._expert_input.original = 3;
    var._expert_input.compiled = 2;
    var._param_mapping = {{0, {1, 2}}, {4, {6, 7, 8}}};

    ov::npuw::compiled::MoEExperts res;

    std::stringstream ss;

    write(ss, var);
    read(ss, res);

    expect_moe_experts_equal(var, res);
}

TEST(SerializationTest, OVTypes_MoEDownstream) {
    using namespace ov::npuw::s11n;

    ov::npuw::compiled::MoEDownstream var;
    var.total_experts_num = 16;
    var.active_experts_num = 2;
    var.expert_output_param_idx = 9;

    ov::npuw::compiled::MoEDownstream res;

    std::stringstream ss;

    write(ss, var);
    read(ss, res);

    expect_moe_downstream_equal(var, res);
}

// "with_weights" is an option for read/write_weightless() when Constant in our model is not present in the original
// it reads/writes the whole ov::Tensor
TEST(SerializationTest, OVTypes_Tensor_with_weights) {
    using namespace ov::npuw::s11n;

    std::vector<uint8_t> data{0, 1, 2, 3};
    ov::Tensor var(ov::element::u8, ov::Shape({2, 2}), data.data());
    std::vector<ov::Tensor> res;

    std::stringstream ss;

    std::unordered_map<const void*, std::size_t> const_offset;
    const_offset[nullptr] = 0;
    ExportWeightsContext ctx{false, const_offset};

    ImportWeightsContext::ConstsCache consts_cache;
    consts_cache[{0, 0}] = nullptr;
    ImportWeightsContext des_ctx{false, nullptr, "", consts_cache, {}};

    write_weightless(ss, {var}, ctx);
    read_weightless(ss, res, des_ctx);

    EXPECT_EQ(res[0].get_element_type(), ov::element::u8);
    EXPECT_EQ(res[0].get_shape(), ov::Shape({2, 2}));

    std::vector<uint8_t> data_res(4, 0);
    std::memcpy(data_res.data(), res[0].data(), 4);

    EXPECT_EQ(data, data_res);
}

TEST(SerializationTest, OVTypes_Tensor_empty) {
    using namespace ov::npuw::s11n;

    ov::Tensor var;
    ov::Tensor res(ov::element::u8, ov::Shape{1});

    std::stringstream ss;

    write(ss, var);
    read(ss, res);

    EXPECT_FALSE(res);
}

TEST(SerializationTest, OVTypes_Tensor_non_contiguous) {
    using namespace ov::npuw::s11n;

    std::vector<float> storage{1.f, 2.f, 100.f, 3.f, 4.f, 200.f};
    ov::Strides strides{3 * sizeof(float), sizeof(float)};
    ov::Tensor var(ov::element::f32, ov::Shape{2, 2}, storage.data(), strides);
    ASSERT_FALSE(var.is_continuous());

    ov::Tensor res;
    std::stringstream ss;

    write(ss, var);
    read(ss, res);

    ASSERT_TRUE(res.is_continuous());
    std::vector<float> expected_values{1.f, 2.f, 3.f, 4.f};
    ov::Tensor expected(ov::element::f32, ov::Shape{2, 2}, expected_values.data());
    expect_tensors_equal(expected, res);
}

TEST(SerializationTest, OVTypes_Tensor_allocator) {
    using namespace ov::npuw::s11n;

    ov::Tensor var(ov::element::i32, ov::Shape{2, 2});
    std::vector<int32_t> values{1, 2, 3, 4};
    std::memcpy(var.data(), values.data(), var.get_byte_size());

    std::stringstream ss;
    auto output_stream = Stream::writer(ss);
    transfer_tensor(output_stream, var);

    bool allocator_called = false;
    ov::Tensor res;
    auto input_stream = Stream::reader(ss);
    transfer_tensor(input_stream, res, [&](const ov::element::Type& type, const ov::Shape& shape) {
        allocator_called = true;
        return ov::Tensor(type, shape);
    });

    EXPECT_TRUE(allocator_called);
    expect_tensors_equal(var, res);
}

TEST(SerializationTest, OVTypes_Tensor_weightless_bf16_to_f16) {
    using namespace ov::npuw::s11n;

    std::vector<ov::float16> expected_values = {ov::float16(1.0f), ov::float16(-2.5f), ov::float16(3.25f)};
    ov::Tensor var(ov::element::f16, ov::Shape{3}, expected_values.data());

    std::stringstream ss;
    ExportWeightsContext export_ctx{true, {{var.data(), 0}}};
    write_weightless(ss, {var}, export_ctx);

    std::filesystem::path file_path = ov::test::utils::generateTestFilePrefix() + "_npuw_bf16_weights.bin";
    {
        std::ofstream os(file_path, std::ios::binary);
        std::vector<ov::bfloat16> bf16_values = {ov::bfloat16(1.0f), ov::bfloat16(-2.5f), ov::bfloat16(3.25f)};
        os.write(reinterpret_cast<const char*>(bf16_values.data()),
                 static_cast<std::streamsize>(bf16_values.size() * sizeof(ov::bfloat16)));
    }

    std::vector<ov::Tensor> res;
    {
        auto mapped = ov::load_mmap_object(file_path);
        ASSERT_NE(mapped, nullptr);
        auto weights = std::make_shared<Weights>(reinterpret_cast<char*>(mapped->data()), mapped->size(), mapped);

        ImportWeightsContext import_ctx{true, weights, file_path.string(), {}, {{0, var.get_byte_size()}}};
        read_weightless(ss, res, import_ctx);
    }  // mapped + weights released here, file handle closed on Windows

    ASSERT_EQ(res.size(), 1);
    expect_tensors_equal(var, res.front());
    std::filesystem::remove(file_path);
}

// The weightless-import mmap path in deserialize_weightless() reads `byte_size` and `offset`
// straight from the (untrusted) stream and then does
//     std::memcpy(t.data(), ctx.weights->data() + offset, byte_size);
// without checking either
//   (a) offset + byte_size <= ctx.weights->size()   (source / mmap over-read), or
//   (b) byte_size <= t.get_byte_size()               (destination heap over-write).
// Unlike the sibling consts_cache path (asserts t.get_byte_size() == byte_size) and the
// bf16 path (asserts the bf16 buffer size), this branch validates neither, so a crafted
// blob yields out-of-bounds read AND write -> memory corruption.
//
// This test crafts such a blob: a 4-byte destination tensor, an 8-byte backing weights
// file, but byte_size = 64 KiB. Without importer-side validation this may corrupt the heap and crash
// nondeterministically; with validation in place, deserialize_weightless() is expected to throw (ov::AssertFailure)
// instead of reaching the memcpy.
TEST(SerializationTest, OVTypes_Tensor_weightless_mmap_oob_overflow) {
    using namespace ov::npuw::s11n;

    // Hand-craft the serialized weightless entry in the exact field order the importer
    // reads it (deserialize_weightless, is_weightless branch):
    //   size, is_initialized, is_weightless, type_str, shape, byte_size, offset
    std::stringstream ss;
    write(ss, std::size_t(1));                         // one tensor in the vector
    write(ss, true);                                   // is_initialized
    write(ss, true);                                   // is_weightless
    write(ss, std::string("u8"));                      // element type -> 1 byte / element
    write(ss, ov::Shape{4});                           // destination tensor: 4 bytes only
    const std::size_t attacker_byte_size = 64 * 1024;  // >> dest (4) and >> weights file (8)
    write(ss, attacker_byte_size);                     // byte_size  (attacker-controlled, unchecked)
    write(ss, std::size_t(0));                         // offset      (attacker-controlled, unchecked)

    // Tiny backing "weights" file: only 8 bytes get mmapped.
    std::filesystem::path file_path = ov::test::utils::generateTestFilePrefix() + "_npuw_oob_weights.bin";
    {
        std::ofstream os(file_path, std::ios::binary);
        const std::vector<uint8_t> tiny(8, 0xAB);
        os.write(reinterpret_cast<const char*>(tiny.data()), static_cast<std::streamsize>(tiny.size()));
    }

    std::vector<ov::Tensor> res;
    {
        auto mapped = ov::load_mmap_object(file_path);
        ASSERT_NE(mapped, nullptr);
        auto weights = std::make_shared<Weights>(reinterpret_cast<char*>(mapped->data()), mapped->size(), mapped);

        // No bf16 entry and empty consts_cache -> forces the unguarded mmap memcpy branch.
        ImportWeightsContext import_ctx{true, weights, file_path.string(), {}, {}};

        // memcpy reads 64 KiB from an 8-byte mmap region into a 4-byte tensor:
        // out-of-bounds READ past the mapping AND out-of-bounds WRITE past the heap tensor.
        ASSERT_THROW(read_weightless(ss, res, import_ctx), ov::AssertFailure);
    }

    std::filesystem::remove(file_path);
}

TEST(SerializationTest, OVTypes_OutputPort_roundtrips_into_parameter_pointer) {
    using namespace ov::npuw::s11n;

    auto param = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 3});
    param->set_friendly_name("input");
    param->output(0).get_tensor().set_names({"input", "alias"});

    std::shared_ptr<ov::op::v0::Parameter> res;
    std::stringstream ss;
    ov::Output<const ov::Node> output = param->output(0);

    write(ss, output);
    read(ss, res);

    ASSERT_NE(res, nullptr);
    EXPECT_EQ(res->get_element_type(), param->get_element_type());
    EXPECT_EQ(res->get_partial_shape(), param->get_partial_shape());
    EXPECT_EQ(res->output(0).get_tensor().get_names(), param->output(0).get_tensor().get_names());
}

TEST(SerializationTest, OVTypes_OutputPort_roundtrips_into_node_pointer) {
    using namespace ov::npuw::s11n;

    auto param = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{2, 4});
    param->set_friendly_name("node_input");
    param->output(0).get_tensor().set_names({"node_input"});

    std::shared_ptr<ov::Node> res;
    std::stringstream ss;
    ov::Output<const ov::Node> output = param->output(0);

    write(ss, output);
    read(ss, res);

    ASSERT_NE(res, nullptr);
    EXPECT_EQ(res->get_friendly_name(), "node_input");
    EXPECT_EQ(res->output(0).get_tensor().get_names(), param->output(0).get_tensor().get_names());
}

TEST(SerializationTest, OVTypes_OutputPort_throws_on_read) {
    using namespace ov::npuw::s11n;

    auto param = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1});
    std::stringstream ss;
    ov::Output<const ov::Node> output = param->output(0);
    write(ss, output);

    EXPECT_THROW(read(ss, output), ov::Exception);
}

TEST(SerializationTest, OVTypes_ParameterPointer_throws_on_write) {
    using namespace ov::npuw::s11n;

    auto param = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1});
    std::stringstream ss;

    EXPECT_THROW(write(ss, param), ov::Exception);
}

TEST(SerializationTest, OVTypes_NodePointer_throws_on_write) {
    using namespace ov::npuw::s11n;

    std::shared_ptr<ov::Node> node = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1});
    std::stringstream ss;

    EXPECT_THROW(write(ss, node), ov::Exception);
}

TEST(SerializationTest, OVTypes_LazyTensor_uninitialized) {
    using namespace ov::npuw::s11n;

    ov::npuw::weights::LazyTensor var;
    ov::npuw::weights::LazyTensor res;

    std::stringstream ss;

    write(ss, var);
    read(ss, res);

    EXPECT_FALSE(var);
    EXPECT_FALSE(res);
    EXPECT_EQ(var, res);
}

TEST(SerializationTest, OVTypes_LazyTensor_const_roundtrip) {
    using namespace ov::npuw::s11n;

    auto constant = make_weightless_constant<float>(ov::element::f32, ov::Shape{2}, {1.0f, 2.0f}, 0);
    ov::npuw::weights::LazyTensor var(constant);
    ov::npuw::weights::LazyTensor res;

    std::stringstream ss;
    write(ss, var);
    read(ss, res);
    res.read_weight(ImportWeightsContext{true, nullptr, "", make_consts_cache({constant}), {}});

    expect_lazy_tensor_transform_types_equal(var, res);
    EXPECT_EQ(var.eval_meta().shape, res.eval_meta().shape);
    EXPECT_EQ(var.eval_meta().type, res.eval_meta().type);
    expect_tensors_equal(var.eval(), res.eval());
}

TEST(SerializationTest, OVTypes_LazyTensor_const_with_embedded_weight_roundtrip) {
    using namespace ov::npuw::s11n;

    auto constant =
        std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{2}, std::vector<float>{1.0f, 2.0f});
    ov::npuw::weights::LazyTensor var(constant);
    ov::npuw::weights::LazyTensor res;

    std::stringstream ss;
    write(ss, var);
    read(ss, res);

    expect_lazy_tensor_transform_types_equal(var, res);
    EXPECT_EQ(var.eval_meta().shape, res.eval_meta().shape);
    EXPECT_EQ(var.eval_meta().type, res.eval_meta().type);
    expect_tensors_equal(var.eval(), res.eval());
}

TEST(SerializationTest, OVTypes_LazyTensor_concat_permute_convert_roundtrip) {
    using namespace ov::npuw::s11n;

    auto first = make_weightless_constant<float>(ov::element::f32, ov::Shape{1, 2}, {1.0f, 2.0f}, 0);
    auto second =
        make_weightless_constant<float>(ov::element::f32, ov::Shape{1, 2}, {3.0f, 4.0f}, first->get_byte_size());
    ov::npuw::weights::LazyTensor concat(
        std::vector<ov::npuw::weights::LazyTensor>{ov::npuw::weights::LazyTensor(first),
                                                   ov::npuw::weights::LazyTensor(second)},
        0);
    auto var = concat.permute({1, 0}).convert(ov::element::f16);
    ov::npuw::weights::LazyTensor res;

    std::stringstream ss;
    write(ss, var);
    read(ss, res);
    res.read_weight(ImportWeightsContext{true, nullptr, "", make_consts_cache({first, second}), {}});

    expect_lazy_tensor_transform_types_equal(var, res);
    EXPECT_EQ(var.get_hash(), res.get_hash());
    EXPECT_EQ(var.eval_meta().shape, res.eval_meta().shape);
    EXPECT_EQ(var.eval_meta().type, res.eval_meta().type);
}

TEST(SerializationTest, OVTypes_LazyTensor_subtract128_roundtrip) {
    using namespace ov::npuw::s11n;

    auto constant = make_weightless_constant<uint8_t>(ov::element::u8, ov::Shape{2, 3}, {0, 1, 127, 128, 254, 255}, 0);
    auto var = ov::npuw::weights::LazyTensor(constant).subtract_128();
    ov::npuw::weights::LazyTensor res;
    const auto expected = var.eval();

    std::stringstream ss;
    write(ss, var);
    var.detach();
    read(ss, res);
    res.read_weight(ImportWeightsContext{true, nullptr, "", make_consts_cache({constant}), {}});

    expect_lazy_tensor_transform_types_equal(var, res);
    EXPECT_EQ(var.get_hash(), res.get_hash());
    EXPECT_EQ(res.eval_meta().shape, (ov::Shape{2, 3}));
    EXPECT_EQ(res.eval_meta().type, ov::element::i8);
    expect_tensors_equal(expected, res.eval());
}

TEST(SerializationTest, OVTypes_LazyTensor_subtract128_embedded_roundtrip) {
    using namespace ov::npuw::s11n;

    auto constant = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{4}, {0, 127, 128, 255});
    auto var = ov::npuw::weights::LazyTensor(constant).subtract_128();
    const auto expected = var.eval();
    ov::npuw::weights::LazyTensor res;
    std::stringstream ss;
    write(ss, var);
    read(ss, res);

    expect_tensors_equal(expected, res.eval());
}

TEST(SerializationTest, OVTypes_LazyTensor_unpack_roundtrip) {
    using namespace ov::npuw::s11n;

    auto w = make_weightless_constant<uint8_t>(ov::element::u8, ov::Shape{8}, {1, 2, 3, 4, 5, 6, 7, 8}, 0);
    auto s = make_weightless_constant<ov::float16>(ov::element::f16,
                                                   ov::Shape{8},
                                                   {1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f},
                                                   w->get_byte_size());
    ov::npuw::weights::LazyTensor var(ov::npuw::weights::LazyTensor(w),
                                      ov::npuw::weights::LazyTensor(),
                                      ov::npuw::weights::LazyTensor(s),
                                      ov::element::f16,
                                      ov::Shape{8});
    ov::npuw::weights::LazyTensor res;

    std::stringstream ss;
    write(ss, var);
    read(ss, res);
    res.read_weight(ImportWeightsContext{true, nullptr, "", make_consts_cache({w, s}), {}});

    expect_lazy_tensor_transform_types_equal(var, res);
    EXPECT_EQ(var.eval_meta().shape, res.eval_meta().shape);
    EXPECT_EQ(var.eval_meta().type, res.eval_meta().type);
}

TEST(SerializationTest, OVTypes_LazyTensor_gather_roundtrip) {
    using namespace ov::npuw::s11n;

    auto w = make_weightless_constant<uint8_t>(ov::element::u8,
                                               ov::Shape{16},
                                               {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
                                               0);
    std::vector<uint8_t> indices{0, 1, 2, 3};
    ov::Tensor lut(ov::element::f8e4m3, ov::Shape{4}, indices.data());
    ov::npuw::weights::LazyTensor var(ov::npuw::weights::LazyTensor(w), lut, ov::element::f16, ov::Shape{8});
    ov::npuw::weights::LazyTensor res;

    std::stringstream ss;
    write(ss, var);
    read(ss, res);
    res.read_weight(ImportWeightsContext{true, nullptr, "", make_consts_cache({w}), {}});

    expect_lazy_tensor_transform_types_equal(var, res);
    EXPECT_EQ(var.eval_meta().shape, res.eval_meta().shape);
    EXPECT_EQ(var.eval_meta().type, res.eval_meta().type);
}

TEST(SerializationTest, OVTypes_WeightsBank_cpu_roundtrip) {
    using namespace ov::npuw::s11n;

    auto first = make_weightless_constant<float>(ov::element::f32, ov::Shape{2}, {1.0f, 2.0f}, 0);
    auto second = make_weightless_constant<float>(ov::element::f32, ov::Shape{2}, {3.0f, 4.0f}, first->get_byte_size());

    ov::npuw::weights::Bank var(nullptr, "CPU", "test-bank");
    const auto uid0 = var.registerLT(ov::npuw::weights::LazyTensor(first), "CPU");
    const auto uid0_dup = var.registerLT(ov::npuw::weights::LazyTensor(first), "CPU");
    const auto uid1 = var.registerLT(ov::npuw::weights::LazyTensor(second), "CPU");
    EXPECT_EQ(uid0, uid0_dup);
    EXPECT_NE(uid0, uid1);

    var.evaluate_and_allocate();

    ov::npuw::weights::Bank res(nullptr, "CPU", "restored-bank");
    std::stringstream ss;

    write(ss, var);
    read(ss, res);

    expect_tensors_equal(var.get(uid0, "CPU"), res.get(uid0, "CPU"));
    expect_tensors_equal(var.get(uid1, "CPU"), res.get(uid1, "CPU"));
}

TEST(SerializationTest, WeightsBank_RejectsOutOfRangeUid) {
    for (const int64_t bad_uid : {int64_t{-1}, std::numeric_limits<int64_t>::max()}) {
        std::stringstream ss;
        auto w = ov::npuw::orc::Stream::writer(ss);
        std::size_t bank_size = 1, storage_size = 1;
        std::string device = "CPU";
        int64_t uid = bad_uid;
        w & bank_size & device & storage_size & uid;
        ov::npuw::weights::Bank res(nullptr, "", "bad");
        OV_EXPECT_THROW(ov::npuw::s11n::read(ss, res), ov::Exception, testing::HasSubstr("weights bank uid"));
    }
}

TEST(SerializationTest, WeightsBank_RejectsDuplicatedUid) {
    using namespace ov::npuw::s11n;

    auto first = make_weightless_constant<float>(ov::element::f32, ov::Shape{2}, {1.0f, 2.0f}, 0);
    auto second = make_weightless_constant<float>(ov::element::f32, ov::Shape{2}, {3.0f, 4.0f}, first->get_byte_size());

    auto mock_core = make_host_tensor_core();

    ov::npuw::weights::Bank var(nullptr, "CPU", "test-bank");
    std::ignore = var.registerLT(ov::npuw::weights::LazyTensor(first), "CPU");
    std::ignore = var.registerLT(ov::npuw::weights::LazyTensor(second), "CPU");
    var.evaluate_and_allocate();

    std::stringstream tmp;
    write(tmp, var);

    ov::npuw::weights::Bank res(mock_core, "", "restored-bank");
    read(tmp, res);

    auto legacy_blob = tmp.str();
    const auto pos = legacy_blob.find("CPU");
    ASSERT_NE(pos, std::string::npos);
    legacy_blob.replace(pos, 3, "NPU");

    std::stringstream ss(legacy_blob);
    OV_EXPECT_THROW(read(ss, res), ov::Exception, testing::HasSubstr("Malformed blob: duplicate weights bank uid"));
}

TEST(SerializationTest, WeightsBank_LegacyNpuKey_Restore) {
    using namespace ov::npuw::s11n;

    auto first = make_weightless_constant<float>(ov::element::f32, ov::Shape{2}, {1.0f, 2.0f}, 0);
    auto second = make_weightless_constant<float>(ov::element::f32, ov::Shape{2}, {3.0f, 4.0f}, first->get_byte_size());
    auto third = make_weightless_constant<float>(ov::element::f32,
                                                 ov::Shape{2},
                                                 {5.0f, 6.0f},
                                                 first->get_byte_size() + second->get_byte_size());

    auto mock_core = make_host_tensor_core();

    ov::npuw::weights::Bank old_bank(nullptr, "CPU", "old");
    const auto uid0 = old_bank.registerLT(ov::npuw::weights::LazyTensor(first), "CPU");
    const auto uid1 = old_bank.registerLT(ov::npuw::weights::LazyTensor(second), "CPU");
    old_bank.evaluate_and_allocate();

    std::stringstream tmp;
    write(tmp, old_bank);
    auto legacy_blob = tmp.str();
    const auto pos = legacy_blob.find("CPU");
    ASSERT_NE(pos, std::string::npos);
    legacy_blob.replace(pos, 3, "NPU");

    for (const std::string alloc : {"", "NPU"}) {
        ov::npuw::weights::Bank res(mock_core, alloc, "restored-bank");
        std::stringstream ss(legacy_blob);
        read(ss, res);

        for (const std::string dev : {"NPU", "NPU.0", "NPU.1"}) {
            expect_tensors_equal(old_bank.get(uid0, "CPU"), res.get(uid0, dev));
            expect_tensors_equal(old_bank.get(uid1, "CPU"), res.get(uid1, dev));
        }
        if (alloc.empty()) {
            EXPECT_THROW(res.get(uid0, "GPU"), ov::Exception);
            const auto uid_other = res.registerLT(ov::npuw::weights::LazyTensor(third), "NPU.0");
            res.evaluate_and_allocate();
            OV_EXPECT_THROW(res.get(uid_other, "NPU.1"), ov::Exception, testing::HasSubstr("has no storage"));
        }

        const auto uid_new = res.registerLT(ov::npuw::weights::LazyTensor(third), "NPU.1");
        EXPECT_NE(uid_new, uid0);
        EXPECT_NE(uid_new, uid1);
        res.evaluate_and_allocate();
        expect_tensors_equal(old_bank.get(uid0, "CPU"), res.get(uid0, "NPU.1"));
        expect_tensors_equal(old_bank.get(uid1, "CPU"), res.get(uid1, "NPU.1"));
        expect_tensors_equal(ov::npuw::weights::LazyTensor(third).eval(), res.get(uid_new, "NPU.1"));
    }
}

TEST(SerializationTest, AllSentinelsPass) {
    EXPECT_NO_THROW(expect_serialize_valid({-1, -1, -1}, {-1, -1, -1, -1, -1}, 0, 0, 0));
}

TEST(SerializationTest, AllSentinelsPassWithNonZeroInputCount) {
    EXPECT_NO_THROW(expect_serialize_valid({-1, -1, -1}, {-1, -1, -1, -1, -1}, 2, 4, 8));
}

TEST(SerializationTest, ValidHostGatherIndicesPass) {
    Gather hg{5, 3, 6};
    EXPECT_NO_THROW(expect_serialize_valid(hg, {-1, -1, -1, -1, -1}, 2, 4, 8));
}

TEST(SerializationTest, ValidQuantUnpackGatherIndicesPass) {
    QuantUnpackGather qug{0, 1, 2, 3, 4};
    EXPECT_NO_THROW(expect_serialize_valid({-1, -1, -1}, qug, 0, 0, 8));
}

TEST(SerializationTest, HostGatherDstIdxExactlyAtBoundFails) {
    Gather hg{8, 5, 0};
    EXPECT_THROW(expect_serialize_throws(hg, {-1, -1, -1, -1, -1}, 2, 4, 8), ov::Exception);
}

TEST(SerializationTest, HostGatherDstIdxFarOOBFails) {
    Gather hg{1000, 5, 0};
    EXPECT_THROW(expect_serialize_throws(hg, {-1, -1, -1, -1, -1}, 2, 4, 8), ov::Exception);
}

TEST(SerializationTest, HostGatherDstIdxNegativeNonSentinelFails) {
    Gather hg{-2, 5, 0};
    EXPECT_THROW(expect_serialize_throws(hg, {-1, -1, -1, -1, -1}, 2, 4, 8), ov::Exception);
}

TEST(SerializationTest, HostGatherIdxIdxOOBFails) {
    Gather hg{0, 5, 8};
    EXPECT_THROW(expect_serialize_throws(hg, {-1, -1, -1, -1, -1}, 2, 4, 8), ov::Exception);
}

TEST(SerializationTest, HostGatherSrcIdxBelowParamBaseFails) {
    Gather hg{0, 1, 0};
    EXPECT_THROW(expect_serialize_throws(hg, {-1, -1, -1, -1, -1}, 2, 4, 8), ov::Exception);
}

TEST(SerializationTest, HostGatherSrcIdxExactlyAtClosureEndFails) {
    Gather hg{0, 6, 0};
    EXPECT_THROW(expect_serialize_throws(hg, {-1, -1, -1, -1, -1}, 2, 4, 8), ov::Exception);
}

TEST(SerializationTest, HostGatherSrcIdxFarPastClosureFails) {
    Gather hg{0, 1000, 0};
    EXPECT_THROW(expect_serialize_throws(hg, {-1, -1, -1, -1, -1}, 2, 4, 8), ov::Exception);
}

TEST(SerializationTest, HostGatherSrcIdxAtLastValidClosureSlotPasses) {
    Gather hg{0, 5, 0};
    EXPECT_NO_THROW(expect_serialize_valid(hg, {-1, -1, -1, -1, -1}, 2, 4, 8));
}

TEST(SerializationTest, HostGatherActiveMissingSrcIdxFails) {
    Gather hg{0, -1, 1};
    EXPECT_THROW(expect_serialize_throws(hg, {-1, -1, -1, -1, -1}, 2, 4, 8), ov::Exception);
}

TEST(SerializationTest, HostGatherActiveMissingIdxIdxFails) {
    Gather hg{0, 5, -1};
    EXPECT_THROW(expect_serialize_throws(hg, {-1, -1, -1, -1, -1}, 2, 4, 8), ov::Exception);
}

TEST(SerializationTest, HostGatherInactiveNonSentinelSrcIdxFails) {
    Gather hg{-1, 5, -1};
    EXPECT_THROW(expect_serialize_throws(hg, {-1, -1, -1, -1, -1}, 2, 4, 8), ov::Exception);
}

TEST(SerializationTest, HostGatherInactiveNonSentinelIdxIdxFails) {
    Gather hg{-1, -1, 1};
    EXPECT_THROW(expect_serialize_throws(hg, {-1, -1, -1, -1, -1}, 2, 4, 8), ov::Exception);
}

TEST(SerializationTest, QuantUnpackGatherDstIdxOOBFails) {
    QuantUnpackGather qug{8, 0, -1, 1, 1};
    EXPECT_THROW(expect_serialize_throws({-1, -1, -1}, qug, 0, 0, 8), ov::Exception);
}

TEST(SerializationTest, QuantUnpackGatherSrcWIdxOOBFails) {
    QuantUnpackGather qug{0, 8, -1, 1, 1};
    EXPECT_THROW(expect_serialize_throws({-1, -1, -1}, qug, 0, 0, 8), ov::Exception);
}

TEST(SerializationTest, QuantUnpackGatherSrcZIdxOOBFails) {
    QuantUnpackGather qug{0, 1, 8, 1, 1};
    EXPECT_THROW(expect_serialize_throws({-1, -1, -1}, qug, 0, 0, 8), ov::Exception);
}

TEST(SerializationTest, QuantUnpackGatherSrcSIdxOOBFails) {
    QuantUnpackGather qug{0, 1, -1, 8, 1};
    EXPECT_THROW(expect_serialize_throws({-1, -1, -1}, qug, 0, 0, 8), ov::Exception);
}

TEST(SerializationTest, QuantUnpackGatherIdxIdxOOBFails) {
    QuantUnpackGather qug{0, 1, -1, 1, 8};
    EXPECT_THROW(expect_serialize_throws({-1, -1, -1}, qug, 0, 0, 8), ov::Exception);
}

TEST(SerializationTest, QuantUnpackGatherActiveMissingSrcWIdxFails) {
    QuantUnpackGather qug{0, -1, -1, 1, 1};
    EXPECT_THROW(expect_serialize_throws({-1, -1, -1}, qug, 0, 0, 8), ov::Exception);
}

TEST(SerializationTest, QuantUnpackGatherActiveMissingSrcSIdxFails) {
    QuantUnpackGather qug{0, 1, -1, -1, 1};
    EXPECT_THROW(expect_serialize_throws({-1, -1, -1}, qug, 0, 0, 8), ov::Exception);
}

TEST(SerializationTest, QuantUnpackGatherActiveMissingIdxIdxFails) {
    QuantUnpackGather qug{0, 1, -1, 1, -1};
    EXPECT_THROW(expect_serialize_throws({-1, -1, -1}, qug, 0, 0, 8), ov::Exception);
}

TEST(SerializationTest, QuantUnpackGatherActiveOptionalSrcZIdxPasses) {
    QuantUnpackGather qug{0, 1, -1, 2, 3};
    EXPECT_NO_THROW(expect_serialize_valid({-1, -1, -1}, qug, 0, 0, 8));
}

TEST(SerializationTest, QuantUnpackGatherInactiveNonSentinelSrcWIdxFails) {
    QuantUnpackGather qug{-1, 1, -1, -1, -1};
    EXPECT_THROW(expect_serialize_throws({-1, -1, -1}, qug, 0, 0, 8), ov::Exception);
}

TEST(SerializationTest, ParamBaseClosureSizeExceedsInputsFails) {
    EXPECT_THROW(expect_serialize_throws({-1, -1, -1}, {-1, -1, -1, -1, -1}, 6, 4, 8), ov::Exception);
}

TEST(SerializationTest, ParamBaseClosureSizeOverflowWrapFails) {
    EXPECT_THROW(
        expect_serialize_throws({-1, -1, -1}, {-1, -1, -1, -1, -1}, std::numeric_limits<std::size_t>::max(), 2, 8),
        ov::Exception);
}

TEST(SerializationTest, ParamBaseClosureSizeExactlyAtBoundPasses) {
    EXPECT_NO_THROW(expect_serialize_valid({-1, -1, -1}, {-1, -1, -1, -1, -1}, 4, 4, 8));
}

TEST(SerializationTest, ParamBaseLargerThanInputsFails) {
    EXPECT_THROW(expect_serialize_throws({-1, -1, -1}, {-1, -1, -1, -1, -1}, 9, 1, 8), ov::Exception);
}

TEST(SerializationTest, ParamBaseLargerThanInputsZeroClosureFails) {
    EXPECT_THROW(expect_serialize_throws({-1, -1, -1}, {-1, -1, -1, -1, -1}, 9, 0, 8), ov::Exception);
}

TEST(SerializationTest, NoCompiledModelAllSentinelsPasses) {
    EXPECT_NO_THROW(expect_serialize_valid({-1, -1, -1}, {-1, -1, -1, -1, -1}, 0, 0, 0));
}

TEST(SerializationTest, NoCompiledModelNonSentinelDstIdxFails) {
    EXPECT_THROW(expect_serialize_throws({0, -1, -1}, {-1, -1, -1, -1, -1}, 0, 0, 0), ov::Exception);
}

TEST(SerializationTest, NoCompiledModelNonSentinelSrcIdxFails) {
    EXPECT_THROW(expect_serialize_throws({-1, 0, -1}, {-1, -1, -1, -1, -1}, 0, 0, 0), ov::Exception);
}

TEST(SerializationTest, NoCompiledModelNonSentinelQuantDstIdxFails) {
    EXPECT_THROW(expect_serialize_throws({-1, -1, -1}, {0, -1, -1, -1, -1}, 0, 0, 0), ov::Exception);
}

TEST(SerializationTest, BlockKVHFAAllowsSmallerCompiledModel) {
    auto plugin = std::make_shared<NullPlugin>();
    auto model = make_validation_model(7);
    auto submodel = ov::npuw::CompiledModelDescTestAccessor::make();
    ov::npuw::CompiledModelDescTestAccessor::compiled_model(submodel) =
        ov::SoPtr<ov::ICompiledModel>{std::make_shared<MockSubCompiledModel>(model, plugin, ov::AnyMap{}), {}};
    ov::npuw::CompiledModelDescTestAccessor::param_base(submodel) = 18;

    ov::npuw::CompiledModelDescTestAccessor::SubmodelVec submodels;
    submodels.push_back(std::move(submodel));
    EXPECT_THROW(ov::npuw::CompiledModelDescTestAccessor::validate_submodels(submodels), ov::Exception);

    ov::npuw::v1::subgraphs::RuntimeBehaviorSpec behavior;
    behavior.handles_function_prologue = true;
    submodels[0].pipeline.runtime_behavior = std::move(behavior);
    // Other prologue-owning behaviors (Dynamic/Pyramid attention, MoE) still get the check.
    EXPECT_THROW(ov::npuw::CompiledModelDescTestAccessor::validate_submodels(submodels), ov::Exception);

    auto hfa = std::make_shared<ov::npuw::compiled::HostFlashAttention>();
    auto& sdpa_indices = hfa->_sdpa_attention_info._sdpa_indices;
    sdpa_indices.past_key_blocks = {0};
    sdpa_indices.past_value_blocks = {1};
    ov::npuw::attn::put_compiled_hfa(submodels[0].pipeline.context, hfa);
    // Regular HFA has a single past K/V input each and still gets the check.
    EXPECT_THROW(ov::npuw::CompiledModelDescTestAccessor::validate_submodels(submodels), ov::Exception);

    sdpa_indices.past_key_blocks = {0, 2};
    sdpa_indices.past_value_blocks = {1, 3};
    EXPECT_NO_THROW(ov::npuw::CompiledModelDescTestAccessor::validate_submodels(submodels));
}

TEST(SerializationTest, BlockKVHFAFuncallUsesFunctionBodyBehavior) {
    auto plugin = std::make_shared<NullPlugin>();
    auto model = make_validation_model(7);
    auto body = ov::npuw::CompiledModelDescTestAccessor::make();
    ov::npuw::CompiledModelDescTestAccessor::compiled_model(body) =
        ov::SoPtr<ov::ICompiledModel>{std::make_shared<MockSubCompiledModel>(model, plugin, ov::AnyMap{}), {}};
    body.replaced_by = 0;
    ov::npuw::CompiledModelDescTestAccessor::param_base(body) = 18;
    ov::npuw::v1::subgraphs::RuntimeBehaviorSpec behavior;
    behavior.handles_function_prologue = true;
    body.pipeline.runtime_behavior = std::move(behavior);

    auto hfa = std::make_shared<ov::npuw::compiled::HostFlashAttention>();
    auto& sdpa_indices = hfa->_sdpa_attention_info._sdpa_indices;
    sdpa_indices.past_key_blocks = {0, 2};
    sdpa_indices.past_value_blocks = {1, 3};
    ov::npuw::attn::put_compiled_hfa(body.pipeline.context, hfa);

    auto funcall = ov::npuw::CompiledModelDescTestAccessor::make();
    funcall.replaced_by = 0;
    ov::npuw::CompiledModelDescTestAccessor::param_base(funcall) = 18;

    ov::npuw::CompiledModelDescTestAccessor::SubmodelVec submodels;
    submodels.push_back(std::move(body));
    submodels.push_back(std::move(funcall));
    EXPECT_NO_THROW(ov::npuw::CompiledModelDescTestAccessor::validate_submodels(submodels));

    sdpa_indices.past_key_blocks = {0};
    sdpa_indices.past_value_blocks = {1};
    ov::npuw::CompiledModelDescTestAccessor::param_base(submodels[0]) = 0;
    EXPECT_THROW(ov::npuw::CompiledModelDescTestAccessor::validate_submodels(submodels), ov::Exception);
}

TEST(SerializationTest, FuncallSubmodelValidHostGatherPasses) {
    auto plugin = std::make_shared<NullPlugin>();
    auto model = make_validation_model(8);

    // Submodel 0: function body
    auto sub0 = ov::npuw::CompiledModelDescTestAccessor::make();
    ov::npuw::CompiledModelDescTestAccessor::compiled_model(sub0) =
        ov::SoPtr<ov::ICompiledModel>{std::make_shared<MockSubCompiledModel>(model, plugin, ov::AnyMap{}), {}};

    // Submodel 1: function call referencing submodel 0
    auto sub1 = ov::npuw::CompiledModelDescTestAccessor::make();
    sub1.replaced_by = 0;
    Gather hg{5, 3, 6};
    ov::npuw::CompiledModelDescTestAccessor::host_gather(sub1) = hg;
    ov::npuw::CompiledModelDescTestAccessor::param_base(sub1) = 2;
    auto& closure1 = ov::npuw::CompiledModelDescTestAccessor::closure(sub1);
    closure1.get().closure.resize(4);
    closure1.get().closure_uid.resize(4, -1);
    closure1.get().is_remote.resize(4, false);

    ov::npuw::CompiledModelDescTestAccessor::SubmodelVec submodels;
    submodels.push_back(std::move(sub0));
    submodels.push_back(std::move(sub1));

    std::stringstream ss;
    auto stream = Stream::writer(ss);
    EXPECT_NO_THROW(submodels[0].serialize(stream, {}));
    EXPECT_NO_THROW(submodels[1].serialize(stream, {}));
    EXPECT_NO_THROW(ov::npuw::CompiledModelDescTestAccessor::validate_submodels(submodels));
}

TEST(SerializationTest, FuncallSubmodelHostGatherDstIdxOOBFails) {
    auto plugin = std::make_shared<NullPlugin>();
    auto model = make_validation_model(8);

    // Submodel 0: function body
    auto sub0 = ov::npuw::CompiledModelDescTestAccessor::make();
    ov::npuw::CompiledModelDescTestAccessor::compiled_model(sub0) =
        ov::SoPtr<ov::ICompiledModel>{std::make_shared<MockSubCompiledModel>(model, plugin, ov::AnyMap{}), {}};

    // Submodel 1: function call referencing submodel 0, but host_gather dst_idx=8 is out of bounds [0, 8)
    auto sub1 = ov::npuw::CompiledModelDescTestAccessor::make();
    sub1.replaced_by = 0;
    Gather hg{8, 0, 0};
    ov::npuw::CompiledModelDescTestAccessor::host_gather(sub1) = hg;
    auto& closure1 = ov::npuw::CompiledModelDescTestAccessor::closure(sub1);
    closure1.get().closure.resize(1);
    closure1.get().closure_uid.resize(1, -1);
    closure1.get().is_remote.resize(1, false);

    ov::npuw::CompiledModelDescTestAccessor::SubmodelVec submodels;
    submodels.push_back(std::move(sub0));
    submodels.push_back(std::move(sub1));

    std::stringstream ss;
    auto stream = Stream::writer(ss);
    EXPECT_NO_THROW(submodels[0].serialize(stream, {}));
    EXPECT_NO_THROW(submodels[1].serialize(stream, {}));
    EXPECT_THROW(ov::npuw::CompiledModelDescTestAccessor::validate_submodels(submodels), ov::Exception);
}

TEST(SerializationTest, FuncallSubmodelClosureOverflowFails) {
    auto plugin = std::make_shared<NullPlugin>();
    auto model = make_validation_model(8);

    // Submodel 0: function body with 8 inputs
    auto sub0 = ov::npuw::CompiledModelDescTestAccessor::make();
    ov::npuw::CompiledModelDescTestAccessor::compiled_model(sub0) =
        ov::SoPtr<ov::ICompiledModel>{std::make_shared<MockSubCompiledModel>(model, plugin, ov::AnyMap{}), {}};

    // Submodel 1: function call referencing submodel 0, param_base=6 + closure_size=4 = 10 > 8
    auto sub1 = ov::npuw::CompiledModelDescTestAccessor::make();
    sub1.replaced_by = 0;
    ov::npuw::CompiledModelDescTestAccessor::param_base(sub1) = 6;
    auto& closure1 = ov::npuw::CompiledModelDescTestAccessor::closure(sub1);
    closure1.get().closure.resize(4);
    closure1.get().closure_uid.resize(4, -1);
    closure1.get().is_remote.resize(4, false);

    ov::npuw::CompiledModelDescTestAccessor::SubmodelVec submodels;
    submodels.push_back(std::move(sub0));
    submodels.push_back(std::move(sub1));

    std::stringstream ss;
    auto stream = Stream::writer(ss);
    EXPECT_NO_THROW(submodels[0].serialize(stream, {}));
    EXPECT_NO_THROW(submodels[1].serialize(stream, {}));
    EXPECT_THROW(ov::npuw::CompiledModelDescTestAccessor::validate_submodels(submodels), ov::Exception);
}

// Goes through the real import entry point, since a direct validate_submodels() call cannot prove the order.
TEST(SerializationTest, ImportRejectsFuncallClosureOverflowBeforeWeightsBankConsumptionPlainContainer) {
    expect_funcall_closure_overflow_rejected_before_weights_bank(false);
}

TEST(SerializationTest, ImportRejectsFuncallClosureOverflowBeforeWeightsBankConsumptionEncryptedContainer) {
    expect_funcall_closure_overflow_rejected_before_weights_bank(true);
}

TEST(SerializationTest, WeightlessImportPropagatesFinalizationFailurePlainContainer) {
    expect_weightless_import_finalization_failure(false);
}

TEST(SerializationTest, WeightlessImportPropagatesFinalizationFailureEncryptedContainer) {
    expect_weightless_import_finalization_failure(true);
}

TEST(SerializationTest, FuncallSubmodelRoundTripThroughReadPath) {
    auto plugin = std::make_shared<NullPlugin>();
    auto model = make_validation_model(8);
    ov::SoPtr<ov::ICompiledModel> body_cm{std::make_shared<MockSubCompiledModel>(model, plugin, ov::AnyMap{}), {}};

    auto sub0 = ov::npuw::CompiledModelDescTestAccessor::make();
    ov::npuw::CompiledModelDescTestAccessor::compiled_model(sub0) = body_cm;

    // Submodel 1: function call into submodel 0, carrying an active host gather
    auto sub1 = ov::npuw::CompiledModelDescTestAccessor::make();
    sub1.replaced_by = 0;
    Gather hg{5, 3, 6};
    ov::npuw::CompiledModelDescTestAccessor::host_gather(sub1) = hg;
    ov::npuw::CompiledModelDescTestAccessor::param_base(sub1) = 2;
    auto& closure1 = ov::npuw::CompiledModelDescTestAccessor::closure(sub1);
    closure1.get().closure.resize(4);
    closure1.get().closure_uid.resize(4, -1);
    closure1.get().is_remote.resize(4, false);
    for (auto& tensor : closure1.get().closure) {
        tensor = ov::Tensor(ov::element::u8, ov::Shape{1u});
    }

    std::stringstream ss;
    auto writer = Stream::writer(ss);
    ASSERT_NO_THROW(sub0.serialize(writer, {}));
    ASSERT_NO_THROW(sub1.serialize(writer, {}));

    ov::npuw::CompiledModelDescTestAccessor::SubmodelVec imported;
    imported.push_back(ov::npuw::CompiledModelDescTestAccessor::make());
    imported.push_back(ov::npuw::CompiledModelDescTestAccessor::make());

    // Reading a funcall desc must not trip the in-codec index check, which is skipped
    // because the funcall has no compiled model of its own at this point.
    auto reader = Stream::reader(ss);
    ASSERT_NO_THROW(imported[0].deserialize(reader, {}));
    ASSERT_NO_THROW(imported[1].deserialize(reader, {}));

    ASSERT_EQ(ov::npuw::CompiledModelDescTestAccessor::host_gather(imported[1]).dst_idx, 5);
    ASSERT_FALSE(ov::npuw::CompiledModelDescTestAccessor::compiled_model(imported[1]));

    // Import attaches a compiled model to the function body only.
    ov::npuw::CompiledModelDescTestAccessor::compiled_model(imported[0]) = body_cm;

    EXPECT_NO_THROW(ov::npuw::CompiledModelDescTestAccessor::validate_submodels(imported));

    ov::npuw::CompiledModelDescTestAccessor::host_gather(imported[1]).dst_idx = 8;
    EXPECT_THROW(ov::npuw::CompiledModelDescTestAccessor::validate_submodels(imported), ov::Exception);
}

// The checks below need no compiled model, so a funcall desc must be rejected by the codec itself.
TEST(SerializationTest, FuncallSubmodelNegativeGatherIndexFails) {
    auto desc = ov::npuw::CompiledModelDescTestAccessor::make();
    desc.replaced_by = 0;
    Gather hg{-5, 3, 6};
    ov::npuw::CompiledModelDescTestAccessor::host_gather(desc) = hg;
    ov::npuw::CompiledModelDescTestAccessor::param_base(desc) = 2;
    auto& closure = ov::npuw::CompiledModelDescTestAccessor::closure(desc);
    closure.get().closure.resize(4);
    closure.get().closure_uid.resize(4, -1);
    closure.get().is_remote.assign(4, false);

    std::stringstream ss;
    auto stream = Stream::writer(ss);
    EXPECT_THROW(desc.serialize(stream, {}), ov::Exception);
}

TEST(SerializationTest, FuncallSubmodelHostGatherSrcIdxOutOfClosureFails) {
    auto desc = ov::npuw::CompiledModelDescTestAccessor::make();
    desc.replaced_by = 0;
    // src_idx - param_base == 7, past the end of a 4-entry closure
    Gather hg{5, 9, 6};
    ov::npuw::CompiledModelDescTestAccessor::host_gather(desc) = hg;
    ov::npuw::CompiledModelDescTestAccessor::param_base(desc) = 2;
    auto& closure = ov::npuw::CompiledModelDescTestAccessor::closure(desc);
    closure.get().closure.resize(4);
    closure.get().closure_uid.resize(4, -1);
    closure.get().is_remote.assign(4, false);

    std::stringstream ss;
    auto stream = Stream::writer(ss);
    EXPECT_THROW(desc.serialize(stream, {}), ov::Exception);
}

TEST(SerializationTest, ReplacedByOutOfRangeFails) {
    // Submodel 0: replaced_by points to submodel 5 (out of range)
    auto sub0 = ov::npuw::CompiledModelDescTestAccessor::make();
    sub0.replaced_by = 5;

    ov::npuw::CompiledModelDescTestAccessor::SubmodelVec submodels;
    submodels.push_back(std::move(sub0));

    EXPECT_THROW(ov::npuw::CompiledModelDescTestAccessor::validate_submodels(submodels), ov::Exception);
}

TEST(SerializationTest, FunctionBodyWithCorruptedReplacedByFails) {
    auto plugin = std::make_shared<NullPlugin>();
    auto model = make_validation_model(8);

    // Submodel 0: Function body that has a compiled_model, but its replaced_by field is corrupted (points OOB to 99)
    auto sub0 = ov::npuw::CompiledModelDescTestAccessor::make();
    ov::npuw::CompiledModelDescTestAccessor::compiled_model(sub0) =
        ov::SoPtr<ov::ICompiledModel>{std::make_shared<MockSubCompiledModel>(model, plugin, ov::AnyMap{}), {}};
    sub0.replaced_by = 99;

    ov::npuw::CompiledModelDescTestAccessor::SubmodelVec submodels;
    submodels.push_back(std::move(sub0));

    EXPECT_THROW(ov::npuw::CompiledModelDescTestAccessor::validate_submodels(submodels), ov::Exception);
}

TEST(SerializationTest, MultiHopReplacedByFails) {
    auto plugin = std::make_shared<NullPlugin>();
    auto model = make_validation_model(8);

    // Submodel 0: function body with compiled_model
    auto sub0 = ov::npuw::CompiledModelDescTestAccessor::make();
    ov::npuw::CompiledModelDescTestAccessor::compiled_model(sub0) =
        ov::SoPtr<ov::ICompiledModel>{std::make_shared<MockSubCompiledModel>(model, plugin, ov::AnyMap{}), {}};

    // Submodel 1: function call targeting submodel 0 (no compiled_model)
    auto sub1 = ov::npuw::CompiledModelDescTestAccessor::make();
    sub1.replaced_by = 0;

    // Submodel 2: multi-hop function call targeting submodel 1 instead of function body submodel 0 directly
    auto sub2 = ov::npuw::CompiledModelDescTestAccessor::make();
    sub2.replaced_by = 1;

    ov::npuw::CompiledModelDescTestAccessor::SubmodelVec submodels;
    submodels.push_back(std::move(sub0));
    submodels.push_back(std::move(sub1));
    submodels.push_back(std::move(sub2));

    EXPECT_THROW(ov::npuw::CompiledModelDescTestAccessor::validate_submodels(submodels), ov::Exception);
}

TEST(SerializationTest, ReconstructClosureRejectsMismatchedClosureMetadata) {
    auto compiled = ov::npuw::CompiledModelDescSerializationAccess::make_serialized_compiled_model();
    auto& submodel = ov::npuw::CompiledModelDescSerializationAccess::append_submodel(*compiled);

    submodel.replaced_by = 0;
    auto& closure = submodel.closure.get();
    closure.closure.resize(1);
    closure.closure[0] = ov::Tensor(ov::element::f32, ov::Shape{1});
    closure.is_remote.resize(2, false);
    closure.closure_uid.resize(2, -1);

    OV_EXPECT_THROW_HAS_SUBSTRING(ov::npuw::CompiledModelDescSerializationAccess::run_reconstruct_closure(*compiled),
                                  ov::Exception,
                                  kExpectedIsRemoteSizeMessage);
}

TEST(SerializationTest, ReconstructClosureRejectsMismatchedScalesMetadata) {
    auto compiled = ov::npuw::CompiledModelDescSerializationAccess::make_serialized_compiled_model();
    auto& submodel = ov::npuw::CompiledModelDescSerializationAccess::append_submodel(*compiled);

    submodel.replaced_by = 0;
    auto& closure = submodel.closure.get();
    closure.closure.resize(1);
    closure.closure[0] = ov::Tensor(ov::element::f32, ov::Shape{1});
    closure.is_remote.resize(1, false);
    closure.closure_uid.resize(1, -1);
    submodel.scales.resize(2, ov::Tensor(ov::element::f32, ov::Shape{1}));
    submodel.zerops.resize(2, ov::Tensor(ov::element::f32, ov::Shape{1}));

    OV_EXPECT_THROW_HAS_SUBSTRING(ov::npuw::CompiledModelDescSerializationAccess::run_reconstruct_closure(*compiled),
                                  ov::Exception,
                                  kExpectedScalesSizeMessage);
}

TEST(SerializationTest, ReconstructClosureAcceptsAlignedScalesAndZerops) {
    auto compiled = ov::npuw::CompiledModelDescSerializationAccess::make_serialized_compiled_model();
    auto& submodel = ov::npuw::CompiledModelDescSerializationAccess::append_submodel(*compiled);

    submodel.replaced_by = 0;
    auto& closure = submodel.closure.get();
    closure.closure.resize(1);
    closure.closure[0] = ov::Tensor(ov::element::f32, ov::Shape{1});
    closure.is_remote.resize(1, false);
    closure.closure_uid.resize(1, -1);
    submodel.scales.resize(1, ov::Tensor(ov::element::f32, ov::Shape{1}));
    submodel.zerops.resize(1, ov::Tensor(ov::element::f32, ov::Shape{1}));

    EXPECT_NO_THROW(ov::npuw::CompiledModelDescSerializationAccess::run_reconstruct_closure(*compiled));
}

TEST(SerializationTest, FinalizeWeightsBankRejectsMismatchedZeropsMetadata) {
    auto compiled = ov::npuw::CompiledModelDescSerializationAccess::make_serialized_compiled_model();
    auto& submodel = ov::npuw::CompiledModelDescSerializationAccess::append_submodel(*compiled);

    submodel.replaced_by = 0;
    auto& closure = submodel.closure.get();
    closure.closure.resize(1);
    closure.closure[0] = ov::Tensor(ov::element::f32, ov::Shape{1});
    closure.is_remote.resize(1, false);
    closure.closure_uid.resize(1, -1);
    submodel.lazy_closure.resize(1);
    submodel.scales.resize(1, ov::Tensor(ov::element::f32, ov::Shape{1}));
    submodel.zerops.resize(2, ov::Tensor(ov::element::f32, ov::Shape{1}));

    ov::npuw::CompiledModelDescSerializationAccess::set_weights_bank(
        *compiled,
        std::make_shared<ov::npuw::weights::Bank>(nullptr, "CPU", "test-bank"));

    OV_EXPECT_THROW_HAS_SUBSTRING(ov::npuw::CompiledModelDescSerializationAccess::run_finalize_and_wait(*compiled),
                                  ov::Exception,
                                  kExpectedZeropsSizeMessage);
}

TEST(SerializationTest, FinalizeWeightsBankRejectsMismatchedLazyClosureMetadata) {
    auto compiled = ov::npuw::CompiledModelDescSerializationAccess::make_serialized_compiled_model();
    auto& submodel = ov::npuw::CompiledModelDescSerializationAccess::append_submodel(*compiled);

    submodel.replaced_by = 0;
    auto& closure = submodel.closure.get();
    closure.closure.resize(1);
    closure.closure[0] = ov::Tensor(ov::element::f32, ov::Shape{1});
    closure.is_remote.resize(1, false);
    closure.closure_uid.resize(1, -1);
    submodel.lazy_closure.resize(2);

    ov::npuw::CompiledModelDescSerializationAccess::set_weights_bank(
        *compiled,
        std::make_shared<ov::npuw::weights::Bank>(nullptr, "CPU", "test-bank"));

    OV_EXPECT_THROW_HAS_SUBSTRING(ov::npuw::CompiledModelDescSerializationAccess::run_finalize_and_wait(*compiled),
                                  ov::Exception,
                                  kExpectedLazyClosureSizeMessage);
}

TEST(SerializationTest, FinalizeWeightsBankRejectsMismatchedClosureAndLazyClosureMetadata) {
    auto compiled = ov::npuw::CompiledModelDescSerializationAccess::make_serialized_compiled_model();
    auto& submodel = ov::npuw::CompiledModelDescSerializationAccess::append_submodel(*compiled);

    submodel.replaced_by = 0;
    submodel.lazy_closure.resize(1);

    auto& closure = submodel.closure.get();
    closure.closure.resize(2);
    closure.closure[0] = ov::Tensor(ov::element::f32, ov::Shape{1});
    closure.closure[1] = ov::Tensor(ov::element::f32, ov::Shape{1});
    closure.is_remote.resize(2, false);
    closure.closure_uid.resize(2, -1);

    ov::npuw::CompiledModelDescSerializationAccess::set_weights_bank(
        *compiled,
        std::make_shared<ov::npuw::weights::Bank>(nullptr, "CPU", "test-bank"));

    OV_EXPECT_THROW_HAS_SUBSTRING(ov::npuw::CompiledModelDescSerializationAccess::run_finalize_and_wait(*compiled),
                                  ov::Exception,
                                  kExpectedLazyClosureSizeMessage);
}

TEST(SerializationTest, CompiledModelDesc_rejects_oob_cpu_closure_index_weightful) {
    using namespace ov::npuw::s11n;

    ImportWeightsContext ctx{false};
    const auto malformed_blob = make_blob_with_oob_cpu_closure_id(false);

    std::stringstream input(malformed_blob, std::ios::in | std::ios::out | std::ios::binary);
    OV_EXPECT_THROW_HAS_SUBSTRING(
        ov::npuw::CompiledModelDescSerializationAccess::deserialize_compiled_model_desc(input, ctx),
        ov::Exception,
        kExpectedOobIndexMessage);
}

TEST(SerializationTest, CompiledModelDesc_rejects_oob_cpu_closure_index_weightless) {
    using namespace ov::npuw::s11n;

    ImportWeightsContext ctx{true};
    const auto malformed_blob = make_blob_with_oob_cpu_closure_id(true);

    std::stringstream input(malformed_blob, std::ios::in | std::ios::out | std::ios::binary);
    OV_EXPECT_THROW_HAS_SUBSTRING(
        ov::npuw::CompiledModelDescSerializationAccess::deserialize_compiled_model_desc(input, ctx),
        ov::Exception,
        kExpectedOobIndexMessage);
}

TEST(SerializationTest, CompiledModelDesc_rejects_closure_uid_size_mismatch_weightful) {
    using namespace ov::npuw::s11n;

    ImportWeightsContext ctx{false};
    const auto malformed_blob = make_blob_with_metadata_size(false,
                                                             /*closure_size=*/1u,
                                                             /*is_remote_size=*/1u,
                                                             /*closure_uid_size=*/2u);

    std::stringstream input(malformed_blob, std::ios::in | std::ios::out | std::ios::binary);
    OV_EXPECT_THROW_HAS_SUBSTRING(
        ov::npuw::CompiledModelDescSerializationAccess::deserialize_compiled_model_desc(input, ctx),
        ov::Exception,
        kExpectedClosureUidSizeMessage);
}

TEST(SerializationTest, CompiledModelDesc_rejects_closure_uid_size_mismatch_weightless) {
    using namespace ov::npuw::s11n;

    ImportWeightsContext ctx{true};
    const auto malformed_blob = make_blob_with_metadata_size(true,
                                                             /*closure_size=*/1u,
                                                             /*is_remote_size=*/1u,
                                                             /*closure_uid_size=*/2u);

    std::stringstream input(malformed_blob, std::ios::in | std::ios::out | std::ios::binary);
    OV_EXPECT_THROW_HAS_SUBSTRING(
        ov::npuw::CompiledModelDescSerializationAccess::deserialize_compiled_model_desc(input, ctx),
        ov::Exception,
        kExpectedClosureUidSizeMessage);
}

TEST(SerializationTest, CompiledModelDesc_rejects_is_remote_size_mismatch_weightful) {
    using namespace ov::npuw::s11n;

    ImportWeightsContext ctx{false};
    const auto malformed_blob = make_blob_with_metadata_size(false,
                                                             /*closure_size=*/1u,
                                                             /*is_remote_size=*/2u,
                                                             /*closure_uid_size=*/1u);

    std::stringstream input(malformed_blob, std::ios::in | std::ios::out | std::ios::binary);
    OV_EXPECT_THROW_HAS_SUBSTRING(
        ov::npuw::CompiledModelDescSerializationAccess::deserialize_compiled_model_desc(input, ctx),
        ov::Exception,
        kExpectedIsRemoteSizeMessage);
}

TEST(SerializationTest, CompiledModelDesc_rejects_is_remote_size_mismatch_weightless) {
    using namespace ov::npuw::s11n;

    ImportWeightsContext ctx{true};
    const auto malformed_blob = make_blob_with_metadata_size(true,
                                                             /*closure_size=*/1u,
                                                             /*is_remote_size=*/2u,
                                                             /*closure_uid_size=*/1u);

    std::stringstream input(malformed_blob, std::ios::in | std::ios::out | std::ios::binary);
    OV_EXPECT_THROW_HAS_SUBSTRING(
        ov::npuw::CompiledModelDescSerializationAccess::deserialize_compiled_model_desc(input, ctx),
        ov::Exception,
        kExpectedIsRemoteSizeMessage);
}

TEST(SerializationTest, CompiledModelDesc_rejects_scales_size_mismatch_weightful) {
    using namespace ov::npuw::s11n;

    ImportWeightsContext ctx{false};
    const auto malformed_blob = make_blob_with_metadata_size(false,
                                                             /*closure_size=*/2u,
                                                             /*is_remote_size=*/2u,
                                                             /*closure_uid_size=*/2u,
                                                             /*scales_size=*/1u,
                                                             /*zerops_size=*/2u);

    std::stringstream input(malformed_blob, std::ios::in | std::ios::out | std::ios::binary);
    OV_EXPECT_THROW_HAS_SUBSTRING(
        ov::npuw::CompiledModelDescSerializationAccess::deserialize_compiled_model_desc(input, ctx),
        ov::Exception,
        kExpectedScalesSizeMessage);
}

TEST(SerializationTest, CompiledModelDesc_rejects_scales_size_mismatch_weightless) {
    using namespace ov::npuw::s11n;

    ImportWeightsContext ctx{true};
    const auto malformed_blob = make_blob_with_metadata_size(true,
                                                             /*closure_size=*/2u,
                                                             /*is_remote_size=*/2u,
                                                             /*closure_uid_size=*/2u,
                                                             /*scales_size=*/1u,
                                                             /*zerops_size=*/2u);

    std::stringstream input(malformed_blob, std::ios::in | std::ios::out | std::ios::binary);
    OV_EXPECT_THROW_HAS_SUBSTRING(
        ov::npuw::CompiledModelDescSerializationAccess::deserialize_compiled_model_desc(input, ctx),
        ov::Exception,
        kExpectedScalesSizeMessage);
}

TEST(SerializationTest, CompiledModelDesc_rejects_missing_zerops_for_scaled_closure_weightful) {
    using namespace ov::npuw::s11n;

    ImportWeightsContext ctx{false};
    const auto malformed_blob = make_blob_with_metadata_size(false,
                                                             /*closure_size=*/2u,
                                                             /*is_remote_size=*/2u,
                                                             /*closure_uid_size=*/2u,
                                                             /*scales_size=*/2u,
                                                             /*zerops_size=*/0u);

    std::stringstream input(malformed_blob, std::ios::in | std::ios::out | std::ios::binary);
    OV_EXPECT_THROW_HAS_SUBSTRING(
        ov::npuw::CompiledModelDescSerializationAccess::deserialize_compiled_model_desc(input, ctx),
        ov::Exception,
        kExpectedZeropsSizeMessage);
}

TEST(SerializationTest, CompiledModelDesc_rejects_missing_zerops_for_scaled_closure_weightless) {
    using namespace ov::npuw::s11n;

    ImportWeightsContext ctx{true};
    const auto malformed_blob = make_blob_with_metadata_size(true,
                                                             /*closure_size=*/2u,
                                                             /*is_remote_size=*/2u,
                                                             /*closure_uid_size=*/2u,
                                                             /*scales_size=*/2u,
                                                             /*zerops_size=*/0u);

    std::stringstream input(malformed_blob, std::ios::in | std::ios::out | std::ios::binary);
    OV_EXPECT_THROW_HAS_SUBSTRING(
        ov::npuw::CompiledModelDescSerializationAccess::deserialize_compiled_model_desc(input, ctx),
        ov::Exception,
        kExpectedZeropsSizeMessage);
}

TEST(SerializationTest, CompiledModelDesc_rejects_missing_scales_for_zeropped_closure_weightful) {
    using namespace ov::npuw::s11n;

    ImportWeightsContext ctx{false};
    const auto malformed_blob = make_blob_with_metadata_size(false,
                                                             /*closure_size=*/2u,
                                                             /*is_remote_size=*/2u,
                                                             /*closure_uid_size=*/2u,
                                                             /*scales_size=*/0u,
                                                             /*zerops_size=*/2u);

    std::stringstream input(malformed_blob, std::ios::in | std::ios::out | std::ios::binary);
    OV_EXPECT_THROW_HAS_SUBSTRING(
        ov::npuw::CompiledModelDescSerializationAccess::deserialize_compiled_model_desc(input, ctx),
        ov::Exception,
        kExpectedScalesSizeMessage);
}

TEST(SerializationTest, CompiledModelDesc_rejects_weightless_cpu_closure_count_mismatch) {
    using namespace ov::npuw::s11n;

    ImportWeightsContext ctx{true};
    // 1 CPU id but 0 CPU tensors actually written -> ids/tensor count mismatch.
    const auto malformed_blob = make_weightless_blob_with_cpu_or_non_cpu_mismatch(/*cpu_ids_count=*/1u,
                                                                                  /*cpu_tensors_count=*/0u,
                                                                                  /*non_cpu_ids_count=*/0u,
                                                                                  /*non_cpu_tensors_count=*/0u,
                                                                                  /*non_cpu_index=*/0u);

    std::stringstream input(malformed_blob, std::ios::in | std::ios::out | std::ios::binary);
    OV_EXPECT_THROW_HAS_SUBSTRING(
        ov::npuw::CompiledModelDescSerializationAccess::deserialize_compiled_model_desc(input, ctx),
        ov::Exception,
        kExpectedCpuCountMismatchMessage);
}

TEST(SerializationTest, CompiledModelDesc_rejects_weightless_non_cpu_closure_count_mismatch) {
    using namespace ov::npuw::s11n;

    ImportWeightsContext ctx{true};
    // CPU side is well-formed (0 ids / 0 tensors), but 1 non-CPU id with 0 non-CPU tensors
    // actually written -> non-CPU ids/tensor count mismatch.
    const auto malformed_blob = make_weightless_blob_with_cpu_or_non_cpu_mismatch(/*cpu_ids_count=*/0u,
                                                                                  /*cpu_tensors_count=*/0u,
                                                                                  /*non_cpu_ids_count=*/1u,
                                                                                  /*non_cpu_tensors_count=*/0u,
                                                                                  /*non_cpu_index=*/0u);

    std::stringstream input(malformed_blob, std::ios::in | std::ios::out | std::ios::binary);
    OV_EXPECT_THROW_HAS_SUBSTRING(
        ov::npuw::CompiledModelDescSerializationAccess::deserialize_compiled_model_desc(input, ctx),
        ov::Exception,
        kExpectedNonCpuCountMismatchMessage);
}

TEST(SerializationTest, CompiledModelDesc_rejects_weightless_non_cpu_closure_index_out_of_range) {
    using namespace ov::npuw::s11n;

    ImportWeightsContext ctx{true};
    // CPU side is well-formed (0 ids / 0 tensors); non-CPU ids/tensors counts match (1/1), but
    // the single non-CPU index (5) is out of range for closure_size == 1.
    const auto malformed_blob = make_weightless_blob_with_cpu_or_non_cpu_mismatch(/*cpu_ids_count=*/0u,
                                                                                  /*cpu_tensors_count=*/0u,
                                                                                  /*non_cpu_ids_count=*/1u,
                                                                                  /*non_cpu_tensors_count=*/1u,
                                                                                  /*non_cpu_index=*/5u);

    std::stringstream input(malformed_blob, std::ios::in | std::ios::out | std::ios::binary);
    OV_EXPECT_THROW_HAS_SUBSTRING(
        ov::npuw::CompiledModelDescSerializationAccess::deserialize_compiled_model_desc(input, ctx),
        ov::Exception,
        kExpectedNonCpuOobIndexMessage);
}

TEST(SerializationTest, CompiledModelDesc_rejects_swapped_weightless_closure_classification) {
    using namespace ov::npuw::s11n;

    ImportWeightsContext ctx{true};
    const auto malformed_blob = make_weightless_blob_with_closure_classification({1u}, {0u});

    std::stringstream input(malformed_blob, std::ios::in | std::ios::out | std::ios::binary);
    OV_EXPECT_THROW_HAS_SUBSTRING(
        ov::npuw::CompiledModelDescSerializationAccess::deserialize_compiled_model_desc(input, ctx),
        ov::Exception,
        kExpectedCpuClassificationMismatchMessage);
}

TEST(SerializationTest, CompiledModelDesc_rejects_non_cpu_closure_with_cpu_uid) {
    using namespace ov::npuw::s11n;

    ImportWeightsContext ctx{true};
    const auto malformed_blob = make_weightless_blob_with_closure_classification({}, {0u});

    std::stringstream input(malformed_blob, std::ios::in | std::ios::out | std::ios::binary);
    OV_EXPECT_THROW_HAS_SUBSTRING(
        ov::npuw::CompiledModelDescSerializationAccess::deserialize_compiled_model_desc(input, ctx),
        ov::Exception,
        kExpectedNonCpuClassificationMismatchMessage);
}

TEST(SerializationTest, CompiledModelDesc_rejects_duplicate_weightless_closure_id) {
    using namespace ov::npuw::s11n;

    ImportWeightsContext ctx{true};
    const auto malformed_blob = make_weightless_blob_with_closure_classification({0u, 0u}, {1u});

    std::stringstream input(malformed_blob, std::ios::in | std::ios::out | std::ios::binary);
    OV_EXPECT_THROW_HAS_SUBSTRING(
        ov::npuw::CompiledModelDescSerializationAccess::deserialize_compiled_model_desc(input, ctx),
        ov::Exception,
        kExpectedDuplicateClosureIndexMessage);
}

TEST(SerializationTest, CompiledModelDesc_rejects_incomplete_weightless_closure_partition) {
    using namespace ov::npuw::s11n;

    ImportWeightsContext ctx{true};
    const auto malformed_blob = make_weightless_blob_with_closure_classification({0u}, {});

    std::stringstream input(malformed_blob, std::ios::in | std::ios::out | std::ios::binary);
    OV_EXPECT_THROW_HAS_SUBSTRING(
        ov::npuw::CompiledModelDescSerializationAccess::deserialize_compiled_model_desc(input, ctx),
        ov::Exception,
        kExpectedIncompleteClosurePartitionMessage);
}

TEST(SerializationTest, CompiledModelDesc_rejects_uninitialized_weightless_closure_payloads) {
    using namespace ov::npuw::s11n;

    ImportWeightsContext ctx{true};
    const auto uninitialized_cpu_blob = make_weightless_blob_with_closure_classification({0u}, {1u}, false);
    std::stringstream cpu_input(uninitialized_cpu_blob, std::ios::in | std::ios::out | std::ios::binary);
    OV_EXPECT_THROW_HAS_SUBSTRING(
        ov::npuw::CompiledModelDescSerializationAccess::deserialize_compiled_model_desc(cpu_input, ctx),
        ov::Exception,
        kExpectedUninitializedCpuTensorMessage);

    const auto uninitialized_non_cpu_blob = make_weightless_blob_with_closure_classification({0u}, {1u}, true, false);
    std::stringstream non_cpu_input(uninitialized_non_cpu_blob, std::ios::in | std::ios::out | std::ios::binary);
    OV_EXPECT_THROW_HAS_SUBSTRING(
        ov::npuw::CompiledModelDescSerializationAccess::deserialize_compiled_model_desc(non_cpu_input, ctx),
        ov::Exception,
        kExpectedUninitializedNonCpuTensorMessage);
}

TEST(SerializationTest, CompiledModelDesc_accepts_weightless_closure_classification) {
    using namespace ov::npuw::s11n;

    ImportWeightsContext ctx{true};
    const auto valid_blob = make_weightless_blob_with_closure_classification({0u}, {1u});

    std::stringstream input(valid_blob, std::ios::in | std::ios::out | std::ios::binary);
    EXPECT_NO_THROW(ov::npuw::CompiledModelDescSerializationAccess::deserialize_compiled_model_desc(input, ctx));
}

// Sub-byte coverage: the byte size is the *packed* size (ov::util::get_memory_size), which is what
// both Constant::get_byte_size() and ov::Tensor::get_byte_size() report - not shape_size * size(),
// which over-reports a 4-bit weight 2x and would reject most of NPUW's mostly-4-bit LLM blobs.
TEST(SerializationTest, OVTypes_LazyTensor_weightless_mmap_u4_roundtrip) {
    // 16 nibbles -> 8 bytes
    expect_lazy_weightless_mmap_roundtrip(ov::element::u4, ov::Shape{2, 8}, 8, 16, "u4");
}

TEST(SerializationTest, OVTypes_LazyTensor_weightless_mmap_u4_odd_element_count_roundtrip) {
    // 5 nibbles -> 3 bytes, the high nibble of the last byte is unused
    expect_lazy_weightless_mmap_roundtrip(ov::element::u4, ov::Shape{5}, 3, 4, "u4_odd");
}

TEST(SerializationTest, OVTypes_LazyTensor_weightless_mmap_i4_roundtrip) {
    // 9 nibbles -> 5 bytes
    expect_lazy_weightless_mmap_roundtrip(ov::element::i4, ov::Shape{3, 3}, 0, 8, "i4");
}

TEST(SerializationTest, OVTypes_LazyTensor_weightless_mmap_nf4_roundtrip) {
    // 32 nibbles -> 16 bytes; non-zero tail so that exact_fit below stays the only edge case
    expect_lazy_weightless_mmap_roundtrip(ov::element::nf4, ov::Shape{1, 32}, 16, 8, "nf4");
}

TEST(SerializationTest, OVTypes_LazyTensor_weightless_mmap_u1_roundtrip) {
    // 12 bits -> 2 bytes
    expect_lazy_weightless_mmap_roundtrip(ov::element::u1, ov::Shape{12}, 4, 4, "u1");
}

TEST(SerializationTest, OVTypes_LazyTensor_weightless_mmap_u3_roundtrip) {
    // Split-bit type: 8 elements share one 24-bit storage unit -> 3 bytes
    expect_lazy_weightless_mmap_roundtrip(ov::element::u3, ov::Shape{8}, 1, 4, "u3");
}

TEST(SerializationTest, OVTypes_LazyTensor_weightless_mmap_f32_roundtrip) {
    expect_lazy_weightless_mmap_roundtrip(ov::element::f32, ov::Shape{2, 2}, 8, 8, "f32");
}

// offset + byte_size == weights size must still be accepted - the guard is inclusive on purpose.
TEST(SerializationTest, OVTypes_LazyTensor_weightless_mmap_exact_fit_roundtrip) {
    expect_lazy_weightless_mmap_roundtrip(ov::element::u4, ov::Shape{2, 8}, 8, 0, "u4_exact");
}

TEST(SerializationTest, OVTypes_LazyTensor_weightless_mmap_offset_oob) {
    // shape {4} u8 = 4 bytes, but the offset is far past the 8-byte weights file
    expect_lazy_weightless_mmap_rejected(ov::element::u8, ov::Shape{4}, 64 * 1024, 8, "u8_oob");
}

TEST(SerializationTest, OVTypes_LazyTensor_weightless_mmap_size_overflow) {
    // offset 0, but the shape spans 128 bytes while the weights file holds only 8
    expect_lazy_weightless_mmap_rejected(ov::element::u8, ov::Shape{128}, 0, 8, "u8_size");
}

TEST(SerializationTest, OVTypes_LazyTensor_weightless_mmap_string_type_rejected) {
    expect_lazy_weightless_mmap_rejected(ov::element::string,
                                         ov::Shape{2},
                                         0,
                                         4096,
                                         "string",
                                         "[NPU] ORC weight has unsupported element type");
}

TEST(SerializationTest, OVTypes_LazyTensor_weightless_mmap_u4_off_by_one_oob) {
    // 8-byte weight at offset 1 in an 8-byte file: one byte short
    expect_lazy_weightless_mmap_rejected(ov::element::u4, ov::Shape{2, 8}, 1, 8, "u4_off_by_one");
}

// The three tests below patch the blob to break the byte_size/shape agreement - a Constant-derived
// one never can. That is the bypass: the range check sees only byte_size, eval() uses the shape.

// byte_size = 0 satisfies any range check, but f32 {7,1013} spans 28364 bytes of an 8-byte file.
TEST(SerializationTest, OVTypes_LazyTensor_weightless_mmap_crafted_byte_size_zeroed) {
    expect_lazy_weightless_mmap_crafted_rejected(ov::element::f32, ov::Shape{7, 1013}, 0, 8, 28364, 0, "craft_bs0");
}

// The declared byte_size (4024) fits the 4096-byte file, but the inflated shape spans 8056 bytes.
TEST(SerializationTest, OVTypes_LazyTensor_weightless_mmap_crafted_shape_inflated) {
    expect_lazy_weightless_mmap_crafted_rejected(ov::element::f32, ov::Shape{2, 503}, 0, 4096, 503, 1007, "craft_shp");
}

// 7 * SIZE_MAX wraps, so get_memory_size_safe() returns nullopt.
TEST(SerializationTest, OVTypes_LazyTensor_weightless_mmap_crafted_shape_product_overflow) {
    expect_lazy_weightless_mmap_crafted_rejected(ov::element::f32,
                                                 ov::Shape{7, 1013},
                                                 0,
                                                 8,
                                                 1013,
                                                 std::numeric_limits<std::size_t>::max(),
                                                 "craft_ovf");
}

// Covers the validate_weight_range() call in eval(): eval() maps the file again, possibly long
// after import, so it may have been truncated or replaced in the meantime (TOCTOU).
TEST(SerializationTest, OVTypes_LazyTensor_weightless_mmap_file_shrunk_after_import) {
    using namespace ov::npuw::s11n;

    const auto type = ov::element::u4;
    const ov::Shape shape{2, 8};  // 16 nibbles -> 8 packed bytes
    const std::size_t offset = 8;
    const auto packed_size = ov::util::get_memory_size(type, ov::shape_size(shape));

    // Initially the file holds the whole weight: 8 filler bytes + 8 payload bytes.
    std::vector<uint8_t> file_bytes(offset, 0xCCu);
    file_bytes.insert(file_bytes.end(), packed_size, 0x5Au);
    const ScopedFile weights_file = write_binary_file("u4_shrunk", file_bytes);

    auto constant = make_weightless_constant_from_bytes(type, shape, std::vector<uint8_t>(packed_size, 0x5Au), offset);
    ov::npuw::weights::LazyTensor var(constant);
    ov::npuw::weights::LazyTensor res;

    std::stringstream ss;
    write(ss, var);
    read(ss, res);

    {
        auto mapped = ov::load_mmap_object(weights_file.path);
        ASSERT_NE(mapped, nullptr);
        auto weights = std::make_shared<Weights>(reinterpret_cast<char*>(mapped->data()), mapped->size(), mapped);

        // The description is valid against the file as it is right now, so import succeeds.
        ImportWeightsContext import_ctx{true, weights, weights_file.path.string(), {}, {}};
        ASSERT_NO_THROW(res.read_weight(import_ctx));
    }  // import-time mapping released here - the file can be rewritten now

    // Truncate down to the filler - kept non-empty, mapping an empty file fails differently.
    {
        std::ofstream os(weights_file.path, std::ios::binary | std::ios::trunc);
        const std::vector<uint8_t> tiny(offset, 0xCCu);
        os.write(reinterpret_cast<const char*>(tiny.data()), static_cast<std::streamsize>(tiny.size()));
    }

    // offset (8) <= weights_size (8), but byte_size (8) > weights_size - offset (0)
    OV_EXPECT_THROW_HAS_SUBSTRING(res.eval(), ov::AssertFailure, "[NPU] ORC weight offset/size out of range");
}

TEST(SerializationTest, MmapWeights_releases_provider_handle) {
    // FileHandleProvider hands over handle ownership to mmap_weights().
    const std::vector<uint8_t> file_bytes(64, 0x5Au);
    const ScopedFile weights_file = write_binary_file("handle_provider", file_bytes);

    ov::FileHandle last_handle{};
    const ov::FileHandleProvider provider = [&] {
        last_handle = ov::test::utils::open_ro_file(weights_file.path);
        return last_handle;
    };

    for (int cycle = 0; cycle < 3; ++cycle) {
        {
            auto mapped = ov::npuw::s11n::mmap_weights(provider);
            ASSERT_NE(mapped, nullptr);
            ASSERT_EQ(mapped->size(), file_bytes.size());
        }
        EXPECT_FALSE(ov::test::utils::is_file_handle_open(last_handle)) << "cycle " << cycle;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Off-device (offline) compilation: no execution device is reported by the compiled submodels
// ---------------------------------------------------------------------------------------------------------------
namespace {

// Reports a fixed execution_devices list: empty is what an NPU compiled model returns without a physical device.
class ExecDevicesCompiledModel final : public ov::ICompiledModel {
public:
    ExecDevicesCompiledModel(const std::shared_ptr<ov::Model>& model,
                             const std::shared_ptr<const ov::IPlugin>& plugin,
                             std::vector<std::string> exec_devices)
        : ov::ICompiledModel(model, plugin, nullptr, nullptr),
          m_exec_devices(std::move(exec_devices)) {}

    void export_model(std::ostream&) const override {}
    std::shared_ptr<const ov::Model> get_runtime_model() const override {
        OPENVINO_THROW("Unexpected get_runtime_model call");
    }
    void set_property(const ov::AnyMap&) override {}
    ov::Any get_property(const std::string& name) const override {
        OPENVINO_ASSERT(name == ov::execution_devices.name(), "Unsupported property: ", name);
        return ov::Any(m_exec_devices);
    }
    // what a failsafe compiled model reports after the active device changed (e.g. NPU -> CPU failover)
    void set_exec_devices(std::vector<std::string> exec_devices) {
        m_exec_devices = std::move(exec_devices);
    }
    std::shared_ptr<ov::ISyncInferRequest> create_sync_infer_request() const override {
        OPENVINO_THROW("Unexpected create_sync_infer_request call");
    }

private:
    std::vector<std::string> m_exec_devices;
};

// Off-device model that fails over to CPU while the weights are finalized: any thread other than the creating one sees
// no execution device on its first query and "CPU" afterwards.
class FailoverDuringFinalizeCompiledModel final : public ov::ICompiledModel {
public:
    explicit FailoverDuringFinalizeCompiledModel(const std::shared_ptr<const ov::IPlugin>& plugin)
        : ov::ICompiledModel(make_validation_model(1), plugin, nullptr, nullptr),
          m_owner(std::this_thread::get_id()) {}

    void export_model(std::ostream&) const override {}
    std::shared_ptr<const ov::Model> get_runtime_model() const override {
        OPENVINO_THROW("Unexpected get_runtime_model call");
    }
    void set_property(const ov::AnyMap&) override {}
    ov::Any get_property(const std::string& name) const override {
        OPENVINO_ASSERT(name == ov::execution_devices.name(), "Unsupported property: ", name);
        const bool failed_over = std::this_thread::get_id() != m_owner && m_other_thread_queries++ > 0;
        return ov::Any(failed_over ? std::vector<std::string>{"CPU"} : std::vector<std::string>{});
    }
    std::shared_ptr<ov::ISyncInferRequest> create_sync_infer_request() const override {
        OPENVINO_THROW("Unexpected create_sync_infer_request call");
    }

private:
    std::thread::id m_owner;
    mutable std::atomic<int> m_other_thread_queries{0};
};

ov::SoPtr<ov::ICompiledModel> make_exec_devices_compiled_model(std::vector<std::string> exec_devices) {
    auto plugin = std::make_shared<SerializationNullPlugin>();
    return ov::SoPtr<ov::ICompiledModel>(
        std::make_shared<ExecDevicesCompiledModel>(make_validation_model(1), plugin, std::move(exec_devices)));
}

std::string wire_bytes(ov::npuw::weights::Bank& bank) {
    std::stringstream ss;
    ov::npuw::s11n::write(ss, bank);
    return ss.str();
}

}  // namespace

// target_device() is the execution device whenever there is one (nothing changes for on-device models)
TEST(OffDeviceTest, TargetDeviceIsExecutionDeviceWhenPresent) {
    using Access = ov::npuw::CompiledModelDescSerializationAccess;
    using DescAccess = ov::npuw::CompiledModelDescTestAccessor;

    auto compiled = Access::make_serialized_compiled_model();
    Access::set_dev_list(*compiled, {"NPU", "CPU"});
    DescAccess::compiled_model(Access::append_submodel(*compiled)) = make_exec_devices_compiled_model({"NPU.0"});
    DescAccess::compiled_model(Access::append_submodel(*compiled)) = make_exec_devices_compiled_model({"CPU"});
    for (std::size_t i = 0; i < 2; ++i) {
        EXPECT_EQ(compiled->submodel_device(i), Access::target_device(*compiled, i));
        EXPECT_EQ(compiled->submodel_device(i), Access::weights_bank_device(*compiled, i));
    }
    EXPECT_EQ("NPU.0", Access::target_device(*compiled, 0));
    EXPECT_EQ("CPU", Access::weights_bank_device(*compiled, 1));
}

// An off-device submodel reports no execution device at runtime, but its compile target is known for export
TEST(OffDeviceTest, TargetDeviceFallsBackToCompileDevice) {
    using Access = ov::npuw::CompiledModelDescSerializationAccess;
    using DescAccess = ov::npuw::CompiledModelDescTestAccessor;

    auto compiled = Access::make_serialized_compiled_model();
    Access::set_dev_list(*compiled, {"NPU"});
    auto& off_device = Access::append_submodel(*compiled);
    DescAccess::compiled_model(off_device) = make_exec_devices_compiled_model({});
    off_device.compile_device = "NPU";
    Access::append_submodel(*compiled);                  // optimized out: no compiled model
    Access::append_submodel(*compiled).replaced_by = 0;  // function call of the off-device body

    EXPECT_EQ("", compiled->submodel_device(0));  // runtime view is unchanged
    EXPECT_EQ("NPU", Access::target_device(*compiled, 0));
    EXPECT_EQ("", Access::target_device(*compiled, 1));
    EXPECT_EQ("NPU", Access::target_device(*compiled, 2));
}

// NPUW_DEVICES=NPU.4000,NPU.5010 with a subgraph pinned to the second entry keeps its target
TEST(OffDeviceTest, PinnedTargetIsKept) {
    using Access = ov::npuw::CompiledModelDescSerializationAccess;
    using DescAccess = ov::npuw::CompiledModelDescTestAccessor;

    auto compiled = Access::make_serialized_compiled_model();
    Access::set_dev_list(*compiled, {"NPU.4000", "NPU.5010"});
    auto& pinned = Access::append_submodel(*compiled);
    DescAccess::compiled_model(pinned) = make_exec_devices_compiled_model({});
    pinned.compile_device = "NPU.5010";
    EXPECT_EQ("NPU.5010", Access::target_device(*compiled, 0));
    EXPECT_EQ(1u, Access::find_device_index_for_test(std::vector<std::string>{"NPU.4000", "NPU.5010"}, "NPU.5010"));
    EXPECT_EQ(0u, Access::find_device_index_for_test(std::vector<std::string>{"NPU.4000", "NPU.5010"}, "NPU.4000"));
    // un-indexed execution device still matches by the canonical name (first entry)
    EXPECT_EQ(0u, Access::find_device_index_for_test(std::vector<std::string>{"NPU.4000", "NPU.5010"}, "NPU.0"));
}

// A model restored from a blob keeps the recorded selector while the runtime device is of the same kind
TEST(OffDeviceTest, RestoredModelKeepsTheRecordedSelector) {
    using Access = ov::npuw::CompiledModelDescSerializationAccess;
    using DescAccess = ov::npuw::CompiledModelDescTestAccessor;

    auto make = [&](bool from_blob, std::vector<std::string> exec_devices) {
        auto compiled = Access::make_serialized_compiled_model();
        Access::set_dev_list(*compiled, {"NPU.4000", "NPU.5010", "CPU"});
        auto& body = Access::append_submodel(*compiled);
        DescAccess::compiled_model(body) = make_exec_devices_compiled_model(std::move(exec_devices));
        body.compile_device = "NPU.5010";
        body.device_from_blob = from_blob;
        Access::append_submodel(*compiled).replaced_by = 0;
        return compiled;
    };

    auto restored = make(true, {"NPU.0"});  // an NPU always reports NPU.0
    EXPECT_EQ("NPU.5010", Access::target_device(*restored, 0));
    EXPECT_EQ("NPU.5010", Access::target_device(*restored, 1));  // function call of the body
    EXPECT_EQ("NPU.0", restored->submodel_device(0));            // the runtime view is unchanged

    // another kind of device (runtime failover to CPU) is reported as it is
    EXPECT_EQ("CPU", Access::target_device(*make(true, {"CPU"}), 0));
    // not restored from a blob: unchanged, the execution device decides (baseline behaviour)
    EXPECT_EQ("NPU.0", Access::target_device(*make(false, {"NPU.0"}), 0));
    EXPECT_EQ(0u, Access::find_device_index_for_test({"NPU.4000", "NPU.5010"}, "NPU.0"));
}

// The index written to the blob. A device reported by the runtime is always "NPU.0" and must select the same entry as
// before (the first NPU one); only a recorded selector is matched exactly.
TEST(OffDeviceTest, ExportedDeviceIndexMatchesExactlyOnlyForRecordedSelectors) {
    using Access = ov::npuw::CompiledModelDescSerializationAccess;
    using DescAccess = ov::npuw::CompiledModelDescTestAccessor;

    auto index_of = [](std::vector<std::string> dev_list,
                       std::vector<std::string> exec_devices,
                       const std::string& compile_device,
                       bool from_blob) {
        auto compiled = Access::make_serialized_compiled_model();
        Access::set_dev_list(*compiled, std::move(dev_list));
        auto& body = Access::append_submodel(*compiled);
        DescAccess::compiled_model(body) = make_exec_devices_compiled_model(std::move(exec_devices));
        body.compile_device = compile_device;
        body.device_from_blob = from_blob;
        return Access::serialization_device_index(*compiled, 0);
    };

    EXPECT_EQ(0u, index_of({"NPU.5010", "NPU.0"}, {"NPU.0"}, "NPU.5010", false));  // compiled on a device
    EXPECT_EQ(1u, index_of({"NPU.5010", "NPU.0"}, {"NPU.0"}, "NPU.0", true));      // restored from a blob
    EXPECT_EQ(1u, index_of({"NPU.4000", "NPU.5010"}, {}, "NPU.5010", false));      // compiled off-device
    EXPECT_EQ(1u, index_of({"NPU.4000", "NPU.5010"}, {"NPU.0"}, "NPU.5010", true));
}

// NPU_PLATFORM set on the plugin counts as much as a per-call one for the offline-target warning
TEST(OffDeviceTest, CompilePlatformFallsBackToThePluginProperty) {
    using Access = ov::npuw::CompiledModelDescSerializationAccess;

    class PlatformPlugin final : public SerializationNullPlugin {
    public:
        ov::Any get_property(const std::string& name, const ov::AnyMap&) const override {
            OPENVINO_ASSERT(name == ov::intel_npu::platform.name(), "Unsupported property: ", name);
            return ov::Any(std::string("5010"));
        }
    };

    auto compiled = Access::make_serialized_compiled_model(std::make_shared<PlatformPlugin>());
    EXPECT_EQ("5010", Access::compile_platform(*compiled));
    Access::set_non_npuw_props(*compiled, {{ov::intel_npu::platform.name(), std::string("4000")}});
    EXPECT_EQ("4000", Access::compile_platform(*compiled));
    EXPECT_EQ("", Access::compile_platform(*Access::make_serialized_compiled_model()));  // plugin without a value
}

TEST(OffDeviceTest, UnlistedDeviceGivesReadableError) {
    using Access = ov::npuw::CompiledModelDescSerializationAccess;
    OV_EXPECT_THROW_HAS_SUBSTRING(Access::find_device_index_for_test({"CPU"}, "NPU.5010"),
                                  ov::Exception,
                                  "not listed in NPUW_DEVICES (CPU)");
    OV_EXPECT_THROW_HAS_SUBSTRING(Access::find_device_index_for_test({"NPU"}, ""), ov::Exception, "NPUW_DEVICES");
}

// An off-device NPU submodel must not make the model claim NPU global memory: the infer request caches that flag
// and would then ask the CPU plugin for an NPU remote context after a CPU failover.
TEST(OffDeviceTest, GlobalMemDeviceStaysHost) {
    using Access = ov::npuw::CompiledModelDescSerializationAccess;
    using DescAccess = ov::npuw::CompiledModelDescTestAccessor;

    auto compiled = Access::make_serialized_compiled_model();
    Access::set_dev_list(*compiled, {"NPU", "CPU"});
    auto& off_device = Access::append_submodel(*compiled);
    DescAccess::compiled_model(off_device) = make_exec_devices_compiled_model({});
    off_device.compile_device = "NPU";
    EXPECT_EQ("CPU", Access::global_mem_device(*compiled));
}

namespace {
// Off-device model with one body (index 0) and one folded call site (index 1). `body_banked` / `call_banked` say
// whether the subgraph references weights bank entries (closure_uid != -1) as opposed to having no banked weights.
struct OffDeviceFailoverModel {
    std::shared_ptr<ov::npuw::CompiledModel> model;
    ov::SoPtr<ov::ICompiledModel> cm;

    OffDeviceFailoverModel(bool body_banked, bool call_banked, bool off_device_weights = true) {
        using Access = ov::npuw::CompiledModelDescSerializationAccess;
        using DescAccess = ov::npuw::CompiledModelDescTestAccessor;
        model = Access::make_serialized_compiled_model();
        Access::set_dev_list(*model, {"NPU", "CPU"});
        cm = make_exec_devices_compiled_model({});
        auto& body = Access::append_submodel(*model);
        DescAccess::compiled_model(body) = cm;
        body.compile_device = "NPU";
        body.off_device_weights = off_device_weights;
        body.closure.unsafe_get().closure_uid = {body_banked ? int64_t{3} : int64_t{-1}};
        auto& call = Access::append_submodel(*model);  // appended last: `body` may dangle past this point
        call.replaced_by = 0;
        call.off_device_weights = off_device_weights;
        call.closure.unsafe_get().closure_uid = {call_banked ? int64_t{4} : int64_t{-1}};
    }
    void run_on(std::vector<std::string> devices) {
        static_cast<ExecDevicesCompiledModel*>(cm._ptr.get())->set_exec_devices(std::move(devices));
    }
    // What the export would tell the user (empty: nothing to report). The export itself is never blocked.
    std::string warning() const {
        return ov::npuw::CompiledModelDescSerializationAccess::offline_weights_failover_warning(*model);
    }
};
}  // namespace

// Weights banked off-device are written as the NPU bank. After a CPU failover the exported child would not match
// that key. As for a model compiled on a device that failed over, the export still goes ahead (the blob only cannot be
// imported), and the user is warned.
TEST(OffDeviceTest, FullWeightExportWarnsAfterFailover) {
    OffDeviceFailoverModel offline(true, true);
    EXPECT_TRUE(offline.warning().empty());  // still off-device
    offline.run_on({"CPU"});                 // NPU -> CPU
    const auto warning = offline.warning();
    EXPECT_NE(std::string::npos, warning.find("after a failover")) << warning;
    EXPECT_NE(std::string::npos, warning.find("cannot be imported")) << warning;

    // on-device models are not affected by this check (their export is never reported)
    OffDeviceFailoverModel on_device(true, true, false);
    on_device.run_on({"CPU"});
    EXPECT_TRUE(on_device.warning().empty());
}

// A subgraph with no bank references needs no bank on import, so a failover has nothing to report
TEST(OffDeviceTest, FailoverWithoutBankedWeightsHasNoWarning) {
    OffDeviceFailoverModel model(false, false);
    model.run_on({"CPU"});
    EXPECT_TRUE(model.warning().empty());
}

// Folded functions: every call site owns its closure, so the bank references are looked up per subgraph
TEST(OffDeviceTest, FailoverChecksBankReferencesOfCallSites) {
    OffDeviceFailoverModel call_only(false, true);
    call_only.run_on({"CPU"});
    EXPECT_NE(std::string::npos, call_only.warning().find("subgraph 1 ")) << call_only.warning();

    OffDeviceFailoverModel body_only(true, false);
    body_only.run_on({"CPU"});
    EXPECT_NE(std::string::npos, body_only.warning().find("subgraph 0 ")) << body_only.warning();
}

// The un-indexed NPU bank is resolved by any NPU.<n>, so moving to a real NPU keeps the blob importable
TEST(OffDeviceTest, FailoverToAnotherNpuHasNoWarning) {
    OffDeviceFailoverModel model(true, true);
    model.run_on({"NPU.0"});
    EXPECT_TRUE(model.warning().empty());
}

TEST(OffDeviceTest, WeightsBankDeviceIsOffDeviceKey) {
    using Access = ov::npuw::CompiledModelDescSerializationAccess;
    using DescAccess = ov::npuw::CompiledModelDescTestAccessor;

    auto compiled = Access::make_serialized_compiled_model();
    Access::set_dev_list(*compiled, {"NPU"});
    DescAccess::compiled_model(Access::append_submodel(*compiled)) = make_exec_devices_compiled_model({});
    EXPECT_EQ(ov::npuw::weights::kOffDeviceBank, Access::weights_bank_device(*compiled, 0));
    EXPECT_NE("CPU", Access::weights_bank_device(*compiled, 0));
}

// The off-device bank is written under the un-indexed "NPU" name: the format is unchanged and every reader
// resolves it for any "NPU.<n>". The in-memory key never reaches a blob.
TEST(OffDeviceTest, BankIsWrittenAsNpuAndResolvedOnDevice) {
    using namespace ov::npuw::s11n;
    auto first = make_weightless_constant<float>(ov::element::f32, ov::Shape{2}, {1.0f, 2.0f}, 0);
    auto second = make_weightless_constant<float>(ov::element::f32, ov::Shape{2}, {3.0f, 4.0f}, first->get_byte_size());

    ov::npuw::weights::Bank offline(nullptr, "", "offline");
    const auto uid0 = offline.registerLT(ov::npuw::weights::LazyTensor(first), ov::npuw::weights::kOffDeviceBank);
    const auto uid1 = offline.registerLT(ov::npuw::weights::LazyTensor(second), ov::npuw::weights::kOffDeviceBank);
    offline.evaluate_and_allocate();
    EXPECT_FALSE(offline.is_remote(uid0));

    const auto bytes = wire_bytes(offline);
    EXPECT_EQ(std::string::npos, bytes.find("OFF_DEVICE"));
    EXPECT_NE(std::string::npos, bytes.find("NPU"));

    ov::npuw::weights::Bank imported(make_host_tensor_core(), "", "imported");
    std::stringstream ss(bytes);
    read(ss, imported);
    // Restored under the NPU bank, so closures must be reported as remote (bound without a copy)
    EXPECT_TRUE(imported.is_remote(uid0));
    EXPECT_TRUE(imported.is_remote(uid1));
    for (const std::string dev : {"NPU", "NPU.0", "NPU.5010"}) {
        expect_tensors_equal(offline.get(uid0, ov::npuw::weights::kOffDeviceBank), imported.get(uid0, dev));
        expect_tensors_equal(offline.get(uid1, ov::npuw::weights::kOffDeviceBank), imported.get(uid1, dev));
    }
    // There is no rule for a CPU bank to serve a device lookup
    OV_EXPECT_THROW(imported.get(uid0, "CPU"), ov::Exception, testing::HasSubstr("has no storage"));
}

// NPUW_WEIGHTS_BANK_ALLOC overrides the bank of regular devices, but must not capture off-device weights
TEST(OffDeviceTest, AllocOverrideDoesNotCaptureOffDeviceWeights) {
    using namespace ov::npuw::s11n;
    auto w = make_weightless_constant<float>(ov::element::f32, ov::Shape{2}, {1.0f, 2.0f}, 0);

    ov::npuw::weights::Bank bank(nullptr, "CPU", "alloc-cpu");
    const auto off_uid = bank.registerLT(ov::npuw::weights::LazyTensor(w), ov::npuw::weights::kOffDeviceBank);
    bank.evaluate_and_allocate();

    const auto bytes = wire_bytes(bank);
    EXPECT_EQ(std::string::npos, bytes.find("OFF_DEVICE"));
    ov::npuw::weights::Bank imported(make_host_tensor_core(), "", "imported");
    std::stringstream ss(bytes);
    read(ss, imported);
    EXPECT_NO_THROW(imported.get(off_uid, "NPU.0"));  // written as NPU, not as CPU
}

// A bank restored from an on-device blob keeps resolving the exact device and the legacy un-indexed NPU key
TEST(OffDeviceTest, OnDeviceBankBehaviourIsUnchanged) {
    using namespace ov::npuw::s11n;
    auto w = make_weightless_constant<float>(ov::element::f32, ov::Shape{2}, {1.0f, 2.0f}, 0);
    {
        ov::npuw::weights::Bank cpu(nullptr, "", "cpu");
        const auto uid = cpu.registerLT(ov::npuw::weights::LazyTensor(w), "CPU");
        cpu.evaluate_and_allocate();
        EXPECT_NO_THROW(cpu.get(uid, "CPU"));
        std::stringstream ss(wire_bytes(cpu));
        ov::npuw::weights::Bank res(make_host_tensor_core(), "", "res");
        read(ss, res);
        EXPECT_NO_THROW(res.get(uid, "CPU"));
        OV_EXPECT_THROW(res.get(uid, "NPU.0"), ov::Exception, testing::HasSubstr("has no storage"));
    }
}

// Finalize with a submodel that has no execution device: weights stay in host memory without asking the core for a
// remote context (the null core here would crash otherwise), and the closure round-trips through the bank.
TEST(OffDeviceTest, FinalizeAndReconstructClosure) {
    using namespace ov::npuw::s11n;
    using Access = ov::npuw::CompiledModelDescSerializationAccess;
    using DescAccess = ov::npuw::CompiledModelDescTestAccessor;

    auto offline = Access::make_serialized_compiled_model();
    Access::set_dev_list(*offline, {"NPU"});
    auto& submodel = Access::append_submodel(*offline);
    submodel.replaced_by = 0;  // a function body refers to itself, as in production
    DescAccess::compiled_model(submodel) = make_exec_devices_compiled_model({});
    auto weights = std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{2}, std::vector<float>{1.f, 2.f});
    submodel.lazy_closure.emplace_back(weights);
    auto& closure = submodel.closure.get();
    closure.closure.resize(1);
    closure.is_remote.resize(1, true);
    closure.closure_uid.resize(1, -1);

    auto bank = std::make_shared<ov::npuw::weights::Bank>(nullptr, "", "off-device-bank");
    Access::set_weights_bank(*offline, bank);
    Access::run_finalize_and_wait(*offline);
    const auto uid = closure.closure_uid[0];
    ASSERT_NE(-1, uid);
    EXPECT_FALSE(closure.is_remote[0]);
    ASSERT_TRUE(closure.closure[0]);
    EXPECT_EQ(1.f, closure.closure[0].data<float>()[0]);
    EXPECT_EQ(2.f, closure.closure[0].data<float>()[1]);

    // On-device import: the bank comes from the blob, the submodel has a real execution device
    auto restored = std::make_shared<ov::npuw::weights::Bank>(make_host_tensor_core(), "", "restored");
    std::stringstream ss(wire_bytes(*bank));
    read(ss, *restored);
    auto online = Access::make_serialized_compiled_model();
    Access::set_dev_list(*online, {"NPU"});
    auto& on_sub = Access::append_submodel(*online);
    on_sub.replaced_by = 0;
    DescAccess::compiled_model(on_sub) = make_exec_devices_compiled_model({"NPU.0"});
    auto& on_closure = on_sub.closure.get();
    on_closure.closure.resize(1);
    on_closure.is_remote.resize(1, false);
    on_closure.closure_uid.assign(1, uid);
    Access::set_weights_bank(*online, restored);
    EXPECT_NO_THROW(Access::run_reconstruct_closure(*online));
    ASSERT_TRUE(on_closure.closure[0]);
    EXPECT_EQ(2.f, on_closure.closure[0].data<float>()[1]);
}

// The bank key is fixed before the asynchronous evaluation starts, so a failover meanwhile cannot make the lookup miss
TEST(OffDeviceTest, FailoverDuringFinalizeKeepsTheBankKey) {
    using Access = ov::npuw::CompiledModelDescSerializationAccess;
    using DescAccess = ov::npuw::CompiledModelDescTestAccessor;

    auto offline = Access::make_serialized_compiled_model();
    Access::set_dev_list(*offline, {"NPU", "CPU"});
    auto& submodel = Access::append_submodel(*offline);
    submodel.replaced_by = 0;
    DescAccess::compiled_model(submodel) = ov::SoPtr<ov::ICompiledModel>(
        std::make_shared<FailoverDuringFinalizeCompiledModel>(std::make_shared<SerializationNullPlugin>()));
    auto weights = std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{2}, std::vector<float>{1.f, 2.f});
    submodel.lazy_closure.emplace_back(weights);
    auto& closure = submodel.closure.get();
    closure.closure.resize(1);
    closure.is_remote.resize(1, true);
    closure.closure_uid.resize(1, -1);

    Access::set_weights_bank(*offline,
                             std::make_shared<ov::npuw::weights::Bank>(nullptr, "", "failover-during-finalize"));
    ASSERT_NO_THROW(Access::run_finalize_and_wait(*offline));
    ASSERT_TRUE(closure.closure[0]);
    EXPECT_EQ(2.f, closure.closure[0].data<float>()[1]);
}

// A CPU failover of an on-device submodel must be reflected by the runtime views (global memory device, bank key),
// exactly as at baseline, and an off-device NPU submodel must never make the model look NPU-resident: the infer
// request caches "global memory is NPU" once and would then ask the CPU plugin for an NPU remote context.
TEST(OffDeviceTest, RuntimeViewsFollowTheExecutionDeviceAcrossFailover) {
    using Access = ov::npuw::CompiledModelDescSerializationAccess;
    using DescAccess = ov::npuw::CompiledModelDescTestAccessor;

    auto compiled = Access::make_serialized_compiled_model();
    Access::set_dev_list(*compiled, {"NPU", "CPU"});
    auto& subm = Access::append_submodel(*compiled);
    subm.replaced_by = 0;
    auto on_device = make_exec_devices_compiled_model({"NPU.0"});
    DescAccess::compiled_model(subm) = on_device;
    subm.compile_device = "NPU";
    auto* failsafe_like = dynamic_cast<ExecDevicesCompiledModel*>(on_device._ptr.get());
    ASSERT_NE(nullptr, failsafe_like);

    EXPECT_EQ("NPU", Access::global_mem_device(*compiled));
    EXPECT_EQ("NPU.0", compiled->submodel_device(0));
    EXPECT_EQ("NPU.0", Access::target_device(*compiled, 0));

    failsafe_like->set_exec_devices({"CPU"});  // runtime failover to CPU
    EXPECT_EQ("CPU", Access::global_mem_device(*compiled));
    EXPECT_EQ("CPU", compiled->submodel_device(0));
    EXPECT_EQ("CPU", Access::target_device(*compiled, 0));  // the compile device never overrides a real device
    EXPECT_EQ("CPU", Access::weights_bank_device(*compiled, 0));

    // Off-device: every runtime view stays empty/host, only the export target is known
    failsafe_like->set_exec_devices({});
    EXPECT_EQ("CPU", Access::global_mem_device(*compiled));
    EXPECT_EQ("", compiled->submodel_device(0));
    EXPECT_EQ("NPU", Access::target_device(*compiled, 0));
    EXPECT_EQ(ov::npuw::weights::kOffDeviceBank, Access::weights_bank_device(*compiled, 0));
}

// Offline compile: "NPU.4000" with NPU_PLATFORM=5010 "compiles" (the platform is the target) but the blob would be
// recorded for NPU.4000. The warning is only a diagnostic and must be precise: no noise for indices, un-indexed
// names, a matching platform or a platform that is not a number.
TEST(OffDeviceTest, OfflineTargetWarningFlagsAnotherArchitecture) {
    using Access = ov::npuw::CompiledModelDescSerializationAccess;
    const auto warning = Access::offline_target_warning_for_test("NPU.4000", "5010");
    EXPECT_NE(std::string::npos, warning.find("NPU.4000"));
    EXPECT_NE(std::string::npos, warning.find("NPU_PLATFORM=5010"));
    EXPECT_NE(std::string::npos, warning.find("NPUW_SUBMODEL_DEVICE"));
    EXPECT_FALSE(Access::offline_target_warning_for_test("NPU.4000", "NPU5010").empty());  // platform spelled NPU5010
    EXPECT_FALSE(Access::offline_target_warning_for_test("NPU.3720", "NPU.5010").empty());
}

// A model with many subgraphs on the same mismatching device must warn once for that device, not once per subgraph
TEST(OffDeviceTest, OfflineTargetWarningIsReportedOncePerDevice) {
    using Access = ov::npuw::CompiledModelDescSerializationAccess;
    auto compiled = Access::make_serialized_compiled_model();
    EXPECT_TRUE(Access::first_offline_warning_for(*compiled, "NPU.4000"));
    EXPECT_FALSE(Access::first_offline_warning_for(*compiled, "NPU.4000"));
    EXPECT_TRUE(Access::first_offline_warning_for(*compiled, "NPU.3720"));
    EXPECT_FALSE(Access::first_offline_warning_for(*compiled, "NPU.3720"));
}

TEST(OffDeviceTest, OfflineTargetWarningIsSilentWhenNothingConflicts) {
    using Access = ov::npuw::CompiledModelDescSerializationAccess;
    EXPECT_TRUE(Access::offline_target_warning_for_test("NPU.5010", "5010").empty());     // same architecture
    EXPECT_TRUE(Access::offline_target_warning_for_test("NPU.5010", "NPU5010").empty());  // same, other spelling
    EXPECT_TRUE(Access::offline_target_warning_for_test("NPU", "5010").empty());          // un-indexed
    EXPECT_TRUE(Access::offline_target_warning_for_test("NPU.0", "5010").empty());        // device index
    EXPECT_TRUE(Access::offline_target_warning_for_test("NPU.99", "5010").empty());       // index-like id
    EXPECT_TRUE(Access::offline_target_warning_for_test("CPU", "5010").empty());          // not an NPU label
    EXPECT_TRUE(Access::offline_target_warning_for_test("NPU.4000", "").empty());         // no platform given
    EXPECT_TRUE(Access::offline_target_warning_for_test("NPU.4000", "AUTO_DETECT").empty());
    EXPECT_TRUE(Access::offline_target_warning_for_test("NPU.abcd", "5010").empty());  // not numeric
}

// An 'X' in an architecture id stands for any digit of a family (NPU.40XX); it never makes a device index comparable
TEST(OffDeviceTest, OfflineTargetWarningAcceptsFamilyWildcards) {
    using Access = ov::npuw::CompiledModelDescSerializationAccess;
    EXPECT_TRUE(Access::offline_target_warning_for_test("NPU.40XX", "4000").empty());
    EXPECT_TRUE(Access::offline_target_warning_for_test("NPU.40xx", "NPU4000").empty());
    EXPECT_TRUE(Access::offline_target_warning_for_test("NPU.XXXX", "5010").empty());
    EXPECT_FALSE(Access::offline_target_warning_for_test("NPU.40XX", "5010").empty());
    EXPECT_FALSE(Access::offline_target_warning_for_test("NPU.40xx", "NPU3720").empty());
    // ids of another length are not comparable to the platform
    EXPECT_TRUE(Access::offline_target_warning_for_test("NPU.40X", "4000").empty());
    EXPECT_TRUE(Access::offline_target_warning_for_test("NPU.50100", "5010").empty());
    // a wildcard-looking platform is never a pattern, and short ids stay device indices
    EXPECT_TRUE(Access::offline_target_warning_for_test("NPU.3720", "VPUX3720").empty());
    EXPECT_TRUE(Access::offline_target_warning_for_test("NPU.X", "5010").empty());
    EXPECT_TRUE(Access::offline_target_warning_for_test("NPU.1", "3720").empty());
}

// Every spelling of a platform that the plugin accepts reduces to the same architecture id (3720 also has VPU names)
TEST(OffDeviceTest, OfflineTargetWarningUnderstandsPlatformSpellings) {
    using Access = ov::npuw::CompiledModelDescSerializationAccess;
    for (const auto* platform : {"3720", "NPU3720", "VPU3720", "NPU.3720"}) {
        EXPECT_TRUE(Access::offline_target_warning_for_test("NPU.3720", platform).empty()) << platform;
        EXPECT_FALSE(Access::offline_target_warning_for_test("NPU.5010", platform).empty()) << platform;
    }
    EXPECT_FALSE(Access::offline_target_warning_for_test("NPU.3720", "5010").empty());
    EXPECT_FALSE(Access::offline_target_warning_for_test("NPU.3720", "NPU4000").empty());
}

// The warning never changes which device is recorded or exported
TEST(OffDeviceTest, OfflineTargetWarningDoesNotChangeTheTarget) {
    using Access = ov::npuw::CompiledModelDescSerializationAccess;
    using DescAccess = ov::npuw::CompiledModelDescTestAccessor;
    auto compiled = Access::make_serialized_compiled_model();
    Access::set_dev_list(*compiled, {"NPU.4000", "NPU.5010"});
    auto& subm = Access::append_submodel(*compiled);
    DescAccess::compiled_model(subm) = make_exec_devices_compiled_model({});
    subm.compile_device = "NPU.4000";
    EXPECT_FALSE(Access::offline_target_warning_for_test(subm.compile_device, "5010").empty());
    EXPECT_EQ("NPU.4000", Access::target_device(*compiled, 0));
}

// TODO: add tests on CompiledModel and LLMCompiledModel once tests have access to any model to test on
