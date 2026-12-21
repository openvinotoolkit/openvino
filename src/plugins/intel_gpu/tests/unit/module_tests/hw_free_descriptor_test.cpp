// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Unit tests for the HW-free compilation pieces that run without a device: the device descriptor
// text format and the compile-only engine built from it.

#include <gtest/gtest.h>

#include <sstream>

#include "common_test_utils/test_assertions.hpp"
#include "intel_gpu/runtime/engine_configuration.hpp"
#include "intel_gpu/runtime/execution_config.hpp"
#include "intel_gpu/runtime/memory.hpp"
#include "runtime/ocl/device_descriptor.hpp"
#include "runtime/ocl/offline_device.hpp"
#include "runtime/ocl/offline_engine.hpp"

using namespace cldnn;
using namespace cldnn::ocl;
using ::testing::HasSubstr;

namespace {

device_info make_info() {
    device_info info{};
    info.execution_units_count = 256;
    info.gpu_frequency = 2800;
    info.max_work_group_size = 1024;
    info.max_local_mem_size = 131072;
    info.max_global_mem_size = 32ull << 30;
    info.supports_fp16 = true;
    info.supports_immad = true;
    info.supports_usm = true;
    info.has_separate_cache = true;
    info.vendor_id = 0x8086;
    info.device_id = 0xe223;
    info.ip_version = 0x05004000;
    info.dev_name = "Intel(R) Graphics [0xe223]";
    info.driver_version = "26.22.38646.4";
    info.dev_type = device_type::discrete_gpu;
    info.arch = gpu_arch::xe2;
    info.gfx_ver = {20, 1, 0};
    info.pci_info = {0, 3, 0, 0};
    info.supported_simd_sizes = {16, 32};
    info.cacheline_size = 64;
    for (size_t i = 0; i < info.uuid.uuid.size(); i++)
        info.uuid.uuid[i] = static_cast<uint8_t>(i * 17);
    return info;
}

const std::vector<uint8_t> onednn_blob = {0x03, 0x00, 0xab, 0xff, 0x10};

std::string make_descriptor(const std::string& onednn_version = "1.2.3+abc") {
    return serialize_device_info(make_info(), {true, false}, onednn_version, onednn_blob);
}

// Replaces the value of `key`, or drops the line when `value` is empty.
std::string set_field(const std::string& desc, const std::string& key, const std::string& value) {
    std::istringstream is(desc);
    std::ostringstream os;
    std::string line;
    while (std::getline(is, line)) {
        if (line.rfind(key + "=", 0) == 0) {
            if (!value.empty())
                os << key << "=" << value << "\n";
        } else {
            os << line << "\n";
        }
    }
    return os.str();
}

std::shared_ptr<offline_device> make_device() {
    return std::make_shared<offline_device>(make_info(), device_probes{true, false});
}

}  // namespace

TEST(hw_free_descriptor, round_trip) {
    const auto desc = make_descriptor();
    const auto ref = make_info();
    const auto info = deserialize_device_info(desc);

    EXPECT_EQ(info.execution_units_count, ref.execution_units_count);
    EXPECT_EQ(info.gpu_frequency, ref.gpu_frequency);
    EXPECT_EQ(info.max_work_group_size, ref.max_work_group_size);
    EXPECT_EQ(info.max_local_mem_size, ref.max_local_mem_size);
    EXPECT_EQ(info.max_global_mem_size, ref.max_global_mem_size);
    EXPECT_EQ(info.supports_fp16, ref.supports_fp16);
    EXPECT_EQ(info.supports_immad, ref.supports_immad);
    EXPECT_EQ(info.supports_usm, ref.supports_usm);
    EXPECT_EQ(info.has_separate_cache, ref.has_separate_cache);
    EXPECT_EQ(info.vendor_id, ref.vendor_id);
    EXPECT_EQ(info.device_id, ref.device_id);
    EXPECT_EQ(info.ip_version, ref.ip_version);
    EXPECT_EQ(info.dev_name, ref.dev_name);
    EXPECT_EQ(info.driver_version, ref.driver_version);
    EXPECT_EQ(info.dev_type, ref.dev_type);
    EXPECT_EQ(info.arch, ref.arch);
    EXPECT_EQ(info.gfx_ver, ref.gfx_ver);
    EXPECT_EQ(info.pci_info, ref.pci_info);
    EXPECT_EQ(info.supported_simd_sizes, ref.supported_simd_sizes);
    EXPECT_EQ(info.cacheline_size, ref.cacheline_size);
    EXPECT_FALSE(info.sub_buffer_base_alignment.has_value());
    EXPECT_EQ(info.uuid.uuid, ref.uuid.uuid);

    const auto probes = deserialize_device_probes(desc);
    EXPECT_TRUE(probes.microkernels_supported);
    EXPECT_FALSE(probes.register_file_size_option_supported);

    EXPECT_EQ(deserialize_onednn_device_info(desc), onednn_blob);
    EXPECT_EQ(deserialize_onednn_version(desc), "1.2.3+abc");
    EXPECT_EQ(deserialize_runtime(desc), get_runtime_cache_tag());
}

TEST(hw_free_descriptor, crlf_line_endings) {
    std::string desc;
    for (char c : make_descriptor()) {
        if (c == '\n')
            desc += '\r';
        desc += c;
    }
    EXPECT_EQ(deserialize_device_info(desc).dev_name, make_info().dev_name);
}

TEST(hw_free_descriptor, wrong_version_throws) {
    OV_EXPECT_THROW(deserialize_device_info(set_field(make_descriptor(), "version", "1")),
                    ov::Exception,
                    HasSubstr("Unsupported device descriptor version"));
}

TEST(hw_free_descriptor, unknown_field_throws) {
    OV_EXPECT_THROW(deserialize_device_info(make_descriptor() + "new_field=1\n"),
                    ov::Exception,
                    HasSubstr("unknown field 'new_field'"));
}

TEST(hw_free_descriptor, missing_field_throws) {
    OV_EXPECT_THROW(deserialize_device_info(set_field(make_descriptor(), "gpu_frequency", "")),
                    ov::Exception,
                    HasSubstr("missing field 'gpu_frequency'"));
    OV_EXPECT_THROW(deserialize_device_probes(set_field(make_descriptor(), "microkernels_supported", "")),
                    ov::Exception,
                    HasSubstr("missing field 'microkernels_supported'"));
}

TEST(hw_free_descriptor, malformed_gfx_ver_throws) {
    OV_EXPECT_THROW(deserialize_device_info(set_field(make_descriptor(), "gfx_ver", "20,1")),
                    ov::Exception,
                    HasSubstr("malformed gfx_ver"));
}

TEST(hw_free_descriptor, empty_descriptor_throws) {
    OV_EXPECT_THROW(make_offline_device_info(""), ov::Exception, HasSubstr("requires a device descriptor"));
}

TEST(hw_free_descriptor, other_runtime_throws) {
    OV_EXPECT_THROW(make_offline_device_info(set_field(make_descriptor(), "rt", "OTHER")),
                    ov::Exception,
                    HasSubstr("exported by the 'OTHER' runtime"));
}

#ifdef ENABLE_ONEDNN_FOR_GPU
TEST(hw_free_descriptor, onednn_version_mismatch_throws) {
    OV_EXPECT_THROW(make_offline_onednn_device_info(make_descriptor("0.0.0+other")),
                    ov::Exception,
                    HasSubstr("carries a oneDNN device_info from '0.0.0+other'"));
}

TEST(hw_free_descriptor, onednn_device_info_of_this_build) {
    EXPECT_EQ(make_offline_onednn_device_info(make_descriptor(onednn_fingerprint())), onednn_blob);
}
#endif

TEST(hw_free_descriptor, ocloc_target) {
    EXPECT_EQ(offline_ocloc_target(make_info()), "20.1.0");
}

TEST(hw_free_engine, is_compile_only) {
    offline_engine engine(make_device());
    EXPECT_TRUE(engine.is_hw_free());
    EXPECT_EQ(engine.get_device_info().dev_name, make_info().dev_name);

    const layout l{ov::PartialShape{4}, data_types::f32, format::bfyx};
    auto mem = engine.allocate_memory(l, allocation_type::usm_device);
    OV_EXPECT_THROW(engine.create_subbuffer(*mem, l, 0), ov::Exception, HasSubstr("compile-only engine"));
    OV_EXPECT_THROW(engine.create_hostbuffer(static_cast<void*>(nullptr), size_t{16}, allocation_type::usm_host, l),
                    ov::Exception,
                    HasSubstr("compile-only engine"));
}

TEST(hw_free_engine, memory_is_host_backed) {
    offline_engine engine(make_device());
    auto stream = engine.create_stream(ExecutionConfig{});
    const layout l{ov::PartialShape{4}, data_types::f32, format::bfyx};
    auto mem = engine.allocate_memory(l, allocation_type::usm_device);
    EXPECT_EQ(mem->get_allocation_type(), allocation_type::usm_device);

    const std::vector<float> src = {1.f, 2.f, 3.f, 4.f};
    mem->copy_from(*stream, src.data(), 0, 0, mem->size(), true);
    std::vector<float> dst(4, 0.f);
    mem->copy_to(*stream, dst.data(), 0, 0, mem->size(), true);
    EXPECT_EQ(dst, src);

    // A reinterpreted buffer views the same host bytes.
    auto view = engine.reinterpret_buffer(*mem, {ov::PartialShape{2}, data_types::i64, format::bfyx});
    EXPECT_EQ(view->lock(*stream), mem->lock(*stream));
}
