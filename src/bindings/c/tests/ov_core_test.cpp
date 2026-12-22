// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <cstdint>

#include "openvino/core/visibility.hpp"
#include "openvino/runtime/internal_properties.hpp"
#include "openvino/runtime/iplugin.hpp"
#include "openvino/util/shared_object.hpp"
#include "ov_test.hpp"
#include "test_model_repo.hpp"

namespace {

TEST(ov_version, api_version) {
    ov_version_t version;
    ov_get_openvino_version(&version);
    auto ver = ov::get_openvino_version();

    EXPECT_STREQ(version.buildNumber, ver.buildNumber);
    ov_version_free(&version);
}

TEST(ov_util, ov_get_error_info_check) {
    auto res = ov_get_error_info(ov_status_e::INVALID_C_PARAM);
    auto str = "invalid c input parameters";
    EXPECT_STREQ(res, str);
}

class ov_core_test : public ov_capi_test_base {
public:
    void SetUp() override {
        ov_capi_test_base::SetUp();
    }

    void TearDown() override {
        ov_capi_test_base::TearDown();
    }
};

class ov_core_test_gpu : public ov_capi_test_base {
public:
    void SetUp() override {
        core = nullptr;
        OV_EXPECT_OK(ov_core_create(&core));
        EXPECT_NE(nullptr, core);

        // Check gpu plugin and hardware available.
        bool gpu_device_available = false;
        char* info = nullptr;
        const char* key = ov_property_key_available_devices;
        if (ov_core_get_property(core, "GPU", key, &info) == ov_status_e::OK) {
            if (strlen(info) > 0) {
                gpu_device_available = true;
            }
        }
        ov_free(info);
        if (!gpu_device_available) {
            GTEST_SKIP();
        }
    }

    void TearDown() override {
        ov_core_free(core);
    }

    ov_core_t* core;
};

INSTANTIATE_TEST_SUITE_P(ov_core, ov_core_test, ::testing::Values("CPU"));

TEST_P(ov_core_test, ov_core_create_with_config) {
    std::string plugins_xml = TestDataHelpers::generate_test_xml_file();
    ov_core_t* core = nullptr;
    OV_EXPECT_OK(ov_core_create_with_config(plugins_xml.c_str(), &core));
    EXPECT_NE(nullptr, core);
    ov_core_free(core);
    TestDataHelpers::delete_test_xml_file();
}

TEST_P(ov_core_test, ov_core_create_with_no_config) {
    ov_core_t* core = nullptr;
    OV_EXPECT_OK(ov_core_create(&core));
    EXPECT_NE(nullptr, core);
    ov_core_free(core);
}

TEST_P(ov_core_test, ov_core_read_model) {
    ov_core_t* core = nullptr;
    OV_EXPECT_OK(ov_core_create(&core));
    EXPECT_NE(nullptr, core);

    ov_model_t* model = nullptr;
    OV_EXPECT_OK(ov_core_read_model(core, xml_file_name.c_str(), bin_file_name.c_str(), &model));
    EXPECT_NE(nullptr, model);

    ov_model_free(model);
    ov_core_free(core);
}

TEST_P(ov_core_test, ov_core_read_model_no_bin) {
    ov_core_t* core = nullptr;
    OV_EXPECT_OK(ov_core_create(&core));
    EXPECT_NE(nullptr, core);

    ov_model_t* model = nullptr;
    OV_EXPECT_OK(ov_core_read_model(core, xml_file_name.c_str(), nullptr, &model));
    EXPECT_NE(nullptr, model);

    ov_model_free(model);
    ov_core_free(core);
}

TEST_P(ov_core_test, ov_core_read_model_from_memory_buffer_with_size) {
    ov_core_t* core = nullptr;
    OV_EXPECT_OK(ov_core_create(&core));
    EXPECT_NE(nullptr, core);

    std::vector<uint8_t> weights_content(content_from_file(bin_file_name.c_str(), true));

    ov_tensor_t* tensor = nullptr;
    ov_shape_t shape;
    int64_t dims[2] = {1, (int64_t)weights_content.size()};
    ov_shape_create(2, dims, &shape);
    OV_EXPECT_OK(ov_tensor_create_from_host_ptr(ov_element_type_e::U8, shape, weights_content.data(), &tensor));
    EXPECT_NE(nullptr, tensor);

    std::vector<uint8_t> xml_content(content_from_file(xml_file_name.c_str(), false));
    ov_model_t* model = nullptr;
    OV_EXPECT_OK(ov_core_read_model_from_memory_buffer(core,
                                                       reinterpret_cast<const char*>(xml_content.data()),
                                                       xml_content.size(),
                                                       tensor,
                                                       &model));
    EXPECT_NE(nullptr, model);

    ov_shape_free(&shape);
    ov_tensor_free(tensor);
    ov_model_free(model);
    ov_core_free(core);
}

TEST_P(ov_core_test, ov_core_compile_model) {
    auto device_name = GetParam();
    ov_core_t* core = nullptr;
    OV_EXPECT_OK(ov_core_create(&core));
    EXPECT_NE(nullptr, core);

    ov_model_t* model = nullptr;
    OV_EXPECT_OK(ov_core_read_model(core, xml_file_name.c_str(), nullptr, &model));
    EXPECT_NE(nullptr, model);

    ov_compiled_model_t* compiled_model = nullptr;
    OV_EXPECT_OK(ov_core_compile_model(core, model, device_name.c_str(), 0, &compiled_model));
    EXPECT_NE(nullptr, compiled_model);

    ov_compiled_model_free(compiled_model);
    ov_model_free(model);
    ov_core_free(core);
}

TEST_P(ov_core_test, ov_core_add_extension) {
    ov_core_t* core = nullptr;
    OV_EXPECT_OK(ov_core_create(&core));
    EXPECT_NE(nullptr, core);

    OV_EXPECT_OK(ov_core_add_extension(core, extension_file_path.c_str()));
    ov_core_free(core);
}

TEST_P(ov_core_test, ov_core_compile_model_with_property) {
    auto device_name = GetParam();
    ov_core_t* core = nullptr;
    OV_EXPECT_OK(ov_core_create(&core));
    EXPECT_NE(nullptr, core);

    ov_model_t* model = nullptr;
    OV_EXPECT_OK(ov_core_read_model(core, xml_file_name.c_str(), nullptr, &model));
    EXPECT_NE(nullptr, model);

    ov_compiled_model_t* compiled_model = nullptr;
    const char* key = ov_property_key_num_streams;
    const char* num = "2";
    OV_EXPECT_OK(ov_core_compile_model(core, model, device_name.c_str(), 2, &compiled_model, key, num));
    EXPECT_NE(nullptr, compiled_model);

    char* property_value = nullptr;
    OV_EXPECT_OK(ov_compiled_model_get_property(compiled_model, key, &property_value));
    EXPECT_STREQ(property_value, "2");
    ov_free(property_value);

    ov_compiled_model_free(compiled_model);
    ov_model_free(model);
    ov_core_free(core);
}

TEST_P(ov_core_test, ov_core_compile_model_with_excution_mode) {
    std::string device_name = "AUTO";
    ov_core_t* core = nullptr;
    OV_EXPECT_OK(ov_core_create(&core));
    EXPECT_NE(nullptr, core);

    ov_model_t* model = nullptr;
    OV_EXPECT_OK(ov_core_read_model(core, xml_file_name.c_str(), nullptr, &model));
    EXPECT_NE(nullptr, model);

    ov_compiled_model_t* compiled_model = nullptr;
    const char* key = ov_property_key_hint_execution_mode;
    const char* value = "PERFORMANCE";
    OV_EXPECT_OK(ov_core_compile_model(core, model, device_name.c_str(), 2, &compiled_model, key, value));
    EXPECT_NE(nullptr, compiled_model);

    ov_compiled_model_free(compiled_model);
    ov_model_free(model);
    ov_core_free(core);
}

TEST_P(ov_core_test, ov_core_compile_model_with_property_invalid) {
    auto device_name = GetParam();
    ov_core_t* core = nullptr;
    OV_EXPECT_OK(ov_core_create(&core));
    EXPECT_NE(nullptr, core);

    ov_model_t* model = nullptr;
    OV_EXPECT_OK(ov_core_read_model(core, xml_file_name.c_str(), nullptr, &model));
    EXPECT_NE(nullptr, model);

    ov_compiled_model_t* compiled_model = nullptr;
    const char* key = ov_property_key_num_streams;
    const char* num = "11";
    OV_EXPECT_NOT_OK(ov_core_compile_model(core, model, device_name.c_str(), 1, &compiled_model, key, num));
    OV_EXPECT_NOT_OK(ov_core_compile_model(core, model, device_name.c_str(), 3, &compiled_model, key, num, "Test"));

    ov_compiled_model_free(compiled_model);
    ov_model_free(model);
    ov_core_free(core);
}

TEST_P(ov_core_test, ov_core_compile_model_from_file) {
    auto device_name = GetParam();
    ov_core_t* core = nullptr;
    OV_EXPECT_OK(ov_core_create(&core));
    EXPECT_NE(nullptr, core);

    ov_compiled_model_t* compiled_model = nullptr;
    OV_EXPECT_OK(ov_core_compile_model_from_file(core, xml_file_name.c_str(), device_name.c_str(), 0, &compiled_model));
    EXPECT_NE(nullptr, compiled_model);

    ov_compiled_model_free(compiled_model);
    ov_core_free(core);
}

TEST_P(ov_core_test, ov_core_set_property_enum) {
    auto device_name = GetParam();
    ov_core_t* core = nullptr;
    OV_EXPECT_OK(ov_core_create(&core));
    EXPECT_NE(nullptr, core);

    const char* key = ov_property_key_log_level;
    const char* mode = "WARNING";

    OV_EXPECT_OK(ov_core_set_property(core, device_name.c_str(), key, mode));
    ov_core_free(core);
}

TEST_P(ov_core_test, ov_core_set_property_invalid_number_property_arguments) {
    auto device_name = GetParam();
    ov_core_t* core = nullptr;
    OV_EXPECT_OK(ov_core_create(&core));
    EXPECT_NE(nullptr, core);

    const char* key_1 = ov_property_key_inference_num_threads;
    const char* value_1 = "12";
    const char* key_2 = ov_property_key_num_streams;
    const char* value_2 = "7";

    OV_EXPECT_OK(ov_core_set_property(core, device_name.c_str(), key_1, value_1, key_2, value_2));
    char* ret = nullptr;
    OV_EXPECT_OK(ov_core_get_property(core, device_name.c_str(), key_1, &ret));
    EXPECT_STREQ(value_1, ret);
    ov_free(ret);
    OV_EXPECT_OK(ov_core_get_property(core, device_name.c_str(), key_2, &ret));
    EXPECT_STRNE(value_2, ret);
    ov_free(ret);

    ov_core_free(core);
}

TEST_P(ov_core_test, ov_core_set_property_enum_invalid) {
    auto device_name = GetParam();
    ov_core_t* core = nullptr;
    OV_EXPECT_OK(ov_core_create(&core));
    EXPECT_NE(nullptr, core);

    const char* key = ov_property_key_hint_performance_mode;
    const char* mode = "LATENCY";
    OV_EXPECT_OK(ov_core_set_property(core, device_name.c_str(), key, mode));
    char* ret = nullptr;
    OV_EXPECT_OK(ov_core_get_property(core, device_name.c_str(), key, &ret));
    EXPECT_STREQ(mode, ret);
    ov_free(ret);

    const char* invalid_mode = "LATENCY_TEST";
    OV_EXPECT_NOT_OK(ov_core_set_property(core, device_name.c_str(), key, invalid_mode));
    ret = nullptr;
    OV_EXPECT_OK(ov_core_get_property(core, device_name.c_str(), key, &ret));
    EXPECT_STRNE(invalid_mode, ret);
    ov_free(ret);

    const char* key_pin = ov_property_key_hint_enable_cpu_pinning;
    const char* val_pin = "YES";
    OV_EXPECT_OK(ov_core_set_property(core, device_name.c_str(), key_pin, val_pin));
    ret = nullptr;
    OV_EXPECT_OK(ov_core_get_property(core, device_name.c_str(), key_pin, &ret));
    EXPECT_STREQ(val_pin, ret);
    ov_free(ret);

    const char* invalid_val = "INVALID_VAL";
    OV_EXPECT_NOT_OK(ov_core_set_property(core, device_name.c_str(), key_pin, invalid_val));
    ret = nullptr;
    OV_EXPECT_OK(ov_core_get_property(core, device_name.c_str(), key_pin, &ret));
    EXPECT_STRNE(invalid_val, ret);
    ov_free(ret);

    const char* key_type = ov_property_key_hint_scheduling_core_type;
    const char* val_type = "PCORE_ONLY";
    OV_EXPECT_OK(ov_core_set_property(core, device_name.c_str(), key_type, val_type));
    ret = nullptr;
    OV_EXPECT_OK(ov_core_get_property(core, device_name.c_str(), key_type, &ret));
    EXPECT_STREQ(val_type, ret);
    ov_free(ret);

    OV_EXPECT_NOT_OK(ov_core_set_property(core, device_name.c_str(), key_type, invalid_val));
    ret = nullptr;
    OV_EXPECT_OK(ov_core_get_property(core, device_name.c_str(), key_type, &ret));
    EXPECT_STRNE(invalid_val, ret);
    ov_free(ret);

    const char* key_ht = ov_property_key_hint_enable_hyper_threading;
    const char* val_ht = "YES";
    OV_EXPECT_OK(ov_core_set_property(core, device_name.c_str(), key_ht, val_ht));
    ret = nullptr;
    OV_EXPECT_OK(ov_core_get_property(core, device_name.c_str(), key_ht, &ret));
    EXPECT_STREQ(val_ht, ret);
    ov_free(ret);

    OV_EXPECT_NOT_OK(ov_core_set_property(core, device_name.c_str(), key_ht, invalid_val));
    ret = nullptr;
    OV_EXPECT_OK(ov_core_get_property(core, device_name.c_str(), key_ht, &ret));
    EXPECT_STRNE(invalid_val, ret);
    ov_free(ret);

    ov_core_free(core);
}

TEST_P(ov_core_test, ov_core_set_and_get_property_enum) {
    auto device_name = GetParam();
    ov_core_t* core = nullptr;
    OV_EXPECT_OK(ov_core_create(&core));
    EXPECT_NE(nullptr, core);

    std::map<const char*, const char*> properties = {{ov_property_key_hint_performance_mode, "LATENCY"},
                                                     {ov_property_key_hint_scheduling_core_type, "PCORE_ONLY"},
                                                     {ov_property_key_hint_enable_hyper_threading, "YES"},
                                                     {ov_property_key_enable_profiling, "YES"}};

    for (const auto& property : properties) {
        OV_EXPECT_OK(ov_core_set_property(core, device_name.c_str(), property.first, property.second));
        char* ret = nullptr;
        OV_EXPECT_OK(ov_core_get_property(core, device_name.c_str(), property.first, &ret));
        EXPECT_STREQ(property.second, ret);
        ov_free(ret);
    }

    ov_core_free(core);
}

TEST_F(ov_core_test, ov_core_set_and_get_property_no_device) {
    ov_core_t* core = nullptr;
    OV_EXPECT_OK(ov_core_create(&core));
    EXPECT_NE(nullptr, core);

    std::map<const char*, const char*> properties = {{ov_property_key_force_tbb_terminate, "YES"},
                                                     {ov_property_key_enable_mmap, "NO"}};

    for (const auto& property : properties) {
        OV_EXPECT_OK(ov_core_set_property(core, "", property.first, property.second));
        char* ret = nullptr;
        OV_EXPECT_OK(ov_core_get_property(core, "", property.first, &ret));
        EXPECT_STREQ(property.second, ret);
        ov_free(ret);
    }

    ov_core_free(core);
}

TEST_P(ov_core_test, ov_core_set_and_get_property_bool_invalid) {
    auto device_name = GetParam();
    ov_core_t* core = nullptr;
    char* ret = nullptr;
    OV_EXPECT_OK(ov_core_create(&core));
    EXPECT_NE(nullptr, core);

    const char* key = ov_property_key_enable_profiling;
    OV_EXPECT_OK(ov_core_get_property(core, device_name.c_str(), key, &ret));
    ov_free(ret);

    const char* enable = "TEST";
    OV_EXPECT_NOT_OK(ov_core_set_property(core, device_name.c_str(), key, enable));
    ov_core_free(core);
}

TEST_P(ov_core_test, ov_core_get_property) {
    auto device_name = GetParam();
    ov_core_t* core = nullptr;
    OV_EXPECT_OK(ov_core_create(&core));
    EXPECT_NE(nullptr, core);

    char* property_value;
    OV_EXPECT_OK(
        ov_core_get_property(core, device_name.c_str(), ov_property_key_supported_properties, &property_value));
    ov_free(property_value);
    ov_core_free(core);
}

TEST_P(ov_core_test, ov_core_set_and_get_property_execution_mode) {
    std::string device_name = "AUTO";
    ov_core_t* core = nullptr;
    OV_EXPECT_OK(ov_core_create(&core));
    EXPECT_NE(nullptr, core);

    const char* key = ov_property_key_hint_execution_mode;
    char* property_value = nullptr;
    OV_EXPECT_OK(ov_core_get_property(core, device_name.c_str(), key, &property_value));
    ov_free(property_value);

    const char* value1 = "ACCURACY";
    OV_EXPECT_OK(ov_core_set_property(core, device_name.c_str(), key, value1));
    OV_EXPECT_OK(ov_core_get_property(core, device_name.c_str(), key, &property_value));
    EXPECT_STREQ(value1, property_value);

    const char* value2 = "PERFORMANCE";
    OV_EXPECT_OK(ov_core_set_property(core, device_name.c_str(), key, value2));
    OV_EXPECT_OK(ov_core_get_property(core, device_name.c_str(), key, &property_value));
    EXPECT_STREQ(value2, property_value);

    ov_core_free(core);
}

TEST_P(ov_core_test, ov_core_set_get_property_str) {
    auto device_name = GetParam();
    ov_core_t* core = nullptr;
    OV_EXPECT_OK(ov_core_create(&core));
    EXPECT_NE(nullptr, core);

    const char* key = ov_property_key_cache_dir;
    const char cache_dir[] = "./cache_dir";

    OV_EXPECT_OK(ov_core_set_property(core, device_name.c_str(), key, cache_dir));

    char* property_value = nullptr;
    OV_EXPECT_OK(ov_core_get_property(core, device_name.c_str(), key, &property_value));
    EXPECT_STREQ(cache_dir, property_value);

    ov_free(property_value);
    ov_core_free(core);
}

TEST_P(ov_core_test, ov_core_set_get_property_int) {
    auto device_name = GetParam();
    ov_core_t* core = nullptr;
    OV_EXPECT_OK(ov_core_create(&core));
    EXPECT_NE(nullptr, core);

    const char* key = ov_property_key_inference_num_threads;
    const char* num = "8";
    OV_EXPECT_OK(ov_core_set_property(core, device_name.c_str(), key, num));

    char* property_value = nullptr;
    OV_EXPECT_OK(ov_core_get_property(core, device_name.c_str(), key, &property_value));
    EXPECT_STREQ(num, property_value);
    ov_free(property_value);

    ov_core_free(core);
}

TEST_P(ov_core_test, ov_core_set_property_int_invalid) {
    auto device_name = GetParam();
    ov_core_t* core = nullptr;
    OV_EXPECT_OK(ov_core_create(&core));
    EXPECT_NE(nullptr, core);

    const char* key = ov_property_key_inference_num_threads;
    OV_EXPECT_OK(ov_core_set_property(core, device_name.c_str(), key, "abc"));

    char* ret = nullptr;
    OV_EXPECT_NOT_OK(ov_core_get_property(core, device_name.c_str(), key, &ret));
    ov_free(ret);

    ov_core_free(core);
}

TEST_P(ov_core_test, ov_core_set_multiple_common_properties) {
    auto device_name = GetParam();
    ov_core_t* core = nullptr;
    OV_EXPECT_OK(ov_core_create(&core));
    EXPECT_NE(nullptr, core);

    // Test enum
    const char* key_1 = ov_property_key_hint_performance_mode;
    const char* value_1 = "THROUGHPUT";
    OV_EXPECT_OK(ov_core_set_property(core, device_name.c_str(), key_1, value_1));

    char* property_value_1 = nullptr;
    OV_EXPECT_OK(ov_core_get_property(core, device_name.c_str(), key_1, &property_value_1));
    EXPECT_STREQ(property_value_1, value_1);
    ov_free(property_value_1);

    // Test string
    const char* key_2 = ov_property_key_cache_dir;
    const char cache_dir[] = "./cache_dir";
    OV_EXPECT_OK(ov_core_set_property(core, device_name.c_str(), key_2, cache_dir));

    char* property_value_2 = nullptr;
    OV_EXPECT_OK(ov_core_get_property(core, device_name.c_str(), key_2, &property_value_2));
    EXPECT_STREQ(property_value_2, cache_dir);
    ov_free(property_value_2);

    // Test int32
    const char* key_3 = ov_property_key_hint_num_requests;
    const char* num = "8";
    OV_EXPECT_OK(ov_core_set_property(core, device_name.c_str(), key_3, num));

    char* property_value_3 = nullptr;
    OV_EXPECT_OK(ov_core_get_property(core, device_name.c_str(), key_3, &property_value_3));
    EXPECT_STREQ(property_value_3, num);
    ov_free(property_value_3);

    // Test bool
    const char* key_4 = ov_property_key_enable_profiling;
    const char* enable = "YES";
    OV_EXPECT_OK(ov_core_set_property(core, device_name.c_str(), key_4, enable));

    char* property_value_4 = nullptr;
    OV_EXPECT_OK(ov_core_get_property(core, device_name.c_str(), key_4, &property_value_4));
    EXPECT_STREQ(property_value_4, "YES");
    ov_free(property_value_4);
    ov_core_free(core);
}

TEST_P(ov_core_test, ov_core_get_available_devices) {
    ov_core_t* core = nullptr;
    OV_EXPECT_OK(ov_core_create(&core));
    EXPECT_NE(nullptr, core);

    ov_available_devices_t devices;
    OV_EXPECT_OK(ov_core_get_available_devices(core, &devices));

    ov_available_devices_free(&devices);
    ov_core_free(core);
}

TEST_P(ov_core_test, ov_compiled_model_export_model) {
    auto device_name = GetParam();
    ov_core_t* core = nullptr;
    OV_EXPECT_OK(ov_core_create(&core));
    EXPECT_NE(nullptr, core);

    char* optimization_capabilites = NULL;
    ov_core_get_property(core, device_name.c_str(), "OPTIMIZATION_CAPABILITIES", &optimization_capabilites);
    if (std::string(optimization_capabilites).find("EXPORT_IMPORT") == std::string::npos) {
        GTEST_SKIP() << "Skip this test, cause no EXPORT_IMPORT supported";
    }

    ov_compiled_model_t* compiled_model = nullptr;
    OV_EXPECT_OK(ov_core_compile_model_from_file(core, xml_file_name.c_str(), device_name.c_str(), 0, &compiled_model));
    EXPECT_NE(nullptr, compiled_model);

    std::string export_path = TestDataHelpers::get_exported_blob_file_name();
    OV_EXPECT_OK(ov_compiled_model_export_model(compiled_model, export_path.c_str()));

    ov_compiled_model_free(compiled_model);
    ov_core_free(core);
}

TEST_P(ov_core_test, ov_core_import_model) {
    auto device_name = GetParam();
    ov_core_t* core = nullptr;

    OV_EXPECT_OK(ov_core_create(&core));
    EXPECT_NE(nullptr, core);

    char* optimization_capabilites = NULL;
    ov_core_get_property(core, device_name.c_str(), "OPTIMIZATION_CAPABILITIES", &optimization_capabilites);
    if (std::string(optimization_capabilites).find("EXPORT_IMPORT") == std::string::npos) {
        GTEST_SKIP() << "Skip this test, cause no EXPORT_IMPORT supported";
    }

    ov_compiled_model_t* compiled_model = nullptr;
    OV_EXPECT_OK(ov_core_compile_model_from_file(core, xml_file_name.c_str(), device_name.c_str(), 0, &compiled_model));
    EXPECT_NE(nullptr, compiled_model);

    std::string export_path = TestDataHelpers::get_exported_blob_file_name();
    OV_EXPECT_OK(ov_compiled_model_export_model(compiled_model, export_path.c_str()));
    ov_compiled_model_free(compiled_model);

    std::vector<uint8_t> buffer(content_from_file(export_path.c_str(), true));
    ov_compiled_model_t* compiled_model_imported = nullptr;
    OV_EXPECT_OK(ov_core_import_model(core,
                                      reinterpret_cast<const char*>(buffer.data()),
                                      buffer.size(),
                                      device_name.c_str(),
                                      &compiled_model_imported));
    EXPECT_NE(nullptr, compiled_model_imported);
    ov_compiled_model_free(compiled_model_imported);
    ov_core_free(core);
}

static const char codec_key[] = {0x30, 0x60, 0x70, 0x02, 0x04, 0x08, 0x3F, 0x6F, 0x72, 0x74, 0x78, 0x7F};

static void codec_xor(const char* in, const size_t in_size, char* out, size_t* out_size) {
    if (!out || *out_size < in_size) {
        *out_size = in_size;
        return;
    }
    size_t key_size = sizeof(codec_key);
    for (size_t i = 0; i < in_size; i++) {
        out[i] = in[i] ^ codec_key[i % key_size];
    }
    *out_size = in_size;
}

TEST_P(ov_core_test, ov_core_import_model_with_encryption) {
    auto device_name = GetParam();
    ov_core_t* core = nullptr;

    OV_EXPECT_OK(ov_core_create(&core));
    EXPECT_NE(nullptr, core);

    char* optimization_capabilites = NULL;
    ov_core_get_property(core, device_name.c_str(), "OPTIMIZATION_CAPABILITIES", &optimization_capabilites);
    if (std::string(optimization_capabilites).find("EXPORT_IMPORT") == std::string::npos) {
        GTEST_SKIP() << "Skip this test, cause no EXPORT_IMPORT supported";
    }

    const char* key = ov_property_key_cache_encryption_callbacks;
    ov_encryption_callbacks encryption_callbacks{codec_xor, codec_xor};

    ov_compiled_model_t* compiled_model = nullptr;
    OV_EXPECT_OK(ov_core_compile_model_from_file(core,
                                                 xml_file_name.c_str(),
                                                 device_name.c_str(),
                                                 2,
                                                 &compiled_model,
                                                 key,
                                                 &encryption_callbacks));
    EXPECT_NE(nullptr, compiled_model);

    std::string export_path = TestDataHelpers::get_exported_blob_file_name();
    OV_EXPECT_OK(ov_compiled_model_export_model(compiled_model, export_path.c_str()));
    ov_compiled_model_free(compiled_model);

    std::vector<uint8_t> buffer(content_from_file(export_path.c_str(), true));
    ov_compiled_model_t* compiled_model_imported = nullptr;
    OV_EXPECT_OK(ov_core_import_model(core,
                                      reinterpret_cast<const char*>(buffer.data()),
                                      buffer.size(),
                                      device_name.c_str(),
                                      &compiled_model_imported));
    EXPECT_NE(nullptr, compiled_model_imported);
    ov_compiled_model_free(compiled_model_imported);
    ov_core_free(core);
}

// Demonstrates passing ov_encryption_callbacks via ov_property_t — the library dispatches
// by key, so the same _props function handles strings, callbacks, and GPU handles.
TEST_P(ov_core_test, ov_core_compile_model_from_file_props_with_encryption) {
    auto device_name = GetParam();
    ov_core_t* core = nullptr;

    OV_EXPECT_OK(ov_core_create(&core));
    EXPECT_NE(nullptr, core);

    char* optimization_capabilites = NULL;
    ov_core_get_property(core, device_name.c_str(), "OPTIMIZATION_CAPABILITIES", &optimization_capabilites);
    bool supports_export_import = std::string(optimization_capabilites).find("EXPORT_IMPORT") != std::string::npos;
    ov_free(optimization_capabilites);
    if (!supports_export_import) {
        GTEST_SKIP() << "Skip this test, cause no EXPORT_IMPORT supported";
    }

    ov_encryption_callbacks encryption_callbacks{codec_xor, codec_xor};
    ov_property_t props[] = {
        {ov_property_key_cache_encryption_callbacks, &encryption_callbacks},
    };
    ov_compiled_model_t* compiled_model = nullptr;
    OV_EXPECT_OK(ov_core_compile_model_from_file_props(core,
                                                       xml_file_name.c_str(),
                                                       device_name.c_str(),
                                                       1,
                                                       props,
                                                       &compiled_model));
    EXPECT_NE(nullptr, compiled_model);

    std::string export_path = TestDataHelpers::get_exported_blob_file_name();
    OV_EXPECT_OK(ov_compiled_model_export_model(compiled_model, export_path.c_str()));
    ov_compiled_model_free(compiled_model);

    std::vector<uint8_t> buffer(content_from_file(export_path.c_str(), true));
    ov_compiled_model_t* compiled_model_imported = nullptr;
    OV_EXPECT_OK(ov_core_import_model(core,
                                      reinterpret_cast<const char*>(buffer.data()),
                                      buffer.size(),
                                      device_name.c_str(),
                                      &compiled_model_imported));
    EXPECT_NE(nullptr, compiled_model_imported);
    ov_compiled_model_free(compiled_model_imported);
    ov_core_free(core);
}

// Demonstrates mixing string property and encryption callback in one ov_property_t array.
TEST_P(ov_core_test, ov_core_compile_model_props_with_encryption) {
    auto device_name = GetParam();
    ov_core_t* core = nullptr;
    ov_model_t* model = nullptr;

    OV_EXPECT_OK(ov_core_create(&core));
    EXPECT_NE(nullptr, core);

    char* optimization_capabilites = NULL;
    ov_core_get_property(core, device_name.c_str(), "OPTIMIZATION_CAPABILITIES", &optimization_capabilites);
    bool supports_export_import = std::string(optimization_capabilites).find("EXPORT_IMPORT") != std::string::npos;
    ov_free(optimization_capabilites);
    if (!supports_export_import) {
        GTEST_SKIP() << "Skip this test, cause no EXPORT_IMPORT supported";
    }

    OV_EXPECT_OK(ov_core_read_model(core, xml_file_name.c_str(), nullptr, &model));
    EXPECT_NE(nullptr, model);

    ov_encryption_callbacks encryption_callbacks{codec_xor, codec_xor};
    ov_property_t props[] = {
        {ov_property_key_cache_encryption_callbacks, &encryption_callbacks},
    };
    ov_compiled_model_t* compiled_model = nullptr;
    OV_EXPECT_OK(ov_core_compile_model_props(core, model, device_name.c_str(), 1, props, &compiled_model));
    EXPECT_NE(nullptr, compiled_model);
    ov_compiled_model_free(compiled_model);
    ov_model_free(model);
    ov_core_free(core);
}

// The value of ov_property_key_weights_handle_provider is converted by key, both in the variadic and _props API.
TEST_P(ov_core_test, ov_core_compile_model_rejects_weights_handle_provider_without_open) {
    auto device_name = GetParam();
    ov_core_t* core = nullptr;
    ov_model_t* model = nullptr;
    EXPECT_STREQ(ov_property_key_weights_handle_provider, "WEIGHTS_HANDLE_PROVIDER");

    OV_EXPECT_OK(ov_core_create(&core));
    EXPECT_NE(nullptr, core);
    OV_EXPECT_OK(ov_core_read_model(core, xml_file_name.c_str(), nullptr, &model));
    EXPECT_NE(nullptr, model);

    ov_file_handle_provider_t provider{nullptr, nullptr};
    ov_compiled_model_t* compiled_model = nullptr;
    ov_property_t props[] = {
        {ov_property_key_weights_handle_provider, &provider},
    };
    OV_EXPECT_NOT_OK(ov_core_compile_model_props(core, model, device_name.c_str(), 1, props, &compiled_model));
    const char* err_msg = ov_get_last_err_msg();
    ASSERT_NE(nullptr, err_msg);
    EXPECT_NE(std::string(err_msg).find("non-null open"), std::string::npos) << err_msg;
    ov_free(err_msg);

    OV_EXPECT_NOT_OK(ov_core_compile_model(core,
                                           model,
                                           device_name.c_str(),
                                           2,
                                           &compiled_model,
                                           ov_property_key_weights_handle_provider,
                                           &provider));
    err_msg = ov_get_last_err_msg();
    ASSERT_NE(nullptr, err_msg);
    EXPECT_NE(std::string(err_msg).find("non-null open"), std::string::npos) << err_msg;
    ov_free(err_msg);

    ov_model_free(model);
    ov_core_free(core);
}

#ifndef OPENVINO_STATIC_LIBRARY
// Records the weights handle providers the core hands over, so no device supporting the property is needed
class WeightsHandleProviderRecorder : public ov::IPlugin {
public:
    void set_property(const ov::AnyMap& properties) override {
        if (const auto it = properties.find(ov::weights_handle_provider.name()); it != properties.end()) {
            set_property_provider = it->second.as<ov::FileHandleProvider>();
        }
    }

    ov::Any get_property(const std::string& name, const ov::AnyMap&) const override {
        if (name == ov::supported_properties.name()) {
            return std::vector<ov::PropertyName>{{ov::weights_handle_provider.name(), ov::PropertyMutability::WO}};
        }
        if (name == ov::internal::supported_properties.name()) {
            return std::vector<ov::PropertyName>{};
        }
        OPENVINO_NOT_IMPLEMENTED;
    }

    std::shared_ptr<ov::ICompiledModel> compile_model(const std::shared_ptr<const ov::Model>&,
                                                      const ov::AnyMap& properties) const override {
        if (const auto it = properties.find(ov::weights_handle_provider.name()); it != properties.end()) {
            compile_model_provider = it->second.as<ov::FileHandleProvider>();
        }
        OPENVINO_NOT_IMPLEMENTED;
    }

    std::shared_ptr<ov::ICompiledModel> compile_model(const std::shared_ptr<const ov::Model>&,
                                                      const ov::AnyMap&,
                                                      const ov::SoPtr<ov::IRemoteContext>&) const override {
        OPENVINO_NOT_IMPLEMENTED;
    }

    ov::SoPtr<ov::IRemoteContext> create_context(const ov::AnyMap&) const override {
        OPENVINO_NOT_IMPLEMENTED;
    }

    ov::SoPtr<ov::IRemoteContext> get_default_context(const ov::AnyMap&) const override {
        OPENVINO_NOT_IMPLEMENTED;
    }

    std::shared_ptr<ov::ICompiledModel> import_model(std::istream&, const ov::AnyMap&) const override {
        OPENVINO_NOT_IMPLEMENTED;
    }

    std::shared_ptr<ov::ICompiledModel> import_model(std::istream&,
                                                     const ov::SoPtr<ov::IRemoteContext>&,
                                                     const ov::AnyMap&) const override {
        OPENVINO_NOT_IMPLEMENTED;
    }

    std::shared_ptr<ov::ICompiledModel> import_model(const ov::Tensor&, const ov::AnyMap&) const override {
        OPENVINO_NOT_IMPLEMENTED;
    }

    std::shared_ptr<ov::ICompiledModel> import_model(const ov::Tensor&,
                                                     const ov::SoPtr<ov::IRemoteContext>&,
                                                     const ov::AnyMap&) const override {
        OPENVINO_NOT_IMPLEMENTED;
    }

    ov::SupportedOpsMap query_model(const std::shared_ptr<const ov::Model>&, const ov::AnyMap&) const override {
        OPENVINO_NOT_IMPLEMENTED;
    }

    ov::FileHandleProvider set_property_provider;
    mutable ov::FileHandleProvider compile_model_provider;
};

// mock_engine keeps a raw pointer to the injected plugin, so it must be dropped whatever the test outcome
class InjectedMockPlugin {
public:
    explicit InjectedMockPlugin(ov::IPlugin& plugin)
        : m_so(ov::util::load_shared_object(ov::test::utils::get_mock_engine_path())) {
        ov::test::utils::make_std_function<void(ov::IPlugin*)>(m_so, "InjectPlugin")(&plugin);
    }
    InjectedMockPlugin(const InjectedMockPlugin&) = delete;
    InjectedMockPlugin& operator=(const InjectedMockPlugin&) = delete;
    ~InjectedMockPlugin() {
        ov::test::utils::make_std_function<void()>(m_so, "ClearTargets")();
    }

private:
    std::shared_ptr<void> m_so;
};

struct CFileHandleProviderState {
    int calls = 0;
    ov_file_handle_t handle{};
};

ov_file_handle_t fake_file_handle(int value) {
#    ifdef _WIN32
    return reinterpret_cast<ov_file_handle_t>(static_cast<std::intptr_t>(value));
#    else
    return value;
#    endif
}

ov_file_handle_t open_fake_file_handle(void* user_data) {
    auto* state = static_cast<CFileHandleProviderState*>(user_data);
    ++state->calls;
    return state->handle;
}

TEST_P(ov_core_test, ov_core_weights_handle_provider_reaches_plugin) {
    WeightsHandleProviderRecorder recorder;
    const InjectedMockPlugin injected(recorder);

    const std::string plugins_xml = TestDataHelpers::generate_test_xml_file();
    ov_core_t* core = nullptr;
    OV_EXPECT_OK(ov_core_create_with_config(plugins_xml.c_str(), &core));
    ASSERT_NE(nullptr, core);
    ov_model_t* model = nullptr;
    OV_EXPECT_OK(ov_core_read_model(core, xml_file_name.c_str(), nullptr, &model));

    CFileHandleProviderState set_property_state{0, fake_file_handle(41)};
    CFileHandleProviderState compile_state{0, fake_file_handle(42)};
    {
        // The structs go out of scope before the providers are called: the library must copy them
        ov_file_handle_provider_t set_property_provider{open_fake_file_handle, &set_property_state};
        OV_EXPECT_OK(
            ov_core_set_property(core, "CUSTOM", ov_property_key_weights_handle_provider, &set_property_provider));

        ov_file_handle_provider_t compile_provider{open_fake_file_handle, &compile_state};
        ov_property_t props[] = {{ov_property_key_weights_handle_provider, &compile_provider}};
        ov_compiled_model_t* compiled_model = nullptr;
        // The recorder rejects the compilation after it has recorded the provider
        OV_EXPECT_NOT_OK(ov_core_compile_model_props(core, model, "CUSTOM", 1, props, &compiled_model));
    }
    ov_model_free(model);
    ov_core_free(core);
    TestDataHelpers::delete_test_xml_file();

    ASSERT_TRUE(recorder.set_property_provider);
    EXPECT_EQ(recorder.set_property_provider(), fake_file_handle(41));
    EXPECT_EQ(set_property_state.calls, 1);
    ASSERT_TRUE(recorder.compile_model_provider);
    EXPECT_EQ(recorder.compile_model_provider(), fake_file_handle(42));
    EXPECT_EQ(compile_state.calls, 1);
}
#endif

TEST_P(ov_core_test, ov_core_get_versions_by_device_name) {
    auto device_name = GetParam();
    ov_core_t* core = nullptr;
    OV_EXPECT_OK(ov_core_create(&core));
    EXPECT_NE(nullptr, core);

    ov_core_version_list_t version_list;
    OV_EXPECT_OK(ov_core_get_versions_by_device_name(core, device_name.c_str(), &version_list));
    EXPECT_EQ(version_list.size, 1);

    ov_core_versions_free(&version_list);
    ov_core_free(core);
}

#ifdef OPENVINO_ENABLE_UNICODE_PATH_SUPPORT
const std::vector<std::wstring> test_unicode_postfix_vector = {L"unicode_Яㅎあ",
                                                               L"ひらがな日本語",
                                                               L"大家有天分",
                                                               L"עפצקרשתםןףץ",
                                                               L"ث خ ذ ض ظ غ",
                                                               L"그것이정당하다",
                                                               L"АБВГДЕЁЖЗИЙ",
                                                               L"СТУФХЦЧШЩЬЮЯ"};
TEST_P(ov_core_test, ov_core_create_with_config_unicode) {
    std::string plugins_xml = TestDataHelpers::generate_test_xml_file();
    ov_core_t* core = nullptr;

    for (std::size_t index = 0; index < test_unicode_postfix_vector.size(); index++) {
        std::wstring postfix = L"_" + test_unicode_postfix_vector[index];
        std::wstring plugins_xml_ws = add_unicode_postfix_to_path(plugins_xml.c_str(), postfix);
        ASSERT_EQ(true, copy_file(plugins_xml.c_str(), plugins_xml_ws));

        OV_EXPECT_OK(ov_core_create_with_config_unicode(plugins_xml_ws.c_str(), &core));
        EXPECT_NE(nullptr, core);
        remove_file_ws(plugins_xml_ws);
        ov_core_free(core);
    }
    TestDataHelpers::delete_test_xml_file();
}

TEST_P(ov_core_test, ov_core_read_model_unicode) {
    ov_core_t* core = nullptr;
    OV_EXPECT_OK(ov_core_create(&core));
    EXPECT_NE(nullptr, core);

    ov_model_t* model = nullptr;
    for (std::size_t index = 0; index < test_unicode_postfix_vector.size(); index++) {
        std::wstring postfix = L"_" + test_unicode_postfix_vector[index];
        std::wstring xml_ws = add_unicode_postfix_to_path(xml_file_name.c_str(), postfix);
        std::wstring bin_ws = add_unicode_postfix_to_path(bin_file_name.c_str(), postfix);

        ASSERT_EQ(true, copy_file(xml_file_name.c_str(), xml_ws));
        ASSERT_EQ(true, copy_file(bin_file_name.c_str(), bin_ws));

        OV_EXPECT_OK(ov_core_read_model_unicode(core, xml_ws.c_str(), bin_ws.c_str(), &model));
        EXPECT_NE(nullptr, model);
        remove_file_ws(xml_ws);
        remove_file_ws(bin_ws);

        ov_model_free(model);
    }

    ov_core_free(core);
}

TEST_P(ov_core_test, ov_core_compile_model_from_file_unicode) {
    auto device_name = GetParam();
    ov_core_t* core = nullptr;
    OV_EXPECT_OK(ov_core_create(&core));
    EXPECT_NE(nullptr, core);

    ov_compiled_model_t* compiled_model = nullptr;
    for (std::size_t index = 0; index < test_unicode_postfix_vector.size(); index++) {
        std::wstring postfix = L"_" + test_unicode_postfix_vector[index];
        std::wstring xml_ws = add_unicode_postfix_to_path(xml_file_name.c_str(), postfix);
        std::wstring bin_ws = add_unicode_postfix_to_path(bin_file_name.c_str(), postfix);
        ASSERT_EQ(true, copy_file(xml_file_name.c_str(), xml_ws));
        ASSERT_EQ(true, copy_file(bin_file_name.c_str(), bin_ws));

        OV_EXPECT_OK(
            ov_core_compile_model_from_file_unicode(core, xml_ws.c_str(), device_name.c_str(), 0, &compiled_model));
        EXPECT_NE(nullptr, compiled_model);
        remove_file_ws(xml_ws);
        remove_file_ws(bin_ws);
        ov_compiled_model_free(compiled_model);
    }

    ov_core_free(core);
}
#endif

INSTANTIATE_TEST_SUITE_P(ov_core_gpu, ov_core_test_gpu, ::testing::Values("GPU"));

TEST_P(ov_core_test_gpu, ov_core_set_get_property_gpu) {
    auto device_name = GetParam();
    ov_core_t* core = nullptr;
    OV_EXPECT_OK(ov_core_create(&core));
    EXPECT_NE(nullptr, core);

    const char* key_config = ov_property_key_intel_gpu_config_file;

    OV_EXPECT_OK(ov_core_set_property(core, device_name.c_str(), key_config, TEST_CUSTOM_OP_CONFIG_PATH));

    char* property_value_config = nullptr;
    OV_EXPECT_OK(ov_core_get_property(core, device_name.c_str(), key_config, &property_value_config));
    EXPECT_STREQ(TEST_CUSTOM_OP_CONFIG_PATH, property_value_config);

    ov_core_free(core);
}

using ov_util_test = ov_core_test;
INSTANTIATE_TEST_SUITE_P(ov_capi_test, ov_util_test, ::testing::Values("CPU"));

TEST_P(ov_util_test, ov_get_last_err_msg_check) {
    auto device_name = GetParam();
    ov_core_t* core = nullptr;
    OV_EXPECT_OK(ov_core_create(&core));
    EXPECT_NE(nullptr, core);

    const char* key = ov_property_key_inference_num_threads;
    OV_EXPECT_OK(ov_core_set_property(core, device_name.c_str(), key, "abc"));

    char* ret = nullptr;
    OV_EXPECT_NOT_OK(ov_core_get_property(core, device_name.c_str(), key, &ret));

    auto err_msg = ov_get_last_err_msg();
    EXPECT_NE(nullptr, err_msg);
    ov_free(err_msg);
    ov_free(ret);
    ov_core_free(core);
}

TEST_P(ov_util_test, ov_get_last_err_msg_check_empty_msg) {
    auto device_name = GetParam();
    ov_core_t* core = nullptr;
    OV_EXPECT_OK(ov_core_create(&core));
    EXPECT_NE(nullptr, core);

    auto err_msg = ov_get_last_err_msg();
    EXPECT_EQ(nullptr, err_msg);
    ov_core_free(core);
}

TEST_P(ov_core_test, ov_core_set_properties) {
    auto device_name = GetParam();
    ov_core_t* core = nullptr;
    OV_EXPECT_OK(ov_core_create(&core));
    EXPECT_NE(nullptr, core);

    const ov_property_t props[] = {{ov_property_key_log_level, "WARNING"}};
    OV_EXPECT_OK(ov_core_set_properties(core, device_name.c_str(), 1, props));
    ov_core_free(core);
}

TEST_P(ov_core_test, ov_core_set_properties_same_as_variadic) {
    auto device_name = GetParam();
    ov_core_t* core = nullptr;
    OV_EXPECT_OK(ov_core_create(&core));
    EXPECT_NE(nullptr, core);

    const char* key = ov_property_key_hint_performance_mode;
    const char* val = "LATENCY";

    const ov_property_t props[] = {{key, val}};
    OV_EXPECT_OK(ov_core_set_properties(core, device_name.c_str(), 1, props));

    char* result = nullptr;
    OV_EXPECT_OK(ov_core_get_property(core, device_name.c_str(), key, &result));
    EXPECT_STREQ(val, result);
    ov_free(result);
    ov_core_free(core);
}

TEST_P(ov_core_test, ov_core_set_properties_null_args) {
    ov_core_t* core = nullptr;
    OV_EXPECT_OK(ov_core_create(&core));
    EXPECT_NE(nullptr, core);

    OV_EXPECT_NOT_OK(ov_core_set_properties(nullptr, "CPU", 0, nullptr));
    OV_EXPECT_NOT_OK(ov_core_set_properties(core, "CPU", 1, nullptr));
    OV_EXPECT_NOT_OK(ov_core_set_properties(core, "CPU", 0, nullptr));
    ov_core_free(core);
}

TEST_P(ov_core_test, ov_core_compile_model_props) {
    auto device_name = GetParam();
    ov_core_t* core = nullptr;
    OV_EXPECT_OK(ov_core_create(&core));
    EXPECT_NE(nullptr, core);

    ov_model_t* model = nullptr;
    OV_EXPECT_OK(ov_core_read_model(core, xml_file_name.c_str(), bin_file_name.c_str(), &model));
    EXPECT_NE(nullptr, model);

    const char* key = ov_property_key_hint_performance_mode;
    const char* val = "LATENCY";
    const ov_property_t props[] = {{key, val}};

    ov_compiled_model_t* compiled_model = nullptr;
    OV_EXPECT_OK(ov_core_compile_model_props(core, model, device_name.c_str(), 1, props, &compiled_model));
    EXPECT_NE(nullptr, compiled_model);

    char* result = nullptr;
    OV_EXPECT_OK(ov_compiled_model_get_property(compiled_model, key, &result));
    EXPECT_STREQ(val, result);
    ov_free(result);

    ov_compiled_model_free(compiled_model);
    ov_model_free(model);
    ov_core_free(core);
}

TEST_P(ov_core_test, ov_core_compile_model_props_same_as_variadic) {
    auto device_name = GetParam();
    ov_core_t* core = nullptr;
    OV_EXPECT_OK(ov_core_create(&core));
    EXPECT_NE(nullptr, core);

    ov_model_t* model = nullptr;
    OV_EXPECT_OK(ov_core_read_model(core, xml_file_name.c_str(), bin_file_name.c_str(), &model));
    EXPECT_NE(nullptr, model);

    const char* key = ov_property_key_hint_performance_mode;
    const char* val = "LATENCY";

    // variadic path
    ov_compiled_model_t* cm_variadic = nullptr;
    OV_EXPECT_OK(ov_core_compile_model(core, model, device_name.c_str(), 2, &cm_variadic, key, val));
    char* res_variadic = nullptr;
    OV_EXPECT_OK(ov_compiled_model_get_property(cm_variadic, key, &res_variadic));

    // struct-array path
    const ov_property_t props[] = {{key, val}};
    ov_compiled_model_t* cm_array = nullptr;
    OV_EXPECT_OK(ov_core_compile_model_props(core, model, device_name.c_str(), 1, props, &cm_array));
    char* res_array = nullptr;
    OV_EXPECT_OK(ov_compiled_model_get_property(cm_array, key, &res_array));

    EXPECT_STREQ(res_variadic, res_array);

    ov_free(res_variadic);
    ov_free(res_array);
    ov_compiled_model_free(cm_variadic);
    ov_compiled_model_free(cm_array);
    ov_model_free(model);
    ov_core_free(core);
}

TEST_P(ov_core_test, ov_core_compile_model_from_file_props) {
    auto device_name = GetParam();
    ov_core_t* core = nullptr;
    OV_EXPECT_OK(ov_core_create(&core));
    EXPECT_NE(nullptr, core);

    const char* key = ov_property_key_hint_performance_mode;
    const char* val = "THROUGHPUT";
    const ov_property_t props[] = {{key, val}};

    ov_compiled_model_t* compiled_model = nullptr;
    OV_EXPECT_OK(ov_core_compile_model_from_file_props(core,
                                                       xml_file_name.c_str(),
                                                       device_name.c_str(),
                                                       1,
                                                       props,
                                                       &compiled_model));
    EXPECT_NE(nullptr, compiled_model);

    char* result = nullptr;
    OV_EXPECT_OK(ov_compiled_model_get_property(compiled_model, key, &result));
    EXPECT_STREQ(val, result);
    ov_free(result);

    ov_compiled_model_free(compiled_model);
    ov_core_free(core);
}

}  // namespace
