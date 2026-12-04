// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <gtest/gtest.h>

#include <openvino/runtime/device_id_parser.hpp>
#include <optional>
#include <string>

#include "intel_npu/npu_private_properties.hpp"
#include "shared_test_classes/base/ov_behavior_test_utils.hpp"

using namespace ov::test::behavior;

namespace ov::test::utils {

enum class DriverType { PV, RELEASE, LATEST };

std::string driverTypeToString(DriverType type);

std::optional<DriverType> parseDriverType(const std::string& str);

/**
 * Reads configuration environment variables and CLI arguments
 */
class NpuTestEnvConfig {
public:
    // CLI argument: --driver_release={pv|release|latest}
    // Defaults to LATEST when not provided. Set in main.cpp before tests run
    mutable DriverType driver_release = DriverType::LATEST;

    std::string IE_NPU_TESTS_DEVICE_NAME;
    std::string IE_NPU_TESTS_DUMP_PATH;
    std::string IE_NPU_TESTS_LOG_LEVEL;
    std::string IE_NPU_TESTS_PLATFORM;
    std::string OV_NPU_TESTS_SKIP_CONFIG_FILE = "npu_skip_func_tests.xml";
    mutable std::string OV_NPU_TESTS_BLOBS_PATH;  // mutable because it may have a default value set in main.cpp

    bool IE_NPU_TESTS_RUN_COMPILER = true;
    bool IE_NPU_TESTS_RUN_EXPORT = false;
    bool IE_NPU_TESTS_RUN_IMPORT = false;
    bool IE_NPU_TESTS_RUN_INFER = true;
    bool IE_NPU_TESTS_EXPORT_INPUT = false;
    bool IE_NPU_TESTS_EXPORT_OUTPUT = false;
    bool IE_NPU_TESTS_EXPORT_REF = false;
    bool IE_NPU_TESTS_IMPORT_INPUT = false;
    bool IE_NPU_TESTS_IMPORT_REF = false;

    bool IE_NPU_TESTS_RAW_EXPORT = false;
    bool IE_NPU_TESTS_LONG_FILE_NAME = false;

public:
    static const NpuTestEnvConfig& getInstance();

private:
    explicit NpuTestEnvConfig();
};

std::string getTestsDeviceNameFromEnvironmentOr(const std::string& instead);
std::string getTestsPlatformFromEnvironmentOr(const std::string& instead);
// Returns "NPU.<platform>" from IE_NPU_TESTS_PLATFORM, or "NPU" (plugin auto-detection) when it is not set.
std::string getTestsDeviceFromPlatformEnvironment();

std::string getDeviceNameTestCase(const std::string& str);
std::string getDeviceName();
std::string getDeviceNameID(const std::string& str);
std::string getTestPlatform();

}  // namespace ov::test::utils

namespace InferRequestParamsAnyMapTestName {

std::string getTestCaseName(const testing::TestParamInfo<ov::test::behavior::InferRequestParams>& obj);

}  // namespace InferRequestParamsAnyMapTestName

namespace InferRequestParamsMapTestName {

typedef std::tuple<std::string,                        // Device name
                   std::map<std::string, std::string>  // Config
                   >
    InferRequestParams;
std::string getTestCaseName(const testing::TestParamInfo<InferRequestParams>& obj);

}  // namespace InferRequestParamsMapTestName
