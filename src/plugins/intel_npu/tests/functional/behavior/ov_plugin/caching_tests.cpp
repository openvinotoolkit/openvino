// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <behavior/ov_plugin/caching_tests.hpp>
#include <vector>

#include "common/utils.hpp"
#include "intel_npu/utils/zero/zero_init.hpp"
#include "openvino/core/log_util.hpp"
#include "openvino/runtime/intel_npu/properties.hpp"

namespace ov {
namespace test {
namespace behavior {

using OVCompileModelLoadFromFileTestBaseNPU = CompileModelLoadFromFileTestBase;

TEST_P(OVCompileModelLoadFromFileTestBaseNPU, BlobWithOVHeaderAligmentCanBeImported) {
    core->set_property(ov::cache_dir(m_cacheFolderName));

    if (!::intel_npu::ZeroContext::getInstance()->getZeroDriver()->getDefaultDevice()->isExternalMemoryStandardAllocationSupported()) {
        GTEST_SKIP() << "Standard allocation is not supported by the current configuration.";
    }

    std::stringstream custom_logger;
    ov::util::LogCallback custom_log_callback =
        [&](std::string_view s) {  // switch to query allocation info for import flag when possible
            custom_logger << s << std::endl;
        };
    ov::util::set_log_callback(custom_log_callback);
    struct ResetLogCallbackGuard {
        ~ResetLogCallbackGuard() {
            ov::util::reset_log_callback();
        }
    } reset_log_callback_guard;

    for (size_t i = 0; i < 2; ++i) {
        if (i != 0) {
            configuration.emplace(ov::log::level(ov::log::Level::DEBUG));
        }
        std::ignore = core->compile_model(m_modelName, targetDevice, configuration);
        configuration.erase(ov::log::level.name());
    }
    EXPECT_THAT(custom_logger.str(),
                ::testing::HasSubstr("getGraphDescriptor - set ZE_GRAPH_FLAG_INPUT_GRAPH_PERSISTENT"));
}

}  // namespace behavior
}  // namespace test
}  // namespace ov

using namespace ov::test::behavior;

namespace {

std::vector<ov::AnyMap> config = {{}};

INSTANTIATE_TEST_SUITE_P(smoke_BehaviorTests,
                         OVCompileModelLoadFromFileTestBaseNPU,
                         ::testing::Combine(::testing::Values(ov::test::utils::DEVICE_NPU),
                                            ::testing::ValuesIn(config)),
                         ov::test::utils::appendPlatformTypeTestName<OVCompileModelLoadFromFileTestBaseNPU>);

}  // namespace
