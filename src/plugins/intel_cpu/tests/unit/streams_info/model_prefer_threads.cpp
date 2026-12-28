// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <memory>

#include "common_test_utils/test_common.hpp"
#include "cpu_streams_calculation.hpp"
#include "openvino/opsets/opset8.hpp"
#include "openvino/runtime/performance_heuristics.hpp"
#include "openvino/runtime/threading/cpu_streams_info.hpp"

#if defined(OPENVINO_ARCH_X86) || defined(OPENVINO_ARCH_X86_64)
#    include <oneapi/dnnl/dnnl.hpp>
#endif

using namespace testing;
using namespace ov;
using namespace ov::intel_cpu;

#if defined(OPENVINO_ARCH_ARM) && defined(__linux__)
using ov::intel_cpu::configure_arm_linux_threads;
#endif
#if (defined(OPENVINO_ARCH_ARM) || defined(OPENVINO_ARCH_ARM64)) && defined(__APPLE__)
using ov::intel_cpu::configure_apple_threads;
#endif
#if defined(OPENVINO_ARCH_X86) || defined(OPENVINO_ARCH_X86_64) || defined(OPENVINO_ARCH_RISCV64)
using ov::intel_cpu::configure_x86_hybrid_threads;
using ov::intel_cpu::configure_x86_non_hybrid_threads;
using ov::intel_cpu::configure_x86_throughput_threads;
#endif

namespace {

class MemBandwidthPressureBuilder {
public:
    MemBandwidthPressureBuilder& total_nodes(int value) {
        _tolerance.total_nodes = value;
        return *this;
    }

    MemBandwidthPressureBuilder& total_convs(int value) {
        _tolerance.total_convs = value;
        return *this;
    }

    MemBandwidthPressureBuilder& total_gemms(int value) {
        _tolerance.total_gemms = value;
        return *this;
    }

    MemBandwidthPressureBuilder& total_light_gemms(int value) {
        _tolerance.total_light_gemms = value;
        return *this;
    }

    MemBandwidthPressureBuilder& total_light_convs(int value) {
        _tolerance.total_light_convs = value;
        return *this;
    }

    MemBandwidthPressureBuilder& total_heavy_convs(int value) {
        _tolerance.total_heavy_convs = value;
        return *this;
    }

    MemBandwidthPressureBuilder& ratio_compute_convs(float value) {
        _tolerance.ratio_compute_convs = value;
        return *this;
    }

    MemBandwidthPressureBuilder& ratio_mem_limited_convs(float value) {
        _tolerance.ratio_mem_limited_convs = value;
        return *this;
    }

    MemBandwidthPressureBuilder& ratio_mem_limited_gemms(float value) {
        _tolerance.ratio_mem_limited_gemms = value;
        return *this;
    }

    MemBandwidthPressureBuilder& ratio_mem_limited_adds(float value) {
        _tolerance.ratio_mem_limited_adds = value;
        return *this;
    }

    MemBandwidthPressureBuilder& max_mem_tolerance(float value) {
        _tolerance.max_mem_tolerance = value;
        return *this;
    }

    ov::MemBandwidthPressure build() const {
        return _tolerance;
    }

private:
    ov::MemBandwidthPressure _tolerance;
};

static std::shared_ptr<ov::Model> make_dummy_model(bool with_fakequantize = false) {
    using namespace ov::opset8;
    auto input = std::make_shared<Parameter>(ov::element::f32, ov::Shape{1, 3, 16, 16});
    std::shared_ptr<ov::Node> data = input;
    if (with_fakequantize) {
        auto fq = std::make_shared<FakeQuantize>(
            data,
            std::make_shared<Constant>(ov::element::f32, ov::Shape{1}, std::vector<float>{0}),
            std::make_shared<Constant>(ov::element::f32, ov::Shape{1}, std::vector<float>{1}),
            std::make_shared<Constant>(ov::element::f32, ov::Shape{1}, std::vector<float>{0}),
            std::make_shared<Constant>(ov::element::f32, ov::Shape{1}, std::vector<float>{1}),
            256);
        data = fq;
    }
    auto weights =
        std::make_shared<Constant>(ov::element::f32, ov::Shape{8, 3, 3, 3}, std::vector<float>(8 * 3 * 3 * 3, 1.0f));
    auto conv = std::make_shared<Convolution>(data,
                                              weights,
                                              ov::Strides{1, 1},
                                              ov::CoordinateDiff{0, 0},
                                              ov::CoordinateDiff{0, 0},
                                              ov::Strides{1, 1});
    auto result = std::make_shared<Result>(conv);
    return std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{input});
}

class ModelPreferThreadsIntegrationTest : public ov::test::TestsCommon {};

TEST_F(ModelPreferThreadsIntegrationTest, int8_model_use_all_cores) {
    std::vector<std::vector<int>> proc_type_table = {{10, 2, 8, 0, 0, 0, 0}};
    auto model = make_dummy_model(true);
    Config config;
    config.modelType = Config::ModelType::CNN;
    config.modelPreferThreads = -1;
    int num_streams = 1;
    int num_sockets = proc_type_table.size() == 1 ? 1 : proc_type_table.size() - 1;
    float isaSpecificThreshold = 2.0f;
    int result =
        get_model_prefer_threads(num_streams, proc_type_table, model, config, num_sockets, isaSpecificThreshold);
    EXPECT_GE(config.modelPreferThreadsLatency, 10);
    EXPECT_EQ(result, config.modelPreferThreadsLatency);
}

TEST_F(ModelPreferThreadsIntegrationTest, llm_model_ecores_ratio) {
    std::vector<std::vector<int>> proc_type_table = {{14, 4, 10, 0, 0, 0, 0}};
    auto model = make_dummy_model();
    Config config;
    config.modelType = Config::ModelType::LLM;
    config.modelPreferThreads = -1;
    int num_streams = 1;
    int num_sockets = proc_type_table.size() == 1 ? 1 : proc_type_table.size() - 1;
    float isaSpecificThreshold = 2.0f;
    int result =
        get_model_prefer_threads(num_streams, proc_type_table, model, config, num_sockets, isaSpecificThreshold);
    EXPECT_GE(config.modelPreferThreadsLatency, 14);
    EXPECT_EQ(result, config.modelPreferThreadsLatency);
}

TEST_F(ModelPreferThreadsIntegrationTest, zero_cores_edge_case) {
    std::vector<std::vector<int>> proc_type_table = {{0, 0, 0, 0, 0, 0, 0}};
    auto model = make_dummy_model();
    Config config;
    config.modelType = Config::ModelType::CNN;
    config.modelPreferThreads = -1;
    int num_streams = 1;
    int num_sockets = proc_type_table.size() == 1 ? 1 : proc_type_table.size() - 1;
    float isaSpecificThreshold = 2.0f;
    int result =
        get_model_prefer_threads(num_streams, proc_type_table, model, config, num_sockets, isaSpecificThreshold);
    EXPECT_EQ(config.modelPreferThreadsLatency, 0);
    EXPECT_EQ(result, 0);
}

TEST_F(ModelPreferThreadsIntegrationTest, unknown_memtolerance_edge_case) {
    std::vector<std::vector<int>> proc_type_table = {{8, 8, 0, 0, 0, 0, 0}};
    auto model = make_dummy_model();
    Config config;
    config.modelType = Config::ModelType::CNN;
    config.modelPreferThreads = -1;
    int num_streams = 0;
    int num_sockets = proc_type_table.size() == 1 ? 1 : proc_type_table.size() - 1;
    float isaSpecificThreshold = 2.0f;
    int result =
        get_model_prefer_threads(num_streams, proc_type_table, model, config, num_sockets, isaSpecificThreshold);
    EXPECT_GE(config.modelPreferThreadsThroughput, 1);
    EXPECT_EQ(result, config.modelPreferThreadsThroughput);
}

#if defined(OPENVINO_ARCH_ARM64) && defined(__linux__)
TEST_F(ModelPreferThreadsIntegrationTest, arm64_linux_default_threads) {
    std::vector<std::vector<int>> proc_type_table = {{8, 8, 0, 0, 0, 0, 0}};
    auto model = make_dummy_model();
    Config config;
    config.modelType = Config::ModelType::CNN;
    config.modelPreferThreads = -1;
    int num_streams = 1;
    int result = get_model_prefer_threads(num_streams, proc_type_table, model, config, 1, 1.0f);
    EXPECT_EQ(config.modelPreferThreadsLatency, 8);
    EXPECT_EQ(result, config.modelPreferThreadsLatency);
}
#endif

#if defined(OPENVINO_ARCH_ARM64) && defined(_WIN32)
TEST_F(ModelPreferThreadsIntegrationTest, arm64_win_default_threads) {
    std::vector<std::vector<int>> proc_type_table = {{8, 8, 0, 0, 0, 0, 0}};
    auto model = make_dummy_model();
    Config config;
    config.modelType = Config::ModelType::CNN;
    config.modelPreferThreads = -1;
    int num_streams = 1;
    int result = get_model_prefer_threads(num_streams, proc_type_table, model, config, 1, 1.0f);
    EXPECT_EQ(config.modelPreferThreadsLatency, 8);
    EXPECT_EQ(result, config.modelPreferThreadsLatency);
}
#endif

TEST_F(ModelPreferThreadsIntegrationTest, num_streams_vs_sockets_boundary) {
    std::vector<std::vector<int>> proc_type_table = {{8, 8, 0, 0, 0, 0, 0}};
    auto model = make_dummy_model();
    Config config;
    config.modelType = Config::ModelType::CNN;
    config.modelPreferThreads = -1;
    // num_streams <= num_sockets -> latency path
    int num_sockets = proc_type_table.size() == 1 ? 1 : proc_type_table.size() - 1;
    float isaSpecificThreshold = 2.0f;
    int result = get_model_prefer_threads(1, proc_type_table, model, config, num_sockets, isaSpecificThreshold);
    EXPECT_EQ(result, config.modelPreferThreadsLatency);

    // num_streams > num_sockets -> throughput path
    result = get_model_prefer_threads(2, proc_type_table, model, config, num_sockets, isaSpecificThreshold);
    EXPECT_EQ(result, config.modelPreferThreadsThroughput);

    // num_streams == 0 -> throughput path regardless of num_sockets
    result = get_model_prefer_threads(0, proc_type_table, model, config, num_sockets, isaSpecificThreshold);
    EXPECT_EQ(result, config.modelPreferThreadsThroughput);
}

TEST_F(ModelPreferThreadsIntegrationTest, isaspecificthreshold_default_and_custom_coverage) {
    std::vector<std::vector<int>> proc_type_table = {{8, 8, 0, 0, 0, 0, 0}};
    auto model = make_dummy_model();

    Config default_isa_config;
    default_isa_config.modelType = Config::ModelType::CNN;
    default_isa_config.modelPreferThreads = -1;
    int result_default = get_model_prefer_threads(0, proc_type_table, model, default_isa_config, 1, -1.0f);
    EXPECT_EQ(result_default, default_isa_config.modelPreferThreadsThroughput);

    Config custom_isa_config_low;
    custom_isa_config_low.modelType = Config::ModelType::CNN;
    custom_isa_config_low.modelPreferThreads = -1;
    int result_isa_low = get_model_prefer_threads(0, proc_type_table, model, custom_isa_config_low, 1, 1.0f);
    EXPECT_EQ(result_isa_low, custom_isa_config_low.modelPreferThreadsThroughput);

    Config custom_isa_config_high;
    custom_isa_config_high.modelType = Config::ModelType::CNN;
    custom_isa_config_high.modelPreferThreads = -1;
    int result_isa_high = get_model_prefer_threads(0, proc_type_table, model, custom_isa_config_high, 1, 2.0f);
    EXPECT_EQ(result_isa_high, custom_isa_config_high.modelPreferThreadsThroughput);

    // Higher ISA threshold factor should not increase preferred throughput threads.
    EXPECT_LE(custom_isa_config_high.modelPreferThreadsThroughput, custom_isa_config_low.modelPreferThreadsThroughput);
}

TEST_F(ModelPreferThreadsIntegrationTest, num_sockets_default_and_custom_coverage) {
    std::vector<std::vector<int>> proc_type_table = {{8, 8, 0, 0, 0, 0, 0}};
    auto model = make_dummy_model();

    Config default_socket_config;
    default_socket_config.modelType = Config::ModelType::CNN;
    default_socket_config.modelPreferThreads = -1;
    int num_sockets = proc_type_table.size() == 1 ? 1 : proc_type_table.size() - 1;
    float isaSpecificThreshold = 2.0f;
    int result_default_socket =
        get_model_prefer_threads(1, proc_type_table, model, default_socket_config, num_sockets, isaSpecificThreshold);
    EXPECT_EQ(result_default_socket, default_socket_config.modelPreferThreadsLatency);

    Config custom_socket_config;
    custom_socket_config.modelType = Config::ModelType::CNN;
    custom_socket_config.modelPreferThreads = -1;
    int result_custom_socket =
        get_model_prefer_threads(2, proc_type_table, model, custom_socket_config, num_sockets, isaSpecificThreshold);
    EXPECT_EQ(result_custom_socket, custom_socket_config.modelPreferThreadsThroughput);
}

#if defined(OPENVINO_ARCH_X86) || defined(OPENVINO_ARCH_X86_64)

TEST_F(ModelPreferThreadsIntegrationTest, direct_x86_non_hybrid_zero_main) {
    Config config;
    std::vector<std::vector<int>> proc_type_table = {{4, 0, 4, 0, 0, 0, 0}};
    configure_x86_non_hybrid_threads(config, proc_type_table);
    EXPECT_EQ(config.modelPreferThreadsLatency, 4);
}

TEST_F(ModelPreferThreadsIntegrationTest, direct_x86_hybrid_llm_main_only) {
    Config config;
    std::vector<std::vector<int>> proc_type_table = {{13, 4, 8, 1, 0, 0, 0}};
    ov::MemBandwidthPressure tolerance;
    configure_x86_hybrid_threads(config, proc_type_table, tolerance, false, true);
    EXPECT_EQ(config.modelPreferThreadsLatency, 4);
}

TEST_F(ModelPreferThreadsIntegrationTest, direct_x86_hybrid_fallback_use_all) {
    Config config;
    config.threads = 0;
    std::vector<std::vector<int>> proc_type_table = {{12, 4, 8, 0, 0, 0, 0}};
    ov::MemBandwidthPressure tolerance;
    configure_x86_hybrid_threads(config, proc_type_table, tolerance, false, false);
    EXPECT_EQ(config.modelPreferThreadsLatency, 12);
}

TEST_F(ModelPreferThreadsIntegrationTest, direct_x86_hybrid_high_lp_share_relaxes_all_core_auto_case) {
    Config config;
    std::vector<std::vector<int>> proc_type_table = {{16, 4, 8, 4, 0, 0, 0}};
    const auto tolerance = MemBandwidthPressureBuilder{}
                               .total_gemms(0)
                               .total_convs(20)
                               .ratio_compute_convs(0.29f)
                               .ratio_mem_limited_convs(0.15f)
                               .ratio_mem_limited_gemms(0.0f)
                               .ratio_mem_limited_adds(0.4f)
                               .max_mem_tolerance(0.2f)
                               .build();

    configure_x86_hybrid_threads(config, proc_type_table, tolerance, false, false);

    EXPECT_EQ(config.modelPreferThreadsLatency, 16);
    EXPECT_EQ(config.tbbPartitioner, TbbPartitioner::AUTO);
}

TEST_F(ModelPreferThreadsIntegrationTest, direct_x86_hybrid_low_lp_share_keeps_main_and_efficient_auto_case) {
    Config config;
    std::vector<std::vector<int>> proc_type_table = {{28, 8, 16, 4, 0, 0, 0}};
    const auto tolerance = MemBandwidthPressureBuilder{}
                               .total_gemms(0)
                               .total_convs(20)
                               .ratio_compute_convs(0.29f)
                               .ratio_mem_limited_convs(0.15f)
                               .ratio_mem_limited_gemms(0.0f)
                               .ratio_mem_limited_adds(0.4f)
                               .max_mem_tolerance(0.2f)
                               .build();

    configure_x86_hybrid_threads(config, proc_type_table, tolerance, false, false);

    EXPECT_EQ(config.modelPreferThreadsLatency, 24);
}

TEST_F(ModelPreferThreadsIntegrationTest, direct_x86_hybrid_dense_conv_profile_keeps_static) {
    const std::vector<std::vector<int>> proc_type_table = {{16, 4, 8, 4, 0, 0, 0}};
    for (const auto& tolerance : {
             MemBandwidthPressureBuilder{}
                 .total_nodes(930)
                 .total_convs(121)
                 .total_light_convs(30)
                 .ratio_compute_convs(0.487603F)
                 .ratio_mem_limited_convs(0.090909F)
                 .ratio_mem_limited_adds(0.172131F)
                 .max_mem_tolerance(0.0846281F)
                 .build(),
             MemBandwidthPressureBuilder{}
                 .total_nodes(930)
                 .total_convs(120)
                 .total_gemms(1)
                 .total_light_convs(21)
                 .ratio_compute_convs(0.491667F)
                 .ratio_mem_limited_convs(0.1F)
                 .ratio_mem_limited_adds(0.196721F)
                 .max_mem_tolerance(0.0816327F)
                 .build(),
         }) {
        Config config;
        configure_x86_hybrid_threads(config, proc_type_table, tolerance, false, false);
        EXPECT_EQ(config.tbbPartitioner, TbbPartitioner::STATIC);
        EXPECT_EQ(config.modelPreferThreadsLatency, 12);
    }
}

TEST_F(ModelPreferThreadsIntegrationTest, direct_x86_hybrid_int8_conv_profiles_keep_static) {
    const std::vector<std::vector<int>> proc_type_table = {{16, 4, 8, 4, 0, 0, 0}};
    for (const auto& tolerance : {
             MemBandwidthPressureBuilder{}
                 .total_nodes(702)
                 .total_convs(53)
                 .total_gemms(1)
                 .total_light_convs(1)
                 .ratio_compute_convs(0.320755F)
                 .ratio_mem_limited_convs(0.0F)
                 .ratio_mem_limited_adds(0.4F)
                 .max_mem_tolerance(0.326531F)
                 .build(),
             MemBandwidthPressureBuilder{}
                 .total_nodes(298)
                 .total_convs(21)
                 .total_light_convs(1)
                 .ratio_compute_convs(0.666667F)
                 .ratio_mem_limited_convs(0.0F)
                 .ratio_mem_limited_adds(0.380952F)
                 .max_mem_tolerance(0.284024F)
                 .build(),
         }) {
        Config config;
        configure_x86_hybrid_threads(config, proc_type_table, tolerance, true, false);
        EXPECT_EQ(config.tbbPartitioner, TbbPartitioner::STATIC);
        EXPECT_EQ(config.modelPreferThreadsLatency, 12);
    }
}

TEST_F(ModelPreferThreadsIntegrationTest, direct_x86_hybrid_unaffected_vision_profiles_keep_auto) {
    const std::vector<std::vector<int>> proc_type_table = {{16, 4, 8, 4, 0, 0, 0}};
    for (const auto& tolerance : {
             MemBandwidthPressureBuilder{}
                 .total_nodes(311)
                 .total_convs(27)
                 .total_heavy_convs(25)
                 .ratio_compute_convs(0.962963F)
                 .ratio_mem_limited_convs(0.037037F)
                 .ratio_mem_limited_adds(0.953488F)
                 .max_mem_tolerance(0.0058F)
                 .build(),
             MemBandwidthPressureBuilder{}
                 .total_nodes(438)
                 .total_convs(35)
                 .total_heavy_convs(32)
                 .ratio_compute_convs(0.742857F)
                 .ratio_mem_limited_convs(0.257143F)
                 .ratio_mem_limited_adds(1.0F)
                 .max_mem_tolerance(0.0005F)
                 .build(),
         }) {
        Config config;
        configure_x86_hybrid_threads(config, proc_type_table, tolerance, false, false);
        EXPECT_EQ(config.tbbPartitioner, TbbPartitioner::AUTO);
        EXPECT_EQ(config.modelPreferThreadsLatency, 16);
    }
}

TEST_F(ModelPreferThreadsIntegrationTest, direct_x86_hybrid_ratio_profiles_are_scale_independent) {
    const std::vector<std::vector<int>> proc_type_table = {{16, 4, 8, 4, 0, 0, 0}};
    const auto scaled_dense_profile = MemBandwidthPressureBuilder{}
                                         .total_nodes(1860)
                                         .total_convs(242)
                                         .total_light_convs(60)
                                         .ratio_compute_convs(0.8F)
                                         .ratio_mem_limited_convs(0.1F)
                                         .ratio_mem_limited_adds(0.29F)
                                         .max_mem_tolerance(0.05F)
                                         .build();
    const auto scaled_int8_profile = MemBandwidthPressureBuilder{}
                                         .total_nodes(1404)
                                         .total_convs(106)
                                         .total_light_convs(2)
                                         .ratio_compute_convs(0.8F)
                                         .ratio_mem_limited_convs(0.1F)
                                         .ratio_mem_limited_adds(0.5F)
                                         .max_mem_tolerance(0.05F)
                                         .build();

    Config dense_config;
    configure_x86_hybrid_threads(dense_config, proc_type_table, scaled_dense_profile, false, false);
    EXPECT_EQ(dense_config.tbbPartitioner, TbbPartitioner::STATIC);

    Config int8_config;
    configure_x86_hybrid_threads(int8_config, proc_type_table, scaled_int8_profile, true, false);
    EXPECT_EQ(int8_config.tbbPartitioner, TbbPartitioner::STATIC);
}

TEST_F(ModelPreferThreadsIntegrationTest, direct_x86_hybrid_ratio_profiles_reject_zero_denominators) {
    const std::vector<std::vector<int>> proc_type_table = {{16, 4, 8, 4, 0, 0, 0}};
    const auto zero_convs = MemBandwidthPressureBuilder{}
                                .total_nodes(100)
                                .ratio_compute_convs(0.5F)
                                .ratio_mem_limited_adds(0.1F)
                                .max_mem_tolerance(0.01F)
                                .build();

    Config config;
    configure_x86_hybrid_threads(config, proc_type_table, zero_convs, true, false);
    EXPECT_EQ(config.tbbPartitioner, TbbPartitioner::AUTO);
}

TEST_F(ModelPreferThreadsIntegrationTest, direct_x86_hybrid_high_lp_share_generic_all_core_auto_case) {
    Config config;
    std::vector<std::vector<int>> proc_type_table = {{16, 4, 8, 4, 0, 0, 0}};
    const auto tolerance = MemBandwidthPressureBuilder{}
                               .total_nodes(258)
                               .total_gemms(0)
                               .total_convs(16)
                               .ratio_compute_convs(1.0f)
                               .ratio_mem_limited_convs(0.0f)
                               .ratio_mem_limited_gemms(0.0f)
                               .ratio_mem_limited_adds(0.97f)
                               .max_mem_tolerance(ov::MemBandwidthPressure::UNKNOWN)
                               .build();

    configure_x86_hybrid_threads(config, proc_type_table, tolerance, false, false);

    EXPECT_EQ(config.modelPreferThreadsLatency, 16);
    EXPECT_EQ(config.tbbPartitioner, TbbPartitioner::AUTO);
}

TEST_F(ModelPreferThreadsIntegrationTest, direct_x86_hybrid_low_lp_share_generic_auto_keeps_main_and_efficient) {
    Config config;
    std::vector<std::vector<int>> proc_type_table = {{28, 8, 16, 4, 0, 0, 0}};
    const auto tolerance = MemBandwidthPressureBuilder{}
                               .total_nodes(258)
                               .total_gemms(0)
                               .total_convs(16)
                               .ratio_compute_convs(1.0f)
                               .ratio_mem_limited_convs(0.0f)
                               .ratio_mem_limited_gemms(0.0f)
                               .ratio_mem_limited_adds(0.97f)
                               .max_mem_tolerance(ov::MemBandwidthPressure::UNKNOWN)
                               .build();

    configure_x86_hybrid_threads(config, proc_type_table, tolerance, false, false);

    EXPECT_EQ(config.modelPreferThreadsLatency, 24);
    EXPECT_EQ(config.tbbPartitioner, TbbPartitioner::AUTO);
}

TEST_F(ModelPreferThreadsIntegrationTest, latency_single_socket_preserves_main_and_efficient_preference) {
    const std::vector<std::vector<int>> proc_type_table = {{28, 8, 16, 4, 0, 0, 0}};

    auto streams_info_table = get_streams_info_table(1,
                                                     false,
                                                     0,
                                                     0,
                                                     24,
                                                     false,
                                                     ov::util::to_string(ov::hint::PerformanceMode::LATENCY),
                                                     {},
                                                     proc_type_table);

    ASSERT_EQ(streams_info_table.size(), 3);
    EXPECT_EQ(streams_info_table[0][PROC_TYPE], ALL_PROC);
    EXPECT_EQ(streams_info_table[0][THREADS_PER_STREAM], 24);
    EXPECT_EQ(streams_info_table[1][PROC_TYPE], MAIN_CORE_PROC);
    EXPECT_EQ(streams_info_table[1][THREADS_PER_STREAM], 8);
    EXPECT_EQ(streams_info_table[2][PROC_TYPE], EFFICIENT_CORE_PROC);
    EXPECT_EQ(streams_info_table[2][THREADS_PER_STREAM], 16);
}

TEST_F(ModelPreferThreadsIntegrationTest, latency_single_socket_preserves_all_core_preference_with_lpecores) {
    const std::vector<std::vector<int>> proc_type_table = {{28, 8, 16, 4, 0, 0, 0}};

    auto streams_info_table = get_streams_info_table(1,
                                                     false,
                                                     0,
                                                     0,
                                                     28,
                                                     false,
                                                     ov::util::to_string(ov::hint::PerformanceMode::LATENCY),
                                                     {},
                                                     proc_type_table);

    ASSERT_EQ(streams_info_table.size(), 4);
    EXPECT_EQ(streams_info_table[0][PROC_TYPE], ALL_PROC);
    EXPECT_EQ(streams_info_table[0][THREADS_PER_STREAM], 28);
    EXPECT_EQ(streams_info_table[1][PROC_TYPE], MAIN_CORE_PROC);
    EXPECT_EQ(streams_info_table[1][THREADS_PER_STREAM], 8);
    EXPECT_EQ(streams_info_table[2][PROC_TYPE], EFFICIENT_CORE_PROC);
    EXPECT_EQ(streams_info_table[2][THREADS_PER_STREAM], 16);
    EXPECT_EQ(streams_info_table[3][PROC_TYPE], LP_EFFICIENT_CORE_PROC);
    EXPECT_EQ(streams_info_table[3][THREADS_PER_STREAM], 4);
}

TEST_F(ModelPreferThreadsIntegrationTest, direct_x86_hybrid_high_lp_share_relaxed_auto_boundary_case) {
    Config config;
    std::vector<std::vector<int>> proc_type_table = {{16, 4, 8, 4, 0, 0, 0}};
    const auto tolerance = MemBandwidthPressureBuilder{}
                               .total_gemms(0)
                               .total_convs(24)
                               .ratio_compute_convs(0.31f)
                               .ratio_mem_limited_convs(0.19f)
                               .ratio_mem_limited_gemms(0.0f)
                               .ratio_mem_limited_adds(0.39f)
                               .max_mem_tolerance(0.12f)
                               .build();

    configure_x86_hybrid_threads(config, proc_type_table, tolerance, false, false);

    EXPECT_EQ(config.modelPreferThreadsLatency, 16);
    EXPECT_EQ(config.tbbPartitioner, TbbPartitioner::AUTO);
}

TEST_F(ModelPreferThreadsIntegrationTest, direct_x86_hybrid_high_lp_share_vision_auto_case) {
    Config config;
    std::vector<std::vector<int>> proc_type_table = {{16, 4, 8, 4, 0, 0, 0}};
    const auto tolerance = MemBandwidthPressureBuilder{}
                               .total_nodes(200)
                               .total_gemms(1)
                               .total_convs(24)
                               .ratio_compute_convs(0.16f)
                               .ratio_mem_limited_convs(0.28f)
                               .ratio_mem_limited_gemms(0.0f)
                               .ratio_mem_limited_adds(0.28f)
                               .max_mem_tolerance(0.28f)
                               .build();

    configure_x86_hybrid_threads(config, proc_type_table, tolerance, false, false);

    EXPECT_EQ(config.modelPreferThreadsLatency, 16);
    EXPECT_EQ(config.tbbPartitioner, TbbPartitioner::AUTO);
}

TEST_F(ModelPreferThreadsIntegrationTest, direct_x86_hybrid_low_lp_share_vision_case_keeps_main_and_efficient) {
    Config config;
    std::vector<std::vector<int>> proc_type_table = {{28, 8, 16, 4, 0, 0, 0}};
    const auto tolerance = MemBandwidthPressureBuilder{}
                               .total_nodes(200)
                               .total_gemms(1)
                               .total_convs(24)
                               .ratio_compute_convs(0.16f)
                               .ratio_mem_limited_convs(0.28f)
                               .ratio_mem_limited_gemms(0.0f)
                               .ratio_mem_limited_adds(0.28f)
                               .max_mem_tolerance(0.28f)
                               .build();

    configure_x86_hybrid_threads(config, proc_type_table, tolerance, false, false);

    EXPECT_EQ(config.modelPreferThreadsLatency, 24);
}

TEST_F(ModelPreferThreadsIntegrationTest, direct_x86_hybrid_high_lp_share_residual_vision_auto_case) {
    Config config;
    std::vector<std::vector<int>> proc_type_table = {{16, 4, 8, 4, 0, 0, 0}};
    const auto tolerance = MemBandwidthPressureBuilder{}
                               .total_nodes(200)
                               .total_gemms(0)
                               .total_convs(24)
                               .ratio_compute_convs(0.03f)
                               .ratio_mem_limited_convs(0.32f)
                               .ratio_mem_limited_gemms(0.0f)
                               .ratio_mem_limited_adds(0.42f)
                               .max_mem_tolerance(0.04f)
                               .build();

    configure_x86_hybrid_threads(config, proc_type_table, tolerance, false, false);

    EXPECT_EQ(config.modelPreferThreadsLatency, 16);
    EXPECT_EQ(config.tbbPartitioner, TbbPartitioner::AUTO);
}

TEST_F(ModelPreferThreadsIntegrationTest, direct_x86_hybrid_low_lp_share_residual_vision_keeps_main_and_efficient) {
    Config config;
    std::vector<std::vector<int>> proc_type_table = {{28, 8, 16, 4, 0, 0, 0}};
    const auto tolerance = MemBandwidthPressureBuilder{}
                               .total_nodes(200)
                               .total_gemms(0)
                               .total_convs(24)
                               .ratio_compute_convs(0.03f)
                               .ratio_mem_limited_convs(0.32f)
                               .ratio_mem_limited_gemms(0.0f)
                               .ratio_mem_limited_adds(0.42f)
                               .max_mem_tolerance(0.04f)
                               .build();

    configure_x86_hybrid_threads(config, proc_type_table, tolerance, false, false);

    EXPECT_EQ(config.modelPreferThreadsLatency, 24);
}

TEST_F(ModelPreferThreadsIntegrationTest, direct_x86_hybrid_high_tolerance_non_light_conv_fp32_all_cores_auto) {
    // iisa-v1-fp32-ox: preserve the floating-point all-core optimization.
    const auto tolerance = MemBandwidthPressureBuilder{}
                               .total_nodes(1208)
                               .total_gemms(3)
                               .total_convs(78)
                               .total_light_convs(0)
                               .ratio_compute_convs(27.0f / 78.0f)
                               .max_mem_tolerance(192.0f)
                               .build();
    for (const auto& proc_type_table :
         std::vector<std::vector<std::vector<int>>>{{{16, 4, 8, 4, 0, 0, 0}}, {{28, 8, 16, 4, 0, 0, 0}}}) {
        Config config;
        configure_x86_hybrid_threads(config, proc_type_table, tolerance, false, false);

        EXPECT_EQ(config.modelPreferThreadsLatency, proc_type_table[0][ALL_PROC]);
        EXPECT_EQ(config.tbbPartitioner, TbbPartitioner::AUTO);
    }
}

TEST_F(ModelPreferThreadsIntegrationTest,
       direct_x86_hybrid_high_tolerance_non_light_conv_int8_keeps_main_and_efficient) {
    // crnn-tf INT8 matches the same metrics profile, but must keep the original policy.
    const auto tolerance = MemBandwidthPressureBuilder{}
                               .total_nodes(139)
                               .total_gemms(1)
                               .total_convs(7)
                               .total_light_convs(0)
                               .ratio_compute_convs(6.0f / 7.0f)
                               .max_mem_tolerance(10.24f)
                               .build();
    for (const auto& proc_type_table :
         std::vector<std::vector<std::vector<int>>>{{{16, 4, 8, 4, 0, 0, 0}}, {{28, 8, 16, 4, 0, 0, 0}}}) {
        Config config;
        configure_x86_hybrid_threads(config, proc_type_table, tolerance, true, false);

        EXPECT_EQ(config.modelPreferThreadsLatency,
                  proc_type_table[0][MAIN_CORE_PROC] + proc_type_table[0][EFFICIENT_CORE_PROC]);
        EXPECT_EQ(config.tbbPartitioner, TbbPartitioner::STATIC);
    }
}

TEST_F(ModelPreferThreadsIntegrationTest, direct_x86_hybrid_light_fp_low_pressure_uses_main_cores) {
    Config config;
    const std::vector<std::vector<int>> proc_type_table = {{16, 4, 8, 4, 0, 0, 0}};
    const auto tolerance = MemBandwidthPressureBuilder{}
                               .total_nodes(100)
                               .total_gemms(0)
                               .total_convs(20)
                               .total_light_convs(19)
                               .ratio_compute_convs(0.5f)
                               .ratio_mem_limited_convs(0.0f)
                               .ratio_mem_limited_gemms(0.0f)
                               .ratio_mem_limited_adds(0.0f)
                               .max_mem_tolerance(5.0f)
                               .build();

    configure_x86_hybrid_threads(config, proc_type_table, tolerance, false, false);

    EXPECT_EQ(config.modelPreferThreadsLatency, proc_type_table[0][MAIN_CORE_PROC]);
    EXPECT_EQ(config.tbbPartitioner, TbbPartitioner::STATIC);
}

TEST_F(ModelPreferThreadsIntegrationTest, direct_x86_hybrid_light_fp_low_pressure_profile_boundaries) {
    const std::vector<std::vector<int>> proc_type_table = {{16, 4, 8, 4, 0, 0, 0}};
    const auto base_tolerance = MemBandwidthPressureBuilder{}
                                    .total_nodes(100)
                                    .total_gemms(0)
                                    .total_convs(20)
                                    .total_light_convs(19)
                                    .ratio_compute_convs(0.5f)
                                    .ratio_mem_limited_convs(0.0f)
                                    .ratio_mem_limited_gemms(0.0f)
                                    .ratio_mem_limited_adds(0.0f)
                                    .max_mem_tolerance(5.0f)
                                    .build();
    std::vector<ov::MemBandwidthPressure> near_misses;

    auto below_tolerance = base_tolerance;
    below_tolerance.max_mem_tolerance = 4.49f;
    near_misses.push_back(below_tolerance);

    auto unknown_tolerance = base_tolerance;
    unknown_tolerance.max_mem_tolerance = ov::MemBandwidthPressure::UNKNOWN;
    near_misses.push_back(unknown_tolerance);

    auto memory_limited_conv = base_tolerance;
    memory_limited_conv.ratio_mem_limited_convs = 0.01f;
    near_misses.push_back(memory_limited_conv);

    auto memory_limited_gemm = base_tolerance;
    memory_limited_gemm.ratio_mem_limited_gemms = 0.01f;
    near_misses.push_back(memory_limited_gemm);

    auto memory_limited_add = base_tolerance;
    memory_limited_add.ratio_mem_limited_adds = 0.01f;
    near_misses.push_back(memory_limited_add);

    auto all_compute = base_tolerance;
    all_compute.ratio_compute_convs = 1.0f;
    near_misses.push_back(all_compute);

    auto light_conv_ratio_boundary = base_tolerance;
    light_conv_ratio_boundary.total_light_convs = 18;
    near_misses.push_back(light_conv_ratio_boundary);

    for (size_t i = 0; i < near_misses.size(); ++i) {
        SCOPED_TRACE(i);
        Config config;
        configure_x86_hybrid_threads(config, proc_type_table, near_misses[i], false, false);

        EXPECT_EQ(config.modelPreferThreadsLatency,
                  proc_type_table[0][MAIN_CORE_PROC] + proc_type_table[0][EFFICIENT_CORE_PROC]);
        EXPECT_EQ(config.tbbPartitioner, TbbPartitioner::STATIC);
    }
}

TEST_F(ModelPreferThreadsIntegrationTest, direct_x86_hybrid_low_compute_low_add_pressure_static) {
    const std::vector<std::vector<int>> proc_type_table = {{28, 8, 16, 4, 0, 0, 0}};
    auto tolerance = MemBandwidthPressureBuilder{}
                         .total_nodes(100)
                         .total_convs(20)
                         .ratio_compute_convs(0.05f)
                         .ratio_mem_limited_convs(0.30f)
                         .ratio_mem_limited_adds(0.10f)
                         .max_mem_tolerance(0.12f)
                         .build();

    Config config;
    configure_x86_hybrid_threads(config, proc_type_table, tolerance, false, false);

    EXPECT_EQ(config.modelPreferThreadsLatency,
              proc_type_table[0][MAIN_CORE_PROC] + proc_type_table[0][EFFICIENT_CORE_PROC]);
    EXPECT_EQ(config.tbbPartitioner, TbbPartitioner::STATIC);

    Config no_lp_config;
    configure_x86_hybrid_threads(no_lp_config, {{24, 8, 16, 0, 0, 0, 0}}, tolerance, false, false, true);
    EXPECT_EQ(no_lp_config.modelPreferThreadsLatency, 24);
    EXPECT_EQ(no_lp_config.tbbPartitioner, TbbPartitioner::AUTO);

    tolerance.ratio_mem_limited_convs = 0.40f;
    Config near_miss_config;
    configure_x86_hybrid_threads(near_miss_config, proc_type_table, tolerance, false, false);
    EXPECT_EQ(near_miss_config.tbbPartitioner, TbbPartitioner::AUTO);
}

TEST_F(ModelPreferThreadsIntegrationTest, direct_x86_hybrid_light_gemm_dominant_static) {
    const std::vector<std::vector<int>> proc_type_table = {{28, 8, 16, 4, 0, 0, 0}};
    auto tolerance = MemBandwidthPressureBuilder{}
                         .total_nodes(100)
                         .total_convs(20)
                         .total_gemms(24)
                         .total_light_gemms(24)
                         .ratio_compute_convs(1.0f)
                         .ratio_mem_limited_adds(0.10f)
                         .max_mem_tolerance(5.0f)
                         .build();

    Config config;
    configure_x86_hybrid_threads(config, proc_type_table, tolerance, false, false);

    EXPECT_EQ(config.modelPreferThreadsLatency,
              proc_type_table[0][MAIN_CORE_PROC] + proc_type_table[0][EFFICIENT_CORE_PROC]);
    EXPECT_EQ(config.tbbPartitioner, TbbPartitioner::STATIC);

    Config no_lp_config;
    configure_x86_hybrid_threads(no_lp_config, {{24, 8, 16, 0, 0, 0, 0}}, tolerance, false, false, true);
    EXPECT_EQ(no_lp_config.modelPreferThreadsLatency, 24);
    EXPECT_EQ(no_lp_config.tbbPartitioner, TbbPartitioner::AUTO);

    tolerance.total_light_gemms = 23;
    Config near_miss_config;
    configure_x86_hybrid_threads(near_miss_config, proc_type_table, tolerance, false, false);
    EXPECT_EQ(near_miss_config.tbbPartitioner, TbbPartitioner::AUTO);
}

TEST_F(ModelPreferThreadsIntegrationTest, direct_x86_throughput_ht_adjustment) {
    Config config;
    std::vector<std::vector<int>> proc_type_table = {{16, 8, 0, 0, 8, 0, 0}};
    const auto tolerance = MemBandwidthPressureBuilder{}
                               .max_mem_tolerance(ov::MemBandwidthPressure::UNKNOWN)
                               .ratio_compute_convs(ov::MemBandwidthPressure::ALL)
                               .build();

    configure_x86_throughput_threads(config, proc_type_table, tolerance, 1.0f);
    EXPECT_GE(config.modelPreferThreadsThroughput, 1);
}

#    if defined(OPENVINO_ARCH_X86) || defined(OPENVINO_ARCH_X86_64)
TEST_F(ModelPreferThreadsIntegrationTest, isa_threshold_multiplier_preserves_baseline_mappings) {
    EXPECT_FLOAT_EQ(get_isa_threshold_multiplier(dnnl::cpu_isa::sse41), ThreadPreferenceConstants::ISA_THRESHOLD_SSE41);
    EXPECT_FLOAT_EQ(get_isa_threshold_multiplier(dnnl::cpu_isa::avx2), ThreadPreferenceConstants::ISA_THRESHOLD_AVX2);
    EXPECT_FLOAT_EQ(get_isa_threshold_multiplier(dnnl::cpu_isa::avx512_core),
                    ThreadPreferenceConstants::ISA_THRESHOLD_AVX2);
    EXPECT_FLOAT_EQ(get_isa_threshold_multiplier(dnnl::cpu_isa::avx512_core_vnni),
                    ThreadPreferenceConstants::ISA_THRESHOLD_VNNI);
    EXPECT_FLOAT_EQ(get_isa_threshold_multiplier(dnnl::cpu_isa::avx2_vnni),
                    ThreadPreferenceConstants::ISA_THRESHOLD_VNNI);
    EXPECT_FLOAT_EQ(get_isa_threshold_multiplier(dnnl::cpu_isa::avx2_vnni_2),
                    ThreadPreferenceConstants::ISA_THRESHOLD_VNNI);
    EXPECT_FLOAT_EQ(get_isa_threshold_multiplier(dnnl::cpu_isa::avx512_core_amx),
                    ThreadPreferenceConstants::ISA_THRESHOLD_AMX);
    EXPECT_FLOAT_EQ(get_isa_threshold_multiplier(dnnl::cpu_isa::avx512_core_amx_fp16),
                    ThreadPreferenceConstants::ISA_THRESHOLD_AMX);
    EXPECT_FLOAT_EQ(get_isa_threshold_multiplier(dnnl::cpu_isa::isa_default),
                    ThreadPreferenceConstants::ISA_THRESHOLD_AVX2);
}
#    endif

#    if defined(OPENVINO_ARCH_X86) || defined(OPENVINO_ARCH_X86_64)
TEST_F(ModelPreferThreadsIntegrationTest, direct_x86_throughput_isa_threshold_boundaries) {
    const std::vector<std::vector<int>> proc_type_table = {{16, 16, 0, 0, 0, 0, 0}};
    const auto configure = [&](float max_mem_tolerance, float mem_threshold) {
        Config config;
        const auto tolerance = MemBandwidthPressureBuilder{}.max_mem_tolerance(max_mem_tolerance).build();
        configure_x86_throughput_threads(config, proc_type_table, tolerance, mem_threshold);
        return config.modelPreferThreadsThroughput;
    };
    const float avx512_threshold =
        ov::MemBandwidthPressure::LIMITED / get_isa_threshold_multiplier(dnnl::cpu_isa::avx512_core);
    const float amx_threshold =
        ov::MemBandwidthPressure::LIMITED / get_isa_threshold_multiplier(dnnl::cpu_isa::avx512_core_amx);
    const float amx_fp16_threshold =
        ov::MemBandwidthPressure::LIMITED / get_isa_threshold_multiplier(dnnl::cpu_isa::avx512_core_amx_fp16);

    EXPECT_EQ(configure(0.3f, amx_threshold), 1);
    EXPECT_EQ(configure(0.3f, amx_fp16_threshold), 1);
    EXPECT_EQ(configure(0.3f, avx512_threshold), 0);
    EXPECT_EQ(configure(0.125f, amx_threshold), 0);
    EXPECT_EQ(configure(0.5f, amx_threshold), 1);

    const auto unknown_tolerance = MemBandwidthPressureBuilder{}
                                       .max_mem_tolerance(ov::MemBandwidthPressure::UNKNOWN)
                                       .ratio_compute_convs(ov::MemBandwidthPressure::ALL)
                                       .build();
    Config unknown_avx512_config;
    configure_x86_throughput_threads(unknown_avx512_config, proc_type_table, unknown_tolerance, avx512_threshold);
    Config unknown_amx_config;
    configure_x86_throughput_threads(unknown_amx_config, proc_type_table, unknown_tolerance, amx_threshold);
    EXPECT_EQ(unknown_avx512_config.modelPreferThreadsThroughput, 1);
    EXPECT_EQ(unknown_amx_config.modelPreferThreadsThroughput, 1);
}
#    endif

TEST_F(ModelPreferThreadsIntegrationTest, direct_x86_hybrid_lp_auto_case) {
    Config config;
    std::vector<std::vector<int>> proc_type_table = {{12, 4, 0, 8, 0, 0, 0}};
    const auto tolerance = MemBandwidthPressureBuilder{}.max_mem_tolerance(0.08f).total_light_convs(11).build();

    configure_x86_hybrid_lp_threads(config, proc_type_table, tolerance);
    EXPECT_EQ(config.modelPreferThreadsLatency, 12);
}

TEST_F(ModelPreferThreadsIntegrationTest, x86_non_hybrid_zero_main_use_efficient) {
    std::vector<std::vector<int>> proc_type_table = {{4, 0, 4, 0, 0, 0, 0}};
    auto model = make_dummy_model();
    Config config;
    config.modelType = Config::ModelType::CNN;
    config.modelPreferThreads = -1;
    int num_streams = 1;
    int num_sockets = proc_type_table.size() == 1 ? 1 : proc_type_table.size() - 1;
    float isaSpecificThreshold = 2.0f;
    int result =
        get_model_prefer_threads(num_streams, proc_type_table, model, config, num_sockets, isaSpecificThreshold);
    EXPECT_EQ(config.modelPreferThreadsLatency, 4);
    EXPECT_EQ(result, 4);
}

TEST_F(ModelPreferThreadsIntegrationTest, x86_hybrid_applicable_is_llm_main_only) {
    std::vector<std::vector<int>> proc_type_table = {{16, 4, 8, 4, 0, 0, 0}};
    auto model = make_dummy_model();
    Config config;
    config.modelType = Config::ModelType::LLM;
    config.modelPreferThreads = -1;
    int num_streams = 1;
    int num_sockets = proc_type_table.size() == 1 ? 1 : proc_type_table.size() - 1;
    float isaSpecificThreshold = 2.0f;
    int result =
        get_model_prefer_threads(num_streams, proc_type_table, model, config, num_sockets, isaSpecificThreshold);
    EXPECT_EQ(config.modelPreferThreadsLatency, 4);
    EXPECT_EQ(result, 4);
}

TEST_F(ModelPreferThreadsIntegrationTest, x86_hybrid_fallback_use_all_cores) {
    std::vector<std::vector<int>> proc_type_table = {{12, 4, 8, 0, 0, 0, 0}};
    auto model = make_dummy_model();
    Config config;
    config.modelType = Config::ModelType::CNN;
    config.threads = 1;
    config.modelPreferThreads = -1;
    int num_streams = 1;
    int num_sockets = proc_type_table.size() == 1 ? 1 : proc_type_table.size() - 1;
    float isaSpecificThreshold = 2.0f;
    int result =
        get_model_prefer_threads(num_streams, proc_type_table, model, config, num_sockets, isaSpecificThreshold);
    EXPECT_EQ(config.modelPreferThreadsLatency, 12);
    EXPECT_EQ(result, 12);
}

TEST_F(ModelPreferThreadsIntegrationTest, x86_throughput_hyper_threading_adjustment) {
    std::vector<std::vector<int>> proc_type_table = {{16, 8, 0, 0, 8, 0, 0}};
    auto model = make_dummy_model();
    Config config;
    config.modelType = Config::ModelType::CNN;
    config.modelPreferThreads = -1;
    int num_streams = 0;
    int num_sockets = proc_type_table.size() == 1 ? 1 : proc_type_table.size() - 1;
    float isaSpecificThreshold = 2.0f;
    int result =
        get_model_prefer_threads(num_streams, proc_type_table, model, config, num_sockets, isaSpecificThreshold);
    EXPECT_GE(config.modelPreferThreadsThroughput, 1);
    EXPECT_EQ(result, config.modelPreferThreadsThroughput);
}

TEST_F(ModelPreferThreadsIntegrationTest, x86_non_hybrid_main_cores_only) {
    std::vector<std::vector<int>> proc_type_table = {{8, 8, 0, 0, 0, 0, 0}};
    auto model = make_dummy_model();
    Config config;
    config.modelType = Config::ModelType::CNN;
    config.modelPreferThreads = -1;
    int num_streams = 1;
    int num_sockets = proc_type_table.size() == 1 ? 1 : proc_type_table.size() - 1;
    float isaSpecificThreshold = 2.0f;
    int result =
        get_model_prefer_threads(num_streams, proc_type_table, model, config, num_sockets, isaSpecificThreshold);
    EXPECT_EQ(config.modelPreferThreadsLatency, 8);
    EXPECT_EQ(result, config.modelPreferThreadsLatency);
}

TEST_F(ModelPreferThreadsIntegrationTest, x86_hybrid_int8_use_all_cores) {
    std::vector<std::vector<int>> proc_type_table = {{12, 4, 8, 0, 0, 0, 0}};
    auto model = make_dummy_model();
    Config config;
    config.modelType = Config::ModelType::CNN;
    config.modelPreferThreads = -1;
    int num_streams = 1;
    int num_sockets = proc_type_table.size() == 1 ? 1 : proc_type_table.size() - 1;
    float isaSpecificThreshold = 2.0f;
    int result =
        get_model_prefer_threads(num_streams, proc_type_table, model, config, num_sockets, isaSpecificThreshold);
    EXPECT_GE(config.modelPreferThreadsLatency, 12);
    EXPECT_EQ(result, config.modelPreferThreadsLatency);
}

TEST_F(ModelPreferThreadsIntegrationTest, x86_hybrid_fp32_main_cores_only) {
    std::vector<std::vector<int>> proc_type_table = {{8, 4, 4, 0, 0, 0, 0}};
    auto model = make_dummy_model();
    Config config;
    config.modelType = Config::ModelType::CNN;
    config.modelPreferThreads = -1;
    int num_streams = 1;
    int num_sockets = proc_type_table.size() == 1 ? 1 : proc_type_table.size() - 1;
    float isaSpecificThreshold = 2.0f;
    int result =
        get_model_prefer_threads(num_streams, proc_type_table, model, config, num_sockets, isaSpecificThreshold);
    EXPECT_EQ(config.modelPreferThreadsLatency, 4);
    EXPECT_EQ(result, config.modelPreferThreadsLatency);
}

#endif

#if defined(OPENVINO_ARCH_ARM) && defined(__linux__)
TEST_F(ModelPreferThreadsIntegrationTest, arm_linux_throughput_unknown_and_mem_limited) {
    std::vector<std::vector<int>> proc_type_table = {{8, 4, 4, 0, 0, 0, 0}};
    auto model = make_dummy_model();
    Config config;
    config.modelType = Config::ModelType::CNN;
    config.modelPreferThreads = -1;

    int result = get_model_prefer_threads(0, proc_type_table, model, config, 1, 2.0f);
    EXPECT_GE(config.modelPreferThreadsThroughput, 1);
    EXPECT_EQ(result, config.modelPreferThreadsThroughput);
}

TEST_F(ModelPreferThreadsIntegrationTest, direct_arm_linux_throughput_branches) {
    Config config;
    std::vector<std::vector<int>> proc_type_table = {{8, 4, 4, 0, 0, 0, 0}};
    ov::MemBandwidthPressure tolerance;
    // UNKNOWN should allow high throughput when compute-limited
    tolerance.max_mem_tolerance = ov::MemBandwidthPressure::UNKNOWN;
    configure_arm_linux_threads(config, proc_type_table, tolerance, false, false);
    EXPECT_GE(config.modelPreferThreadsThroughput, 1);
}
#endif

#if (defined(OPENVINO_ARCH_ARM) || defined(OPENVINO_ARCH_ARM64)) && defined(__APPLE__)
TEST_F(ModelPreferThreadsIntegrationTest, apple_size_one_special_latency_choice) {
    std::vector<std::vector<int>> proc_type_table = {{10, 6, 4, 0, 0, 0, 0}};
    auto model = make_dummy_model();
    Config config;
    config.modelType = Config::ModelType::CNN;
    config.modelPreferThreads = -1;
    int result = get_model_prefer_threads(1, proc_type_table, model, config, 1, 1.0f);
    EXPECT_EQ(config.modelPreferThreadsLatency, 6);
    EXPECT_EQ(result, 6);
}

TEST_F(ModelPreferThreadsIntegrationTest, apple_latency_and_throughput) {
    std::vector<std::vector<int>> proc_type_table = {{8, 4, 4, 0, 0, 0, 0}};
    auto model = make_dummy_model();
    Config config;
    config.modelType = Config::ModelType::CNN;
    config.modelPreferThreads = -1;
    int num_streams = 1;
    int result = get_model_prefer_threads(num_streams, proc_type_table, model, config, 1, 1.0f);
    EXPECT_GE(config.modelPreferThreadsLatency, 4);
    EXPECT_EQ(result, config.modelPreferThreadsLatency);
}

TEST_F(ModelPreferThreadsIntegrationTest, direct_apple_special_latency_and_throughput) {
    Config config;
    std::vector<std::vector<int>> proc_type_table = {{10, 6, 4, 0, 0, 0, 0}};
    ov::MemBandwidthPressure tolerance;
    float isaThreshold = 1.0f;
    configure_apple_threads(config, proc_type_table, tolerance, isaThreshold, false, false);
    // MAIN > EFFICIENT -> latency equals main
    EXPECT_EQ(config.modelPreferThreadsLatency, 6);
}

#endif

}  // namespace