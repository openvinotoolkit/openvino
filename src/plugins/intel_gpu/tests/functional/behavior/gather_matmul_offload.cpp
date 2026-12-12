// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// OFFLOAD_RATIO on MoE experts that run as GatherMatmulCompressed (MoE fusion disabled) in a model read from an IR file:
// the offloaded model keeps only some expert slots on the device and streams the others from the .bin file, and must
// give the same results as the fully resident model. A prefill routes to more experts than there are slots, so it runs
// in passes; single tokens fit the slots.

#include <cstdlib>

#include "common_test_utils/common_utils.hpp"
#include "common_test_utils/file_utils.hpp"
#include "common_test_utils/node_builders/moe_builders.hpp"
#include "common_test_utils/ov_plugin_cache.hpp"
#include "common_test_utils/ov_tensor_utils.hpp"
#include "common_test_utils/test_assertions.hpp"
#include "functional_test_utils/skip_tests_config.hpp"
#include "openvino/core/preprocess/pre_post_process.hpp"
#include "openvino/pass/serialize.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/intel_gpu/properties.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"

namespace {

struct GatherMatmulOffloadParams {
    size_t offload_ratio;
    bool mmap;
};

class GatherMatmulOffloadFromIRFile : public ::testing::Test, public ::testing::WithParamInterface<GatherMatmulOffloadParams> {
public:
    static std::string get_test_case_name(const ::testing::TestParamInfo<GatherMatmulOffloadParams>& obj) {
        return "ratio_" + std::to_string(obj.param.offload_ratio) + "_mmap_" + (obj.param.mmap ? "true" : "false");
    }

protected:
    // 8 experts, top-2: OFFLOAD_RATIO 50 keeps 4 slots, 75 keeps 2 (= top_k, the minimum for one token in one pass)
    static constexpr size_t num_experts = 8;
    static constexpr size_t topk = 2;
    static constexpr size_t hidden_size = 128;
    static constexpr size_t intermediate_size = 256;

    std::shared_ptr<ov::Core> core;
    std::string xml_path;
    std::string bin_path;

    void SetUp() override {
        SKIP_IF_CURRENT_TEST_IS_DISABLED();
        // GPU_MOE_DISABLE_FUSION is a release-internal option: release builds take it from the environment only
        set_disable_moe_fusion("1");
        core = ov::test::utils::PluginCache::get().core();
        const auto prefix = ov::test::utils::generateTestFilePrefix();
        xml_path = prefix + ".xml";
        bin_path = prefix + ".bin";
        const ov::test::MoePatternParams moe_params{{-1, -1, static_cast<int64_t>(hidden_size)}, topk, num_experts, intermediate_size};
        auto model = ov::test::initMoE3GeMMSubgraph(moe_params,
                                                    ov::element::f32,
                                                    ov::element::u8,
                                                    true,
                                                    ov::element::f16,
                                                    ov::element::f16,
                                                    ov::test::utils::DecompressionType::full,
                                                    ov::test::utils::DecompressionType::full,
                                                    true,
                                                    128);
        ov::preprocess::PrePostProcessor ppp(model);
        ppp.input(0).tensor().set_element_type(ov::element::f16);
        ppp.output(0).tensor().set_element_type(ov::element::f16);
        model = ppp.build();
        ov::pass::Serialize(xml_path, bin_path).run_on_model(model);
    }

    void TearDown() override {
        ov::test::utils::removeIRFiles(xml_path, bin_path);
        set_disable_moe_fusion(nullptr);
    }

    static void set_disable_moe_fusion(const char* value) {
#ifdef _WIN32
        _putenv_s("OV_GPU_MOE_DISABLE_FUSION", value ? value : "");
#else
        if (value)
            ::setenv("OV_GPU_MOE_DISABLE_FUSION", value, 1);
        else
            ::unsetenv("OV_GPU_MOE_DISABLE_FUSION");
#endif
    }

    ov::CompiledModel compile(size_t ratio) {
        auto model = core->read_model(xml_path, std::string{}, ov::AnyMap{ov::enable_mmap(GetParam().mmap)});
        // Without MoE fusion the experts stay GatherMatmulCompressed
        return core->compile_model(model, ov::test::utils::DEVICE_GPU, {ov::intel_gpu::offload_ratio(ratio)});
    }
};

TEST_P(GatherMatmulOffloadFromIRFile, InferMatchesResident) {
    ov::CompiledModel offloaded, resident;
    OV_ASSERT_NO_THROW(offloaded = compile(GetParam().offload_ratio));
    OV_ASSERT_NO_THROW(resident = compile(0));
    ov::test::CheckNumberOfNodesWithType(offloaded, "gather_matmul", 3);
    EXPECT_EQ(offloaded.get_property(ov::intel_gpu::offload_ratio), GetParam().offload_ratio);

    auto offloaded_request = offloaded.create_infer_request();
    auto resident_request = resident.create_infer_request();
    // Start with prefill on the first inference, then alternate single-token and prefill calls with distinct inputs
    // so that the slots are refilled from the file between calls
    for (const size_t tokens : {size_t{16}, size_t{1}, size_t{16}, size_t{1}}) {
        for (int seed = 1; seed <= 4; ++seed) {
            const auto input = ov::test::utils::create_and_fill_tensor(ov::element::f16,
                                                                       ov::Shape{1, tokens, hidden_size},
                                                                       ov::test::utils::InputGenerateData(-1, 2, 100, seed + 10 * static_cast<int>(tokens)));
            offloaded_request.set_input_tensor(input);
            offloaded_request.infer();
            resident_request.set_input_tensor(input);
            resident_request.infer();
            // The same kernels run on the same values, only addressed through slots: bit-exact
            const auto& expected = resident_request.get_output_tensor();
            const auto& actual = offloaded_request.get_output_tensor();
            ASSERT_EQ(expected.get_byte_size(), actual.get_byte_size());
            EXPECT_EQ(std::memcmp(expected.data(), actual.data(), expected.get_byte_size()), 0)
                << "tokens=" << tokens << " seed=" << seed;
        }
    }
}

INSTANTIATE_TEST_SUITE_P(smoke_GatherMatmulOffload,
                         GatherMatmulOffloadFromIRFile,
                         ::testing::Values(GatherMatmulOffloadParams{50, true},
                                           GatherMatmulOffloadParams{75, true},
                                           GatherMatmulOffloadParams{75, false}),
                         GatherMatmulOffloadFromIRFile::get_test_case_name);

}  // namespace
