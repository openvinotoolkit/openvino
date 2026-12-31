// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#if defined(__linux__)
#    include <fcntl.h>
#    include <sys/mman.h>
#    include <sys/syscall.h>
#    include <sys/uio.h>
#    include <unistd.h>
#    if __has_include(<linux/filter.h>) && __has_include(<linux/seccomp.h>)
#        include <linux/filter.h>
#        include <linux/seccomp.h>
#    endif

#    if !defined(OV_TEST_HAS_SECCOMP_UNOTIFY)
#        if defined(SECCOMP_RET_USER_NOTIF) && defined(SECCOMP_USER_NOTIF_FLAG_CONTINUE) && \
            defined(SECCOMP_FILTER_FLAG_NEW_LISTENER) && defined(SYS_seccomp) && defined(SYS_madvise)
#            define OV_TEST_HAS_SECCOMP_UNOTIFY 1
#        else
#            define OV_TEST_HAS_SECCOMP_UNOTIFY 0
#        endif
#    endif

#    if OV_TEST_HAS_SECCOMP_UNOTIFY
#        include <poll.h>
#        include <sys/ioctl.h>
#        include <sys/prctl.h>
#        include <sys/socket.h>
#        include <sys/wait.h>

#        include <array>
#        include <csignal>
#        include <cstddef>
#        include <cstdlib>
#        include <cstring>
#        include <limits>
#        include <string_view>

extern "C" char** environ;
#    endif

#    include <cctype>
#    include <cerrno>
#    include <cstdio>
#    include <fstream>
#    include <functional>
#    include <utility>
#endif

#include "common_test_utils/common_utils.hpp"
#include "common_test_utils/data_utils.hpp"
#include "common_test_utils/node_builders/constant.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/tanh.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/exec_model_info.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"
#include "transformations/rt_info/decompression.hpp"

namespace ov::test {
namespace {

using GatherCompressedLowPrecisionScaleParams =
    std::tuple<element::Type,                            // weights precision
               std::pair<element::Type, element::Type>,  // (scale precision, model output precision)
               bool,                                     // with zero point
               int>;                                     // group_size (-1 for per-row)

class GatherCompressedLowPrecisionScaleTest
    : public testing::WithParamInterface<GatherCompressedLowPrecisionScaleParams>,
      virtual public SubgraphBaseTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<GatherCompressedLowPrecisionScaleParams>& obj) {
        const auto& [weight_prec, scale_out, with_zp, group_size] = obj.param;
        std::ostringstream result;
        result << "weights=" << weight_prec << "_scale=" << scale_out.first << "_out=" << scale_out.second
               << "_zp=" << with_zp << "_gs=" << group_size;
        return result.str();
    }

protected:
    void generate_inputs(const std::vector<Shape>& targetInputStaticShapes) override {
        inputs.clear();
        const auto& model_inputs = function->inputs();
        ov::test::utils::InputGenerateData in_data;
        in_data.start_from = -static_cast<double>(kRows);
        in_data.range = static_cast<uint32_t>(2 * kRows);
        in_data.resolution = 1;
        auto tensor = ov::test::utils::create_and_fill_tensor(model_inputs[0].get_element_type(),
                                                              targetInputStaticShapes[0],
                                                              in_data);
        inputs.insert({model_inputs[0].get_node_shared_ptr(), tensor});
    }

    void SetUp() override {
        targetDevice = utils::DEVICE_CPU;
        const auto& [weight_prec, scale_out, with_zp, group_size] = GetParam();
        const auto& [scale_prec, out_prec] = scale_out;

        init_input_shapes({{{-1, -1}, {{2, 5}, {3, 4}}}});
        inType = element::i32;
        outType = out_prec;

        const bool grouped = group_size > 0;
        const Shape raw_shape =
            grouped ? Shape{kRows, kCols / static_cast<size_t>(group_size), static_cast<size_t>(group_size)}
                    : Shape{kRows, kCols};
        const Shape param_shape = grouped ? Shape{kRows, kCols / static_cast<size_t>(group_size), 1} : Shape{kRows, 1};

        const uint32_t range = (weight_prec == element::i4 || weight_prec == element::u3) ? 7U : 15U;
        ov::test::utils::InputGenerateData weight_gen(weight_prec.is_signed() ? -static_cast<double>(range / 2) : 0.0,
                                                      range);
        auto weights = std::make_shared<op::v0::Constant>(
            ov::test::utils::create_and_fill_tensor(weight_prec, raw_shape, weight_gen));
        weights->set_friendly_name("Compressed_weights");

        std::shared_ptr<Node> last = std::make_shared<op::v0::Convert>(weights, scale_prec);
        mark_as_decompression(last);

        if (with_zp) {
            ov::test::utils::InputGenerateData zp_gen(weight_prec.is_signed() ? -2.0 : 0.0, 4U);
            auto zp = std::make_shared<op::v0::Constant>(
                ov::test::utils::create_and_fill_tensor(weight_prec, param_shape, zp_gen));
            auto zp_conv = std::make_shared<op::v0::Convert>(zp, scale_prec);
            mark_as_decompression(zp_conv);
            last = std::make_shared<op::v1::Subtract>(last, zp_conv);
        }

        auto scale_tensor =
            ov::test::utils::create_and_fill_tensor_real_distribution(scale_prec, param_shape, 0.01f, 0.5f, 1);
        auto scale = std::make_shared<op::v0::Constant>(scale_tensor);
        scale->set_friendly_name("Compressed_scales");
        last = std::make_shared<op::v1::Multiply>(last, scale);

        if (grouped) {
            auto reshape_target = op::v0::Constant::create(element::i32, Shape{2}, std::vector<int32_t>{kRows, kCols});
            last = std::make_shared<op::v1::Reshape>(last, reshape_target, false);
        }

        auto indices = std::make_shared<op::v0::Parameter>(element::i32, inputDynamicShapes[0]);
        auto axis = op::v0::Constant::create(element::i32, Shape{1}, {0});
        std::shared_ptr<Node> result_node = std::make_shared<op::v8::Gather>(last, indices, axis, 0);
        if (out_prec != scale_prec) {
            result_node = std::make_shared<op::v0::Convert>(result_node, out_prec);
        }
        result_node->set_friendly_name("gather_out");

        function = std::make_shared<Model>(OutputVector{result_node}, ParameterVector{indices});
        abs_threshold = (out_prec == element::f32) ? 1e-4f : 2e-2f;
    }

    void check_results() {
        const auto& [weight_prec, scale_out, with_zp, group_size] = GetParam();
        const auto& [scale_prec, out_prec] = scale_out;
        (void)with_zp;
        (void)group_size;

        const auto runtime_model = compiledModel.get_runtime_model();
        std::shared_ptr<const Node> gather_node;
        size_t convert_count = 0;

        for (const auto& node : runtime_model->get_ordered_ops()) {
            const auto layer_type = node->get_rt_info().at(exec_model_info::LAYER_TYPE).as<std::string>();
            if (layer_type == "Gather") {
                gather_node = node;
            } else if (layer_type == "Convert") {
                ++convert_count;
            }
        }

        ASSERT_NE(gather_node, nullptr) << "Expected Gather node in CPU runtime model";
        ASSERT_GE(gather_node->get_input_size(), 4U) << "Expected GatherCompressed (>= 4 inputs)";
        EXPECT_EQ(gather_node->get_input_element_type(0), weight_prec);
        EXPECT_EQ(gather_node->get_input_element_type(3), scale_prec)
            << "Non-scalar low-precision scale constant should remain unexpanded";
        EXPECT_EQ(gather_node->get_output_element_type(0), out_prec)
            << "Trailing Convert should be fused into GatherCompressed";
        EXPECT_EQ(convert_count, 0U) << "No standalone Convert should remain around GatherCompressed";
    }

    static constexpr int32_t kRows = 24;
    static constexpr int32_t kCols = 32;
};

// The f16/bf16 scale and output cases use portable software conversion in GatherCompressed, so they do not
// require native BF16 hardware support; the generic name-based bf16 skip in skip_tests_config.cpp excludes
// this suite so the cases run by default on every platform.
TEST_P(GatherCompressedLowPrecisionScaleTest, CompareWithRefsAndVerifyUnexpandedScale) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()
    run();
    check_results();
}

INSTANTIATE_TEST_SUITE_P(
    smoke_GatherCompressedLowPrecisionScale,
    GatherCompressedLowPrecisionScaleTest,
    testing::Combine(testing::Values(element::i8, element::u8, element::i4, element::u4, element::u3),
                     testing::Values(std::make_pair(element::f16, element::f32),
                                     std::make_pair(element::f16, element::f16),
                                     std::make_pair(element::bf16, element::f32),
                                     std::make_pair(element::bf16, element::bf16)),
                     testing::Values(false, true),
                     testing::Values(-1, 16)),
    GatherCompressedLowPrecisionScaleTest::getTestCaseName);

TEST(smoke_GatherLargeTablePrefetch, CompressedI8WithF16ScaleColdAndWarm) {
    constexpr size_t kRows = 532480;  // 65 MiB of i8 weights (> 64 MiB prefetch threshold)
    constexpr size_t kCols = 128;

    Tensor weights_tensor(element::i8, Shape{kRows, kCols});
    auto* w_ptr = weights_tensor.data<int8_t>();
    for (size_t r = 0; r < kRows; ++r) {
        const int8_t base = static_cast<int8_t>(static_cast<int>((r * 37U) % 241U) - 120);
        for (size_t c = 0; c < kCols; ++c) {
            w_ptr[r * kCols + c] = static_cast<int8_t>(base + static_cast<int8_t>(c % 5));
        }
    }

    Tensor scale_tensor(element::f16, Shape{kRows, 1});
    auto* s_ptr = scale_tensor.data<float16>();
    for (size_t r = 0; r < kRows; ++r) {
        s_ptr[r] = float16(0.01f + static_cast<float>(r % 64) * 0.005f);
    }

    auto weights = std::make_shared<op::v0::Constant>(weights_tensor);
    auto scales = std::make_shared<op::v0::Constant>(scale_tensor);
    auto w_conv = std::make_shared<op::v0::Convert>(weights, element::f16);
    mark_as_decompression(w_conv);
    auto mul = std::make_shared<op::v1::Multiply>(w_conv, scales);
    auto indices = std::make_shared<op::v0::Parameter>(element::i32, PartialShape{1, -1});
    auto axis = op::v0::Constant::create(element::i32, Shape{1}, {0});
    auto gather = std::make_shared<op::v8::Gather>(mul, indices, axis, 0);
    auto out_conv = std::make_shared<op::v0::Convert>(gather, element::f32);
    auto model = std::make_shared<Model>(OutputVector{out_conv}, ParameterVector{indices});

    Core core;
    auto compiled = core.compile_model(model, utils::DEVICE_CPU);

    const auto runtime_model = compiled.get_runtime_model();
    std::shared_ptr<const Node> gather_node;
    for (const auto& node : runtime_model->get_ordered_ops()) {
        if (node->get_rt_info().at(exec_model_info::LAYER_TYPE).as<std::string>() == "Gather") {
            gather_node = node;
            break;
        }
    }
    ASSERT_NE(gather_node, nullptr);
    ASSERT_GE(gather_node->get_input_size(), 4U);
    EXPECT_EQ(gather_node->get_input_element_type(3), element::f16);
    EXPECT_EQ(gather_node->get_output_element_type(0), element::f32);

    auto req = compiled.create_infer_request();
    auto verify_indices = [&](const std::vector<int32_t>& idx_vals) {
        Tensor idx_tensor(element::i32, Shape{1, idx_vals.size()});
        std::copy(idx_vals.begin(), idx_vals.end(), idx_tensor.data<int32_t>());
        req.set_input_tensor(idx_tensor);
        req.infer();
        const auto out = req.get_output_tensor();
        ASSERT_EQ(out.get_shape(), (Shape{1, idx_vals.size(), kCols}));
        const auto* out_ptr = out.data<const float>();
        for (size_t i = 0; i < idx_vals.size(); ++i) {
            int64_t r = idx_vals[i];
            if (r < 0) {
                r += static_cast<int64_t>(kRows);
            }
            if (r < 0 || r >= static_cast<int64_t>(kRows)) {
                // Out-of-range Gather indices must produce zeros.
                for (size_t c = 0; c < kCols; ++c) {
                    ASSERT_FLOAT_EQ(out_ptr[i * kCols + c], 0.0f) << "idx=" << i << " col=" << c;
                }
                continue;
            }
            const float sc = static_cast<float>(s_ptr[r]);
            for (size_t c = 0; c < kCols; ++c) {
                const float expected = static_cast<float>(w_ptr[static_cast<size_t>(r) * kCols + c]) * sc;
                ASSERT_FLOAT_EQ(out_ptr[i * kCols + c], expected) << "idx=" << i << " col=" << c;
            }
        }
    };

    // Small decode-sized batch
    std::vector<int32_t> small_idx(32);
    for (size_t i = 0; i < small_idx.size(); ++i) {
        small_idx[i] = static_cast<int32_t>((i * 15485863ULL) % kRows);
    }
    small_idx[0] = -1;
    small_idx[1] = static_cast<int32_t>(kRows) + 5;   // out-of-range positive index
    small_idx[2] = -static_cast<int32_t>(kRows) - 9;  // out-of-range negative index
    verify_indices(small_idx);

    // Large batch (>= 512 indices, parallel deduplicated prefetch + warm repeat)
    std::vector<int32_t> large_idx(1024);
    for (size_t i = 0; i < large_idx.size(); ++i) {
        large_idx[i] =
            (i % 17 == 0) ? -static_cast<int32_t>((i % 100) + 1) : static_cast<int32_t>(((i % 256) * 2069ULL) % kRows);
    }
    large_idx[1] = static_cast<int32_t>(kRows) + 3;   // out-of-range positive index in a prefetched wave
    large_idx[2] = -static_cast<int32_t>(kRows) - 4;  // out-of-range negative index in a prefetched wave
    verify_indices(large_idx);                        // first pass
    verify_indices(large_idx);                        // warm pass
}

TEST(smoke_GatherLargeTablePrefetch, UncompressedF16TableColdAndWarm) {
    constexpr size_t kRows = 266240;  // 65 MiB of f16 weights (> 64 MiB prefetch threshold)
    constexpr size_t kCols = 128;

    Tensor weights_tensor(element::f16, Shape{kRows, kCols});
    auto* w_ptr = weights_tensor.data<float16>();
    for (size_t r = 0; r < kRows; ++r) {
        const float16 v = float16(static_cast<float>(static_cast<int>(r % 128) - 64) * 0.25f);
        for (size_t c = 0; c < kCols; ++c) {
            w_ptr[r * kCols + c] = v;
        }
    }

    auto weights = std::make_shared<op::v0::Constant>(weights_tensor);
    auto indices = std::make_shared<op::v0::Parameter>(element::i32, PartialShape{1, -1});
    auto axis = op::v0::Constant::create(element::i32, Shape{1}, {0});
    auto gather = std::make_shared<op::v8::Gather>(weights, indices, axis, 0);
    auto out_conv = std::make_shared<op::v0::Convert>(gather, element::f32);
    auto model = std::make_shared<Model>(OutputVector{out_conv}, ParameterVector{indices});

    Core core;
    auto compiled = core.compile_model(model, utils::DEVICE_CPU);
    auto req = compiled.create_infer_request();

    std::vector<int32_t> large_idx(1024);
    for (size_t i = 0; i < large_idx.size(); ++i) {
        large_idx[i] = static_cast<int32_t>((i * 1031ULL) % kRows);
    }
    large_idx[0] = -2;
    large_idx[1] = static_cast<int32_t>(kRows) + 3;   // out-of-range positive index
    large_idx[2] = -static_cast<int32_t>(kRows) - 4;  // out-of-range negative index

    for (int pass = 0; pass < 2; ++pass) {
        Tensor idx_tensor(element::i32, Shape{1, large_idx.size()});
        std::copy(large_idx.begin(), large_idx.end(), idx_tensor.data<int32_t>());
        req.set_input_tensor(idx_tensor);
        req.infer();
        const auto out = req.get_output_tensor();
        ASSERT_EQ(out.get_shape(), (Shape{1, large_idx.size(), kCols}));
        const auto* out_ptr = out.data<const float>();
        for (size_t i = 0; i < large_idx.size(); ++i) {
            const int64_t r = large_idx[i] < 0 ? (large_idx[i] + static_cast<int64_t>(kRows)) : large_idx[i];
            if (r < 0 || r >= static_cast<int64_t>(kRows)) {
                for (size_t c = 0; c < kCols; ++c) {
                    ASSERT_FLOAT_EQ(out_ptr[i * kCols + c], 0.0f) << "pass=" << pass << " idx=" << i << " col=" << c;
                }
                continue;
            }
            const float expected = static_cast<float>(w_ptr[static_cast<size_t>(r) * kCols]);
            for (size_t c = 0; c < kCols; ++c) {
                ASSERT_FLOAT_EQ(out_ptr[i * kCols + c], expected) << "pass=" << pass << " idx=" << i << " col=" << c;
            }
        }
    }
}

TEST(smoke_GatherLargeTablePrefetch, BatchedFP32MultiBatch) {
    constexpr size_t kBatches = 256;
    constexpr size_t kAxisDim = 2048;
    constexpr size_t kCols = 32;  // 256 * 2048 * 32 * 4B = 64 MiB (execReference on x86_64 and ARM64)
    constexpr size_t kIndicesPerBatch = 4;

    Tensor data_tensor(element::f32, Shape{kBatches, kAxisDim, kCols});
    auto* data_ptr = data_tensor.data<float>();
    for (size_t b = 0; b < kBatches; ++b) {
        for (size_t r = 0; r < kAxisDim; ++r) {
            const float base = static_cast<float>(static_cast<int>((b * 13U + r * 7U) % 256U) - 128) * 0.125f;
            for (size_t c = 0; c < kCols; ++c) {
                data_ptr[(b * kAxisDim + r) * kCols + c] = base + static_cast<float>(c) * 0.01f;
            }
        }
    }

    auto data = std::make_shared<op::v0::Constant>(data_tensor);
    auto indices = std::make_shared<op::v0::Parameter>(element::i32, Shape{kBatches, kIndicesPerBatch});
    auto axis = op::v0::Constant::create(element::i32, Shape{1}, {1});
    auto gather = std::make_shared<op::v8::Gather>(data, indices, axis, 1);
    auto model = std::make_shared<Model>(OutputVector{gather}, ParameterVector{indices});

    Core core;
    auto compiled = core.compile_model(model, utils::DEVICE_CPU);
    auto req = compiled.create_infer_request();

    Tensor idx_tensor(element::i32, Shape{kBatches, kIndicesPerBatch});
    auto* idx_ptr = idx_tensor.data<int32_t>();
    for (size_t b = 0; b < kBatches; ++b) {
        idx_ptr[b * kIndicesPerBatch + 0] = static_cast<int32_t>((b * 31U) % kAxisDim);
        idx_ptr[b * kIndicesPerBatch + 1] = -static_cast<int32_t>((b % 17U) + 1U);
        idx_ptr[b * kIndicesPerBatch + 2] =
            (b % 16U == 0U) ? static_cast<int32_t>(kAxisDim) + 2 : static_cast<int32_t>((b * 97U + 5U) % kAxisDim);
        idx_ptr[b * kIndicesPerBatch + 3] =
            (b % 32U == 0U) ? -static_cast<int32_t>(kAxisDim) - 3 : static_cast<int32_t>((b * 53U + 11U) % kAxisDim);
    }

    for (int pass = 0; pass < 2; ++pass) {
        req.set_input_tensor(idx_tensor);
        req.infer();
        const auto out = req.get_output_tensor();
        ASSERT_EQ(out.get_shape(), (Shape{kBatches, kIndicesPerBatch, kCols}));
        const auto* out_ptr = out.data<const float>();
        for (size_t b = 0; b < kBatches; ++b) {
            for (size_t j = 0; j < kIndicesPerBatch; ++j) {
                int64_t r = idx_ptr[b * kIndicesPerBatch + j];
                if (r < 0) {
                    r += static_cast<int64_t>(kAxisDim);
                }
                const size_t out_off = (b * kIndicesPerBatch + j) * kCols;
                if (r < 0 || r >= static_cast<int64_t>(kAxisDim)) {
                    for (size_t c = 0; c < kCols; ++c) {
                        ASSERT_FLOAT_EQ(out_ptr[out_off + c], 0.0f) << "pass=" << pass << " b=" << b << " j=" << j;
                    }
                    continue;
                }
                const size_t src_off = (b * kAxisDim + static_cast<size_t>(r)) * kCols;
                for (size_t c = 0; c < kCols; ++c) {
                    ASSERT_FLOAT_EQ(out_ptr[out_off + c], data_ptr[src_off + c])
                        << "pass=" << pass << " b=" << b << " j=" << j << " c=" << c;
                }
            }
        }
    }
}

#if defined(__linux__)
class ScopedFd {
public:
    ScopedFd() = default;
    explicit ScopedFd(int fd) noexcept : m_fd(fd) {}
    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;
    ScopedFd(ScopedFd&& other) noexcept : m_fd(std::exchange(other.m_fd, -1)) {}
    ScopedFd& operator=(ScopedFd&& other) noexcept {
        if (this != &other) {
            reset();
            m_fd = std::exchange(other.m_fd, -1);
        }
        return *this;
    }
    ~ScopedFd() {
        reset();
    }

    [[nodiscard]] int get() const noexcept {
        return m_fd;
    }

    [[nodiscard]] bool valid() const noexcept {
        return m_fd >= 0;
    }

    [[nodiscard]] int close() noexcept {
        if (m_fd < 0) {
            return 0;
        }
        const int fd = std::exchange(m_fd, -1);
        return ::close(fd);
    }

    void reset(int fd = -1) noexcept {
        if (m_fd >= 0) {
            ::close(m_fd);
        }
        m_fd = fd;
    }

private:
    int m_fd = -1;
};

struct ColdFileMapping {
    std::string path;
    ScopedFd fd;
    void* data = nullptr;
    size_t bytes = 0;

    ColdFileMapping() = default;
    ColdFileMapping(const ColdFileMapping&) = delete;
    ColdFileMapping& operator=(const ColdFileMapping&) = delete;
    ColdFileMapping(ColdFileMapping&&) = delete;
    ColdFileMapping& operator=(ColdFileMapping&&) = delete;
    ~ColdFileMapping() {
        if (data != nullptr && data != MAP_FAILED) {
            ::munmap(data, bytes);
        }
        fd.reset();
        if (!path.empty()) {
            std::remove(path.c_str());
        }
    }
};

enum class ColdTableScenario {
    LargeI8Weights,
    LargeF16ScalesWithSmallU4Weights,
};

struct ColdRunHooks {
    // Called after cold mapping is verified non-resident and before model compilation/inference.
    // Returns false if execution should stop early (e.g., child requested skip).
    std::function<bool(uint64_t cold_start, uint64_t cold_end)> on_cold_mapping_ready;
    std::function<void()> on_eviction_unavailable;
    std::function<void()> on_before_infer;
    std::function<void()> on_after_infer;
    std::function<void()> on_done;
};

[[nodiscard]] bool has_madv_random_vmflag(const void* target_ptr) {
    std::ifstream smaps("/proc/self/smaps");
    std::string line;
    bool in_region = false;
    const uintptr_t target = reinterpret_cast<uintptr_t>(target_ptr);
    auto is_hex_token = [](const std::string& token) {
        return !token.empty() && token.size() <= 16 && std::all_of(token.begin(), token.end(), [](char ch) {
            return std::isxdigit(static_cast<unsigned char>(ch)) != 0;
        });
    };
    while (std::getline(smaps, line)) {
        const auto dash = line.find('-');
        const auto space = line.find(' ');
        if (dash != std::string::npos && space != std::string::npos && dash < space &&
            is_hex_token(line.substr(0, dash)) && is_hex_token(line.substr(dash + 1, space - dash - 1))) {
            const uintptr_t start = std::stoull(line.substr(0, dash), nullptr, 16);
            const uintptr_t end = std::stoull(line.substr(dash + 1, space - dash - 1), nullptr, 16);
            in_region = (start <= target && target < end);
            continue;
        }
        if (in_region && line.rfind("VmFlags:", 0) == 0) {
            std::istringstream flags(line.substr(8));
            std::string flag;
            while (flags >> flag) {
                if (flag == "rr") {
                    return true;
                }
            }
            break;
        }
    }
    return false;
}

void write_all_or_assert(int fd, const void* buf, size_t bytes, const std::string& path) {
    const char* ptr = static_cast<const char*>(buf);
    size_t left = bytes;
    while (left > 0U) {
        const ssize_t written = ::write(fd, ptr, left);
        if (written < 0 && errno == EINTR) {
            continue;
        }
        ASSERT_GT(written, 0) << "write failed for " << path;
        ptr += written;
        left -= static_cast<size_t>(written);
    }
}

void run_file_backed_cold_body(ColdTableScenario scenario, const ColdRunHooks* hooks) {
    constexpr size_t kCols = 128;
    const size_t kRows = (scenario == ColdTableScenario::LargeI8Weights) ? 532480U : 266240U;
    // Both scenarios map a 65 MiB (> 64 MiB threshold) file-backed table:
    //  - LargeI8Weights: 65 MiB i8 weights + ~1 MiB f16 scales.
    //  - LargeF16ScalesWithSmallU4Weights: 16.25 MiB u4 weights (< 64 MiB) + 65 MiB f16 scales (>= 64 MiB).
    const size_t kFileBytes =
        (scenario == ColdTableScenario::LargeI8Weights) ? (kRows * kCols) : (kRows * kCols * sizeof(float16));

    ColdFileMapping cold;
    cold.path =
        ov::test::utils::generateTestFilePrefix() +
        (scenario == ColdTableScenario::LargeI8Weights ? "_gather_large_weights.bin" : "_gather_large_scales.bin");

    {
        ScopedFd write_fd(::open(cold.path.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0644));
        ASSERT_TRUE(write_fd.valid()) << "open failed for " << cold.path;

        if (scenario == ColdTableScenario::LargeI8Weights) {
            std::vector<int8_t> chunk(1024 * kCols);
            for (size_t r0 = 0; r0 < kRows; r0 += 1024) {
                for (size_t r = 0; r < 1024; ++r) {
                    const int8_t base = static_cast<int8_t>(static_cast<int>(((r0 + r) * 37U) % 241U) - 120);
                    for (size_t c = 0; c < kCols; ++c) {
                        chunk[r * kCols + c] = static_cast<int8_t>(base + static_cast<int>(c % 5));
                    }
                }
                write_all_or_assert(write_fd.get(), chunk.data(), chunk.size(), cold.path);
                if (testing::Test::HasFatalFailure()) {
                    return;
                }
            }
        } else {
            std::vector<float16> chunk(1024 * kCols);
            for (size_t r0 = 0; r0 < kRows; r0 += 1024) {
                for (size_t r = 0; r < 1024; ++r) {
                    for (size_t c = 0; c < kCols; ++c) {
                        chunk[r * kCols + c] = float16(0.01f + static_cast<float>((r0 + r + c) % 64U) * 0.005f);
                    }
                }
                write_all_or_assert(write_fd.get(), chunk.data(), chunk.size() * sizeof(float16), cold.path);
                if (testing::Test::HasFatalFailure()) {
                    return;
                }
            }
        }
        ASSERT_EQ(::fsync(write_fd.get()), 0);
        ASSERT_EQ(write_fd.close(), 0);
    }

    cold.fd.reset(::open(cold.path.c_str(), O_RDONLY | O_CLOEXEC));
    ASSERT_TRUE(cold.fd.valid());
    // Evict the just-written pages so the mapping starts genuinely cold.
    ASSERT_EQ(::posix_fadvise(cold.fd.get(), 0, 0, POSIX_FADV_DONTNEED), 0);
    void* mapped = ::mmap(nullptr, kFileBytes, PROT_READ, MAP_PRIVATE, cold.fd.get(), 0);
    ASSERT_NE(mapped, MAP_FAILED) << "mmap failed for " << cold.path;
    cold.data = mapped;
    cold.bytes = kFileBytes;

    std::vector<int32_t> large_idx(1024);
    for (size_t i = 0; i < large_idx.size(); ++i) {
        large_idx[i] = static_cast<int32_t>((i * 1031ULL) % kRows);
    }

    const long ps_raw = ::sysconf(_SC_PAGESIZE);
    ASSERT_GT(ps_raw, 0);
    const size_t ps = static_cast<size_t>(ps_raw);
    const uintptr_t ps_mask = ~(ps - 1U);
    const size_t row_bytes = (scenario == ColdTableScenario::LargeI8Weights) ? kCols : (kCols * sizeof(float16));
    const auto* cold_bytes = static_cast<const uint8_t*>(cold.data);
    auto page_resident = [&](size_t row) {
        unsigned char vec = 0;
        const uintptr_t addr = reinterpret_cast<uintptr_t>(cold_bytes + row * row_bytes) & ps_mask;
        return ::mincore(reinterpret_cast<void*>(addr), ps, &vec) == 0 && (vec & 1U) != 0U;
    };

    size_t sampled = 0;
    size_t resident_before = 0;
    for (size_t j = 0; j < large_idx.size(); j += 32) {
        ++sampled;
        if (page_resident(static_cast<size_t>(large_idx[j]))) {
            ++resident_before;
        }
    }
    if (resident_before == sampled) {
        if (hooks != nullptr && hooks->on_eviction_unavailable) {
            hooks->on_eviction_unavailable();
        } else {
            GTEST_SKIP() << "Page-cache eviction unavailable; cannot exercise the cold-table prefetch path";
        }
        return;
    }

    const uint64_t cold_start = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(cold.data));
    const uint64_t cold_end = cold_start + static_cast<uint64_t>(cold.bytes);
    if (hooks != nullptr && hooks->on_cold_mapping_ready && !hooks->on_cold_mapping_ready(cold_start, cold_end)) {
        return;
    }

    Tensor weights_tensor;
    Tensor scale_tensor;
    if (scenario == ColdTableScenario::LargeI8Weights) {
        scale_tensor = Tensor(element::f16, Shape{kRows, 1});
        auto* s_ptr = scale_tensor.data<float16>();
        for (size_t r = 0; r < kRows; ++r) {
            s_ptr[r] = float16(0.01f + static_cast<float>(r % 64) * 0.005f);
        }
        // Wraps the file-backed mapping without copying; Constant keeps the tensor alive.
        weights_tensor = Tensor(element::i8, Shape{kRows, kCols}, cold.data);
    } else {
        weights_tensor = Tensor(element::u4, Shape{kRows, kCols});
        auto* w_bytes = static_cast<uint8_t*>(weights_tensor.data());
        for (size_t r = 0; r < kRows; ++r) {
            for (size_t p = 0; p < kCols / 2U; ++p) {
                const uint8_t lo = static_cast<uint8_t>((r * 7U + 2U * p) % 16U);
                const uint8_t hi = static_cast<uint8_t>((r * 7U + 2U * p + 1U) % 16U);
                w_bytes[r * (kCols / 2U) + p] = static_cast<uint8_t>(lo | (hi << 4U));
            }
        }
        // Wraps the 65 MiB file-backed scale mapping without copying; weights stay at 16.25 MiB (< 64 MiB).
        scale_tensor = Tensor(element::f16, Shape{kRows, kCols}, cold.data);
    }

    auto weights = std::make_shared<op::v0::Constant>(weights_tensor);
    auto scales = std::make_shared<op::v0::Constant>(scale_tensor);
    auto w_conv = std::make_shared<op::v0::Convert>(weights, element::f16);
    mark_as_decompression(w_conv);
    auto mul = std::make_shared<op::v1::Multiply>(w_conv, scales);
    auto indices = std::make_shared<op::v0::Parameter>(element::i32, PartialShape{1, -1});
    auto axis = op::v0::Constant::create(element::i32, Shape{1}, {0});
    auto gather = std::make_shared<op::v8::Gather>(mul, indices, axis, 0);
    auto out_conv = std::make_shared<op::v0::Convert>(gather, element::f32);
    auto model = std::make_shared<Model>(OutputVector{out_conv}, ParameterVector{indices});

    Core core;
    auto compiled = core.compile_model(model, utils::DEVICE_CPU);

    const auto runtime_model = compiled.get_runtime_model();
    std::shared_ptr<const Node> gather_node;
    for (const auto& node : runtime_model->get_ordered_ops()) {
        if (node->get_rt_info().at(exec_model_info::LAYER_TYPE).as<std::string>() == "Gather") {
            gather_node = node;
            break;
        }
    }
    ASSERT_NE(gather_node, nullptr);
    ASSERT_GE(gather_node->get_input_size(), 4U);
    EXPECT_EQ(gather_node->get_input_element_type(0),
              scenario == ColdTableScenario::LargeI8Weights ? element::i8 : element::u4);
    EXPECT_EQ(gather_node->get_input_element_type(3), element::f16);
    EXPECT_EQ(gather_node->get_output_element_type(0), element::f32);

    auto req = compiled.create_infer_request();
    Tensor idx_tensor(element::i32, Shape{1, large_idx.size()});
    std::copy(large_idx.begin(), large_idx.end(), idx_tensor.data<int32_t>());
    req.set_input_tensor(idx_tensor);

    if (hooks != nullptr && hooks->on_before_infer) {
        hooks->on_before_infer();
    }
    req.infer();
    if (hooks != nullptr && hooks->on_after_infer) {
        hooks->on_after_infer();
    }

    const auto out = req.get_output_tensor();
    ASSERT_EQ(out.get_shape(), (Shape{1, large_idx.size(), kCols}));
    const auto* out_ptr = out.data<const float>();
    if (scenario == ColdTableScenario::LargeI8Weights) {
        const auto* w_ptr = static_cast<const int8_t*>(cold.data);
        const auto* s_ptr = scale_tensor.data<const float16>();
        for (size_t i = 0; i < large_idx.size(); ++i) {
            const size_t r = static_cast<size_t>(large_idx[i]);
            const float sc = static_cast<float>(s_ptr[r]);
            for (size_t c = 0; c < kCols; ++c) {
                const float expected = static_cast<float>(w_ptr[r * kCols + c]) * sc;
                ASSERT_FLOAT_EQ(out_ptr[i * kCols + c], expected) << "idx=" << i << " col=" << c;
            }
        }
    } else {
        const auto* s_ptr = static_cast<const float16*>(cold.data);
        for (size_t i = 0; i < large_idx.size(); ++i) {
            const size_t r = static_cast<size_t>(large_idx[i]);
            for (size_t c = 0; c < kCols; ++c) {
                const uint8_t w_val = static_cast<uint8_t>((r * 7U + c) % 16U);
                const float expected = static_cast<float>(w_val) * static_cast<float>(s_ptr[r * kCols + c]);
                ASSERT_FLOAT_EQ(out_ptr[i * kCols + c], expected) << "idx=" << i << " col=" << c;
            }
        }
    }

    EXPECT_TRUE(has_madv_random_vmflag(cold.data))
        << "Expected MADV_RANDOM ('rr') on the >= 64 MiB file-backed mapping";

    if (hooks != nullptr && hooks->on_done) {
        hooks->on_done();
    }
}

#    if OV_TEST_HAS_SECCOMP_UNOTIFY
constexpr std::string_view kColdPrefetchSockEnv = "OV_GATHER_PREFETCH_TEST_SOCK";

class ScopedChild {
public:
    explicit ScopedChild(pid_t pid) noexcept : m_pid(pid) {}
    ScopedChild(const ScopedChild&) = delete;
    ScopedChild& operator=(const ScopedChild&) = delete;
    ScopedChild(ScopedChild&&) = delete;
    ScopedChild& operator=(ScopedChild&&) = delete;
    ~ScopedChild() {
        if (m_pid > 0) {
            ::kill(m_pid, SIGKILL);
            int status = 0;
            while (::waitpid(m_pid, &status, 0) < 0 && errno == EINTR) {
            }
        }
    }

    [[nodiscard]] int wait() noexcept {
        int status = 0;
        if (m_pid > 0) {
            const pid_t pid = std::exchange(m_pid, -1);
            while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {
            }
        }
        return status;
    }

private:
    pid_t m_pid = -1;
};

enum class ChildPhase : uint32_t {
    Ready = 1,
    ReadyNoSeccomp = 2,
    SkipEviction = 3,
    StartInfer = 4,
    EndInfer = 5,
    Done = 6,
};

struct ChildMsg {
    ChildPhase phase = ChildPhase::Done;
    uint32_t detail = 0;
    uint64_t range_start = 0;
    uint64_t range_end = 0;
};

[[nodiscard]] bool send_child_msg(int sock, ChildMsg msg, int fd_to_send = -1) {
    struct iovec iov {};
    iov.iov_base = &msg;
    iov.iov_len = sizeof(msg);

    alignas(struct cmsghdr) std::array<char, CMSG_SPACE(sizeof(int))> cbuf{};
    struct msghdr hdr {};
    hdr.msg_iov = &iov;
    hdr.msg_iovlen = 1;
    if (fd_to_send >= 0) {
        hdr.msg_control = cbuf.data();
        hdr.msg_controllen = cbuf.size();
        struct cmsghdr* cmsg = CMSG_FIRSTHDR(&hdr);
        if (cmsg == nullptr) {
            return false;
        }
        cmsg->cmsg_level = SOL_SOCKET;
        cmsg->cmsg_type = SCM_RIGHTS;
        cmsg->cmsg_len = CMSG_LEN(sizeof(int));
        std::memcpy(CMSG_DATA(cmsg), &fd_to_send, sizeof(int));
    }

    ssize_t sent = -1;
    do {
        sent = ::sendmsg(sock, &hdr, MSG_NOSIGNAL);
    } while (sent < 0 && errno == EINTR);
    return sent == static_cast<ssize_t>(sizeof(msg));
}

[[nodiscard]] bool recv_child_msg(int sock, ChildMsg& msg, ScopedFd& received_fd) {
    received_fd.reset();
    struct iovec iov {};
    iov.iov_base = &msg;
    iov.iov_len = sizeof(msg);

    alignas(struct cmsghdr) std::array<char, CMSG_SPACE(sizeof(int))> cbuf{};
    struct msghdr hdr {};
    hdr.msg_iov = &iov;
    hdr.msg_iovlen = 1;
    hdr.msg_control = cbuf.data();
    hdr.msg_controllen = cbuf.size();

    ssize_t nread = -1;
    do {
        nread = ::recvmsg(sock, &hdr, MSG_CMSG_CLOEXEC);
    } while (nread < 0 && errno == EINTR);
    if (nread != static_cast<ssize_t>(sizeof(msg))) {
        return false;
    }

    for (struct cmsghdr* cmsg = CMSG_FIRSTHDR(&hdr); cmsg != nullptr; cmsg = CMSG_NXTHDR(&hdr, cmsg)) {
        if (cmsg->cmsg_level == SOL_SOCKET && cmsg->cmsg_type == SCM_RIGHTS &&
            cmsg->cmsg_len >= CMSG_LEN(sizeof(int))) {
            int fd = -1;
            std::memcpy(&fd, CMSG_DATA(cmsg), sizeof(int));
            received_fd.reset(fd);
            break;
        }
    }
    return true;
}

[[nodiscard]] bool send_ack(int sock) {
    const char byte = 1;
    ssize_t sent = -1;
    do {
        sent = ::send(sock, &byte, 1, MSG_NOSIGNAL);
    } while (sent < 0 && errno == EINTR);
    return sent == 1;
}

[[nodiscard]] bool recv_ack(int sock) {
    char byte = 0;
    ssize_t nread = -1;
    do {
        nread = ::recv(sock, &byte, 1, 0);
    } while (nread < 0 && errno == EINTR);
    return nread == 1;
}

[[nodiscard]] std::string read_self_exe_path() {
    std::vector<char> buf(4096);
    for (;;) {
        const ssize_t len = ::readlink("/proc/self/exe", buf.data(), buf.size());
        if (len < 0) {
            return {};
        }
        if (static_cast<size_t>(len) < buf.size()) {
            return std::string(buf.data(), static_cast<size_t>(len));
        }
        buf.resize(buf.size() * 2U);
    }
}

void run_file_backed_cold_child(ColdTableScenario scenario, ScopedFd ctrl_sock) {
    ColdRunHooks hooks;
    hooks.on_eviction_unavailable = [&]() {
        ASSERT_TRUE(send_child_msg(ctrl_sock.get(), ChildMsg{ChildPhase::SkipEviction, 0, 0, 0}));
    };
    hooks.on_cold_mapping_ready = [&](uint64_t cold_start, uint64_t cold_end) -> bool {
        // Install seccomp user-notification filter while still single-threaded so every TBB worker inherits it.
        // If seccomp notifications are unavailable at runtime, continue so numerical and MADV_RANDOM checks still run.
        ScopedFd notify_fd;
        uint32_t seccomp_err = 0;
        if (::prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0) {
            seccomp_err = static_cast<uint32_t>(errno);
        } else {
            auto filter = std::to_array<struct sock_filter>({
                BPF_STMT(BPF_LD | BPF_W | BPF_ABS, static_cast<uint32_t>(offsetof(struct seccomp_data, nr))),
                BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, static_cast<uint32_t>(SYS_madvise), 0, 1),
                BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_USER_NOTIF),
#        if defined(SYS_process_madvise)
                BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, static_cast<uint32_t>(SYS_process_madvise), 0, 1),
                BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_USER_NOTIF),
#        endif
                BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
            });
            struct sock_fprog prog {
                static_cast<unsigned short>(filter.size()), filter.data()
            };
            notify_fd.reset(static_cast<int>(
                ::syscall(SYS_seccomp, SECCOMP_SET_MODE_FILTER, SECCOMP_FILTER_FLAG_NEW_LISTENER, &prog)));
            if (!notify_fd.valid()) {
                seccomp_err = static_cast<uint32_t>(errno);
            }
        }

        if (notify_fd.valid()) {
            if (!send_child_msg(ctrl_sock.get(),
                                ChildMsg{ChildPhase::Ready, 0, cold_start, cold_end},
                                notify_fd.get())) {
                ADD_FAILURE() << "Failed to send Ready handshake to parent";
                return false;
            }
            notify_fd.reset();
        } else {
            if (!send_child_msg(ctrl_sock.get(), ChildMsg{ChildPhase::ReadyNoSeccomp, seccomp_err, 0, 0})) {
                ADD_FAILURE() << "Failed to send ReadyNoSeccomp handshake to parent";
                return false;
            }
        }
        if (!recv_ack(ctrl_sock.get())) {
            ADD_FAILURE() << "Failed to receive Ready ack from parent";
            return false;
        }
        return true;
    };
    hooks.on_before_infer = [&]() {
        ASSERT_TRUE(send_child_msg(ctrl_sock.get(), ChildMsg{ChildPhase::StartInfer, 0, 0, 0}));
        ASSERT_TRUE(recv_ack(ctrl_sock.get()));
    };
    hooks.on_after_infer = [&]() {
        ASSERT_TRUE(send_child_msg(ctrl_sock.get(), ChildMsg{ChildPhase::EndInfer, 0, 0, 0}));
        ASSERT_TRUE(recv_ack(ctrl_sock.get()));
    };
    hooks.on_done = [&]() {
        ASSERT_TRUE(send_child_msg(ctrl_sock.get(), ChildMsg{ChildPhase::Done, 0, 0, 0}));
        ASSERT_TRUE(recv_ack(ctrl_sock.get()));
    };

    run_file_backed_cold_body(scenario, &hooks);
}

void run_file_backed_cold_test(ColdTableScenario scenario, const char* gtest_filter) {
    if (const char* sock_env = std::getenv(kColdPrefetchSockEnv.data()); sock_env != nullptr && *sock_env != '\0') {
        char* end = nullptr;
        const long fd_val = std::strtol(sock_env, &end, 10);
        ASSERT_TRUE(end != sock_env && *end == '\0' && fd_val >= 0 && fd_val <= std::numeric_limits<int>::max())
            << "Invalid control socket fd: " << sock_env;
        run_file_backed_cold_child(scenario, ScopedFd(static_cast<int>(fd_val)));
        return;
    }

    const std::string exe_path = read_self_exe_path();
    ASSERT_FALSE(exe_path.empty()) << "readlink(/proc/self/exe) failed";

    int sv[2] = {-1, -1};
    ASSERT_EQ(::socketpair(AF_UNIX, SOCK_SEQPACKET, 0, sv), 0);
    ScopedFd parent_sock(sv[0]);
    ScopedFd child_sock(sv[1]);
    ASSERT_EQ(::fcntl(parent_sock.get(), F_SETFD, FD_CLOEXEC), 0);

    static constexpr std::array<std::string_view, 9> kStripEnvPrefixes = {
        "OV_GATHER_PREFETCH_TEST_SOCK=",
        "GTEST_TOTAL_SHARDS=",
        "GTEST_SHARD_INDEX=",
        "GTEST_SHARD_STATUS_FILE=",
        "GTEST_OUTPUT=",
        "GTEST_FILTER=",
        "GTEST_REPEAT=",
        "GTEST_SHUFFLE=",
        "GTEST_ALSO_RUN_DISABLED_TESTS=",
    };
    std::vector<std::string> env_storage;
    if (environ != nullptr) {
        for (char** ep = environ; *ep != nullptr; ++ep) {
            const std::string_view entry(*ep);
            const bool strip =
                std::any_of(kStripEnvPrefixes.begin(), kStripEnvPrefixes.end(), [entry](std::string_view prefix) {
                    return entry.rfind(prefix, 0) == 0;
                });
            if (!strip) {
                env_storage.emplace_back(entry);
            }
        }
    }
    env_storage.push_back(std::string(kColdPrefetchSockEnv) + "=" + std::to_string(child_sock.get()));
    std::vector<char*> envp;
    envp.reserve(env_storage.size() + 1U);
    for (auto& entry : env_storage) {
        envp.push_back(entry.data());
    }
    envp.push_back(nullptr);

    std::string exe_arg = exe_path;
    std::string filter_arg = std::string("--gtest_filter=") + gtest_filter;
    std::string color_arg = "--gtest_color=no";
    std::array<char*, 4> argv = {exe_arg.data(), filter_arg.data(), color_arg.data(), nullptr};

    const pid_t pid = ::fork();
    ASSERT_GE(pid, 0) << "fork failed";
    if (pid == 0) {
        // Only async-signal-safe calls between fork() and execve().
        ::execve(exe_path.c_str(), argv.data(), envp.data());
        ::_exit(127);
    }

    ScopedChild child(pid);
    child_sock.reset();

    ChildMsg msg{};
    ScopedFd notify_fd;
    ASSERT_TRUE(recv_child_msg(parent_sock.get(), msg, notify_fd)) << "Child exited before ready handshake";
    if (msg.phase == ChildPhase::SkipEviction) {
        const int skip_status = child.wait();
        EXPECT_TRUE(WIFEXITED(skip_status) && WEXITSTATUS(skip_status) == 0);
        GTEST_SKIP() << "Page-cache eviction unavailable; cannot exercise the cold-table prefetch path";
    }
    if (msg.phase == ChildPhase::ReadyNoSeccomp) {
        ASSERT_TRUE(send_ack(parent_sock.get()));
        bool child_done = false;
        ScopedFd unused_fd;
        while (recv_child_msg(parent_sock.get(), msg, unused_fd)) {
            if (msg.phase == ChildPhase::Done) {
                child_done = true;
            }
            if (!send_ack(parent_sock.get())) {
                break;
            }
            if (child_done) {
                break;
            }
        }
        const int status = child.wait();
        ASSERT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 0)
            << "Cold prefetch child process failed (status=" << status << ")";
        EXPECT_TRUE(child_done) << "Cold prefetch child did not complete all assertions";
        testing::Test::RecordProperty("willneed_syscall_check", "skipped_seccomp_unavailable");
        return;
    }

    ASSERT_EQ(msg.phase, ChildPhase::Ready);
    ASSERT_TRUE(notify_fd.valid());
    const uint64_t cold_start = msg.range_start;
    const uint64_t cold_end = msg.range_end;

    struct seccomp_notif_sizes sizes {};
    ASSERT_EQ(::syscall(SYS_seccomp, SECCOMP_GET_NOTIF_SIZES, 0, &sizes), 0);
    const size_t req_words =
        (std::max<size_t>(sizeof(struct seccomp_notif), sizes.seccomp_notif) + sizeof(uint64_t) - 1U) /
        sizeof(uint64_t);
    const size_t resp_words =
        (std::max<size_t>(sizeof(struct seccomp_notif_resp), sizes.seccomp_notif_resp) + sizeof(uint64_t) - 1U) /
        sizeof(uint64_t);
    std::vector<uint64_t> req_buf(req_words, 0);
    std::vector<uint64_t> resp_buf(resp_words, 0);

    const std::string mem_path = "/proc/" + std::to_string(pid) + "/mem";
    ScopedFd mem_fd(::open(mem_path.c_str(), O_RDONLY | O_CLOEXEC));

    ASSERT_TRUE(send_ack(parent_sock.get()));

    auto overlaps_cold = [cold_start, cold_end](uint64_t addr, uint64_t len) -> bool {
        if (len == 0 || addr > std::numeric_limits<uint64_t>::max() - len) {
            return false;
        }
        const uint64_t end = addr + len;
        return addr < cold_end && end > cold_start;
    };

    bool in_infer = false;
    bool child_done = false;
    size_t verified_process_madvise_willneed_calls = 0;
    size_t verified_madvise_willneed_calls = 0;
    size_t unreadable_process_madvise_willneed_calls = 0;
#        if defined(SYS_process_madvise)
    constexpr uint64_t kChunkIovs = 256U;
    constexpr uint64_t kMaxTotalInspectIovs = 1024U;
    std::array<struct iovec, kChunkIovs> iovs{};
#        endif

    std::array<struct pollfd, 2> pfds{{
        {parent_sock.get(), POLLIN, 0},
        {notify_fd.get(), POLLIN, 0},
    }};

    for (;;) {
        const int pr = ::poll(pfds.data(), pfds.size(), 60000);
        if (pr < 0 && errno == EINTR) {
            continue;
        }
        ASSERT_GT(pr, 0) << "Timed out waiting for cold prefetch child notifications";

        if ((pfds[1].revents & POLLIN) != 0) {
            std::fill(req_buf.begin(), req_buf.end(), 0);
            std::fill(resp_buf.begin(), resp_buf.end(), 0);
            auto* req = reinterpret_cast<struct seccomp_notif*>(req_buf.data());
            auto* resp = reinterpret_cast<struct seccomp_notif_resp*>(resp_buf.data());

            if (::ioctl(notify_fd.get(), SECCOMP_IOCTL_NOTIF_RECV, req) != 0) {
                if (errno != EINTR && errno != ENOENT) {
                    FAIL() << "SECCOMP_IOCTL_NOTIF_RECV failed: errno=" << errno;
                }
            } else {
                if (in_infer) {
                    if (req->data.nr == SYS_madvise && req->data.args[2] == static_cast<uint64_t>(MADV_WILLNEED) &&
                        overlaps_cold(req->data.args[0], req->data.args[1])) {
                        ++verified_madvise_willneed_calls;
                    }
#        if defined(SYS_process_madvise)
                    if (req->data.nr == SYS_process_madvise &&
                        req->data.args[3] == static_cast<uint64_t>(MADV_WILLNEED) && req->data.args[2] > 0) {
                        bool matched_range = false;
                        bool ranges_unreadable = false;
                        if (!mem_fd.valid()) {
                            ranges_unreadable = true;
                        } else {
                            const uint64_t total_iovs = req->data.args[2];
                            const uint64_t inspect_limit = std::min<uint64_t>(total_iovs, kMaxTotalInspectIovs);
                            for (uint64_t base_idx = 0; base_idx < inspect_limit && !matched_range;
                                 base_idx += kChunkIovs) {
                                const size_t chunk =
                                    static_cast<size_t>(std::min<uint64_t>(kChunkIovs, inspect_limit - base_idx));
                                const uint64_t byte_off = base_idx * sizeof(struct iovec);
                                const uint64_t remote_addr = req->data.args[1];
                                if (remote_addr > std::numeric_limits<uint64_t>::max() - byte_off ||
                                    remote_addr + byte_off > static_cast<uint64_t>(std::numeric_limits<off_t>::max())) {
                                    ranges_unreadable = true;
                                    break;
                                }
                                const size_t expected_bytes = chunk * sizeof(struct iovec);
                                ssize_t nread = -1;
                                do {
                                    nread = ::pread(mem_fd.get(),
                                                    iovs.data(),
                                                    expected_bytes,
                                                    static_cast<off_t>(remote_addr + byte_off));
                                } while (nread < 0 && errno == EINTR);
                                if (nread < static_cast<ssize_t>(sizeof(struct iovec)) ||
                                    ::ioctl(notify_fd.get(), SECCOMP_IOCTL_NOTIF_ID_VALID, &req->id) != 0) {
                                    ranges_unreadable = true;
                                    break;
                                }
                                const size_t got = static_cast<size_t>(nread) / sizeof(struct iovec);
                                for (size_t k = 0; k < got; ++k) {
                                    if (overlaps_cold(reinterpret_cast<uintptr_t>(iovs[k].iov_base), iovs[k].iov_len)) {
                                        matched_range = true;
                                        break;
                                    }
                                }
                                if (!matched_range && static_cast<size_t>(nread) < expected_bytes) {
                                    ranges_unreadable = true;
                                    break;
                                }
                            }
                            if (!matched_range && total_iovs > inspect_limit) {
                                ranges_unreadable = true;
                            }
                        }
                        if (matched_range) {
                            ++verified_process_madvise_willneed_calls;
                        } else if (ranges_unreadable) {
                            ++unreadable_process_madvise_willneed_calls;
                        }
                    }
#        endif
                }
                resp->id = req->id;
                resp->flags = SECCOMP_USER_NOTIF_FLAG_CONTINUE;
                if (::ioctl(notify_fd.get(), SECCOMP_IOCTL_NOTIF_SEND, resp) != 0 && errno != ENOENT) {
                    FAIL() << "SECCOMP_IOCTL_NOTIF_SEND failed: errno=" << errno;
                }
            }
        }

        if (pfds[0].fd >= 0 && (pfds[0].revents & POLLIN) != 0) {
            ScopedFd unused_fd;
            if (!recv_child_msg(parent_sock.get(), msg, unused_fd)) {
                pfds[0].fd = -1;
            } else if (msg.phase == ChildPhase::StartInfer) {
                in_infer = true;
                ASSERT_TRUE(send_ack(parent_sock.get()));
            } else if (msg.phase == ChildPhase::EndInfer) {
                in_infer = false;
                ASSERT_TRUE(send_ack(parent_sock.get()));
            } else if (msg.phase == ChildPhase::Done) {
                child_done = true;
                ASSERT_TRUE(send_ack(parent_sock.get()));
            }
        } else if (pfds[0].fd >= 0 && (pfds[0].revents & (POLLHUP | POLLERR)) != 0) {
            pfds[0].fd = -1;
        }

        if ((pfds[1].revents & POLLHUP) != 0 && (pfds[1].revents & POLLIN) == 0) {
            break;
        }
    }

    const int status = child.wait();
    ASSERT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 0)
        << "Cold prefetch child process failed (status=" << status << ")";
    EXPECT_TRUE(child_done) << "Cold prefetch child did not complete all assertions";

    const size_t verified_willneed_calls = verified_process_madvise_willneed_calls + verified_madvise_willneed_calls;
    if (verified_willneed_calls == 0U && unreadable_process_madvise_willneed_calls > 0U) {
        testing::Test::RecordProperty("willneed_syscall_check", "skipped_unreadable_process_madvise_iovecs");
    } else {
        EXPECT_GT(verified_willneed_calls, 0U)
            << "Expected the cold large batch to issue a WILLNEED request overlapping the target mapping via "
               "process_madvise or madvise";
    }
}
#    else
void run_file_backed_cold_test(ColdTableScenario scenario, const char*) {
    run_file_backed_cold_body(scenario, nullptr);
    testing::Test::RecordProperty("willneed_syscall_check", "skipped_missing_seccomp_unotify_headers");
}
#    endif

// File-backed weights that start cold in the page cache: verifies exact numerical output, MADV_RANDOM ('rr'),
// and (when seccomp user notifications are available) verified MADV_WILLNEED overlap for the >= 64 MiB weight mapping.
TEST(smoke_GatherLargeTablePrefetch, FileBackedColdLargeBatch) {
    run_file_backed_cold_test(ColdTableScenario::LargeI8Weights,
                              "smoke_GatherLargeTablePrefetch.FileBackedColdLargeBatch");
}

// File-backed >= 64 MiB f16 scales paired with < 64 MiB u4 weights: verifies independent scale prefetch eligibility,
// exact numerical output, MADV_RANDOM ('rr'), and verified MADV_WILLNEED overlap for the scale mapping.
TEST(smoke_GatherLargeTablePrefetch, FileBackedColdLargeScaleOnly) {
    run_file_backed_cold_test(ColdTableScenario::LargeF16ScalesWithSmallU4Weights,
                              "smoke_GatherLargeTablePrefetch.FileBackedColdLargeScaleOnly");
}
#endif

using GatherCompressedTiedScaleParams = std::tuple<element::Type,  // weights precision
                                                   element::Type,  // scale precision
                                                   bool,           // with zero point
                                                   bool>;          // widening f32 Convert before Gather/MatMul

// Tied embedding and lm_head share one compressed weight: the shared low-precision scale Constant must not be marked
// keep_const_precision, otherwise ConvertPrecision converts the MatMul decompression Multiply operands to f32 while
// leaving the scale f16/bf16 and model compilation fails with mixed input element types.
class GatherCompressedTiedScaleTest : public testing::WithParamInterface<GatherCompressedTiedScaleParams>,
                                      virtual public SubgraphBaseTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<GatherCompressedTiedScaleParams>& obj) {
        const auto& [weight_prec, scale_prec, with_zp, with_f32_convert] = obj.param;
        std::ostringstream result;
        result << "weights=" << weight_prec << "_scale=" << scale_prec << "_zp=" << with_zp
               << "_f32_conv=" << with_f32_convert;
        return result.str();
    }

protected:
    void generate_inputs(const std::vector<Shape>& targetInputStaticShapes) override {
        inputs.clear();
        const auto& model_inputs = function->inputs();
        ov::test::utils::InputGenerateData in_data(0.0, static_cast<uint32_t>(kRows), 1);
        auto tensor = ov::test::utils::create_and_fill_tensor(model_inputs[0].get_element_type(),
                                                              targetInputStaticShapes[0],
                                                              in_data);
        inputs.insert({model_inputs[0].get_node_shared_ptr(), tensor});
    }

    void SetUp() override {
        targetDevice = utils::DEVICE_CPU;
        const auto& [weight_prec, scale_prec, with_zp, with_f32_convert] = GetParam();

        init_input_shapes({{{-1, -1}, {{2, 5}, {3, 4}}}});
        inType = element::i32;
        outType = with_f32_convert ? element::f32 : scale_prec;

        const Shape weight_shape{kRows, kCols};
        const Shape param_shape{kRows, 1};

        ov::test::utils::InputGenerateData weight_gen(0.0, 15U);
        auto weights = std::make_shared<op::v0::Constant>(
            ov::test::utils::create_and_fill_tensor(weight_prec, weight_shape, weight_gen));
        weights->set_friendly_name("Compressed_weights");

        std::shared_ptr<Node> decompressed = std::make_shared<op::v0::Convert>(weights, scale_prec);
        mark_as_decompression(decompressed);

        if (with_zp) {
            ov::test::utils::InputGenerateData zp_gen(0.0, 8U);
            auto zp = std::make_shared<op::v0::Constant>(
                ov::test::utils::create_and_fill_tensor(weight_prec, param_shape, zp_gen));
            auto zp_conv = std::make_shared<op::v0::Convert>(zp, scale_prec);
            mark_as_decompression(zp_conv);
            decompressed = std::make_shared<op::v1::Subtract>(decompressed, zp_conv);
        }

        auto scale_tensor =
            ov::test::utils::create_and_fill_tensor_real_distribution(scale_prec, param_shape, 0.001f, 0.01f, 1);
        auto scale = std::make_shared<op::v0::Constant>(scale_tensor);
        scale->set_friendly_name("Compressed_scales");
        decompressed = std::make_shared<op::v1::Multiply>(decompressed, scale);
        if (with_f32_convert) {
            decompressed = std::make_shared<op::v0::Convert>(decompressed, element::f32);
        }

        auto ids = std::make_shared<op::v0::Parameter>(element::i32, inputDynamicShapes[0]);
        auto axis = op::v0::Constant::create(element::i32, Shape{1}, {0});
        auto gathered = std::make_shared<op::v8::Gather>(decompressed, ids, axis, 0);
        auto act = std::make_shared<op::v0::Tanh>(gathered);
        auto logits = std::make_shared<op::v0::MatMul>(act, decompressed, false, true);
        function = std::make_shared<Model>(OutputVector{logits}, ParameterVector{ids});
        abs_threshold = (scale_prec == element::bf16) ? 2e-2f : 1e-3f;
    }

    static constexpr size_t kRows = 128;
    static constexpr size_t kCols = 64;
};

TEST_P(GatherCompressedTiedScaleTest, CompareWithRefs) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()
    run();
}

INSTANTIATE_TEST_SUITE_P(smoke_GatherCompressedLowPrecisionScale,
                         GatherCompressedTiedScaleTest,
                         testing::Combine(testing::Values(element::u8, element::u4),
                                          testing::Values(element::f16, element::bf16),
                                          testing::Values(false, true),
                                          testing::Values(false, true)),
                         GatherCompressedTiedScaleTest::getTestCaseName);

}  // namespace
}  // namespace ov::test
