// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// UT-3 / UT-4: ve1::SampleScaleAdd (mocks/sample) end-to-end on GPU: requires an Intel GPU and the GPU plugin kernel
// provider support. The operation lives in the sample extension, the shipped library carries the framework only.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <sstream>
#include <string>

#include "openvino/core/except.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convolution.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/variadic_split.hpp"
#include "openvino/runtime/compilation_context.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/internal_properties.hpp"
#include "openvino/runtime/properties.hpp"
#include "test_utils.hpp"

using namespace ov_ext_test;

namespace {

bool has_gpu(ov::Core& core) {
    for (const auto& d : core.get_available_devices()) {
        if (d.rfind("GPU", 0) == 0) {
            return true;
        }
    }
    return false;
}

class SampleScaleAddGpu : public ::testing::Test {
protected:
    void SetUp() override {
        m_core = std::make_unique<ov::Core>();
        if (!has_gpu(*m_core)) {
            GTEST_SKIP() << "No GPU device available";
        }
        m_core->add_extension(sample_library());
    }

    std::shared_ptr<ov::Model> read(const std::shared_ptr<ov::Model>& model) {
        const auto ir = serialize(model);
        return m_core->read_model(ir.xml, ir.weights());
    }

    std::shared_ptr<ov::Model> make_model(ov::element::Type et, const ov::PartialShape& shape, float a, float b) {
        return make_scale_add_model(et, shape, a, b);
    }

    std::unique_ptr<ov::Core> m_core;
};

void check_scale_add(ov::InferRequest& req, const ov::Shape& shape, float a, float b, float tol) {
    ov::Tensor in(ov::element::f32, shape);
    auto* p = in.data<float>();
    for (size_t i = 0; i < in.get_size(); ++i) {
        p[i] = static_cast<float>(i % 17) * 0.25f - 2.0f;
    }
    req.set_input_tensor(in);
    req.infer();
    auto out = req.get_output_tensor();
    ASSERT_EQ(out.get_shape(), shape);
    const auto* o = out.data<float>();
    for (size_t i = 0; i < in.get_size(); ++i) {
        ASSERT_NEAR(o[i], p[i] * a + b, tol) << "index " << i;
    }
}

// y = x * a + b, either through SampleScaleAdd (created by name) or through standard Multiply + Add
ov::Output<ov::Node> scale_add(bool use_extension, const ov::Output<ov::Node>& x, float a, float b) {
    if (use_extension) {
        return create_op(sample_library(), "SampleScaleAdd", "ve1", {x}, {{"alpha", a}, {"beta", b}})[0];
    }
    auto mul = std::make_shared<ov::op::v1::Multiply>(x, ov::op::v0::Constant::create(ov::element::f32, {}, {a}));
    return std::make_shared<ov::op::v1::Add>(mul, ov::op::v0::Constant::create(ov::element::f32, {}, {b}));
}

std::shared_ptr<ov::Node> conv3x3(const ov::Output<ov::Node>& x, size_t channels, float seed) {
    std::vector<float> w(channels * channels * 9);
    for (size_t i = 0; i < w.size(); ++i) {
        w[i] = std::sin(seed + static_cast<float>(i)) * 0.1f;
    }
    auto weights = ov::op::v0::Constant::create(ov::element::f32, {channels, channels, 3, 3}, w);
    return std::make_shared<ov::op::v1::Convolution>(x,
                                                     weights,
                                                     ov::Strides{1, 1},
                                                     ov::CoordinateDiff{1, 1},
                                                     ov::CoordinateDiff{1, 1},
                                                     ov::Strides{1, 1});
}

// Padded convolutions around SampleScaleAdd: the producer of SampleScaleAdd is shared with a padded convolution and the
// output of SampleScaleAdd feeds a padded convolution. The extension kernel only supports dense tensors.
std::shared_ptr<ov::Model> make_conv_model(const ov::Core* ext_core) {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 8, 16, 16});
    auto relu = std::make_shared<ov::op::v0::Relu>(conv3x3(x, 8, 0.0f));
    auto ext = scale_add(ext_core, relu, 2.0f, 0.5f);
    auto out0 = conv3x3(ext, 8, 1.0f);
    auto out1 = conv3x3(relu, 8, 2.0f);
    return std::make_shared<ov::Model>(ov::OutputVector{out0, out1}, ov::ParameterVector{x});
}

// SampleScaleAdd consumes a dynamic VariadicSplit output (candidate for in-place crop with a padded view).
std::shared_ptr<ov::Model> make_split_model(const ov::Core* ext_core) {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 8, -1, -1});
    auto split =
        std::make_shared<ov::op::v1::VariadicSplit>(x,
                                                    ov::op::v0::Constant::create(ov::element::i64, {}, {1}),
                                                    ov::op::v0::Constant::create(ov::element::i64, {2}, {3, 5}));
    auto ext0 = scale_add(ext_core, split->output(0), 2.0f, 0.5f);
    auto ext1 = scale_add(ext_core, split->output(1), -1.0f, 3.0f);
    return std::make_shared<ov::Model>(ov::OutputVector{ext0, ext1}, ov::ParameterVector{x});
}

// A dynamic VariadicSplit along the feature axis into size-1 slices, each squeezed by a Reshape (the pattern whose
// in-place crop propagates a padded view through the Reshape) before it feeds SampleScaleAdd.
std::shared_ptr<ov::Model> make_split_reshape_model(const ov::Core* ext_core) {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 3, 4, 8});
    auto split =
        std::make_shared<ov::op::v1::VariadicSplit>(x,
                                                    ov::op::v0::Constant::create(ov::element::i64, {}, {1}),
                                                    ov::op::v0::Constant::create(ov::element::i64, {3}, {1, 1, 1}));
    ov::OutputVector outputs;
    for (size_t i = 0; i < 3; ++i) {
        auto squeezed = std::make_shared<ov::op::v1::Reshape>(
            split->output(i),
            ov::op::v0::Constant::create(ov::element::i64, {3}, std::vector<int64_t>{0, 4, 8}),
            true);
        outputs.push_back(scale_add(ext_core, squeezed, 1.0f + static_cast<float>(i), 0.5f));
    }
    return std::make_shared<ov::Model>(outputs, ov::ParameterVector{x});
}

void compare_with_reference(ov::CompiledModel& actual,
                            ov::CompiledModel& expected,
                            const ov::Shape& in_shape,
                            float tol = 1e-3f) {
    ov::Tensor in(ov::element::f32, in_shape);
    auto* p = in.data<float>();
    for (size_t i = 0; i < in.get_size(); ++i) {
        p[i] = std::cos(static_cast<float>(i) * 0.37f);
    }
    auto req = actual.create_infer_request();
    auto ref = expected.create_infer_request();
    req.set_input_tensor(in);
    ref.set_input_tensor(in);
    req.infer();
    ref.infer();
    for (size_t o = 0; o < actual.outputs().size(); ++o) {
        const auto out = req.get_output_tensor(o);
        const auto exp = ref.get_output_tensor(o);
        ASSERT_EQ(out.get_shape(), exp.get_shape()) << "output " << o;
        const auto* a = out.data<float>();
        const auto* e = exp.data<float>();
        for (size_t i = 0; i < out.get_size(); ++i) {
            ASSERT_NEAR(a[i], e[i], tol) << "output " << o << " index " << i;
        }
    }
}

// Relu(x * a + b); SampleScaleAdd (created by name) when ext_core is set, standard operations otherwise. The fused
// operation keeps the name `scale_add` and the Relu the name `relu`.
std::shared_ptr<ov::Model> make_scale_add_relu_model(const ov::Core* ext_core, const ov::PartialShape& shape) {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);
    auto sa = scale_add(ext_core, x, 2.0f, -0.5f);
    sa.get_node()->set_friendly_name("scale_add");
    auto relu = std::make_shared<ov::op::v0::Relu>(sa);
    relu->set_friendly_name("relu");
    return std::make_shared<ov::Model>(ov::OutputVector{relu}, ov::ParameterVector{x});
}

}  // namespace

namespace {

size_t count_layer_type(const ov::CompiledModel& compiled, const std::string& layer_type) {
    size_t n = 0;
    for (const auto& op : compiled.get_runtime_model()->get_ordered_ops()) {
        const auto& rt = op->get_rt_info();
        auto it = rt.find("layerType");
        n += (it != rt.end() && it->second.as<std::string>() == layer_type) ? 1 : 0;
    }
    return n;
}

// Compilation configuration that asks for the plugin passes of the extension.
ov::AnyMap with_extension_passes(ov::element::Type precision = ov::element::f32) {
    return {ov::hint::inference_precision(precision), ov::internal::enable_runtime_extension_passes(true)};
}

// Mul + Add of the fusion pattern of FuseSampleScaleAdd: Multiply(x, 3) + (-0.5), named `mul` and `add`.
std::shared_ptr<ov::Model> make_mul_add_model() {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 3, 8, 8});
    x->set_friendly_name("x");
    auto mul = std::make_shared<ov::op::v1::Multiply>(x, ov::op::v0::Constant::create(ov::element::f32, {}, {3.0f}));
    mul->set_friendly_name("mul");
    auto add = std::make_shared<ov::op::v1::Add>(mul, ov::op::v0::Constant::create(ov::element::f32, {}, {-0.5f}));
    add->set_friendly_name("add");
    return std::make_shared<ov::Model>(ov::OutputVector{add}, ov::ParameterVector{x});
}

// A stable digest of the bytes of a file (FNV-1a 64 over the raw content), so two snapshots compare the blobs themselves
// and not only their sizes and time stamps.
std::string content_hash(const std::filesystem::path& file) {
    std::ifstream in(file, std::ios::binary);
    EXPECT_TRUE(in.is_open()) << "cannot read " << file;
    std::uint64_t hash = 1469598103934665603ull;
    char buffer[4096];
    while (in.read(buffer, sizeof(buffer)) || in.gcount() > 0) {
        for (std::streamsize i = 0; i < in.gcount(); ++i) {
            hash ^= static_cast<unsigned char>(buffer[i]);
            hash *= 1099511628211ull;
        }
    }
    std::ostringstream text;
    text << std::hex << std::setw(16) << std::setfill('0') << hash;
    return text.str();
}

// The compiled blob of a cache directory: the file CacheManager wrote last, with its size, its modification stamp and the
// digest of its content. The file name is the cache key of the compilation, so two snapshots compare the key and the blob.
struct CacheSnapshot {
    std::string name;
    std::uintmax_t bytes = 0;
    std::filesystem::file_time_type modified{};
    std::string content_hash;
};

// The directory also holds the OpenCL kernel caches (*.cl_cache); only the compiled model blob is the subject here.
bool is_model_blob(const std::filesystem::directory_entry& entry) {
    return entry.is_regular_file() && entry.path().extension() == ".blob";
}

CacheSnapshot cache_snapshot(const std::filesystem::path& dir) {
    CacheSnapshot snapshot;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(dir)) {
        if (!is_model_blob(entry)) {
            continue;
        }
        const auto modified = std::filesystem::last_write_time(entry.path());
        if (snapshot.name.empty() || modified > snapshot.modified) {
            snapshot.name = entry.path().filename().string();
            snapshot.bytes = std::filesystem::file_size(entry.path());
            snapshot.modified = modified;
        }
    }
    EXPECT_FALSE(snapshot.name.empty()) << "no compiled blob in " << dir;
    if (!snapshot.name.empty()) {
        snapshot.content_hash = content_hash(dir / snapshot.name);
    }
    return snapshot;
}

}  // namespace

TEST_F(SampleScaleAddGpu, StaticFp32) {
    auto model = read(make_model(ov::element::f32, {1, 3, 8, 8}, 2.5f, -1.0f));
    auto compiled = m_core->compile_model(model, "GPU", ov::hint::inference_precision(ov::element::f32));
    auto req = compiled.create_infer_request();
    check_scale_add(req, {1, 3, 8, 8}, 2.5f, -1.0f, 1e-5f);
}

TEST_F(SampleScaleAddGpu, DefaultPrecision) {
    auto model = read(make_model(ov::element::f32, {1, 3, 8, 8}, 2.5f, -1.0f));
    auto compiled = m_core->compile_model(model, "GPU");
    auto req = compiled.create_infer_request();
    check_scale_add(req, {1, 3, 8, 8}, 2.5f, -1.0f, 1e-2f);
}

TEST_F(SampleScaleAddGpu, DynamicShape) {
    auto model = read(make_model(ov::element::f32, {-1, 4, -1, -1}, 0.5f, 3.0f));
    auto compiled = m_core->compile_model(model, "GPU", ov::hint::inference_precision(ov::element::f32));
    auto req = compiled.create_infer_request();
    check_scale_add(req, {1, 4, 5, 6}, 0.5f, 3.0f, 1e-5f);
    check_scale_add(req, {2, 4, 3, 7}, 0.5f, 3.0f, 1e-5f);
}

TEST_F(SampleScaleAddGpu, QueryModel) {
    auto model = read(make_model(ov::element::f32, {1, 3, 8, 8}, 1.0f, 0.0f));
    std::string name;
    for (const auto& op : model->get_ordered_ops()) {
        if (std::string(op->get_type_name()) == "SampleScaleAdd") {
            name = op->get_friendly_name();
        }
    }
    EXPECT_EQ(m_core->query_model(model, "GPU").count(name), 1u);
}

TEST_F(SampleScaleAddGpu, CompiledModelOutlivesCore) {
    auto model = read(make_model(ov::element::f32, {1, 3, 8, 8}, 2.0f, 1.0f));
    auto compiled = m_core->compile_model(model, "GPU", ov::hint::inference_precision(ov::element::f32));
    m_core.reset();
    auto req = compiled.create_infer_request();
    check_scale_add(req, {1, 3, 8, 8}, 2.0f, 1.0f, 1e-5f);
}

TEST_F(SampleScaleAddGpu, ModelCacheRoundTrip) {
    TempDir cache;
    auto model = read(make_model(ov::element::f32, {1, 3, 8, 8}, 2.0f, 1.0f));
    const ov::AnyMap cfg{ov::cache_dir(cache.path().string()), ov::hint::inference_precision(ov::element::f32)};
    {
        auto compiled = m_core->compile_model(model, "GPU", cfg);
        EXPECT_FALSE(compiled.get_property(ov::loaded_from_cache));
    }
    auto compiled = m_core->compile_model(model, "GPU", cfg);
    EXPECT_TRUE(compiled.get_property(ov::loaded_from_cache));
    auto req = compiled.create_infer_request();
    check_scale_add(req, {1, 3, 8, 8}, 2.0f, 1.0f, 1e-5f);
}

// The plugin passes of the extension run only for a compilation that asks for them
// (ov::internal::enable_runtime_extension_passes). A model with standard operations is cached separately with and
// without them, in one Core.
TEST_F(SampleScaleAddGpu, ModelCacheDependsOnEnableRuntimeExtension) {
    TempDir cache;
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 3, 8, 8});
    auto mul = std::make_shared<ov::op::v1::Multiply>(x, ov::op::v0::Constant::create(ov::element::f32, {}, {3.0f}));
    auto add = std::make_shared<ov::op::v1::Add>(mul, ov::op::v0::Constant::create(ov::element::f32, {}, {-0.5f}));
    auto model = std::make_shared<ov::Model>(ov::OutputVector{add}, ov::ParameterVector{x});
    const ov::AnyMap plain_cfg{ov::cache_dir(cache.path().string()), ov::hint::inference_precision(ov::element::f32)};
    const ov::AnyMap ext_cfg{ov::cache_dir(cache.path().string()),
                             ov::hint::inference_precision(ov::element::f32),
                             ov::internal::enable_runtime_extension_passes(true)};

    const auto has_external_op = [](const ov::CompiledModel& compiled) {
        for (const auto& op : compiled.get_runtime_model()->get_ordered_ops()) {
            const auto& rt = op->get_rt_info();
            auto it = rt.find("layerType");
            if (it != rt.end() && it->second.as<std::string>() == "SampleScaleAdd") {
                return true;
            }
        }
        return false;
    };

    {
        auto compiled = m_core->compile_model(model, "GPU", plain_cfg);
        EXPECT_FALSE(compiled.get_property(ov::loaded_from_cache));
        EXPECT_FALSE(has_external_op(compiled));
    }
    {
        auto compiled = m_core->compile_model(model, "GPU", ext_cfg);
        EXPECT_FALSE(compiled.get_property(ov::loaded_from_cache));
        EXPECT_TRUE(has_external_op(compiled));
    }
    {
        auto compiled = m_core->compile_model(model, "GPU", ext_cfg);
        EXPECT_TRUE(compiled.get_property(ov::loaded_from_cache));
        EXPECT_TRUE(has_external_op(compiled));
        auto req = compiled.create_infer_request();
        check_scale_add(req, {1, 3, 8, 8}, 3.0f, -0.5f, 1e-5f);
    }
    {
        auto compiled = m_core->compile_model(model, "GPU", plain_cfg);
        EXPECT_TRUE(compiled.get_property(ov::loaded_from_cache));
        EXPECT_FALSE(has_external_op(compiled));
    }
}

// Extension passes are opt-in per compilation and that opt-in is the only caching property they add: loading an
// extension must not change the cache key of any other compilation.
TEST_F(SampleScaleAddGpu, ExtensionPassesOptInIsTheOnlyCachingProperty) {
    const auto caching = m_core->get_property("GPU", ov::internal::caching_properties);
    const auto opt_in = std::find_if(caching.begin(),
                                     caching.end(),
                                     [](const ov::PropertyName& p) {
                                         return p == ov::internal::enable_runtime_extension_passes.name();
                                     });
    ASSERT_NE(opt_in, caching.end());
    EXPECT_EQ(opt_in->is_mutable(), true);
    const auto fingerprint = std::find_if(caching.begin(),
                                          caching.end(),
                                          [](const ov::PropertyName& p) {
                                              return p == "GPU_EXTENSION_FINGERPRINT";
                                          });
    EXPECT_EQ(fingerprint, caching.end());
}

// UT-4: the GPU plugin pass of the extension fuses Mul+Add only for a compilation that asks for it, on GPU only.
// Both compilations use the same Core, as a pipeline that compiles several models does.
TEST_F(SampleScaleAddGpu, PluginPassIsOptInPerCompilation) {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 3, 8, 8});
    auto mul = std::make_shared<ov::op::v1::Multiply>(x, ov::op::v0::Constant::create(ov::element::f32, {}, {3.0f}));
    auto add = std::make_shared<ov::op::v1::Add>(mul, ov::op::v0::Constant::create(ov::element::f32, {}, {-0.5f}));
    auto model = std::make_shared<ov::Model>(ov::OutputVector{add}, ov::ParameterVector{x});

    auto not_requested = m_core->compile_model(model, "GPU", ov::hint::inference_precision(ov::element::f32));
    EXPECT_EQ(count_layer_type(not_requested, "SampleScaleAdd"), 0u);
    auto plain_req = not_requested.create_infer_request();
    check_scale_add(plain_req, {1, 3, 8, 8}, 3.0f, -0.5f, 1e-5f);

    auto gpu = m_core->compile_model(
        model,
        "GPU",
        {ov::hint::inference_precision(ov::element::f32), ov::internal::enable_runtime_extension_passes(true)});
    // Operations executed by runtime extension kernel providers appear with the type of the extension operation
    EXPECT_EQ(count_layer_type(gpu, "SampleScaleAdd"), 1u);
    auto gpu_req = gpu.create_infer_request();
    check_scale_add(gpu_req, {1, 3, 8, 8}, 3.0f, -0.5f, 1e-5f);

    auto cpu = m_core->compile_model(model, "CPU");
    auto cpu_req = cpu.create_infer_request();
    check_scale_add(cpu_req, {1, 3, 8, 8}, 3.0f, -0.5f, 1e-5f);
}

// Operations of the extension compile without asking for its passes; the passes do not run then.
TEST_F(SampleScaleAddGpu, ExtensionOpsDoNotNeedOptIn) {
    const ov::AnyMap cfg{ov::hint::inference_precision(ov::element::f32)};
    auto actual = m_core->compile_model(make_scale_add_relu_model(m_core.get(), {1, 4, 8, 8}), "GPU", cfg);
    EXPECT_EQ(count_layer_type(actual, "SampleScaleAdd"), 1u);
    EXPECT_GE(count_layer_type(actual, "Activation"), 1u);
    auto expected = m_core->compile_model(make_scale_add_relu_model(nullptr, {1, 4, 8, 8}), "CPU");
    compare_with_reference(actual, expected, {1, 4, 8, 8});
}

// Asking for the extension passes without a loaded extension has no effect on the model (a warning is logged in builds
// with OpenVINO logging enabled).
TEST_F(SampleScaleAddGpu, EnableRuntimeExtensionWithoutExtensionIsNoOp) {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 3, 8, 8});
    auto mul = std::make_shared<ov::op::v1::Multiply>(x, ov::op::v0::Constant::create(ov::element::f32, {}, {3.0f}));
    auto add = std::make_shared<ov::op::v1::Add>(mul, ov::op::v0::Constant::create(ov::element::f32, {}, {-0.5f}));
    auto model = std::make_shared<ov::Model>(ov::OutputVector{add}, ov::ParameterVector{x});

    ov::Core plain;  // no extension loaded
    auto compiled = plain.compile_model(model, "GPU", with_extension_passes());
    EXPECT_EQ(count_layer_type(compiled, "SampleScaleAdd"), 0u);
    auto req = compiled.create_infer_request();
    check_scale_add(req, {1, 3, 8, 8}, 3.0f, -0.5f, 1e-5f);
}

// Padding required by neighbouring OpenCL convolutions must not reach the dense external_op kernel. On devices where
// convolutions run through oneDNN (no padded inputs) the model must still compile and match the reference. The reference
// is the equivalent model of built-in operations on the same device: two independent f32 chains on different devices
// drift apart by more than the extension operation could be held to.
TEST_F(SampleScaleAddGpu, ConvolutionPaddingAroundExtensionOp) {
    const ov::AnyMap cfg{ov::hint::inference_precision(ov::element::f32)};
    auto actual = m_core->compile_model(make_conv_model(m_core.get()), "GPU", cfg);
    auto expected = m_core->compile_model(make_conv_model(nullptr), "GPU", cfg);
    compare_with_reference(actual, expected, {1, 8, 16, 16}, 1e-5f);
}

// Sub-views produced by (runtime) in-place crop optimization must not be passed to the dense external_op kernel.
TEST_F(SampleScaleAddGpu, DynamicSplitFeedsExtensionOp) {
    const ov::AnyMap cfg{ov::hint::inference_precision(ov::element::f32)};
    auto actual = m_core->compile_model(make_split_model(m_core.get()), "GPU", cfg);
    auto expected = m_core->compile_model(make_split_model(nullptr), "CPU");
    compare_with_reference(actual, expected, {1, 8, 5, 7});
    compare_with_reference(actual, expected, {2, 8, 3, 4});
}

// The padded view of an in-place crop must not reach the dense external_op kernel through a Reshape either.
TEST_F(SampleScaleAddGpu, DynamicSplitReshapeFeedsExtensionOp) {
    const ov::AnyMap cfg{ov::hint::inference_precision(ov::element::f32)};
    auto actual = m_core->compile_model(make_split_reshape_model(m_core.get()), "GPU", cfg);
    auto expected = m_core->compile_model(make_split_reshape_model(nullptr), "CPU");
    compare_with_reference(actual, expected, {5, 3, 4, 8});
    compare_with_reference(actual, expected, {2, 3, 4, 8});
}

// PRE_GPU_TRANSFORMATIONS pass FuseSampleScaleAddRelu (registered right after FuseSampleScaleAdd):
// SampleScaleAdd + Relu become one
// external_op.
TEST_F(SampleScaleAddGpu, ReluPassFusesRelu) {
    const auto cfg = with_extension_passes();
    auto actual = m_core->compile_model(make_scale_add_relu_model(m_core.get(), {1, 4, 8, 8}), "GPU", cfg);
    EXPECT_EQ(count_layer_type(actual, "SampleScaleAdd"), 1u);
    EXPECT_EQ(count_layer_type(actual, "Activation"), 0u);
    // The execution graph reports the extension operation with its attributes and the fused operation names.
    bool found = false;
    for (const auto& op : actual.get_runtime_model()->get_ordered_ops()) {
        const auto& rt = op->get_rt_info();
        auto type = rt.find("layerType");
        if (type == rt.end() || type->second.as<std::string>() != "SampleScaleAdd") {
            continue;
        }
        found = true;
        EXPECT_EQ(rt.at("ext_attr.relu").as<std::string>(), "true");
        const auto names = rt.at("originalLayersNames").as<std::string>();
        EXPECT_NE(names.find("scale_add"), std::string::npos) << names;
        EXPECT_NE(names.find("relu"), std::string::npos) << names;
    }
    EXPECT_TRUE(found);
    auto expected = m_core->compile_model(make_scale_add_relu_model(nullptr, {1, 4, 8, 8}), "CPU");
    compare_with_reference(actual, expected, {1, 4, 8, 8});
}

// Both PRE passes in registration order (Mul + Add -> SampleScaleAdd -> + Relu): the chain of the sample binder.
TEST_F(SampleScaleAddGpu, PassesChainInRegistrationOrder) {
    const auto cfg = with_extension_passes();
    auto actual = m_core->compile_model(make_scale_add_relu_model(nullptr, {1, 4, 8, 8}), "GPU", cfg);
    EXPECT_EQ(count_layer_type(actual, "SampleScaleAdd"), 1u);
    EXPECT_EQ(count_layer_type(actual, "Activation"), 0u);
    auto expected = m_core->compile_model(make_scale_add_relu_model(nullptr, {1, 4, 8, 8}), "CPU");
    compare_with_reference(actual, expected, {1, 4, 8, 8});
}

// SampleScaleAdd with two consumers must not absorb the Relu: both outputs stay correct.
TEST_F(SampleScaleAddGpu, ReluNotFusedWhenScaleAddIsShared) {
    const auto make = [](const ov::Core* ext_core) {
        auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 4, 8, 8});
        auto sa = scale_add(ext_core, x, 2.0f, -0.5f);
        auto relu = std::make_shared<ov::op::v0::Relu>(sa);
        return std::make_shared<ov::Model>(ov::OutputVector{relu, sa}, ov::ParameterVector{x});
    };
    const auto cfg = with_extension_passes();
    auto actual = m_core->compile_model(make(m_core.get()), "GPU", cfg);
    EXPECT_EQ(count_layer_type(actual, "SampleScaleAdd"), 1u);
    EXPECT_GE(count_layer_type(actual, "Activation"), 1u);
    auto expected = m_core->compile_model(make(nullptr), "CPU");
    compare_with_reference(actual, expected, {1, 4, 8, 8});
}

TEST_F(SampleScaleAddGpu, FusedReluDynamicShape) {
    const auto cfg = with_extension_passes();
    auto actual = m_core->compile_model(make_scale_add_relu_model(m_core.get(), {-1, 4, -1, -1}), "GPU", cfg);
    auto expected = m_core->compile_model(make_scale_add_relu_model(nullptr, {-1, 4, -1, -1}), "CPU");
    compare_with_reference(actual, expected, {1, 4, 5, 6});
    compare_with_reference(actual, expected, {2, 4, 3, 7});
}

TEST_F(SampleScaleAddGpu, FusedReluFp16) {
    const auto cfg = with_extension_passes(ov::element::f16);
    auto actual = m_core->compile_model(make_scale_add_relu_model(m_core.get(), {1, 4, 8, 8}), "GPU", cfg);
    EXPECT_EQ(count_layer_type(actual, "SampleScaleAdd"), 1u);
    EXPECT_EQ(count_layer_type(actual, "Activation"), 0u);
    auto expected = m_core->compile_model(make_scale_add_relu_model(nullptr, {1, 4, 8, 8}), "CPU");
    compare_with_reference(actual, expected, {1, 4, 8, 8}, 1e-2f);
}

// The relu attribute of the fused operation survives the compiled model export / import.
TEST_F(SampleScaleAddGpu, FusedReluModelCacheRoundTrip) {
    TempDir cache;
    auto cfg = with_extension_passes();
    cfg[ov::cache_dir.name()] = cache.path().string();
    {
        auto compiled = m_core->compile_model(make_scale_add_relu_model(nullptr, {1, 4, 8, 8}), "GPU", cfg);
        EXPECT_FALSE(compiled.get_property(ov::loaded_from_cache));
    }
    auto actual = m_core->compile_model(make_scale_add_relu_model(nullptr, {1, 4, 8, 8}), "GPU", cfg);
    EXPECT_TRUE(actual.get_property(ov::loaded_from_cache));
    auto expected = m_core->compile_model(make_scale_add_relu_model(nullptr, {1, 4, 8, 8}), "CPU");
    compare_with_reference(actual, expected, {1, 4, 8, 8});
}

// The PRE passes of the extension must name the fused operations: query_model reports a pass-transformed node as
// supported under the names it had before the fusion, so both passes copy the runtime info of what they replace
// (ov::copy_runtime_info) as well as the friendly name. The fused graph is observed through the execution graph, where
// the plugin reports the fused operation names it received.
TEST_F(SampleScaleAddGpu, ExtensionPassesPreserveFusedNames) {
    const auto fused_names = [](const ov::CompiledModel& compiled, const std::string& layer_type) {
        std::string names;
        for (const auto& op : compiled.get_runtime_model()->get_ordered_ops()) {
            const auto& rt = op->get_rt_info();
            auto type = rt.find("layerType");
            if (type == rt.end() || type->second.as<std::string>() != layer_type) {
                continue;
            }
            auto original = rt.find("originalLayersNames");
            if (original != rt.end()) {
                names = original->second.as<std::string>();
            }
        }
        return names;
    };

    // FuseSampleScaleAdd: the Multiply and the Add names survive on the fused operation ...
    const auto mul_add = m_core->compile_model(make_mul_add_model(), "GPU", with_extension_passes());
    EXPECT_EQ(count_layer_type(mul_add, "SampleScaleAdd"), 1u);
    const auto mul_add_names = fused_names(mul_add, "SampleScaleAdd");
    EXPECT_NE(mul_add_names.find("mul"), std::string::npos) << mul_add_names;
    EXPECT_NE(mul_add_names.find("add"), std::string::npos) << mul_add_names;

    // ... FuseSampleScaleAddRelu: the SampleScaleAdd and the Relu names survive on the operation it fuses.
    const auto relu_fused =
        m_core->compile_model(make_scale_add_relu_model(nullptr, {1, 4, 8, 8}), "GPU", with_extension_passes());
    EXPECT_EQ(count_layer_type(relu_fused, "SampleScaleAdd"), 1u);
    const auto relu_names = fused_names(relu_fused, "SampleScaleAdd");
    EXPECT_NE(relu_names.find("scale_add"), std::string::npos) << relu_names;
    EXPECT_NE(relu_names.find("relu"), std::string::npos) << relu_names;
}

// query_model of a compilation that asks for the extension passes: the plugin sees the model the PRE passes produce, so
// the fused operations are reported under the names of the standard operations they replace.
TEST_F(SampleScaleAddGpu, QueryModelWithExtensionPassesReportsFusedNames) {
    auto model = make_mul_add_model();
    const ov::AnyMap config = with_extension_passes();
    const auto supported = m_core->query_model(model, "GPU", config);
    EXPECT_EQ(supported.count("mul"), 1u) << "the Multiply fused into SampleScaleAdd is not reported as supported";
    EXPECT_EQ(supported.count("add"), 1u) << "the Add fused into SampleScaleAdd is not reported as supported";
    // Both are reported by the device that runs them, not only present in the map.
    EXPECT_EQ(supported.at("mul").rfind("GPU", 0), 0u) << supported.at("mul");
    EXPECT_EQ(supported.at("add").rfind("GPU", 0), 0u) << supported.at("add");
    EXPECT_EQ(supported.count("x"), 1u);

    // The pass really fused the pair (the fusion is the reason the names have to be preserved).
    auto compiled = m_core->compile_model(model, "GPU", config);
    EXPECT_EQ(count_layer_type(compiled, "SampleScaleAdd"), 1u);
    auto req = compiled.create_infer_request();
    check_scale_add(req, {1, 3, 8, 8}, 3.0f, -0.5f, 1e-5f);
}

// UT-REG order-sensitive cache key (DoD #3): both variants carry the same passes with the opposite registration order, and
// each of them is a separate MODULE with its own extension_name, so both can be loaded in one process. The pass
// fingerprint is a caching property computed by the plugin, so the two variants get distinct cache keys: each variant
// writes its own blob into a shared cache_dir, hits it on reload and never replaces the blob of the other variant.
TEST_F(SampleScaleAddGpu, PassFingerprintVariantCacheIsNotShared) {
    TempDir cache;
    const ov::AnyMap config{ov::cache_dir(cache.path().string()),
                            ov::hint::inference_precision(ov::element::f32),
                            ov::internal::enable_runtime_extension_passes(true)};
    auto model = read(make_mul_add_model());
    const auto count_blobs = [&] {
        size_t files = 0;
        for (const auto& entry : std::filesystem::recursive_directory_iterator(cache.path())) {
            files += is_model_blob(entry) ? 1 : 0;
        }
        return files;
    };
    // A fresh Core per compilation; returns whether the compiled model came from the cache.
    const auto compile_variant = [&](const char* env, const char* default_path) {
        ov::Core core;
        core.add_extension(ov_ext_test::path_from_env_or(env, default_path));
        auto compiled = core.compile_model(model, "GPU", config);
        EXPECT_EQ(count_layer_type(compiled, "SampleScaleAdd"), 1u);
        auto req = compiled.create_infer_request();
        check_scale_add(req, {1, 3, 8, 8}, 3.0f, -0.5f, 1e-5f);
        return compiled.get_property(ov::loaded_from_cache);
    };

    EXPECT_FALSE(compile_variant("OV_EXT_SAMPLE_A_PATH", OV_EXT_SAMPLE_A_PATH));
    const auto blob_a = cache_snapshot(cache.path());
    EXPECT_EQ(count_blobs(), 1u);

    // The ordered pass set of B is another pass set: another cache key, so the blob written by A is not imported.
    EXPECT_FALSE(compile_variant("OV_EXT_SAMPLE_B_PATH", OV_EXT_SAMPLE_B_PATH))
        << "a model optimized by P1 -> P2 was served for a run that registers P2 -> P1";
    EXPECT_EQ(count_blobs(), 2u) << "variant B did not get a cache entry of its own";
    EXPECT_EQ(content_hash(cache.path() / blob_a.name), blob_a.content_hash) << "variant B replaced the blob of variant A";

    // Each variant now hits its own blob, and the reloads leave both blobs in place.
    EXPECT_TRUE(compile_variant("OV_EXT_SAMPLE_A_PATH", OV_EXT_SAMPLE_A_PATH));
    EXPECT_TRUE(compile_variant("OV_EXT_SAMPLE_B_PATH", OV_EXT_SAMPLE_B_PATH));
    EXPECT_EQ(count_blobs(), 2u);
    EXPECT_EQ(content_hash(cache.path() / blob_a.name), blob_a.content_hash) << "variant A's blob changed on reload";
}

// UT-REG zero pollution (DoD #3): with the passes not requested (the default) the cache key of a compilation of a
// standard model is the same whether an extension with passes is loaded or not - same caching property set, same set of
// values of those properties, same compiled cache file name.
TEST_F(SampleScaleAddGpu, ExtensionPassesDoNotPolluteTheCacheKey) {
    const auto caching_properties = [](ov::Core& core) {
        return core.get_property("GPU", ov::internal::caching_properties);
    };
    // The cache key of Core::compile_model: ModelCache::compute_hash(model, path, create_compile_config(device)).
    // create_compile_config reads caching_properties and the current value of every one of them. The device of the
    // compilation ("GPU") answers those properties from its own defaults; the queries below come from a device that
    // needs no driver, so the key can be compared without ordering a real GPU.
    const auto cache_key = [](ov::Core& core, const std::string& device, const std::shared_ptr<ov::Model>& model) {
        std::map<std::string, std::string> caching_config;
        for (const auto& property : core.get_property("GPU", ov::internal::caching_properties)) {
            try {
                caching_config[property] = ov::Any(core.get_property(device, std::string(property))).as<std::string>();
            } catch (const ov::Exception&) {
                // A device-specific metric (architecture, execution units): the value is the same for both Cores.
                caching_config[property] = "<device metric>";
            }
        }
        return ov::ModelCache::compute_hash(model, ov::AnyMap(caching_config.begin(), caching_config.end()));
    };

    ov::Core plain;
    const auto properties_without = caching_properties(plain);
    EXPECT_EQ(std::find_if(properties_without.begin(),
                           properties_without.end(),
                           [](const ov::PropertyName& p) {
                               return p == "GPU_EXTENSION_FINGERPRINT";
                           }),
              properties_without.end())
        << "GPU_EXTENSION_FINGERPRINT is part of the caching properties";

    // A device without a driver answers the (equal) default value of every caching property, so the key depends on the
    // property set and on the defaults of the plugin only - exactly what loading an extension must not change.
    const auto devices = ov::Core{}.get_available_devices();
    const std::string device = devices.empty() ? std::string("CPU") : devices.front();
    const std::string key_without = cache_key(plain, device, make_mul_add_model());

    ov::Core loaded;
    loaded.add_extension(sample_library());

    const auto properties_with = caching_properties(loaded);
    EXPECT_EQ(properties_without, properties_with) << "loading the extension changed the caching property set";
    EXPECT_EQ(std::find_if(properties_with.begin(),
                           properties_with.end(),
                           [](const ov::PropertyName& p) {
                               return p == "GPU_EXTENSION_FINGERPRINT";
                           }),
              properties_with.end());
    EXPECT_EQ(cache_key(loaded, device, make_mul_add_model()), key_without)
        << "loading the extension changed the cache key";

    // The same at the level of the compiled blob: a standard model compiled with the default configuration produces a
    // cache file with the same name and the same content in both Cores. The opt-in is stated explicitly (false) so that
    // the comparison does not depend on the default of the property.
    TempDir cache;
    const ov::AnyMap config{ov::cache_dir(cache.path().string()),
                            ov::hint::inference_precision(ov::element::f32),
                            ov::internal::enable_runtime_extension_passes(false)};
    const auto compile_snapshot = [&](ov::Core& core) {
        const auto model = read(make_mul_add_model());
        auto compiled = core.compile_model(model, "GPU", config);
        EXPECT_FALSE(compiled.get_property(ov::loaded_from_cache));
        EXPECT_EQ(count_layer_type(compiled, "SampleScaleAdd"), 0u) << "the passes ran without being requested";
        return cache_snapshot(cache.path());
    };
    {
        const auto without = compile_snapshot(plain);
        for (const auto& entry : std::filesystem::recursive_directory_iterator(cache.path())) {
            if (entry.is_regular_file()) {
                std::filesystem::remove(entry.path());
            }
        }
        const auto with = compile_snapshot(loaded);
        EXPECT_EQ(without.name, with.name) << "the cache key changed by loading the extension";
        EXPECT_EQ(without.bytes, with.bytes) << "the blob changed by loading the extension";
    }
}
