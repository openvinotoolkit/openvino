// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <filesystem>
#include <numeric>

#include "../src/model_adapter_attribute.hpp"
#include "common_test_utils/file_utils.hpp"
#include "gguf_writer.hpp"
#include "gtest/gtest.h"
#include "openvino/core/so_extension.hpp"
#include "openvino/frontend/gguf/adapt_mmproj_to_genai.hpp"
#include "openvino/frontend/gguf/frontend.hpp"
#include "projector.hpp"

// Link the actual frontend library to exercise the builder API and module-loading boundary.
TEST(GGUFArchitectureLibrary, ExternalModuleMatchesDirectRegistrationAcrossTokenCounts) {
    const auto path =
        std::filesystem::temp_directory_path() / (ov::test::utils::generateTestFilePrefix() + "_projector.gguf");
    struct RemoveFile {
        std::filesystem::path path;
        ~RemoveFile() {
            std::error_code error;
            std::filesystem::remove(path, error);
        }
    } cleanup{path};
    ov_gguf_test::GgufWriter writer;
    writer.kv_str("general.architecture", "example-projector");
    writer.tensor("projection.weight", {2, 3}, {1, 2, 3, 4, 5, 6});
    ASSERT_TRUE(writer.write(path.string()));

    std::shared_ptr<ov::Model> from_library;
    {
        ov::frontend::gguf::FrontEnd frontend;
        const auto library = std::filesystem::path(ov::test::utils::getExecutableDirectory()) / ARCH_EXTENSION_LIBRARY;
        static_cast<ov::frontend::FrontEnd&>(frontend).add_extension(library.string());
        from_library = frontend.convert(frontend.load(path.string()));
    }
    ov::frontend::gguf::FrontEnd direct;
    direct.add_extension(
        std::make_shared<ov::frontend::gguf::ArchitectureExtension>(example::projector_architecture()));
    ASSERT_TRUE(direct.supported(path.string(), ov::frontend::gguf::LoadOptions{true}, false));
    ASSERT_TRUE(direct.load(path.string(), ov::frontend::gguf::LoadOptions{true}, false));
    auto from_definition = direct.convert(direct.load(path.string(), ov::frontend::gguf::LoadOptions{}, false));
    for (size_t tokens : {1u, 3u, 7u}) {
        ov::Tensor data(ov::element::f32, {1, 1, tokens, 2});
        std::iota(data.data<float>(), data.data<float>() + data.get_size(), 1.0f);
        ov::TensorVector a{ov::Tensor(ov::element::f32, {1, 1, tokens, 3})};
        ov::TensorVector b{ov::Tensor(ov::element::f32, {1, 1, tokens, 3})};
        ASSERT_TRUE(from_library->evaluate(a, {data}));
        ASSERT_TRUE(from_definition->evaluate(b, {data}));
        for (size_t t = 0; t < tokens; ++t) {
            for (size_t channel = 0; channel < 3; ++channel) {
                const auto expected = float((2 * t + 1) * (2 * channel + 1) + (2 * t + 2) * (2 * channel + 2));
                EXPECT_FLOAT_EQ(a[0].data<float>()[t * 3 + channel], expected);
                EXPECT_FLOAT_EQ(b[0].data<float>()[t * 3 + channel], expected);
            }
        }
    }
}

TEST(GGUFArchitectureLibrary, ProjectorAdapterRetainsItsLibraryUntilExecutionCompletes) {
    const auto path =
        std::filesystem::temp_directory_path() / (ov::test::utils::generateTestFilePrefix() + "_adapter.gguf");
    struct RemoveFile {
        std::filesystem::path path;
        ~RemoveFile() {
            std::error_code error;
            std::filesystem::remove(path, error);
        }
    } cleanup{path};
    ov_gguf_test::GgufWriter writer;
    writer.kv_str("general.architecture", "clip");
    writer.kv_bool("clip.has_vision_encoder", true);
    writer.kv_str("clip.vision.projector_type", "example-adapter");
    writer.tensor("projection.weight", {2, 3}, {1, 2, 3, 4, 5, 6});
    ASSERT_TRUE(writer.write(path.string()));
    std::shared_ptr<ov::frontend::gguf::ModelAdapter> holder;
    std::shared_ptr<ov::Model> model;
    {
        ov::frontend::gguf::FrontEnd frontend;
        const auto library = std::filesystem::path(ov::test::utils::getExecutableDirectory()) / ARCH_EXTENSION_LIBRARY;
        static_cast<ov::frontend::FrontEnd&>(frontend).add_extension(library.string());
        model = frontend.convert(frontend.load(path.string()));
    }
    holder = ov::frontend::gguf::get_model_adapter(model->get_results().front());
    ASSERT_NE(holder, nullptr);
    ASSERT_FALSE(holder->lifetime.empty());
    std::weak_ptr<ov::Extension> owner = holder->lifetime.front();
    auto extension = std::dynamic_pointer_cast<ov::detail::SOExtension>(holder->lifetime.front());
    ASSERT_NE(extension, nullptr);
    std::weak_ptr<void> library = extension->shared_object();
    extension.reset();
    EXPECT_FALSE(owner.expired());
    using Adapter = ov::frontend::gguf::pass::AdaptMmprojToGenAI;
    Adapter adapter(Adapter::Modality::VISION, Adapter::Layout::VISION_ENCODERS);
    ASSERT_TRUE(adapter.run_on_model(model));
    EXPECT_EQ(adapter.get_vision_models().at("custom_vision"), model);
    EXPECT_EQ(ov::frontend::gguf::get_model_adapter(model->get_results().front()), nullptr);
    holder.reset();
    EXPECT_TRUE(owner.expired());
    EXPECT_FALSE(library.expired());
    for (const size_t tokens : {1u, 3u, 7u}) {
        ov::Tensor input(ov::element::f32, {1, 1, tokens, 2});
        std::iota(input.data<float>(), input.data<float>() + input.get_size(), 1.f);
        ov::TensorVector outputs{ov::Tensor(ov::element::f32, {1, tokens, 3})};
        ASSERT_TRUE(model->evaluate(outputs, {input}));
        for (size_t t = 0; t < tokens; ++t)
            for (size_t c = 0; c < 3; ++c)
                EXPECT_FLOAT_EQ(outputs[0].data<float>()[t * 3 + c],
                                float((2 * t + 1) * (2 * c + 1) + (2 * t + 2) * (2 * c + 2) + 7));
    }
    auto clone = model->clone();
    auto auxiliary = adapter.get_vision_models().at("custom_auxiliary");
    auto self = auxiliary->shared_from_this();
    auto weak = auxiliary->weak_from_this();
    EXPECT_FALSE(auxiliary.owner_before(self));
    EXPECT_FALSE(self.owner_before(auxiliary));
    adapter = Adapter(Adapter::Modality::VISION, Adapter::Layout::VISION_ENCODERS);
    model.reset();
    EXPECT_FALSE(library.expired());
    ov::Tensor input(ov::element::f32, {1, 1, 1, 2});
    input.data<float>()[0] = 1.f;
    input.data<float>()[1] = 2.f;
    for (const auto& retained : {clone, auxiliary}) {
        ov::TensorVector outputs{ov::Tensor(ov::element::f32, {1, 1, 3})};
        ASSERT_TRUE(retained->evaluate(outputs, {input}));
        EXPECT_FLOAT_EQ(outputs[0].data<float>()[0], 12.f);
    }
    clone.reset();
    EXPECT_FALSE(library.expired());
    auxiliary.reset();
    EXPECT_FALSE(library.expired());
    self.reset();
    EXPECT_TRUE(library.expired());
    EXPECT_TRUE(weak.expired());
    weak.reset();
}

TEST(GGUFArchitectureLibrary, RecommendedSamplingIsExposedAsGenerationConfig) {
    const auto path =
        std::filesystem::temp_directory_path() / (ov::test::utils::generateTestFilePrefix() + "_sampling.gguf");
    struct RemoveFile {
        std::filesystem::path path;
        ~RemoveFile() {
            std::error_code error;
            std::filesystem::remove(path, error);
        }
    } cleanup{path};
    ov_gguf_test::GgufWriter writer;
    writer.kv_str("general.architecture", "example-projector");
    writer.kv_i32("general.sampling.top_k", 1000000);
    writer.kv_f32("general.sampling.top_p", 0.95f);
    writer.kv_f32("general.sampling.temp", 0.6f);
    writer.kv_f32("general.sampling.penalty_repeat", 1.1f);
    writer.tensor("projection.weight", {2, 3}, {1, 2, 3, 4, 5, 6});
    ASSERT_TRUE(writer.write(path.string()));

    ov::frontend::gguf::FrontEnd frontend;
    frontend.add_extension(
        std::make_shared<ov::frontend::gguf::ArchitectureExtension>(example::projector_architecture()));
    const auto model = frontend.convert(frontend.load(path.string()));
    const auto config = model->get_rt_info<ov::AnyMap>("generation_config");
    const std::map<std::string, std::string> expected{{"do_sample", "true"},
                                                      {"top_k", "1000000"},
                                                      {"top_p", "0.95"},
                                                      {"temperature", "0.6"},
                                                      {"repetition_penalty", "1.1"}};
    ASSERT_EQ(config.size(), expected.size());
    for (const auto& [name, value] : expected)
        EXPECT_EQ(config.at(name).as<std::string>(), value) << name;
}
