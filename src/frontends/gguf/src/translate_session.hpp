// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <map>
#include <string>

#include "input_model.hpp"
#include "node_context.hpp"
#include "openvino/frontend/extension/decoder_transformation.hpp"
#include "openvino/frontend/gguf/extension/weight_normalization.hpp"

namespace ov::frontend::gguf {

void translate_node(const std::shared_ptr<GgufDecoder>& decoder,
                    std::shared_ptr<TensorMap>& values,
                    const std::unordered_map<std::string, CreatorFunction>& translators,
                    std::map<std::string, std::string>& storage_aliases,
                    const std::shared_ptr<ConstantCache>& constant_cache = {});

class TranslateSession {
public:
    TranslateSession(const frontend::InputModel::Ptr& input_model,
                     const std::unordered_map<std::string, CreatorFunction>& translator_map,
                     const std::vector<DecoderTransformationExtension::Ptr>& transformation_extensions = {},
                     std::shared_ptr<WeightNormalizationExtension> weight_normalization = {});

    std::shared_ptr<Model> get_converted_model();
    std::shared_ptr<Model> translate_graph(const frontend::InputModel::Ptr& input_model);

private:
    std::shared_ptr<Model> assemble_model(const std::shared_ptr<GgufDecoder>& decoder);
    std::shared_ptr<Model> finalize_model(std::shared_ptr<Model> model, const GgufDecoder& decoder);
    std::shared_ptr<Model> apply_transformations(std::shared_ptr<Model> model);
    const frontend::InputModel::Ptr m_input_model;
    const std::unordered_map<std::string, CreatorFunction>& m_translator_map;
    std::shared_ptr<Model> m_ov_model;
    std::vector<DecoderTransformationExtension::Ptr> m_transformation_extensions;
    std::shared_ptr<WeightNormalizationExtension> m_weight_normalization;
};

}  // namespace ov::frontend::gguf
