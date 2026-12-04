// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Compiler Interface

#pragma once

#include <optional>

#include "intel_npu/common/iparser.hpp"
#include "intel_npu/common/iprofiling_decoder.hpp"
#include "intel_npu/utils/logger/logger.hpp"
#include "intel_npu/utils/zero/zero_init.hpp"
#include "intel_npu/utils/zero/zero_graph_deps.hpp"
#include "openvino/core/model.hpp"
#include "intel_npu/utils/zero/ze_graph_ext_wrappers.hpp"

namespace intel_npu {

class Parser final : public IParser {
public:
    Parser(const ZeroGraphDeps& zeroDeps,
           const std::shared_ptr<IProfilingDecoder>& profilingDecoder = nullptr);

    std::shared_ptr<IGraph> parse(const ov::Tensor& mainBlob,
                                  const Config& config,
                                  std::variant<std::monostate,
                                               std::shared_ptr<const ov::Model>,
                                               std::pair<std::string, std::shared_ptr<ov::ICore>>>&& weightsSource,
                                  const std::optional<std::vector<ov::Tensor>>& initBlobs = std::nullopt,
                                  const std::optional<std::string>& compatibilityDescriptor = std::nullopt,
                                  const std::optional<BlobType>& blobType = std::nullopt) const override;

private:
    ZeroGraphDeps _zeroDeps;
    std::shared_ptr<ZeGraphExtWrappers> _zeGraphExt;
    std::shared_ptr<IProfilingDecoder> _profilingDecoder;

    Logger _logger;
};

}  // namespace intel_npu
