// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Compiler Interface

#pragma once

#include <optional>

#include "intel_npu/common/iparser.hpp"
#include "intel_npu/common/iprofiling_decoder.hpp"
#include "intel_npu/utils/logger/logger.hpp"
#include "intel_npu/utils/zero/zero_graph_ext_wrappers.hpp"
#include "intel_npu/utils/zero/zero_init.hpp"
#include "openvino/core/model.hpp"

namespace intel_npu {

class Parser final : public IParser {
public:
    Parser(const std::shared_ptr<ZeroInitStructsHolder>& zeroInitStruct,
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
    std::shared_ptr<ZeroInitStructsHolder> _zeroInitStruct;
    std::shared_ptr<ZeroGraphExtWrappers> _zeGraphExt;
    std::shared_ptr<IProfilingDecoder> _profilingDecoder;

    Logger _logger;
};

}  // namespace intel_npu
