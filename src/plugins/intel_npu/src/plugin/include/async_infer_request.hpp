// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>

#include "openvino/runtime/iasync_infer_request.hpp"

namespace intel_npu {

class NpuInferRequest;

class AsyncInferRequest final : public ov::IAsyncInferRequest {
public:
    explicit AsyncInferRequest(const std::shared_ptr<NpuInferRequest>& inferRequest,
                               const std::shared_ptr<ov::threading::ITaskExecutor>& requestExecutor,
                               const std::shared_ptr<ov::threading::ITaskExecutor>& resultExecutor,
                               const std::shared_ptr<ov::threading::ITaskExecutor>& callbackExecutor);

    AsyncInferRequest(const AsyncInferRequest&) = delete;

    AsyncInferRequest& operator=(const AsyncInferRequest&) = delete;

    void cancel() override;

    ~AsyncInferRequest();

private:
    std::shared_ptr<NpuInferRequest> _inferRequest;
    std::shared_ptr<ov::threading::ITaskExecutor> _resultExecutor;
};

}  // namespace intel_npu
