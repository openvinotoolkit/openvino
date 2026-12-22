// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <utility>

#include "openvino/runtime/threading/istreams_executor.hpp"
#include "openvino/runtime/threading/itask_executor.hpp"

namespace ov::intel_cpu {

// Keep the shared queue occupied until the per-model stream finishes inference.
class ExclusiveExecutor : public ov::threading::ITaskExecutor {
public:
    ExclusiveExecutor(std::shared_ptr<ov::threading::ITaskExecutor> queue,
                      std::shared_ptr<ov::threading::IStreamsExecutor> streams)
        : m_queue(std::move(queue)), m_streams(std::move(streams)) {}

    void run(ov::threading::Task task) override {
        m_queue->run([streams = m_streams, task = std::move(task)]() mutable {
            streams->execute(std::move(task));
        });
    }

private:
    std::shared_ptr<ov::threading::ITaskExecutor> m_queue;
    std::shared_ptr<ov::threading::IStreamsExecutor> m_streams;
};

}  // namespace ov::intel_cpu
