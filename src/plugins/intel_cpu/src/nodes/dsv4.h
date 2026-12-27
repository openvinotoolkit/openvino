// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <oneapi/dnnl/dnnl_common.hpp>
#include <string>

#include "graph_context.h"
#include "node.h"
#include "openvino/op/dsv4_attention.hpp"
#include "openvino/op/dsv4_indexer.hpp"

namespace ov::intel_cpu::node {

// DeepSeek-V4 compressor, lightning indexer and attention, in their dense (stateful) and paged forms.
class DSV4 : public Node {
public:
    DSV4(const std::shared_ptr<ov::Node>& op, const GraphContext::CPtr& context);

    void getSupportedDescriptors() override {}
    [[nodiscard]] bool created() const override;
    [[nodiscard]] bool needPrepareParams() const override {
        return false;
    }
    [[nodiscard]] bool needShapeInfer() const override {
        return true;
    }
    [[nodiscard]] bool isExecutable() const override {
        return true;
    }
    void executeDynamicImpl(const dnnl::stream& strm) override {
        execute(strm);
    }
    void initSupportedPrimitiveDescriptors() override;
    void execute(const dnnl::stream& strm) override;
    static bool isSupportedOperation(const std::shared_ptr<const ov::Node>& op, std::string& errorMessage) noexcept;

    // Inputs written in place or read with their own precision.
    static bool is_cache_port(Type type, size_t port);

private:
    void compress();
    void paged_compress();
    void index();
    void paged_index();
    void attend();
    void paged_attend();

    int64_t m_ratio = 0;
    ov::op::internal::DSV4IndexerConfig m_indexer;
    ov::op::internal::DSV4AttentionConfig m_attention;
};

}  // namespace ov::intel_cpu::node
