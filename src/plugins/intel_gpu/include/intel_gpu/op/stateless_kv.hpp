// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>
#include <optional>

#include "openvino/op/op.hpp"

namespace ov::intel_gpu::op {

/// \brief Operator that implements Key-Values cache subgraph for large language models.
/// seq_len can be present or past length, to avoid extra computation or synchronization
class StatelessKV : public ov::op::Op {
public:
    OPENVINO_OP("StatelessKV", "gpu_opset");

    enum class GrowthBehavior : uint8_t { EXACT, FIXED, ONNX };

    StatelessKV() = default;
    StatelessKV(const Output<Node>& past,
                const Output<Node>& new_token_data,
                const Output<Node>& seq_len,
                int64_t concat_axis,
                bool is_seq_len_present_len,
                int64_t window_size = -1,
                bool sliding_window_cache = false,
                bool should_zero_tail = true,
                GrowthBehavior growth_behavior = GrowthBehavior::EXACT);
    StatelessKV(const Output<Node>& past,
                const Output<Node>& new_token_data,
                const Output<Node>& seq_len,
                const Output<Node>& pos_idx,
                int64_t concat_axis,
                bool is_seq_len_present_len,
                bool should_zero_tail = true,
                GrowthBehavior growth_behavior = GrowthBehavior::EXACT);
    StatelessKV(const Output<Node>& past,
                const Output<Node>& new_token_data,
                const Output<Node>& seq_len,
                int64_t concat_axis,
                bool is_seq_len_present_len,
                const Output<Node>& total_seq_len,
                int64_t window_size = -1,
                bool sliding_window_cache = false,
                bool should_zero_tail = true,
                GrowthBehavior growth_behavior = GrowthBehavior::EXACT);
    StatelessKV(const Output<Node>& past,
                const Output<Node>& new_token_data,
                const Output<Node>& seq_len,
                int64_t concat_axis,
                bool is_seq_len_present_len,
                const Output<Node>& total_seq_len,
                const Output<Node>& cur_len,
                int64_t window_size = -1,
                bool sliding_window_cache = false,
                bool should_zero_tail = true,
                GrowthBehavior growth_behavior = GrowthBehavior::EXACT);

    bool visit_attributes(ov::AttributeVisitor& visitor) override;

    void validate_and_infer_types() override;

    std::shared_ptr<Node> clone_with_new_inputs(const ov::OutputVector& new_args) const override;

    int64_t get_concat_axis() const {
        return m_concat_axis;
    }
    void set_concat_axis(int64_t axis) {
        m_concat_axis = axis;
    }

    bool get_is_seq_len_present_len() const {
        return m_is_seq_len_present_len;
    }
    void set_is_seq_len_present_len(bool is_seq_len_present_len) {
        m_is_seq_len_present_len = is_seq_len_present_len;
    }

    int64_t get_window_size() const {
        return m_window_size;
    }
    void set_window_size(int64_t window_size) {
        m_window_size = window_size;
    }

    /// Rolling cache with front eviction; requires window_size > 0. Otherwise window_size only trims the SDPA view.
    bool get_sliding_window_cache() const {
        return m_sliding_window_cache;
    }
    void set_sliding_window_cache(bool sliding_window_cache) {
        m_sliding_window_cache = sliding_window_cache;
    }

    bool get_should_zero_tail() const {
        return m_should_zero_tail;
    }

    std::optional<int64_t> get_past_seq_len() const {
        return m_past_seq_len;
    }
    void set_past_seq_len(std::optional<int64_t> past_seq_len) {
        m_past_seq_len = past_seq_len;
    }

    std::optional<int64_t> get_total_seq_len() const {
        // validate_and_infer_types will resolves nullopt, or it should be explicitly set.
        return m_total_seq_len;
    }
    void set_total_seq_len(std::optional<int64_t> total_seq_len) {
        m_total_seq_len = total_seq_len;
    }

    bool has_total_seq_len() const {
        return m_has_total_seq_len;
    }
    void set_has_total_seq_len(bool has_total_seq_len) {
        m_has_total_seq_len = has_total_seq_len;
    }

    bool get_has_pos_idx() const {
        return m_has_pos_idx;
    }

    GrowthBehavior get_growth_behavior() const {
        return m_growth_behavior;
    }
    void set_growth_behavior(GrowthBehavior growth_behavior) {
        m_growth_behavior = growth_behavior;
    }

protected:
    StatelessKV(const OutputVector& inputs,
                int64_t concat_axis,
                bool is_seq_len_present_len,
                int64_t window_size,
                bool has_pos_idx,
                bool sliding_window_cache = false,
                bool should_zero_tail = false,
                GrowthBehavior growth_behavior = GrowthBehavior::EXACT);

    int64_t m_concat_axis = 0;
    std::optional<int64_t> m_past_seq_len;
    std::optional<int64_t> m_total_seq_len;
    bool m_has_total_seq_len = false;
    bool m_is_seq_len_present_len = true;
    int64_t m_window_size = -1;
    bool m_has_pos_idx = false;
    bool m_sliding_window_cache = false;
    bool m_should_zero_tail = false;
    GrowthBehavior m_growth_behavior = GrowthBehavior::EXACT;
};

std::vector<ov::PartialShape> shape_infer(const StatelessKV* op, const std::vector<ov::PartialShape>& input_shapes);

std::ostream& operator<<(std::ostream& s, const StatelessKV::GrowthBehavior& type);

}  // namespace ov::intel_gpu::op

namespace ov {
template <>
class AttributeAdapter<ov::intel_gpu::op::StatelessKV::GrowthBehavior> : public EnumAttributeAdapterBase<ov::intel_gpu::op::StatelessKV::GrowthBehavior> {
public:
    AttributeAdapter(ov::intel_gpu::op::StatelessKV::GrowthBehavior& value) : EnumAttributeAdapterBase<ov::intel_gpu::op::StatelessKV::GrowthBehavior>(value) {}

    OPENVINO_RTTI("AttributeAdapter<ov::intel_gpu::op::StatelessKV::GrowthBehavior>");
    ~AttributeAdapter() override = default;
};

}  // namespace ov
