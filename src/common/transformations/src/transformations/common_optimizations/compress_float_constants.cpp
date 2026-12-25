// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/common_optimizations/compress_float_constants.hpp"

#include <algorithm>
#include <cstdint>
#include <deque>
#include <functional>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "itt.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/type.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/clamp.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convert_like.hpp"
#include "openvino/op/cos.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/exp.hpp"
#include "openvino/op/fake_convert.hpp"
#include "openvino/op/fake_quantize.hpp"
#include "openvino/op/gather_elements.hpp"
#include "openvino/op/log.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/minimum.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/negative.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/power.hpp"
#include "openvino/op/range.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/sin.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/split.hpp"
#include "openvino/op/strided_slice.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/tile.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/util/broadcast_base.hpp"
#include "openvino/op/util/gather_base.hpp"
#include "openvino/op/util/gather_nd_base.hpp"
#include "openvino/op/util/multi_subgraph_base.hpp"
#include "openvino/op/util/scatter_nd_base.hpp"
#include "openvino/op/util/squeeze_base.hpp"
#include "openvino/op/variadic_split.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/pass/pattern/op/optional.hpp"
#include "openvino/pass/pattern/op/or.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "openvino/reference/convert.hpp"
#include "transformations/common_optimizations/mark_precision_sensitive_shapeof_subgraphs.hpp"
#include "transformations/rt_info/decompression.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"
#include "transformations/rt_info/old_api_map_element_type_attribute.hpp"
#include "transformations/utils/utils.hpp"

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;

namespace ov::pass {

namespace {

/// Slow (non-JIT) FP32/FP64 -> FP16 compression for a single Constant node.
///
/// Returns either:
///   * the new `v0::Constant` with FP16 data (fully converted and approved), or
///   * `constant` unchanged when `postponed == true` (the Constant is kept in the
///     graph and compressed later during serialization), or
///   * `nullptr` if the tensor must stay in its original precision.
///
/// The tensor is rejected (returns `nullptr`) when:
///   * any in-range element has absolute round-trip error above
///     `f16_compression_max_abs_error` (RoPE-like high-magnitude values), or
///   * the combined count of elements outside the finite FP16 range *plus*
///     elements whose relative round-trip error exceeds
///     the selected relative-error threshold reaches
///     `f16_compression_keep_threshold` (75% by default).
///
/// Used by `CompressFloatConstantsImpl` for f64 constants on all platforms and
/// for both f32/f64 on non-x86 architectures where the JIT fast-path
/// `ov::reference::check_f16_compression` is unavailable.
template <ov::element::Type_t PREC_FROM>
std::shared_ptr<ov::Node> change_constant_precision_to_fp16(std::shared_ptr<v0::Constant>& constant,
                                                            bool postponed = false) {
    using src_type = typename ov::element_type_traits<PREC_FROM>::value_type;

    const bool is_scalar_or_single_elem = ov::op::util::is_scalar_or_single_elem_constant(constant);
    const double max_relative_error = is_scalar_or_single_elem ? ov::reference::f16_scalar_compression_max_rel_error
                                                               : ov::reference::f16_tensor_compression_max_rel_error;

    const auto* src_data = constant->get_data_ptr<src_type>();
    const auto size = ov::shape_size(constant->get_shape());

    auto new_constant = std::make_shared<v0::Constant>(ov::element::f16, constant->get_shape());
    auto* dst_data = const_cast<ov::float16*>(reinterpret_cast<const ov::float16*>(new_constant->get_data_ptr()));
    if (!dst_data || !size)
        return nullptr;

    size_t num_rejected = 0;
    for (size_t i = 0; i < size; ++i) {
        // if abs value is smaller than the smallest positive fp16, but not zero
        if (std::abs(src_data[i]) < ov::float16::from_bits(0x0001) && src_data[i] != 0.0f) {
            dst_data[i] = static_cast<ov::float16>(src_data[i]);
            num_rejected++;
        } else if (src_data[i] > std::numeric_limits<ov::float16>::max()) {
            dst_data[i] = std::numeric_limits<ov::float16>::max();
            num_rejected++;
        } else if (src_data[i] < std::numeric_limits<ov::float16>::lowest()) {
            dst_data[i] = std::numeric_limits<ov::float16>::lowest();
            num_rejected++;
        } else {
            constexpr double max_abs_error = ov::reference::f16_compression_max_abs_error;
            const auto f16_val = static_cast<ov::float16>(src_data[i]);
            const double src_val = static_cast<double>(src_data[i]);
            const double roundtripped = static_cast<double>(static_cast<src_type>(f16_val));
            const double abs_diff = std::abs(src_val - roundtripped);

            if (abs_diff > max_abs_error) {
                return nullptr;
            }

            if (src_val != 0.0 && abs_diff / std::abs(src_val) > max_relative_error) {
                num_rejected++;
            }
            dst_data[i] = f16_val;
        }
    }

    // If the combined count of rejected elements (values outside the finite FP16
    // range PLUS in-range values whose FP16 round-trip relative error exceeds
    // the selected relative-error threshold) reaches f16_compression_keep_threshold
    // (inclusive, 75% by default), keep the Constant in its original precision.
    const double rejected_proportion = static_cast<double>(num_rejected) / static_cast<double>(size);

    if (rejected_proportion >= ov::reference::f16_compression_keep_threshold) {
        return nullptr;
    }

    if (postponed) {
        // dispose just converted constant to avoid allocation too much memory
        // it will be converted again while serialization
        return constant;
    } else {
        return new_constant;
    }
}

class DetectFakeQuantizeOrFakeConvert : public MatcherPass {
public:
    DetectFakeQuantizeOrFakeConvert() {
        auto root = pattern::wrap_type<v0::FakeQuantize, ov::op::v13::FakeConvert>();

        ov::matcher_pass_callback callback = [=](pattern::Matcher& m) {
            return true;
        };

        auto m = std::make_shared<pattern::Matcher>(root, "DetectFakeQuantizeOrFakeConvert");
        register_matcher(m, callback);
    }
};

class DetectCompressedWeights : public MatcherPass {
public:
    DetectCompressedWeights() {
        auto weights = pattern::wrap_type<v0::Constant>(pattern::type_matches_any({ov::element::i4,
                                                                                   ov::element::u4,
                                                                                   ov::element::i8,
                                                                                   ov::element::u8,
                                                                                   ov::element::nf4,
                                                                                   ov::element::f8e4m3,
                                                                                   ov::element::f8e5m2}));
        auto convert = pattern::wrap_type<v0::Convert>({weights});
        auto zero_point_const = pattern::wrap_type<v0::Constant>();
        auto zero_point = pattern::optional<v0::Convert>(zero_point_const);
        auto subtract = pattern::wrap_type<v1::Subtract>({convert, zero_point});
        auto subtract_or_convert = std::make_shared<pattern::op::Or>(ov::OutputVector{convert, subtract});
        auto multiply = pattern::wrap_type<v1::Multiply>({subtract_or_convert, pattern::wrap_type<v0::Constant>()});

        ov::matcher_pass_callback callback = [=](pattern::Matcher& m) {
            return true;
        };

        auto m = std::make_shared<pattern::Matcher>(multiply, "DetectCompressedWeights");
        register_matcher(m, callback);
    }
};

constexpr size_t max_trig_sensitive_constant_elements = 4096;
constexpr size_t max_trig_sensitive_non_unit_dims = 1;
// Precomputed 2D/3D RoPE angle lookup tables (e.g., Pixtral vision [12100, 64] = 774,400 elements,
// or high-res/long-context tables up to [16384, 128] / [32768, 64]) reached via Gather data input (port 0).
// Capped at 2M elements (~8 MiB in f32, +4 MiB over f16) and at most 3 non-unit dims so large
// embedding or dense weight tables cannot be preserved accidentally.
constexpr size_t max_gather_trig_constant_elements = 2 * 1024 * 1024;
constexpr size_t max_gather_trig_non_unit_dims = 3;

bool is_trig_sensitive_constant(const v0::Constant* constant, bool via_gather_data) {
    const auto& element_type = constant->get_element_type();
    if (element_type != ov::element::f32 && element_type != ov::element::f64) {
        return false;
    }

    const auto& shape = constant->get_shape();
    const auto num_elements = ov::shape_size(shape);
    const size_t max_elements =
        via_gather_data ? max_gather_trig_constant_elements : max_trig_sensitive_constant_elements;
    if (num_elements == 0 || num_elements > max_elements) {
        return false;
    }

    const auto non_unit_dims = static_cast<size_t>(std::count_if(shape.begin(), shape.end(), [](size_t dim) {
        return dim > 1;
    }));
    const size_t max_non_unit_dims = via_gather_data ? max_gather_trig_non_unit_dims : max_trig_sensitive_non_unit_dims;
    return non_unit_dims <= max_non_unit_dims;
}

std::optional<ov::Dimension> get_matmul_contraction_dim(const ov::PartialShape& shape, bool is_lhs, bool transpose) {
    if (shape.rank().is_dynamic()) {
        return std::nullopt;
    }
    const auto rank = shape.rank().get_length();
    if (rank == 0) {
        return std::nullopt;
    }
    if (rank == 1) {
        // Per OpenVINO MatMul specification, transpose attributes do not apply to 1D inputs.
        return shape[0];
    }
    if (is_lhs) {
        return transpose ? shape[rank - 2] : shape[rank - 1];
    }
    return transpose ? shape[rank - 1] : shape[rank - 2];
}

// Match outer-product MatMul patterns (contraction dim K == 1), such as RoPE inv_freq @ position_ids,
// while excluding dense projections (K > 1) and fully dynamic MatMuls with unknown K.
bool is_outer_product_matmul(const v0::MatMul* matmul) {
    const auto k_a = get_matmul_contraction_dim(matmul->get_input_partial_shape(0), true, matmul->get_transpose_a());
    const auto k_b = get_matmul_contraction_dim(matmul->get_input_partial_shape(1), false, matmul->get_transpose_b());

    const auto is_known_not_one = [](const std::optional<ov::Dimension>& dim) {
        return dim.has_value() && dim->is_static() && dim->get_length() != 1;
    };
    if (is_known_not_one(k_a) || is_known_not_one(k_b)) {
        return false;
    }

    const auto is_known_one = [](const std::optional<ov::Dimension>& dim) {
        return dim.has_value() && dim->is_static() && dim->get_length() == 1;
    };
    return is_known_one(k_a) || is_known_one(k_b);
}

bool is_angle_propagating_op(const ov::Node* node) {
    if (const auto* matmul = ov::as_type<const v0::MatMul>(node)) {
        return is_outer_product_matmul(matmul);
    }

    return ov::is_type_any_of<v0::Clamp,
                              v0::Concat,
                              v0::Convert,
                              v0::Exp,
                              v0::Log,
                              v0::Negative,
                              v0::Range,
                              v0::Tile,
                              v0::Unsqueeze,
                              v1::Add,
                              v1::Divide,
                              v1::Maximum,
                              v1::Minimum,
                              v1::Multiply,
                              v1::Power,
                              v1::Reshape,
                              v1::Select,
                              v1::Split,
                              v1::StridedSlice,
                              v1::Subtract,
                              v1::Transpose,
                              v1::VariadicSplit,
                              ov::op::v4::Range,
                              ov::op::v8::Slice,
                              ov::op::util::BroadcastBase,
                              ov::op::util::ScatterNDBase,
                              ov::op::util::SqueezeBase>(node);
}

enum TrigReachMode : uint8_t {
    kDirect = 1 << 0,
    kViaGatherData = 1 << 1,
};

constexpr uint8_t reach_mode_bits(bool via_gather_data) noexcept {
    // kViaGatherData strictly relaxes kDirect's constant limits, so visiting a node/port in Gather-data mode
    // also covers any subsequent direct-mode visit.
    return via_gather_data ? static_cast<uint8_t>(kDirect | kViaGatherData) : static_cast<uint8_t>(kDirect);
}

struct TrigSeed {
    ov::Output<ov::Node> output;
    bool via_gather_data;
};

struct TrigWorkItem {
    ov::Node* node;
    bool via_gather_data;
};

struct SubgraphPortKey {
    const ov::Node* node;
    size_t output_idx;

    bool operator==(const SubgraphPortKey& other) const = default;
};

struct SubgraphPortKeyHash {
    size_t operator()(const SubgraphPortKey& key) const noexcept {
        const size_t h1 = std::hash<const ov::Node*>{}(key.node);
        const size_t h2 = std::hash<size_t>{}(key.output_idx);
        return h1 ^ (h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2));
    }
};

struct TrigTraversalState {
    std::unordered_map<const ov::Node*, uint8_t> visited;
    std::unordered_set<const ov::Model*> scanned_models;
    std::unordered_map<const ov::Node*, uint8_t> propagated_body_params;
    std::unordered_map<const ov::Node*, uint8_t> processed_merged_params;
    std::unordered_map<SubgraphPortKey, uint8_t, SubgraphPortKeyHash> visited_subgraph_outputs;
};

void mark_trig_input_constants_in_model(const std::shared_ptr<ov::Model>& model,
                                        const std::vector<TrigSeed>& extra_seeds,
                                        TrigTraversalState& state) {
    if (!model) {
        return;
    }

    std::deque<TrigWorkItem> worklist;
    std::function<void(const ov::Output<ov::Node>&, bool)> enqueue_output;

    auto traverse_subgraph_body = [&](ov::op::util::MultiSubGraphOp* multi_subgraph,
                                      size_t body_idx,
                                      const std::shared_ptr<ov::Model>& body,
                                      const std::vector<TrigSeed>& body_seeds) {
        mark_trig_input_constants_in_model(body, body_seeds, state);

        const auto& body_params = body->get_parameters();
        const auto& body_results = body->get_results();
        const auto& input_descs = multi_subgraph->get_input_descriptions(static_cast<int>(body_idx));

        // Follow MergedInputDescription back-edges (Loop / TensorIterator) to a fixed point.
        // Each merged parameter is expanded at most once per reachability mode via state.processed_merged_params.
        while (true) {
            std::vector<TrigSeed> backedge_seeds;
            for (const auto& desc : input_descs) {
                const auto* merged =
                    ov::as_type<const ov::op::util::MultiSubGraphOp::MergedInputDescription>(desc.get());
                if (!merged || merged->m_body_parameter_index >= body_params.size() ||
                    merged->m_body_value_index >= body_results.size()) {
                    continue;
                }
                const ov::Node* body_param = body_params[merged->m_body_parameter_index].get();
                const auto& body_result = body_results[merged->m_body_value_index];
                if (!body_param || !body_result || body_result->get_input_size() == 0) {
                    continue;
                }
                const auto visited_it = state.visited.find(body_param);
                if (visited_it == state.visited.end()) {
                    continue;
                }
                const uint8_t reached_bits = visited_it->second;
                auto& done_bits = state.processed_merged_params[body_param];
                if ((done_bits & reached_bits) != reached_bits) {
                    done_bits |= reached_bits;
                    backedge_seeds.push_back({body_result->input_value(0), (reached_bits & kViaGatherData) != 0});
                }
            }
            if (backedge_seeds.empty()) {
                break;
            }
            mark_trig_input_constants_in_model(body, backedge_seeds, state);
        }

        // Propagate newly reached body parameters to the parent graph at most once per reachability mode.
        for (const auto& desc : input_descs) {
            if (!desc || desc->m_body_parameter_index >= body_params.size() ||
                desc->m_input_index >= multi_subgraph->get_input_size()) {
                continue;
            }
            const ov::Node* body_param = body_params[desc->m_body_parameter_index].get();
            if (!body_param) {
                continue;
            }
            const auto visited_it = state.visited.find(body_param);
            if (visited_it == state.visited.end()) {
                continue;
            }
            const uint8_t reached_bits = visited_it->second;
            auto& done_bits = state.propagated_body_params[body_param];
            if ((done_bits & reached_bits) != reached_bits) {
                done_bits |= reached_bits;
                enqueue_output(multi_subgraph->input_value(desc->m_input_index), (reached_bits & kViaGatherData) != 0);
            }
        }
    };

    enqueue_output = [&](const ov::Output<ov::Node>& output, bool via_gather_data) {
        if (!output.get_element_type().is_real()) {
            return;
        }
        ov::Node* producer = output.get_node();
        if (!producer) {
            return;
        }
        const uint8_t mode_bits = reach_mode_bits(via_gather_data);
        if (auto* multi_subgraph = ov::as_type<ov::op::util::MultiSubGraphOp>(producer)) {
            const auto output_idx = output.get_index();
            auto& port_bits = state.visited_subgraph_outputs[{multi_subgraph, output_idx}];
            if ((port_bits & mode_bits) == mode_bits) {
                return;
            }
            port_bits |= mode_bits;
            const auto num_bodies = multi_subgraph->get_internal_subgraphs_size();
            for (size_t body_idx = 0; body_idx < num_bodies; ++body_idx) {
                const auto& body = multi_subgraph->get_function(body_idx);
                if (!body) {
                    continue;
                }
                const auto& body_results = body->get_results();
                std::vector<TrigSeed> body_seeds;
                for (const auto& desc : multi_subgraph->get_output_descriptions(static_cast<int>(body_idx))) {
                    if (!desc || desc->m_output_index != output_idx ||
                        desc->m_body_value_index >= body_results.size()) {
                        continue;
                    }
                    const auto& body_result = body_results[desc->m_body_value_index];
                    if (body_result && body_result->get_input_size() > 0) {
                        body_seeds.push_back({body_result->input_value(0), via_gather_data});
                    }
                }
                if (!body_seeds.empty()) {
                    traverse_subgraph_body(multi_subgraph, body_idx, body, body_seeds);
                }
            }
            return;
        }
        auto& visited_bits = state.visited[producer];
        if ((visited_bits & mode_bits) == mode_bits) {
            return;
        }
        visited_bits |= mode_bits;
        worklist.push_back({producer, via_gather_data});
    };

    for (const auto& seed : extra_seeds) {
        enqueue_output(seed.output, seed.via_gather_data);
    }

    if (state.scanned_models.insert(model.get()).second) {
        for (const auto& op : model->get_ops()) {
            if (ov::is_type<v0::Sin>(op) || ov::is_type<v0::Cos>(op)) {
                enqueue_output(op->input_value(0), false);
            } else if (auto* multi_subgraph = ov::as_type<ov::op::util::MultiSubGraphOp>(op.get())) {
                const auto num_bodies = multi_subgraph->get_internal_subgraphs_size();
                for (size_t body_idx = 0; body_idx < num_bodies; ++body_idx) {
                    const auto& body = multi_subgraph->get_function(body_idx);
                    if (!body) {
                        continue;
                    }
                    traverse_subgraph_body(multi_subgraph, body_idx, body, {});
                }
            }
        }
    }

    while (!worklist.empty()) {
        const auto item = worklist.front();
        worklist.pop_front();
        ov::Node* node = item.node;

        if (const auto* constant = ov::as_type<const v0::Constant>(node)) {
            if (is_trig_sensitive_constant(constant, item.via_gather_data)) {
                ov::disable_conversion(node->shared_from_this(), ov::element::f16);
            }
            continue;
        }

        if (ov::is_type<v1::ConvertLike>(node)) {
            // Only the value input (port 0) carries angle data; port 1 only determines target dtype.
            if (node->get_input_size() > 0) {
                enqueue_output(node->input_value(0), item.via_gather_data);
            }
            continue;
        }

        if (ov::is_type_any_of<ov::op::util::GatherBase, ov::op::util::GatherNDBase, ov::op::v6::GatherElements>(
                node)) {
            // Only port 0 carries the indexed angle table; indices/axis ports do not carry angle values.
            if (node->get_input_size() > 0) {
                enqueue_output(node->input_value(0), true);
            }
            continue;
        }

        if (is_angle_propagating_op(node)) {
            for (const auto& input_value : node->input_values()) {
                enqueue_output(input_value, item.via_gather_data);
            }
        }
    }
}

}  // namespace

bool MarkTrigInputConstants::run_on_model(const std::shared_ptr<ov::Model>& model) {
    RUN_ON_MODEL_SCOPE(MarkTrigInputConstants);
    TrigTraversalState state;
    mark_trig_input_constants_in_model(model, {}, state);
    return false;
}

bool is_model_optimized(const std::shared_ptr<ov::Model>& model) {
    Manager manager;
    auto detect_optimized_model = manager.register_pass<GraphRewrite>();
    detect_optimized_model->add_matcher<DetectFakeQuantizeOrFakeConvert>();
    detect_optimized_model->add_matcher<DetectCompressedWeights>();
    return manager.run_passes(model);
}

void compress_model_to_f16(const std::shared_ptr<Model>& model, bool postponed) {
    if (!is_model_optimized(model)) {
        Manager manager;
        manager.register_pass<MarkPrecisionSensitiveConstants>();
        manager.register_pass<MarkTrigInputConstants>();
        manager.register_pass<CompressFloatConstants>(postponed);
        manager.run_passes(model);
    }
}

CompressFloatConstantsImpl::CompressFloatConstantsImpl(bool postponed) {
    MATCHER_SCOPE(CompressFloatConstantsImpl);
    auto const_pattern = pattern::wrap_type<v0::Constant>();

    ov::matcher_pass_callback callback = [=](pattern::Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();
        const auto& const_node_pattern = pattern_map.at(const_pattern);

        auto const_node = ov::as_type_ptr<v0::Constant>(const_node_pattern.get_node_shared_ptr());
        if (!const_node)
            return false;

        if (ov::is_conversion_disabled(const_node, element::f16))
            return false;

        auto c_type = const_node->get_element_type();

        std::shared_ptr<ov::Node> new_const;

#if !defined(OPENVINO_ARCH_X86) && !defined(OPENVINO_ARCH_X86_64)
        if (c_type == ov::element::f32) {
            new_const = change_constant_precision_to_fp16<ov::element::Type_t::f32>(const_node, postponed);
        } else if (c_type == ov::element::f64) {
            new_const = change_constant_precision_to_fp16<ov::element::Type_t::f64>(const_node, postponed);
        }
        if (!new_const)  // if out of range > threshold -> then new_const == nullptr
            return false;
#else
        if (c_type == ov::element::f32) {
            auto size = shape_size(const_node->get_output_shape(0));
            if (size == 0)
                return false;
            const auto* src_data = const_node->get_data_ptr<float>();

            // Single-pass check: counts out-of-range and bails on any lossy element (JIT accelerated)
            auto check = ov::reference::check_f16_compression(src_data, size);
            if (check.has_lossy)
                return false;

            // If the combined count of rejected elements (values outside the finite FP16
            // range PLUS in-range values whose FP16 round-trip relative error exceeds
            // the selected relative-error threshold) reaches f16_compression_keep_threshold
            // (inclusive, 75% by default), keep the Constant in FP32.
            const float rejected_proportion = static_cast<float>(check.rejected_count) / static_cast<float>(size);
            if (rejected_proportion >= ov::reference::f16_compression_keep_threshold)
                return false;

            if (postponed) {
                new_const = const_node;
            } else {
                const auto* src_data = const_node->get_data_ptr<float>();
                auto compressed_const = std::make_shared<v0::Constant>(ov::element::f16, const_node->get_shape());
                auto* dst_data =
                    const_cast<ov::float16*>(reinterpret_cast<const ov::float16*>(compressed_const->get_data_ptr()));
                OPENVINO_ASSERT(dst_data);
                ov::reference::convert_from_f32_to_f16_with_clamp(src_data, dst_data, size);
                new_const = compressed_const;
            }
        } else if (c_type == ov::element::f64) {
            new_const = change_constant_precision_to_fp16<ov::element::Type_t::f64>(const_node, postponed);
        } else {
            return false;
        }
#endif  // !defined(OPENVINO_ARCH_X86) && !defined(OPENVINO_ARCH_X86_64)

        if (!new_const) {
            return false;
        }
        auto constant_target_inputs = const_node->get_output_target_inputs(0);

        // Check if the next node is a postponed constant. It will be constant_folded later during serialization.
        auto postponed_constant_node = [&]() -> std::shared_ptr<ov::Node> {
            if (constant_target_inputs.size() == 1 &&
                constant_target_inputs.begin()->get_node()->get_rt_info().count("postponed_constant")) {
                return constant_target_inputs.begin()->get_node()->shared_from_this();
            }
            return nullptr;
        }();

        if (postponed_constant_node && postponed) {
            // If f16 conversion is also postponed, we need to insert Convert after the postponed_constant_node
            if (is_fp16_compression_postponed(postponed_constant_node->get_rt_info())) {
                // Convert was already added after postponed_constant_node. Get it and just update rt info
                auto next_node = postponed_constant_node->get_output_target_inputs(0).begin()->get_node();
                OPENVINO_ASSERT(ov::as_type<v0::Convert>(next_node));
                ov::copy_runtime_info(const_node, next_node->shared_from_this());
            } else {
                auto postponed_constant_target_inputs = postponed_constant_node->get_output_target_inputs(0);
                auto convert = std::make_shared<v0::Convert>(postponed_constant_node, const_node->get_element_type());

                convert->set_friendly_name(postponed_constant_node->get_friendly_name());
                ov::mark_as_decompression(convert);
                ov::copy_runtime_info(const_node, convert);
                postponed_constant_node->set_friendly_name(postponed_constant_node->get_friendly_name() +
                                                           "_compressed");
                postpone_fp16_compression(postponed_constant_node->get_rt_info());
                postpone_fp16_compression(postponed_constant_node->get_output_tensor(0).get_rt_info());

                for (const auto& target_input : postponed_constant_target_inputs) {
                    target_input.replace_source_output(convert);
                }
            }
        } else {
            auto convert = std::make_shared<v0::Convert>(new_const, const_node->get_element_type());

            convert->set_friendly_name(const_node->get_friendly_name());
            new_const->set_friendly_name(const_node->get_friendly_name() + "_compressed");
            ov::copy_runtime_info(const_node, convert);
            ov::mark_as_decompression(convert);
            if (postponed) {
                postpone_fp16_compression(new_const->get_rt_info());
                postpone_fp16_compression(new_const->get_output_tensor(0).get_rt_info());

                for (const auto& target_input : constant_target_inputs) {
                    target_input.replace_source_output(convert);
                }
            } else {
                ov::replace_node(const_node, convert);
            }
        }
        return true;
    };

    auto m = std::make_shared<pattern::Matcher>(const_pattern, matcher_name);
    this->register_matcher(m, callback);
}

}  // namespace ov::pass
