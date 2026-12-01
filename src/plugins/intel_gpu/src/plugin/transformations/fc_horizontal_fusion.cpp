// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "fc_horizontal_fusion.hpp"

#include <atomic>
#include <cstdlib>
#include <iostream>
#include <mutex>
#include <string_view>

#ifdef __linux__
#    include <sys/mman.h>
#endif

#include "intel_gpu/op/fully_connected.hpp"
#include "intel_gpu/op/fully_connected_compressed.hpp"
#include "intel_gpu/op/placeholder.hpp"
#include "intel_gpu/runtime/debug_configuration.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/memory_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/variadic_split.hpp"
#include "openvino/opsets/opset1_decl.hpp"
#include "openvino/pass/pattern/op/or.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "openvino/runtime/aligned_buffer.hpp"
#include "openvino/util/memory.hpp"
#include "transformations/utils/utils.hpp"

namespace ov::intel_gpu {

namespace {

// The concatenation of constants, evaluated by a Concat into its own buffer. The GPU plugin uploads
// each constant and then calls hint_evict() on its buffer, which here releases the pages, so the
// fused weights do not stay on the host for the rest of the compilation. The pages are released
// with madvise() so the address stays reserved and cannot be handed to another constant (the
// plugin dedups uploads by data pointer).
//
// hint_prefetch() evaluates the Concat again, so the Constant can be read after an evict once its
// weights are prefetched (Extension::hint_prefetch(), as the compile-time prefetch scheduler does
// before the upload). Unlike a buffer mapped from a weights file, the evicted pages read back as
// zeros until then, and a refill that fails aborts the process rather than leave them for a
// reader. Only this buffer is ever evicted: the source constants, which may be user memory, are
// only read. Without madvise() nothing is evicted, so the sources are dropped after the first
// evaluation.
class ConcatConstantBuffer : public ov::AlignedBuffer {
public:
    ConcatConstantBuffer(std::vector<std::shared_ptr<ov::op::v0::Constant>> sources, int64_t axis)
        : m_sources(std::move(sources)) {
        // The Concat reads from Parameters, so the source constants get no extra consumer in the model.
        ov::OutputVector params;
        for (const auto& source : m_sources) {
            params.push_back(std::make_shared<ov::op::v0::Parameter>(source->get_element_type(), source->get_shape()));
        }
        m_concat = std::make_shared<ov::op::v0::Concat>(params, axis);
        for (const auto& source : m_sources) {
            m_inputs.push_back(source->get_tensor_view());
        }
        m_byte_size = ov::util::get_memory_size(m_concat->get_output_element_type(0), ov::shape_size(m_concat->get_output_shape(0)));
#ifdef __linux__
        void* ptr = mmap(nullptr, m_byte_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        OPENVINO_ASSERT(ptr != MAP_FAILED, "Failed to map ", m_byte_size, " bytes");
        m_aligned_buffer = static_cast<std::byte*>(ptr);
#else
        m_aligned_buffer = static_cast<std::byte*>(ov::util::aligned_alloc(m_byte_size, 64));
        OPENVINO_ASSERT(m_aligned_buffer, "Failed to allocate ", m_byte_size, " bytes");
#endif
        try {
            m_outputs.emplace_back(m_concat->get_output_element_type(0), get_shape(), m_aligned_buffer);
            m_valid = fill();
        } catch (...) {
            unmap();  // the destructor does not run for a partly constructed object
            throw;
        }
#ifndef __linux__
        m_inputs.clear();
        m_sources.clear();
#endif
    }

    ~ConcatConstantBuffer() override {
        unmap();
    }

    // False if the Concat cannot evaluate these inputs (e.g. sub-byte elements not on a byte boundary).
    bool is_valid() const {
        return m_valid;
    }

    const ov::Shape& get_shape() const {
        return m_concat->get_output_shape(0);
    }

    // Extension::hint_evict() only forwards to buffers that have a descriptor. This one is not
    // backed by a weights file, so it reports the invalid source id.
    std::shared_ptr<ov::IBufferDescriptor> get_descriptor() const override {
        static const auto descriptor = std::make_shared<NoSourceDescriptor>();
        return descriptor;
    }

    using ov::AlignedBuffer::hint_evict;
    void hint_evict() noexcept override {
#ifdef __linux__
        std::lock_guard<std::mutex> lock(m_mutex);
        if (!m_evicted.load()) {
            madvise(m_aligned_buffer, m_byte_size, MADV_DONTNEED);
            m_evicted = true;
        }
#endif
    }

    // Refilling is a copy from the source constants, so it is done synchronously. The constructor
    // has evaluated the same Concat on the same tensors, so a refill fails only if Concat::evaluate
    // runs out of memory. The weights are then lost, and nothing checks the returned token before
    // reading them, so the process is stopped instead of carrying on with zeroed weights.
    ov::util::PrefetchToken hint_prefetch() noexcept override {
        if (m_evicted.load()) {
            std::lock_guard<std::mutex> lock(m_mutex);
            if (m_evicted.load()) {
                bool restored = false;
                try {
                    restored = fill();
                } catch (...) {
                }
                if (!restored) {
                    std::cerr << "FullyConnectedHorizontalFusion: failed to restore an evicted fused weight\n";
                    std::abort();
                }
                m_evicted = false;
            }
        }
        return {};
    }

private:
    struct NoSourceDescriptor : public ov::IBufferDescriptor {
        size_t get_id() const override {
            return 0;  // ov::wsh::invalid_source_id
        }
        size_t get_offset() const override {
            return 0;
        }
        std::shared_ptr<ov::AlignedBuffer> get_source_buffer() const override {
            return nullptr;
        }
    };

    // Releases the mapping, after which the base class frees nothing. Without mmap the base class
    // frees the buffer.
    void unmap() noexcept {
#ifdef __linux__
        if (m_aligned_buffer) {
            munmap(m_aligned_buffer, m_byte_size);
            m_aligned_buffer = nullptr;
        }
#endif
    }

    bool fill() {
        return m_concat->evaluate(m_outputs, m_inputs);
    }

    std::vector<std::shared_ptr<ov::op::v0::Constant>> m_sources;
    std::shared_ptr<ov::op::v0::Concat> m_concat;
    ov::TensorVector m_inputs;   // views of the source constants
    ov::TensorVector m_outputs;  // view of this buffer
    bool m_valid = false;
    std::mutex m_mutex;
    std::atomic<bool> m_evicted{false};
};

// Concatenates plain constants into an evictable buffer, or returns nullptr if the inputs are not
// plain constants or the Concat cannot evaluate them.
std::shared_ptr<ov::op::v0::Constant> concat_constants(const ov::OutputVector& outputs, int64_t axis) {
    std::vector<std::shared_ptr<ov::op::v0::Constant>> sources;
    for (const auto& output : outputs) {
        auto constant = ov::as_type_ptr<ov::op::v0::Constant>(output.get_node_shared_ptr());
        if (!constant || constant->get_byte_size() == 0) {
            return nullptr;
        }
        sources.push_back(constant);
    }
    auto buffer = std::make_shared<ConcatConstantBuffer>(std::move(sources), axis);
    if (!buffer->is_valid()) {
        return nullptr;
    }
    return std::make_shared<ov::op::v0::Constant>(outputs.front().get_element_type(), buffer->get_shape(), buffer);
}

}  // namespace

FullyConnectedHorizontalFusion::FullyConnectedHorizontalFusion(bool fuse_mlp_swiglu) {
    using namespace ov::pass::pattern;

    // Three FCs connected to the same input
    size_t min_num_fcs_to_fuse = 3;
    // Note:
    // For cldnn, two fcs in mlp will be fused at horizontal fc fusion, and then swiglu will be fused at prepare_primitive_fusion
    // i.e., eltwise((fc + swish), fc) => fused_fc + swiglu => fused_fc_swilgu
    // Onednn gemms are to be handled in a different way (TBD)
    if (fuse_mlp_swiglu) {
        min_num_fcs_to_fuse = 2;
    }
    auto is_target_pattern = [min_num_fcs_to_fuse](const Output<Node>& output) {
        const int max_num_fcs_to_fuse = 3;
        // Currently this pass targets only compressed FCs (QKV) on dynamic generative models
        // inputs: input, weight, bias, scale, [zp]
        // Bias/scale/zp are constant or none
        // if it is not constant, the only allowed cases are Constant => convert
        // All FCs have same # of valid inputs (e.g., if one of the fc has zp, all fcs have zp)
        auto is_constant = [](const std::shared_ptr<ov::Node> node) {
            if (ov::as_type_ptr<ov::op::v0::Constant>(node)) {
                return true;
            }
            if (ov::as_type_ptr<ov::op::v0::Convert>(node) && ov::as_type_ptr<ov::op::v0::Constant>(node->get_input_node_shared_ptr(0))) {
                return true;
            }
            return ov::as_type_ptr<ov::op::v1::Transpose>(node) && ov::as_type_ptr<ov::op::v0::Constant>(node->get_input_node_shared_ptr(0));
        };
        auto is_placeholder = [](const std::shared_ptr<ov::Node> node) {
            return ov::as_type_ptr<op::Placeholder>(node);
        };

        const auto& fc = ov::as_type_ptr<op::FullyConnectedCompressed>(output.get_node_shared_ptr());
        const auto input = fc->input_value(0);
        if (!fc->get_input_partial_shape(0).is_dynamic()) {
            return false;
        }
        size_t user_fc_count = 0;
        int32_t nodes_with_bias = 0;
        int32_t nodes_with_zp = 0;
        for (const auto& u : input.get_node_shared_ptr()->get_users()) {
            const auto& fc_user = ov::as_type_ptr<op::FullyConnectedCompressed>(u);
            if (!fc_user || fc_user->input_value(0) != input) {
                continue;
            }

            // Skip horizontal fusion when the weight is not a constant. The fused-weight Concat
            // created during fusion relies on constant-folding at compile time; with a non-constant
            // weight (e.g. weights provided as runtime inputs) it cannot fold, survives to program
            // build, and may hit formats/types without a Concat implementation. Even when a Concat
            // impl exists, concatenating weights on every inference is pure overhead with no benefit.
            if (!is_constant(fc_user->get_input_node_shared_ptr(1))) {
                return false;
            }

            auto num_inputs = fc_user->inputs().size();
            if (num_inputs >= 5) {
                nodes_with_zp++;
            }
            for (size_t i = 2; i < num_inputs; ++i) {
                const auto& fc_input = fc_user->get_input_node_shared_ptr(i);
                if (!is_constant(fc_input) && !is_placeholder(fc_input)) {
                    return false;
                }
                if (i == 2 && !is_placeholder(fc_input)) {
                    nodes_with_bias++;
                }
            }
            user_fc_count++;
        }
        return (user_fc_count >= min_num_fcs_to_fuse) && (user_fc_count <= max_num_fcs_to_fuse) &&
               (nodes_with_bias == static_cast<int32_t>(user_fc_count) || nodes_with_bias == 0) &&
               (nodes_with_zp == static_cast<int32_t>(user_fc_count) || nodes_with_zp == 0);
    };

    auto target_fc = wrap_type<op::FullyConnectedCompressed>(is_target_pattern);

    ov::matcher_pass_callback callback = [=](Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();
        auto m_fc = pattern_map.at(target_fc).get_node_shared_ptr();
        const auto input = m_fc->input_value(0);
        auto input_node = input.get_node_shared_ptr();
        std::vector<std::shared_ptr<op::FullyConnectedCompressed>> fc_nodes;
        ov::NodeVector fc_nodes_vec;
        ov::OutputVector weight_nodes;
        ov::OutputVector scale_nodes;
        ov::OutputVector bias_nodes;
        ov::OutputVector zp_nodes;
        int32_t bias_rank = -1;
        for (auto user : input_node->get_users()) {
            auto fc_user = ov::as_type_ptr<op::FullyConnectedCompressed>(user);
            if (fc_user && fc_user->input_value(0) == input) {
                OPENVINO_ASSERT(fc_user->inputs().size() >= 4, "Compressed FC should have at least 4 inputs");
                fc_nodes.push_back(fc_user);
                fc_nodes_vec.push_back(fc_user);
                weight_nodes.push_back(fc_user->input_value(1));
                if (!ov::as_type_ptr<op::Placeholder>(fc_user->get_input_node_shared_ptr(2))) {
                    if (bias_rank == -1) {
                        bias_rank = static_cast<int32_t>(fc_user->get_input_partial_shape(2).size());
                    }
                    if (bias_rank != static_cast<int32_t>(fc_user->get_input_partial_shape(2).size())) {
                        return false;
                    }
                    bias_nodes.push_back(fc_user->input_value(2));
                }
                scale_nodes.push_back(fc_user->input_value(3));
                if (fc_user->inputs().size() > 4) {
                    zp_nodes.push_back(fc_user->input_value(4));
                }
            }
        }
        // Weight layout depends on transpose_b: [N, K] when transpose_b=true (default),
        // [K, N] when transpose_b=false.
        const size_t weight_idx = 1;
        if (fc_nodes[0]->get_input_shape(weight_idx).size() != 2) {
            return false;
        }
        const bool transpose_b = fc_nodes[0]->get_transpose_b();
        // n_axis is the output (N) dimension, k_axis the contraction (K) dimension.
        const size_t n_axis = transpose_b ? 0 : 1;
        const size_t k_axis = transpose_b ? 1 : 0;
        auto weight_dtype = fc_nodes[0]->get_input_element_type(weight_idx);
        auto k_size = fc_nodes[0]->get_input_shape(weight_idx)[k_axis];
        const bool transpose_b_scale = fc_nodes[0]->get_transpose_b_scale();
        const bool transpose_b_zp = fc_nodes[0]->get_transpose_b_zp();
        // Scale/ZP are [N, groups] when transposed, [groups, N] otherwise.
        auto get_param_n_axis = [](const ov::Output<ov::Node>& output, bool transposed) -> int64_t {
            const auto rank = static_cast<int64_t>(output.get_partial_shape().size());
            return transposed ? 0 : std::max<int64_t>(0, rank - 1);
        };
        std::vector<int64_t> orig_n_sizes;
        // merge weights, scale, zp
        for (auto fc : fc_nodes) {
            if (k_size != fc->get_input_shape(weight_idx)[k_axis]) {
                return false;
            }
            if (weight_dtype != fc->get_input_element_type(weight_idx)) {
                return false;
            }
            if (transpose_b != fc->get_transpose_b() || transpose_b_scale != fc->get_transpose_b_scale() ||
                transpose_b_zp != fc->get_transpose_b_zp() || fc->get_weights_layout() == op::FcWeightsLayout::GNK) {
                return false;
            }
            orig_n_sizes.push_back(fc->get_input_shape(weight_idx)[n_axis]);
        }
        // Concatenates and folds the given constant-like nodes into a Constant right away, instead of relying on ConstantFolding pass:
        // unfolded Concat on weights (e.g. in case of unsupported precision) may then fail the pipeline if the GPU also doesn't support this.
        // So if the concatenation at ov::Model is not possible, the transformation just returns false
        auto concat_and_fold = [](const ov::OutputVector& outputs, int64_t axis, std::string_view name_suffix) -> std::shared_ptr<ov::Node> {
            const auto& reference_shape = outputs.front().get_partial_shape();
            if (!reference_shape.is_static() || axis < 0 || axis >= reference_shape.rank().get_length()) {
                return nullptr;
            }
            for (const auto& output : outputs) {
                const auto& shape = output.get_partial_shape();
                if (!shape.is_static() || shape.rank() != reference_shape.rank() || output.get_element_type() != outputs.front().get_element_type()) {
                    return nullptr;
                }
                for (int64_t dim = 0; dim < shape.rank().get_length(); ++dim) {
                    if (dim != axis && shape[dim] != reference_shape[dim]) {
                        return nullptr;
                    }
                }
            }
            std::shared_ptr<ov::Node> folded = concat_constants(outputs, axis);
            if (!folded) {
                auto concat = std::make_shared<ov::op::v0::Concat>(outputs, axis);
                folded = ov::util::get_constant_from_source(concat);
            }
            if (!folded) {
                GPU_DEBUG_TRACE_DETAIL << "FullyConnectedHorizontalFusion: failed to constant-fold the concat of " << name_suffix << std::endl;
                return nullptr;
            }
            const auto nodes = ov::as_node_vector(outputs);
            folded->set_friendly_name(nodes[0]->get_friendly_name() + std::string(name_suffix));
            ov::copy_runtime_info(nodes, folded);
            return folded;
        };

        // Fold weights and scales before the graph is modified below, so that bailing out leaves the model intact
        auto fused_weight = concat_and_fold(weight_nodes, transpose_b ? 0 : 1, "_fused_weight");
        if (!fused_weight) {
            return false;
        }

        auto fused_scale = concat_and_fold(scale_nodes, get_param_n_axis(scale_nodes[0], transpose_b_scale), "_fused_scale");
        if (!fused_scale) {
            return false;
        }

        std::shared_ptr<ov::Node> fused_zps;
        if (!zp_nodes.empty()) {
            bool single_zp_value = (ov::shape_size(zp_nodes[0].get_shape()) == 1);
            int32_t scalar_zp_val = 0;
            if (single_zp_value) {
                if (auto zp_const = ov::as_type_ptr<ov::op::v0::Constant>(zp_nodes[0].get_node_shared_ptr())) {
                    scalar_zp_val = zp_const->cast_vector<int32_t>()[0];
                } else if (auto zp_convert = ov::as_type_ptr<ov::op::v0::Convert>(zp_nodes[0].get_node_shared_ptr())) {
                    auto zp_const = ov::as_type_ptr<ov::op::v0::Constant>(zp_convert->get_input_node_shared_ptr(0));
                    scalar_zp_val = zp_const->cast_vector<int32_t>()[0];
                }
                fused_zps = zp_nodes[0].get_node_shared_ptr();
            }
            if (single_zp_value) {
                for (size_t i = 1; i < zp_nodes.size(); ++i) {
                    bool current_is_scalar = (ov::shape_size(zp_nodes[i].get_shape()) == 1);
                    if (!current_is_scalar) {
                        return false;
                    }
                    // validate all zp values are same
                    int32_t cur_zp_val = 0;
                    if (auto zp_const = ov::as_type_ptr<ov::op::v0::Constant>(zp_nodes[i].get_node_shared_ptr())) {
                        cur_zp_val = zp_const->cast_vector<int32_t>()[0];
                    } else if (auto zp_convert = ov::as_type_ptr<ov::op::v0::Convert>(zp_nodes[i].get_node_shared_ptr())) {
                        auto zp_const = ov::as_type_ptr<ov::op::v0::Constant>(zp_convert->get_input_node_shared_ptr(0));
                        cur_zp_val = zp_const->cast_vector<int32_t>()[0];
                    } else {
                        OPENVINO_THROW("Unsupported zp input node for FC horizontal fusion");
                    }
                    if (cur_zp_val != scalar_zp_val) {
                        return false;
                    }
                }
            } else {
                fused_zps = concat_and_fold(zp_nodes, get_param_n_axis(zp_nodes[0], transpose_b_zp), "_fused_zps");
                if (!fused_zps) {
                    return false;
                }
            }
        }

        // Biases are processed last, as only here the graph gets modified: all the checks that may decline the fusion are done by now
        // check if the FCs do not have bias inputs, but all of the fc has a bias add user, set them as bias inputs
        // Currently horizontal fusing is applied only when fusing is applied for N dim
        // Also, fuse biases for the last dimension too, if
        // - Biases are constant
        // - Rank of the bias shapes are same
        // - all other dims except last dim is 1 (e.g., [1, 1, N])
        size_t n_bias_users = 0;
        bool bias_from_add_users = false;
        if (bias_nodes.empty()) {
            for (auto fc : fc_nodes) {
                if (fc->get_users().size() == 1 && fc->get_users()[0]->get_type_info() == ov::opset1::Add::get_type_info_static() &&
                    ov::is_type<ov::op::v0::Constant>(fc->get_users()[0]->inputs()[1].get_source_output().get_node())) {
                    auto bias_input1_shape = fc->get_users()[0]->get_input_partial_shape(1).get_shape();
                    if (bias_rank == -1) {
                        bias_rank = static_cast<int32_t>(bias_input1_shape.size());
                    }
                    if (bias_rank != static_cast<int32_t>(bias_input1_shape.size())) {
                        break;
                    }
                    size_t ndim_size = bias_input1_shape.back();
                    // allow only [1, 1, N] shape bias
                    if (std::accumulate(bias_input1_shape.begin(), bias_input1_shape.end(), static_cast<size_t>(1), std::multiplies<size_t>()) != ndim_size) {
                        break;
                    }
                    n_bias_users++;
                }
            }

            if (n_bias_users == fc_nodes.size()) {
                for (size_t i = 0; i < fc_nodes.size(); ++i) {
                    auto orig_fc = fc_nodes[i];
                    auto bias_node = orig_fc->get_users()[0];
                    bias_nodes.push_back(bias_node->input_value(1));
                }
                bias_from_add_users = true;
            }
        }

        std::shared_ptr<ov::Node> fused_bias;
        if (bias_nodes.size() == fc_nodes.size()) {
            fused_bias = concat_and_fold(bias_nodes, bias_rank - 1, "_fused_bias");
            if (!fused_bias) {
                return false;
            }
        } else {
            fused_bias = std::make_shared<op::Placeholder>();
        }

        if (bias_from_add_users) {
            for (size_t i = 0; i < fc_nodes.size(); ++i) {
                auto orig_fc = fc_nodes[i];
                auto bias_node = orig_fc->get_users()[0];
                GPU_DEBUG_TRACE_DETAIL << "Set Add op user " << bias_node->get_friendly_name() << " as the FC " << orig_fc->get_friendly_name()
                                       << "'s bias input" << std::endl;
                auto bias_const = orig_fc->get_users()[0]->input_value(1);
                auto orig_users_of_bias_user = bias_node->get_users();
                ov::OutputVector fc_inputs = orig_fc->input_values();
                fc_inputs[2] = bias_const;
                auto new_fc = orig_fc->clone_with_new_inputs(fc_inputs);
                new_fc->set_friendly_name(orig_fc->get_friendly_name() + "_with_bias");
                ov::copy_runtime_info(orig_fc, new_fc);
                for (auto u : orig_users_of_bias_user) {
                    for (size_t idx = 0; idx < u->inputs().size(); ++idx) {
                        if (u->get_input_node_shared_ptr(idx) == bias_node) {
                            u->input(idx).replace_source_output(new_fc->output(0));
                        }
                    }
                }
                fc_nodes[i] = ov::as_type_ptr<op::FullyConnectedCompressed>(new_fc);
                bias_node->clear_control_dependencies();
                orig_fc->clear_control_dependencies();
            }
        }

        // Create new fc with merged weights, bias, scale, zp. GNK FCs are rejected above, so the default NK / KN layout is correct.
        std::shared_ptr<ov::Node> new_fc;
        if (fused_zps) {
            new_fc = std::make_shared<op::FullyConnectedCompressed>(input,
                                                                    fused_weight,
                                                                    fused_bias,
                                                                    fused_scale,
                                                                    fused_zps,
                                                                    fc_nodes[0]->get_output_type(),
                                                                    transpose_b,
                                                                    fc_nodes[0]->get_transpose_b_scale(),
                                                                    fc_nodes[0]->get_transpose_b_zp());
        } else {
            new_fc = std::make_shared<op::FullyConnectedCompressed>(input,
                                                                    fused_weight,
                                                                    fused_bias,
                                                                    fused_scale,
                                                                    fc_nodes[0]->get_output_type(),
                                                                    transpose_b,
                                                                    fc_nodes[0]->get_transpose_b_scale(),
                                                                    fc_nodes[0]->get_transpose_b_zp());
        }

        auto new_fc_name = fc_nodes[0]->get_friendly_name() + "_fused_" + std::to_string(fc_nodes.size()) + "FCs";
        new_fc->set_friendly_name(new_fc_name);
        copy_runtime_info(fc_nodes_vec, new_fc);

        // Split output and connect to the orig users
        auto split_name = fc_nodes[0]->get_friendly_name() + "_split";
        auto axis_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {new_fc->get_output_partial_shape(0).size() - 1});
        auto split_size = fc_nodes.size();
        auto split_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{split_size}, orig_n_sizes);
        auto output_split = std::make_shared<ov::op::v1::VariadicSplit>(new_fc, axis_const, split_const);
        copy_runtime_info(fc_nodes_vec, output_split);
        output_split->set_friendly_name(split_name);
        for (size_t i = 0; i < fc_nodes.size(); ++i) {
            auto org_fc = fc_nodes[i];
            for (auto u : org_fc->get_users()) {
                for (size_t idx = 0; idx < u->inputs().size(); ++idx) {
                    if (u->get_input_node_shared_ptr(idx) == org_fc) {
                        u->input(idx).replace_source_output(output_split->output(i));
                    }
                }
            }
            org_fc->clear_control_dependencies();
        }

        // Merge scalar multiply layers into one when all scalar constants have the same value.
        //
        //          FusedFC                     FusedFC
        //             |                           |
        //       VariadicSplit      ==>         new_Mul  (to be fused with FusedFC)
        //      /      |      \                    |
        //    Mul     Mul     Mul            VariadicSplit
        //     |       |       |             |     |     |
        const auto is_scalar_const = [](const ov::Output<ov::Node>& output) -> bool {
            if (!ov::is_type<ov::op::v0::Constant>(output.get_node())) {
                return false;
            }
            const auto shape = output.get_partial_shape();
            if (shape.is_dynamic()) {
                return false;
            }
            return ov::shape_size(shape.to_shape()) == 1;
        };

        std::vector<float> const_values;
        bool can_be_merged = true;
        std::shared_ptr<ov::op::v0::Constant> const_node = nullptr;
        for (auto& output : output_split->outputs()) {
            if (output.get_target_inputs().size() != 1) {
                can_be_merged = false;
                break;
            }
            auto* target_node = output.get_target_inputs().begin()->get_node();
            if (!ov::is_type<ov::op::v1::Multiply>(target_node)) {
                can_be_merged = false;
                break;
            }

            for (auto& input : target_node->inputs()) {
                if (input.get_source_output() != output) {
                    if (is_scalar_const(input.get_source_output())) {
                        const_node = ov::as_type_ptr<ov::op::v0::Constant>(input.get_source_output().get_node_shared_ptr());
                        const_values.emplace_back(const_node->cast_vector<float>()[0]);
                    } else {
                        can_be_merged = false;
                        break;
                    }
                }
            }
        }

        if (const_values.size() != split_size || !std::equal(const_values.begin() + 1, const_values.end(), const_values.begin())) {
            can_be_merged = false;
        }

        if (can_be_merged) {
            auto new_mul = std::make_shared<ov::op::v1::Multiply>(new_fc, const_node);
            new_mul->set_friendly_name(new_fc->get_friendly_name() + "_mul");
            ov::NodeVector fused_mul_nodes;
            output_split->input(0).replace_source_output(new_mul);
            for (auto& output : output_split->outputs()) {
                auto* target_node = output.get_target_inputs().begin()->get_node();
                fused_mul_nodes.push_back(target_node->shared_from_this());
                ov::replace_output_update_name(target_node->output(0), output);
            }
            ov::copy_runtime_info(fused_mul_nodes, new_mul);
        }

        GPU_DEBUG_TRACE_DETAIL << "Created a new fused FC " << new_fc_name << std::endl;
        return true;
    };

    auto m = std::make_shared<ov::pass::pattern::Matcher>(target_fc, "FullyConnectedHorizontalFusion");
    this->register_matcher(m, callback);
}

}  // namespace ov::intel_gpu
