// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "vision_merger_compiled_model.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <utility>

#include "../../logging.hpp"
#include "../../util.hpp"
#include "intel_npu/config/npuw.hpp"
#include "intel_npu/npuw_private_properties.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/type/float16.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/runtime/make_tensor.hpp"

namespace {
std::string port_name(const ov::Output<const ov::Node>& port) {
    const auto& names = port.get_names();
    return names.empty() ? port.get_node()->get_friendly_name() : port.get_any_name();
}

std::vector<std::size_t> dynamic_dims(const ov::PartialShape& shape) {
    OPENVINO_ASSERT(shape.rank().is_static(), "NPUW_VISION_MERGER: ports of a dynamic rank are not supported");
    std::vector<std::size_t> dims;
    for (std::size_t d = 0; d < shape.size(); ++d) {
        if (shape[d].is_dynamic()) {
            dims.push_back(d);
        }
    }
    return dims;
}

// The first `len` elements of `tensor` along each of `dims`.
ov::SoPtr<ov::ITensor> prefix_view(ov::SoPtr<ov::ITensor> tensor,
                                   const std::vector<std::size_t>& dims,
                                   const ov::Shape& valid_shape) {
    for (const auto d : dims) {
        tensor = ov::npuw::util::view(tensor, d, 0, valid_shape[d]);
    }
    return tensor;
}

// ITensor::copy_to moves one element per memcpy once the strides of the two tensors differ, so copy whole
// innermost rows whenever both sides keep them contiguous.
void copy_rows(const ov::SoPtr<ov::ITensor>& src, const ov::SoPtr<ov::ITensor>& dst) {
    const auto& shape = src->get_shape();
    const auto elem_size = src->get_element_type().size();
    const auto& src_strides = src->get_strides();
    const auto& dst_strides = dst->get_strides();
    const auto rank = shape.size();
    if (rank == 0 || src->get_element_type() != dst->get_element_type() || src->get_element_type().bitwidth() < 8 ||
        src_strides.back() != elem_size || dst_strides.back() != elem_size) {
        src->copy_to(dst._ptr);
        return;
    }
    if (ov::shape_size(shape) == 0) {
        return;
    }

    const auto row_bytes = shape.back() * elem_size;
    const auto rows = ov::shape_size(shape) / shape.back();
    const auto* src_base = static_cast<const uint8_t*>(src->data());
    auto* dst_base = static_cast<uint8_t*>(dst->data());
    std::vector<std::size_t> index(rank - 1, 0);
    for (std::size_t row = 0; row < rows; ++row) {
        std::size_t src_offset = 0;
        std::size_t dst_offset = 0;
        for (std::size_t d = 0; d + 1 < rank; ++d) {
            src_offset += index[d] * src_strides[d];
            dst_offset += index[d] * dst_strides[d];
        }
        std::memcpy(dst_base + dst_offset, src_base + src_offset, row_bytes);
        for (std::size_t d = rank - 1; d-- > 0;) {
            if (++index[d] < shape[d]) {
                break;
            }
            index[d] = 0;
        }
    }
}

// Ops that keep the values of the attention mask, so a -inf written into its Parameter reaches the SDPA unchanged.
bool keeps_mask_values(const ov::Node* node) {
    if (const auto convert = ov::as_type<const ov::op::v0::Convert>(node)) {
        return convert->get_destination_type().is_real();
    }
    return ov::is_type<ov::op::v1::Reshape>(node) || ov::is_type<ov::op::v0::Unsqueeze>(node) ||
           ov::is_type<ov::op::v0::Squeeze>(node) || ov::is_type<ov::op::util::BroadcastBase>(node);
}

bool is_supported_mask_type(const ov::element::Type& type) {
    return type == ov::element::f32 || type == ov::element::f16;
}

template <typename T>
void fill_neg_inf(const ov::SoPtr<ov::ITensor>& view, const T& neg_inf) {
    const auto& view_shape = view->get_shape();
    const auto& strides = view->get_strides();
    auto* base = static_cast<uint8_t*>(view->data());
    for (std::size_t b = 0; b < view_shape[0]; ++b) {
        for (std::size_t r = 0; r < view_shape[1]; ++r) {
            auto* row = base + b * strides[0] + r * strides[1];
            if (strides[2] == sizeof(T)) {
                std::fill_n(reinterpret_cast<T*>(row), view_shape[2], neg_inf);
                continue;
            }
            for (std::size_t c = 0; c < view_shape[2]; ++c) {
                *reinterpret_cast<T*>(row + c * strides[2]) = neg_inf;
            }
        }
    }
}

void zero_view(const ov::SoPtr<ov::ITensor>& view) {
    const auto& shape = view->get_shape();
    const auto& strides = view->get_strides();
    const auto elem_size = view->get_element_type().size();
    OPENVINO_ASSERT(view->get_element_type().bitwidth() >= 8, "NPUW_VISION_MERGER: sub-byte inputs are not supported");
    if (shape.empty() || ov::shape_size(shape) == 0) {
        return;
    }
    const bool contiguous_rows = strides.back() == elem_size;
    const auto rows = ov::shape_size(shape) / shape.back();
    auto* base = static_cast<uint8_t*>(view->data());
    std::vector<std::size_t> index(shape.size() - 1, 0);
    for (std::size_t row = 0; row < rows; ++row) {
        std::size_t offset = 0;
        for (std::size_t d = 0; d + 1 < shape.size(); ++d) {
            offset += index[d] * strides[d];
        }
        if (contiguous_rows) {
            std::memset(base + offset, 0, shape.back() * elem_size);
        } else {
            for (std::size_t c = 0; c < shape.back(); ++c) {
                std::memset(base + offset + c * strides.back(), 0, elem_size);
            }
        }
        for (std::size_t d = shape.size() - 1; d-- > 0;) {
            if (++index[d] < shape[d]) {
                break;
            }
            index[d] = 0;
        }
    }
}

// Zeroes what lies past the first `valid_len` elements of each of `dims`; the caller overwrites the rest.
void zero_padding(const ov::SoPtr<ov::ITensor>& tensor, const std::vector<std::size_t>& dims, std::size_t valid_len) {
    for (const auto d : dims) {
        const auto len = tensor->get_shape()[d];
        if (valid_len < len) {
            zero_view(ov::npuw::util::view(tensor, d, valid_len, len - valid_len));
        }
    }
}

void block_padded_keys(const ov::SoPtr<ov::ITensor>& mask, std::size_t valid_len) {
    const auto& shape = mask->get_shape();
    if (valid_len >= shape[2]) {
        return;
    }
    auto blocked =
        ov::npuw::util::view(ov::npuw::util::view(mask, 1, 0, valid_len), 2, valid_len, shape[2] - valid_len);
    if (mask->get_element_type() == ov::element::f16) {
        fill_neg_inf(blocked, ov::float16::from_bits(0xFC00));
    } else {
        fill_neg_inf(blocked, -std::numeric_limits<float>::infinity());
    }
}
}  // anonymous namespace

std::vector<bool> ov::npuw::find_attention_mask_inputs(const std::shared_ptr<const ov::Model>& model) {
    std::vector<bool> is_mask;
    for (const auto& param : model->get_parameters()) {
        std::set<const ov::Node*> visited;
        std::vector<const ov::Node*> pending{param.get()};
        bool found = false;
        while (!pending.empty() && !found) {
            const auto* node = pending.back();
            pending.pop_back();
            for (const auto& output : node->outputs()) {
                for (const auto& target : output.get_target_inputs()) {
                    const auto* consumer = target.get_node();
                    if (ov::is_type<ov::op::v13::ScaledDotProductAttention>(consumer)) {
                        constexpr std::size_t attn_mask_idx = 3;
                        found = found || target.get_index() == attn_mask_idx;
                    } else if (keeps_mask_values(consumer) && visited.insert(consumer).second) {
                        pending.push_back(consumer);
                    }
                }
            }
        }
        is_mask.push_back(found);
    }
    return is_mask;
}

void ov::npuw::VisionMergerCompiledModel::find_attention_masks(const std::shared_ptr<ov::Model>& model) {
    const auto structural = find_attention_mask_inputs(model);
    for (std::size_t i = 0; i < structural.size(); ++i) {
        const bool square =
            model->input(i).get_partial_shape().size() == 3 && m_in_dyn_dims[i] == std::vector<std::size_t>{1, 2};
        OPENVINO_ASSERT(!structural[i] || m_in_dyn_dims[i].empty() || square,
                        "NPUW_VISION_MERGER: input '",
                        port_name(model->input(i)),
                        "' feeds the attention mask of a ScaledDotProductAttention, but only a [1, N, N] mask can "
                        "have its padded keys hidden");
        m_in_is_mask.push_back(structural[i] && square);
    }
}

ov::npuw::VisionMergerCompiledModel::VisionMergerCompiledModel(const std::shared_ptr<ov::Model>& model,
                                                               const std::shared_ptr<const ov::IPlugin>& plugin,
                                                               const ov::AnyMap& properties)
    : ov::npuw::ICompiledModel(model, plugin) {
    const auto enabled_key = ov::intel_npu::npuw::vision_merger::enabled.name();
    const auto max_len_key = ov::intel_npu::npuw::vision_merger::max_len.name();

    const auto max_len_it = properties.find(max_len_key);
    m_max_len = max_len_it != properties.end() ? max_len_it->second.as<std::size_t>()
                                               : ::intel_npu::NPUW_VISION_MERGER_MAX_LEN::defaultValue();
    OPENVINO_ASSERT(m_max_len > 0, "NPUW_VISION_MERGER_MAX_LEN must be greater than 0");

    std::map<std::size_t, ov::PartialShape> static_shapes;
    for (std::size_t i = 0; i < model->inputs().size(); ++i) {
        auto shape = model->input(i).get_partial_shape();
        m_in_dyn_dims.push_back(dynamic_dims(shape));
        for (const auto d : m_in_dyn_dims.back()) {
            shape[d] = m_max_len;
        }
        if (!m_in_dyn_dims.back().empty()) {
            static_shapes[i] = shape;
        }
    }
    OPENVINO_ASSERT(!static_shapes.empty(), "NPUW_VISION_MERGER: the model has no dynamic input dimension to pin");
    for (std::size_t i = 0; i < model->outputs().size(); ++i) {
        m_out_dyn_dims.push_back(dynamic_dims(model->output(i).get_partial_shape()));
    }
    find_attention_masks(model);

    auto static_model = model->clone();
    static_model->reshape(static_shapes);
    OPENVINO_ASSERT(!static_model->is_dynamic(),
                    "NPUW_VISION_MERGER: the model is still dynamic after its inputs are pinned to ",
                    m_max_len);

    auto inner_properties = properties;
    inner_properties.erase(enabled_key);
    inner_properties.erase(max_len_key);
    LOG_INFO("Compiling the vision merger for " << m_max_len << " tokens");
    m_inner = ov::npuw::ICompiledModel::create(static_model, plugin, inner_properties);
}

ov::npuw::VisionMergerCompiledModel::VisionMergerCompiledModel(const std::shared_ptr<ov::Model>& model,
                                                               const std::shared_ptr<ov::npuw::ICompiledModel>& inner,
                                                               const std::shared_ptr<const ov::IPlugin>& plugin,
                                                               std::size_t max_len)
    : ov::npuw::ICompiledModel(model, plugin),
      m_inner(inner),
      m_max_len(max_len) {
    for (const auto& input : model->inputs()) {
        m_in_dyn_dims.push_back(dynamic_dims(input.get_partial_shape()));
    }
    for (const auto& output : model->outputs()) {
        m_out_dyn_dims.push_back(dynamic_dims(output.get_partial_shape()));
    }
    find_attention_masks(model);
}

void ov::npuw::VisionMergerCompiledModel::export_model(std::ostream&) const {
    OPENVINO_THROW("NPUW_VISION_MERGER: exporting the compiled model is not supported");
}

std::shared_ptr<const ov::Model> ov::npuw::VisionMergerCompiledModel::get_runtime_model() const {
    return m_inner->get_runtime_model();
}

void ov::npuw::VisionMergerCompiledModel::set_property(const ov::AnyMap& properties) {
    m_inner->set_property(properties);
}

ov::Any ov::npuw::VisionMergerCompiledModel::get_property(const std::string& name) const {
    if (name == ov::intel_npu::npuw::vision_merger::enabled.name()) {
        return true;
    }
    if (name == ov::intel_npu::npuw::vision_merger::max_len.name()) {
        return static_cast<uint64_t>(m_max_len);
    }
    return m_inner->get_property(name);
}

void ov::npuw::VisionMergerCompiledModel::release_memory() {
    m_inner->release_memory();
}

std::shared_ptr<ov::ISyncInferRequest> ov::npuw::VisionMergerCompiledModel::create_sync_infer_request() const {
    auto self = std::static_pointer_cast<const VisionMergerCompiledModel>(shared_from_this());
    return std::make_shared<VisionMergerInferRequest>(self, m_inner->create_infer_request());
}

ov::npuw::VisionMergerInferRequest::VisionMergerInferRequest(
    const std::shared_ptr<const VisionMergerCompiledModel>& compiled_model,
    std::shared_ptr<ov::IAsyncInferRequest> inner_request)
    : ov::ISyncInferRequest(compiled_model),
      m_model(compiled_model),
      m_inner(std::move(inner_request)) {
    OPENVINO_ASSERT(m_inner != nullptr, "NPUW_VISION_MERGER: the inner compiled model returned a null request");

    for (std::size_t i = 0; i < get_inputs().size(); ++i) {
        const auto& port = get_inputs()[i];
        OPENVINO_ASSERT(!m_model->is_attention_mask(i) || is_supported_mask_type(port.get_element_type()),
                        "NPUW_VISION_MERGER: the attention mask '",
                        port_name(port),
                        "' has an unsupported type ",
                        port.get_element_type(),
                        ", only f32 and f16 are supported");
    }

    m_profile.report_on_die = ov::npuw::profiling_enabled();
    m_profile.area = "vision_merger/execution";

    // The base request leaves the public tensors empty. Callers (GenAI) read the static dimensions of a
    // dynamic input off its tensor before filling it, so keep them and zero only the dynamic ones.
    for (const auto& ports : {get_inputs(), get_outputs()}) {
        for (const auto& port : ports) {
            allocate_tensor(port, [&port](ov::SoPtr<ov::ITensor>& tensor) {
                const auto& partial_shape = port.get_partial_shape();
                ov::Shape shape;
                for (const auto& dim : partial_shape) {
                    shape.push_back(dim.is_static() ? dim.get_length() : 0);
                }
                tensor = ov::get_tensor_impl(ov::Tensor(port.get_element_type(), shape));
            });
        }
    }
}

std::size_t ov::npuw::VisionMergerInferRequest::valid_len() const {
    const auto& ports = get_inputs();
    std::optional<std::size_t> len;
    for (std::size_t i = 0; i < ports.size(); ++i) {
        const auto& dims = m_model->dynamic_input_dims()[i];
        const auto tensor = get_tensor(ports[i]);
        OPENVINO_ASSERT(tensor, "NPUW_VISION_MERGER: input '", port_name(ports[i]), "' is not set");
        OPENVINO_ASSERT(ports[i].get_partial_shape().compatible(ov::PartialShape(tensor->get_shape())),
                        "NPUW_VISION_MERGER: input '",
                        port_name(ports[i]),
                        "' has shape ",
                        tensor->get_shape(),
                        " which does not match the port shape ",
                        ports[i].get_partial_shape());
        if (dims.empty()) {
            continue;
        }
        for (const auto d : dims) {
            const auto dim_len = tensor->get_shape()[d];
            OPENVINO_ASSERT(!len || *len == dim_len,
                            "NPUW_VISION_MERGER: the dynamic dimensions of the inputs disagree, input '",
                            port_name(ports[i]),
                            "' has ",
                            dim_len,
                            " where ",
                            *len,
                            " is expected. Every dynamic dimension must have the same length, models with a "
                            "differently sized dynamic input (e.g. the Qwen2.5-VL window_index) are not supported");
            len = dim_len;
        }
    }
    OPENVINO_ASSERT(len && *len > 0 && *len <= m_model->max_len(),
                    "NPUW_VISION_MERGER: ",
                    len ? *len : 0,
                    " tokens do not fit NPUW_VISION_MERGER_MAX_LEN=",
                    m_model->max_len());
    return *len;
}

void ov::npuw::VisionMergerInferRequest::infer() {
    std::lock_guard<std::mutex> lock(m_mutex);

    const auto len = valid_len();
    const auto max_len = m_model->max_len();
    const auto& in_ports = get_inputs();
    const auto& out_ports = get_outputs();
    const auto& inner_in_ports = m_model->inner()->inputs();
    const auto& inner_out_ports = m_model->inner()->outputs();

    m_profile["1.pad_inputs"].record([&]() {
        for (std::size_t i = 0; i < in_ports.size(); ++i) {
            const auto& dims = m_model->dynamic_input_dims()[i];
            const auto src = get_tensor(in_ports[i]);
            if (dims.empty()) {
                m_inner->set_tensor(inner_in_ports[i], src);
                continue;
            }
            auto dst = m_inner->get_tensor(inner_in_ports[i]);
            const bool is_mask = m_model->is_attention_mask(i);
            // The padded key columns of a mask are set to -inf below, so only its padded query rows need zeroing.
            zero_padding(dst, is_mask ? std::vector<std::size_t>{dims.front()} : dims, len);
            copy_rows(src, prefix_view(dst, dims, src->get_shape()));
            if (is_mask) {
                block_padded_keys(dst, len);
            }
        }
    });

    m_profile["2.inner_infer"].record([&]() {
        m_inner->infer();
    });

    m_profile["3.copy_outputs"].record([&]() {
        for (std::size_t i = 0; i < out_ports.size(); ++i) {
            const auto& dims = m_model->dynamic_output_dims()[i];
            const auto src = m_inner->get_tensor(inner_out_ports[i]);
            if (dims.empty()) {
                src->copy_to(get_tensor(out_ports[i])._ptr);
                continue;
            }
            auto valid_shape = src->get_shape();
            for (const auto d : dims) {
                // Outputs such as the merged vision tokens shrink by a fixed ratio against the input length.
                OPENVINO_ASSERT((valid_shape[d] * len) % max_len == 0,
                                "NPUW_VISION_MERGER: ",
                                len,
                                " tokens do not map to a whole number of rows of output '",
                                port_name(out_ports[i]),
                                "'");
                valid_shape[d] = valid_shape[d] * len / max_len;
            }
            auto dst = get_tensor(out_ports[i]);
            dst->set_shape(valid_shape);
            copy_rows(prefix_view(src, dims, valid_shape), dst);
        }
    });
}

void ov::npuw::VisionMergerInferRequest::check_tensors() const {
    // The public ports are dynamic: lengths are validated and padded by infer().
}

std::vector<ov::SoPtr<ov::IVariableState>> ov::npuw::VisionMergerInferRequest::query_state() const {
    return {};
}

std::vector<ov::ProfilingInfo> ov::npuw::VisionMergerInferRequest::get_profiling_info() const {
    return m_inner->get_profiling_info();
}
