// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "bagel_infer_request.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "bagel_utils.hpp"
#include "npuw/infer_request_utils.hpp"
#include "npuw/util.hpp"
#include "openvino/runtime/iremote_tensor.hpp"
#include "openvino/runtime/make_tensor.hpp"

namespace {

// fp16 lowest: lower bound of supported finite shifted biases in variant masks
using ov::npuw::bagel::kMaskedOut;

ov::Shape zero_dynamic_dims(const ov::PartialShape& shape) {
    ov::Shape result;
    for (const auto& dim : shape) {
        result.push_back(dim.is_static() ? dim.get_length() : 0);
    }
    return result;
}

uint8_t* bytes(const ov::SoPtr<ov::ITensor>& tensor) {
    return static_cast<uint8_t*>(tensor->data());
}

// Copies `rows` leading rows of `src` into `dst`; both are row-major with equal row size
void copy_rows(const ov::SoPtr<ov::ITensor>& src, const ov::SoPtr<ov::ITensor>& dst, std::size_t rows) {
    OPENVINO_ASSERT(src->get_element_type() == dst->get_element_type(), "NPUW_BAGEL: element type mismatch");
    const auto row_bytes =
        src->get_shape().empty() || src->get_shape()[0] == 0 ? 0 : src->get_byte_size() / src->get_shape()[0];
    if (rows == 0 || row_bytes == 0) {
        return;
    }
    std::memcpy(bytes(dst), bytes(src), rows * row_bytes);
}

// Zeroes rows [off, off + rows) of a row-major tensor
void zero_rows(const ov::SoPtr<ov::ITensor>& dst, std::size_t off, std::size_t rows) {
    const auto row_bytes =
        dst->get_shape().empty() || dst->get_shape()[0] == 0 ? 0 : dst->get_byte_size() / dst->get_shape()[0];
    if (rows == 0 || row_bytes == 0) {
        return;
    }
    std::memset(bytes(dst) + off * row_bytes, 0, rows * row_bytes);
}

// Copies a [1, K, len, D] block between tensors with different lengths on axis 2
void copy_seq_block(const ov::SoPtr<ov::ITensor>& src,
                    std::size_t src_off,
                    const ov::SoPtr<ov::ITensor>& dst,
                    std::size_t dst_off,
                    std::size_t len) {
    OPENVINO_ASSERT(src->get_element_type() == dst->get_element_type(), "NPUW_BAGEL: element type mismatch");
    const auto& ss = src->get_shape();
    const auto& ds = dst->get_shape();
    OPENVINO_ASSERT(ss.size() == 4 && ds.size() == 4 && ss[1] == ds[1] && ss[3] == ds[3],
                    "NPUW_BAGEL: incompatible KV block shapes ",
                    ss,
                    " and ",
                    ds);
    if (len == 0) {
        return;
    }
    const auto heads = ss[1];
    const auto row_bytes = ss[3] * src->get_element_type().size();
    for (std::size_t h = 0; h < heads; ++h) {
        std::memcpy(bytes(dst) + (h * ds[2] + dst_off) * row_bytes,
                    bytes(src) + (h * ss[2] + src_off) * row_bytes,
                    len * row_bytes);
    }
}

// Zeroes rows [off, off + len) on axis 2 of every head of a [1, K, len, D] tensor
void zero_seq_block(const ov::SoPtr<ov::ITensor>& dst, std::size_t off, std::size_t len) {
    if (len == 0) {
        return;
    }
    const auto& ds = dst->get_shape();
    const auto row_bytes = ds[3] * dst->get_element_type().size();
    for (std::size_t h = 0; h < ds[1]; ++h) {
        std::memset(bytes(dst) + (h * ds[2] + off) * row_bytes, 0, len * row_bytes);
    }
}

// The raw copies above need host memory laid out contiguously
bool is_plain_host_tensor(const ov::SoPtr<ov::ITensor>& tensor) {
    return !std::dynamic_pointer_cast<ov::IRemoteTensor>(tensor._ptr) && tensor->is_continuous();
}

}  // namespace

ov::npuw::BagelInferRequest::BagelInferRequest(std::shared_ptr<const BagelCompiledModel> compiled_model)
    : ov::ISyncInferRequest(compiled_model),
      m_compiled_model(std::move(compiled_model)),
      m_pending(m_compiled_model->outputs().size(), false),
      m_bound(m_compiled_model->outputs().size(), false) {
    const auto& inputs = m_compiled_model->inputs();
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        for (const auto& name : inputs[i].get_names()) {
            m_input_idx.emplace(name, i);
        }
    }
    for (const auto& ports : {m_compiled_model->inputs(), m_compiled_model->outputs()}) {
        for (const auto& port : ports) {
            ov::ISyncInferRequest::set_tensor(
                port,
                ov::make_tensor(port.get_element_type(), zero_dynamic_dims(port.get_partial_shape())));
        }
    }
}

std::size_t ov::npuw::BagelInferRequest::max_live_requests() const noexcept {
    constexpr std::size_t kMaxLiveRequests = 2;
    const auto cap = m_compiled_model->mode() == BagelCompiledModel::Mode::LANGUAGE_MODEL
                         ? m_compiled_model->max_lm_variants()
                         : m_compiled_model->max_shape_variants();
    return cap > 0 ? std::min<std::size_t>(kMaxLiveRequests, cap) : kMaxLiveRequests;
}

void ov::npuw::BagelInferRequest::evict_oldest_variant() {
    if (m_variants.empty()) {
        return;
    }
    const auto oldest = std::min_element(m_variants.begin(), m_variants.end(), [](const auto& a, const auto& b) {
        return a.second.last_use < b.second.last_use;
    });
    if (m_last == &oldest->second) {
        m_last = nullptr;
        m_last_past.clear();
        std::fill(m_pending.begin(), m_pending.end(), false);
    }
    m_variants.erase(oldest);
}

ov::npuw::BagelInferRequest::Variant& ov::npuw::BagelInferRequest::variant_for(
    const ov::SoPtr<ov::ICompiledModel>& compiled) {
    auto& variant = create_variant(compiled);
    variant.last_use = ++m_use_count;

    // Each request holds its own host buffers; only the most recently used ones are kept, the compiled
    // variants stay cached so a released request is only re-created, not recompiled
    const auto limit = max_live_requests();
    while (m_variants.size() > limit) {
        evict_oldest_variant();
    }
    return variant;
}

ov::npuw::BagelInferRequest::Variant& ov::npuw::BagelInferRequest::create_variant(
    const ov::SoPtr<ov::ICompiledModel>& compiled) {
    auto it = m_variants.find(compiled._ptr.get());
    if (it != m_variants.end()) {
        return it->second;
    }
    Variant variant;
    variant.request = compiled->create_infer_request();
    // Variants are reshaped clones of the same model, so input ports keep their order
    OPENVINO_ASSERT(compiled->inputs().size() == m_compiled_model->inputs().size(),
                    "NPUW_BAGEL: static variant inputs differ from the model inputs");
    variant.inputs = compiled->inputs();
    const auto& inner = compiled->outputs();
    for (std::size_t i = 0; i < m_compiled_model->outputs().size(); ++i) {
        if (inner.size() == m_compiled_model->outputs().size()) {
            variant.outputs.push_back(inner[i]);
            continue;
        }
        // Some outputs were dropped from the variant, so the rest is matched by name
        variant.outputs.push_back(util::find_port_by_names(inner, m_compiled_model->outputs()[i].get_names()));
    }
    return m_variants.emplace(compiled._ptr.get(), std::move(variant)).first->second;
}

ov::SoPtr<ov::ITensor> ov::npuw::BagelInferRequest::input(const std::string& name) const {
    const auto it = m_input_idx.find(name);
    OPENVINO_ASSERT(it != m_input_idx.end(), "NPUW_BAGEL: model has no input ", name);
    const auto tensor = ov::ISyncInferRequest::get_tensor(m_compiled_model->inputs()[it->second]);
    if (tensor->is_continuous()) {
        return tensor;
    }
    // The copy routines read raw packed memory, so a strided view is packed first
    auto contiguous = ov::make_tensor(tensor->get_element_type(), tensor->get_shape());
    tensor->copy_to(contiguous);
    return contiguous;
}

ov::SoPtr<ov::ITensor> ov::npuw::BagelInferRequest::inner_input(const Variant& variant, const std::string& name) const {
    return variant.request->get_tensor(variant.inputs[m_input_idx.at(name)]);
}

void ov::npuw::BagelInferRequest::infer() {
    if (m_compiled_model->mode() == BagelCompiledModel::Mode::LANGUAGE_MODEL) {
        infer_language_model();
    } else {
        infer_per_shape();
    }
}

void ov::npuw::BagelInferRequest::infer_per_shape() {
    BagelCompiledModel::ShapeKey key;
    for (const auto& port : m_compiled_model->inputs()) {
        const auto tensor = ov::ISyncInferRequest::get_tensor(port);
        OPENVINO_ASSERT(tensor->get_element_type() == port.get_element_type(),
                        "NPUW_BAGEL: input ",
                        port.get_any_name(),
                        " must be ",
                        port.get_element_type(),
                        ", got ",
                        tensor->get_element_type());
        OPENVINO_ASSERT(port.get_partial_shape().compatible(ov::PartialShape(tensor->get_shape())),
                        "NPUW_BAGEL: input ",
                        port.get_any_name(),
                        " has incompatible shape ",
                        tensor->get_shape());
        key.push_back(tensor->get_shape());
    }
    // Release the oldest live request before compiling a new variant so an evicted compiled model
    // is not kept alive during compilation
    if (!m_compiled_model->has_shape_variant(key) && m_variants.size() >= max_live_requests()) {
        evict_oldest_variant();
    }
    auto& variant = variant_for(m_compiled_model->shape_variant(key));
    const auto& inputs = m_compiled_model->inputs();
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        variant.request->set_tensor(variant.inputs[i], ov::ISyncInferRequest::get_tensor(inputs[i]));
    }
    variant.request->infer();
    m_last = &variant;
    const auto& outputs = m_compiled_model->outputs();
    for (std::size_t i = 0; i < outputs.size(); ++i) {
        // Copy into the outer tensor so buffers installed with set_tensor() and handles already handed out
        // stay valid; copy_to() also resizes a dynamic destination
        variant.request->get_tensor(*variant.outputs[i])->copy_to(ov::ISyncInferRequest::get_tensor(outputs[i])._ptr);
    }
}

void ov::npuw::BagelInferRequest::infer_language_model() {
    // check_tensors() is skipped for the dynamic ports, so rank, fixed dimensions and element type are
    // checked against the port here, before any shape is indexed or any tensor is copied
    for (const auto& port : m_compiled_model->inputs()) {
        const auto tensor = ov::ISyncInferRequest::get_tensor(port);
        OPENVINO_ASSERT(tensor->get_element_type() == port.get_element_type(),
                        "NPUW_BAGEL: input ",
                        port.get_any_name(),
                        " must be ",
                        port.get_element_type(),
                        ", got ",
                        tensor->get_element_type());
        OPENVINO_ASSERT(port.get_partial_shape().compatible(ov::PartialShape(tensor->get_shape())),
                        "NPUW_BAGEL: input ",
                        port.get_any_name(),
                        " has shape ",
                        tensor->get_shape(),
                        ", incompatible with ",
                        port.get_partial_shape());
    }

    const auto embeds = input("inputs_embeds");
    const auto und = input("und_index");
    const auto gen = input("gen_index");
    const auto mask = input("attention_mask");
    const auto past0 = input("past_key_values.0.key");

    LMCall call;
    call.seq = embeds->get_shape()[0];
    call.kv = past0->get_shape()[2];
    call.und = und->get_size();
    call.gen = gen->get_size();
    OPENVINO_ASSERT(call.und + call.gen == call.seq,
                    "NPUW_BAGEL: und_index and gen_index must cover inputs_embeds, got ",
                    call.und,
                    " + ",
                    call.gen,
                    " != ",
                    call.seq);
    OPENVINO_ASSERT(mask->get_element_type() == ov::element::f32, "NPUW_BAGEL: attention_mask must be f32");

    // Sizes the copies below rely on that the port shapes leave dynamic
    OPENVINO_ASSERT(call.seq > 0, "NPUW_BAGEL: inputs_embeds must not be empty");
    OPENVINO_ASSERT(input("timestep")->get_size() >= 1, "NPUW_BAGEL: timestep must not be empty");
    OPENVINO_ASSERT(input("position_ids")->get_size() == call.seq,
                    "NPUW_BAGEL: position_ids must have ",
                    call.seq,
                    " elements");
    OPENVINO_ASSERT(mask->get_shape() == ov::Shape({1, 1, call.seq, call.kv + call.seq}),
                    "NPUW_BAGEL: attention_mask must be [1, 1, ",
                    call.seq,
                    ", ",
                    call.kv + call.seq,
                    "], got ",
                    mask->get_shape());
    OPENVINO_ASSERT(ov::npuw::bagel::mask_in_range(mask->data<const float>(), call.seq, call.kv + call.seq),
                    "NPUW_BAGEL: attention_mask contains NaN, +inf, or finite biases whose per-row spread exceeds ",
                    -kMaskedOut);
    if (call.gen > 0) {
        OPENVINO_ASSERT(input("x_t")->get_shape()[0] == call.gen && input("vae_position_ids")->get_size() == call.gen,
                        "NPUW_BAGEL: x_t and vae_position_ids must have one row per gen_index entry");
    }
    for (const auto& item : m_input_idx) {
        if (util::starts_with(item.first, "past_key_values.")) {
            const auto tensor = ov::ISyncInferRequest::get_tensor(m_compiled_model->inputs()[item.second]);
            OPENVINO_ASSERT(tensor->get_shape()[2] == call.kv,
                            "NPUW_BAGEL: all past_key_values inputs must have length ",
                            call.kv);
        }
    }
    // The indices drive scatters on the device, so they must partition [0, call.seq) without duplicates
    std::vector<uint8_t> seen(call.seq, 0);
    for (const auto& indices : {und, gen}) {
        const auto* begin = indices->data<const int64_t>();
        for (std::size_t k = 0; k < indices->get_size(); ++k) {
            const int64_t i = begin[k];
            OPENVINO_ASSERT(i >= 0 && static_cast<std::size_t>(i) < call.seq,
                            "NPUW_BAGEL: und_index and gen_index values must be in [0, ",
                            call.seq,
                            ")");
            OPENVINO_ASSERT(!seen[static_cast<std::size_t>(i)],
                            "NPUW_BAGEL: und_index and gen_index contain duplicate index ",
                            i);
            seen[static_cast<std::size_t>(i)] = 1;
        }
    }

    // The NPU can't take zero-size tensors: a call without generation tokens gets one masked
    // dummy generation token in the padding
    const bool dummy = call.gen == 0;
    const std::size_t n_gen = dummy ? 1 : call.gen;
    call.seq_padded = dummy ? m_compiled_model->seq_bucket(call.seq + 1) : call.seq;
    call.kv_padded = m_compiled_model->kv_bucket(std::max<std::size_t>(call.kv, 1));
    const auto S = call.seq, Sb = call.seq_padded, P = call.kv, Pb = call.kv_padded;

    // Fold only without KV padding: zeroed padded keys/values still participate in softmax.
    const bool want_fold = P == Pb && m_compiled_model->folds_mask(n_gen) &&
                           ov::npuw::bagel::mask_can_be_folded(mask->data<const float>(), S, P + S);
    const BagelCompiledModel::LMKey key{Sb, n_gen, Pb, want_fold};
    // Release the oldest live request before compiling a new variant so an evicted compiled model
    // is not kept alive during compilation
    if (!m_compiled_model->has_lm_variant(key) && m_variants.size() >= max_live_requests()) {
        evict_oldest_variant();
    }
    auto& variant = variant_for(m_compiled_model->lm_variant(key));
    const bool fold = want_fold && m_compiled_model->is_folded_lm_variant(key);

    const auto zero = [](const ov::SoPtr<ov::ITensor>& t) {
        std::memset(t->data(), 0, t->get_byte_size());
    };

    auto in_embeds = inner_input(variant, "inputs_embeds");
    copy_rows(embeds, in_embeds, S);
    zero_rows(in_embeds, S, Sb - S);

    auto in_pos = inner_input(variant, "position_ids");
    copy_rows(input("position_ids"), in_pos, S);

    input("timestep")->copy_to(inner_input(variant, "timestep")._ptr);

    // Padded KV slots are masked out for every row and real rows never see padded rows. Padded rows
    // repeat the last real row (same position and context) plus themselves: a row that only sees
    // itself acts as an attention sink, whose outlier activations overflow fp16 and turn into NaN
    auto in_mask = inner_input(variant, "attention_mask");
    {
        auto* pos = in_pos->data<int64_t>();
        std::fill(pos + S, pos + Sb, pos[S - 1]);

        const auto* src = mask->data<const float>();
        auto* dst = in_mask->data<float>();
        const auto src_cols = P + S, dst_cols = Pb + Sb;
        const float pad_bias = fold ? -ov::npuw::bagel::kFoldedMaskBiasLimit : -std::numeric_limits<float>::infinity();
        std::fill_n(dst, Sb * dst_cols, pad_bias);
        for (std::size_t r = 0; r < S; ++r) {
            const auto* s = src + r * src_cols;
            auto* d = dst + r * dst_cols;
            // A folded variant is only given masks that need no change; the others get finite rows shifted to a
            // maximum of 0 without clamping (unsupported spreads are rejected above) while keeping -inf verbatim
            const auto shift = fold ? 0.0f : ov::npuw::bagel::mask_row_shift(s, src_cols);
            std::transform(s, s + P, d, [shift](float v) {
                return ov::npuw::bagel::to_variant_bias(v, shift);
            });
            std::transform(s + P, s + P + S, d + Pb, [shift](float v) {
                return ov::npuw::bagel::to_variant_bias(v, shift);
            });
        }
        for (std::size_t r = S; r < Sb; ++r) {
            std::copy_n(dst + (S - 1) * dst_cols, dst_cols, dst + r * dst_cols);
            dst[r * dst_cols + Pb + r] = 0.0f;
        }
    }

    auto in_und = inner_input(variant, "und_index");
    auto in_gen = inner_input(variant, "gen_index");
    auto in_x_t = inner_input(variant, "x_t");
    auto in_vae_pos = inner_input(variant, "vae_position_ids");
    if (dummy) {
        // Real tokens and all padded rows but the last are "understanding"; the last is the dummy
        auto* und_dst = in_und->data<int64_t>();
        std::copy_n(und->data<const int64_t>(), call.und, und_dst);
        for (std::size_t r = S; r + 1 < Sb; ++r) {
            und_dst[call.und + (r - S)] = static_cast<int64_t>(r);
        }
        in_gen->data<int64_t>()[0] = static_cast<int64_t>(Sb - 1);
        zero(in_x_t);
        zero(in_vae_pos);
    } else {
        copy_rows(und, in_und, call.und);
        copy_rows(gen, in_gen, call.gen);
        copy_rows(input("x_t"), in_x_t, call.gen);
        copy_rows(input("vae_position_ids"), in_vae_pos, call.gen);
    }

    m_last_past.clear();
    for (const auto& item : m_input_idx) {
        const auto& name = item.first;
        if (!util::starts_with(name, "past_key_values.")) {
            continue;
        }
        // The real rows are overwritten, so only the padded ones are cleared: a shorter context on the same
        // variant must not leave rows of an earlier call behind, and an exact bucket clears nothing
        auto in_past = inner_input(variant, name);
        if (P > 0) {
            auto past_tensor = input(name);
            copy_seq_block(past_tensor, 0, in_past, 0, P);
            m_last_past.emplace(name, in_past);
        }
        zero_seq_block(in_past, P, Pb - P);
    }

    variant.request->infer();

    m_last = &variant;
    m_call = call;
    std::fill(m_pending.begin(), m_pending.end(), true);
    for (std::size_t i = 0; i < m_bound.size(); ++i) {
        if (keeps_tensor(i)) {
            crop_output(i);
        }
    }
}

// True when the output tensor must be updated in place: the caller bound it, or still holds the handle
// get_tensor() returned. A handle that was dropped (e.g. the KV cache copied after prefill) leaves the
// request as the only owner, so the output goes back to being cropped on read
bool ov::npuw::BagelInferRequest::keeps_tensor(std::size_t idx) const {
    return m_bound[idx] || get_tensor_ptr(m_compiled_model->outputs()[idx])._ptr.use_count() > 1;
}

void ov::npuw::BagelInferRequest::crop_output(std::size_t idx) {
    const auto& port = m_compiled_model->outputs()[idx];
    const auto& name = port.get_any_name();
    const auto& c = m_call;
    m_pending[idx] = false;
    const bool keep = keeps_tensor(idx);
    // A kept output is filled in place; copy_to() resizes a dynamic destination
    const auto publish = [&](const ov::SoPtr<ov::ITensor>& result) {
        if (keep) {
            result->copy_to(ov::ISyncInferRequest::get_tensor(port)._ptr);
        } else {
            ov::ISyncInferRequest::set_tensor(port, result);
        }
    };
    if (!m_last->outputs[idx].has_value()) {
        // Not computed by this variant (logits outside decode): reported with zero rows
        auto shape = port.get_partial_shape();
        shape[0] = 0;
        publish(ov::make_tensor(port.get_element_type(), shape.to_shape()));
        return;
    }
    const auto src = m_last->request->get_tensor(*m_last->outputs[idx]);

    ov::Shape shape = src->get_shape();
    const bool is_present = bagel::port_has_prefix(port, "present.");
    if (bagel::port_has_name(port, "logits")) {
        shape[0] = c.und;
    } else if (bagel::port_has_name(port, "v_t")) {
        shape[0] = c.gen;
    } else if (is_present) {
        shape[2] = c.kv + c.seq;
    } else {
        OPENVINO_THROW("NPUW_BAGEL: no crop rule for output ", name);
    }

    // A kept output that is plain host memory is resized and cropped into directly, which saves a temporary
    // of the whole output and a second copy; strided or remote storage gets a temporary that copy_to() transfers
    const auto outer = ov::ISyncInferRequest::get_tensor(port);
    bool in_place = keep && outer->get_element_type() == src->get_element_type() && is_plain_host_tensor(outer);
    ov::SoPtr<ov::ITensor> dst = outer;
    if (in_place) {
        dst->set_shape(shape);
        in_place = is_plain_host_tensor(dst);
    }
    if (!in_place) {
        dst = ov::make_tensor(src->get_element_type(), shape);
    }
    if (is_present) {
        if (src->get_shape()[2] == c.seq_padded) {
            // Variant returned only the new KV rows; prepend the real past rows captured at infer()
            if (c.kv > 0) {
                std::string past_name;
                for (const auto& n : port.get_names()) {
                    if (util::starts_with(n, "present.")) {
                        past_name = "past_key_values." + n.substr(8);
                        break;
                    }
                }
                const auto it = m_last_past.find(past_name);
                const auto past_tensor = it != m_last_past.end() ? it->second : input(past_name);
                copy_seq_block(past_tensor, 0, dst, 0, c.kv);
            }
            copy_seq_block(src, 0, dst, c.kv, c.seq);
        } else {
            copy_seq_block(src, 0, dst, 0, c.kv);
            copy_seq_block(src, c.kv_padded, dst, c.kv, c.seq);
        }
    } else {
        copy_rows(src, dst, shape[0]);
    }
    if (!in_place) {
        publish(dst);
    }
}

void ov::npuw::BagelInferRequest::set_tensor(const ov::Output<const ov::Node>& port,
                                             const ov::SoPtr<ov::ITensor>& tensor) {
    ov::ISyncInferRequest::set_tensor(port, tensor);
    // The caller's port may come from the original model, so it is resolved the way the base lookup does
    auto found = find_port(port);
    if (found.found() && found.is_output()) {
        m_bound[found.idx] = true;
        // Binding a fresh output buffer prepares for the next infer(); do not overwrite it with stale results
        m_pending[found.idx] = false;
    }
}

ov::SoPtr<ov::ITensor> ov::npuw::BagelInferRequest::get_tensor(const ov::Output<const ov::Node>& port) const {
    auto found = find_port(port);
    if (found.found() && found.is_output()) {
        if (m_pending[found.idx]) {
            const_cast<BagelInferRequest*>(this)->crop_output(found.idx);
        }
    }
    return ov::ISyncInferRequest::get_tensor(port);
}

std::vector<ov::ProfilingInfo> ov::npuw::BagelInferRequest::get_profiling_info() const {
    return m_last ? m_last->request->get_profiling_info() : std::vector<ov::ProfilingInfo>{};
}
