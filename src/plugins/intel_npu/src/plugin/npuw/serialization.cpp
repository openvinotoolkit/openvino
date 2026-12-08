// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "serialization.hpp"

#include <cstring>

#include "attention.hpp"
#include "host_flash_attention.hpp"
#include "intel_npu/config/config.hpp"
#include "intel_npu/config/npuw.hpp"
#include "lazy_tensor.hpp"
#include "logging.hpp"
#include "moe_transformations/moe_transformation.hpp"
#include "openvino/core/rt_info/weightless_caching_attributes.hpp"
#include "openvino/core/version.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/util/op_types.hpp"
#include "openvino/runtime/remote_tensor.hpp"
#include "openvino/runtime/shared_buffer.hpp"
#include "openvino/util/file_util.hpp"
#include "openvino/util/mmap_object.hpp"
#include "pyramid_attention.hpp"
#include "spatial.hpp"
#include "util.hpp"

std::shared_ptr<ov::MappedMemory> ov::npuw::s11n::mmap_weights(const ov::FileHandleProvider& handle_provider) {
    NPUW_ASSERT(handle_provider && "No weights handle provider to map the weights from!");
    const ov::FileHandle handle = handle_provider();
    // Where the provider left the handle is where the weights begin (see the declaration).
    // Unknown position (a non-seekable handle) is the same as "from the start".
    const auto region_offset = ov::util::get_file_position(handle).value_or(0u);
    LOG_DEBUG("Mapping weights from the provided file handle at offset " << region_offset << " up to EOF.");
    // auto_size: to EOF. The region is only an upper bound on the weights - individual weights are
    // range-checked against it in Const::validate_weight_range().
    return ov::load_mmap_object(handle, static_cast<std::size_t>(region_offset));
}

// NOTE: This constructor should only be used when exporting blobs.
ov::npuw::s11n::WeightsContext::WeightsContext(bool _is_weightless,
                                               const std::unordered_map<const void*, std::size_t>& _const_to_offset,
                                               const BF16Cache& _bf16_consts)
    : is_weightless(_is_weightless),
      const_to_offset(_const_to_offset),
      bf16_consts(_bf16_consts) {}

// NOTE: This constructor is used when importing blobs.
ov::npuw::s11n::WeightsContext::WeightsContext(const ov::npuw::s11n::WeightsPtr& _weights,
                                               const std::string& _weights_path,
                                               const s11n::WeightsContext::ConstsCache& _consts_cache,
                                               const BF16Cache& _bf16_consts,
                                               const ov::FileHandleProvider& _handle_provider)
    : weights(_weights),
      weights_path(_weights_path),
      consts_cache(_consts_cache),
      bf16_consts(_bf16_consts),
      handle_provider(_handle_provider) {
    is_weightless = _weights || !_consts_cache.empty();
}

std::shared_ptr<ov::Node> ov::npuw::s11n::WeightsContext::find_constant(std::size_t offset,
                                                                        std::size_t byte_size,
                                                                        const ov::element::Type& type,
                                                                        const ov::element::Type* original_type) const {
    const auto entry = consts_cache.find({offset, byte_size});
    OPENVINO_ASSERT(entry != consts_cache.end(), "Couldn't find Constant in weightless cache");
    std::shared_ptr<ov::op::v0::Constant> result;
    for (const auto& node : entry->second) {
        const auto candidate = ov::as_type_ptr<ov::op::v0::Constant>(node);
        if (!candidate || candidate->get_element_type() != type || candidate->get_byte_size() != byte_size) {
            continue;
        }
        if (original_type) {
            const auto& rt_info = candidate->get_rt_info();
            const auto attr = rt_info.find(ov::WeightlessCacheAttribute::get_type_info_static());
            if (attr == rt_info.end() ||
                attr->second.as<ov::WeightlessCacheAttribute>().original_dtype != *original_type) {
                continue;
            }
        }
        OPENVINO_ASSERT(!result || byte_size == 0 || result->get_data_ptr() == candidate->get_data_ptr() ||
                            std::memcmp(result->get_data_ptr(), candidate->get_data_ptr(), byte_size) == 0,
                        "Ambiguous weightless constants have different values; re-export the cache");
        result = candidate;
    }
    OPENVINO_ASSERT(result, "Couldn't find Constant with the required weight interpretation in cache");
    return result;
}

ov::npuw::s11n::BF16Cache ov::npuw::s11n::get_bf16_consts(const std::shared_ptr<ov::Model>& model) {
    ov::npuw::s11n::BF16Cache bf16_cache;
    for (auto&& node_ptr : model->get_ordered_ops()) {
        if (const auto c = ov::as_type_ptr<ov::op::v0::Constant>(node_ptr)) {
            if (c->get_element_type() != ov::element::bf16) {
                continue;
            }
            auto rt_info = c->get_rt_info();
            auto weightless_cache_attr = rt_info.find(ov::WeightlessCacheAttribute::get_type_info_static());
            if (weightless_cache_attr == rt_info.end()) {
                continue;
            }
            std::size_t offset = weightless_cache_attr->second.as<ov::WeightlessCacheAttribute>().bin_offset;
            bf16_cache.insert({offset, c->get_byte_size()});
        }
    }
    return bf16_cache;
}

std::unordered_map<const void*, std::size_t> ov::npuw::s11n::collect_const_offsets(
    const std::shared_ptr<ov::Model>& model) {
    std::unordered_map<const void*, std::size_t> const_to_offset;
    std::unordered_set<const void*> ambiguous_ptrs;
    for (auto&& node_ptr : model->get_ordered_ops()) {
        if (const auto c = ov::as_type_ptr<ov::op::v0::Constant>(node_ptr)) {
            const auto& rt_info = c->get_rt_info();
            const auto weightless_cache_attr = rt_info.find(ov::WeightlessCacheAttribute::get_type_info_static());
            if (weightless_cache_attr == rt_info.end()) {
                continue;
            }
            const std::size_t offset = weightless_cache_attr->second.as<ov::WeightlessCacheAttribute>().bin_offset;
            const auto data_ptr = c->get_data_ptr();
            const auto inserted = const_to_offset.try_emplace(data_ptr, offset);
            if (!inserted.second && inserted.first->second != offset) {
                ambiguous_ptrs.insert(data_ptr);
            }
        }
    }
    // A data pointer that maps to several offsets (e.g. per-node offsets assigned by a frontend) cannot be
    // exported weightless; serialize_weightless writes such a tensor in full.
    for (const auto* data_ptr : ambiguous_ptrs) {
        const_to_offset.erase(data_ptr);
    }
    if (!ambiguous_ptrs.empty()) {
        LOG_WARN(ambiguous_ptrs.size() << " constants have ambiguous weightless offsets and are exported in full.");
    }
    return const_to_offset;
}

void ov::npuw::orc::serialize(Stream& stream, std::streampos& var) {
    stream.bytes(&var, sizeof var);
}

void ov::npuw::orc::serialize(Stream& stream, ov::npuw::compiled::Spatial& var) {
    stream & var.params & var.range & var.nway & var.out_dim & var.nway_iters & var.tail_size;
}

void ov::npuw::orc::serialize(Stream& stream, ov::npuw::compiled::Spatial::Param& var) {
    stream & var.idx & var.dim;
}

void ov::npuw::orc::serialize(Stream& stream, ov::npuw::compiled::Attention& var) {
    stream & var.query_size & var.context_size & var.params & var.mask_idx & var.attend_all;
}

void ov::npuw::orc::serialize(Stream& stream, ov::npuw::compiled::Attention::Param& var) {
    stream & var.idx & var.dim;
}

void ov::npuw::orc::serialize(Stream& stream, ov::npuw::compiled::PyramidAttentionContiguous& var) {
    stream & var.original_query_length & var.full_context_size & var._context_lengths & var._attention_infos &
        var.global_mask_idx & var._data_left_aligned;
}

void ov::npuw::orc::serialize(Stream& stream, ov::npuw::compiled::PyramidAttentionBlock& var) {
    stream & var.original_query_length & var.full_context_size & var._context_lengths & var._attention_infos &
        var.past_key_block_global_param_indices & var.past_value_block_global_param_indices & var.global_mask_idx &
        var._data_left_aligned;
}

void ov::npuw::orc::serialize(Stream& stream, ov::npuw::compiled::PyramidAttention& var) {
    // Output only — dynamic_cast dispatch; input path handled by make_pyramid_from_stream.
    if (auto* c = dynamic_cast<ov::npuw::compiled::PyramidAttentionContiguous*>(&var)) {
        serialize(stream, *c);
    } else if (auto* b = dynamic_cast<ov::npuw::compiled::PyramidAttentionBlock*>(&var)) {
        serialize(stream, *b);
    }
}

std::shared_ptr<ov::npuw::compiled::PyramidAttention> ov::npuw::orc::make_pyramid_from_stream(Stream& stream,
                                                                                              uint8_t tag) {
    if (tag == 0u) {
        auto obj = std::make_shared<ov::npuw::compiled::PyramidAttentionContiguous>();
        serialize(stream, *obj);
        return obj;
    } else {
        NPUW_ASSERT(tag == 1u && "Unknown PyramidAttention serialization tag");
        auto obj = std::make_shared<ov::npuw::compiled::PyramidAttentionBlock>();
        serialize(stream, *obj);
        // Rebuild the O(1) membership sets — not serialized directly, derived from the
        // (serialized) ordered global block index vectors.
        obj->_key_block_global_set = std::unordered_set<size_t>(obj->past_key_block_global_param_indices.begin(),
                                                                obj->past_key_block_global_param_indices.end());
        obj->_value_block_global_set = std::unordered_set<size_t>(obj->past_value_block_global_param_indices.begin(),
                                                                  obj->past_value_block_global_param_indices.end());
        return obj;
    }
}

void ov::npuw::orc::serialize(Stream& stream, ov::npuw::compiled::PyramidAttentionContiguousInfo& var) {
    stream & var.params & var.mask_idx_local & var.compiled_query_size & var.context_length;
}

void ov::npuw::orc::serialize(Stream& stream, ov::npuw::compiled::PyramidAttentionContiguousInfo::Param& var) {
    stream & var.idx & var.dim;
}

void ov::npuw::orc::serialize(Stream& stream, ov::npuw::compiled::PyramidAttentionBlockInfo& var) {
    stream & var.mask_idx_local & var.compiled_query_size & var.context_length & var.param_port_map &
        var.past_key_block_port_set & var.past_value_block_port_set;
}

void ov::npuw::orc::serialize(Stream& stream, ov::npuw::compiled::HostFlashAttention& var) {
    auto& info = var._sdpa_attention_info;
    stream & info._query_size & info._context_size & info._k_seq_dim & info._v_seq_dim & info._sdpa_indices.query &
        info._sdpa_indices.past_key_blocks & info._sdpa_indices.past_value_blocks & info._sdpa_indices.present_key &
        info._sdpa_indices.present_value & info._sdpa_indices.attention_mask & info._tile_input_indices.q &
        info._tile_input_indices.k & info._tile_input_indices.v & info._tile_input_indices.mask &
        info._tile_input_indices.acc & info._tile_input_indices.max & info._tile_input_indices.d &
        info._tile_output_indices.acc & info._tile_output_indices.max & info._tile_output_indices.d &
        var._past_tile_size & var._final_tile_size & var._can_use_tensor_view &
        info._sdpa_indices.past_key_scale_blocks & info._sdpa_indices.past_key_zp_blocks &
        info._sdpa_indices.past_value_scale_blocks & info._sdpa_indices.past_value_zp_blocks &
        info._tile_input_indices.k_scale & info._tile_input_indices.k_zp & info._tile_input_indices.v_scale &
        info._tile_input_indices.v_zp;
    if (stream.input()) {
        // Port indices are model-specific but must fit in a sane range; SIZE_MAX indicates a corrupted blob.
        constexpr std::size_t kMaxPortIndex = static_cast<std::size_t>(std::numeric_limits<uint16_t>::max());
        OPENVINO_ASSERT(
            info._tile_input_indices.q <= kMaxPortIndex && info._tile_input_indices.k <= kMaxPortIndex &&
                info._tile_input_indices.v <= kMaxPortIndex && info._tile_input_indices.mask <= kMaxPortIndex &&
                info._tile_input_indices.acc <= kMaxPortIndex && info._tile_input_indices.max <= kMaxPortIndex &&
                info._tile_input_indices.d <= kMaxPortIndex,
            "HFA tile input index out of range in deserialized blob");
        // The dequantization inputs are absent (kNoInput) unless the KV cache is int8-compressed.
        constexpr auto kNoInput = ov::npuw::compiled::HostFlashAttentionInfo::kNoInput;
        for (const auto idx : {info._tile_input_indices.k_scale,
                               info._tile_input_indices.k_zp,
                               info._tile_input_indices.v_scale,
                               info._tile_input_indices.v_zp}) {
            OPENVINO_ASSERT(idx == kNoInput || idx <= kMaxPortIndex,
                            "HFA dequantization input index out of range in deserialized blob");
        }
        OPENVINO_ASSERT(info._tile_output_indices.acc <= kMaxPortIndex &&
                            info._tile_output_indices.max <= kMaxPortIndex &&
                            info._tile_output_indices.d <= kMaxPortIndex,
                        "HFA tile output index out of range in deserialized blob");
    }
}

void ov::npuw::orc::serialize(Stream& stream, ov::npuw::compiled::MoEExperts& var) {
    stream & var.num_experts & var.expert_hidden_dim & var.num_active_experts & var.input_token_count &
        var._router_scores.original & var._router_scores.compiled & var._expert_input.original &
        var._expert_input.compiled & var._param_mapping;
}

void ov::npuw::orc::serialize(Stream& stream, ov::npuw::compiled::MoEDownstream& var) {
    stream & var.total_experts_num & var.active_experts_num & var.expert_output_param_idx;
}

void ov::npuw::orc::serialize(Stream& stream, ov::Tensor& var) {
    transfer_tensor(stream, var);
}

void ov::npuw::orc::serialize(Stream& stream, ::intel_npu::Config& var) {
    std::string str;
    if (stream.output()) {
        str = var.toString();
    }
    stream & str;
    if (stream.input()) {
        var.fromString(str);
    }
}

void ov::npuw::orc::serialize(Stream& stream, ov::Output<const ov::Node>& var) {
    if (stream.output()) {
        auto elem_type = var.get_element_type().to_string();
        auto shape = var.get_partial_shape().to_string();
        auto names = var.get_names();
        stream & elem_type & shape & names;
    } else {
        OPENVINO_THROW("ov::Output<const ov::Node> is write-only in NPUW serialization");
    }
}

void ov::npuw::orc::transfer_tensor(Stream& stream, ov::Tensor& var, const s11n::TensorAllocator& allocator) {
    if (stream.output()) {
        bool is_initialized = static_cast<bool>(var);
        stream & is_initialized;
        if (!is_initialized) {
            return;
        }

        auto type_str = var.get_element_type().to_string();
        auto shape = var.get_shape();
        auto byte_size = var.get_byte_size();
        stream & type_str & shape & byte_size;

        ov::Tensor tensor = var;
        if (!var.is_continuous()) {
            tensor = ov::Tensor(var.get_element_type(), var.get_shape());
            var.copy_to(tensor);
        }
        NPUW_ASSERT(tensor);
        stream.bytes(tensor.data(), tensor.get_byte_size());
        return;
    }

    bool is_initialized = false;
    stream & is_initialized;
    if (!is_initialized) {
        var = ov::Tensor();
        return;
    }

    std::string type_str;
    stream & type_str;
    ov::element::Type type(type_str);

    ov::Shape shape;
    stream & shape;

    std::size_t byte_size = 0;
    stream & byte_size;

    if (allocator) {
        var = allocator(type, shape);
    } else {
        var = ov::Tensor(type, shape);
    }
    NPUW_ASSERT(var && "Tensor allocator returned an empty tensor");
    NPUW_ASSERT(var.get_element_type() == type && var.get_shape() == shape &&
                "Tensor allocator returned tensor with unexpected type or shape");
    NPUW_ASSERT(var.get_byte_size() == byte_size && "Tensor allocator returned tensor with unexpected byte size");

    stream.bytes(var.data(), byte_size);
}

void ov::npuw::orc::serialize(Stream& stream, std::shared_ptr<ov::op::v0::Parameter>& var) {
    if (stream.output()) {
        OPENVINO_THROW(
            "Serializing shared_ptr<ov::op::v0::Parameter> is not supported, serialize an output port instead");
    }

    std::string elem_type_str;
    std::string part_shape_str;
    std::unordered_set<std::string> names;
    stream & elem_type_str & part_shape_str & names;
    var = std::make_shared<op::v0::Parameter>(ov::element::Type(elem_type_str), ov::PartialShape(part_shape_str));
    if (!names.empty()) {
        var->set_friendly_name(*names.begin());
    }
    var->output(0).get_tensor().set_names(names);
}

void ov::npuw::orc::serialize(Stream& stream, std::shared_ptr<ov::Node>& var) {
    if (stream.output()) {
        OPENVINO_THROW("Serializing shared_ptr<ov::Node> is not supported, serialize an output port instead");
    }

    std::string elem_type_str;
    std::string part_shape_str;
    std::unordered_set<std::string> names;
    stream & elem_type_str & part_shape_str & names;
    std::shared_ptr<ov::Node> res =
        std::make_shared<ov::op::v0::Constant>(ov::element::Type(elem_type_str), std::vector<size_t>{1});
    const std::shared_ptr<ov::descriptor::Tensor>& tensor_dummy =
        std::make_shared<ov::descriptor::Tensor>(ov::element::Type(elem_type_str),
                                                 ov::PartialShape(part_shape_str),
                                                 names);
    var = std::make_shared<ov::op::v0::Result>(res);
    var->output(0).set_tensor_ptr(tensor_dummy);
    if (!names.empty()) {
        var->set_friendly_name(*names.begin());
    }
}

void ov::npuw::orc::serialize(Stream& stream, ov::Any& var) {
    std::string str;
    if (stream.output()) {
        str = ov::npuw::s11n::anyToString(var);
    }
    stream & str;
    if (stream.input()) {
        var = ov::npuw::s11n::stringToAny(str);
    }
}

void ov::npuw::orc::serialize(Stream& stream, ov::CacheMode& var) {
    stream.bytes(&var, sizeof var);
}

void ov::npuw::orc::serialize(Stream& stream, ov::element::Type& var) {
    stream.bytes(&var, sizeof var);
}

void ov::npuw::orc::serialize(Stream& stream, ov::hint::PerformanceMode& var) {
    stream.bytes(&var, sizeof var);
}

void ov::npuw::orc::serialize(Stream& stream, ov::AnyMap& var) {
    std::string str;
    if (stream.output()) {
        str = ov::npuw::s11n::anyMapToString(var);
    }
    stream & str;
    if (stream.input()) {
        var = ov::npuw::s11n::stringToAnyMap(str);
    }
}

// Weightless
// FIXME: all serialization needs a good rewriting
void ov::npuw::orc::serialize_weightless(Stream& stream,
                                         std::vector<ov::Tensor>& var,
                                         const ov::npuw::s11n::WeightsContext& ctx) {
    if (stream.output()) {
        auto size = var.size();
        serialize(stream, size);
        for (auto& t : var) {
            if (!t) {
                bool is_initialized = false;
                serialize(stream, is_initialized);
                continue;
            }
            bool is_initialized = true;
            serialize(stream, is_initialized);
            auto data = t.data();
            auto iter = ctx.const_to_offset.find(data);
            const bool ambiguous_bf16 = iter != ctx.const_to_offset.end() && t.get_element_type() == ov::element::f16 &&
                                        ctx.bf16_consts.count({iter->second, t.get_byte_size()}) != 0;
            if (iter == ctx.const_to_offset.end() || ambiguous_bf16) {
                bool is_weightless = false;
                serialize(stream, is_weightless);
                auto tensor = t;
                serialize(stream, tensor);
            } else {
                bool is_weightless = true;
                serialize(stream, is_weightless);
                auto elem_type = t.get_element_type().to_string();
                serialize(stream, elem_type);
                auto shape = t.get_shape();
                serialize(stream, shape);
                auto byte_size = t.get_byte_size();
                serialize(stream, byte_size);
                auto offset = iter->second;
                serialize(stream, offset);
            }
        }
        return;
    }

    var.clear();
    std::size_t size;
    serialize(stream, size);
    for (std::size_t i = 0; i < size; ++i) {
        bool is_initialized = false;
        serialize(stream, is_initialized);
        if (!is_initialized) {
            var.push_back(ov::Tensor());
            continue;
        }
        bool is_weightless = false;
        serialize(stream, is_weightless);
        if (is_weightless) {
            std::string type_str;
            serialize(stream, type_str);
            ov::element::Type type(type_str);
            ov::Shape shape;
            serialize(stream, shape);
            std::size_t byte_size = 0;
            serialize(stream, byte_size);
            std::size_t offset = 0;
            serialize(stream, offset);
            ov::Tensor t(type, shape);

            OPENVINO_ASSERT(byte_size == t.get_byte_size(), "[NPU] ORC weight byte_size does not match tensor shape");

            if (ctx.weights) {
                const auto wsz = ctx.weights->size();
                OPENVINO_ASSERT(offset <= wsz && byte_size <= wsz - offset,
                                "[NPU] ORC weight offset/size out of range");
                OPENVINO_ASSERT(
                    type != ov::element::f16 || ctx.bf16_consts.find({offset, byte_size}) == ctx.bf16_consts.end(),
                    "Legacy weightless host tensor does not record its original type; re-export the cache");
                if (byte_size != 0) {
                    std::memcpy(t.data(), ctx.weights->get_ptr(offset), byte_size);
                }
            } else {
                const auto constant = ctx.find_constant(offset, byte_size, type);
                const auto source = ov::npuw::util::tensor_from_const(constant);
                if (byte_size != 0) {
                    std::memcpy(t.data(), source.data(), byte_size);
                }
            }

            var.push_back(t);
        } else {
            ov::Tensor t;
            serialize(stream, t);
            var.push_back(t);
        }
    }
}

void ov::npuw::s11n::write_header(std::ostream& stream, const IndicatorType& model_indicator) {
    write(stream, NPUW_SERIALIZATION_INDICATOR);
    write(stream, model_indicator);
    write(stream, OPENVINO_VERSION_MAJOR);
    write(stream, OPENVINO_VERSION_MINOR);
    write(stream, OPENVINO_VERSION_PATCH);
    write(stream,
          std::string(model_indicator == NPUW_LLM_COMPILED_MODEL_INDICATOR ? NPUW_LLM_SERIALIZATION_VERSION
                                                                           : NPUW_SERIALIZATION_VERSION));
}

void ov::npuw::s11n::read_and_check_header(std::istream& stream,
                                           const IndicatorType& expected,
                                           const std::string& what) {
    IndicatorType serialization_indicator;
    read(stream, serialization_indicator);
    OPENVINO_ASSERT(serialization_indicator == NPUW_SERIALIZATION_INDICATOR, "This blob wasn't serialized via NPUW!");

    IndicatorType model_indicator;
    read(stream, model_indicator);
    OPENVINO_ASSERT(model_indicator == expected, "This blob wasn't serialized via ", what, "!");

    int vmajor = 0, vminor = 0, vpatch = 0;
    std::string s11n_version;
    read(stream, vmajor);
    read(stream, vminor);
    read(stream, vpatch);

    // Generous cap so any past/future version string still reaches the mismatch report below.
    constexpr std::size_t MAX_S11N_VERSION_SIZE = 64u;
    auto stream_io = Stream::reader(stream);
    std::size_t s11n_version_size = 0u;
    stream_io & s11n_version_size;
    OPENVINO_ASSERT(s11n_version_size <= MAX_S11N_VERSION_SIZE,
                    "Corrupted NPUW blob: serialization version string is ",
                    s11n_version_size,
                    " bytes, the maximum is ",
                    MAX_S11N_VERSION_SIZE);
    s11n_version.resize(s11n_version_size);
    if (s11n_version_size != 0u) {
        stream_io.bytes(s11n_version.data(), s11n_version_size);
    }

    const auto* expected_version =
        expected == NPUW_LLM_COMPILED_MODEL_INDICATOR ? NPUW_LLM_SERIALIZATION_VERSION : NPUW_SERIALIZATION_VERSION;
    if (vmajor != OPENVINO_VERSION_MAJOR || vminor != OPENVINO_VERSION_MINOR || vpatch != OPENVINO_VERSION_PATCH ||
        s11n_version != expected_version) {
        OPENVINO_THROW("This blob was serialized with a different OV version!",
                       "\nSerialized by OV ",
                       vmajor,
                       '.',
                       vminor,
                       '.',
                       vpatch,
                       "\nCurrent OV version ",
                       OPENVINO_VERSION_MAJOR,
                       '.',
                       OPENVINO_VERSION_MINOR,
                       '.',
                       OPENVINO_VERSION_PATCH,
                       "\nNPUW serialized by version ",
                       s11n_version,
                       "\nNPUW current serialization version ",
                       expected_version);
    }
}
