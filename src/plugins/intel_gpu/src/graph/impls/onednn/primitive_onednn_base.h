// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#define ONEDNN_PRIMITIVE_SERIALIZATION

#include <array>
#include <cstdint>
#include <memory>
#include <mutex>
#include <oneapi/dnnl/dnnl.hpp>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "impls/ocl/kernel_selector_helper.h"
#include "intel_gpu/graph/serialization/binary_buffer.hpp"
#include "intel_gpu/primitives/reorder.hpp"
#include "intel_gpu/runtime/engine_configuration.hpp"
#include "intel_gpu/runtime/file_util.hpp"
#include "intel_gpu/runtime/memory.hpp"
#include "primitive_inst.h"
#include "to_string_utils.h"
#include "utils.hpp"

namespace cldnn {
namespace onednn {

static std::mutex cacheAccessMutex;

static constexpr size_t kOnednnMemCacheSlots = 8;
static constexpr size_t kOnednnArgsSetCacheSlots = 8;

template <typename T, typename = void>
struct has_weights_memory : std::false_type {};

template <typename T>
struct has_weights_memory<T, std::void_t<decltype(std::declval<const T&>().weights_memory())>> : std::true_type {};

struct OnednnMemCacheEntry {
    std::weak_ptr<MemoryTracker> tracker;
    const void* buffer_ptr = nullptr;
    int64_t offset = 0;
    dnnl::memory::desc desc;
    dnnl::memory dnnl_mem;
    uint64_t tick = 0;
    bool valid = false;
};

struct OnednnMemCacheSlotGroup {
    std::array<OnednnMemCacheEntry, kOnednnMemCacheSlots> entries{};
    uint64_t clock = 0;
};

struct OnednnMemCache {
    std::unordered_map<uint64_t, OnednnMemCacheSlotGroup> groups;

    OnednnMemCache() = default;
    OnednnMemCache(const OnednnMemCache&) noexcept {}
    OnednnMemCache& operator=(const OnednnMemCache&) noexcept {
        groups.clear();
        return *this;
    }
    OnednnMemCache(OnednnMemCache&&) noexcept = default;
    OnednnMemCache& operator=(OnednnMemCache&&) noexcept = default;
};

struct OnednnTrackedBuf {
    std::weak_ptr<MemoryTracker> tracker;
    const void* buffer_ptr = nullptr;
    bool is_empty_mem = false;
};

struct OnednnArgsSetSlot {
    std::vector<layout> dyn_in_layouts;
    std::vector<layout> dyn_mem_layouts;
    std::vector<layout> out_layouts;
    bool indexed_inputs = false;
    std::vector<OnednnTrackedBuf> bufs;
    std::unordered_map<int, dnnl::memory> args;
    uint64_t tick = 0;
    bool valid = false;
};

struct OnednnArgsSetNetGroup {
    std::array<OnednnArgsSetSlot, kOnednnArgsSetCacheSlots> slots{};
    const std::unordered_map<int, dnnl::memory>* active_args = nullptr;
    uint64_t clock = 0;
};

struct OnednnArgsSetCache {
    uint32_t fast_net_id = 0;
    bool fast_net_valid = false;
    OnednnArgsSetNetGroup fast_group{};
    std::unordered_map<uint32_t, std::unique_ptr<OnednnArgsSetNetGroup>> overflow_groups;

    OnednnArgsSetCache() = default;
    OnednnArgsSetCache(const OnednnArgsSetCache&) noexcept {}
    OnednnArgsSetCache& operator=(const OnednnArgsSetCache&) noexcept {
        clear();
        return *this;
    }
    OnednnArgsSetCache(OnednnArgsSetCache&&) noexcept = default;
    OnednnArgsSetCache& operator=(OnednnArgsSetCache&&) noexcept = default;

    void clear() {
        fast_net_id = 0;
        fast_net_valid = false;
        fast_group = OnednnArgsSetNetGroup{};
        overflow_groups.clear();
    }

    OnednnArgsSetNetGroup& group_for(uint32_t net_id) {
        if (!fast_net_valid) {
            fast_net_id = net_id;
            fast_net_valid = true;
            return fast_group;
        }
        if (fast_net_id == net_id) {
            return fast_group;
        }
        auto& ptr = overflow_groups[net_id];
        if (!ptr) {
            ptr = std::make_unique<OnednnArgsSetNetGroup>();
        }
        return *ptr;
    }

    const std::unordered_map<int, dnnl::memory>* get_active(uint32_t net_id) const {
        if (fast_net_valid && fast_net_id == net_id) {
            return fast_group.active_args;
        }
        auto it = overflow_groups.find(net_id);
        return it != overflow_groups.end() ? it->second->active_args : nullptr;
    }
};

template <class PType, class PrimDescType = dnnl::primitive_desc, class PrimType = dnnl::primitive>
struct typed_primitive_onednn_impl : public typed_primitive_impl<PType> {
    const engine* _engine;
    std::shared_ptr<dnnl::primitive_attr> _attrs;
    PrimDescType _pd;
    PrimType _prim;
    std::unordered_map<uint32_t, std::unordered_map<int, dnnl::memory>> _args;
    mutable OnednnMemCache _onednn_mem_cache;
    mutable OnednnArgsSetCache _onednn_args_set_cache;
    dnnl::memory::desc _scratchpad_md;
    bool _enable_profiling = false;

    typed_primitive_onednn_impl(const engine& engine,
            const ExecutionConfig& config,
            std::shared_ptr<dnnl::primitive_attr> attrs,
            const PrimDescType& pd,
            std::shared_ptr<WeightsReorderParams> weights_reorder = {})
        : typed_primitive_impl<PType>(weights_reorder, pd.impl_info_str()),
        _engine(&engine),
        _attrs(attrs),
        _pd(pd) {
            _enable_profiling = config.get_enable_profiling();

            _scratchpad_md = _pd.scratchpad_desc();

            GPU_DEBUG_IF(ov::intel_gpu::ExecutionConfig::get_verbose() >= 4) {
                if (_scratchpad_md.get_size() > 0) {
                    static std::atomic_llong total{0};
                    int64_t size = _scratchpad_md.get_size() / 1048576;
                    total += size;
                    GPU_DEBUG_TRACE_DETAIL << " [scratchpad] kind: " << static_cast<int>(_pd.get_kind())
                        << ", " << size << "MB, total " << total << "MB" << std::endl;
                }
            }

            build_primitive(config);
        }

    typed_primitive_onednn_impl(const engine& engine, const ExecutionConfig& config = {})
        : typed_primitive_impl<PType>("undef"),
        _engine(&engine),
        _pd(),
        _prim() {
            _enable_profiling = config.get_enable_profiling();
            GPU_DEBUG_IF(!config.get_dump_profiling_data_path().empty() ||
                         !config.get_average_counters().empty()) {
                _enable_profiling = true;
            }
        }

    typed_primitive_onednn_impl()
        : typed_primitive_impl<PType>("undef"),
          _engine(nullptr),
          _pd(), _prim() {
        _attrs = std::make_shared<dnnl::primitive_attr>();
    }

    bool is_cpu() const override { return false; }
    bool is_onednn() const override { return true; }

    bool is_binary_mul_inplace_post_op(const std::vector<post_op_kind>& expected, size_t onednn_idx) const override {
        if (!_attrs) {
            return false;
        }
        return check_binary_mul_inplace_post_op(expected, onednn_idx);
    }

    bool post_op_structure_matches(const std::vector<post_op_kind>& expected) const override {
        if (!_attrs) {
            return false;
        }
        return structure_matches(_attrs->get_post_ops(), expected);
    }

    bool is_sum_post_op(const std::vector<post_op_kind>& expected, size_t onednn_idx) const override {
        if (!_attrs) {
            return false;
        }
        const dnnl::post_ops post_ops = _attrs->get_post_ops();
        return onednn_idx < static_cast<size_t>(post_ops.len()) && structure_matches(post_ops, expected) &&
               post_ops.kind(static_cast<int>(onednn_idx)) == dnnl::primitive::kind::sum;
    }

    bool has_compiled_post_op_chain() const override {
        return _attrs != nullptr;
    }

    std::vector<size_t> compiled_sum_post_op_slots() const override {
        std::vector<size_t> res;
        if (!_attrs) {
            return res;
        }
        const dnnl::post_ops post_ops = _attrs->get_post_ops();
        for (int i = 0; i < post_ops.len(); i++) {
            if (post_ops.kind(i) == dnnl::primitive::kind::sum) {
                res.push_back(static_cast<size_t>(i));
            }
        }
        return res;
    }

private:
    // The compiled chain must have exactly the structure the node-side list describes; otherwise an index into that list
    // would address a different compiled slot (the impl cache key does not cover the oneDNN post-op structure).
    static bool structure_matches(const dnnl::post_ops& post_ops, const std::vector<post_op_kind>& expected) {
        const auto len = static_cast<size_t>(post_ops.len());
        if (expected.size() != len) {
            return false;
        }
        for (size_t i = 0; i < len; i++) {
            const auto kind = post_ops.kind(static_cast<int>(i));
            switch (expected[i]) {
            case post_op_kind::eltwise:
                if (kind != dnnl::primitive::kind::eltwise) {
                    return false;
                }
                break;
            case post_op_kind::binary:
                if (kind != dnnl::primitive::kind::binary) {
                    return false;
                }
                break;
            case post_op_kind::prelu:
                if (kind != dnnl::primitive::kind::prelu) {
                    return false;
                }
                break;
            case post_op_kind::sum:
                if (kind != dnnl::primitive::kind::sum) {
                    return false;
                }
                break;
            default:
                return false;
            }
        }
        return true;
    }

    bool check_binary_mul_inplace_post_op(const std::vector<post_op_kind>& expected, size_t onednn_idx) const {
        const dnnl::post_ops post_ops = _attrs->get_post_ops();
        const auto len = static_cast<size_t>(post_ops.len());
        if (onednn_idx >= len || !structure_matches(post_ops, expected)) {
            return false;
        }
        if (post_ops.kind(static_cast<int>(onednn_idx)) != dnnl::primitive::kind::binary) {
            return false;
        }
        dnnl::algorithm alg = dnnl::algorithm::undef;
        dnnl::memory::desc desc;
        post_ops.get_params_binary(static_cast<int>(onednn_idx), alg, desc);
        return alg == dnnl::algorithm::binary_mul_inplace;
    }

public:

    // Cache blob format:
    //     [ dnnl::primitive_attr ]
    //     [ dnnl::primitive_desc ]
    //     [ dnnl::cache_blob ]
    void save(BinaryOutputBuffer& ob) const override {
        primitive_impl::save(ob);
#ifdef ONEDNN_PRIMITIVE_SERIALIZATION
        if (_attrs->get() == nullptr) {
            ob << false;
        } else {
            ob << true;
        }

        if (_attrs->get() != nullptr) {
            {
                dnnl::scratchpad_mode _scratchpad_mode = _attrs->get_scratchpad_mode();
                ob << make_data(&_scratchpad_mode, sizeof(dnnl::scratchpad_mode));
            }
            {
                dnnl::fpmath_mode _fmath_mode;
                bool _apply_to_int;
                _attrs->get_fpmath_mode(_fmath_mode, _apply_to_int);
                ob << make_data(&_fmath_mode, sizeof(dnnl::fpmath_mode));
                ob << _apply_to_int;
            }
            {
                dnnl::accumulation_mode _acc_mode = _attrs->get_accumulation_mode();
                ob << make_data(&_acc_mode, sizeof(dnnl::accumulation_mode));
            }
            {
                const dnnl::post_ops _post_ops = _attrs->get_post_ops();

                ob << _post_ops.len();
                for (int idx = 0; idx < _post_ops.len(); ++idx) {
                    dnnl::primitive::kind _kind = _post_ops.kind(idx);

                    ob << make_data(&_kind, sizeof(dnnl::primitive::kind));

                    if (_kind == dnnl::primitive::kind::sum) {
                        float scale;
                        int32_t zero_point;
                        dnnl::memory::data_type data_type;

                        _post_ops.get_params_sum(idx, scale, zero_point, data_type);

                        ob << scale;
                        ob << zero_point;
                        ob << make_data(&data_type, sizeof(dnnl::memory::data_type));
                    } else if (_kind == dnnl::primitive::kind::eltwise) {
                        dnnl::algorithm aalgorithm;
                        float alpha;
                        float beta;

                        _post_ops.get_params_eltwise(idx, aalgorithm, alpha, beta);
                        ob << make_data(&aalgorithm, sizeof(dnnl::algorithm));
                        ob << alpha;
                        ob << beta;
                    } else if (_kind == dnnl::primitive::kind::convolution) {
                        dnnl::memory::data_type weights_data_type;
                        dnnl::memory::data_type bias_data_type;
                        dnnl::memory::data_type dst_data_type;
                        dnnl::memory::dim kernel_size;
                        dnnl::memory::dim stride_size;
                        dnnl::memory::dim padding_l_size;

                        _post_ops.get_params_dw(idx, weights_data_type, bias_data_type, dst_data_type, kernel_size, stride_size, padding_l_size);

                        ob << make_data(&weights_data_type, sizeof(dnnl::memory::data_type));
                        ob << make_data(&bias_data_type, sizeof(dnnl::memory::data_type));
                        ob << make_data(&dst_data_type, sizeof(dnnl::memory::data_type));
                        ob << kernel_size << stride_size << padding_l_size;
                    } else if (_kind == dnnl::primitive::kind::binary) {
                        dnnl::algorithm aalgorithm;
                        dnnl::memory::desc src1_desc;

                        _post_ops.get_params_binary(idx, aalgorithm, src1_desc);

                        ob << make_data(&aalgorithm, sizeof(dnnl::algorithm));
                    } else if (_kind == dnnl::primitive::kind::prelu) {
                        int mask;

                        _post_ops.get_params_prelu(idx, mask);

                        ob << mask;
                    }
                }
            }
            {
                float scale, shift;
                _attrs->get_rnn_data_qparams(scale, shift);
                ob << scale << shift;
            }
            {
                int mask;
                std::vector<float> scales;

                _attrs->get_rnn_weights_qparams(mask, scales);

                ob << mask;
                ob << scales;
            }
            {
                int mask;
                std::vector<float> scales;

                _attrs->get_rnn_weights_projection_qparams(mask, scales);

                ob << mask;
                ob << scales;
            }
        }
#endif
    }

    void load(BinaryInputBuffer& ib) override {
        primitive_impl::load(ib);
        _onednn_args_set_cache.clear();
#ifdef ONEDNN_PRIMITIVE_SERIALIZATION
        bool has_attrs;
        ib >> has_attrs;

        if (has_attrs) {
            {
                dnnl::scratchpad_mode _scratchpad_mode = dnnl::scratchpad_mode::user;
                ib >> make_data(&_scratchpad_mode, sizeof(dnnl::scratchpad_mode));
                _attrs->set_scratchpad_mode(_scratchpad_mode);
            }
            {
                dnnl::fpmath_mode _fmath_mode = dnnl::fpmath_mode::any;
                bool _apply_to_int = false;
                ib >> make_data(&_fmath_mode, sizeof(dnnl::fpmath_mode));
                ib >> _apply_to_int;
                _attrs->set_fpmath_mode(_fmath_mode, _apply_to_int);
            }
            {
                dnnl::accumulation_mode _acc_mode = dnnl::accumulation_mode::strict;
                ib >> make_data(&_acc_mode, sizeof(dnnl::accumulation_mode));
                _attrs->set_accumulation_mode(_acc_mode);
            }
            {
                const kernel_impl_params* impl_params = reinterpret_cast<kernel_impl_params*>(ib.getKernelImplParams());
                const std::vector<cldnn::fused_primitive_desc_onednn>& fused_desc = impl_params->fused_desc_onednn;
                const std::vector<size_t> slot_to_list_idx = compiled_slot_list_indices(fused_desc);
                dnnl::post_ops _post_ops;
                int post_ops_len;

                ib >> post_ops_len;
                for (int idx = 0; idx < post_ops_len; ++idx) {
                    dnnl::primitive::kind _kind = dnnl::primitive::kind::undef;

                    ib >> make_data(&_kind, sizeof(dnnl::primitive::kind));

                    if (_kind == dnnl::primitive::kind::sum) {
                        float scale;
                        int32_t zero_point;
                        dnnl::memory::data_type data_type = dnnl::memory::data_type::undef;

                        ib >> scale;
                        ib >> zero_point;
                        ib >> make_data(&data_type, sizeof(dnnl::memory::data_type));

                        _post_ops.append_sum(scale, zero_point, data_type);
                    } else if (_kind == dnnl::primitive::kind::eltwise) {
                        dnnl::algorithm aalgorithm = dnnl::algorithm::undef;
                        float alpha;
                        float beta;

                        ib >> make_data(&aalgorithm, sizeof(dnnl::algorithm));
                        ib >> alpha;
                        ib >> beta;
                        _post_ops.append_eltwise(aalgorithm, alpha, beta);
                    } else if (_kind == dnnl::primitive::kind::convolution) {
                        dnnl::memory::data_type weights_data_type = dnnl::memory::data_type::undef;
                        dnnl::memory::data_type bias_data_type = dnnl::memory::data_type::undef;
                        dnnl::memory::data_type dst_data_type = dnnl::memory::data_type::undef;
                        dnnl::memory::dim kernel_size;
                        dnnl::memory::dim stride_size;
                        dnnl::memory::dim padding_l_size;

                        ib >> make_data(&weights_data_type, sizeof(dnnl::memory::data_type));
                        ib >> make_data(&bias_data_type, sizeof(dnnl::memory::data_type));
                        ib >> make_data(&dst_data_type, sizeof(dnnl::memory::data_type));
                        ib >> kernel_size >> stride_size >> padding_l_size;

                        _post_ops.append_dw(weights_data_type, bias_data_type, dst_data_type,
                                            kernel_size, stride_size, padding_l_size);
                    } else if (_kind == dnnl::primitive::kind::binary) {
                        dnnl::algorithm aalgorithm = dnnl::algorithm::undef;
                        ib >> make_data(&aalgorithm, sizeof(dnnl::algorithm));

                        // `idx` is the compiled slot; the node-side list can hold entries (`optimized`) that occupy no slot.
                        OPENVINO_ASSERT(static_cast<size_t>(idx) < slot_to_list_idx.size(),
                                        "[GPU] the compiled post-op chain has more slots than the frozen oneDNN post-op list describes");
                        const auto& fused = fused_desc.at(slot_to_list_idx[idx]);
                        if (!fused.dims.empty()) {
                            _post_ops.append_binary(aalgorithm, dnnl::memory::desc(fused.dims, fused.dt, fused.tag));
                        } else {
                            dnnl::memory::desc md = fused.flatten
                                                        ? onednn::layout_to_memory_desc_flatten(impl_params->get_input_layout(fused.mem_dep), fused.tag)
                                                        : onednn::layout_to_memory_desc(impl_params->get_input_layout(fused.mem_dep), fused.tag);

                            _post_ops.append_binary(aalgorithm, md);
                        }
                    } else if (_kind == dnnl::primitive::kind::prelu) {
                        int mask;
                        ib >> mask;
                        _post_ops.append_prelu(mask);
                    }
                }

                _attrs->set_post_ops(_post_ops);
            }
            {
                float scale;
                float shift;

                ib >> scale >> shift;
                _attrs->set_rnn_data_qparams(scale, shift);
            }
            {
                int mask;
                std::vector<float> scales;

                ib >> mask;
                ib >> scales;

                _attrs->set_rnn_weights_qparams(mask, scales);
            }
            {
                int mask;
                std::vector<float> scales;

                ib >> mask;
                ib >> scales;

                _attrs->set_rnn_weights_projection_qparams(mask, scales);
            }

            _engine = &ib.get_engine();
        }
#endif
    }

private:
    std::string get_cache_directory(const ExecutionConfig& config) const {
        auto path = config.get_cache_dir();
        if (path.empty()) {
            return {};
        }

        if (path.back() != '/' && path.back() != '\\') {
            path += "/";
        }
        return path;
    }

    std::string generate_cache_path_from_key(const ExecutionConfig& config, std::vector<uint8_t> key) const {
        auto path = get_cache_directory(config);
        if (path.empty()) {
            return {};
        }

        std::string key_str(key.begin(), key.end());
        // Partition the oneDNN cache per runtime so a blob built by one runtime is never
        // loaded by the other (the driver-string difference alone is not a safe guard).
        key_str += get_runtime_cache_tag();
        size_t hash = std::hash<std::string>()(key_str);
        return path + std::to_string(hash) + ".onednn.cl_cache";
    }

    void build_primitive(const ExecutionConfig& config) {
        auto cache_outpath = get_cache_directory(config);

        if (!config.get_allow_new_shape_infer()) {
            cache_outpath = "";
        }

        if (cache_outpath.empty()) {
            _prim = PrimType(_pd);
        } else {
            std::vector<uint8_t> key = _pd.get_cache_blob_id();
            if (key.empty()) {  // runtime does not support cache blobs (e.g. SYCL)
                _prim = PrimType(_pd);
                return;
            }
            assert(!key.empty());

            std::vector<uint8_t> cache;
            {
                std::lock_guard<std::mutex> lock(cacheAccessMutex);
                cache = ov::util::load_binary(ov::util::make_path(generate_cache_path_from_key(config, key)));
            }

            if (cache.empty()) {
                _prim = PrimType(_pd);
                cache = _prim.get_cache_blob();

                {
                    std::lock_guard<std::mutex> lock(cacheAccessMutex);
                    ov::intel_gpu::save_binary(generate_cache_path_from_key(config, key), cache);
                }
            } else {
                _prim = PrimType(_pd, cache);
            }
        }
    }

protected:
    // Returns an empty blob if the primitive does not support cache blob serialization.
    std::vector<uint8_t> get_cache_blob() const {
        std::vector<uint8_t> cache;
        try {
            cache = _prim.get_cache_blob();
        } catch (const dnnl::error& e) {
            if (e.status != dnnl_unimplemented) {
                throw;
            }
        }
        return cache;
    }

    // Falls back to constructing the primitive from _pd alone when the blob is empty.
    PrimType make_primitive_from_blob(const std::vector<uint8_t>& cache_blob) const {
        if (cache_blob.empty()) {
            return PrimType(_pd);
        }
        return PrimType(_pd, cache_blob);
    }

    virtual bool optimized_out(typed_primitive_inst<PType>& /*unused*/) const {
        return false;
    }

    dnnl::memory get_cached_onednn_memory(uint32_t net_id, int arg_key, const memory& mem, const dnnl::memory::desc& desc, int64_t offset = 0) const {
        auto tracker = mem.get_mem_tracker();
        const void* buffer_ptr = mem.buffer_ptr();
        if (!memory_capabilities::is_usm_type(mem.get_allocation_type()) || tracker == nullptr || buffer_ptr == nullptr) {
            return mem.get_onednn_memory(desc, offset);
        }

        const uint64_t group_key = (static_cast<uint64_t>(net_id) << 32) | static_cast<uint32_t>(arg_key);
        auto& group = _onednn_mem_cache.groups[group_key];
        for (auto& entry : group.entries) {
            if (entry.valid && entry.buffer_ptr == buffer_ptr && entry.offset == offset && !entry.tracker.expired() && entry.tracker.lock() == tracker &&
                entry.desc == desc) {
                entry.tick = ++group.clock;
                return entry.dnnl_mem;
            }
        }

        dnnl::memory dnnl_mem = mem.get_onednn_memory(desc, offset);
        size_t target_idx = 0;
        uint64_t min_tick = UINT64_MAX;
        for (size_t idx = 0; idx < kOnednnMemCacheSlots; ++idx) {
            if (!group.entries[idx].valid || group.entries[idx].tracker.expired()) {
                target_idx = idx;
                break;
            }
            if (group.entries[idx].tick < min_tick) {
                min_tick = group.entries[idx].tick;
                target_idx = idx;
            }
        }

        auto& slot = group.entries[target_idx];
        slot.tracker = std::move(tracker);
        slot.buffer_ptr = buffer_ptr;
        slot.offset = offset;
        slot.desc = desc;
        slot.dnnl_mem = dnnl_mem;
        slot.tick = ++group.clock;
        slot.valid = true;
        return dnnl_mem;
    }

    void configure_post_ops_arguments(typed_primitive_inst<PType>& instance, std::unordered_map<int, dnnl::memory>& args) const {
        const uint32_t net_id = instance.get_network().get_id();

        // Get current post-ops info
        dnnl::post_ops post_ops = _attrs->get_post_ops();

        // Create onednn memory buffers for post-ops
        auto& cur_post_ops = instance.get_fused_primitives_onednn();
        auto post_ops_size = cur_post_ops.size();
        for (size_t post_op_idx = 0, num_of_optimized_post_ops = 0; post_op_idx < post_ops_size; post_op_idx++) {
            auto post_op_type = cur_post_ops[post_op_idx].op_type;
            auto memory_offset = cur_post_ops[post_op_idx].mem_offset;
            auto onednn_post_op_idx = post_op_idx;
            onednn_post_op_idx -= num_of_optimized_post_ops;

            switch (post_op_type) {
                case onednn_post_op_type::eltwise_act:
                case onednn_post_op_type::eltwise_clip:
                case onednn_post_op_type::eltwise_linear:
                case onednn_post_op_type::eltwise_round:
                case onednn_post_op_type::eltwise_hardsigmoid:
                {
                    // onednn elwise doesn't need any data from memory buffers
                    break;
                }

                case onednn_post_op_type::binary_add:
                case onednn_post_op_type::binary_sub:
                case onednn_post_op_type::binary_mul:
                case onednn_post_op_type::binary_mul_inplace:
                case onednn_post_op_type::binary_max:
                case onednn_post_op_type::binary_min:
                case onednn_post_op_type::binary_div:
                {
                    auto binary_op_mem = instance.fused_memory(memory_offset);
                    dnnl::algorithm alg;
                    dnnl::memory::desc desc;
                    post_ops.get_params_binary(static_cast<int>(onednn_post_op_idx), alg, desc);
                    const int arg_key = DNNL_ARG_ATTR_MULTIPLE_POST_OP(static_cast<int>(onednn_post_op_idx)) | DNNL_ARG_SRC_1;
                    args.insert({arg_key, get_cached_onednn_memory(net_id, arg_key, *binary_op_mem, desc)});
                    break;
                }

                case onednn_post_op_type::binary_relu:
                {
                    auto binary_op_mem = instance.fused_memory(memory_offset);
                    const int arg_key = DNNL_ARG_ATTR_MULTIPLE_POST_OP(static_cast<int>(onednn_post_op_idx)) | DNNL_ARG_WEIGHTS;
                    args.insert({arg_key, get_cached_onednn_memory(net_id, arg_key, *binary_op_mem, _pd.dnnl::primitive_desc_base::weights_desc(0))});
                    break;
                }

                case onednn_post_op_type::sum:
                case onednn_post_op_type::optimized_sum:
                case onednn_post_op_type::optimized_eltwise_linear:
                case onednn_post_op_type::optimized_eltwise_act:
                case onednn_post_op_type::optimized_eltwise_round:
                case onednn_post_op_type::optimized_eltwise_clip:
                {
                    break;
                }

                case onednn_post_op_type::optimized:
                {
                    // Optimized post-op, count it to respect onednn_post_op_idx in the next operations
                    num_of_optimized_post_ops++;
                    break;
                }

                default:
                    throw std::runtime_error("Unsupported onednn post-operation type");
            }
        }
    }

    virtual std::unordered_map<int, dnnl::memory> get_arguments(typed_primitive_inst<PType>& instance) const {
        std::unordered_map<int, dnnl::memory> args;
        const uint32_t net_id = instance.get_network().get_id();

        {
            dnnl::memory input_mem;
            auto& input = instance.input_memory(0);
            const auto src_md = _pd.dnnl::primitive_desc_base::src_desc(0);
            auto offset = onednn::get_offset(instance.get_input_layout(0), src_md);
            if (instance.get_input_layout(0).count() != 0) {
                input_mem = get_cached_onednn_memory(net_id, DNNL_ARG_SRC, input, src_md, offset);
            }
            args.insert({DNNL_ARG_SRC, input_mem});
        }

        {
            auto& output = instance.output_memory();
            const auto dst_md = _pd.dnnl::primitive_desc_base::dst_desc(0);
            auto offset = onednn::get_offset(instance.get_output_layout(), dst_md);
            args.insert({DNNL_ARG_DST, get_cached_onednn_memory(net_id, DNNL_ARG_DST, output, dst_md, offset)});
        }

        if (_scratchpad_md.get_size() != 0) {
            // onednn primitive can have only 1 scratchpad memory.
            const auto& intermediates = instance.get_intermediates_memories();
            OPENVINO_ASSERT(!intermediates.empty(),
                            "[GPU] oneDNN primitive ", instance.id(), " requires scratchpad of size ",
                            _scratchpad_md.get_size(), " bytes, but intermediates memory is missing");
            auto scratchpad = intermediates[0];
            args.insert({DNNL_ARG_SCRATCHPAD, get_cached_onednn_memory(net_id, DNNL_ARG_SCRATCHPAD, *scratchpad, _scratchpad_md, 0)});
        }

        configure_post_ops_arguments(instance, args);

        return args;
    }

    virtual std::unordered_map<int, dnnl::memory> get_arguments(typed_primitive_inst<PType>& instance, kernel_arguments_data& mem_args) const {
        std::unordered_map<int, dnnl::memory> args;
        const uint32_t net_id = instance.get_network().get_id();

        OPENVINO_ASSERT(mem_args.inputs.size() == 1);
        OPENVINO_ASSERT(mem_args.outputs.size() == 1);
        OPENVINO_ASSERT(_scratchpad_md.get_size() == 0);
        OPENVINO_ASSERT(instance.get_fused_primitives_onednn().empty());

        {
            auto input = mem_args.inputs[0];
            layout input_layout = input->get_layout();
            const auto src_md = _pd.dnnl::primitive_desc_base::src_desc(0);
            auto offset = onednn::get_offset(std::move(input_layout), src_md);
            args.insert({DNNL_ARG_SRC, get_cached_onednn_memory(net_id, DNNL_ARG_SRC, *input, src_md, offset)});
        }

        {
            auto output = mem_args.outputs[0];
            layout output_layout = output->get_layout();
            const auto dst_md = _pd.dnnl::primitive_desc_base::dst_desc(0);
            auto offset = onednn::get_offset(std::move(output_layout), dst_md);
            args.insert({DNNL_ARG_DST, get_cached_onednn_memory(net_id, DNNL_ARG_DST, *output, dst_md, offset)});
        }

        return args;
    }

    void init_kernels(const kernels_cache& /*unused*/, const kernel_impl_params& /*unused*/) override {}

    void set_arguments_impl(typed_primitive_inst<PType>& instance) override {
        if (instance.can_be_optimized()) {
            return;
        }
        const uint32_t net_id = instance.get_network().get_id();
        auto& group = _onednn_args_set_cache.group_for(net_id);
        const auto& params = *instance.get_impl_params();

        if (!params.memory_deps.empty()) {
            _args[net_id] = get_arguments(instance);
            group.active_args = &_args[net_id];
            return;
        }

        const size_t dependency_count = instance.dependencies().size();
        const size_t output_count = instance.outputs_memory_count();
        const auto& intermediates = instance.get_intermediates_memories();
        const size_t intermediate_count = intermediates.size();

        memory::ptr extra_weights_memory = nullptr;
        bool has_extra_weights = false;
        if constexpr (has_weights_memory<typed_primitive_inst<PType>>::value) {
            if (instance.is_dynamic() && params.weights_layout.has_value()) {
                extra_weights_memory = instance.weights_memory();
                has_extra_weights = true;
            }
        }

        auto is_cacheable_memory = [](const memory::ptr& mem) -> bool {
            if (!mem) {
                return false;
            }
            if (mem->size() == 0 && mem->buffer_ptr() == nullptr) {
                return true;
            }
            return memory_capabilities::is_usm_type(mem->get_allocation_type()) && mem->get_mem_tracker() != nullptr && mem->buffer_ptr() != nullptr;
        };

        bool all_cacheable = true;
        for (size_t idx = 0; idx < dependency_count && all_cacheable; ++idx) {
            all_cacheable = is_cacheable_memory(instance.dep_memory_ptr(idx));
        }
        if (has_extra_weights && all_cacheable) {
            all_cacheable = is_cacheable_memory(extra_weights_memory);
        }
        for (size_t idx = 0; idx < output_count && all_cacheable; ++idx) {
            all_cacheable = is_cacheable_memory(instance.output_memory_ptr(idx));
        }
        for (size_t idx = 0; idx < intermediate_count && all_cacheable; ++idx) {
            all_cacheable = is_cacheable_memory(intermediates[idx]);
        }

        if (!all_cacheable) {
            _args[net_id] = get_arguments(instance);
            group.active_args = &_args[net_id];
            return;
        }

        const bool use_dynamic_deps = instance.can_use_dynamic_dep_layouts(params.input_layouts);
        const auto& dynamic_indices = instance.get_dynamic_dep_indices();
        const size_t dynamic_count = use_dynamic_deps ? dynamic_indices.size() : dependency_count;
        const size_t total_buffers = dependency_count + (has_extra_weights ? 1 : 0) + output_count + intermediate_count;

        auto match_tracked_buffer = [](const OnednnTrackedBuf& bound, const memory::ptr& mem) -> bool {
            if (bound.is_empty_mem) {
                return mem->size() == 0 && mem->buffer_ptr() == nullptr;
            }
            const auto& tracker = mem->get_mem_tracker();
            return bound.buffer_ptr == mem->buffer_ptr() && !bound.tracker.expired() && bound.tracker.lock() == tracker;
        };

        for (size_t slot_idx = 0; slot_idx < kOnednnArgsSetCacheSlots; ++slot_idx) {
            auto& slot = group.slots[slot_idx];
            if (!slot.valid || slot.indexed_inputs != use_dynamic_deps || slot.bufs.size() != total_buffers || slot.dyn_mem_layouts.size() != dynamic_count) {
                continue;
            }
            if (!fast_layouts_equal(slot.out_layouts, params.output_layouts)) {
                continue;
            }
            const bool input_layouts_match = use_dynamic_deps ? fast_indexed_layouts_equal(slot.dyn_in_layouts, params.input_layouts, dynamic_indices)
                                                              : fast_layouts_equal(slot.dyn_in_layouts, params.input_layouts);
            if (!input_layouts_match) {
                continue;
            }

            bool memory_layouts_match = true;
            for (size_t idx = 0; idx < dynamic_count; ++idx) {
                const size_t dep_idx = use_dynamic_deps ? dynamic_indices[idx] : idx;
                if (!fast_layout_equal(slot.dyn_mem_layouts[idx], instance.dep_memory_ptr(dep_idx)->get_layout())) {
                    memory_layouts_match = false;
                    break;
                }
            }
            if (!memory_layouts_match) {
                continue;
            }

            size_t cursor = 0;
            bool buffers_match = true;
            for (size_t idx = 0; idx < dependency_count && buffers_match; ++idx, ++cursor) {
                buffers_match = match_tracked_buffer(slot.bufs[cursor], instance.dep_memory_ptr(idx));
            }
            if (has_extra_weights && buffers_match) {
                buffers_match = match_tracked_buffer(slot.bufs[cursor++], extra_weights_memory);
            }
            for (size_t idx = 0; idx < output_count && buffers_match; ++idx, ++cursor) {
                buffers_match = match_tracked_buffer(slot.bufs[cursor], instance.output_memory_ptr(idx));
            }
            for (size_t idx = 0; idx < intermediate_count && buffers_match; ++idx, ++cursor) {
                buffers_match = match_tracked_buffer(slot.bufs[cursor], intermediates[idx]);
            }
            if (!buffers_match) {
                continue;
            }

            slot.tick = ++group.clock;
            group.active_args = &slot.args;
            return;
        }

        auto computed_args = get_arguments(instance);
        size_t target_idx = 0;
        uint64_t min_tick = UINT64_MAX;
        for (size_t slot_idx = 0; slot_idx < kOnednnArgsSetCacheSlots; ++slot_idx) {
            if (!group.slots[slot_idx].valid) {
                target_idx = slot_idx;
                break;
            }
            if (group.slots[slot_idx].tick < min_tick) {
                min_tick = group.slots[slot_idx].tick;
                target_idx = slot_idx;
            }
        }

        auto record_buffer = [](OnednnTrackedBuf& dst, const memory::ptr& mem) {
            if (mem->size() == 0 && mem->buffer_ptr() == nullptr) {
                dst.tracker.reset();
                dst.buffer_ptr = nullptr;
                dst.is_empty_mem = true;
            } else {
                dst.tracker = mem->get_mem_tracker();
                dst.buffer_ptr = mem->buffer_ptr();
                dst.is_empty_mem = false;
            }
        };

        auto& slot = group.slots[target_idx];
        slot.valid = true;
        slot.indexed_inputs = use_dynamic_deps;
        if (use_dynamic_deps) {
            slot.dyn_in_layouts.resize(dynamic_count);
            for (size_t idx = 0; idx < dynamic_count; ++idx) {
                slot.dyn_in_layouts[idx] = params.input_layouts[dynamic_indices[idx]];
            }
        } else {
            slot.dyn_in_layouts = params.input_layouts;
        }
        slot.dyn_mem_layouts.resize(dynamic_count);
        for (size_t idx = 0; idx < dynamic_count; ++idx) {
            const size_t dep_idx = use_dynamic_deps ? dynamic_indices[idx] : idx;
            slot.dyn_mem_layouts[idx] = instance.dep_memory_ptr(dep_idx)->get_layout();
        }
        slot.out_layouts = params.output_layouts;
        slot.bufs.resize(total_buffers);
        size_t cursor = 0;
        for (size_t idx = 0; idx < dependency_count; ++idx, ++cursor) {
            record_buffer(slot.bufs[cursor], instance.dep_memory_ptr(idx));
        }
        if (has_extra_weights) {
            record_buffer(slot.bufs[cursor++], extra_weights_memory);
        }
        for (size_t idx = 0; idx < output_count; ++idx, ++cursor) {
            record_buffer(slot.bufs[cursor], instance.output_memory_ptr(idx));
        }
        for (size_t idx = 0; idx < intermediate_count; ++idx, ++cursor) {
            record_buffer(slot.bufs[cursor], intermediates[idx]);
        }
        slot.args = std::move(computed_args);
        slot.tick = ++group.clock;
        group.active_args = &slot.args;
    }

    void set_arguments_impl(typed_primitive_inst<PType>& instance, kernel_arguments_data& args) override {
        if (instance.can_be_optimized()) {
            return;
        }
        const uint32_t net_id = instance.get_network().get_id();
        _args[net_id] = get_arguments(instance, args);
        _onednn_args_set_cache.group_for(net_id).active_args = &_args[net_id];
    }

    event::ptr execute_impl(const std::vector<event::ptr>& /* events */,
                            typed_primitive_inst<PType>& instance) override {
        auto& network = instance.get_network();
        auto& stream = network.get_stream();
        auto net_id = network.get_id();
        event::ptr event;

        if (_enable_profiling) {
            if (instance.can_be_optimized()) {
                event = nullptr;
            } else {
                dnnl::reset_profiling(stream.get_onednn_stream());
            }
        }

        if (!instance.can_be_optimized()) {
            try {
                const auto* active_args = _onednn_args_set_cache.get_active(net_id);
                const auto& exec_args = active_args != nullptr ? *active_args : _args[net_id];
                _prim.execute(stream.get_onednn_stream(), exec_args);
            } catch (dnnl::error& err) {
                OPENVINO_THROW("[", instance.id(), "] ", err.what());
            }

            // Diagnostic: onednn primitives execute directly on the onednn stream and never pass through
            // ocl_stream::enqueue_kernel, so force completion here too to surface async errors
            // (e.g. CL_OUT_OF_RESOURCES) at this exact onednn primitive/layer.
            GPU_DEBUG_IF(network.get_config().get_finish_after_enqueue()) {
                try {
                    stream.finish();
                } catch (std::exception& err) {
                    OPENVINO_THROW("[FINISH_AFTER_ENQUEUE][onednn] [", instance.id(), "] ", err.what());
                }
            }

            if (_enable_profiling) {
                // Call wait() function here instead of finish() to prevent cache flushing,
                // this synchronization point is needed for correct OneDNN's profiling process
                stream.wait();

                std::vector<uint64_t> duration = dnnl::get_profiling_data(stream.get_onednn_stream(), dnnl::profiling_data_kind::time);
                event = stream.create_user_event(true);
                if (!duration.empty()) {
                    OPENVINO_ASSERT(duration.size() == 1, "[GPU] oneDNN profiling data is expected to have info only for single primitive ",
                                                      "actual number is ", duration.size());
                    event->set_profiling_duration(duration[0]);
                }

            } else {
                // If oneDNN primitive is the output primitive or it's user is CPU implementation, then enqueue marker
                // with empty events wait list (which will trigger wait for all previously enqueued tasks) and
                // return it as oneDNN primitive's event as it is a single option for proper synchronization
                if (instance.needs_completion_event()) {
                    event = stream.enqueue_marker({});
                }
            }
        } else if (instance.needs_completion_event()) {
            event = stream.enqueue_marker({});
        }

        return event;
    }

    std::vector<BufferDescriptor> get_internal_buffer_descs(const kernel_impl_params& /*unused*/) const override {
        if (_scratchpad_md.get_size() == 0) {
            return {};
        }
        return {BufferDescriptor(_scratchpad_md.get_size(), cldnn::data_types::u8)};
    }
};

}  // namespace onednn
}  // namespace cldnn
