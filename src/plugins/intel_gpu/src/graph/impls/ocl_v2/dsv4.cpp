// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "dsv4.hpp"

#include <algorithm>
#include <array>
#include <string>

#include "intel_gpu/primitives/dsv4.hpp"
#include "primitive_ocl_base.hpp"
#include "utils/kernel_generator.hpp"

namespace ov::intel_gpu::ocl {
namespace {

using Mode = ov::op::internal::DSV4IndexerConfig::CandidateMode;

enum class Stage4 : int {
    compress = 1,
    paged_compress_write,
    paged_compress_pool,
    index_score,
    index_select,
    paged_index_score,
    paged_index_select,
    attend_copy,
    attend,
    paged_attend_write,
    paged_attend,
};

constexpr std::array<const char*, 12> stage_names{"",
                                                  "compress",
                                                  "paged_compress_write",
                                                  "paged_compress_pool",
                                                  "index_score",
                                                  "index_select",
                                                  "paged_index_score",
                                                  "paged_index_select",
                                                  "attend_copy",
                                                  "attend",
                                                  "paged_attend_write",
                                                  "paged_attend"};

constexpr size_t scalar_count = 13;

size_t dim(const RuntimeParams& params, size_t input, int64_t axis) {
    const auto shape = params.get_input_layout(input).get_shape();
    const auto a = axis < 0 ? static_cast<int64_t>(shape.size()) + axis : axis;
    return a >= 0 && static_cast<size_t>(a) < shape.size() ? shape[a] : 1;
}

bool scores_rows(Stage4 s) {
    return s == Stage4::index_score || s == Stage4::index_select || s == Stage4::paged_index_score || s == Stage4::paged_index_select;
}

// Rows scored per query: the compressed rows of a dense indexer, or the most a sequence can hold in the paged cache.
size_t max_rows(const RuntimeParams& params) {
    const auto desc = params.typed_desc<dsv4>();
    if (desc->kind == dsv4::Kind::index)
        return dim(params, 2, 1);
    return dim(params, 4, 0) * dim(params, 6, 2);
}

size_t queries(const RuntimeParams& params) {
    const auto desc = params.typed_desc<dsv4>();
    const auto shape = params.get_input_layout(0).get_shape();
    return desc->is_paged() ? shape[0] : shape[0] * shape[1];
}

class DSV4Generator : public KernelGenerator {
public:
    explicit DSV4Generator(Stage4 stage) : KernelGenerator("dsv4", stage_names[static_cast<int>(stage)]), m_stage(stage) {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = KernelGenerator::get_jit_constants(params);
        const auto desc = params.typed_desc<dsv4>();
        std::string stage = std::string("STAGE_") + stage_names[static_cast<int>(m_stage)];
        std::transform(stage.begin(), stage.end(), stage.begin(), ::toupper);
        jit.make(stage, 1);
        jit.make("RATIO", desc->ratio);
        jit.make("KEY_OFFSET", desc->key_offset);
        jit.make("TOP_K", desc->top_k);
        jit.make("CAND_SELECT", static_cast<int>(desc->candidate_mode == static_cast<int32_t>(Mode::select)));
        jit.make("CAND_RESTRICT", static_cast<int>(desc->candidate_mode == static_cast<int32_t>(Mode::restrict)));
        jit.make("CAND_BLOCK", std::max<int64_t>(desc->candidate_block, 1));
        jit.make("CAND_TOP_K", desc->candidate_top_k);
        jit.make("SCALE", desc->scale);
        jit.make("WINDOW", desc->window);
        const auto& q = params.get_input_layout(0).get_partial_shape();
        jit.make("HEAD_DIM", q.rank().is_static() && q[q.size() - 1].is_static() ? q[q.size() - 1].get_length() : 1);
        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams& params) const override {
        Arguments args;
        for (uint32_t i = 0; i < params.input_layouts.size(); i++)
            args.push_back({ArgumentDescriptor::Types::INPUT, i});
        for (uint32_t i = 0; i < params.output_layouts.size(); i++)
            args.push_back({ArgumentDescriptor::Types::OUTPUT, i});
        if (scores_rows(m_stage))
            args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 0});
        for (uint32_t i = 0; i < scalar_count; i++)
            args.push_back({ArgumentDescriptor::Types::SCALAR, i});
        return args;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[stage = m_stage](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams*) {
            assert(!params.is_dynamic());
            const auto desc = params.typed_desc<dsv4>();
            using K = dsv4::Kind;
            const bool paged = desc->is_paged();
            int32_t batch = 1, tokens = 0, width = 0, heads = 1, rows = 0, row_width = 0, past = 0, page = 1, per_page = 1, picks = 0, seq_count = 0,
                    out_rows = 0;
            if (paged) {
                seq_count = static_cast<int32_t>(dim(params, 2, 0));
                tokens = static_cast<int32_t>(dim(params, 0, 0));
            }
            switch (desc->kind) {
            case K::compress:
                batch = static_cast<int32_t>(dim(params, 0, 0));
                tokens = static_cast<int32_t>(dim(params, 0, 1));
                width = static_cast<int32_t>(dim(params, 0, 2));
                past = static_cast<int32_t>(dim(params, 3, 1));
                out_rows = static_cast<int32_t>(params.output_layouts[0].get_shape()[1]);
                break;
            case K::paged_compress:
                width = static_cast<int32_t>(dim(params, 0, 1));
                page = static_cast<int32_t>(dim(params, 6, 2));
                out_rows = static_cast<int32_t>(params.output_layouts[0].get_shape()[0]);
                break;
            case K::index:
                batch = static_cast<int32_t>(dim(params, 0, 0));
                tokens = static_cast<int32_t>(dim(params, 0, 1));
                heads = static_cast<int32_t>(dim(params, 0, 2));
                width = static_cast<int32_t>(dim(params, 0, 3));
                rows = static_cast<int32_t>(dim(params, 2, 1));
                row_width = static_cast<int32_t>(dim(params, 2, 2));
                break;
            case K::paged_index:
                heads = static_cast<int32_t>(dim(params, 0, 1));
                width = static_cast<int32_t>(dim(params, 0, 2));
                per_page = static_cast<int32_t>(dim(params, 6, 2));
                row_width = static_cast<int32_t>(dim(params, 6, 3));
                rows = static_cast<int32_t>(dim(params, 7, 0));
                break;
            case K::attend:
                batch = static_cast<int32_t>(dim(params, 0, 0));
                tokens = static_cast<int32_t>(dim(params, 0, 1));
                heads = static_cast<int32_t>(dim(params, 0, 2));
                width = static_cast<int32_t>(dim(params, 0, 3));
                past = static_cast<int32_t>(dim(params, 2, 1));
                rows = static_cast<int32_t>(dim(params, 3, 1));
                row_width = static_cast<int32_t>(dim(params, 3, 2));
                picks = static_cast<int32_t>(dim(params, 4, 2));
                break;
            case K::paged_attend:
                heads = static_cast<int32_t>(dim(params, 0, 1));
                width = static_cast<int32_t>(dim(params, 0, 2));
                page = static_cast<int32_t>(dim(params, 6, 2));
                per_page = desc->ratio > 0 ? static_cast<int32_t>(dim(params, 7, 2)) : 1;
                rows = desc->ratio > 0 ? static_cast<int32_t>(dim(params, 8, 0)) : 0;
                row_width = static_cast<int32_t>(dim(params, 8, 1));
                picks = static_cast<int32_t>(dim(params, 9, 1));
                break;
            }
            const auto q = static_cast<size_t>(paged ? tokens : batch * tokens);
            const auto scored = scores_rows(stage) ? max_rows(params) : 0;
            const auto at_least = [](size_t v) {
                return std::max<size_t>(v, 1);
            };
            auto& wgs = kd.params.workGroups;
            switch (stage) {
            case Stage4::compress:
                wgs.global = {at_least(batch), at_least(out_rows + (past + tokens) % desc->ratio), at_least(width)};
                break;
            case Stage4::paged_compress_write:
                wgs.global = {at_least(tokens), at_least(2 * width), 1};
                break;
            case Stage4::paged_compress_pool:
                wgs.global = {at_least(out_rows), at_least(width), 1};
                break;
            case Stage4::index_score:
            case Stage4::paged_index_score:
                wgs.global = {at_least(q), at_least(scored), 1};
                break;
            case Stage4::index_select:
            case Stage4::paged_index_select:
                wgs.global = {at_least(q), 1, 1};
                break;
            case Stage4::attend_copy:
                wgs.global = {at_least(batch), at_least(past + tokens), at_least(width)};
                break;
            case Stage4::attend:
            case Stage4::paged_attend:
                wgs.global = {at_least(q), at_least(heads), 1};
                break;
            case Stage4::paged_attend_write:
                wgs.global = {at_least(tokens + rows), at_least(std::max(width, row_width)), 1};
                break;
            }
            wgs.local = {1, 1, 1};
            const std::array<int32_t, scalar_count>
                scalars{batch, tokens, width, heads, rows, row_width, past, page, per_page, static_cast<int32_t>(scored), picks, seq_count, out_rows};
            kd.params.scalars.clear();
            for (auto v : scalars) {
                scalar_desc s;
                s.t = scalar_desc::Types::INT32;
                s.v.s32 = v;
                kd.params.scalars.push_back(s);
            }
        }};
    }

private:
    Stage4 m_stage;
};

class DSV4Impl : public PrimitiveImplOCL {
public:
    DECLARE_OBJECT_TYPE_SERIALIZATION(ov::intel_gpu::ocl::DSV4Impl)

    Stage::Ptr compress = make_stage<DSV4Generator>(Stage4::compress);
    Stage::Ptr paged_compress_write = make_stage<DSV4Generator>(Stage4::paged_compress_write);
    Stage::Ptr paged_compress_pool = make_stage<DSV4Generator>(Stage4::paged_compress_pool);
    Stage::Ptr index_score = make_stage<DSV4Generator>(Stage4::index_score);
    Stage::Ptr index_select = make_stage<DSV4Generator>(Stage4::index_select);
    Stage::Ptr paged_index_score = make_stage<DSV4Generator>(Stage4::paged_index_score);
    Stage::Ptr paged_index_select = make_stage<DSV4Generator>(Stage4::paged_index_select);
    Stage::Ptr attend_copy = make_stage<DSV4Generator>(Stage4::attend_copy);
    Stage::Ptr attend = make_stage<DSV4Generator>(Stage4::attend);
    Stage::Ptr paged_attend_write = make_stage<DSV4Generator>(Stage4::paged_attend_write);
    Stage::Ptr paged_attend = make_stage<DSV4Generator>(Stage4::paged_attend);
    mutable memory::ptr m_dummy;

    DSV4Impl() : PrimitiveImplOCL(DSV4Ref::get_type_info_static()) {}
    DSV4Impl(const program_node& node, const RuntimeParams& params) : DSV4Impl() {
        using K = dsv4::Kind;
        switch (params.typed_desc<dsv4>()->kind) {
        case K::compress:
            add_stage(compress, params);
            break;
        case K::paged_compress:
            add_stage(paged_compress_write, params);
            add_stage(paged_compress_pool, params);
            break;
        case K::index:
            add_stage(index_score, params);
            add_stage(index_select, params);
            break;
        case K::paged_index:
            add_stage(paged_index_score, params);
            add_stage(paged_index_select, params);
            break;
        case K::attend:
            add_stage(attend_copy, params);
            add_stage(attend, params);
            break;
        case K::paged_attend:
            add_stage(paged_attend_write, params);
            add_stage(paged_attend, params);
            break;
        }
    }

    [[nodiscard]] std::unique_ptr<primitive_impl> clone() const override {
        return make_deep_copy<DSV4Impl>(this);
    }

    // Empty tensors (e.g. a cache before the first token) have no buffer, but every kernel argument must be bound.
    [[nodiscard]] cldnn::kernel_arguments_data get_arguments(const primitive_inst& instance) const override {
        auto args = PrimitiveImplOCL::get_arguments(instance);
        const auto& params = *instance.get_impl_params();
        auto dummy = [&]() {
            if (!m_dummy)
                m_dummy = instance.get_network().get_engine().allocate_memory({{1}, data_types::f32, format::bfyx}, false);
            return m_dummy;
        };
        for (size_t i = 0; i < args.inputs.size(); ++i)
            if (!args.inputs[i] && params.get_input_layout(i).count() == 0)
                args.inputs[i] = dummy();
        for (size_t i = 0; i < args.outputs.size(); ++i)
            if (!args.outputs[i] && params.get_output_layout(i).count() == 0)
                args.outputs[i] = dummy();
        return args;
    }

    [[nodiscard]] std::vector<BufferDescriptor> get_internal_buffer_descs(const RuntimeParams& params) const override {
        const auto kind = params.typed_desc<dsv4>()->kind;
        if (params.is_dynamic() || (kind != dsv4::Kind::index && kind != dsv4::Kind::paged_index))
            return {};
        const auto count = std::max<size_t>(1, queries(params) * max_rows(params));
        OPENVINO_ASSERT(count * sizeof(float) <= params.get_device_info().max_alloc_mem_size,
                        "[GPU] DSV4 indexer scores ",
                        queries(params),
                        " queries over ",
                        max_rows(params),
                        " rows, which exceeds the device allocation limit");
        return {BufferDescriptor{count, ov::element::f32}};
    }
};

}  // namespace

std::unique_ptr<primitive_impl> DSV4Ref::create_impl(const program_node& node, const RuntimeParams& params) const {
    assert(node.is_type<dsv4>());
    return std::make_unique<DSV4Impl>(node, params);
}

}  // namespace ov::intel_gpu::ocl

BIND_BINARY_BUFFER_WITH_TYPE(ov::intel_gpu::ocl::DSV4Impl)
