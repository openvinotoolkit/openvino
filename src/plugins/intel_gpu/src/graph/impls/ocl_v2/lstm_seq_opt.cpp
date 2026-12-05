// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "lstm_seq_opt.hpp"

#include "intel_gpu/primitives/rnn.hpp"
#include "primitive_ocl_base.hpp"
#include "utils/jitter.hpp"
#include "utils/kernel_generator.hpp"

namespace ov::intel_gpu::ocl {
namespace {

// Rows of the input projection computed by one sub-group.
constexpr size_t projection_rows_per_subgroup = 4;
// Hidden units and batches of the recurrence computed by one sub-group, see HIDDEN_TILE in lstm_seq_opt.cl.
constexpr size_t recurrence_hidden_per_subgroup = 2;
constexpr size_t recurrence_batches_per_subgroup = LSTMSeqOpt::subgroup_size / recurrence_hidden_per_subgroup;
// Upper bound for the number of sub-groups in one work-group.
constexpr size_t max_subgroups_per_group = 8;

enum InternalBuffers : uint32_t {
    GATES = 0,       // [batch * seq_length, 4 * hidden_size]: x * W^T + B for all time steps
    CELL_STATE = 1,  // [batch, hidden_size]: running cell state
};

struct LSTMSeqDims {
    size_t batch;
    size_t seq_length;
    size_t input_size;
    size_t hidden_size;
};

LSTMSeqDims get_dims(const RuntimeParams& params) {
    // x: [batch, seq_length, input_size], R: [num_directions, 4 * hidden_size, hidden_size]
    const auto& x_shape = params.get_input_layout(0).get_shape();
    const auto& r_shape = params.get_input_layout(4).get_shape();
    return {x_shape[0], x_shape[1], x_shape[2], r_shape[2]};
}

size_t get_recurrence_batch_tile(const LSTMSeqDims& dims) {
    return std::min(recurrence_batches_per_subgroup, dims.batch);
}

// Largest power of two up to max_subgroups_per_group that divides the number of sub-groups along a dimension.
size_t get_subgroups_per_group(size_t subgroups) {
    size_t count = max_subgroups_per_group;
    while (subgroups % count != 0) {
        count /= 2;
    }
    return count;
}

class LSTMSeqOptGeneratorBase : public KernelGenerator {
public:
    explicit LSTMSeqOptGeneratorBase(std::string_view stage_suffix) : KernelGenerator("lstm_seq_opt", stage_suffix) {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = KernelGenerator::get_jit_constants(params);
        const auto& desc = params.typed_desc<lstm_seq>();
        const auto dims = get_dims(params);

        // Position of the i, o, f, z gate blocks in W, R and B for each weights order, as in the lstm_seq ocl impl.
        static const std::map<lstm_weights_order, std::array<size_t, 4>> gate_blocks{{lstm_weights_order::iofz, {0, 1, 2, 3}},
                                                                                     {lstm_weights_order::ifoz, {0, 2, 1, 3}},
                                                                                     {lstm_weights_order::izof, {0, 3, 1, 2}},
                                                                                     {lstm_weights_order::fizo, {1, 3, 0, 2}}};
        const auto& blocks = gate_blocks.at(desc->offset_order);

        jit.make("SUBGROUP_SIZE", LSTMSeqOpt::subgroup_size);
        // Elements per lane in one block read of 16 bytes.
        jit.make("BLOCK_K", 16 / ov::element::Type(params.get_input_layout(0).data_type).size());
        jit.make("BATCH", dims.batch);
        jit.make("SEQ_LEN", dims.seq_length);
        jit.make("INPUT_SIZE", dims.input_size);
        jit.make("HIDDEN_SIZE", dims.hidden_size);
        jit.make("GATES_SIZE", 4 * dims.hidden_size);
        jit.make("ROWS", dims.batch * dims.seq_length);
        jit.make("GATE_OFFSET_I", blocks[0] * dims.hidden_size);
        jit.make("GATE_OFFSET_O", blocks[1] * dims.hidden_size);
        jit.make("GATE_OFFSET_F", blocks[2] * dims.hidden_size);
        jit.make("GATE_OFFSET_Z", blocks[3] * dims.hidden_size);
        jit.make("DIRECTION_REVERSE", desc->direction == ov::op::RecurrentSequenceDirection::REVERSE ? 1 : 0);
        jit.add(make_type_jit_constants("ACCUMULATOR", ov::element::f32));
        return jit;
    }
};

class LSTMSeqOptInputProjectionGenerator : public LSTMSeqOptGeneratorBase {
public:
    LSTMSeqOptInputProjectionGenerator() : LSTMSeqOptGeneratorBase("input_projection") {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = LSTMSeqOptGeneratorBase::get_jit_constants(params);
        jit.make("LSTM_INPUT_PROJECTION", 1);
        jit.make("TILE_M", projection_rows_per_subgroup);
        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams& params) const override {
        return {{ArgumentDescriptor::Types::INPUT, 0},  // x
                {ArgumentDescriptor::Types::INPUT, 3},  // W
                {ArgumentDescriptor::Types::INPUT, 5},  // B
                {ArgumentDescriptor::Types::INTERNAL_BUFFER, GATES}};
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* rt_params) {
            OPENVINO_ASSERT(!params.is_dynamic(), "[GPU] lstm_seq opt: requires static shapes");
            const auto dims = get_dims(params);
            const size_t row_tiles = ceil_div(dims.batch * dims.seq_length, projection_rows_per_subgroup);
            const size_t column_tiles = 4 * dims.hidden_size / LSTMSeqOpt::subgroup_size;
            const size_t subgroups_per_group = get_subgroups_per_group(column_tiles);

            // Work-groups of the same columns and different rows are dispatched next to each other, so they reuse
            // the rows of W in the cache.
            auto& wgs = kd.params.workGroups;
            wgs.global = {subgroups_per_group * LSTMSeqOpt::subgroup_size, row_tiles, column_tiles / subgroups_per_group};
            wgs.local = {subgroups_per_group * LSTMSeqOpt::subgroup_size, 1, 1};
        }};
    }
};

class LSTMSeqOptRecurrenceGenerator : public LSTMSeqOptGeneratorBase {
public:
    LSTMSeqOptRecurrenceGenerator() : LSTMSeqOptGeneratorBase("recurrence") {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = LSTMSeqOptGeneratorBase::get_jit_constants(params);
        jit.make("LSTM_RECURRENCE", 1);
        jit.make("TILE_B", get_recurrence_batch_tile(get_dims(params)));
        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams& params) const override {
        return {{ArgumentDescriptor::Types::INPUT, 1},  // initial hidden state
                {ArgumentDescriptor::Types::INPUT, 2},  // initial cell state
                {ArgumentDescriptor::Types::INPUT, 4},  // R
                {ArgumentDescriptor::Types::INPUT, 6},  // sequence lengths
                {ArgumentDescriptor::Types::INTERNAL_BUFFER, GATES},
                {ArgumentDescriptor::Types::INTERNAL_BUFFER, CELL_STATE},
                {ArgumentDescriptor::Types::OUTPUT, 0},   // hidden states of all time steps
                {ArgumentDescriptor::Types::OUTPUT, 1},   // last hidden state
                {ArgumentDescriptor::Types::OUTPUT, 2},   // last cell state
                {ArgumentDescriptor::Types::SCALAR, 0}};  // index of the launch, see LSTMSeqOptImpl::execute
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* rt_params) {
            OPENVINO_ASSERT(!params.is_dynamic(), "[GPU] lstm_seq opt: requires static shapes");
            const auto dims = get_dims(params);
            const size_t hidden_tiles = dims.hidden_size / recurrence_hidden_per_subgroup;
            const size_t batch_tiles = ceil_div(dims.batch, get_recurrence_batch_tile(dims));
            const size_t subgroups_per_group = get_subgroups_per_group(hidden_tiles);

            // Work-groups of the same hidden units and different batches are dispatched next to each other, so they
            // reuse the rows of R in the cache.
            auto& wgs = kd.params.workGroups;
            wgs.global = {subgroups_per_group * LSTMSeqOpt::subgroup_size, batch_tiles, hidden_tiles / subgroups_per_group};
            wgs.local = {subgroups_per_group * LSTMSeqOpt::subgroup_size, 1, 1};
        }};
    }
};

class LSTMSeqOptImpl : public PrimitiveImplOCL {
public:
    DECLARE_OBJECT_TYPE_SERIALIZATION(ov::intel_gpu::ocl::LSTMSeqOptImpl)

    Stage::Ptr input_projection = make_stage<LSTMSeqOptInputProjectionGenerator>();
    Stage::Ptr recurrence = make_stage<LSTMSeqOptRecurrenceGenerator>();

    LSTMSeqOptImpl() : PrimitiveImplOCL(LSTMSeqOpt::get_type_info_static()) {}
    LSTMSeqOptImpl(const program_node& node, const RuntimeParams& params) : LSTMSeqOptImpl() {
        add_stage(input_projection, params);
        add_stage(recurrence, params);
        // execute() runs both stages unconditionally.
        OPENVINO_ASSERT(has_stage(input_projection) && has_stage(recurrence), "[GPU] lstm_seq opt: failed to generate the kernels for ", node.id());
    }

    [[nodiscard]] std::unique_ptr<primitive_impl> clone() const override {
        return make_deep_copy<LSTMSeqOptImpl>(this);
    }

    [[nodiscard]] std::vector<BufferDescriptor> get_internal_buffer_descs(const RuntimeParams& params) const override {
        const auto dims = get_dims(params);
        return {LSTMSeqOpt::get_gates_buffer_desc(dims.batch, dims.seq_length, dims.hidden_size),
                BufferDescriptor{dims.batch * dims.hidden_size, ov::element::f32}};
    }

    // The time steps depend on each other through the whole hidden state, so the recurrence kernel is launched
    // once per time step, each launch waiting for the previous one.
    [[nodiscard]] event::ptr execute(const std::vector<event::ptr>& events, primitive_inst& instance) override {
        kernel_dump_info.clear_entries();
        update_rt_params(instance);

        auto& stream = instance.get_network().get_stream();
        const auto steps = static_cast<uint32_t>(get_dims(*instance.get_impl_params()).seq_length);

        auto& scalars = recurrence->kd.params.scalars;
        scalars.resize(1);
        scalars[0].t = ScalarDescriptor::Types::UINT32;

        std::vector<event::ptr> all_events;
        all_events.reserve(steps + 1);
        all_events.push_back(execute_stage(events, instance, input_projection));
        // execute_stage records every launch in kernel_dump_info. Restoring it before each time step after the first
        // lists the recurrence kernel once instead of once per time step.
        const auto projection_dump_info = kernel_dump_info;
        for (uint32_t step = 0; step < steps; step++) {
            if (step > 0) {
                kernel_dump_info = projection_dump_info;
            }
            scalars[0].v.u32 = step;
            recurrence->kd.need_args_update = true;
            all_events.push_back(execute_stage({all_events.back()}, instance, recurrence));
        }

        return stream.aggregate_events(all_events, true, instance.is_output());
    }
};

}  // namespace

std::unique_ptr<primitive_impl> LSTMSeqOpt::create_impl(const program_node& node, const RuntimeParams& params) const {
    OPENVINO_ASSERT(node.is_type<lstm_seq>(), "[GPU] lstm_seq opt: expects an lstm_seq node");
    return std::make_unique<LSTMSeqOptImpl>(node, params);
}

}  // namespace ov::intel_gpu::ocl

BIND_BINARY_BUFFER_WITH_TYPE(ov::intel_gpu::ocl::LSTMSeqOptImpl)
