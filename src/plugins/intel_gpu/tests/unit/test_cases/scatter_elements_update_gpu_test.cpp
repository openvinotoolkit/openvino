// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gmock/gmock.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <intel_gpu/graph/network.hpp>
#include <intel_gpu/graph/topology.hpp>
#include <intel_gpu/primitives/activation.hpp>
#include <intel_gpu/primitives/data.hpp>
#include <intel_gpu/primitives/eltwise.hpp>
#include <intel_gpu/primitives/input_layout.hpp>
#include <intel_gpu/primitives/quantize.hpp>
#include <intel_gpu/primitives/reorder.hpp>
#include <intel_gpu/primitives/scatter_elements_update.hpp>
#include <intel_gpu/runtime/memory.hpp>
#include <limits>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "openvino/op/broadcast.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/tile.hpp"
#include "openvino/reference/scatter_elements_update.hpp"
#include "plugin/ops/scatter_elements_update_utils.hpp"
#include "test_utils.h"

using namespace cldnn;
using namespace ::tests;


template <typename T>
void test_d2411_axisF(bool is_caching_test) {
    //  Dictionary : 2x4x1x1
    //  Indexes : 2x2x1x1
    //  Updates : 2x2x1x1
    //  Axis : 1
    //  Output : 2x4x1x1
    //  Input values in fp16
    //
    //  Input:
    //  3.f, 6.f, 5.f, 4.f,
    //  1.f, 7.f, 2.f, 9.f
    //
    //  Indexes:
    //  0.f, 1.f
    //  2.f, 3.f
    //
    //  Updates:
    //  10.f, 11.f,
    //  12.f, 13.f
    //
    //  Output:
    //  10.f, 11.f, 5.f, 4.f,
    //  1.f, 7.f, 12.f, 13.f

    auto& engine = get_test_engine();

    auto input1 = engine.allocate_memory({ data_types::f16, format::bfyx, tensor{ 2, 4, 1, 1 } }); // Dictionary
    auto input2 = engine.allocate_memory({ data_types::f16, format::bfyx, tensor{ 2, 2, 1, 1 } }); // Indexes
    auto input3 = engine.allocate_memory({ data_types::f16, format::bfyx, tensor{ 2, 2, 1, 1 } }); // Updates
    auto axis = 1;

    set_values(input1, {
        ov::float16(3.0f), ov::float16(6.0f), ov::float16(5.0f), ov::float16(4.0f),
        ov::float16(1.0f), ov::float16(7.0f), ov::float16(2.0f), ov::float16(9.0f)
    });

    set_values(input2, {
        ov::float16(0.0f), ov::float16(1.0f),
        ov::float16(2.0f), ov::float16(3.0f)
    });

    set_values(input3, {
        ov::float16(10.0f), ov::float16(11.0f),
        ov::float16(12.0f), ov::float16(13.0f)
    });

    topology topology;
    topology.add(input_layout("InputData", input1->get_layout()));
    topology.add(input_layout("InputIndices", input2->get_layout()));
    topology.add(input_layout("InputUpdates", input3->get_layout()));
    topology.add(
        scatter_elements_update("scatter_elements_update", input_info("InputData"), input_info("InputIndices"), input_info("InputUpdates"), axis)
    );

    cldnn::network::ptr network = get_network(engine, topology, get_test_default_config(engine), get_test_stream_ptr(), is_caching_test);

    network->set_input_data("InputData", input1);
    network->set_input_data("InputIndices", input2);
    network->set_input_data("InputUpdates", input3);

    auto outputs = network->execute();

    auto output = outputs.at("scatter_elements_update").get_memory();
    cldnn::mem_lock<uint16_t, mem_lock_type::read> output_ptr(output, get_test_stream());

    std::vector<T> expected_results = {
        10.f, 11.f, 5.f, 4.f,
        1.f, 7.f, 12.f, 13.f
    };

    for (size_t i = 0; i < expected_results.size(); ++i) {
        ASSERT_EQ(expected_results[i], half_to_float(output_ptr[i]));
    }
}

TEST(scatter_elements_update_gpu_fp16, d2411_axisF) {
    test_d2411_axisF<float>(false);
}

namespace {
template<typename T, typename T_IND>
struct ScatterElementsUpdateParams {
    // Axis follows the logical (ov::Shape) order of the plain format, i.e. bfyx / bfzyx / bfwzyx,
    // not the cldnn tensor argument order (b, f, x, y, z, w). So for bfzyx axis 2 is z and axis 4 is x.
    int64_t axis;
    tensor data_tensor;
    std::vector<T> data;
    tensor indices_tensor;
    std::vector<T_IND> indices;
    std::vector<T> updates;
};

template<typename T, typename T_IND>
using ScatterElementsUpdateParamsWithFormat = std::tuple<
    ScatterElementsUpdateParams<T, T_IND>,
    format::type,     // source (plain) layout
    format::type,     // target (blocked) data layout
    format::type,     // target (blocked) indices layout
    format::type      // target (blocked) updates layout
>;

template<typename T, typename T_IND>
using ScatterElementsUpdateReduceParamsWithFormat = std::tuple<
    ScatterElementsUpdateParams<T, T_IND>,
    ScatterElementsUpdateOp::Reduction,
    bool,             // use_init_value
    format::type
>;

const std::vector<format::type> formats2D{
        format::bfyx,
        format::b_fs_yx_fsv16,
        format::b_fs_yx_fsv32,
        format::bs_fs_yx_bsv16_fsv16,
        format::bs_fs_yx_bsv16_fsv32,
        format::bs_fs_yx_bsv32_fsv16,
        format::bs_fs_yx_bsv32_fsv32,
};

const std::vector<format::type> formats3D{
        format::bfzyx,
        format::b_fs_zyx_fsv16,
        format::bs_fs_zyx_bsv16_fsv16
};

const std::vector<format::type> formats4D{
        format::bfwzyx
};

template<typename T>
std::vector<T> getValues(const std::vector<float> &values) {
    std::vector<T> result(values.begin(), values.end());
    return result;
}

template<typename T, typename T_IND>
std::vector<ScatterElementsUpdateParams<T, T_IND>> generateScatterElementsUpdateParams2D() {
    const std::vector<ScatterElementsUpdateParams<T, T_IND> > result = {
        {   1,
            tensor{2, 4, 1, 1},
            getValues<T>({ 0, 1, 2, 3, 4, 5, 6, 7 }),
            tensor{2, 2, 1, 1},
            getValues<T_IND>({ 0, 1, 2, 3 }),
            getValues<T>({ -10, -11, -12, -13 }),
        },
        {   2,
            tensor{2, 1, 2, 2},
            getValues<T>({ 0, 1, 2, 3, 4, 5, 6, 7 }),
            tensor{2, 1, 2, 1},
            getValues<T_IND>({ 0, 1, 0, 1 }),
            getValues<T>({ -10, -11, -12, -13 }),
        },
        {   3,
            tensor{2, 1, 2, 2},
            getValues<T>({ 0, 1, 2, 3, 4, 5, 6, 7 }),
            tensor{2, 1, 1, 2},
            getValues<T_IND>({ 0, 1, 0, 1 }),
            getValues<T>({ -10, -11, -12, -13 }),
        },
        {
            1,
            tensor{1, 4, 1, 1},
            getValues<T>({10, 20, 30, 40}),
            tensor{1, 2, 1, 1},
            getValues<T_IND>({2, 3}),
            getValues<T>({99, 88}),
        },
    };

    return result;
}

// Every output element takes exactly two contributions, from work items half a work group
// apart and so in different subgroups, which is the smallest case that puts more than one
// contribution into the work-group-local accumulator. Do not consolidate them onto fewer
// output elements: two contributors in different subgroups is the point.
template<typename T, typename T_IND>
std::vector<ScatterElementsUpdateParams<T, T_IND>> generateScatterElementsUpdateParamsDuplicateIndices() {
    constexpr size_t data_count = 32;
    constexpr size_t updates_count = 2 * data_count;
    std::vector<T> data(data_count);
    std::vector<T_IND> indices(updates_count);
    std::vector<T> updates(updates_count);
    for (size_t i = 0; i < data_count; ++i) {
        data[i] = static_cast<T>(i);
    }
    for (size_t i = 0; i < updates_count; ++i) {
        indices[i] = static_cast<T_IND>(i % data_count);
        updates[i] = static_cast<T>(i + 1);
    }

    return {
        {   3,
            tensor{1, 1, static_cast<int32_t>(data_count), 1},
            data,
            tensor{1, 1, static_cast<int32_t>(updates_count), 1},
            indices,
            updates,
        },
    };
}

// Duplicate indices whose updates all lie outside the window that the integer accumulator
// encoding uses for its MIN and MAX neutral elements. For that encoding to_int() is the
// identity and FP_INT_MAX / FP_INT_MIN are +/-32767, so the neutral is an ordinary in-range
// value rather than a saturating sentinel: any MIN whose operands all exceed +32767, or MAX
// whose operands are all below -32767, saturates at the neutral instead of reducing. (The
// other two encodings are unaffected -- f32 bit-reinterprets +/-MAXFLOAT and reduces it with
// fmin/fmax, and fp16 pushes the same 32767 through to_int()'s FP_SCALE multiply, where it
// clamps to +/-2^31 and does act as a sentinel.)
//
// Two updates land on every output element, from work items half a work group apart and so in
// different subgroups, which is what puts more than one contribution into the local
// accumulator and lets its starting value participate in the reduction. Every operand has to
// sit on the same side of the window: one in-range operand is itself below the MIN neutral
// (resp. above the MAX one) and would mask the saturation. `sign` picks the side, the data
// operand is placed an order of magnitude further out for the same reason, and use_init_value
// is left on so that only the work-group-local accumulator is under test.
template<typename T, typename T_IND>
std::vector<ScatterElementsUpdateParams<T, T_IND>>
generateScatterElementsUpdateParamsOutsideAccumulatorRange(float sign, float floor_value, float step) {
    constexpr size_t data_count = 32;
    constexpr size_t updates_count = 2 * data_count;
    std::vector<float> data(data_count, sign * floor_value * 10.0f);
    std::vector<float> indices(updates_count);
    std::vector<float> updates(updates_count);
    for (size_t i = 0; i < updates_count; ++i) {
        indices[i] = static_cast<float>(i % data_count);
        updates[i] = sign * (floor_value + static_cast<float>(i) * step);
    }

    return {
        {   3,
            tensor{1, 1, static_cast<int32_t>(data_count), 1},
            getValues<T>(data),
            tensor{1, 1, static_cast<int32_t>(updates_count), 1},
            getValues<T_IND>(indices),
            getValues<T>(updates),
        },
    };
}

template<typename T, typename T_IND>
std::vector<ScatterElementsUpdateParams<T, T_IND>> generateScatterElementsUpdateParams3D() {
    const std::vector<ScatterElementsUpdateParams<T, T_IND>> result = {
        {   1,
            tensor{2, 4, 1, 1, 3},
            getValues<T>({ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23 }),
            tensor{2, 1, 1, 1, 2},
            getValues<T_IND>({ 0, 3, 1, 2 }),
            getValues<T>({ -100, -110, -120, -130 }),
        },
        {   2,  // bfzyx axis 2 is z, the only dimension the indices tensor reduces (3 -> 2)
            tensor{2, 4, 1, 1, 3},
            getValues<T>({ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23 }),
            tensor{2, 1, 1, 1, 2},
            getValues<T_IND>({ 0, 1, 0, 1 }),
            getValues<T>({ -100, -110, -120, -130 }),
        },
        {
            0,
            tensor{2, 2, 2, 1, 1},
            getValues<T>({1, 2, 3, 4, 5, 6, 7, 8}),
            tensor{2, 1, 2, 1, 1},
            getValues<T_IND>({1, 0, 0, 1}),
            getValues<T>({9, 8, 7, 6}),
        }
    };

    return result;
}

template<typename T, typename T_IND>
std::vector<ScatterElementsUpdateParams<T, T_IND>> generateScatterElementsUpdateParams4D() {
    const std::vector<ScatterElementsUpdateParams<T, T_IND>> result = {
        {   2,  // bfwzyx axis 2 is w, whose size 3 is what the index values (max 2) address
            tensor{2, 4, 2, 1, 1, 3},
            getValues<T>({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
                          24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47}),
            tensor{2, 1, 1, 1, 1, 2},
            // distinct per batch: duplicates would make the NONE reduction order-dependent,
            // and the GPU scatters in parallel while the reference writes sequentially
            getValues<T_IND>({2, 1, 1, 0}),
            getValues<T>({-100, -110, -120, -130}),
        },
        {
            5,
            tensor{1, 2, 2, 2, 1, 1},
            getValues<T>({1, 2, 3, 4, 5, 6, 7, 8}),
            tensor{1, 2, 1, 2, 1, 1},
            getValues<T_IND>({1, 0, 0, 1}),
            getValues<T>({10, 11, 12, 13}),
        },
    };

    return result;
}

template<typename T>
float getError() {
    return 0.0;
}

template<>
float getError<float>() {
    return 0.001;
}

template<>
float getError<ov::float16>() {
    return 0.2;
}

struct PrintToStringParamName {
    template<typename T, typename T_IND>
    std::string operator()(const testing::TestParamInfo<ScatterElementsUpdateParamsWithFormat<T, T_IND> > &param) {
        std::stringstream buf;

        const auto& [p, plain_format, target_data_format, target_indices_format, target_updates_format] = param.param;
        buf << "_axis=" << p.axis
            << "_data=" << p.data_tensor.to_string()
            << "_indices=" << p.indices_tensor.to_string()
            << "_plainFormat=" << fmt_to_str(plain_format)
            << "_targetDataFormat=" << fmt_to_str(target_data_format)
            << "_targetIndicesFormat=" << fmt_to_str(target_indices_format)
            << "_targetUpdatesFormat=" << fmt_to_str(target_updates_format);
        return buf.str();
    }

    template<typename T, typename T_IND>
    std::string operator()(const testing::TestParamInfo<ScatterElementsUpdateReduceParamsWithFormat<T, T_IND> > &param) {
        std::stringstream buf;

        const auto& [p, mode, use_init_value, plain_format] = param.param;
        using ov::op::operator<<;
        buf << "_axis=" << p.axis
            << "_mode=" << mode
            << "_use_init_value=" << use_init_value
            << "_data=" << p.data_tensor.to_string()
            << "_indices=" << p.indices_tensor.to_string()
            << "_plainFormat=" << fmt_to_str(plain_format);
        return buf.str();
    }
};


template<typename T, typename T_IND>
struct scatter_elements_update_gpu_formats_test
        : public ::testing::TestWithParam<ScatterElementsUpdateParamsWithFormat<T, T_IND> > {
public:
    void test(bool is_caching_test) {
        const auto data_type = ov::element::from<T>();
        const auto indices_type = ov::element::from<T_IND>();

        const auto& [params, plain_format, target_data_format, _target_indices_format, _target_updates_format] = this->GetParam();
        auto target_indices_format = _target_indices_format;
        auto target_updates_format = _target_updates_format;
        auto expected = generateReferenceOutput(plain_format, params, ov::op::v12::ScatterElementsUpdate::Reduction::NONE, false);
        if (target_indices_format == format::any) {
            target_indices_format = target_data_format;
        }
        if (target_updates_format == format::any) {
            target_updates_format = target_data_format;
        }

        auto& engine = get_test_engine();
        const auto data = engine.allocate_memory({data_type, plain_format, params.data_tensor});
        const auto indices = engine.allocate_memory({indices_type, plain_format, params.indices_tensor});
        const auto updates = engine.allocate_memory({data_type, plain_format, params.indices_tensor});

        set_values(data, params.data);
        set_values(indices, params.indices);
        set_values(updates, params.updates);

        topology topology;
        topology.add(input_layout("Data", data->get_layout()));
        topology.add(input_layout("Indices", indices->get_layout()));
        topology.add(input_layout("Updates", updates->get_layout()));
        topology.add(reorder("DataReordered", input_info("Data"), target_data_format, data_type));
        topology.add(reorder("IndicesReordered", input_info("Indices"), target_indices_format, indices_type));
        topology.add(reorder("UpdatesReordered", input_info("Updates"), target_updates_format, data_type));
        topology.add(
            scatter_elements_update("ScatterEelementsUpdate", input_info("DataReordered"), input_info("IndicesReordered"),
                                    input_info("UpdatesReordered"), params.axis)
        );
        topology.add(reorder("ScatterEelementsUpdatePlain", input_info("ScatterEelementsUpdate"), plain_format, data_type));

        cldnn::network::ptr network = get_network(engine, topology, get_test_default_config(engine), get_test_stream_ptr(), is_caching_test);

        network->set_input_data("Data", data);
        network->set_input_data("Indices", indices);
        network->set_input_data("Updates", updates);

        const auto outputs = network->execute();
        const auto output = outputs.at("ScatterEelementsUpdatePlain").get_memory();
        const cldnn::mem_lock<T, mem_lock_type::read> output_ptr(output, get_test_stream());

        ASSERT_EQ(params.data.size(), output_ptr.size());
        ASSERT_EQ(expected.size(), output_ptr.size());
        for (uint32_t i = 0; i < output_ptr.size(); i++) {
            ASSERT_NEAR(output_ptr[i], expected[i], getError<T>())
                                << "format=" << fmt_to_str(target_data_format) << ", i=" << i;
        }
    }

private:
    static ov::Shape tensorToShape(const tensor &t, const format f) {
        std::vector<int> vec(cldnn::format::dimension(f));
        for (size_t i = 0; i < vec.size(); ++i) {
            vec[i] = t.sizes()[i];
        }
        std::reverse(vec.begin() + 2, vec.end());

        return ov::Shape(vec.begin(), vec.end());
    }


    static std::vector<T> generateReferenceOutput(const format fmt,
                                                  const ScatterElementsUpdateParams<T, T_IND>& p,
                                                  const ScatterElementsUpdateOp::Reduction mode,
                                                  const bool use_init_value) {
        std::vector<T> out(p.data_tensor.count());
        const auto data_shape = tensorToShape(p.data_tensor, fmt);
        const auto indices_shape = tensorToShape(p.indices_tensor, fmt);

        ov::reference::scatter_elem_update<T, T_IND>(p.data.data(),
                                                     p.indices.data(),
                                                     p.updates.data(),
                                                     p.axis,
                                                     out.data(),
                                                     data_shape,
                                                     indices_shape,
                                                     mode,
                                                     use_init_value);
        return out;
    }
};

using scatter_elements_update_gpu_formats_test_f32 = scatter_elements_update_gpu_formats_test<float, int32_t>;
using scatter_elements_update_gpu_formats_test_f16 = scatter_elements_update_gpu_formats_test<ov::float16, int32_t>;
using scatter_elements_update_gpu_formats_test_i32 = scatter_elements_update_gpu_formats_test<int32_t, int32_t>;

template<typename T, typename T_IND>
struct scatter_elements_update_gpu_reduction_test
        : public ::testing::TestWithParam<ScatterElementsUpdateReduceParamsWithFormat<T, T_IND> > {
public:
    void test(bool is_caching_test) {
        const auto data_type = ov::element::from<T>();
        const auto indices_type = ov::element::from<T_IND>();

        const auto& [params, mode, use_init_value, plain_format] = this->GetParam();
        auto expected = generateReferenceOutput(plain_format, params, mode, use_init_value);

        auto& engine = get_test_engine();
        const auto data = engine.allocate_memory({data_type, plain_format, params.data_tensor});
        const auto indices = engine.allocate_memory({indices_type, plain_format, params.indices_tensor});
        const auto updates = engine.allocate_memory({data_type, plain_format, params.indices_tensor});

        set_values(data, params.data);
        set_values(indices, params.indices);
        set_values(updates, params.updates);

        topology topology;
        topology.add(input_layout("Data", data->get_layout()));
        topology.add(input_layout("Indices", indices->get_layout()));
        topology.add(input_layout("Updates", updates->get_layout()));
        topology.add(
            scatter_elements_update("ScatterElementsUpdate",
                                    input_info("Data"),
                                    input_info("Indices"),
                                    input_info("Updates"),
                                    params.axis,
                                    mode,
                                    use_init_value)
        );
        cldnn::network::ptr network = get_network(engine, topology, get_test_default_config(engine), get_test_stream_ptr(), is_caching_test);

        network->set_input_data("Data", data);
        network->set_input_data("Indices", indices);
        network->set_input_data("Updates", updates);

        const auto outputs = network->execute();
        const auto output = outputs.at("ScatterElementsUpdate").get_memory();
        const cldnn::mem_lock<T, mem_lock_type::read> output_ptr(output, get_test_stream());

        ASSERT_EQ(params.data.size(), output_ptr.size());
        ASSERT_EQ(expected.size(), output_ptr.size());
        for (uint32_t i = 0; i < output_ptr.size(); i++) {
            ASSERT_NEAR(output_ptr[i], expected[i], getError<T>()) << ", i=" << i;
        }
    }
private:
    static ov::Shape tensorToShape(const tensor &t, const format f) {
        std::vector<int> vec(cldnn::format::dimension(f));
        for (size_t i = 0; i < vec.size(); ++i) {
            vec[i] = t.sizes()[i];
        }
        std::reverse(vec.begin() + 2, vec.end());

        return ov::Shape(vec.begin(), vec.end());
    }

    static std::vector<T> generateReferenceOutput(const format fmt,
                                                  const ScatterElementsUpdateParams<T, T_IND>& p,
                                                  const ScatterElementsUpdateOp::Reduction mode,
                                                  const bool use_init_value) {
        std::vector<T> out(p.data_tensor.count());
        const auto data_shape = tensorToShape(p.data_tensor, fmt);
        const auto indices_shape = tensorToShape(p.indices_tensor, fmt);

        ov::reference::scatter_elem_update<T, T_IND>(p.data.data(),
                                                     p.indices.data(),
                                                     p.updates.data(),
                                                     p.axis,
                                                     out.data(),
                                                     data_shape,
                                                     indices_shape,
                                                     mode,
                                                     use_init_value);
        return out;
    }
};
}; // namespace

TEST_P(scatter_elements_update_gpu_formats_test_f32, basic) {
    ASSERT_NO_FATAL_FAILURE(test(false));
}

TEST_P(scatter_elements_update_gpu_formats_test_f16, basic) {
    ASSERT_NO_FATAL_FAILURE(test(false));
}

TEST_P(scatter_elements_update_gpu_formats_test_i32, basic) {
    ASSERT_NO_FATAL_FAILURE(test(false));
}


INSTANTIATE_TEST_SUITE_P(scatter_elements_update_gpu_formats_test_f32_2d,
                         scatter_elements_update_gpu_formats_test_f32,
                         ::testing::Combine(
                                 ::testing::ValuesIn(generateScatterElementsUpdateParams2D<float, int32_t>()),
                                 ::testing::Values(format::bfyx),
                                 ::testing::ValuesIn(formats2D),
                                 ::testing::Values(format::any),
                                 ::testing::Values(format::any)
                         ),
                         PrintToStringParamName());

INSTANTIATE_TEST_SUITE_P(scatter_elements_update_gpu_formats_test_f16_2d,
                         scatter_elements_update_gpu_formats_test_f16,
                         ::testing::Combine(
                                 ::testing::ValuesIn(generateScatterElementsUpdateParams2D<ov::float16, int32_t>()),
                                 ::testing::Values(format::bfyx),
                                 ::testing::ValuesIn(formats2D),
                                 ::testing::Values(format::any),
                                 ::testing::Values(format::any)
                         ),
                         PrintToStringParamName());

INSTANTIATE_TEST_SUITE_P(scatter_elements_update_gpu_formats_test_i32_2d,
                         scatter_elements_update_gpu_formats_test_i32,
                         ::testing::Combine(
                                 ::testing::ValuesIn(generateScatterElementsUpdateParams2D<int32_t, int32_t>()),
                                 ::testing::Values(format::bfyx),
                                 ::testing::ValuesIn(formats2D),
                                 ::testing::Values(format::any),
                                 ::testing::Values(format::any)
                         ),
                         PrintToStringParamName());

INSTANTIATE_TEST_SUITE_P(scatter_elements_update_gpu_formats_test_f32_3d,
                         scatter_elements_update_gpu_formats_test_f32,
                         ::testing::Combine(
                                 ::testing::ValuesIn(generateScatterElementsUpdateParams3D<float, int32_t>()),
                                 ::testing::Values(format::bfzyx),
                                 ::testing::ValuesIn(formats3D),
                                 ::testing::Values(format::any),
                                 ::testing::Values(format::any)
                         ),
                         PrintToStringParamName());

INSTANTIATE_TEST_SUITE_P(scatter_elements_update_gpu_formats_test_f32_4d,
                         scatter_elements_update_gpu_formats_test_f32,
                         ::testing::Combine(
                                 ::testing::ValuesIn(generateScatterElementsUpdateParams4D<float, int32_t>()),
                                 ::testing::Values(format::bfwzyx),
                                 ::testing::ValuesIn(formats4D),
                                 ::testing::ValuesIn(formats4D),
                                 ::testing::ValuesIn(formats4D)
                         ),
                         PrintToStringParamName());

INSTANTIATE_TEST_SUITE_P(scatter_elements_update_gpu_formats_test_mixed_inputs,
                         scatter_elements_update_gpu_formats_test_f32,
                         ::testing::Combine(
                                 ::testing::ValuesIn(generateScatterElementsUpdateParams2D<float, int32_t>()),
                                 ::testing::Values(format::bfyx),
                                 ::testing::ValuesIn({format::b_fs_yx_fsv16, format::b_fs_yx_fsv32}),
                                 ::testing::ValuesIn({format::bs_fs_yx_bsv16_fsv16, format::bs_fs_yx_bsv32_fsv16}),
                                 ::testing::ValuesIn({format::bs_fs_yx_bsv32_fsv32, format::bfyx})
                         ),
                         PrintToStringParamName());

using scatter_elements_update_gpu_reduction_test_f16 = scatter_elements_update_gpu_reduction_test<ov::float16, int32_t>;
using scatter_elements_update_gpu_reduction_test_f32 = scatter_elements_update_gpu_reduction_test<float, int32_t>;
using scatter_elements_update_gpu_reduction_test_i32 = scatter_elements_update_gpu_reduction_test<int32_t, int32_t>;

TEST_P(scatter_elements_update_gpu_reduction_test_f16, basic) {
    ASSERT_NO_FATAL_FAILURE(test(false));
}

TEST_P(scatter_elements_update_gpu_reduction_test_f32, basic) {
    ASSERT_NO_FATAL_FAILURE(test(false));
}

TEST_P(scatter_elements_update_gpu_reduction_test_i32, basic) {
    ASSERT_NO_FATAL_FAILURE(test(false));
}

const std::vector<ov::op::v12::ScatterElementsUpdate::Reduction> reduce_modes{
    ov::op::v12::ScatterElementsUpdate::Reduction::SUM,
    ov::op::v12::ScatterElementsUpdate::Reduction::PROD,
    ov::op::v12::ScatterElementsUpdate::Reduction::MIN,
    // MAX mode omitted intentionally - see dedicated MAX tests below
    ov::op::v12::ScatterElementsUpdate::Reduction::MEAN
};

INSTANTIATE_TEST_SUITE_P(scatter_elements_update_gpu_reduction_test_f16_2d,
                         scatter_elements_update_gpu_reduction_test_f16,
                         ::testing::Combine(
                                 ::testing::ValuesIn(generateScatterElementsUpdateParams2D<ov::float16, int32_t>()),
                                 ::testing::ValuesIn(reduce_modes),
                                 ::testing::ValuesIn({true, false}),
                                 ::testing::Values(format::bfyx)
                         ),
                         PrintToStringParamName());

INSTANTIATE_TEST_SUITE_P(scatter_elements_update_gpu_reduction_test_f32_2d,
                         scatter_elements_update_gpu_reduction_test_f32,
                         ::testing::Combine(
                                 ::testing::ValuesIn(generateScatterElementsUpdateParams2D<float, int32_t>()),
                                 ::testing::ValuesIn(reduce_modes),
                                 ::testing::ValuesIn({true, false}),
                                 ::testing::Values(format::bfyx)
                         ),
                         PrintToStringParamName());

INSTANTIATE_TEST_SUITE_P(scatter_elements_update_gpu_reduction_test_i32_2d,
                         scatter_elements_update_gpu_reduction_test_i32,
                         ::testing::Combine(
                                 ::testing::ValuesIn(generateScatterElementsUpdateParams2D<int32_t, int32_t>()),
                                 ::testing::ValuesIn(reduce_modes),
                                 ::testing::ValuesIn({true, false}),
                                 ::testing::Values(format::bfyx)
                         ),
                         PrintToStringParamName());

INSTANTIATE_TEST_SUITE_P(scatter_elements_update_gpu_reduction_test_f16_3d,
                         scatter_elements_update_gpu_reduction_test_f16,
                         ::testing::Combine(
                                 ::testing::ValuesIn(generateScatterElementsUpdateParams3D<ov::float16, int32_t>()),
                                 ::testing::ValuesIn(reduce_modes),
                                 ::testing::ValuesIn({true, false}),
                                 ::testing::Values(format::bfzyx)
                         ),
                         PrintToStringParamName());

INSTANTIATE_TEST_SUITE_P(scatter_elements_update_gpu_reduction_test_f32_3d,
                         scatter_elements_update_gpu_reduction_test_f32,
                         ::testing::Combine(
                                 ::testing::ValuesIn(generateScatterElementsUpdateParams3D<float, int32_t>()),
                                 ::testing::ValuesIn(reduce_modes),
                                 ::testing::ValuesIn({true, false}),
                                 ::testing::Values(format::bfzyx)
                         ),
                         PrintToStringParamName());

INSTANTIATE_TEST_SUITE_P(scatter_elements_update_gpu_reduction_test_f16_4d,
                         scatter_elements_update_gpu_reduction_test_f16,
                         ::testing::Combine(
                                 ::testing::ValuesIn(generateScatterElementsUpdateParams4D<ov::float16, int32_t>()),
                                 ::testing::ValuesIn(reduce_modes),
                                 ::testing::ValuesIn({true, false}),
                                 ::testing::Values(format::bfwzyx)
                         ),
                         PrintToStringParamName());

INSTANTIATE_TEST_SUITE_P(scatter_elements_update_gpu_reduction_test_f32_4d,
                         scatter_elements_update_gpu_reduction_test_f32,
                         ::testing::Combine(
                                 ::testing::ValuesIn(generateScatterElementsUpdateParams4D<float, int32_t>()),
                                 ::testing::ValuesIn(reduce_modes),
                                 ::testing::ValuesIn({true, false}),
                                 ::testing::Values(format::bfwzyx)
                         ),
                         PrintToStringParamName());

INSTANTIATE_TEST_SUITE_P(scatter_elements_update_gpu_reduction_none_test_f32_2d,
                         scatter_elements_update_gpu_reduction_test_f32,
                         ::testing::Combine(
                                 ::testing::ValuesIn(generateScatterElementsUpdateParams2D<float, int32_t>()),
                                 ::testing::Values(ov::op::v12::ScatterElementsUpdate::Reduction::NONE),
                                 ::testing::Values(true),
                                 ::testing::Values(format::bfyx)
                         ),
                         PrintToStringParamName());

INSTANTIATE_TEST_SUITE_P(scatter_elements_update_gpu_duplicate_indices_f32,
                         scatter_elements_update_gpu_reduction_test_f32,
                         ::testing::Combine(
                                 ::testing::ValuesIn(generateScatterElementsUpdateParamsDuplicateIndices<float, int32_t>()),
                                 ::testing::Values(ov::op::v12::ScatterElementsUpdate::Reduction::SUM),
                                 ::testing::Values(true, false),
                                 ::testing::Values(format::bfyx)
                         ),
                         PrintToStringParamName());

INSTANTIATE_TEST_SUITE_P(scatter_elements_update_gpu_duplicate_indices_i32,
                         scatter_elements_update_gpu_reduction_test_i32,
                         ::testing::Combine(
                                 ::testing::ValuesIn(generateScatterElementsUpdateParamsDuplicateIndices<int32_t, int32_t>()),
                                 ::testing::Values(ov::op::v12::ScatterElementsUpdate::Reduction::SUM),
                                 ::testing::Values(true, false),
                                 ::testing::Values(format::bfyx)
                         ),
                         PrintToStringParamName());

INSTANTIATE_TEST_SUITE_P(scatter_elements_update_gpu_outside_accumulator_range_min_i32,
                         scatter_elements_update_gpu_reduction_test_i32,
                         ::testing::Combine(
                                 ::testing::ValuesIn(generateScatterElementsUpdateParamsOutsideAccumulatorRange<int32_t, int32_t>(1.0f, 100000.0f, 1000.0f)),
                                 ::testing::Values(ov::op::v12::ScatterElementsUpdate::Reduction::MIN),
                                 ::testing::Values(true),
                                 ::testing::Values(format::bfyx)
                         ),
                         PrintToStringParamName());

INSTANTIATE_TEST_SUITE_P(scatter_elements_update_gpu_outside_accumulator_range_max_i32,
                         scatter_elements_update_gpu_reduction_test_i32,
                         ::testing::Combine(
                                 ::testing::ValuesIn(generateScatterElementsUpdateParamsOutsideAccumulatorRange<int32_t, int32_t>(-1.0f, 100000.0f, 1000.0f)),
                                 ::testing::Values(ov::op::v12::ScatterElementsUpdate::Reduction::MAX),
                                 ::testing::Values(true),
                                 ::testing::Values(format::bfyx)
                         ),
                         PrintToStringParamName());

INSTANTIATE_TEST_SUITE_P(scatter_elements_update_gpu_max_reduction_use_init,
                         scatter_elements_update_gpu_reduction_test_f32,
                         ::testing::Combine(
                                 ::testing::ValuesIn(generateScatterElementsUpdateParams2D<float, int32_t>()),
                                 ::testing::Values(ov::op::v12::ScatterElementsUpdate::Reduction::MAX),
                                 ::testing::Values(true),
                                 ::testing::Values(format::bfyx)
                         ),
                         PrintToStringParamName());

// Disabled due to bug in reference implementation - see function reduction_neutral_value()
// in core/reference/include/openvino/reference/scatter_elements_update.hpp.
// For MAX reduction it returns numeric_limits<T>::min() which is minimal *positive*, not truly minimal value of type T,
// which causes wrong result on negative input/update values.
// Enable when/if reference implementation is fixed.
INSTANTIATE_TEST_SUITE_P(DISABLED_scatter_elements_update_gpu_max_reduction_dont_use_init,
                         scatter_elements_update_gpu_reduction_test_f32,
                         ::testing::Combine(
                                 ::testing::ValuesIn(generateScatterElementsUpdateParams2D<float, int32_t>()),
                                 ::testing::Values(ov::op::v12::ScatterElementsUpdate::Reduction::MAX),
                                 ::testing::Values(false),
                                 ::testing::Values(format::bfyx)
                         ),
                         PrintToStringParamName());

#ifdef RUN_ALL_MODEL_CACHING_TESTS
TEST_P(scatter_elements_update_gpu_formats_test_f32, basic_cached) {
    ASSERT_NO_FATAL_FAILURE(test(true));
}

TEST_P(scatter_elements_update_gpu_formats_test_f16, basic_cached) {
    ASSERT_NO_FATAL_FAILURE(test(true));
}

TEST_P(scatter_elements_update_gpu_formats_test_i32, basic_cached) {
    ASSERT_NO_FATAL_FAILURE(test(true));
}
#endif
TEST(scatter_elements_update_gpu_fp16, d2411_axisF_cached) {
    test_d2411_axisF<float>(true);
}

TEST_P(scatter_elements_update_gpu_reduction_test_f32, cached) {
    ASSERT_NO_FATAL_FAILURE(test(true));
}

TEST(scatter_elements_update_gpu_fp32, smoke_multiple_indices_mean_big_1d_dynamic) {
    auto& engine = get_test_engine();
    int num = 100;
    auto input1 = engine.allocate_memory({ data_types::f32, format::bfyx, tensor{num, 1, 1, 1 } }); // input
    auto input2 = engine.allocate_memory({ data_types::i32, format::bfyx, tensor{num, 1, 1, 1 } });  // indices
    auto input3 = engine.allocate_memory({ data_types::f32, format::bfyx, tensor{num, 1, 1, 1 } });  // updates

    std::vector<float> data(num, 0);
    std::vector<int32_t> indices(num, 0);
    std::vector<float> updates(num, 0);
    updates[0] = num;
    int32_t axis = 0;
    ScatterElementsUpdateOp::Reduction mode = ov::op::v12::ScatterElementsUpdate::Reduction::MEAN;
    bool use_init_value = false;

    set_values(input1, data);
    set_values(input2, indices);
    set_values(input3, updates);

    topology topology;
    topology.add(input_layout("input", input1->get_layout()));
    topology.add(input_layout("indices", { ov::PartialShape{ ov::Dimension(-1) }, data_types::i32, format::bfyx }));
    topology.add(input_layout("updates", { ov::PartialShape{ ov::Dimension(-1) }, data_types::f32, format::bfyx }));
    topology.add(
        scatter_elements_update(
            "scatter_elements_update",
            input_info("input"),
            input_info("indices"),
            input_info("updates"),
            axis,
            mode,
            use_init_value));

    network network(engine, topology, get_test_default_config(engine));

    network.set_input_data("input", input1);
    network.set_input_data("indices", input2);
    network.set_input_data("updates", input3);

    auto outputs = network.execute();

    auto output = outputs.at("scatter_elements_update").get_memory();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());

    std::vector<float> expected_results(num, 0);
    expected_results.front() = 1;
    for (size_t i = 0; i < expected_results.size(); ++i) {
        ASSERT_EQ(expected_results[i], output_ptr[i]);
    }
}

TEST(scatter_elements_update_gpu_fp32, smoke_multiple_indices_sum_big_1d_dynamic) {
    auto& engine = get_test_engine();
    int32_t num = 10000;
    auto input1 = engine.allocate_memory({ data_types::f32, format::bfyx, tensor{num, 1, 1, 1 } }); // input
    auto input2 = engine.allocate_memory({ data_types::i32, format::bfyx, tensor{num, 1, 1, 1 } }); // indices
    auto input3 = engine.allocate_memory({ data_types::f32, format::bfyx, tensor{num, 1, 1, 1 } }); // updates

    std::vector<float> data(num, 0);
    std::vector<int32_t> indices(num, 0);
    std::vector<float> updates(num, 0);

    const std::vector<int32_t> target_update_positions = { 0, 100, 200, 1000, 5000, 6000, 6001 };
    for (auto pos : target_update_positions) {
        updates[pos] = num;
        indices[pos] = pos;
    }

    int32_t axis = 0;
    ScatterElementsUpdateOp::Reduction mode = ov::op::v12::ScatterElementsUpdate::Reduction::SUM;
    bool use_init_value = true;

    set_values(input1, data);
    set_values(input2, indices);
    set_values(input3, updates);

    topology topology;
    topology.add(input_layout("input", { ov::PartialShape{ ov::Dimension(-1) }, data_types::f32, format::bfyx }));
    topology.add(input_layout("indices", { ov::PartialShape{ ov::Dimension(-1) }, data_types::i32, format::bfyx }));
    topology.add(input_layout("updates", { ov::PartialShape{ ov::Dimension(-1) }, data_types::f32, format::bfyx }));
    topology.add(
        scatter_elements_update(
            "scatter_elements_update",
            input_info("input"),
            input_info("indices"),
            input_info("updates"),
            axis,
            mode,
            use_init_value));

    network network(engine, topology, get_test_default_config(engine));

    network.set_input_data("input", input1);
    network.set_input_data("indices", input2);
    network.set_input_data("updates", input3);

    auto outputs = network.execute();

    auto output = outputs.at("scatter_elements_update").get_memory();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());

    std::vector<float> expected_results(num, 0);
    for (auto pos : target_update_positions) {
        expected_results[pos] = num;
    }

    for (size_t i = 0; i < expected_results.size(); ++i) {
        ASSERT_EQ(expected_results[i], output_ptr[i]);
    }
}

TEST(scatter_elements_update_gpu_fp32, smoke_sum_large_values_overflow_guard) {
    // Verifies that f32 SUM with update values >> 32768 (= INT32_MAX / FP_SCALE)
    // does not overflow the fixed-point accumulator.
    // Before the CAS fix: val * 65536 > INT32_MAX → convert_int_rte() UB → result ~0.
    auto& engine = get_test_engine();
    const int32_t num = 1;
    auto input1 = engine.allocate_memory({ data_types::f32, format::bfyx, tensor{num, 1, 1, 1} });
    auto input2 = engine.allocate_memory({ data_types::i32, format::bfyx, tensor{3,  1, 1, 1} });
    auto input3 = engine.allocate_memory({ data_types::f32, format::bfyx, tensor{3,  1, 1, 1} });

    // Each update value is 1e7 (>> 32768), all scattered to index 0.
    // Expected: output[0] = 0.0 (init) + 1e7 + 1e7 + 1e7 = 3e7
    set_values(input1, std::vector<float>{0.0f});
    set_values(input2, std::vector<int32_t>{0, 0, 0});
    set_values(input3, std::vector<float>{1e7f, 1e7f, 1e7f});

    topology topology;
    topology.add(input_layout("input",   input1->get_layout()));
    topology.add(input_layout("indices", input2->get_layout()));
    topology.add(input_layout("updates", input3->get_layout()));
    topology.add(scatter_elements_update("scatter_elements_update",
                                         input_info("input"),
                                         input_info("indices"),
                                         input_info("updates"),
                                         0,
                                         ScatterElementsUpdateOp::Reduction::SUM,
                                         true));

    network network(engine, topology, get_test_default_config(engine));
    network.set_input_data("input",   input1);
    network.set_input_data("indices", input2);
    network.set_input_data("updates", input3);
    auto outputs = network.execute();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(
        outputs.at("scatter_elements_update").get_memory(), get_test_stream());

    ASSERT_NEAR(output_ptr[0], 3e7f, 1.0f);  // must not be ~0 or inf
}

TEST(scatter_elements_update_gpu_fp32, smoke_sum_large_values_overflow_guard_dynamic) {
    // Same overflow guard as above but with dynamic (shape-agnostic) shapes,
    // which dispatch a different kernel path than static shapes.
    auto& engine = get_test_engine();
    auto input1 = engine.allocate_memory({ data_types::f32, format::bfyx, tensor{1, 1, 1, 1} });
    auto input2 = engine.allocate_memory({ data_types::i32, format::bfyx, tensor{3, 1, 1, 1} });
    auto input3 = engine.allocate_memory({ data_types::f32, format::bfyx, tensor{3, 1, 1, 1} });

    set_values(input1, std::vector<float>{0.0f});
    set_values(input2, std::vector<int32_t>{0, 0, 0});
    set_values(input3, std::vector<float>{1e7f, 1e7f, 1e7f});

    topology topology;
    topology.add(input_layout("input",   { ov::PartialShape{ ov::Dimension(-1) }, data_types::f32, format::bfyx }));
    topology.add(input_layout("indices", { ov::PartialShape{ ov::Dimension(-1) }, data_types::i32, format::bfyx }));
    topology.add(input_layout("updates", { ov::PartialShape{ ov::Dimension(-1) }, data_types::f32, format::bfyx }));
    topology.add(scatter_elements_update("scatter_elements_update",
                                         input_info("input"),
                                         input_info("indices"),
                                         input_info("updates"),
                                         0,
                                         ScatterElementsUpdateOp::Reduction::SUM,
                                         true));

    network network(engine, topology, get_test_default_config(engine));
    network.set_input_data("input",   input1);
    network.set_input_data("indices", input2);
    network.set_input_data("updates", input3);
    auto outputs = network.execute();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(outputs.at("scatter_elements_update").get_memory(), get_test_stream());

    ASSERT_NEAR(output_ptr[0], 3e7f, 1.0f);
}

namespace {
std::string reduction_mode_name(ScatterElementsUpdateOp::Reduction mode) {
    switch (mode) {
    case ScatterElementsUpdateOp::Reduction::SUM:
        return "SUM";
    case ScatterElementsUpdateOp::Reduction::MEAN:
        return "MEAN";
    case ScatterElementsUpdateOp::Reduction::MIN:
        return "MIN";
    case ScatterElementsUpdateOp::Reduction::MAX:
        return "MAX";
    case ScatterElementsUpdateOp::Reduction::PROD:
        return "PROD";
    case ScatterElementsUpdateOp::Reduction::NONE:
        return "NONE";
    }
    return "UNKNOWN";
}

struct RowReduceCaseConfig {
    std::string name;
    size_t rows = 0;
    size_t cols = 0;
    std::vector<int64_t> idx;
    ScatterElementsUpdateOp::Reduction mode = ScatterElementsUpdateOp::Reduction::SUM;
    bool use_init_val = true;
    bool expect_row_reduce = true;
    bool ref_is_oracle = true;
    std::vector<ov::float16> explicit_data;
    std::vector<ov::float16> explicit_updates;
};

std::vector<uint16_t> compute_host_row_reduce(const RowReduceCaseConfig& cfg,
                                              const std::vector<ov::float16>& data_vals,
                                              const std::vector<ov::float16>& upd_vals) {
    const size_t rows = cfg.rows;
    const size_t cols = cfg.cols;
    const size_t src_rows = cfg.idx.size();
    std::vector<uint16_t> expected(rows * cols);

    if (cfg.mode == ScatterElementsUpdateOp::Reduction::SUM || cfg.mode == ScatterElementsUpdateOp::Reduction::MEAN) {
        // Host-side sum/mean in the same int32 fixed-point representation both kernels use, plus f16 rounding.
        constexpr float fp_scale = 65504.0F;
        std::vector<int64_t> acc(rows * cols, 0);
        std::vector<int32_t> counts(rows, 0);
        if (cfg.use_init_val) {
            for (size_t i = 0; i < acc.size(); ++i) {
                acc[i] = static_cast<int64_t>(static_cast<float>(data_vals[i]) * fp_scale);
            }
        }
        for (size_t r = 0; r < src_rows; ++r) {
            int64_t dest = cfg.idx[r];
            if (dest < 0) {
                dest += static_cast<int64_t>(rows);
            }
            const auto d = static_cast<size_t>(dest);
            counts[d] += 1;
            for (size_t c = 0; c < cols; ++c) {
                acc[d * cols + c] += static_cast<int64_t>(static_cast<float>(upd_vals[r * cols + c]) * fp_scale);
            }
        }
        for (size_t dest = 0; dest < rows; ++dest) {
            for (size_t c = 0; c < cols; ++c) {
                const size_t i = dest * cols + c;
                if (counts[dest] == 0) {
                    expected[i] = data_vals[i].to_bits();
                } else {
                    ov::float16 val(static_cast<float>(acc[i]) / fp_scale);
                    if (cfg.mode == ScatterElementsUpdateOp::Reduction::MEAN) {
                        const int32_t denom = counts[dest] + (cfg.use_init_val ? 1 : 0);
                        val = ov::float16(static_cast<float>(val) / static_cast<float>(denom));
                    }
                    expected[i] = val.to_bits();
                }
            }
        }
        return expected;
    }

    std::vector<ov::float16> cur = data_vals;
    std::vector<bool> initialized(rows, cfg.use_init_val);
    for (size_t r = 0; r < src_rows; ++r) {
        int64_t dest = cfg.idx[r];
        if (dest < 0) {
            dest += static_cast<int64_t>(rows);
        }
        const auto d = static_cast<size_t>(dest);
        for (size_t c = 0; c < cols; ++c) {
            const size_t i = d * cols + c;
            const ov::float16 u = upd_vals[r * cols + c];
            if (!initialized[d]) {
                cur[i] = u;
            } else if (cfg.mode == ScatterElementsUpdateOp::Reduction::MIN) {
                if (u < cur[i]) {
                    cur[i] = u;
                }
            } else if (u > cur[i]) {
                cur[i] = u;
            }
        }
        initialized[d] = true;
    }
    for (size_t i = 0; i < expected.size(); ++i) {
        expected[i] = cur[i].to_bits();
    }
    return expected;
}

void run_row_reduce_case(const RowReduceCaseConfig& cfg) {
    auto& engine = get_test_engine();
    const size_t rows = cfg.rows;
    const size_t cols = cfg.cols;
    const size_t src_rows = cfg.idx.size();

    auto data_mem = engine.allocate_memory({data_types::f16, format::bfyx, tensor{static_cast<int>(rows), static_cast<int>(cols), 1, 1}});
    auto idx_mem = engine.allocate_memory({data_types::i32, format::bfyx, tensor{static_cast<int>(src_rows), static_cast<int>(cols), 1, 1}});
    auto upd_mem = engine.allocate_memory({data_types::f16, format::bfyx, tensor{static_cast<int>(src_rows), static_cast<int>(cols), 1, 1}});

    if (!cfg.explicit_data.empty()) {
        ASSERT_EQ(cfg.explicit_data.size(), rows * cols);
    }
    if (!cfg.explicit_updates.empty()) {
        ASSERT_EQ(cfg.explicit_updates.size(), src_rows * cols);
    }

    std::vector<ov::float16> data_vals;
    if (!cfg.explicit_data.empty()) {
        data_vals = cfg.explicit_data;
    } else {
        data_vals.resize(rows * cols);
        for (size_t i = 0; i < data_vals.size(); ++i) {
            data_vals[i] = static_cast<ov::float16>(static_cast<int>(i % 7) - 3);
        }
    }

    std::vector<ov::float16> upd_vals;
    if (!cfg.explicit_updates.empty()) {
        upd_vals = cfg.explicit_updates;
    } else {
        upd_vals.resize(src_rows * cols);
        for (size_t r = 0; r < src_rows; ++r) {
            for (size_t c = 0; c < cols; ++c) {
                upd_vals[r * cols + c] = static_cast<ov::float16>(static_cast<int>((r + c) % 5) - 2);
            }
        }
    }
    set_values(data_mem, data_vals);
    set_values(upd_mem, upd_vals);

    std::vector<int32_t> idx_vals(src_rows * cols);
    for (size_t r = 0; r < src_rows; ++r) {
        int64_t dest = cfg.idx[r];
        if (dest < 0) {
            dest += static_cast<int64_t>(rows);
        }
        ASSERT_GE(dest, 0);
        ASSERT_LT(static_cast<size_t>(dest), rows);
        for (size_t c = 0; c < cols; ++c) {
            idx_vals[r * cols + c] = static_cast<int32_t>(cfg.idx[r]);
        }
    }
    set_values(idx_mem, idx_vals);

    const auto run = [&](bool hint) {
        topology topo;
        topo.add(input_layout("data", data_mem->get_layout()));
        topo.add(input_layout("indices", idx_mem->get_layout()));
        topo.add(input_layout("updates", upd_mem->get_layout()));
        topo.add(scatter_elements_update("scatter", input_info("data"), input_info("indices"), input_info("updates"), 0, cfg.mode, cfg.use_init_val, hint));

        network net(engine, topo, get_test_default_config(engine));
        net.set_input_data("data", data_mem);
        net.set_input_data("indices", idx_mem);
        net.set_input_data("updates", upd_mem);
        const auto outputs = net.execute();

        const auto out_mem = outputs.at("scatter").get_memory();
        cldnn::mem_lock<uint16_t, mem_lock_type::read> out_ptr(out_mem, get_test_stream());
        std::vector<uint16_t> res(out_ptr.begin(), out_ptr.end());
        return std::make_pair(std::move(res), net.get_implementation_info("scatter"));
    };

    const auto ref_run = run(false);
    const auto row_reduce_run = run(true);

    EXPECT_EQ(ref_run.second.find("row_reduce"), std::string::npos) << ref_run.second;
    EXPECT_EQ(row_reduce_run.second.find("row_reduce") != std::string::npos, cfg.expect_row_reduce) << row_reduce_run.second;

    const auto expected = compute_host_row_reduce(cfg, data_vals, upd_vals);
    if (cfg.expect_row_reduce) {
        EXPECT_THAT(row_reduce_run.first, ::testing::ContainerEq(expected));
    }
    if (!cfg.expect_row_reduce || cfg.ref_is_oracle) {
        EXPECT_THAT(row_reduce_run.first, ::testing::ContainerEq(ref_run.first));
    }
    if (cfg.ref_is_oracle) {
        EXPECT_THAT(ref_run.first, ::testing::ContainerEq(expected));
    }
}

enum class RowReduceIndexPattern {
    Unique,
    DuplicatesAndUnwritten,
};

using RowReduceModeParam = std::tuple<RowReduceIndexPattern, ScatterElementsUpdateOp::Reduction, bool>;

class scatter_elements_update_row_reduce_modes_test : public testing::TestWithParam<RowReduceModeParam> {
public:
    static std::string get_test_case_name(const testing::TestParamInfo<RowReduceModeParam>& info) {
        const auto [pattern, mode, use_init_val] = info.param;
        const std::string pattern_name = (pattern == RowReduceIndexPattern::Unique) ? "unique" : "duplicates_and_unwritten";
        return pattern_name + "_" + reduction_mode_name(mode) + (use_init_val ? "_init" : "_no_init");
    }
};

TEST_P(scatter_elements_update_row_reduce_modes_test, uniform_indices) {
    const auto [pattern, mode, use_init_val] = GetParam();
    RowReduceCaseConfig cfg;
    cfg.rows = 8;
    cfg.cols = 16;
    cfg.mode = mode;
    cfg.use_init_val = use_init_val;
    cfg.expect_row_reduce = true;
    if (pattern == RowReduceIndexPattern::Unique) {
        cfg.idx = {0, 3, -1, 5};
        cfg.ref_is_oracle = true;
    } else {
        cfg.idx = {0, 0, 3, -1, 5, 5, 5, 2, -8, 7};
        cfg.ref_is_oracle = false;
    }
    run_row_reduce_case(cfg);
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         scatter_elements_update_row_reduce_modes_test,
                         ::testing::Combine(::testing::Values(RowReduceIndexPattern::Unique, RowReduceIndexPattern::DuplicatesAndUnwritten),
                                            ::testing::Values(ScatterElementsUpdateOp::Reduction::SUM,
                                                              ScatterElementsUpdateOp::Reduction::MEAN,
                                                              ScatterElementsUpdateOp::Reduction::MIN,
                                                              ScatterElementsUpdateOp::Reduction::MAX),
                                            ::testing::Bool()),
                         scatter_elements_update_row_reduce_modes_test::get_test_case_name);

using RowReduceModeInitParam = std::tuple<ScatterElementsUpdateOp::Reduction, bool>;

std::string mode_init_param_name(const testing::TestParamInfo<RowReduceModeInitParam>& info) {
    const auto [mode, use_init_val] = info.param;
    return reduction_mode_name(mode) + (use_init_val ? "_init" : "_no_init");
}

class scatter_elements_update_row_reduce_min_max_exact_fp16_test : public testing::TestWithParam<RowReduceModeInitParam> {};

TEST_P(scatter_elements_update_row_reduce_min_max_exact_fp16_test, exact_fp16_values) {
    const auto [mode, use_init_val] = GetParam();
    // Values the reference kernel's int32 fixed point cannot represent (subnormals, > 32784, +-inf).
    const std::vector<ov::float16> values = {
        ov::float16(0.1F),
        ov::float16(-0.3333F),
        ov::float16(1e-3F),
        ov::float16(6.1e-5F),
        ov::float16(1e-6F),
        ov::float16(40000.0F),
        ov::float16(-50000.0F),
        ov::float16(65504.0F),
        ov::float16(-65504.0F),
        ov::float16(std::numeric_limits<float>::infinity()),
        ov::float16(-std::numeric_limits<float>::infinity()),
    };

    RowReduceCaseConfig cfg;
    cfg.rows = 8;
    cfg.cols = 8;
    cfg.idx = {0, 0, 3, -1, 5, 5, 5, 2, -8, 7};
    cfg.mode = mode;
    cfg.use_init_val = use_init_val;
    cfg.expect_row_reduce = true;
    cfg.ref_is_oracle = false;
    cfg.explicit_data.resize(cfg.rows * cfg.cols);
    for (size_t i = 0; i < cfg.explicit_data.size(); ++i) {
        cfg.explicit_data[i] = values[i % values.size()];
    }
    cfg.explicit_updates.resize(cfg.idx.size() * cfg.cols);
    for (size_t i = 0; i < cfg.explicit_updates.size(); ++i) {
        cfg.explicit_updates[i] = values[(i + 5) % values.size()];
    }
    run_row_reduce_case(cfg);
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         scatter_elements_update_row_reduce_min_max_exact_fp16_test,
                         ::testing::Combine(::testing::Values(ScatterElementsUpdateOp::Reduction::MIN, ScatterElementsUpdateOp::Reduction::MAX),
                                            ::testing::Bool()),
                         mode_init_param_name);

class scatter_elements_update_row_reduce_unwritten_exact_test : public testing::TestWithParam<RowReduceModeInitParam> {};

TEST_P(scatter_elements_update_row_reduce_unwritten_exact_test, unwritten_rows_preserved) {
    const auto [mode, use_init_val] = GetParam();
    const std::vector<ov::float16> values = {
        ov::float16(1e-6F),
        ov::float16(6.1e-5F),
        ov::float16(0.1F),
        ov::float16(40000.0F),
        ov::float16(-50000.0F),
        ov::float16(65504.0F),
        ov::float16(-65504.0F),
    };

    RowReduceCaseConfig cfg;
    cfg.rows = 8;
    cfg.cols = 8;
    cfg.idx = {0, 0, 3, -1, 5, 5, 5, 2, -8, 7};
    cfg.mode = mode;
    cfg.use_init_val = use_init_val;
    cfg.expect_row_reduce = true;
    cfg.ref_is_oracle = false;
    cfg.explicit_data.resize(cfg.rows * cfg.cols);
    for (size_t i = 0; i < cfg.explicit_data.size(); ++i) {
        const size_t r = i / cfg.cols;
        cfg.explicit_data[i] = (r == 1 || r == 4 || r == 6) ? values[i % values.size()] : static_cast<ov::float16>(static_cast<int>(i % 7) - 3);
    }
    run_row_reduce_case(cfg);
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         scatter_elements_update_row_reduce_unwritten_exact_test,
                         ::testing::Combine(::testing::Values(ScatterElementsUpdateOp::Reduction::SUM, ScatterElementsUpdateOp::Reduction::MEAN),
                                            ::testing::Bool()),
                         mode_init_param_name);

std::vector<int64_t> make_unique_signed_indices(size_t count, size_t rows) {
    std::vector<int64_t> idx(count);
    for (size_t r = 0; r < count; ++r) {
        idx[r] = (r % 5 == 0) ? -static_cast<int64_t>(rows - r) : static_cast<int64_t>(r);
    }
    return idx;
}

class scatter_elements_update_row_reduce_shape_test : public testing::TestWithParam<RowReduceCaseConfig> {
public:
    static std::string get_test_case_name(const testing::TestParamInfo<RowReduceCaseConfig>& info) {
        return info.param.name;
    }
};

TEST_P(scatter_elements_update_row_reduce_shape_test, shape_and_limit) {
    run_row_reduce_case(GetParam());
}

INSTANTIATE_TEST_SUITE_P(
    smoke,
    scatter_elements_update_row_reduce_shape_test,
    ::testing::ValuesIn(std::vector<RowReduceCaseConfig>{
        RowReduceCaseConfig{"cols_not_multiple_of_lws", 8, 1000, {0, 2, 2, 7, -1}, ScatterElementsUpdateOp::Reduction::SUM, true, true, false},
        RowReduceCaseConfig{"more_destination_than_source_rows", 9000, 4, {0, -1, 8999}, ScatterElementsUpdateOp::Reduction::SUM, true, true, true},
        RowReduceCaseConfig{"source_rows_above_cap_falls_back",
                            9000,
                            4,
                            make_unique_signed_indices(8500, 9000),
                            ScatterElementsUpdateOp::Reduction::SUM,
                            true,
                            false,
                            true},
        RowReduceCaseConfig{"scan_cost_at_threshold_uses_row_reduce",
                            256,
                            64,
                            make_unique_signed_indices(256, 256),
                            ScatterElementsUpdateOp::Reduction::SUM,
                            true,
                            true,
                            true},
        RowReduceCaseConfig{"scan_cost_above_threshold_falls_back",
                            256,
                            63,
                            make_unique_signed_indices(256, 256),
                            ScatterElementsUpdateOp::Reduction::SUM,
                            true,
                            false,
                            true},
    }),
    scatter_elements_update_row_reduce_shape_test::get_test_case_name);

enum class RowReduceFusedOpKind {
    Activation,
    Eltwise,
    Quantize,
};

using RowReduceFusedParam = std::tuple<RowReduceFusedOpKind, ScatterElementsUpdateOp::Reduction>;

class scatter_elements_update_row_reduce_fused_test : public testing::TestWithParam<RowReduceFusedParam> {
public:
    static std::string get_test_case_name(const testing::TestParamInfo<RowReduceFusedParam>& info) {
        const auto [kind, mode] = info.param;
        std::string kind_name;
        switch (kind) {
        case RowReduceFusedOpKind::Activation:
            kind_name = "activation";
            break;
        case RowReduceFusedOpKind::Eltwise:
            kind_name = "eltwise";
            break;
        case RowReduceFusedOpKind::Quantize:
            kind_name = "quantize";
            break;
        }
        return kind_name + "_" + reduction_mode_name(mode);
    }
};

TEST_P(scatter_elements_update_row_reduce_fused_test, fused_post_op_uses_row_reduce) {
    const auto params = GetParam();
    const auto kind = std::get<0>(params);
    const auto mode = std::get<1>(params);
    auto& engine = get_test_engine();

    constexpr int rows = 8;
    constexpr int cols = 16;
    constexpr int src_rows = 5;
    const std::vector<int32_t> row_idx = {0, 3, 7, 5, 1};

    auto data_mem = engine.allocate_memory({data_types::f16, format::bfyx, tensor{rows, cols, 1, 1}});
    auto idx_mem = engine.allocate_memory({data_types::i32, format::bfyx, tensor{src_rows, cols, 1, 1}});
    auto upd_mem = engine.allocate_memory({data_types::f16, format::bfyx, tensor{src_rows, cols, 1, 1}});

    std::vector<ov::float16> data_vals(rows * cols);
    for (size_t i = 0; i < data_vals.size(); ++i) {
        data_vals[i] = static_cast<ov::float16>(static_cast<int>(i % 7) - 3);
    }
    std::vector<ov::float16> upd_vals(src_rows * cols);
    for (size_t i = 0; i < upd_vals.size(); ++i) {
        upd_vals[i] = static_cast<ov::float16>(static_cast<int>((i + 1) % 5) - 2);
    }
    std::vector<int32_t> idx_vals(src_rows * cols);
    for (size_t r = 0; r < src_rows; ++r) {
        for (size_t c = 0; c < cols; ++c) {
            idx_vals[r * cols + c] = row_idx[r];
        }
    }
    set_values(data_mem, data_vals);
    set_values(upd_mem, upd_vals);
    set_values(idx_mem, idx_vals);

    auto bias_mem = engine.allocate_memory({data_types::f16, format::bfyx, tensor{1, cols, 1, 1}});
    std::vector<ov::float16> bias_vals(cols);
    for (size_t c = 0; c < cols; ++c) {
        bias_vals[c] = static_cast<ov::float16>(static_cast<int>(c % 3) - 1);
    }
    set_values(bias_mem, bias_vals);

    auto in_lo_mem = engine.allocate_memory({data_types::f16, format::bfyx, tensor{1, cols, 1, 1}});
    auto in_hi_mem = engine.allocate_memory({data_types::f16, format::bfyx, tensor{1, cols, 1, 1}});
    auto out_lo_mem = engine.allocate_memory({data_types::f16, format::bfyx, tensor{1, 1, 1, 1}});
    auto out_hi_mem = engine.allocate_memory({data_types::f16, format::bfyx, tensor{1, 1, 1, 1}});
    set_values(in_lo_mem, std::vector<ov::float16>(cols, ov::float16(-10.0F)));
    set_values(in_hi_mem, std::vector<ov::float16>(cols, ov::float16(10.0F)));
    set_values(out_lo_mem, std::vector<ov::float16>{ov::float16(-127.0F)});
    set_values(out_hi_mem, std::vector<ov::float16>{ov::float16(127.0F)});

    const auto run = [&](bool hint, bool optimize) {
        topology topo;
        topo.add(input_layout("data", data_mem->get_layout()));
        topo.add(input_layout("indices", idx_mem->get_layout()));
        topo.add(input_layout("updates", upd_mem->get_layout()));
        topo.add(scatter_elements_update("scatter", input_info("data"), input_info("indices"), input_info("updates"), 0, mode, true, hint));

        // A network output is never fused, so a trailing primitive keeps the post-op fusible.
        std::string fused_id;
        std::string output_id;
        switch (kind) {
        case RowReduceFusedOpKind::Activation:
            topo.add(activation("post_op", input_info("scatter"), activation_func::relu));
            topo.add(activation("tail", input_info("post_op"), activation_func::abs));
            fused_id = "post_op";
            output_id = "tail";
            break;
        case RowReduceFusedOpKind::Eltwise:
            topo.add(data("bias", bias_mem));
            topo.add(eltwise("post_op", {input_info("scatter"), input_info("bias")}, eltwise_mode::sum));
            topo.add(activation("tail", input_info("post_op"), activation_func::abs));
            fused_id = "post_op";
            output_id = "tail";
            break;
        case RowReduceFusedOpKind::Quantize:
            topo.add(data("in_lo", in_lo_mem));
            topo.add(data("in_hi", in_hi_mem));
            topo.add(data("out_lo", out_lo_mem));
            topo.add(data("out_hi", out_hi_mem));
            topo.add(quantize("post_op",
                              input_info("scatter"),
                              input_info("in_lo"),
                              input_info("in_hi"),
                              input_info("out_lo"),
                              input_info("out_hi"),
                              255,
                              data_types::i8));
            topo.add(reorder("tail", input_info("post_op"), format::bfyx, data_types::f32));
            fused_id = "post_op";
            output_id = "tail";
            break;
        }

        auto cfg = get_test_default_config(engine);
        cfg.set_property(ov::intel_gpu::optimize_data(optimize));
        network net(engine, topo, cfg);
        net.set_input_data("data", data_mem);
        net.set_input_data("indices", idx_mem);
        net.set_input_data("updates", upd_mem);
        const auto outputs = net.execute();

        const auto executed_ids = net.get_executed_primitive_ids();
        const bool is_fused = std::find(executed_ids.begin(), executed_ids.end(), fused_id) == executed_ids.end();
        const auto out_mem = outputs.at(output_id).get_memory();

        std::vector<float> res;
        if (kind == RowReduceFusedOpKind::Quantize) {
            cldnn::mem_lock<float, mem_lock_type::read> out_ptr(out_mem, get_test_stream());
            res.assign(out_ptr.begin(), out_ptr.end());
        } else {
            cldnn::mem_lock<ov::float16, mem_lock_type::read> out_ptr(out_mem, get_test_stream());
            res.reserve(out_ptr.size());
            for (const auto val : out_ptr) {
                res.push_back(static_cast<float>(val));
            }
        }
        return std::make_tuple(std::move(res), net.get_implementation_info("scatter"), is_fused);
    };

    const auto [ref_out, ref_impl, ref_fused] = run(false, false);
    const auto [opt_out, opt_impl, opt_fused] = run(true, true);

    EXPECT_FALSE(ref_fused);
    EXPECT_TRUE(opt_fused);
    EXPECT_EQ(ref_impl.find("row_reduce"), std::string::npos) << ref_impl;
    EXPECT_NE(opt_impl.find("row_reduce"), std::string::npos) << opt_impl;
    if (kind == RowReduceFusedOpKind::Quantize) {
        EXPECT_THAT(opt_out, ::testing::Pointwise(::testing::FloatNear(1.0F), ref_out));
    } else {
        EXPECT_THAT(opt_out, ::testing::ContainerEq(ref_out));
    }
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         scatter_elements_update_row_reduce_fused_test,
                         ::testing::Combine(::testing::Values(RowReduceFusedOpKind::Activation, RowReduceFusedOpKind::Eltwise, RowReduceFusedOpKind::Quantize),
                                            ::testing::Values(ScatterElementsUpdateOp::Reduction::SUM,
                                                              ScatterElementsUpdateOp::Reduction::MEAN,
                                                              ScatterElementsUpdateOp::Reduction::MIN,
                                                              ScatterElementsUpdateOp::Reduction::MAX)),
                         scatter_elements_update_row_reduce_fused_test::get_test_case_name);

struct RowReduceFallbackConfig {
    std::string name;
    data_types val_type;
    tensor data_t;
    tensor idx_t;
    tensor upd_t;
    std::vector<int64_t> idx;
    int64_t axis;
    ScatterElementsUpdateOp::Reduction mode = ScatterElementsUpdateOp::Reduction::SUM;
};

template <typename T_VAL>
void run_row_reduce_fallback(const RowReduceFallbackConfig& cfg) {
    auto& engine = get_test_engine();

    auto data_mem = engine.allocate_memory({cfg.val_type, format::bfyx, cfg.data_t});
    auto idx_mem = engine.allocate_memory({data_types::i32, format::bfyx, cfg.idx_t});
    auto upd_mem = engine.allocate_memory({cfg.val_type, format::bfyx, cfg.upd_t});

    std::vector<T_VAL> data_vals(cfg.data_t.count());
    for (size_t i = 0; i < data_vals.size(); ++i) {
        data_vals[i] = static_cast<T_VAL>(static_cast<int>(i % 7) - 3);
    }
    std::vector<T_VAL> upd_vals(cfg.upd_t.count());
    for (size_t i = 0; i < upd_vals.size(); ++i) {
        upd_vals[i] = static_cast<T_VAL>(static_cast<int>((i + 1) % 5) - 2);
    }
    set_values(data_mem, data_vals);
    set_values(upd_mem, upd_vals);

    std::vector<int32_t> idx_vals(cfg.idx_t.count());
    if (cfg.axis == 0) {
        const size_t row_len = idx_vals.size() / cfg.idx.size();
        for (size_t r = 0; r < cfg.idx.size(); ++r) {
            for (size_t j = 0; j < row_len; ++j) {
                idx_vals[r * row_len + j] = static_cast<int32_t>(cfg.idx[r]);
            }
        }
    } else {
        const size_t reps = idx_vals.size() / cfg.idx.size();
        for (size_t k = 0; k < reps; ++k) {
            for (size_t r = 0; r < cfg.idx.size(); ++r) {
                idx_vals[k * cfg.idx.size() + r] = static_cast<int32_t>(cfg.idx[r]);
            }
        }
    }
    set_values(idx_mem, idx_vals);

    const auto run = [&](bool hint) {
        topology topo;
        topo.add(input_layout("data", data_mem->get_layout()));
        topo.add(input_layout("indices", idx_mem->get_layout()));
        topo.add(input_layout("updates", upd_mem->get_layout()));
        topo.add(scatter_elements_update("scatter", input_info("data"), input_info("indices"), input_info("updates"), cfg.axis, cfg.mode, true, hint));

        network net(engine, topo, get_test_default_config(engine));
        net.set_input_data("data", data_mem);
        net.set_input_data("indices", idx_mem);
        net.set_input_data("updates", upd_mem);
        const auto outputs = net.execute();

        const auto out_mem = outputs.at("scatter").get_memory();
        cldnn::mem_lock<T_VAL, mem_lock_type::read> out_ptr(out_mem, get_test_stream());
        std::vector<T_VAL> res(out_ptr.begin(), out_ptr.end());
        return std::make_pair(std::move(res), net.get_implementation_info("scatter"));
    };

    const auto ref_run = run(false);
    const auto hinted_run = run(true);

    EXPECT_EQ(hinted_run.second.find("row_reduce"), std::string::npos) << hinted_run.second;
    EXPECT_THAT(hinted_run.first, ::testing::ContainerEq(ref_run.first));
}

class scatter_elements_update_row_reduce_fallback_test : public testing::TestWithParam<RowReduceFallbackConfig> {
public:
    static std::string get_test_case_name(const testing::TestParamInfo<RowReduceFallbackConfig>& info) {
        return info.param.name;
    }
};

TEST_P(scatter_elements_update_row_reduce_fallback_test, unsupported_config_falls_back) {
    const auto& cfg = GetParam();
    if (cfg.val_type == data_types::f32) {
        run_row_reduce_fallback<float>(cfg);
    } else {
        run_row_reduce_fallback<ov::float16>(cfg);
    }
}

INSTANTIATE_TEST_SUITE_P(
    smoke,
    scatter_elements_update_row_reduce_fallback_test,
    ::testing::ValuesIn(std::vector<RowReduceFallbackConfig>{
        RowReduceFallbackConfig{"f32_values", data_types::f32, tensor{8, 16, 1, 1}, tensor{5, 16, 1, 1}, tensor{5, 16, 1, 1}, {0, 3, 7, 5, 1}, 0},
        RowReduceFallbackConfig{"feature_axis", data_types::f16, tensor{4, 8, 1, 1}, tensor{4, 2, 1, 1}, tensor{4, 2, 1, 1}, {0, 5}, 1},
        RowReduceFallbackConfig{"prod_reduction",
                                data_types::f16,
                                tensor{8, 16, 1, 1},
                                tensor{5, 16, 1, 1},
                                tensor{5, 16, 1, 1},
                                {0, 3, 7, 5, 1},
                                0,
                                ScatterElementsUpdateOp::Reduction::PROD},
    }),
    scatter_elements_update_row_reduce_fallback_test::get_test_case_name);

std::vector<int32_t> as_i32(const std::vector<int64_t>& values) {
    return std::vector<int32_t>(values.begin(), values.end());
}

std::shared_ptr<ov::op::v3::Broadcast> make_v3_broadcast(const ov::PartialShape& src, const std::vector<int64_t>& dst, ov::op::BroadcastType mode) {
    auto param = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, src);
    auto target = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{dst.size()}, as_i32(dst));
    if (mode == ov::op::BroadcastType::EXPLICIT) {
        std::vector<int64_t> mapping(dst.size());
        for (size_t d = 0; d < mapping.size(); ++d) {
            mapping[d] = static_cast<int64_t>(d);
        }
        auto axes_mapping = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{mapping.size()}, as_i32(mapping));
        return std::make_shared<ov::op::v3::Broadcast>(param, target, axes_mapping, mode);
    }
    return std::make_shared<ov::op::v3::Broadcast>(param, target, mode);
}

struct RowReduceHintCase {
    std::string name;
    std::function<std::shared_ptr<ov::Node>()> make_producer;
    int64_t axis;
    bool expected_hint;
};

class scatter_elements_update_row_reduce_hint_test : public testing::TestWithParam<RowReduceHintCase> {
public:
    static std::string get_test_case_name(const testing::TestParamInfo<RowReduceHintCase>& info) {
        return info.param.name;
    }
};

TEST_P(scatter_elements_update_row_reduce_hint_test, detects_uniform_indices) {
    const auto& cfg = GetParam();
    const auto producer = cfg.make_producer();
    producer->validate_and_infer_types();
    EXPECT_EQ(ov::intel_gpu::has_uniform_indices_along_non_scatter_axes(producer->output(0), cfg.axis), cfg.expected_hint);
}

INSTANTIATE_TEST_SUITE_P(
    smoke,
    scatter_elements_update_row_reduce_hint_test,
    ::testing::ValuesIn(std::vector<RowReduceHintCase>{
        RowReduceHintCase{"v1_numpy_column",
                          []() -> std::shared_ptr<ov::Node> {
                              auto param = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{10, 1});
                              auto target = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, std::vector<int32_t>{10, 4});
                              return std::make_shared<ov::op::v1::Broadcast>(param, target, ov::op::AutoBroadcastSpec(ov::op::AutoBroadcastType::NUMPY));
                          },
                          0,
                          true},
        RowReduceHintCase{"v3_numpy_column",
                          []() {
                              return make_v3_broadcast({10, 1}, {10, 4}, ov::op::BroadcastType::NUMPY);
                          },
                          0,
                          true},
        RowReduceHintCase{"v3_numpy_unit_source",
                          []() {
                              return make_v3_broadcast({1, 1}, {10, 4}, ov::op::BroadcastType::NUMPY);
                          },
                          0,
                          true},
        RowReduceHintCase{"v3_bidirectional",
                          []() {
                              return make_v3_broadcast({10, 1}, {10, 4}, ov::op::BroadcastType::BIDIRECTIONAL);
                          },
                          0,
                          true},
        RowReduceHintCase{"v3_explicit_identity",
                          []() {
                              return make_v3_broadcast({10, 1}, {10, 4}, ov::op::BroadcastType::EXPLICIT);
                          },
                          0,
                          true},
        RowReduceHintCase{"v3_pdpd_axis_0",
                          []() -> std::shared_ptr<ov::Node> {
                              auto param = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{10, 1});
                              auto target = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, std::vector<int32_t>{10, 4});
                              return std::make_shared<ov::op::v3::Broadcast>(param, target, ov::op::BroadcastModeSpec(ov::op::BroadcastType::PDPD, 0));
                          },
                          0,
                          true},
        RowReduceHintCase{"v3_explicit_1d_to_2d_axis_0",
                          []() -> std::shared_ptr<ov::Node> {
                              auto param = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{10});
                              auto target = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, std::vector<int32_t>{10, 4});
                              auto axis_0 = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{1}, std::vector<int32_t>{0});
                              return std::make_shared<ov::op::v3::Broadcast>(param, target, axis_0, ov::op::BroadcastType::EXPLICIT);
                          },
                          0,
                          true},
        RowReduceHintCase{"convert_wrapping_broadcast",
                          []() -> std::shared_ptr<ov::Node> {
                              auto bcast = make_v3_broadcast({10, 1}, {10, 4}, ov::op::BroadcastType::NUMPY);
                              return std::make_shared<ov::op::v0::Convert>(bcast, ov::element::i32);
                          },
                          0,
                          true},
        RowReduceHintCase{"tile_column",
                          []() -> std::shared_ptr<ov::Node> {
                              auto param = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{10, 1});
                              auto repeats = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, std::vector<int64_t>{1, 4});
                              return std::make_shared<ov::op::v0::Tile>(param, repeats);
                          },
                          0,
                          true},
        RowReduceHintCase{"v3_numpy_varies_along_row",
                          []() {
                              return make_v3_broadcast({1, 4}, {10, 4}, ov::op::BroadcastType::NUMPY);
                          },
                          0,
                          false},
        RowReduceHintCase{"v3_explicit_mapped_to_column_axis",
                          []() -> std::shared_ptr<ov::Node> {
                              auto param = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{4});
                              auto target = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, std::vector<int32_t>{10, 4});
                              auto axis_1 = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{1}, std::vector<int32_t>{1});
                              return std::make_shared<ov::op::v3::Broadcast>(param, target, axis_1, ov::op::BroadcastType::EXPLICIT);
                          },
                          0,
                          false},
        RowReduceHintCase{"v3_pdpd_axis_1_varies_along_row",
                          []() -> std::shared_ptr<ov::Node> {
                              auto param = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{4, 1});
                              auto target = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, std::vector<int32_t>{10, 4});
                              return std::make_shared<ov::op::v3::Broadcast>(param, target, ov::op::BroadcastModeSpec(ov::op::BroadcastType::PDPD, 1));
                          },
                          0,
                          false},
        RowReduceHintCase{"tile_varies_along_row",
                          []() -> std::shared_ptr<ov::Node> {
                              auto param = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{1, 4});
                              auto repeats = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, std::vector<int64_t>{10, 1});
                              return std::make_shared<ov::op::v0::Tile>(param, repeats);
                          },
                          0,
                          false},
        RowReduceHintCase{"dynamic_source_shape",
                          []() {
                              return make_v3_broadcast({ov::Dimension::dynamic(), 1}, {10, 4}, ov::op::BroadcastType::NUMPY);
                          },
                          0,
                          false},
        RowReduceHintCase{"plain_parameter",
                          []() -> std::shared_ptr<ov::Node> {
                              return std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{10, 1});
                          },
                          0,
                          false},
    }),
    scatter_elements_update_row_reduce_hint_test::get_test_case_name);
}  // namespace
