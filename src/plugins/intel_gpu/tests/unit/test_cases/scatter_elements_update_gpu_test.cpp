// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gmock/gmock.h>

#include <algorithm>
#include <cmath>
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
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "openvino/reference/scatter_elements_update.hpp"
#include "scatter_elements_update_inst.h"
#include "scatter_update/scatter_elements_update_kernel_ref.h"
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

TEST(scatter_elements_update_gpu_fp16, d2411_axisF_cached) {
    test_d2411_axisF<float>(true);
}

// Export/import of the compiled network does not depend on the data/indices shapes or the scatter axis,
// so the cached variants run only the first shape/axis set with every format, reduction mode and use_init value.
template <typename P>
static std::vector<P> first_param_only(std::vector<P> all) {
    all.resize(1);
    return all;
}

using scatter_elements_update_gpu_formats_test_f32_cached = scatter_elements_update_gpu_formats_test_f32;
using scatter_elements_update_gpu_formats_test_f16_cached = scatter_elements_update_gpu_formats_test_f16;
using scatter_elements_update_gpu_formats_test_i32_cached = scatter_elements_update_gpu_formats_test_i32;
using scatter_elements_update_gpu_reduction_test_f32_cached = scatter_elements_update_gpu_reduction_test_f32;

TEST_P(scatter_elements_update_gpu_formats_test_f32_cached, basic) {
    ASSERT_NO_FATAL_FAILURE(test(true));
}

TEST_P(scatter_elements_update_gpu_formats_test_f16_cached, basic) {
    ASSERT_NO_FATAL_FAILURE(test(true));
}

TEST_P(scatter_elements_update_gpu_formats_test_i32_cached, basic) {
    ASSERT_NO_FATAL_FAILURE(test(true));
}

TEST_P(scatter_elements_update_gpu_reduction_test_f32_cached, basic) {
    ASSERT_NO_FATAL_FAILURE(test(true));
}

INSTANTIATE_TEST_SUITE_P(scatter_elements_update_gpu_formats_test_f32_2d,
                         scatter_elements_update_gpu_formats_test_f32_cached,
                         ::testing::Combine(
                                 ::testing::ValuesIn(first_param_only(generateScatterElementsUpdateParams2D<float, int32_t>())),
                                 ::testing::Values(format::bfyx),
                                 ::testing::ValuesIn(formats2D),
                                 ::testing::Values(format::any),
                                 ::testing::Values(format::any)
                         ),
                         PrintToStringParamName());

INSTANTIATE_TEST_SUITE_P(scatter_elements_update_gpu_formats_test_f16_2d,
                         scatter_elements_update_gpu_formats_test_f16_cached,
                         ::testing::Combine(
                                 ::testing::ValuesIn(first_param_only(generateScatterElementsUpdateParams2D<ov::float16, int32_t>())),
                                 ::testing::Values(format::bfyx),
                                 ::testing::ValuesIn(formats2D),
                                 ::testing::Values(format::any),
                                 ::testing::Values(format::any)
                         ),
                         PrintToStringParamName());

INSTANTIATE_TEST_SUITE_P(scatter_elements_update_gpu_formats_test_i32_2d,
                         scatter_elements_update_gpu_formats_test_i32_cached,
                         ::testing::Combine(
                                 ::testing::ValuesIn(first_param_only(generateScatterElementsUpdateParams2D<int32_t, int32_t>())),
                                 ::testing::Values(format::bfyx),
                                 ::testing::ValuesIn(formats2D),
                                 ::testing::Values(format::any),
                                 ::testing::Values(format::any)
                         ),
                         PrintToStringParamName());

INSTANTIATE_TEST_SUITE_P(scatter_elements_update_gpu_formats_test_f32_3d,
                         scatter_elements_update_gpu_formats_test_f32_cached,
                         ::testing::Combine(
                                 ::testing::ValuesIn(first_param_only(generateScatterElementsUpdateParams3D<float, int32_t>())),
                                 ::testing::Values(format::bfzyx),
                                 ::testing::ValuesIn(formats3D),
                                 ::testing::Values(format::any),
                                 ::testing::Values(format::any)
                         ),
                         PrintToStringParamName());

INSTANTIATE_TEST_SUITE_P(scatter_elements_update_gpu_formats_test_f32_4d,
                         scatter_elements_update_gpu_formats_test_f32_cached,
                         ::testing::Combine(
                                 ::testing::ValuesIn(first_param_only(generateScatterElementsUpdateParams4D<float, int32_t>())),
                                 ::testing::Values(format::bfwzyx),
                                 ::testing::ValuesIn(formats4D),
                                 ::testing::ValuesIn(formats4D),
                                 ::testing::ValuesIn(formats4D)
                         ),
                         PrintToStringParamName());

INSTANTIATE_TEST_SUITE_P(scatter_elements_update_gpu_formats_test_mixed_inputs,
                         scatter_elements_update_gpu_formats_test_f32_cached,
                         ::testing::Combine(
                                 ::testing::ValuesIn(first_param_only(generateScatterElementsUpdateParams2D<float, int32_t>())),
                                 ::testing::Values(format::bfyx),
                                 ::testing::ValuesIn({format::b_fs_yx_fsv16, format::b_fs_yx_fsv32}),
                                 ::testing::ValuesIn({format::bs_fs_yx_bsv16_fsv16, format::bs_fs_yx_bsv32_fsv16}),
                                 ::testing::ValuesIn({format::bs_fs_yx_bsv32_fsv32, format::bfyx})
                         ),
                         PrintToStringParamName());

INSTANTIATE_TEST_SUITE_P(scatter_elements_update_gpu_reduction_test_f32_2d,
                         scatter_elements_update_gpu_reduction_test_f32_cached,
                         ::testing::Combine(
                                 ::testing::ValuesIn(first_param_only(generateScatterElementsUpdateParams2D<float, int32_t>())),
                                 ::testing::ValuesIn(reduce_modes),
                                 ::testing::ValuesIn({true, false}),
                                 ::testing::Values(format::bfyx)
                         ),
                         PrintToStringParamName());

INSTANTIATE_TEST_SUITE_P(scatter_elements_update_gpu_reduction_test_f32_3d,
                         scatter_elements_update_gpu_reduction_test_f32_cached,
                         ::testing::Combine(
                                 ::testing::ValuesIn(first_param_only(generateScatterElementsUpdateParams3D<float, int32_t>())),
                                 ::testing::ValuesIn(reduce_modes),
                                 ::testing::ValuesIn({true, false}),
                                 ::testing::Values(format::bfzyx)
                         ),
                         PrintToStringParamName());

INSTANTIATE_TEST_SUITE_P(scatter_elements_update_gpu_reduction_test_f32_4d,
                         scatter_elements_update_gpu_reduction_test_f32_cached,
                         ::testing::Combine(
                                 ::testing::ValuesIn(first_param_only(generateScatterElementsUpdateParams4D<float, int32_t>())),
                                 ::testing::ValuesIn(reduce_modes),
                                 ::testing::ValuesIn({true, false}),
                                 ::testing::Values(format::bfwzyx)
                         ),
                         PrintToStringParamName());

INSTANTIATE_TEST_SUITE_P(scatter_elements_update_gpu_reduction_none_test_f32_2d,
                         scatter_elements_update_gpu_reduction_test_f32_cached,
                         ::testing::Combine(
                                 ::testing::ValuesIn(first_param_only(generateScatterElementsUpdateParams2D<float, int32_t>())),
                                 ::testing::Values(ov::op::v12::ScatterElementsUpdate::Reduction::NONE),
                                 ::testing::Values(true),
                                 ::testing::Values(format::bfyx)
                         ),
                         PrintToStringParamName());

INSTANTIATE_TEST_SUITE_P(scatter_elements_update_gpu_max_reduction_use_init,
                         scatter_elements_update_gpu_reduction_test_f32_cached,
                         ::testing::Combine(
                                 ::testing::ValuesIn(first_param_only(generateScatterElementsUpdateParams2D<float, int32_t>())),
                                 ::testing::Values(ov::op::v12::ScatterElementsUpdate::Reduction::MAX),
                                 ::testing::Values(true),
                                 ::testing::Values(format::bfyx)
                         ),
                         PrintToStringParamName());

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

// Without use_init_val, duplicate targets reduced by different work groups must not reset each other's
// contributions, and positions without updates must keep the original data. The first shape selects the
// local memory path and the second one the global memory path.
TEST(scatter_elements_update_gpu_fp32, smoke_reduction_no_init_val_duplicates_across_work_groups) {
    using Reduction = ScatterElementsUpdateOp::Reduction;
    auto& engine = get_test_engine();
    for (const auto& shape : {ov::Shape{1, 15, 1, 260}, ov::Shape{1, 1, 1, 20000}}) {
        const size_t size_x = shape[3];
        std::vector<float> data_values(ov::shape_size(shape));
        std::vector<float> update_values(data_values.size());
        std::vector<int32_t> index_values(data_values.size());
        for (size_t i = 0; i < data_values.size(); ++i) {
            data_values[i] = static_cast<float>(static_cast<int>(i % 7) - 3);
            // Contributors to one target are size_x / 5 apart; i % 7 keeps their values distinct so that
            // MIN/MAX also detect a lost contribution.
            update_values[i] = static_cast<float>(i % 7 + 1);
            // Every fifth x position receives five updates from x positions far apart.
            index_values[i] = static_cast<int32_t>((i % size_x) * 5 % size_x);
        }
        for (auto mode : {Reduction::SUM, Reduction::PROD, Reduction::MIN, Reduction::MAX, Reduction::MEAN}) {
            SCOPED_TRACE("shape=" + shape.to_string() + " mode=" + std::to_string(static_cast<int>(mode)));
            std::vector<float> expected(data_values.size());
            ov::reference::scatter_elem_update(data_values.data(), index_values.data(), update_values.data(), 3, expected.data(), shape, shape, mode, false);

            auto data = engine.allocate_memory({ov::PartialShape(shape), data_types::f32, format::bfyx});
            auto indices = engine.allocate_memory({ov::PartialShape(shape), data_types::i32, format::bfyx});
            auto updates = engine.allocate_memory({ov::PartialShape(shape), data_types::f32, format::bfyx});
            set_values(data, data_values);
            set_values(indices, index_values);
            set_values(updates, update_values);

            topology topology(input_layout("data", data->get_layout()),
                              input_layout("indices", indices->get_layout()),
                              input_layout("updates", updates->get_layout()),
                              scatter_elements_update("scatter", input_info("data"), input_info("indices"), input_info("updates"), 3, mode, false));
            network network(engine, topology, get_test_default_config(engine));
            network.set_input_data("data", data);
            network.set_input_data("indices", indices);
            network.set_input_data("updates", updates);
            auto output = network.execute().at("scatter").get_memory();
            mem_lock<float, mem_lock_type::read> result(output, get_test_stream());
            ASSERT_EQ(result.size(), expected.size());
            for (size_t i = 0; i < expected.size(); ++i) {
                ASSERT_NEAR(result[i], expected[i], 1e-3f) << "i=" << i;
            }
        }
    }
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
                                              const std::vector<int32_t>& idx_vals,
                                              const std::vector<ov::float16>& upd_vals) {
    const size_t rows = cfg.rows;
    const size_t cols = cfg.cols;
    const size_t src_rows = cfg.idx.size();
    std::vector<ov::float16> ref_out(rows * cols);
    ov::reference::scatter_elem_update<ov::float16, int32_t>(data_vals.data(),
                                                             idx_vals.data(),
                                                             upd_vals.data(),
                                                             0,
                                                             ref_out.data(),
                                                             ov::Shape{rows, cols},
                                                             ov::Shape{src_rows, cols},
                                                             cfg.mode,
                                                             cfg.use_init_val);
    std::vector<uint16_t> expected(rows * cols);
    for (size_t i = 0; i < expected.size(); ++i) {
        expected[i] = ref_out[i].to_bits();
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

    const auto row_reduce_run = run(true);
    EXPECT_EQ(row_reduce_run.second.find("row_reduce") != std::string::npos, cfg.expect_row_reduce) << row_reduce_run.second;

    const auto expected = compute_host_row_reduce(cfg, data_vals, idx_vals, upd_vals);
    if (cfg.expect_row_reduce) {
        EXPECT_THAT(row_reduce_run.first, ::testing::ContainerEq(expected));
    }
    if (!cfg.expect_row_reduce || cfg.ref_is_oracle) {
        const auto ref_run = run(false);
        EXPECT_EQ(ref_run.second.find("row_reduce"), std::string::npos) << ref_run.second;
        EXPECT_THAT(row_reduce_run.first, ::testing::ContainerEq(ref_run.first));
        if (cfg.ref_is_oracle) {
            EXPECT_THAT(ref_run.first, ::testing::ContainerEq(expected));
        }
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
        // ref converts fp16 PROD through int32 fixed point (losing -0.0 sign bits), whereas row-reduce and ov::reference match bit-for-bit.
        cfg.ref_is_oracle = (mode != ScatterElementsUpdateOp::Reduction::PROD);
    } else {
        cfg.idx = {0, 0, 3, -1, 5, 5, 5, 2, -8, 7};
        cfg.ref_is_oracle = false;
    }
    run_row_reduce_case(cfg);
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         scatter_elements_update_row_reduce_modes_test,
                         ::testing::Values(RowReduceModeParam{RowReduceIndexPattern::DuplicatesAndUnwritten, ScatterElementsUpdateOp::Reduction::SUM, true},
                                           RowReduceModeParam{RowReduceIndexPattern::DuplicatesAndUnwritten, ScatterElementsUpdateOp::Reduction::SUM, false},
                                           RowReduceModeParam{RowReduceIndexPattern::DuplicatesAndUnwritten, ScatterElementsUpdateOp::Reduction::MEAN, true},
                                           RowReduceModeParam{RowReduceIndexPattern::DuplicatesAndUnwritten, ScatterElementsUpdateOp::Reduction::MEAN, false},
                                           RowReduceModeParam{RowReduceIndexPattern::DuplicatesAndUnwritten, ScatterElementsUpdateOp::Reduction::MIN, true},
                                           RowReduceModeParam{RowReduceIndexPattern::DuplicatesAndUnwritten, ScatterElementsUpdateOp::Reduction::MIN, false},
                                           RowReduceModeParam{RowReduceIndexPattern::DuplicatesAndUnwritten, ScatterElementsUpdateOp::Reduction::MAX, true},
                                           RowReduceModeParam{RowReduceIndexPattern::DuplicatesAndUnwritten, ScatterElementsUpdateOp::Reduction::MAX, false},
                                           RowReduceModeParam{RowReduceIndexPattern::DuplicatesAndUnwritten, ScatterElementsUpdateOp::Reduction::PROD, true},
                                           RowReduceModeParam{RowReduceIndexPattern::DuplicatesAndUnwritten, ScatterElementsUpdateOp::Reduction::PROD, false},
                                           RowReduceModeParam{RowReduceIndexPattern::Unique, ScatterElementsUpdateOp::Reduction::SUM, true},
                                           RowReduceModeParam{RowReduceIndexPattern::Unique, ScatterElementsUpdateOp::Reduction::MIN, false}),
                         scatter_elements_update_row_reduce_modes_test::get_test_case_name);

using RowReduceModeInitParam = std::tuple<ScatterElementsUpdateOp::Reduction, bool>;

std::string mode_init_param_name(const testing::TestParamInfo<RowReduceModeInitParam>& info) {
    const auto [mode, use_init_val] = info.param;
    return reduction_mode_name(mode) + (use_init_val ? "_init" : "_no_init");
}

class scatter_elements_update_row_reduce_min_max_exact_fp16_test : public testing::TestWithParam<RowReduceModeInitParam> {};

TEST_P(scatter_elements_update_row_reduce_min_max_exact_fp16_test, exact_fp16_values) {
    const auto [mode, use_init_val] = GetParam();
    // Values the reference kernel's int32 fixed point cannot represent (subnormals, > 32784).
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
                         ::testing::Values(RowReduceModeInitParam{ScatterElementsUpdateOp::Reduction::MIN, true},
                                           RowReduceModeInitParam{ScatterElementsUpdateOp::Reduction::MAX, false}),
                         mode_init_param_name);

class scatter_elements_update_row_reduce_min_max_inf_test : public testing::TestWithParam<RowReduceModeInitParam> {};

TEST_P(scatter_elements_update_row_reduce_min_max_inf_test, preserves_infinities) {
    // ov::reference::scatter_elem_update seeds !use_init_val with numeric_limits::max()/lowest() instead of +-inf,
    // so verify infinity preservation directly here.
    const auto [mode, use_init_val] = GetParam();
    const ov::float16 pos_inf(std::numeric_limits<float>::infinity());
    const ov::float16 neg_inf(-std::numeric_limits<float>::infinity());
    const ov::float16 one(1.0F);
    const ov::float16 neg_one(-1.0F);

    auto& engine = get_test_engine();
    auto data_mem = engine.allocate_memory({data_types::f16, format::bfyx, tensor{4, 2, 1, 1}});
    auto idx_mem = engine.allocate_memory({data_types::i32, format::bfyx, tensor{4, 2, 1, 1}});
    auto upd_mem = engine.allocate_memory({data_types::f16, format::bfyx, tensor{4, 2, 1, 1}});

    set_values(data_mem, std::vector<ov::float16>{one, neg_one, one, neg_one, pos_inf, neg_inf, pos_inf, neg_inf});
    set_values(idx_mem, std::vector<int32_t>{0, 0, 1, 1, 2, 2, 2, 2});
    set_values(upd_mem, std::vector<ov::float16>{pos_inf, pos_inf, neg_inf, neg_inf, pos_inf, neg_inf, one, neg_one});

    topology topo;
    topo.add(input_layout("data", data_mem->get_layout()));
    topo.add(input_layout("indices", idx_mem->get_layout()));
    topo.add(input_layout("updates", upd_mem->get_layout()));
    topo.add(scatter_elements_update("scatter", input_info("data"), input_info("indices"), input_info("updates"), 0, mode, use_init_val, true));

    network net(engine, topo, get_test_default_config(engine));
    net.set_input_data("data", data_mem);
    net.set_input_data("indices", idx_mem);
    net.set_input_data("updates", upd_mem);
    const auto outputs = net.execute();
    EXPECT_NE(net.get_implementation_info("scatter").find("row_reduce"), std::string::npos);

    cldnn::mem_lock<uint16_t, mem_lock_type::read> out_ptr(outputs.at("scatter").get_memory(), get_test_stream());
    const std::vector<uint16_t> got(out_ptr.begin(), out_ptr.end());

    const bool is_min = (mode == ScatterElementsUpdateOp::Reduction::MIN);
    const std::vector<ov::float16> expected_vals = {
        (is_min && use_init_val) ? one : pos_inf,
        (is_min && use_init_val) ? neg_one : pos_inf,
        (!is_min && use_init_val) ? one : neg_inf,
        (!is_min && use_init_val) ? neg_one : neg_inf,
        is_min ? one : pos_inf,
        is_min ? neg_inf : neg_one,
        pos_inf,
        neg_inf,
    };
    std::vector<uint16_t> expected_bits;
    expected_bits.reserve(expected_vals.size());
    for (const auto v : expected_vals) {
        expected_bits.push_back(v.to_bits());
    }
    EXPECT_THAT(got, ::testing::ContainerEq(expected_bits));
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         scatter_elements_update_row_reduce_min_max_inf_test,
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
                         ::testing::Values(RowReduceModeInitParam{ScatterElementsUpdateOp::Reduction::SUM, false},
                                           RowReduceModeInitParam{ScatterElementsUpdateOp::Reduction::PROD, true}),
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
        RowReduceCaseConfig{"source_rows_above_cap_uses_chunked_row_reduce",
                            8,
                            300,
                            [] {
                                std::vector<int64_t> idx(8500);
                                for (size_t r = 0; r < idx.size(); ++r) {
                                    idx[r] = (r % 9 == 0) ? -static_cast<int64_t>((r % 7) + 1) : static_cast<int64_t>(r % 7);
                                }
                                return idx;
                            }(),
                            ScatterElementsUpdateOp::Reduction::SUM,
                            true,
                            true,
                            false},
        RowReduceCaseConfig{"source_rows_above_cap_narrow_falls_back",
                            9000,
                            4,
                            make_unique_signed_indices(8500, 9000),
                            ScatterElementsUpdateOp::Reduction::SUM,
                            true,
                            false,
                            true},
        RowReduceCaseConfig{"scan_cost_at_threshold_uses_row_reduce",
                            256,
                            128,
                            make_unique_signed_indices(256, 256),
                            ScatterElementsUpdateOp::Reduction::SUM,
                            true,
                            true,
                            true},
        RowReduceCaseConfig{"scan_cost_above_threshold_falls_back",
                            256,
                            127,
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
                         ::testing::Values(RowReduceFusedParam{RowReduceFusedOpKind::Activation, ScatterElementsUpdateOp::Reduction::SUM},
                                           RowReduceFusedParam{RowReduceFusedOpKind::Eltwise, ScatterElementsUpdateOp::Reduction::MIN},
                                           RowReduceFusedParam{RowReduceFusedOpKind::Quantize, ScatterElementsUpdateOp::Reduction::MEAN}),
                         scatter_elements_update_row_reduce_fused_test::get_test_case_name);

std::vector<int32_t> make_uniform_indices(const ov::Shape& shape, int64_t axis, const std::vector<int32_t>& axis_indices) {
    const size_t total = ov::shape_size(shape);
    size_t inner = 1;
    for (size_t d = static_cast<size_t>(axis) + 1; d < shape.size(); ++d) {
        inner *= shape[d];
    }
    const size_t axis_len = shape[static_cast<size_t>(axis)];
    std::vector<int32_t> result(total);
    for (size_t i = 0; i < total; ++i) {
        result[i] = axis_indices[(i / inner) % axis_len];
    }
    return result;
}

template <typename T_VAL>
void run_row_reduce_general(const ov::Shape& data_shape,
                            const ov::Shape& upd_shape,
                            format::type fmt,
                            int64_t axis,
                            const std::vector<int32_t>& axis_indices,
                            ScatterElementsUpdateOp::Reduction mode,
                            bool use_init_val) {
    auto& engine = get_test_engine();
    const auto dt = ov::element::from<T_VAL>();
    const layout data_layout{ov::PartialShape(data_shape), dt, fmt};
    const layout idx_layout{ov::PartialShape(upd_shape), data_types::i32, fmt};
    const layout upd_layout{ov::PartialShape(upd_shape), dt, fmt};

    auto data_mem = engine.allocate_memory(data_layout);
    auto idx_mem = engine.allocate_memory(idx_layout);
    auto upd_mem = engine.allocate_memory(upd_layout);

    std::vector<T_VAL> data_vals(ov::shape_size(data_shape));
    std::vector<T_VAL> upd_vals(ov::shape_size(upd_shape));
    for (size_t i = 0; i < data_vals.size(); ++i) {
        if constexpr (std::is_unsigned_v<T_VAL>) {
            data_vals[i] = static_cast<T_VAL>((i % 4) + 1);
        } else {
            data_vals[i] = static_cast<T_VAL>(static_cast<int>(i % 7) - 3);
        }
    }
    for (size_t i = 0; i < upd_vals.size(); ++i) {
        if constexpr (std::is_unsigned_v<T_VAL>) {
            upd_vals[i] = static_cast<T_VAL>((i % 3) + 1);
        } else {
            upd_vals[i] = static_cast<T_VAL>(static_cast<int>((i + 1) % 5) - 2);
        }
    }
    const auto idx_vals = make_uniform_indices(upd_shape, axis, axis_indices);

    set_values(data_mem, data_vals);
    set_values(idx_mem, idx_vals);
    set_values(upd_mem, upd_vals);

    topology topo;
    topo.add(input_layout("data", data_layout));
    topo.add(input_layout("indices", idx_layout));
    topo.add(input_layout("updates", upd_layout));
    topo.add(scatter_elements_update("scatter", input_info("data"), input_info("indices"), input_info("updates"), axis, mode, use_init_val, true));

    network net(engine, topo, get_test_default_config(engine));
    net.set_input_data("data", data_mem);
    net.set_input_data("indices", idx_mem);
    net.set_input_data("updates", upd_mem);
    const auto outputs = net.execute();

    EXPECT_NE(net.get_implementation_info("scatter").find("row_reduce"), std::string::npos) << net.get_implementation_info("scatter");

    std::vector<T_VAL> expected(data_vals.size());
    ov::reference::scatter_elem_update<T_VAL, int32_t>(data_vals.data(),
                                                       idx_vals.data(),
                                                       upd_vals.data(),
                                                       axis,
                                                       expected.data(),
                                                       data_shape,
                                                       upd_shape,
                                                       mode,
                                                       use_init_val);

    cldnn::mem_lock<T_VAL, mem_lock_type::read> out_ptr(outputs.at("scatter").get_memory(), get_test_stream());
    const std::vector<T_VAL> actual(out_ptr.begin(), out_ptr.end());
    if constexpr (std::is_same_v<T_VAL, float>) {
        EXPECT_THAT(actual, ::testing::Pointwise(::testing::FloatNear(1e-4F), expected));
    } else if constexpr (std::is_same_v<T_VAL, ov::float16>) {
        for (size_t i = 0; i < actual.size(); ++i) {
            EXPECT_NEAR(static_cast<float>(actual[i]), static_cast<float>(expected[i]), 1e-2F) << "i=" << i;
        }
    } else {
        EXPECT_THAT(actual, ::testing::ContainerEq(expected));
    }
}

void run_row_reduce_general_for_dtype(data_types dtype,
                                      const ov::Shape& data_shape,
                                      const ov::Shape& upd_shape,
                                      format::type fmt,
                                      int64_t axis,
                                      const std::vector<int32_t>& axis_indices,
                                      ScatterElementsUpdateOp::Reduction mode,
                                      bool use_init_val) {
    switch (dtype) {
    case data_types::f16:
        run_row_reduce_general<ov::float16>(data_shape, upd_shape, fmt, axis, axis_indices, mode, use_init_val);
        break;
    case data_types::f32:
        run_row_reduce_general<float>(data_shape, upd_shape, fmt, axis, axis_indices, mode, use_init_val);
        break;
    case data_types::i32:
        run_row_reduce_general<int32_t>(data_shape, upd_shape, fmt, axis, axis_indices, mode, use_init_val);
        break;
    default:
        FAIL() << "Unexpected dtype";
    }
}

using RowReduceDTypeParam = std::tuple<data_types, ScatterElementsUpdateOp::Reduction, bool>;

class scatter_elements_update_row_reduce_dtypes_test : public testing::TestWithParam<RowReduceDTypeParam> {
public:
    static std::string get_test_case_name(const testing::TestParamInfo<RowReduceDTypeParam>& info) {
        const auto [dtype, mode, use_init_val] = info.param;
        return ov::element::Type(dtype).get_type_name() + "_" + reduction_mode_name(mode) + (use_init_val ? "_init" : "_no_init");
    }
};

TEST_P(scatter_elements_update_row_reduce_dtypes_test, all_supported_types) {
    const auto [dtype, mode, use_init_val] = GetParam();
    const ov::Shape data_shape{8, 16};
    const ov::Shape upd_shape{10, 16};
    const std::vector<int32_t> idx{0, 0, 3, -1, 5, 5, 5, 2, -8, 7};
    run_row_reduce_general_for_dtype(dtype, data_shape, upd_shape, format::bfyx, 0, idx, mode, use_init_val);
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         scatter_elements_update_row_reduce_dtypes_test,
                         ::testing::Values(RowReduceDTypeParam{data_types::f32, ScatterElementsUpdateOp::Reduction::SUM, true},
                                           RowReduceDTypeParam{data_types::f32, ScatterElementsUpdateOp::Reduction::MEAN, false},
                                           RowReduceDTypeParam{data_types::f32, ScatterElementsUpdateOp::Reduction::MIN, true},
                                           RowReduceDTypeParam{data_types::f32, ScatterElementsUpdateOp::Reduction::MAX, false},
                                           RowReduceDTypeParam{data_types::f32, ScatterElementsUpdateOp::Reduction::PROD, true},
                                           RowReduceDTypeParam{data_types::i32, ScatterElementsUpdateOp::Reduction::SUM, false},
                                           RowReduceDTypeParam{data_types::i32, ScatterElementsUpdateOp::Reduction::MEAN, true},
                                           RowReduceDTypeParam{data_types::i32, ScatterElementsUpdateOp::Reduction::MIN, false},
                                           RowReduceDTypeParam{data_types::i32, ScatterElementsUpdateOp::Reduction::MAX, true},
                                           RowReduceDTypeParam{data_types::i32, ScatterElementsUpdateOp::Reduction::PROD, false}),
                         scatter_elements_update_row_reduce_dtypes_test::get_test_case_name);

struct RowReduceLayoutAxisConfig {
    std::string name;
    format::type fmt;
    ov::Shape data_shape;
    ov::Shape upd_shape;
    int64_t axis;
    std::vector<int32_t> idx;
    data_types dtype;
    ScatterElementsUpdateOp::Reduction mode;
    bool use_init_val;
};

class scatter_elements_update_row_reduce_layout_axis_test : public testing::TestWithParam<RowReduceLayoutAxisConfig> {
public:
    static std::string get_test_case_name(const testing::TestParamInfo<RowReduceLayoutAxisConfig>& info) {
        const auto& cfg = info.param;
        return cfg.name + "_" + ov::element::Type(cfg.dtype).get_type_name() + "_" + reduction_mode_name(cfg.mode) + (cfg.use_init_val ? "_init" : "_no_init");
    }
};

TEST_P(scatter_elements_update_row_reduce_layout_axis_test, plain_layouts_and_axes) {
    const auto& cfg = GetParam();
    run_row_reduce_general_for_dtype(cfg.dtype, cfg.data_shape, cfg.upd_shape, cfg.fmt, cfg.axis, cfg.idx, cfg.mode, cfg.use_init_val);
}

INSTANTIATE_TEST_SUITE_P(
    smoke,
    scatter_elements_update_row_reduce_layout_axis_test,
    ::testing::ValuesIn(std::vector<RowReduceLayoutAxisConfig>{
        {"bfyx_axis0", format::bfyx, {4, 5, 3, 2}, {5, 5, 3, 2}, 0, {0, 2, -1, 2, 0}, data_types::f32, ScatterElementsUpdateOp::Reduction::SUM, true},
        {"bfyx_axis1", format::bfyx, {4, 5, 3, 2}, {4, 6, 3, 2}, 1, {0, 3, -1, 3, 1, 0}, data_types::i32, ScatterElementsUpdateOp::Reduction::MEAN, false},
        {"bfyx_axis2", format::bfyx, {4, 5, 4, 2}, {4, 5, 5, 2}, 2, {0, 2, 2, -1, 1}, data_types::f16, ScatterElementsUpdateOp::Reduction::MIN, true},
        {"bfyx_axis3", format::bfyx, {4, 5, 3, 4}, {4, 5, 3, 5}, 3, {3, 0, -4, 2, 2}, data_types::f32, ScatterElementsUpdateOp::Reduction::MAX, false},
        {"bfzyx_axis0", format::bfzyx, {4, 3, 3, 2, 2}, {5, 3, 3, 2, 2}, 0, {0, 2, -1, 2, 1}, data_types::i32, ScatterElementsUpdateOp::Reduction::PROD, true},
        {"bfzyx_axis2", format::bfzyx, {3, 4, 4, 2, 2}, {3, 4, 5, 2, 2}, 2, {1, 1, 3, -1, 0}, data_types::f16, ScatterElementsUpdateOp::Reduction::SUM, false},
        {"bfzyx_axis4", format::bfzyx, {3, 4, 2, 2, 4}, {3, 4, 2, 2, 5}, 4, {0, -1, 2, 2, 1}, data_types::f32, ScatterElementsUpdateOp::Reduction::MEAN, true},
        {"bfwzyx_axis1",
         format::bfwzyx,
         {2, 4, 2, 2, 2, 2},
         {2, 5, 2, 2, 2, 2},
         1,
         {0, 2, 2, -1, 3},
         data_types::i32,
         ScatterElementsUpdateOp::Reduction::MIN,
         false},
        {"bfwzyx_axis2",
         format::bfwzyx,
         {2, 3, 4, 2, 2, 2},
         {2, 3, 5, 2, 2, 2},
         2,
         {3, 1, 1, -2, 0},
         data_types::f16,
         ScatterElementsUpdateOp::Reduction::MAX,
         true},
        {"bfwzyx_axis5",
         format::bfwzyx,
         {2, 3, 2, 2, 2, 4},
         {2, 3, 2, 2, 2, 5},
         5,
         {0, 1, -1, 1, 2},
         data_types::f32,
         ScatterElementsUpdateOp::Reduction::PROD,
         false},
    }),
    scatter_elements_update_row_reduce_layout_axis_test::get_test_case_name);

TEST(scatter_elements_update_row_reduce, fused_eltwise_non_batch_4d) {
    auto& engine = get_test_engine();
    const ov::Shape data_shape{4, 6, 2, 2};
    const ov::Shape upd_shape{4, 5, 2, 2};
    const layout data_layout{ov::PartialShape(data_shape), data_types::f16, format::bfyx};
    const layout idx_layout{ov::PartialShape(upd_shape), data_types::i32, format::bfyx};
    const layout upd_layout{ov::PartialShape(upd_shape), data_types::f16, format::bfyx};

    auto data_mem = engine.allocate_memory(data_layout);
    auto idx_mem = engine.allocate_memory(idx_layout);
    auto upd_mem = engine.allocate_memory(upd_layout);
    auto bias_mem = engine.allocate_memory({data_types::f16, format::bfyx, tensor{1, 6, 1, 1}});

    std::vector<ov::float16> data_vals(ov::shape_size(data_shape));
    for (size_t i = 0; i < data_vals.size(); ++i) {
        data_vals[i] = static_cast<ov::float16>(static_cast<int>(i % 5) - 2);
    }
    std::vector<ov::float16> upd_vals(ov::shape_size(upd_shape));
    for (size_t i = 0; i < upd_vals.size(); ++i) {
        upd_vals[i] = static_cast<ov::float16>(static_cast<int>((i + 1) % 3) - 1);
    }
    set_values(data_mem, data_vals);
    set_values(upd_mem, upd_vals);
    set_values(idx_mem, make_uniform_indices(upd_shape, 1, {0, 3, 5, 1, 2}));
    set_values(bias_mem, std::vector<ov::float16>{ov::float16(1), ov::float16(-2), ov::float16(3), ov::float16(-1), ov::float16(2), ov::float16(4)});

    const auto run = [&](bool hint, bool optimize) {
        topology topo;
        topo.add(input_layout("data", data_layout));
        topo.add(input_layout("indices", idx_layout));
        topo.add(input_layout("updates", upd_layout));
        topo.add(scatter_elements_update("scatter",
                                         input_info("data"),
                                         input_info("indices"),
                                         input_info("updates"),
                                         1,
                                         ScatterElementsUpdateOp::Reduction::SUM,
                                         true,
                                         hint));
        topo.add(data("bias", bias_mem));
        topo.add(eltwise("post_op", {input_info("scatter"), input_info("bias")}, eltwise_mode::sum));
        topo.add(activation("tail", input_info("post_op"), activation_func::abs));

        auto cfg = get_test_default_config(engine);
        cfg.set_property(ov::intel_gpu::optimize_data(optimize));
        network net(engine, topo, cfg);
        net.set_input_data("data", data_mem);
        net.set_input_data("indices", idx_mem);
        net.set_input_data("updates", upd_mem);
        const auto outputs = net.execute();

        const auto executed_ids = net.get_executed_primitive_ids();
        const bool is_fused = std::find(executed_ids.begin(), executed_ids.end(), "post_op") == executed_ids.end();
        cldnn::mem_lock<uint16_t, mem_lock_type::read> out_ptr(outputs.at("tail").get_memory(), get_test_stream());
        return std::make_tuple(std::vector<uint16_t>(out_ptr.begin(), out_ptr.end()), net.get_implementation_info("scatter"), is_fused);
    };

    const auto [ref_out, ref_impl, ref_fused] = run(false, false);
    const auto [opt_out, opt_impl, opt_fused] = run(true, true);
    EXPECT_FALSE(ref_fused);
    EXPECT_TRUE(opt_fused);
    EXPECT_EQ(ref_impl.find("row_reduce"), std::string::npos) << ref_impl;
    EXPECT_NE(opt_impl.find("row_reduce"), std::string::npos) << opt_impl;
    EXPECT_THAT(opt_out, ::testing::ContainerEq(ref_out));
}

class scatter_elements_update_row_reduce_partial_dims_test : public testing::TestWithParam<RowReduceDTypeParam> {
public:
    static std::string get_test_case_name(const testing::TestParamInfo<RowReduceDTypeParam>& info) {
        const auto [dtype, mode, use_init_val] = info.param;
        return ov::element::Type(dtype).get_type_name() + "_" + reduction_mode_name(mode) + (use_init_val ? "_init" : "_no_init");
    }
};

TEST_P(scatter_elements_update_row_reduce_partial_dims_test, partial_non_scatter_dims) {
    const auto [dtype, mode, use_init_val] = GetParam();
    const ov::Shape data_shape{8, 16};
    const ov::Shape upd_shape{5, 8};
    const std::vector<int32_t> idx{0, 3, -1, 3, 1};
    run_row_reduce_general_for_dtype(dtype, data_shape, upd_shape, format::bfyx, 0, idx, mode, use_init_val);
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         scatter_elements_update_row_reduce_partial_dims_test,
                         ::testing::Values(RowReduceDTypeParam{data_types::f32, ScatterElementsUpdateOp::Reduction::SUM, true},
                                           RowReduceDTypeParam{data_types::f16, ScatterElementsUpdateOp::Reduction::MIN, false},
                                           RowReduceDTypeParam{data_types::i32, ScatterElementsUpdateOp::Reduction::PROD, true}),
                         scatter_elements_update_row_reduce_partial_dims_test::get_test_case_name);

template <typename T_VAL>
void run_row_reduce_dynamic_sequence(ScatterElementsUpdateOp::Reduction mode, bool use_init_val) {
    auto& engine = get_test_engine();
    const auto dt = ov::element::from<T_VAL>();

    topology topo;
    topo.add(input_layout("data", {ov::PartialShape{-1, -1}, dt, format::bfyx}));
    topo.add(input_layout("indices", {ov::PartialShape{-1, -1}, data_types::i32, format::bfyx}));
    topo.add(input_layout("updates", {ov::PartialShape{-1, -1}, dt, format::bfyx}));
    topo.add(scatter_elements_update("scatter", input_info("data"), input_info("indices"), input_info("updates"), 0, mode, use_init_val, true));

    network net(engine, topo, get_test_default_config(engine));

    struct DynamicStep {
        ov::Shape data_shape;
        ov::Shape upd_shape;
        std::vector<int32_t> axis_indices;
    };
    const std::vector<DynamicStep> steps = {
        {{8, 16}, {5, 16}, {0, 3, -1, 5, 2}},
        {{12, 300}, {10, 300}, {0, 0, 3, -1, 5, 5, 5, 2, -12, 7}},
        {{6, 16}, {0, 16}, {}},
        {{8, 16}, {5, 10}, {0, 2, 2, -1, 4}},
        {{0, 16}, {0, 16}, {}},
        {{4, 8}, {3, 8}, {0, 3, 1}},
    };

    for (const auto& step : steps) {
        const layout data_layout{ov::PartialShape(step.data_shape), dt, format::bfyx};
        const layout idx_layout{ov::PartialShape(step.upd_shape), data_types::i32, format::bfyx};
        const layout upd_layout{ov::PartialShape(step.upd_shape), dt, format::bfyx};

        auto data_mem = engine.allocate_memory(data_layout);
        auto idx_mem = engine.allocate_memory(idx_layout);
        auto upd_mem = engine.allocate_memory(upd_layout);

        std::vector<T_VAL> data_vals(ov::shape_size(step.data_shape));
        for (size_t i = 0; i < data_vals.size(); ++i) {
            data_vals[i] = static_cast<T_VAL>(static_cast<int>(i % 7) - 3);
        }
        std::vector<T_VAL> upd_vals(ov::shape_size(step.upd_shape));
        for (size_t i = 0; i < upd_vals.size(); ++i) {
            upd_vals[i] = static_cast<T_VAL>(static_cast<int>((i + 1) % 5) - 2);
        }
        const auto idx_vals = step.axis_indices.empty() ? std::vector<int32_t>{} : make_uniform_indices(step.upd_shape, 0, step.axis_indices);

        if (!data_vals.empty()) {
            set_values(data_mem, data_vals);
        }
        if (!idx_vals.empty()) {
            set_values(idx_mem, idx_vals);
        }
        if (!upd_vals.empty()) {
            set_values(upd_mem, upd_vals);
        }

        net.set_input_data("data", data_mem);
        net.set_input_data("indices", idx_mem);
        net.set_input_data("updates", upd_mem);
        const auto outputs = net.execute();

        EXPECT_NE(net.get_implementation_info("scatter").find("row_reduce"), std::string::npos) << net.get_implementation_info("scatter");

        const auto& out_entry = outputs.at("scatter");
        ASSERT_EQ(out_entry.get_layout().get_shape(), step.data_shape);
        if (data_vals.empty()) {
            continue;
        }
        const auto out_mem = out_entry.get_memory();

        std::vector<T_VAL> expected(data_vals.size());
        if (upd_vals.empty()) {
            expected = data_vals;
        } else {
            ov::reference::scatter_elem_update<T_VAL, int32_t>(data_vals.data(),
                                                               idx_vals.data(),
                                                               upd_vals.data(),
                                                               0,
                                                               expected.data(),
                                                               step.data_shape,
                                                               step.upd_shape,
                                                               mode,
                                                               use_init_val);
        }

        cldnn::mem_lock<T_VAL, mem_lock_type::read> out_ptr(out_mem, get_test_stream());
        const std::vector<T_VAL> actual(out_ptr.begin(), out_ptr.end());
        if constexpr (std::is_same_v<T_VAL, float>) {
            EXPECT_THAT(actual, ::testing::Pointwise(::testing::FloatNear(1e-4F), expected));
        } else if constexpr (std::is_same_v<T_VAL, ov::float16>) {
            for (size_t i = 0; i < actual.size(); ++i) {
                EXPECT_NEAR(static_cast<float>(actual[i]), static_cast<float>(expected[i]), 1e-2F) << "i=" << i;
            }
        } else {
            EXPECT_THAT(actual, ::testing::ContainerEq(expected));
        }
    }
}

class scatter_elements_update_row_reduce_dynamic_test : public testing::TestWithParam<RowReduceDTypeParam> {
public:
    static std::string get_test_case_name(const testing::TestParamInfo<RowReduceDTypeParam>& info) {
        const auto [dtype, mode, use_init_val] = info.param;
        return ov::element::Type(dtype).get_type_name() + "_" + reduction_mode_name(mode) + (use_init_val ? "_init" : "_no_init");
    }
};

TEST_P(scatter_elements_update_row_reduce_dynamic_test, multiple_runtime_shapes) {
    const auto [dtype, mode, use_init_val] = GetParam();
    switch (dtype) {
    case data_types::f16:
        run_row_reduce_dynamic_sequence<ov::float16>(mode, use_init_val);
        break;
    case data_types::f32:
        run_row_reduce_dynamic_sequence<float>(mode, use_init_val);
        break;
    case data_types::i32:
        run_row_reduce_dynamic_sequence<int32_t>(mode, use_init_val);
        break;
    default:
        FAIL() << "Unexpected dtype";
    }
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         scatter_elements_update_row_reduce_dynamic_test,
                         ::testing::Values(RowReduceDTypeParam{data_types::f16, ScatterElementsUpdateOp::Reduction::SUM, true},
                                           RowReduceDTypeParam{data_types::f32, ScatterElementsUpdateOp::Reduction::MEAN, false},
                                           RowReduceDTypeParam{data_types::i32, ScatterElementsUpdateOp::Reduction::MIN, true},
                                           RowReduceDTypeParam{data_types::f16, ScatterElementsUpdateOp::Reduction::MAX, false},
                                           RowReduceDTypeParam{data_types::f32, ScatterElementsUpdateOp::Reduction::PROD, true}),
                         scatter_elements_update_row_reduce_dynamic_test::get_test_case_name);

class scatter_elements_update_row_reduce_dynamic_chunked_test : public testing::TestWithParam<RowReduceModeInitParam> {};

TEST_P(scatter_elements_update_row_reduce_dynamic_chunked_test, src_rows_above_local_cap) {
    // Exercises the chunked local-memory overflow path (runtime src_rows > RowReduceMaxSrcRows = 8192).
    const auto [mode, use_init_val] = GetParam();
    auto& engine = get_test_engine();

    constexpr size_t rows = 8;
    constexpr size_t cols = 16;
    constexpr size_t src_rows = 9000;
    const ov::Shape data_shape{rows, cols};
    const ov::Shape upd_shape{src_rows, cols};

    topology topo;
    topo.add(input_layout("data", {ov::PartialShape{-1, -1}, data_types::f32, format::bfyx}));
    topo.add(input_layout("indices", {ov::PartialShape{-1, -1}, data_types::i32, format::bfyx}));
    topo.add(input_layout("updates", {ov::PartialShape{-1, -1}, data_types::f32, format::bfyx}));
    topo.add(scatter_elements_update("scatter", input_info("data"), input_info("indices"), input_info("updates"), 0, mode, use_init_val, true));

    network net(engine, topo, get_test_default_config(engine));

    auto data_mem = engine.allocate_memory({ov::PartialShape(data_shape), data_types::f32, format::bfyx});
    auto idx_mem = engine.allocate_memory({ov::PartialShape(upd_shape), data_types::i32, format::bfyx});
    auto upd_mem = engine.allocate_memory({ov::PartialShape(upd_shape), data_types::f32, format::bfyx});

    std::vector<float> data_vals(rows * cols);
    for (size_t i = 0; i < data_vals.size(); ++i) {
        data_vals[i] = static_cast<float>(static_cast<int>(i % 7) - 3);
    }

    // Most rows scatter 1.0f into row 5 (safe for PROD), while boundary rows across chunks 0 and 1
    // scatter into rows 0, 3, and 7 (via negative index); rows 1, 2, 4, 6 remain unwritten.
    std::vector<int32_t> axis_indices(src_rows, 5);
    std::vector<float> upd_vals(src_rows * cols, 1.0F);
    const std::vector<std::pair<size_t, int32_t>> special_rows = {
        {0, 0},
        {4095, 3},
        {8191, -1},
        {8192, 0},
        {8999, 3},
    };
    for (const auto& [r, target] : special_rows) {
        axis_indices[r] = target;
        for (size_t c = 0; c < cols; ++c) {
            upd_vals[r * cols + c] = static_cast<float>(static_cast<int>((r + c) % 5) - 2);
        }
    }
    const auto idx_vals = make_uniform_indices(upd_shape, 0, axis_indices);

    set_values(data_mem, data_vals);
    set_values(idx_mem, idx_vals);
    set_values(upd_mem, upd_vals);

    net.set_input_data("data", data_mem);
    net.set_input_data("indices", idx_mem);
    net.set_input_data("updates", upd_mem);
    const auto outputs = net.execute();

    EXPECT_NE(net.get_implementation_info("scatter").find("row_reduce"), std::string::npos) << net.get_implementation_info("scatter");

    std::vector<float> expected(data_vals.size());
    ov::reference::scatter_elem_update<float, int32_t>(data_vals.data(),
                                                       idx_vals.data(),
                                                       upd_vals.data(),
                                                       0,
                                                       expected.data(),
                                                       data_shape,
                                                       upd_shape,
                                                       mode,
                                                       use_init_val);

    cldnn::mem_lock<float, mem_lock_type::read> out_ptr(outputs.at("scatter").get_memory(), get_test_stream());
    const std::vector<float> actual(out_ptr.begin(), out_ptr.end());
    EXPECT_THAT(actual, ::testing::Pointwise(::testing::FloatNear(1e-3F), expected));
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         scatter_elements_update_row_reduce_dynamic_chunked_test,
                         ::testing::Values(RowReduceModeInitParam{ScatterElementsUpdateOp::Reduction::SUM, true},
                                           RowReduceModeInitParam{ScatterElementsUpdateOp::Reduction::MEAN, false},
                                           RowReduceModeInitParam{ScatterElementsUpdateOp::Reduction::MIN, true},
                                           RowReduceModeInitParam{ScatterElementsUpdateOp::Reduction::MAX, false},
                                           RowReduceModeInitParam{ScatterElementsUpdateOp::Reduction::PROD, true}),
                         mode_init_param_name);

TEST(scatter_elements_update_row_reduce, dynamic_non_batch_4d_fused) {
    auto& engine = get_test_engine();

    topology topo;
    topo.add(input_layout("data", {ov::PartialShape{-1, -1, -1, -1}, data_types::f16, format::bfyx}));
    topo.add(input_layout("indices", {ov::PartialShape{-1, -1, -1, -1}, data_types::i32, format::bfyx}));
    topo.add(input_layout("updates", {ov::PartialShape{-1, -1, -1, -1}, data_types::f16, format::bfyx}));
    topo.add(scatter_elements_update("scatter",
                                     input_info("data"),
                                     input_info("indices"),
                                     input_info("updates"),
                                     1,
                                     ScatterElementsUpdateOp::Reduction::SUM,
                                     true,
                                     true));
    topo.add(activation("post_op", input_info("scatter"), activation_func::relu));
    topo.add(activation("tail", input_info("post_op"), activation_func::abs));

    auto cfg = get_test_default_config(engine);
    cfg.set_property(ov::intel_gpu::optimize_data(true));
    network net(engine, topo, cfg);

    const std::vector<std::tuple<ov::Shape, ov::Shape, std::vector<int32_t>>> cases = {
        {{2, 6, 3, 2}, {2, 5, 3, 2}, {0, 3, -1, 3, 1}},
        {{3, 8, 2, 4}, {3, 4, 2, 4}, {7, 0, 2, -2}},
    };

    for (const auto& [data_shape, upd_shape, axis_idx] : cases) {
        auto data_mem = engine.allocate_memory({ov::PartialShape(data_shape), data_types::f16, format::bfyx});
        auto idx_mem = engine.allocate_memory({ov::PartialShape(upd_shape), data_types::i32, format::bfyx});
        auto upd_mem = engine.allocate_memory({ov::PartialShape(upd_shape), data_types::f16, format::bfyx});

        std::vector<ov::float16> data_vals(ov::shape_size(data_shape));
        for (size_t i = 0; i < data_vals.size(); ++i) {
            data_vals[i] = static_cast<ov::float16>(static_cast<int>(i % 7) - 3);
        }
        std::vector<ov::float16> upd_vals(ov::shape_size(upd_shape));
        for (size_t i = 0; i < upd_vals.size(); ++i) {
            upd_vals[i] = static_cast<ov::float16>(static_cast<int>((i + 1) % 5) - 2);
        }
        const auto idx_vals = make_uniform_indices(upd_shape, 1, axis_idx);

        set_values(data_mem, data_vals);
        set_values(idx_mem, idx_vals);
        set_values(upd_mem, upd_vals);

        net.set_input_data("data", data_mem);
        net.set_input_data("indices", idx_mem);
        net.set_input_data("updates", upd_mem);
        const auto outputs = net.execute();

        const auto executed_ids = net.get_executed_primitive_ids();
        EXPECT_EQ(std::find(executed_ids.begin(), executed_ids.end(), "post_op"), executed_ids.end());
        EXPECT_NE(net.get_implementation_info("scatter").find("row_reduce"), std::string::npos) << net.get_implementation_info("scatter");

        std::vector<ov::float16> expected(data_vals.size());
        ov::reference::scatter_elem_update<ov::float16, int32_t>(data_vals.data(),
                                                                 idx_vals.data(),
                                                                 upd_vals.data(),
                                                                 1,
                                                                 expected.data(),
                                                                 data_shape,
                                                                 upd_shape,
                                                                 ScatterElementsUpdateOp::Reduction::SUM,
                                                                 true);
        cldnn::mem_lock<ov::float16, mem_lock_type::read> out_ptr(outputs.at("tail").get_memory(), get_test_stream());
        ASSERT_EQ(out_ptr.size(), expected.size());
        for (size_t i = 0; i < expected.size(); ++i) {
            const float exp_relu = std::max(0.0F, static_cast<float>(expected[i]));
            EXPECT_NEAR(static_cast<float>(out_ptr[i]), exp_relu, 1e-2F) << "i=" << i;
        }
    }
}

TEST(scatter_elements_update_row_reduce, deterministic_non_associative_f32) {
    // Ordered work-group prefix scan guarantees strictly ascending source-row accumulation order,
    // so non-associative float reductions are deterministic across different lanes, scan blocks,
    // and chunk boundaries on repeated runs.
    auto& engine = get_test_engine();
    constexpr size_t rows = 4;
    constexpr size_t cols = 16;

    for (const size_t src_rows : {size_t{300}, size_t{8500}}) {
        const ov::Shape data_shape{rows, cols};
        const ov::Shape upd_shape{src_rows, cols};

        auto data_mem = engine.allocate_memory({ov::PartialShape(data_shape), data_types::f32, format::bfyx});
        auto idx_mem = engine.allocate_memory({ov::PartialShape(upd_shape), data_types::i32, format::bfyx});
        auto upd_mem = engine.allocate_memory({ov::PartialShape(upd_shape), data_types::f32, format::bfyx});

        std::vector<float> data_vals(rows * cols, 0.0F);
        std::vector<int32_t> axis_indices(src_rows, 2);
        std::vector<float> upd_vals(src_rows * cols, 0.0F);

        // With cols = 16 (lws = 16), use distinct r % 16 lanes across both same-block and cross-block/chunk positions:
        // Row 0: ((1e8 + (-1e8)) + 1.0) == 1.0f in ascending r order.
        // Row 1: ((1e8 + 1.0) + (-1e8)) == 0.0f in ascending r order.
        // Row 3: same-block cross-lane ((1e8 + (-1e8)) + 1.0) == 1.0f at r = 1, 7, 14 (lanes 1, 7, 14).
        const size_t last_r0 = (src_rows > 8192) ? 8201 : 265;  // lane 9 (cross-chunk when src_rows == 8500)
        const size_t last_r1 = (src_rows > 8192) ? 8202 : 266;  // lane 10
        axis_indices[3] = 0;                                    // lane 3
        axis_indices[21] = 0;                                   // lane 5
        axis_indices[last_r0] = 0;                              // lane 9
        axis_indices[4] = 1;                                    // lane 4
        axis_indices[22] = 1;                                   // lane 6
        axis_indices[last_r1] = 1;                              // lane 10
        axis_indices[1] = 3;                                    // lane 1 (same block)
        axis_indices[7] = 3;                                    // lane 7 (same block)
        axis_indices[14] = 3;                                   // lane 14 (same block)
        for (size_t c = 0; c < cols; ++c) {
            upd_vals[3 * cols + c] = 1e8F;
            upd_vals[21 * cols + c] = -1e8F;
            upd_vals[last_r0 * cols + c] = 1.0F;
            upd_vals[4 * cols + c] = 1e8F;
            upd_vals[22 * cols + c] = 1.0F;
            upd_vals[last_r1 * cols + c] = -1e8F;
            upd_vals[1 * cols + c] = 1e8F;
            upd_vals[7 * cols + c] = -1e8F;
            upd_vals[14 * cols + c] = 1.0F;
        }

        set_values(data_mem, data_vals);
        set_values(idx_mem, make_uniform_indices(upd_shape, 0, axis_indices));
        set_values(upd_mem, upd_vals);

        topology topo;
        topo.add(input_layout("data", data_mem->get_layout()));
        topo.add(input_layout("indices", idx_mem->get_layout()));
        topo.add(input_layout("updates", upd_mem->get_layout()));
        topo.add(scatter_elements_update("scatter",
                                         input_info("data"),
                                         input_info("indices"),
                                         input_info("updates"),
                                         0,
                                         ScatterElementsUpdateOp::Reduction::SUM,
                                         true,
                                         true));

        network net(engine, topo, get_test_default_config(engine));
        net.set_input_data("data", data_mem);
        net.set_input_data("indices", idx_mem);
        net.set_input_data("updates", upd_mem);

        for (int iter = 0; iter < 5; ++iter) {
            const auto outputs = net.execute();
            EXPECT_NE(net.get_implementation_info("scatter").find("row_reduce"), std::string::npos);
            cldnn::mem_lock<float, mem_lock_type::read> out_ptr(outputs.at("scatter").get_memory(), get_test_stream());
            for (size_t c = 0; c < cols; ++c) {
                EXPECT_EQ(out_ptr[0 * cols + c], 1.0F);
                EXPECT_EQ(out_ptr[1 * cols + c], 0.0F);
                EXPECT_EQ(out_ptr[2 * cols + c], 0.0F);
                EXPECT_EQ(out_ptr[3 * cols + c], 1.0F);
            }
        }
    }
}

class scatter_elements_update_row_reduce_non_integral_prod_test : public testing::TestWithParam<bool> {
public:
    static std::string get_test_case_name(const testing::TestParamInfo<bool>& info) {
        return info.param ? "init" : "no_init";
    }
};

TEST_P(scatter_elements_update_row_reduce_non_integral_prod_test, matches_ov_reference) {
    const bool use_init_val = GetParam();
    const std::vector<ov::float16> values = {
        ov::float16(0.3F),
        ov::float16(-1.7F),
        ov::float16(0.6F),
        ov::float16(1.3F),
        ov::float16(-0.9F),
        ov::float16(2.1F),
        ov::float16(-0.4F),
    };
    RowReduceCaseConfig cfg;
    cfg.rows = 8;
    cfg.cols = 16;
    cfg.idx = {0, 0, 3, -1, 5, 5, 5, 2, -8, 7};
    cfg.mode = ScatterElementsUpdateOp::Reduction::PROD;
    cfg.use_init_val = use_init_val;
    cfg.expect_row_reduce = true;
    cfg.ref_is_oracle = false;
    cfg.explicit_data.resize(cfg.rows * cfg.cols);
    for (size_t i = 0; i < cfg.explicit_data.size(); ++i) {
        cfg.explicit_data[i] = values[i % values.size()];
    }
    cfg.explicit_updates.resize(cfg.idx.size() * cfg.cols);
    for (size_t i = 0; i < cfg.explicit_updates.size(); ++i) {
        cfg.explicit_updates[i] = values[(i + 3) % values.size()];
    }
    run_row_reduce_case(cfg);
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         scatter_elements_update_row_reduce_non_integral_prod_test,
                         ::testing::Bool(),
                         scatter_elements_update_row_reduce_non_integral_prod_test::get_test_case_name);

class scatter_elements_update_row_reduce_large_fp16_sum_mean_test : public testing::TestWithParam<RowReduceModeInitParam> {};

TEST_P(scatter_elements_update_row_reduce_large_fp16_sum_mean_test, written_large_and_non_integral) {
    const auto params = GetParam();
    const auto mode = std::get<0>(params);
    const auto use_init_val = std::get<1>(params);
    auto& engine = get_test_engine();
    constexpr size_t rows = 4;
    constexpr size_t cols = 8;
    constexpr size_t src_rows = 4;
    const ov::Shape data_shape{rows, cols};
    const ov::Shape upd_shape{src_rows, cols};

    // Includes written-row values with |v| >= 32768 (which fixed-point would clamp) and non-integrals.
    std::vector<ov::float16> data_vals(rows * cols);
    std::vector<ov::float16> upd_vals(src_rows * cols);
    for (size_t c = 0; c < cols; ++c) {
        data_vals[0 * cols + c] = ov::float16(40000.0F);
        data_vals[1 * cols + c] = ov::float16(-50000.0F);
        data_vals[2 * cols + c] = ov::float16(0.1F);
        data_vals[3 * cols + c] = ov::float16(65504.0F);

        upd_vals[0 * cols + c] = ov::float16(10000.0F);
        upd_vals[1 * cols + c] = ov::float16(5000.0F);
        upd_vals[2 * cols + c] = ov::float16(20000.0F);
        upd_vals[3 * cols + c] = ov::float16(-0.3333F);
    }
    const std::vector<int32_t> axis_idx{0, 0, 1, 2};
    const auto idx_vals = make_uniform_indices(upd_shape, 0, axis_idx);

    auto data_mem = engine.allocate_memory({ov::PartialShape(data_shape), data_types::f16, format::bfyx});
    auto idx_mem = engine.allocate_memory({ov::PartialShape(upd_shape), data_types::i32, format::bfyx});
    auto upd_mem = engine.allocate_memory({ov::PartialShape(upd_shape), data_types::f16, format::bfyx});
    set_values(data_mem, data_vals);
    set_values(idx_mem, idx_vals);
    set_values(upd_mem, upd_vals);

    topology topo;
    topo.add(input_layout("data", data_mem->get_layout()));
    topo.add(input_layout("indices", idx_mem->get_layout()));
    topo.add(input_layout("updates", upd_mem->get_layout()));
    topo.add(scatter_elements_update("scatter", input_info("data"), input_info("indices"), input_info("updates"), 0, mode, use_init_val, true));

    network net(engine, topo, get_test_default_config(engine));
    net.set_input_data("data", data_mem);
    net.set_input_data("indices", idx_mem);
    net.set_input_data("updates", upd_mem);
    const auto outputs = net.execute();
    EXPECT_NE(net.get_implementation_info("scatter").find("row_reduce"), std::string::npos);

    cldnn::mem_lock<ov::float16, mem_lock_type::read> out_ptr(outputs.at("scatter").get_memory(), get_test_stream());
    const auto expected_row = [&](float init_v, const std::vector<float>& upds) {
        float acc = use_init_val ? init_v : 0.0F;
        for (const float u : upds) {
            acc += u;
        }
        if (mode == ScatterElementsUpdateOp::Reduction::MEAN) {
            acc /= static_cast<float>(upds.size() + (use_init_val ? 1U : 0U));
        }
        return static_cast<float>(ov::float16(acc));
    };
    const float exp0 = expected_row(static_cast<float>(ov::float16(40000.0F)), {10000.0F, 5000.0F});
    const float exp1 = expected_row(static_cast<float>(ov::float16(-50000.0F)), {20000.0F});
    const float exp2 = expected_row(static_cast<float>(ov::float16(0.1F)), {static_cast<float>(ov::float16(-0.3333F))});
    const float exp3 = static_cast<float>(ov::float16(65504.0F));
    for (size_t c = 0; c < cols; ++c) {
        EXPECT_NEAR(static_cast<float>(out_ptr[0 * cols + c]), exp0, std::abs(exp0) * 1e-3F + 1e-3F);
        EXPECT_NEAR(static_cast<float>(out_ptr[1 * cols + c]), exp1, std::abs(exp1) * 1e-3F + 1e-3F);
        EXPECT_NEAR(static_cast<float>(out_ptr[2 * cols + c]), exp2, std::abs(exp2) * 1e-3F + 1e-3F);
        EXPECT_EQ(out_ptr[3 * cols + c].to_bits(), ov::float16(exp3).to_bits());
    }
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         scatter_elements_update_row_reduce_large_fp16_sum_mean_test,
                         ::testing::Values(RowReduceModeInitParam{ScatterElementsUpdateOp::Reduction::SUM, true},
                                           RowReduceModeInitParam{ScatterElementsUpdateOp::Reduction::MEAN, false}),
                         mode_init_param_name);

using RowReduceNegI32MeanParam = std::tuple<bool, bool>;

class scatter_elements_update_row_reduce_negative_i32_mean_test : public testing::TestWithParam<RowReduceNegI32MeanParam> {
public:
    static std::string get_test_case_name(const testing::TestParamInfo<RowReduceNegI32MeanParam>& info) {
        const auto [use_init_val, hint] = info.param;
        return std::string(hint ? "row_reduce_" : "ref_") + (use_init_val ? "init" : "no_init");
    }
};

TEST_P(scatter_elements_update_row_reduce_negative_i32_mean_test, matches_ov_reference) {
    const auto [use_init_val, hint] = GetParam();
    auto& engine = get_test_engine();
    constexpr size_t rows = 4;
    constexpr size_t cols = 16;
    constexpr size_t src_rows = 5;
    const ov::Shape data_shape{rows, cols};
    const ov::Shape upd_shape{src_rows, cols};

    std::vector<int32_t> data_vals(rows * cols);
    for (size_t i = 0; i < data_vals.size(); ++i) {
        data_vals[i] = -static_cast<int32_t>((i % 7) + 1);
    }
    std::vector<int32_t> upd_vals(src_rows * cols);
    for (size_t i = 0; i < upd_vals.size(); ++i) {
        upd_vals[i] = -static_cast<int32_t>((i % 5) + 1);
    }
    const auto idx_vals = make_uniform_indices(upd_shape, 0, {0, 0, 1, 2, 2});

    auto data_mem = engine.allocate_memory({ov::PartialShape(data_shape), data_types::i32, format::bfyx});
    auto idx_mem = engine.allocate_memory({ov::PartialShape(upd_shape), data_types::i32, format::bfyx});
    auto upd_mem = engine.allocate_memory({ov::PartialShape(upd_shape), data_types::i32, format::bfyx});
    set_values(data_mem, data_vals);
    set_values(idx_mem, idx_vals);
    set_values(upd_mem, upd_vals);

    std::vector<int32_t> expected(rows * cols);
    ov::reference::scatter_elem_update<int32_t, int32_t>(data_vals.data(),
                                                         idx_vals.data(),
                                                         upd_vals.data(),
                                                         0,
                                                         expected.data(),
                                                         data_shape,
                                                         upd_shape,
                                                         ScatterElementsUpdateOp::Reduction::MEAN,
                                                         use_init_val);

    topology topo;
    topo.add(input_layout("data", data_mem->get_layout()));
    topo.add(input_layout("indices", idx_mem->get_layout()));
    topo.add(input_layout("updates", upd_mem->get_layout()));
    topo.add(scatter_elements_update("scatter",
                                     input_info("data"),
                                     input_info("indices"),
                                     input_info("updates"),
                                     0,
                                     ScatterElementsUpdateOp::Reduction::MEAN,
                                     use_init_val,
                                     hint));

    network net(engine, topo, get_test_default_config(engine));
    net.set_input_data("data", data_mem);
    net.set_input_data("indices", idx_mem);
    net.set_input_data("updates", upd_mem);
    const auto outputs = net.execute();

    EXPECT_EQ(net.get_implementation_info("scatter").find("row_reduce") != std::string::npos, hint);
    cldnn::mem_lock<int32_t, mem_lock_type::read> out_ptr(outputs.at("scatter").get_memory(), get_test_stream());
    const std::vector<int32_t> actual(out_ptr.begin(), out_ptr.end());
    EXPECT_THAT(actual, ::testing::ContainerEq(expected));
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         scatter_elements_update_row_reduce_negative_i32_mean_test,
                         ::testing::Combine(::testing::Bool(), ::testing::Bool()),
                         scatter_elements_update_row_reduce_negative_i32_mean_test::get_test_case_name);

enum class RowReduceFallbackKind {
    ReductionNone,
    BlockedLayout,
    NarrowDynamicCols,
    StaticRowsExceedDynamicColsBound,
};

class scatter_elements_update_row_reduce_fallback_test : public testing::TestWithParam<RowReduceFallbackKind> {
public:
    static std::string get_test_case_name(const testing::TestParamInfo<RowReduceFallbackKind>& info) {
        switch (info.param) {
        case RowReduceFallbackKind::ReductionNone:
            return "reduction_none";
        case RowReduceFallbackKind::BlockedLayout:
            return "blocked_layout";
        case RowReduceFallbackKind::NarrowDynamicCols:
            return "narrow_dynamic_cols";
        case RowReduceFallbackKind::StaticRowsExceedDynamicColsBound:
            return "static_rows_exceed_dynamic_cols_bound";
        }
        return "unknown";
    }
};

TEST_P(scatter_elements_update_row_reduce_fallback_test, unsupported_config_falls_back) {
    const auto kind = GetParam();
    auto& engine = get_test_engine();

    const size_t rows = (kind == RowReduceFallbackKind::StaticRowsExceedDynamicColsBound) ? 100 : 8;
    const size_t cols = (kind == RowReduceFallbackKind::NarrowDynamicCols) ? 4 : 16;
    const std::vector<int32_t> row_idx{0, 3, 7, 5, 1};
    const size_t src_rows = row_idx.size();
    const auto mode = (kind == RowReduceFallbackKind::ReductionNone) ? ScatterElementsUpdateOp::Reduction::NONE : ScatterElementsUpdateOp::Reduction::SUM;

    auto data_mem = engine.allocate_memory({data_types::f16, format::bfyx, tensor{static_cast<int>(rows), static_cast<int>(cols), 1, 1}});
    auto idx_mem = engine.allocate_memory({data_types::i32, format::bfyx, tensor{static_cast<int>(src_rows), static_cast<int>(cols), 1, 1}});
    auto upd_mem = engine.allocate_memory({data_types::f16, format::bfyx, tensor{static_cast<int>(src_rows), static_cast<int>(cols), 1, 1}});

    std::vector<ov::float16> data_vals(rows * cols);
    for (size_t i = 0; i < data_vals.size(); ++i) {
        data_vals[i] = static_cast<ov::float16>(static_cast<int>(i % 7) - 3);
    }
    std::vector<ov::float16> upd_vals(src_rows * cols);
    for (size_t i = 0; i < upd_vals.size(); ++i) {
        upd_vals[i] = static_cast<ov::float16>(static_cast<int>((i + 1) % 5) - 2);
    }
    set_values(data_mem, data_vals);
    set_values(upd_mem, upd_vals);
    set_values(idx_mem, make_uniform_indices({src_rows, cols}, 0, row_idx));

    const auto run = [&](bool hint) {
        topology topo;
        if (kind == RowReduceFallbackKind::NarrowDynamicCols) {
            topo.add(input_layout("data", {ov::PartialShape{-1, static_cast<int64_t>(cols)}, data_types::f16, format::bfyx}));
            topo.add(input_layout("indices", {ov::PartialShape{-1, static_cast<int64_t>(cols)}, data_types::i32, format::bfyx}));
            topo.add(input_layout("updates", {ov::PartialShape{-1, static_cast<int64_t>(cols)}, data_types::f16, format::bfyx}));
        } else if (kind == RowReduceFallbackKind::StaticRowsExceedDynamicColsBound) {
            topo.add(input_layout("data", data_mem->get_layout()));
            topo.add(input_layout("indices", {ov::PartialShape{-1, static_cast<int64_t>(cols)}, data_types::i32, format::bfyx}));
            topo.add(input_layout("updates", {ov::PartialShape{-1, static_cast<int64_t>(cols)}, data_types::f16, format::bfyx}));
        } else {
            topo.add(input_layout("data", data_mem->get_layout()));
            topo.add(input_layout("indices", idx_mem->get_layout()));
            topo.add(input_layout("updates", upd_mem->get_layout()));
        }

        std::string out_id = "scatter";
        if (kind == RowReduceFallbackKind::BlockedLayout) {
            topo.add(reorder("data_blk", input_info("data"), format::b_fs_yx_fsv16, data_types::f16));
            topo.add(reorder("idx_blk", input_info("indices"), format::b_fs_yx_fsv16, data_types::i32));
            topo.add(reorder("upd_blk", input_info("updates"), format::b_fs_yx_fsv16, data_types::f16));
            topo.add(scatter_elements_update("scatter", input_info("data_blk"), input_info("idx_blk"), input_info("upd_blk"), 0, mode, true, hint));
            topo.add(reorder("out_plain", input_info("scatter"), format::bfyx, data_types::f16));
            out_id = "out_plain";
        } else {
            topo.add(scatter_elements_update("scatter", input_info("data"), input_info("indices"), input_info("updates"), 0, mode, true, hint));
        }

        network net(engine, topo, get_test_default_config(engine));
        net.set_input_data("data", data_mem);
        net.set_input_data("indices", idx_mem);
        net.set_input_data("updates", upd_mem);
        const auto outputs = net.execute();

        cldnn::mem_lock<uint16_t, mem_lock_type::read> out_ptr(outputs.at(out_id).get_memory(), get_test_stream());
        return std::make_pair(std::vector<uint16_t>(out_ptr.begin(), out_ptr.end()), net.get_implementation_info("scatter"));
    };

    const auto ref_run = run(false);
    const auto hinted_run = run(true);
    EXPECT_EQ(hinted_run.second.find("row_reduce"), std::string::npos) << hinted_run.second;
    EXPECT_THAT(hinted_run.first, ::testing::ContainerEq(ref_run.first));
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         scatter_elements_update_row_reduce_fallback_test,
                         ::testing::Values(RowReduceFallbackKind::ReductionNone,
                                           RowReduceFallbackKind::BlockedLayout,
                                           RowReduceFallbackKind::NarrowDynamicCols,
                                           RowReduceFallbackKind::StaticRowsExceedDynamicColsBound),
                         scatter_elements_update_row_reduce_fallback_test::get_test_case_name);
}  // namespace

// Coverage for the opt_local_sum kernel. Every case below also passes on `_ref`, so the
// fixture asserts which kernel actually ran; get_implementation_info() appends the
// inference precision, hence the prefix match.
static void expect_opt_local_sum_selected(network& net, const primitive_id& id) {
    const auto impl_name = net.get_implementation_info(id);
    ASSERT_EQ(impl_name.rfind("scatter_elements_update_opt_local_sum", 0), 0u)
        << "expected the opt_local_sum kernel to be selected, got: " << impl_name;
}

// f32 is rejected by the staged kernel's Validate(), so it has to land on `_ref`.
static void expect_ref_kernel_selected(network& net, const primitive_id& id) {
    const auto impl_name = net.get_implementation_info(id);
    ASSERT_EQ(impl_name.rfind("scatter_elements_update_ref", 0), 0u)
        << "expected the _ref kernel to be selected for f32, got: " << impl_name;
}

template<typename T>
struct ScatterElementsUpdateOptParams {
    std::string name;
    int64_t axis;
    tensor data_tensor;
    tensor updates_tensor;
    // Fills the zero-initialized indices and updates, and returns the expected output.
    // Accumulated in double so an i32 sum past 2^24 stays exact.
    std::function<std::vector<double>(std::vector<int32_t>&, std::vector<T>&)> build;
    double tolerance;
};

struct PrintToStringOptParamName {
    template<typename T>
    std::string operator()(const testing::TestParamInfo<ScatterElementsUpdateOptParams<T> > &param) const {
        return param.param.name;
    }
};

template<typename T>
struct scatter_elements_update_gpu_opt_test
        : public ::testing::TestWithParam<ScatterElementsUpdateOptParams<T> > {
public:
    void test() {
        const auto& params = this->GetParam();
        const auto data_type = ov::element::from<T>();
        const auto indices_type = ov::element::from<int32_t>();

        auto& engine = get_test_engine();
        const auto data = engine.allocate_memory({data_type, format::bfyx, params.data_tensor});
        const auto indices = engine.allocate_memory({indices_type, format::bfyx, params.updates_tensor});
        const auto updates = engine.allocate_memory({data_type, format::bfyx, params.updates_tensor});

        std::vector<int32_t> indices_values(params.updates_tensor.count(), 0);
        std::vector<T> updates_values(params.updates_tensor.count(), static_cast<T>(0));
        const auto expected = params.build(indices_values, updates_values);
        ASSERT_EQ(expected.size(), params.data_tensor.count());

        set_values(data, std::vector<T>(params.data_tensor.count(), static_cast<T>(0)));
        set_values(indices, indices_values);
        set_values(updates, updates_values);

        topology topology;
        topology.add(input_layout("Data", data->get_layout()));
        topology.add(input_layout("Indices", indices->get_layout()));
        topology.add(input_layout("Updates", updates->get_layout()));
        topology.add(scatter_elements_update("ScatterElementsUpdate",
                                             input_info("Data"),
                                             input_info("Indices"),
                                             input_info("Updates"),
                                             params.axis,
                                             ScatterElementsUpdateOp::Reduction::SUM,
                                             true));

        network network(engine, topology, get_test_default_config(engine));
        network.set_input_data("Data", data);
        network.set_input_data("Indices", indices);
        network.set_input_data("Updates", updates);

        const auto outputs = network.execute();
        expect_opt_local_sum_selected(network, "ScatterElementsUpdate");

        const cldnn::mem_lock<T, mem_lock_type::read> output_ptr(
            outputs.at("ScatterElementsUpdate").get_memory(), get_test_stream());
        ASSERT_EQ(expected.size(), output_ptr.size());
        for (size_t i = 0; i < expected.size(); ++i) {
            ASSERT_NEAR(expected[i], static_cast<double>(output_ptr[i]), params.tolerance) << "at index " << i;
        }
    }
};

using scatter_elements_update_gpu_opt_test_f16 = scatter_elements_update_gpu_opt_test<ov::float16>;
using scatter_elements_update_gpu_opt_test_i32 = scatter_elements_update_gpu_opt_test<int32_t>;

TEST_P(scatter_elements_update_gpu_opt_test_f16, basic) {
    test();
}

TEST_P(scatter_elements_update_gpu_opt_test_i32, basic) {
    test();
}

INSTANTIATE_TEST_SUITE_P(smoke_scatter_elements_update_gpu_opt_f16,
                         scatter_elements_update_gpu_opt_test_f16,
                         ::testing::Values(
                             // The production shape: f16, a flat spatial axis, updates 4x the
                             // output for a 4-corner bilinear splat concatenated into one
                             // scatter. That ratio is what caught the update stage using the
                             // wrong gws layout, which put every contribution on one element.
                             // Each corner scatters to a nearby destination (+/-2 px jitter),
                             // i.e. real locality.
                             ScatterElementsUpdateOptParams<ov::float16>{
                                 "dense_flat_bilinear_splat", 3, tensor{1, 2, 16384, 1}, tensor{1, 2, 65536, 1},
                                 [](std::vector<int32_t>& indices, std::vector<ov::float16>& updates) {
                                     const int32_t out_x = 128, out_y = 128, channels = 2;
                                     const int32_t out_len = out_x * out_y;
                                     const int32_t upd_len = out_len * 4;
                                     std::mt19937 rng(12345);
                                     std::uniform_int_distribution<int32_t> jitter(-2, 2);
                                     std::vector<int32_t> destinations(upd_len);
                                     for (int32_t corner = 0; corner < 4; ++corner) {
                                         for (int32_t p = 0; p < out_len; ++p) {
                                             const int32_t x = p % out_x, y = p / out_x;
                                             const int32_t nx = std::min(std::max(x + jitter(rng), 0), out_x - 1);
                                             const int32_t ny = std::min(std::max(y + jitter(rng), 0), out_y - 1);
                                             destinations[corner * out_len + p] = ny * out_x + nx;
                                         }
                                     }
                                     std::vector<double> expected(out_len * channels, 0.0);
                                     for (int32_t c = 0; c < channels; ++c) {
                                         for (int32_t i = 0; i < upd_len; ++i) {
                                             indices[c * upd_len + i] = destinations[i];
                                             updates[c * upd_len + i] = ov::float16(1.0f);
                                             expected[c * out_len + destinations[i]] += 1.0;
                                         }
                                     }
                                     return expected;
                                 },
                                 // f16's fixed-point accumulation of unit contributions is
                                 // exact, so the tolerance is tight on purpose.
                                 0.05},
                                 // An output that fits inside one window takes the anchor-at-zero variant: every
                                 // destination is then in range of a window based at 0.
                                 ScatterElementsUpdateOptParams<ov::float16>{
                                     "small_output_anchor_zero", 0, tensor{512, 1, 1, 1}, tensor{65536, 1, 1, 1},
                                     [](std::vector<int32_t>& indices, std::vector<ov::float16>& updates) {
                                         std::vector<double> expected(512, 0.0);
                                         for (size_t i = 0; i < indices.size(); ++i) {
                                             indices[i] = static_cast<int32_t>(i % expected.size());
                                             updates[i] = ov::float16(1.0f);
                                             expected[indices[i]] += 1.0;
                                         }
                                         return expected;
                                     },
                                     0.0}),
                         PrintToStringOptParamName());

INSTANTIATE_TEST_SUITE_P(smoke_scatter_elements_update_gpu_opt_i32,
                         scatter_elements_update_gpu_opt_test_i32,
                         ::testing::Values(
                             // Integers take the identity encoding, so the sum is exact int32.
                             // 2^24+1 is the first integer a float cannot hold: round-tripping
                             // it would give 67108864, not 67108868.
                             ScatterElementsUpdateOptParams<int32_t>{
                                 "integer_exact_above_2p24", 0, tensor{20000, 1, 1, 1}, tensor{20000, 1, 1, 1},
                                 [](std::vector<int32_t>& indices, std::vector<int32_t>& updates) {
                                     const int32_t update_value = 16777217;  // 2^24 + 1
                                     std::vector<double> expected(20000, 0.0);
                                     for (size_t i = 0; i < indices.size(); ++i) {
                                         indices[i] = static_cast<int32_t>(i) & ~3;  // groups of 4 share a destination
                                         updates[i] = update_value;
                                         expected[indices[i]] += update_value;
                                     }
                                     return expected;
                                 },
                                 0.0}),
                         PrintToStringOptParamName());

TEST(scatter_elements_update_gpu_fp16, smoke_sum_opt_local_kernel_dynamic) {
    // Two shapes needing different anchor variants through one shape-agnostic compile.
    // f16 rather than f32: f32 defers to `_ref` now, so only f16 exercises both staged
    // variants here. Four unit updates per destination decode back to exactly 4.
    auto& engine = get_test_engine();

    topology topology;
    topology.add(input_layout("input", {ov::PartialShape{ov::Dimension(-1)}, data_types::f16, format::bfyx}));
    topology.add(input_layout("indices", {ov::PartialShape{ov::Dimension(-1)}, data_types::i32, format::bfyx}));
    topology.add(input_layout("updates", {ov::PartialShape{ov::Dimension(-1)}, data_types::f16, format::bfyx}));
    topology.add(scatter_elements_update("scatter_elements_update",
                                         input_info("input"),
                                         input_info("indices"),
                                         input_info("updates"),
                                         0,
                                         ScatterElementsUpdateOp::Reduction::SUM,
                                         true));

    network network(engine, topology, get_test_default_config(engine));

    // 20000 is past one window; 512 fits inside one.
    for (const int32_t out_len : {20000, 512}) {
        const int32_t n_updates = out_len * 4;
        auto input1 = engine.allocate_memory({data_types::f16, format::bfyx, tensor{out_len, 1, 1, 1}});
        auto input2 = engine.allocate_memory({data_types::i32, format::bfyx, tensor{n_updates, 1, 1, 1}});
        auto input3 = engine.allocate_memory({data_types::f16, format::bfyx, tensor{n_updates, 1, 1, 1}});

        std::vector<int32_t> indices(n_updates);
        for (int32_t i = 0; i < n_updates; ++i) {
            indices[i] = i % out_len;
        }
        set_values(input1, std::vector<ov::float16>(out_len, ov::float16(0.0f)));
        set_values(input2, indices);
        set_values(input3, std::vector<ov::float16>(n_updates, ov::float16(1.0f)));

        network.set_input_data("input", input1);
        network.set_input_data("indices", input2);
        network.set_input_data("updates", input3);

        auto outputs = network.execute();
        expect_opt_local_sum_selected(network, "scatter_elements_update");
        // and that it really is the shape-agnostic build of it, not a static recompile
        ASSERT_TRUE(network.get_primitive("scatter_elements_update")->get_impl()->is_dynamic());
        cldnn::mem_lock<ov::float16, mem_lock_type::read> output_ptr(
            outputs.at("scatter_elements_update").get_memory(), get_test_stream());
        for (int32_t i = 0; i < out_len; ++i) {
            ASSERT_EQ(ov::float16(4.0f), output_ptr[i]) << "out_len " << out_len << " at index " << i;
        }
    }
}

// f32 must not reach the staged kernel: its zero-based window would sum the updates before the
// seed, which for float is observable rather than merely non-reproducible. Both cases below are
// the ones that got wrong, pinned to the sequential reference result. They fail again if f32 is
// ever re-admitted to the staged kernel.
TEST(scatter_elements_update_gpu_fp32, sum_f32_defers_to_ref_and_stays_finite) {
    auto& engine = get_test_engine();
    const int32_t out_len = 20000;  // past one window, and past `_ref`'s local-memory budget
    auto input1 = engine.allocate_memory({data_types::f32, format::bfyx, tensor{out_len, 1, 1, 1}});
    auto input2 = engine.allocate_memory({data_types::i32, format::bfyx, tensor{2, 1, 1, 1}});
    auto input3 = engine.allocate_memory({data_types::f32, format::bfyx, tensor{2, 1, 1, 1}});

    std::vector<float> data_values(out_len, 0.0f);
    data_values[0] = -std::numeric_limits<float>::max();
    set_values(input1, data_values);
    set_values(input2, std::vector<int32_t>{0, 0});
    set_values(input3, std::vector<float>{std::numeric_limits<float>::max(), std::numeric_limits<float>::max()});

    topology topology;
    topology.add(input_layout("input", input1->get_layout()));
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
    network.set_input_data("input", input1);
    network.set_input_data("indices", input2);
    network.set_input_data("updates", input3);
    auto outputs = network.execute();

    expect_ref_kernel_selected(network, "scatter_elements_update");
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(outputs.at("scatter_elements_update").get_memory(),
                                                           get_test_stream());
    // -FLT_MAX + FLT_MAX + FLT_MAX is +FLT_MAX sequentially; staging the updates first gives +inf.
    ASSERT_TRUE(std::isfinite(output_ptr[0])) << "finite inputs produced a non-finite sum";
    ASSERT_EQ(std::numeric_limits<float>::max(), output_ptr[0]);
}

TEST(scatter_elements_update_gpu_fp32, sum_f32_signed_zero_follows_reference) {
    auto& engine = get_test_engine();
    const int32_t out_len = 20000;
    auto input1 = engine.allocate_memory({data_types::f32, format::bfyx, tensor{out_len, 1, 1, 1}});
    auto input2 = engine.allocate_memory({data_types::i32, format::bfyx, tensor{1, 1, 1, 1}});
    auto input3 = engine.allocate_memory({data_types::f32, format::bfyx, tensor{1, 1, 1, 1}});

    std::vector<float> data_values(out_len, 1.0f);
    data_values[0] = -0.0f;
    set_values(input1, data_values);
    set_values(input2, std::vector<int32_t>{0});
    set_values(input3, std::vector<float>{0.0f});

    topology topology;
    topology.add(input_layout("input", input1->get_layout()));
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
    network.set_input_data("input", input1);
    network.set_input_data("indices", input2);
    network.set_input_data("updates", input3);
    auto outputs = network.execute();

    expect_ref_kernel_selected(network, "scatter_elements_update");
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(outputs.at("scatter_elements_update").get_memory(),
                                                           get_test_stream());
    // -0.0 + +0.0 is +0.0; a skipped net-zero slot would keep the seeded -0.0 and give -inf here.
    ASSERT_FALSE(std::signbit(output_ptr[0])) << "expected +0.0, got a negative zero";
    ASSERT_EQ(std::numeric_limits<float>::infinity(), 1.0f / output_ptr[0]);
}

// Selector-level check of the AXIS_VALUE JIT constant shared by the ScatterElementsUpdate kernels; needs no device.
// An axis outside BATCH, FEATURE, W, Z, Y and X has no dimension index and must be rejected, not mapped to the
// layout's internal X channel index (0 for bfyx, -1 for bf).
TEST(scatter_elements_update_kernel_ref, channel_index_rejects_unsupported_axis) {
    using kernel_selector::DataLayout;
    using kernel_selector::ScatterUpdateAxis;
    auto make_params = [](DataLayout layout, const std::vector<size_t>& dims, ScatterUpdateAxis axis) {
        kernel_selector::scatter_elements_update_params params;
        const kernel_selector::DataTensor tensor(dims, kernel_selector::Datatype::F32, layout);
        params.inputs = {tensor};
        params.outputs = {tensor};
        params.axis = axis;
        return params;
    };
    // dims run innermost first.
    const std::vector<size_t> dims_4d{5, 4, 3, 2};
    const std::vector<size_t> dims_6d{7, 6, 5, 4, 3, 2};

    struct Case {
        DataLayout layout;
        std::vector<size_t> dims;
        ScatterUpdateAxis axis;
        size_t expected;  // outer-to-inner dimension index
    };
    const std::vector<Case> supported = {{DataLayout::bfyx, dims_4d, ScatterUpdateAxis::BATCH, 0},
                                         {DataLayout::bfyx, dims_4d, ScatterUpdateAxis::FEATURE, 1},
                                         {DataLayout::bfyx, dims_4d, ScatterUpdateAxis::Y, 2},
                                         {DataLayout::bfyx, dims_4d, ScatterUpdateAxis::X, 3},
                                         {DataLayout::bfwzyx, dims_6d, ScatterUpdateAxis::W, 2},
                                         {DataLayout::bfwzyx, dims_6d, ScatterUpdateAxis::Z, 3}};
    for (const auto& c : supported) {
        SCOPED_TRACE("layout=" + std::to_string(static_cast<int>(c.layout)) + " axis=" + std::to_string(static_cast<int>(c.axis)));
        EXPECT_EQ(kernel_selector::GetScatterElementsUpdateChannelIndex(make_params(c.layout, c.dims, c.axis)), c.expected);
    }

    for (const auto axis : {ScatterUpdateAxis::U, ScatterUpdateAxis::V}) {
        SCOPED_TRACE("axis=" + std::to_string(static_cast<int>(axis)));
        EXPECT_THROW(kernel_selector::GetScatterElementsUpdateChannelIndex(make_params(DataLayout::bfyx, dims_4d, axis)), ov::Exception);
        EXPECT_THROW(kernel_selector::GetScatterElementsUpdateChannelIndex(make_params(DataLayout::bf, {3, 2}, axis)), ov::Exception);
    }
}
