// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <cstddef>
#include <intel_gpu/graph/network.hpp>
#include <intel_gpu/graph/topology.hpp>
#include <intel_gpu/primitives/crop.hpp>
#include <intel_gpu/primitives/input_layout.hpp>
#include <intel_gpu/primitives/quantize.hpp>
#include <intel_gpu/primitives/reorder.hpp>
#include <intel_gpu/primitives/scatter_elements_update.hpp>
#include <intel_gpu/runtime/memory.hpp>

#include "openvino/reference/scatter_elements_update.hpp"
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
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(
        outputs.at("scatter_elements_update").get_memory(), get_test_stream());

    ASSERT_NEAR(output_ptr[0], 3e7f, 1.0f);
}

using ScatterReduction = ScatterElementsUpdateOp::Reduction;

TEST(scatter_elements_update_gpu_fp16, smoke_sum_feature_axis_fsv16_tail) {
    // Reduction scratch buffers are addressed with the blocked output index, so they must cover the
    // feature-aligned physical size (2x32x2x3) rather than the logical size (2x19x2x3).
    auto& engine = get_test_engine();
    const ov::Shape data_shape{2, 19, 2, 3};
    const ov::Shape indices_shape{2, 5, 2, 3};
    const std::vector<int32_t> feature_targets{0, 18, -1, 15, 16};
    std::vector<float> data_values(ov::shape_size(data_shape));
    std::vector<float> update_values(ov::shape_size(indices_shape));
    std::vector<int32_t> index_values(update_values.size());
    for (size_t i = 0; i < data_values.size(); ++i) {
        data_values[i] = static_cast<float>(static_cast<int>(i % 23) - 11) * 0.25f;
    }
    for (size_t i = 0; i < index_values.size(); ++i) {
        index_values[i] = feature_targets[(i / 6) % 5];
        update_values[i] = static_cast<float>(static_cast<int>(i % 9) - 4) * 0.5f;
    }
    std::vector<float> expected(data_values.size());
    ov::reference::scatter_elem_update(data_values.data(),
                                       index_values.data(),
                                       update_values.data(),
                                       1,
                                       expected.data(),
                                       data_shape,
                                       indices_shape,
                                       ScatterReduction::SUM,
                                       true);

    auto data = engine.allocate_memory({ov::PartialShape(data_shape), data_types::f16, format::bfyx});
    auto indices = engine.allocate_memory({ov::PartialShape(indices_shape), data_types::i32, format::bfyx});
    auto updates = engine.allocate_memory({ov::PartialShape(indices_shape), data_types::f16, format::bfyx});
    set_values(data, std::vector<ov::float16>(data_values.begin(), data_values.end()));
    set_values(indices, index_values);
    set_values(updates, std::vector<ov::float16>(update_values.begin(), update_values.end()));

    topology topology(input_layout("data", data->get_layout()),
                      input_layout("indices", indices->get_layout()),
                      input_layout("updates", updates->get_layout()),
                      reorder("data_blocked", input_info("data"), format::b_fs_yx_fsv16, data_types::f16),
                      reorder("indices_blocked", input_info("indices"), format::b_fs_yx_fsv16, data_types::i32),
                      reorder("updates_blocked", input_info("updates"), format::b_fs_yx_fsv16, data_types::f16),
                      scatter_elements_update("scatter",
                                              input_info("data_blocked"),
                                              input_info("indices_blocked"),
                                              input_info("updates_blocked"),
                                              1,
                                              ScatterReduction::SUM,
                                              true),
                      reorder("output", input_info("scatter"), format::bfyx, data_types::f32));
    network network(engine, topology, get_test_default_config(engine));
    ASSERT_EQ(network.get_program()->get_node("scatter").get_output_layout().format, format::b_fs_yx_fsv16);
    network.set_input_data("data", data);
    network.set_input_data("indices", indices);
    network.set_input_data("updates", updates);
    auto output = network.execute().at("output").get_memory();
    mem_lock<float, mem_lock_type::read> result(output, get_test_stream());
    ASSERT_EQ(result.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        ASSERT_EQ(result[i], expected[i]) << "i=" << i;
    }
}
// An i8 output from a fused quantize must not shrink the int32 reduction scratch buffers.
static void run_sum_fused_quantize_i8_output(size_t n) {
    auto& engine = get_test_engine();
    const ov::Shape shape{1, 1, 1, n};
    std::vector<float> data_values(n), update_values(n, 1.0f);
    std::vector<int32_t> index_values(n);
    for (size_t i = 0; i < n; ++i) {
        data_values[i] = static_cast<float>(i % 5);
        index_values[i] = static_cast<int32_t>(n - 1 - i);
    }
    auto data_mem = engine.allocate_memory({ov::PartialShape(shape), data_types::f32, format::bfyx});
    auto indices = engine.allocate_memory({ov::PartialShape(shape), data_types::i32, format::bfyx});
    auto updates = engine.allocate_memory({ov::PartialShape(shape), data_types::f32, format::bfyx});
    auto in_lo = engine.allocate_memory({data_types::f32, format::bfyx, tensor{1, 1, 1, 1}});
    auto in_hi = engine.allocate_memory({data_types::f32, format::bfyx, tensor{1, 1, 1, 1}});
    auto out_lo = engine.allocate_memory({data_types::f32, format::bfyx, tensor{1, 1, 1, 1}});
    auto out_hi = engine.allocate_memory({data_types::f32, format::bfyx, tensor{1, 1, 1, 1}});
    set_values(data_mem, data_values);
    set_values(indices, index_values);
    set_values(updates, update_values);
    set_values(in_lo, {-128.f});
    set_values(in_hi, {127.f});
    set_values(out_lo, {-128.f});
    set_values(out_hi, {127.f});

    topology topology(
        input_layout("data", data_mem->get_layout()),
        input_layout("indices", indices->get_layout()),
        input_layout("updates", updates->get_layout()),
        data("in_lo", in_lo),
        data("in_hi", in_hi),
        data("out_lo", out_lo),
        data("out_hi", out_hi),
        scatter_elements_update("scatter", input_info("data"), input_info("indices"), input_info("updates"), 3, ScatterReduction::SUM, true),
        quantize("quantize", input_info("scatter"), input_info("in_lo"), input_info("in_hi"), input_info("out_lo"), input_info("out_hi"), 256, data_types::i8),
        reorder("output", input_info("quantize"), format::bfyx, data_types::f32));
    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    network network(engine, topology, config);
    auto& scatter_node = network.get_program()->get_node("scatter");
    ASSERT_TRUE(scatter_node.has_fused_primitives());
    ASSERT_EQ(scatter_node.get_output_layout().data_type, data_types::i8);
    network.set_input_data("data", data_mem);
    network.set_input_data("indices", indices);
    network.set_input_data("updates", updates);
    auto output = network.execute().at("output").get_memory();

    mem_lock<float, mem_lock_type::read> result(output, get_test_stream());
    ASSERT_EQ(result.size(), n);
    for (size_t i = 0; i < n; ++i) {
        ASSERT_EQ(result[i], data_values[i] + 1.0f) << "i=" << i;
    }
}

TEST(scatter_elements_update_gpu_fp32, smoke_sum_fused_quantize_i8_output) {
    // With 64 KiB of local memory the sizes select the local path, the size where the old 1-byte
    // estimate still chose local memory but the int32 buffers do not fit, and the global path.
    for (size_t n : {4000, 12000, 300000}) {
        SCOPED_TRACE("n=" + std::to_string(n));
        run_sum_fused_quantize_i8_output(n);
    }
}

// The second reduction pass must read the scratch buffer with the output index when input0 is padded.
TEST(scatter_elements_update_gpu_fp32, smoke_sum_padded_data_input) {
    auto& engine = get_test_engine();
    const ov::Shape shape{1, 1, 2, 4};
    const std::vector<float> data_values{1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f};
    const std::vector<int32_t> index_values{3, 3, 0, 1, 2, 2, 0, 0};
    const std::vector<float> update_values{10.f, 20.f, 30.f, 40.f, 50.f, 60.f, 70.f, 80.f};
    const std::vector<float> expected{31.f, 42.f, 3.f, 34.f, 155.f, 6.f, 117.f, 8.f};
    auto data_mem = engine.allocate_memory({ov::PartialShape(shape), data_types::f32, format::bfyx});
    auto indices = engine.allocate_memory({ov::PartialShape(shape), data_types::i32, format::bfyx});
    auto updates = engine.allocate_memory({ov::PartialShape(shape), data_types::f32, format::bfyx});
    set_values(data_mem, data_values);
    set_values(indices, index_values);
    set_values(updates, update_values);

    auto padded_data = reorder("padded_data", input_info("data"), format::bfyx, data_types::f32);
    padded_data.output_paddings = {padding({0, 0, 1, 1}, 0.f)};
    topology topology(
        input_layout("data", data_mem->get_layout()),
        input_layout("indices", indices->get_layout()),
        input_layout("updates", updates->get_layout()),
        padded_data,
        scatter_elements_update("scatter", input_info("padded_data"), input_info("indices"), input_info("updates"), 3, ScatterReduction::SUM, true),
        reorder("output", input_info("scatter"), format::bfyx, data_types::f32));
    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    network network(engine, topology, config);
    network.set_input_data("data", data_mem);
    network.set_input_data("indices", indices);
    network.set_input_data("updates", updates);
    auto output = network.execute().at("output").get_memory();

    mem_lock<float, mem_lock_type::read> result(output, get_test_stream());
    for (size_t i = 0; i < expected.size(); ++i) {
        ASSERT_EQ(result[i], expected[i]) << "i=" << i;
    }
}
// Blocked layouts pad features up to the block size, so f32 scratch buffers must also cover the aligned extent.
TEST(scatter_elements_update_gpu_fp32, smoke_reduction_blocked_feature_tail) {
    struct Case {
        ScatterReduction reduction;
        ov::Shape shape;
        format fmt;
    };
    const std::vector<Case> cases{{ScatterReduction::SUM, {1, 1, 8, 16}, format::b_fs_yx_fsv16},
                                  {ScatterReduction::MEAN, {2, 1, 64, 64}, format::b_fs_yx_fsv16},
                                  {ScatterReduction::SUM, {2, 3, 32, 32}, format::bs_fs_yx_bsv16_fsv16}};
    auto& engine = get_test_engine();
    for (const auto& c : cases) {
        const size_t n = ov::shape_size(c.shape);
        const auto size_x = static_cast<size_t>(c.shape[3]);
        std::vector<float> data_values(n), update_values(n);
        std::vector<int32_t> index_values(n);
        for (size_t i = 0; i < n; ++i) {
            data_values[i] = static_cast<float>(i % 7);
            update_values[i] = static_cast<float>(i % 3 + 1);
            index_values[i] = static_cast<int32_t>((i * 5) % size_x);
        }
        std::vector<float> expected(n);
        ov::reference::scatter_elem_update(data_values.data(),
                                           index_values.data(),
                                           update_values.data(),
                                           3,
                                           expected.data(),
                                           c.shape,
                                           c.shape,
                                           c.reduction,
                                           true);
        auto data_mem = engine.allocate_memory({ov::PartialShape(c.shape), data_types::f32, format::bfyx});
        auto indices = engine.allocate_memory({ov::PartialShape(c.shape), data_types::i32, format::bfyx});
        auto updates = engine.allocate_memory({ov::PartialShape(c.shape), data_types::f32, format::bfyx});
        set_values(data_mem, data_values);
        set_values(indices, index_values);
        set_values(updates, update_values);

        topology topology(
            input_layout("data", data_mem->get_layout()),
            input_layout("indices", indices->get_layout()),
            input_layout("updates", updates->get_layout()),
            reorder("data_blocked", input_info("data"), c.fmt, data_types::f32),
            reorder("indices_blocked", input_info("indices"), c.fmt, data_types::i32),
            reorder("updates_blocked", input_info("updates"), c.fmt, data_types::f32),
            scatter_elements_update("scatter", input_info("data_blocked"), input_info("indices_blocked"), input_info("updates_blocked"), 3, c.reduction, true),
            reorder("output", input_info("scatter"), format::bfyx, data_types::f32));
        network network(engine, topology, get_test_default_config(engine));
        ASSERT_EQ(network.get_program()->get_node("scatter").get_output_layout().format, c.fmt);
        network.set_input_data("data", data_mem);
        network.set_input_data("indices", indices);
        network.set_input_data("updates", updates);
        auto output = network.execute().at("output").get_memory();

        mem_lock<float, mem_lock_type::read> result(output, get_test_stream());
        for (size_t i = 0; i < n; ++i) {
            ASSERT_NEAR(result[i], expected[i], 1e-3f) << "format=" << c.fmt.to_string() << " i=" << i;
        }
    }
}

// An in-place crop gives the data input a feature offset that the scatter output does not have.
TEST(scatter_elements_update_gpu_fp32, smoke_sum_inplace_crop_data_input) {
    auto& engine = get_test_engine();
    const ov::Shape full_shape{1, 2, 4, 8};
    const ov::Shape shape{1, 1, 4, 8};
    const size_t n = ov::shape_size(shape);
    std::vector<float> data_values(ov::shape_size(full_shape)), update_values(n);
    std::vector<int32_t> index_values(n);
    for (size_t i = 0; i < data_values.size(); ++i) {
        data_values[i] = static_cast<float>(i);
    }
    for (size_t i = 0; i < n; ++i) {
        update_values[i] = 100.f + static_cast<float>(i);
        index_values[i] = static_cast<int32_t>((i * 3) % 8);
    }
    std::vector<float> expected(n);
    ov::reference::scatter_elem_update(data_values.data() + n,
                                       index_values.data(),
                                       update_values.data(),
                                       3,
                                       expected.data(),
                                       shape,
                                       shape,
                                       ScatterReduction::SUM,
                                       true);
    auto data_mem = engine.allocate_memory({ov::PartialShape(full_shape), data_types::f32, format::bfyx});
    auto indices = engine.allocate_memory({ov::PartialShape(shape), data_types::i32, format::bfyx});
    auto updates = engine.allocate_memory({ov::PartialShape(shape), data_types::f32, format::bfyx});
    set_values(data_mem, data_values);
    set_values(indices, index_values);
    set_values(updates, update_values);

    topology topology(input_layout("data", data_mem->get_layout()),
                      input_layout("indices", indices->get_layout()),
                      input_layout("updates", updates->get_layout()),
                      crop("crop", input_info("data"), tensor(1, 1, 8, 4), tensor(0, 1, 0, 0)),
                      scatter_elements_update("scatter", input_info("crop"), input_info("indices"), input_info("updates"), 3, ScatterReduction::SUM, true),
                      reorder("output", input_info("scatter"), format::bfyx, data_types::f32));
    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    network network(engine, topology, config);
    ASSERT_TRUE(network.get_program()->get_node("crop").can_be_optimized());
    network.set_input_data("data", data_mem);
    network.set_input_data("indices", indices);
    network.set_input_data("updates", updates);
    auto output = network.execute().at("output").get_memory();

    mem_lock<float, mem_lock_type::read> result(output, get_test_stream());
    for (size_t i = 0; i < n; ++i) {
        ASSERT_EQ(result[i], expected[i]) << "i=" << i;
    }
}
