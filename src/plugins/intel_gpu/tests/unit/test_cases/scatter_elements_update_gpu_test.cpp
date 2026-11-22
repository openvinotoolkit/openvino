// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "test_utils.h"

#include "openvino/reference/scatter_elements_update.hpp"

#include <intel_gpu/primitives/activation.hpp>
#include <intel_gpu/primitives/input_layout.hpp>
#include <intel_gpu/primitives/scatter_elements_update.hpp>
#include <intel_gpu/runtime/memory.hpp>
#include <intel_gpu/graph/topology.hpp>
#include <intel_gpu/graph/network.hpp>

#include "plugin/ops/scatter_elements_update.hpp"

#include "openvino/op/broadcast.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/tile.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <sstream>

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


namespace {
// f16 bfyx tensors of shape [rows, cols] with one index per source row repeated along the row.
// When expect_row_reduce is set, the row-reduce kernel has to be selected and to match an exact host
// reduction; the reference kernel serves as a second oracle only when ref_is_oracle is set, i.e. for
// tests where no two source rows write to the same destination.
template <typename T_IND>
void test_row_reduce_uniform_indices(size_t rows,
                                 size_t cols,
                                 size_t src_rows,
                                 const std::vector<int64_t>& idx,
                                 data_types idx_type,
                                 bool expect_row_reduce = true,
                                 bool ref_is_oracle = true,
                                 ScatterElementsUpdateOp::Reduction mode = ScatterElementsUpdateOp::Reduction::SUM,
                                 bool use_init_val = true,
                                 const std::vector<ov::float16>& explicit_data = {},
                                 const std::vector<ov::float16>& explicit_updates = {}) {
    auto& engine = get_test_engine();
    ASSERT_EQ(idx.size(), src_rows);

    auto data_mem = engine.allocate_memory({data_types::f16, format::bfyx, tensor{int(rows), int(cols), 1, 1}});
    auto idx_mem = engine.allocate_memory({idx_type, format::bfyx, tensor{int(src_rows), int(cols), 1, 1}});
    auto upd_mem = engine.allocate_memory({data_types::f16, format::bfyx, tensor{int(src_rows), int(cols), 1, 1}});

    // Unless explicit values are requested, small integers keep f16 storage and the kernels' int32
    // fixed-point accumulation exact.
    if (!explicit_data.empty()) {
        ASSERT_EQ(explicit_data.size(), rows * cols);
    }
    if (!explicit_updates.empty()) {
        ASSERT_EQ(explicit_updates.size(), src_rows * cols);
    }

    std::vector<ov::float16> data_vals;
    if (!explicit_data.empty()) {
        data_vals = explicit_data;
    } else {
        data_vals.resize(rows * cols);
        for (size_t i = 0; i < data_vals.size(); ++i)
            data_vals[i] = static_cast<ov::float16>(static_cast<int>(i % 7) - 3);
    }
    std::vector<ov::float16> upd_vals;
    if (!explicit_updates.empty()) {
        upd_vals = explicit_updates;
    } else {
        upd_vals.resize(src_rows * cols);
        for (size_t r = 0; r < src_rows; ++r)
            for (size_t c = 0; c < cols; ++c)
                upd_vals[r * cols + c] = static_cast<ov::float16>(static_cast<int>((r + c) % 5) - 2);
    }
    set_values(data_mem, data_vals);
    set_values(upd_mem, upd_vals);

    // The indices hold one value per source row, replicated along every column.
    std::vector<T_IND> idx_vals(src_rows * cols);
    for (size_t r = 0; r < src_rows; ++r)
        for (size_t c = 0; c < cols; ++c)
            idx_vals[r * cols + c] = static_cast<T_IND>(idx[r]);
    set_values(idx_mem, idx_vals);

    const auto run = [&](bool hint) {
        topology topology;
        topology.add(input_layout("data", data_mem->get_layout()));
        topology.add(input_layout("indices", idx_mem->get_layout()));
        topology.add(input_layout("updates", upd_mem->get_layout()));
        topology.add(scatter_elements_update("scatter",
                                             input_info("data"),
                                             input_info("indices"),
                                             input_info("updates"),
                                             0,
                                             mode,
                                             use_init_val,
                                             hint));

        network network(engine, topology, get_test_default_config(engine));
        network.set_input_data("data", data_mem);
        network.set_input_data("indices", idx_mem);
        network.set_input_data("updates", upd_mem);
        auto outputs = network.execute();

        auto out_mem = outputs.at("scatter").get_memory();
        cldnn::mem_lock<uint16_t, mem_lock_type::read> out_ptr(out_mem, get_test_stream());
        std::vector<uint16_t> res(rows * cols);
        for (size_t i = 0; i < res.size(); ++i)
            res[i] = out_ptr[i];
        return std::make_pair(res, network.get_implementation_info("scatter"));
    };

    const auto ref_run = run(false);
    const auto row_reduce_run = run(true);

    EXPECT_EQ(ref_run.second.find("row_reduce"), std::string::npos) << ref_run.second;
    EXPECT_EQ(row_reduce_run.second.find("row_reduce") != std::string::npos, expect_row_reduce) << row_reduce_run.second;

    std::vector<uint16_t> expected(rows * cols);
    if (mode == ScatterElementsUpdateOp::Reduction::SUM || mode == ScatterElementsUpdateOp::Reduction::MEAN) {
        // Host-side sum/mean in the same int32 fixed-point representation both kernels use, plus the f16
        // rounding of the stored result, so the comparison is exact rather than tolerance based.
        const float fp_scale = 65504.0f;
        std::vector<int64_t> acc(rows * cols, 0);
        std::vector<int32_t> counts(rows, 0);
        if (use_init_val) {
            for (size_t i = 0; i < acc.size(); ++i)
                acc[i] = static_cast<int64_t>(static_cast<float>(data_vals[i]) * fp_scale);
        }
        for (size_t r = 0; r < src_rows; ++r) {
            int64_t dest = idx[r];
            if (dest < 0)
                dest += static_cast<int64_t>(rows);
            ASSERT_TRUE(dest >= 0 && static_cast<size_t>(dest) < rows);
            counts[static_cast<size_t>(dest)] += 1;
            for (size_t c = 0; c < cols; ++c)
                acc[static_cast<size_t>(dest) * cols + c] +=
                    static_cast<int64_t>(static_cast<float>(upd_vals[r * cols + c]) * fp_scale);
        }
        for (size_t dest = 0; dest < rows; ++dest) {
            for (size_t c = 0; c < cols; ++c) {
                const size_t i = dest * cols + c;
                if (counts[dest] == 0) {
                    expected[i] = data_vals[i].to_bits();
                } else {
                    ov::float16 val(static_cast<float>(acc[i]) / fp_scale);
                    if (mode == ScatterElementsUpdateOp::Reduction::MEAN) {
                        const int32_t denom = counts[dest] + (use_init_val ? 1 : 0);
                        val = ov::float16(static_cast<float>(val) / static_cast<float>(denom));
                    }
                    expected[i] = val.to_bits();
                }
            }
        }
    } else {
        std::vector<ov::float16> cur = data_vals;
        std::vector<bool> initialized(rows, use_init_val);
        for (size_t r = 0; r < src_rows; ++r) {
            int64_t dest = idx[r];
            if (dest < 0)
                dest += static_cast<int64_t>(rows);
            ASSERT_TRUE(dest >= 0 && static_cast<size_t>(dest) < rows);
            const size_t d = static_cast<size_t>(dest);
            for (size_t c = 0; c < cols; ++c) {
                const size_t i = d * cols + c;
                const ov::float16 u = upd_vals[r * cols + c];
                if (!initialized[d]) {
                    cur[i] = u;
                } else if (mode == ScatterElementsUpdateOp::Reduction::MIN) {
                    if (u < cur[i])
                        cur[i] = u;
                } else {
                    if (u > cur[i])
                        cur[i] = u;
                }
            }
            initialized[d] = true;
        }
        for (size_t i = 0; i < expected.size(); ++i)
            expected[i] = cur[i].to_bits();
    }

    size_t row_reduce_mismatch = 0, ref_mismatch = 0, hint_mismatch = 0;
    size_t first_row_reduce = 0, first_ref = 0, first_hint = 0;
    for (size_t i = 0; i < expected.size(); ++i) {
        if (row_reduce_run.first[i] != expected[i] && row_reduce_mismatch++ == 0)
            first_row_reduce = i;
        if (ref_run.first[i] != expected[i] && ref_mismatch++ == 0)
            first_ref = i;
        if (row_reduce_run.first[i] != ref_run.first[i] && hint_mismatch++ == 0)
            first_hint = i;
    }

    const auto dump = [&](size_t i) {
        std::ostringstream os;
        os << "at " << i << ": row_reduce=" << half_to_float(row_reduce_run.first[i])
           << ", ref=" << half_to_float(ref_run.first[i])
           << ", expected=" << half_to_float(expected[i]);
        return os.str();
    };

    if (expect_row_reduce) {
        EXPECT_EQ(row_reduce_mismatch, 0u) << "row-reduce kernel vs exact host reduction " << dump(first_row_reduce);
    }
    if (!expect_row_reduce || ref_is_oracle) {
        EXPECT_EQ(hint_mismatch, 0u) << "hinted vs unhinted run " << dump(first_hint);
    }
    if (ref_is_oracle) {
        EXPECT_EQ(ref_mismatch, 0u) << "reference kernel vs exact host reduction " << dump(first_ref);
    }
}

TEST(scatter_elements_update_gpu_row_reduce, duplicates_and_unwritten_rows) {
    // Destination rows 1, 4 and 6 get no contributors; several rows are hit more than once, so the
    // reference kernel is not used as an oracle here.
    test_row_reduce_uniform_indices<int32_t>(8, 16, 10, {0, 0, 3, -1, 5, 5, 5, 2, -8, 7}, data_types::i32, true, false);
}

TEST(scatter_elements_update_gpu_row_reduce, cols_not_multiple_of_lws) {
    // Rows 2 and 7 (via -1) receive two source rows each, so the reference kernel is not an oracle.
    test_row_reduce_uniform_indices<int32_t>(8, 1000, 5, {0, 2, 2, 7, -1}, data_types::i32, true, false);
}

TEST(scatter_elements_update_gpu_row_reduce, more_destination_than_source_rows) {
    // Destination rows exceed the source-row cap while source rows stay small; the kernel must be used.
    test_row_reduce_uniform_indices<int32_t>(9000, 4, 3, {0, -1, 8999}, data_types::i32);
}

TEST(scatter_elements_update_gpu_row_reduce, unique_indices_all_reduction_modes) {
    // Unique destination rows allow the reference kernel to serve as a second oracle alongside the host reduction.
    const std::vector<int64_t> uniq_idx = {0, 3, -1, 5};
    for (bool use_init : {true, false}) {
        test_row_reduce_uniform_indices<int32_t>(
            8, 16, 4, uniq_idx, data_types::i32, true, true, ScatterElementsUpdateOp::Reduction::SUM, use_init);
        test_row_reduce_uniform_indices<int32_t>(
            8, 16, 4, uniq_idx, data_types::i32, true, true, ScatterElementsUpdateOp::Reduction::MEAN, use_init);
        test_row_reduce_uniform_indices<int32_t>(
            8, 16, 4, uniq_idx, data_types::i32, true, true, ScatterElementsUpdateOp::Reduction::MIN, use_init);
        test_row_reduce_uniform_indices<int32_t>(
            8, 16, 4, uniq_idx, data_types::i32, true, true, ScatterElementsUpdateOp::Reduction::MAX, use_init);
    }
}

TEST(scatter_elements_update_gpu_row_reduce, other_reduction_modes_and_no_init_val) {
    const std::vector<int64_t> dup_idx = {0, 0, 3, -1, 5, 5, 5, 2, -8, 7};
    for (bool use_init : {true, false}) {
        test_row_reduce_uniform_indices<int32_t>(
            8, 16, 10, dup_idx, data_types::i32, true, false, ScatterElementsUpdateOp::Reduction::SUM, use_init);
        test_row_reduce_uniform_indices<int32_t>(
            8, 16, 10, dup_idx, data_types::i32, true, false, ScatterElementsUpdateOp::Reduction::MEAN, use_init);
        test_row_reduce_uniform_indices<int32_t>(
            8, 16, 10, dup_idx, data_types::i32, true, false, ScatterElementsUpdateOp::Reduction::MIN, use_init);
        test_row_reduce_uniform_indices<int32_t>(
            8, 16, 10, dup_idx, data_types::i32, true, false, ScatterElementsUpdateOp::Reduction::MAX, use_init);
    }
}

TEST(scatter_elements_update_gpu_row_reduce, source_rows_above_cap_falls_back) {
    // Too many source rows for the row-reduce kernel: the hint is set, but the reference kernel is used.
    // Every destination is written at most once, so the reference kernel serves as the oracle.
    std::vector<int64_t> idx(8500);
    for (size_t r = 0; r < idx.size(); ++r)
        idx[r] = (r % 5 == 0) ? -static_cast<int64_t>(r) - 1 : static_cast<int64_t>(r);
    test_row_reduce_uniform_indices<int32_t>(9000, 4, 8500, idx, data_types::i32, false);
}

TEST(scatter_elements_update_gpu_row_reduce, scan_cost_vs_row_width) {
    // The same 256 * 256 index scan is affordable for cols = 64, but not for cols = 63.
    std::vector<int64_t> idx(256);
    for (size_t r = 0; r < idx.size(); ++r)
        idx[r] = (r % 5 == 0) ? -static_cast<int64_t>(256 - r) : static_cast<int64_t>(r);
    test_row_reduce_uniform_indices<int32_t>(256, 64, 256, idx, data_types::i32, true);
    test_row_reduce_uniform_indices<int32_t>(256, 63, 256, idx, data_types::i32, false);
}

TEST(scatter_elements_update_gpu_row_reduce, min_max_exact_fp16_values) {
    // MIN and MAX compare the fp16 values directly, so they stay exact for values the reference kernel
    // cannot represent in its fixed-point form (1/65504 scale, saturating around +-32784). Since the
    // two kernels are expected to disagree here, only the row-reduce kernel is checked against the host.
    const std::vector<ov::float16> values = {
        ov::float16(0.1f),
        ov::float16(-0.3333f),
        ov::float16(1e-3f),
        ov::float16(6.1e-5f),   // smallest fp16 normal
        ov::float16(1e-6f),     // fp16 subnormal
        ov::float16(40000.0f),
        ov::float16(-50000.0f),
        ov::float16(65504.0f),  // fp16 max
        ov::float16(-65504.0f),
        ov::float16(std::numeric_limits<float>::infinity()),
        ov::float16(-std::numeric_limits<float>::infinity()),
    };
    const size_t n_values = values.size();
    std::vector<ov::float16> data_vals(8 * 8);
    for (size_t i = 0; i < data_vals.size(); ++i)
        data_vals[i] = values[i % n_values];
    std::vector<ov::float16> upd_vals(10 * 8);
    for (size_t i = 0; i < upd_vals.size(); ++i)
        upd_vals[i] = values[(i + 5) % n_values];

    // Duplicate destinations, and rows 1, 4 and 6 stay untouched.
    const std::vector<int64_t> dup_idx = {0, 0, 3, -1, 5, 5, 5, 2, -8, 7};
    for (bool use_init : {true, false}) {
        test_row_reduce_uniform_indices<int32_t>(
            8, 8, 10, dup_idx, data_types::i32, true, false, ScatterElementsUpdateOp::Reduction::MIN,
            use_init, data_vals, upd_vals);
        test_row_reduce_uniform_indices<int32_t>(
            8, 8, 10, dup_idx, data_types::i32, true, false, ScatterElementsUpdateOp::Reduction::MAX,
            use_init, data_vals, upd_vals);
    }
}

TEST(scatter_elements_update_gpu_row_reduce, sum_mean_keep_unwritten_rows_exact) {
    // Rows 1, 4 and 6 get no contributors and hold values the int32 fixed point cannot represent.
    const std::vector<ov::float16> values = {
        ov::float16(1e-6f),
        ov::float16(6.1e-5f),
        ov::float16(0.1f),
        ov::float16(40000.0f),
        ov::float16(-50000.0f),
        ov::float16(65504.0f),
        ov::float16(-65504.0f),
    };
    const size_t n_values = values.size();
    std::vector<ov::float16> data_vals(8 * 8);
    for (size_t i = 0; i < data_vals.size(); ++i) {
        const size_t r = i / 8;
        data_vals[i] = (r == 1 || r == 4 || r == 6) ? values[i % n_values] : static_cast<ov::float16>(static_cast<int>(i % 7) - 3);
    }
    const std::vector<int64_t> dup_idx = {0, 0, 3, -1, 5, 5, 5, 2, -8, 7};
    for (bool use_init : {true, false}) {
        test_row_reduce_uniform_indices<int32_t>(
            8, 8, 10, dup_idx, data_types::i32, true, false, ScatterElementsUpdateOp::Reduction::SUM,
            use_init, data_vals, {});
        test_row_reduce_uniform_indices<int32_t>(
            8, 8, 10, dup_idx, data_types::i32, true, false, ScatterElementsUpdateOp::Reduction::MEAN,
            use_init, data_vals, {});
    }
}

// The row-reduce kernel must decline the configurations below: with the hint set the reference kernel
// stays selected and produces the same result as without the hint. Destination indices are unique, so
// the unhinted reference run serves as the oracle.
template <typename T_VAL>
void test_row_reduce_fallback(const tensor data_t,
                              const tensor idx_t,
                              const tensor upd_t,
                              const std::vector<int64_t>& idx,
                              int64_t axis,
                              bool with_activation,
                              ScatterElementsUpdateOp::Reduction mode = ScatterElementsUpdateOp::Reduction::SUM,
                              bool use_init_val = true) {
    auto& engine = get_test_engine();
    const auto val_type = ov::element::from<T_VAL>();

    auto data_mem = engine.allocate_memory({val_type, format::bfyx, data_t});
    auto idx_mem = engine.allocate_memory({data_types::i32, format::bfyx, idx_t});
    auto upd_mem = engine.allocate_memory({val_type, format::bfyx, upd_t});

    std::vector<T_VAL> data_vals(data_t.count());
    for (size_t i = 0; i < data_vals.size(); ++i)
        data_vals[i] = static_cast<T_VAL>(static_cast<int>(i % 7) - 3);
    std::vector<T_VAL> upd_vals(upd_t.count());
    for (size_t i = 0; i < upd_vals.size(); ++i)
        upd_vals[i] = static_cast<T_VAL>(static_cast<int>((i + 1) % 5) - 2);
    set_values(data_mem, data_vals);
    set_values(upd_mem, upd_vals);

    // One index per source row, repeated along every other dimension of the indices tensor.
    std::vector<int32_t> idx_vals(idx_t.count());
    if (axis == 0) {
        const size_t row_len = idx_vals.size() / idx.size();  // the source row is the batch dimension
        for (size_t r = 0; r < idx.size(); ++r)
            for (size_t j = 0; j < row_len; ++j)
                idx_vals[r * row_len + j] = static_cast<int32_t>(idx[r]);
    } else {
        const size_t reps = idx_vals.size() / idx.size();  // the source row is the feature dimension
        for (size_t k = 0; k < reps; ++k)
            for (size_t r = 0; r < idx.size(); ++r)
                idx_vals[k * idx.size() + r] = static_cast<int32_t>(idx[r]);
    }
    set_values(idx_mem, idx_vals);

    bool act1_fused = false;
    const auto run = [&](bool hint, bool fuse) {
        topology topology;
        topology.add(input_layout("data", data_mem->get_layout()));
        topology.add(input_layout("indices", idx_mem->get_layout()));
        topology.add(input_layout("updates", upd_mem->get_layout()));
        topology.add(scatter_elements_update("scatter",
                                             input_info("data"),
                                             input_info("indices"),
                                             input_info("updates"),
                                             axis,
                                             mode,
                                             use_init_val,
                                             hint));
        if (fuse) {
            topology.add(activation("act1", input_info("scatter"), activation_func::relu));
            // A network output is never fused, so the second activation keeps the first one fusible.
            topology.add(activation("act2", input_info("act1"), activation_func::abs));
        }

        auto cfg = get_test_default_config(engine);
        cfg.set_property(ov::intel_gpu::optimize_data(fuse));
        network network(engine, topology, cfg);
        network.set_input_data("data", data_mem);
        network.set_input_data("indices", idx_mem);
        network.set_input_data("updates", upd_mem);

        auto outputs = network.execute();
        // With the activations present the network output is act2, which is never fused; without
        // them it is scatter.
        const auto out_it = outputs.count("scatter") ? outputs.find("scatter") : outputs.find("act2");
        auto out_mem = out_it->second.get_memory();
        cldnn::mem_lock<T_VAL, mem_lock_type::read> out_ptr(out_mem, get_test_stream());
        std::vector<T_VAL> res(out_ptr.size());
        for (size_t i = 0; i < res.size(); ++i)
            res[i] = out_ptr[i];
        if (fuse) {
            // A fused activation is not executed as a primitive of its own.
            const auto ids = network.get_executed_primitive_ids();
            act1_fused = std::find(ids.begin(), ids.end(), "act1") == ids.end();
        }
        return std::make_pair(res, network.get_implementation_info("scatter"));
    };

    const auto ref_run = run(false, false);
    const auto hinted_run = run(true, with_activation);

    EXPECT_EQ(hinted_run.second.find("row_reduce"), std::string::npos) << hinted_run.second;
    if (with_activation) {
        // The very same layer does select the row-reduce kernel as soon as fusing is switched off, so
        // the fallback above is really caused by the fused activation.
        EXPECT_TRUE(act1_fused) << "the activation is not fused into the scatter kernel";
        EXPECT_NE(run(true, false).second.find("row_reduce"), std::string::npos);
    }

    ASSERT_EQ(ref_run.first.size(), hinted_run.first.size());
    size_t mismatch = 0, first = 0;
    for (size_t i = 0; i < ref_run.first.size(); ++i) {
        // The fused activations are relu followed by abs, which is the identity on the non-negative result.
        const T_VAL expected = with_activation ? std::max(static_cast<T_VAL>(0), ref_run.first[i])
                                               : ref_run.first[i];
        if (!(hinted_run.first[i] == expected) && mismatch++ == 0)
            first = i;
    }
    EXPECT_EQ(mismatch, 0u) << "at " << first
                            << ": hinted=" << hinted_run.first[first] << ", unhinted=" << ref_run.first[first];
}

TEST(scatter_elements_update_gpu_row_reduce, fallback_f32_values) {
    // The row-reduce kernel requires fp16 data and updates, so fp32 keeps the reference kernel.
    test_row_reduce_fallback<float>(tensor{8, 16, 1, 1}, tensor{5, 16, 1, 1}, tensor{5, 16, 1, 1},
                                    {0, 3, 7, 5, 1}, 0, false);
}

TEST(scatter_elements_update_gpu_row_reduce, fallback_feature_axis) {
    // Scatter along the feature axis of a bfyx tensor, indices uniform along the batch: the row-reduce
    // kernel implements the batch axis only, so the reference kernel is used.
    test_row_reduce_fallback<ov::float16>(tensor{4, 8, 1, 1}, tensor{4, 2, 1, 1}, tensor{4, 2, 1, 1},
                                          {0, 5}, 1, false);
}

TEST(scatter_elements_update_gpu_row_reduce, fallback_with_fused_activation) {
    // Fits rejects any layer with fused ops, so a fusible op behind the scatter forces the reference kernel
    // even though the shapes and the hint allow the row-reduce kernel.
    test_row_reduce_fallback<ov::float16>(tensor{8, 16, 1, 1}, tensor{5, 16, 1, 1}, tensor{5, 16, 1, 1},
                                          {0, 3, 7, 5, 1}, 0, true);
}

// Hint detection happens on the OpenVINO graph, so these cases build OpenVINO ops only.
static std::vector<int32_t> as_i32(const std::vector<int64_t>& values) {
    return std::vector<int32_t>(values.begin(), values.end());
}

static bool row_reduce_hint_for(const std::shared_ptr<ov::Node>& node, int64_t axis) {
    node->validate_and_infer_types();
    return ov::intel_gpu::has_uniform_indices_along_non_scatter_axes(node->output(0), axis);
}

static std::shared_ptr<ov::op::v3::Broadcast> make_v3_broadcast(const ov::PartialShape& src,
                                                               const std::vector<int64_t>& dst,
                                                               ov::op::BroadcastType mode) {
    auto param = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, src);
    auto target = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{dst.size()}, as_i32(dst));
    if (mode == ov::op::BroadcastType::EXPLICIT) {
        std::vector<int64_t> mapping(dst.size());
        for (size_t d = 0; d < mapping.size(); ++d)
            mapping[d] = static_cast<int64_t>(d);
        auto axes_mapping = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{mapping.size()}, as_i32(mapping));
        return std::make_shared<ov::op::v3::Broadcast>(param, target, axes_mapping, mode);
    }
    return std::make_shared<ov::op::v3::Broadcast>(param, target, mode);
}

TEST(scatter_elements_update_gpu_row_reduce_hint, numpy_broadcast_of_index_column) {
    // [N, 1] index column broadcast to [N, C] along the scatter axis 0.
    auto param = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{10, 1});
    auto target = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, std::vector<int32_t>{10, 4});

    auto v1_broadcast = std::make_shared<ov::op::v1::Broadcast>(
        param, target, ov::op::AutoBroadcastSpec(ov::op::AutoBroadcastType::NUMPY));
    EXPECT_TRUE(row_reduce_hint_for(v1_broadcast, 0));

    EXPECT_TRUE(row_reduce_hint_for(make_v3_broadcast({10, 1}, {10, 4}, ov::op::BroadcastType::NUMPY), 0));
    // The source has extent 1 on the scatter axis as well.
    EXPECT_TRUE(row_reduce_hint_for(make_v3_broadcast({1, 1}, {10, 4}, ov::op::BroadcastType::NUMPY), 0));
}

TEST(scatter_elements_update_gpu_row_reduce_hint, other_broadcast_modes) {
    EXPECT_TRUE(row_reduce_hint_for(make_v3_broadcast({10, 1}, {10, 4}, ov::op::BroadcastType::BIDIRECTIONAL), 0));
    EXPECT_TRUE(row_reduce_hint_for(make_v3_broadcast({10, 1}, {10, 4}, ov::op::BroadcastType::EXPLICIT), 0));

    // PDPD broadcast aligned at the scatter axis 0 keeps each index value uniform along the row.
    auto pdpd_param = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{10, 1});
    auto pdpd_target = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, std::vector<int32_t>{10, 4});
    auto pdpd_bcast = std::make_shared<ov::op::v3::Broadcast>(pdpd_param, pdpd_target, ov::op::BroadcastModeSpec(ov::op::BroadcastType::PDPD, 0));
    EXPECT_TRUE(row_reduce_hint_for(pdpd_bcast, 0));

    // Rank-expanding EXPLICIT broadcast: 1D [10] -> [10, 4] along axis 0.
    auto param_1d = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{10});
    auto target = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, std::vector<int32_t>{10, 4});
    auto axis_0 = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{1}, std::vector<int32_t>{0});
    auto bcast_1d = std::make_shared<ov::op::v3::Broadcast>(
        param_1d, target, axis_0, ov::op::BroadcastType::EXPLICIT);
    EXPECT_TRUE(row_reduce_hint_for(bcast_1d, 0));

    // Convert wrapping a Broadcast.
    auto bcast_i64 = make_v3_broadcast({10, 1}, {10, 4}, ov::op::BroadcastType::NUMPY);
    auto conv = std::make_shared<ov::op::v0::Convert>(bcast_i64, ov::element::i32);
    EXPECT_TRUE(row_reduce_hint_for(conv, 0));

    // Tile of [10, 1] with repeats [1, 4] -> [10, 4].
    auto param_col = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{10, 1});
    auto repeats = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, std::vector<int64_t>{1, 4});
    auto tile = std::make_shared<ov::op::v0::Tile>(param_col, repeats);
    EXPECT_TRUE(row_reduce_hint_for(tile, 0));
}

TEST(scatter_elements_update_gpu_row_reduce_hint, non_uniform_indices) {
    // The index value varies along the row, so the row-reduce kernel does not apply.
    EXPECT_FALSE(row_reduce_hint_for(make_v3_broadcast({1, 4}, {10, 4}, ov::op::BroadcastType::NUMPY), 0));
    // Rank-expanding EXPLICIT broadcast mapped to the column axis instead of the scatter axis.
    auto param_1d = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{4});
    auto target = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, std::vector<int32_t>{10, 4});
    auto axis_1 = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{1}, std::vector<int32_t>{1});
    auto bcast_col = std::make_shared<ov::op::v3::Broadcast>(
        param_1d, target, axis_1, ov::op::BroadcastType::EXPLICIT);
    EXPECT_FALSE(row_reduce_hint_for(bcast_col, 0));
    // PDPD broadcast starting at axis 1 maps [4, 1] onto the column axis instead of the scatter axis.
    auto pdpd_param = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{4, 1});
    auto pdpd_bcast = std::make_shared<ov::op::v3::Broadcast>(pdpd_param, target, ov::op::BroadcastModeSpec(ov::op::BroadcastType::PDPD, 1));
    EXPECT_FALSE(row_reduce_hint_for(pdpd_bcast, 0));
    // Tile of [1, 4] with repeats [10, 1] varies along the row.
    auto param_row = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{1, 4});
    auto repeats = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, std::vector<int64_t>{10, 1});
    auto tile_col = std::make_shared<ov::op::v0::Tile>(param_row, repeats);
    EXPECT_FALSE(row_reduce_hint_for(tile_col, 0));
    // Dynamic source shape: nothing can be concluded.
    EXPECT_FALSE(row_reduce_hint_for(
        make_v3_broadcast({ov::Dimension::dynamic(), 1}, {10, 4}, ov::op::BroadcastType::NUMPY), 0));

    auto param = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{10, 1});
    EXPECT_FALSE(ov::intel_gpu::has_uniform_indices_along_non_scatter_axes(param->output(0), 0));
}
}  // namespace
