// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "common_test_utils/ov_tensor_utils.hpp"
#include "common_test_utils/node_builders/constant.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/floor_mod.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/gather_nd.hpp"
#include "openvino/op/grn.hpp"
#include "openvino/op/softmax.hpp"
#include "openvino/runtime/exec_model_info.hpp"
#include "openvino/runtime/system_conf.hpp"
#include "openvino/op/mvn.hpp"
#include "openvino/op/normalize_l2.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/transpose.hpp"

namespace ov {
namespace test {
//  These tests are designed for correctness of reshape's in-place implementation.
/*
 * Case 1:
 * Subgraph
 *
 *         params[0]   params[1]
 *             |          |
 * constant  shapeOf     /
 *      \      |        /
 *       broadcast     /
 *            \       /
 *             \     /
 *             reshape
 *                |
 *              result
 *

 *
 *  Due to non-const target shape parameter (params[1]), reshape node
 *  is non-constant node even though the input tensor is constant node.
 *
 *  some logic protecting constant data from being corrupted by
 *  the in-place consumer may breaks the in-place assumption, and reshape
 *  should be able to handle this case correctly.
 */

class InPlaceReshapeFromConstantCheck : public SubgraphBaseTest {
protected:
    void SetUp() override {
        const auto rtPrc = ov::element::f32;
        const ov::Shape inpShape = {21660, 4};
        const ov::Shape secShape = {4};
        targetStaticShapes = {{inpShape, secShape}};
        targetDevice = ov::test::utils::DEVICE_CPU;
        ov::ParameterVector params{std::make_shared<ov::op::v0::Parameter>(rtPrc, inpShape),
                                   std::make_shared<ov::op::v0::Parameter>(ov::element::i32, secShape)};
        auto shape = std::make_shared<ov::op::v3::ShapeOf>(params[0]);
        auto c = std::make_shared<ov::op::v0::Constant>(rtPrc, ov::Shape{}, std::vector<float>{1.0f});
        auto broadcast = std::make_shared<ov::op::v3::Broadcast>(c, shape);
        auto reshape = std::make_shared<ov::op::v1::Reshape>(broadcast, params[1], false);
        ov::ResultVector results{std::make_shared<ov::op::v0::Result>(reshape->output(0))};
        function = std::make_shared<ov::Model>(results, params, "reshape_check");
    }
    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        inputs.clear();
        const auto& funcInputs = function->inputs();
        for (size_t i = 0; i < funcInputs.size(); ++i) {
            const auto& funcInput = funcInputs[i];
            ov::Tensor tensor;
            if (i == 1) {
                tensor = ov::Tensor{ov::element::i32, targetInputStaticShapes[i]};
                auto inputData = tensor.data<ov::element_type_traits<ov::element::i32>::value_type>();
                const std::vector<unsigned> data = {38, 38, 15, 4};
                for (size_t j = 0lu; j < data.size(); ++j) {
                    inputData[j] = data[j];
                }
            } else {
                if (funcInput.get_element_type().is_real()) {
                    ov::test::utils::InputGenerateData in_data;
                    in_data.start_from = 0;
                    in_data.range = 10;
                    in_data.resolution = 1000;
                    tensor = utils::create_and_fill_tensor(funcInput.get_element_type(), targetInputStaticShapes[i], in_data);
                } else {
                    tensor = utils::create_and_fill_tensor(funcInput.get_element_type(), targetInputStaticShapes[i]);
                }
            }
            inputs.insert({funcInput.get_node_shared_ptr(), tensor});
        }
    }
};

TEST_F(InPlaceReshapeFromConstantCheck, smoke_CPU_InPlaceReshapeFromConstantCheck) {
    run();
}

/* Case 2:
 * Subgraph
 *
 *         params[0]   params[1]
 *                \     /
 *                 \   /
 *                  add---reshape2---result2
 *                   |
 *                reshape1
 *                   |
 *                  MVN
 *                   |
 *                result1
 *
 *  The same memory is shared between the `result2` input and `MVN` output. The CPU graph inplace memory conflict
 *  resolution logic must prevent `result2` data being rewritten by the MVN node.
 */

class InPlaceReshapeShareInputCheck : public SubgraphBaseTest {
protected:
    void SetUp() override {
        const auto rtPrc = ov::element::f32;
        const ov::Shape inpShape = {1, 16, 16};
        targetStaticShapes = {{inpShape, inpShape}};
        targetDevice = ov::test::utils::DEVICE_CPU;
        ov::ParameterVector params{std::make_shared<ov::op::v0::Parameter>(rtPrc, inpShape),
                                   std::make_shared<ov::op::v0::Parameter>(rtPrc, inpShape)};

        auto add = std::make_shared<ov::op::v1::Add>(params[0], params[1]);
        std::vector<int> newShape1 = {1, 1, 16, 16};
        auto targetShape1 = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{4}, newShape1);
        auto reshape1 = std::make_shared<ov::op::v1::Reshape>(add, targetShape1, false);
        auto mvn = std::make_shared<ov::op::v6::MVN>(reshape1,
                                                     ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, {2, 3}),
                                                     true,
                                                     0.1,
                                                     ov::op::MVNEpsMode::INSIDE_SQRT);
        auto res1 = std::make_shared<ov::op::v0::Result>(mvn);

        std::vector<int> newShape2 = {1, 4, 8, 8};
        auto targetShape2 = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{4}, newShape2);
        auto reshape2 = std::make_shared<ov::op::v1::Reshape>(add, targetShape2, false);

        auto res2 = std::make_shared<ov::op::v0::Result>(reshape2);

        function = std::make_shared<ov::Model>(ov::ResultVector{res1, res2}, params, "reshape_share_input_check");
    }
};

TEST_F(InPlaceReshapeShareInputCheck, smoke_CPU_InPlaceReshapeShareInputCheck) {
    run();
}

/* Case 3:
 * Subgraph
 *
 *        constant   constant
 *              \     /
 *              GatherND
 *                 |
 *             Transpose          (converted to an in-place Reshape on CPU)
 *              /      \
 *    param    /      Reshape
 *        \   /          |
 *       Gather       <writer>    (FloorMod / Add / NormalizeL2 / GRN, constant writer)
 *          |            |
 *       Convert      Reshape
 *          |            |     param
 *          |          Gather <--'
 *          |            |
 *          |         Convert
 *           \          /
 *             Concat         (reader first, so it gets the lower exec index)
 *               |
 *             result
 *
 *  Everything except the two Gathers is constant, so the writer runs once in
 *  compile_model, before any non-constant node. The first Gather has a lower exec index
 *  than the writer, but it actually runs later and reads the same buffer, so the writer
 *  must not run in place on its constant input.
 *  With 2 streams, each stream sets up its own graph on the same cached constant
 *  buffer, so an in-place writer would apply its op twice (Add: 0.5 -> 1.5 -> 2.5).
 *  NormalizeL2 (eps 1) and GRN (bias 1) also change on a second run. FloorMod does not,
 *  so its 2-stream case only checks that nothing else breaks.
 *  See https://github.com/openvinotoolkit/openvino/issues/40894
 *  and https://github.com/openvinotoolkit/openvino/issues/41269
 */

enum class ConstInPlaceWriter { FloorModI32, AddF32, NormalizeL2F32, GRNF32 };
using ConstInPlaceWriterParams = std::tuple<ConstInPlaceWriter, int32_t>;  // writer, number of streams

class ConstantInPlaceWriterBeforeReaderCheck : public testing::WithParamInterface<ConstInPlaceWriterParams>,
                                               public SubgraphBaseTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<ConstInPlaceWriterParams>& obj) {
        const auto& [writerType, numStreams] = obj.param;
        std::string name;
        switch (writerType) {
        case ConstInPlaceWriter::FloorModI32:
            name = "FloorMod_i32";
            break;
        case ConstInPlaceWriter::AddF32:
            name = "Add_f32";
            break;
        case ConstInPlaceWriter::NormalizeL2F32:
            name = "NormalizeL2_f32";
            break;
        case ConstInPlaceWriter::GRNF32:
            name = "GRN_f32";
            break;
        }
        return name + "_streams_" + std::to_string(numStreams);
    }

protected:
    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_CPU;
        configuration.insert({ov::hint::inference_precision.name(), ov::element::f32});
        const ov::Shape idxShape = {1};
        targetStaticShapes = {{idxShape}};

        const auto& [writerType, numStreams] = GetParam();
        configuration.insert(ov::num_streams(numStreams));
        const bool isInt = writerType == ConstInPlaceWriter::FloorModI32;
        const auto prc = isInt ? ov::element::i64 : ov::element::f32;

        auto param = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, idxShape);
        auto base = isInt ? ov::op::v0::Constant::create(prc, ov::Shape{1}, {-3})
                          : ov::op::v0::Constant::create(prc, ov::Shape{1}, {0.5f});
        auto indices =
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{128, 1, 1}, std::vector<int64_t>(128, 0));
        auto gatherND = std::make_shared<ov::op::v8::GatherND>(base, indices);  // [128, 1]
        auto order = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, {1, 0});
        auto transpose = std::make_shared<ov::op::v1::Transpose>(gatherND, order);  // [1, 128]
        auto axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {1});

        // Non-constant reader of the Transpose output.
        auto reader =
            std::make_shared<ov::op::v0::Convert>(std::make_shared<ov::op::v8::Gather>(transpose, param, axis),
                                                  ov::element::f32);

        // Constant in-place writer on a Reshape of the same buffer.
        const std::vector<int64_t> writerShape = (writerType == ConstInPlaceWriter::NormalizeL2F32 || writerType == ConstInPlaceWriter::GRNF32)
                                                     ? std::vector<int64_t>{1, 2, 8, 8}
                                                     : std::vector<int64_t>{8, 16};
        auto reshape = std::make_shared<ov::op::v1::Reshape>(
            transpose,
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{writerShape.size()}, writerShape),
            false);
        std::shared_ptr<ov::Node> writer;
        switch (writerType) {
        case ConstInPlaceWriter::FloorModI32:
            writer =
                std::make_shared<ov::op::v1::FloorMod>(reshape, ov::op::v0::Constant::create(prc, ov::Shape{}, {4}));
            break;
        case ConstInPlaceWriter::AddF32:
            writer = std::make_shared<ov::op::v1::Add>(reshape, ov::op::v0::Constant::create(prc, ov::Shape{}, {1.0f}));
            break;
        case ConstInPlaceWriter::NormalizeL2F32:
            writer = std::make_shared<ov::op::v0::NormalizeL2>(
                reshape,
                ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1}),
                1.0f,
                ov::op::EpsMode::ADD);
            break;
        case ConstInPlaceWriter::GRNF32:
            writer = std::make_shared<ov::op::v0::GRN>(reshape, 1.0f);
            break;
        }
        auto flat = std::make_shared<ov::op::v1::Reshape>(
            writer,
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, {1, 128}),
            false);
        auto writerOut = std::make_shared<ov::op::v0::Convert>(std::make_shared<ov::op::v8::Gather>(flat, param, axis),
                                                               ov::element::f32);

        // The reader goes first, so it gets the lower exec index.
        auto concat = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{reader, writerOut}, 1);
        function = std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(concat)},
                                               ov::ParameterVector{param},
                                               "constant_inplace_writer_before_reader_check");
    }
    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        inputs.clear();
        // Random values would mostly be out of range for Gather, so use a fixed valid index.
        ov::Tensor tensor{ov::element::i64, targetInputStaticShapes[0]};
        tensor.data<int64_t>()[0] = 0;
        inputs.insert({function->inputs()[0].get_node_shared_ptr(), tensor});
    }
};

TEST_P(ConstantInPlaceWriterBeforeReaderCheck, CompareWithRefs) {
    run();
    // Add_f32 is meant to test Subgraph::canBeInPlace(). Snippets need AVX2 on x86, so
    // check there that the writer really compiled as a Subgraph.
    const auto writerType = std::get<0>(GetParam());
    if (writerType == ConstInPlaceWriter::AddF32 && ov::with_cpu_x86_avx2()) {
        size_t subgraphs = 0;
        for (const auto& node : compiledModel.get_runtime_model()->get_ops()) {
            const auto& rtInfo = node->get_rt_info();
            const auto it = rtInfo.find(ov::exec_model_info::LAYER_TYPE);
            if (it != rtInfo.end() && it->second.as<std::string>() == "Subgraph") {
                subgraphs++;
            }
        }
        ASSERT_GT(subgraphs, 0u) << "Add_f32 writer did not compile as a Subgraph";
    }
}

INSTANTIATE_TEST_SUITE_P(smoke_CPU_ConstantInPlaceWriterBeforeReader,
                         ConstantInPlaceWriterBeforeReaderCheck,
                         ::testing::Combine(::testing::Values(ConstInPlaceWriter::FloorModI32,
                                                              ConstInPlaceWriter::AddF32,
                                                              ConstInPlaceWriter::NormalizeL2F32,
ConstInPlaceWriter::GRNF32),
                                            ::testing::Values(1, 2)),
                         ConstantInPlaceWriterBeforeReaderCheck::getTestCaseName);


/* Case 4:
 * Softmax has no in-place check of its own, so it goes through Node::canBeInPlace().
 *
 *      constant   constant
 *            \     /
 *           GatherND
 *              |
 *          Transpose       (converted to an in-place Reshape on CPU)
 *              |
 *           Reshape
 *              |
 *           Softmax        (constant writer)
 *              |
 *           Reshape    param
 *              |      /
 *            Gather
 *              |
 *            result
 *
 *  With 2 streams, an in-place Softmax would run once per stream on the same cached buffer,
 *  giving softmax(softmax(x)). That differs from softmax(x) because x is not uniform.
 *  The 1-stream case is a control: with one stream the result is correct either way.
 */
class ConstantInPlaceSoftmaxCheck : public testing::WithParamInterface<int32_t>, public SubgraphBaseTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<int32_t>& obj) {
        return "streams_" + std::to_string(obj.param);
    }

protected:
    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_CPU;
        configuration.insert({ov::hint::inference_precision.name(), ov::element::f32});
        configuration.insert(ov::num_streams(GetParam()));
        const ov::Shape idxShape = {1};
        targetStaticShapes = {{idxShape}};

        auto param = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, idxShape);
        auto base = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{2}, {0.5f, 2.0f});
        std::vector<int64_t> idx(128);
        for (size_t i = 0; i < idx.size(); i++) {
            idx[i] = static_cast<int64_t>(i % 2);
        }
        auto indices = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{128, 1, 1}, idx);
        auto gatherND = std::make_shared<ov::op::v8::GatherND>(base, indices);  // [128, 1]
        auto order = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, {1, 0});
        auto transpose = std::make_shared<ov::op::v1::Transpose>(gatherND, order);  // [1, 128]
        auto reshape = std::make_shared<ov::op::v1::Reshape>(
            transpose,
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, {8, 16}),
            false);
        auto softmax = std::make_shared<ov::op::v8::Softmax>(reshape, 1);
        auto flat = std::make_shared<ov::op::v1::Reshape>(
            softmax,
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, {1, 128}),
            false);
        auto axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {1});
        auto gather = std::make_shared<ov::op::v8::Gather>(flat, param, axis);
        function = std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(gather)},
                                               ov::ParameterVector{param},
                                               "constant_inplace_softmax_check");
    }
    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        inputs.clear();
        ov::Tensor tensor{ov::element::i64, targetInputStaticShapes[0]};
        tensor.data<int64_t>()[0] = 0;
        inputs.insert({function->inputs()[0].get_node_shared_ptr(), tensor});
    }
};

TEST_P(ConstantInPlaceSoftmaxCheck, CompareWithRefs) {
    run();
}

INSTANTIATE_TEST_SUITE_P(smoke_CPU_ConstantInPlaceSoftmax,
                         ConstantInPlaceSoftmaxCheck,
                         ::testing::Values(1, 2),
                         ConstantInPlaceSoftmaxCheck::getTestCaseName);

}  // namespace test
}  // namespace ov
