// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include "common_test_utils/test_constants.hpp"
#include "internal_properties.hpp"
#include "openvino/core/type.hpp"
#include "openvino/core/type/float16.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convolution.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reduce_l1.hpp"
#include "openvino/op/reduce_l2.hpp"
#include "openvino/op/reduce_prod.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/runtime/exec_model_info.hpp"
#include "openvino/runtime/properties.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"
#include "utils/precision_support.h"

namespace ov::test {

// The f16 reductions with fixed inputs whose squares, partial sums or partial products leave the f16 range although
// the result does not, compared with the f32 reference: an inf or a NaN fails the comparison.
// - Whole: the f16 executor takes the reduced axes in both the planar and channels-last layouts; the reduction stays
//   one Reduce node (no decomposition of ReduceL2, no split of ReduceSum/ReduceProd), accumulated in f32 and rounded
//   once.
// - Decomposed: a ReduceL2 the f16 executor does not take whole is decomposed with the square and the sum in f32.
// - ReduceL1: kept whole (one Reduce node, no Abs) when the f16 executor takes it, decomposed into Abs and a ReduceSum
//   otherwise.
namespace {

enum class ReduceKind : uint8_t { L2, Sum, Prod, L1 };

enum class GraphKind : uint8_t {
    Reduce,             // Parameter -> Reduce(axes)
    ReduceOfReduce,     // Parameter -> Reduce(axes) -> Reduce(outerAxes): merged into one by ReduceMerge
    ReduceReluReduce,   // Parameter -> Reduce(axes) -> Relu -> Reduce(outerAxes): not merged
    ConvolutionReduce,  // Parameter -> 1x1 identity Convolution (channels-last on ARM) -> Reduce(axes)
};

enum class GraphCheck : uint8_t {
    None,
    F16Reduces,      // `reduces` Reduce nodes, all on the f16 executor
    F32Reduce,       // every Reduce on f32 tensors (the ReduceSum of a decomposed ReduceL2), none on the f16 executor
    F16ReducesOnly,  // as F16Reduces, and every Reduce reads the Parameter directly (no Abs of a decomposed ReduceL1)
    L1Decomposed,    // a Reduce reads the Parameter through another node (the Abs of a decomposed ReduceL1)
};

struct ReduceF16AccuracyCase {
    std::string name;
    GraphKind graph;
    ReduceKind kind;
    ov::Shape shape;
    std::vector<int64_t> axes;
    std::vector<int64_t> outerAxes;
    bool keepDims;
    std::vector<float> values;
    GraphCheck check;
    size_t reduces = 1;
    ov::element::Type modelPrecision = ov::element::f32;
    ov::element::Type inferencePrecision = ov::element::f16;
    bool exact = false;  // the outputs must equal the f32 reference exactly
};

// whether the first dim is dynamic, the Snippets mode
using ReduceF16AccuracyParams = std::tuple<ReduceF16AccuracyCase, bool, ov::intel_cpu::SnippetsMode>;

std::shared_ptr<ov::Node> makeReduce(ReduceKind kind,
                                     const ov::Output<ov::Node>& data,
                                     const std::vector<int64_t>& axes,
                                     bool keepDims) {
    const auto axesConst = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{axes.size()}, axes);
    switch (kind) {
    case ReduceKind::Sum:
        return std::make_shared<ov::op::v1::ReduceSum>(data, axesConst, keepDims);
    case ReduceKind::Prod:
        return std::make_shared<ov::op::v1::ReduceProd>(data, axesConst, keepDims);
    case ReduceKind::L1:
        return std::make_shared<ov::op::v4::ReduceL1>(data, axesConst, keepDims);
    case ReduceKind::L2:
    default:
        return std::make_shared<ov::op::v4::ReduceL2>(data, axesConst, keepDims);
    }
}

std::vector<float> repeat(float value, size_t count) {
    return std::vector<float>(count, value);
}

std::vector<float> concat(const std::vector<std::vector<float>>& parts) {
    std::vector<float> result;
    for (const auto& part : parts) {
        result.insert(result.end(), part.begin(), part.end());
    }
    return result;
}

// Exact in f16
std::vector<float> smallValues(size_t count) {
    std::vector<float> values(count);
    for (size_t i = 0; i < count; ++i) {
        values[i] = (static_cast<float>(i % 13) * 0.25F) - 1.5F;
    }
    return values;
}

class ReduceF16AccuracyCPUTest : public SubgraphBaseTest, public testing::WithParamInterface<ReduceF16AccuracyParams> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<ReduceF16AccuracyParams>& obj) {
        const auto& [c, dynamicBatch, snippets] = obj.param;
        std::ostringstream result;
        result << c.name << (dynamicBatch ? "_dynamicBatch" : "_static") << "_snippets=" << snippets;
        return result.str();
    }

protected:
    void SetUp() override {
        const auto& [c, dynamicBatch, snippets] = GetParam();
        testCase = c;
        snippetsMode = snippets;
        targetDevice = utils::DEVICE_CPU;
        configuration.insert({ov::hint::inference_precision.name(), c.inferencePrecision});
        configuration.insert(ov::intel_cpu::snippets_mode(snippets));
        abs_threshold = 1e-7;
        // one rounding to f16 (2^-11) of a result accumulated in f32
        rel_threshold = 1e-3;

        ov::PartialShape shape(c.shape);
        if (dynamicBatch) {
            shape[0] = ov::Dimension::dynamic();
        }
        init_input_shapes({InputShape{shape, {c.shape}}});
        auto input = std::make_shared<ov::op::v0::Parameter>(c.modelPrecision, inputDynamicShapes[0]);
        std::shared_ptr<ov::Node> output;
        switch (c.graph) {
        case GraphKind::Reduce:
            output = makeReduce(c.kind, input, c.axes, c.keepDims);
            break;
        case GraphKind::ReduceOfReduce:
            output = makeReduce(c.kind, makeReduce(c.kind, input, c.axes, c.keepDims), c.outerAxes, c.keepDims);
            break;
        case GraphKind::ReduceReluReduce:
            output = makeReduce(c.kind,
                                std::make_shared<ov::op::v0::Relu>(makeReduce(c.kind, input, c.axes, c.keepDims)),
                                c.outerAxes,
                                c.keepDims);
            break;
        case GraphKind::ConvolutionReduce: {
            const size_t channels = c.shape[1];
            std::vector<float> identity(channels * channels, 0.0F);
            for (size_t i = 0; i < channels; ++i) {
                identity[(i * channels) + i] = 1.0F;
            }
            const auto weights =
                ov::op::v0::Constant::create(c.modelPrecision, ov::Shape{channels, channels, 1, 1}, identity);
            const auto convolution = std::make_shared<ov::op::v1::Convolution>(input,
                                                                               weights,
                                                                               ov::Strides{1, 1},
                                                                               ov::CoordinateDiff{0, 0},
                                                                               ov::CoordinateDiff{0, 0},
                                                                               ov::Strides{1, 1});
            output = makeReduce(c.kind, convolution, c.axes, c.keepDims);
            break;
        }
        }
        function =
            std::make_shared<ov::Model>(ov::OutputVector{output}, ov::ParameterVector{input}, "ReduceF16Accuracy");
    }

    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        inputs.clear();
        const auto funcInput = function->input(0);
        ov::Tensor tensor(funcInput.get_element_type(), targetInputStaticShapes.front());
        ASSERT_EQ(tensor.get_size(), testCase.values.size());
        for (size_t i = 0; i < testCase.values.size(); ++i) {
            if (tensor.get_element_type() == ov::element::f16) {
                tensor.data<ov::float16>()[i] = ov::float16(testCase.values[i]);
            } else {
                tensor.data<float>()[i] = testCase.values[i];
            }
        }
        inputs.insert({funcInput.get_node_shared_ptr(), tensor});
    }

    void compare(const std::vector<ov::Tensor>& expected, const std::vector<ov::Tensor>& actual) override {
        const auto valueAt = [](const ov::Tensor& tensor, size_t i) {
            return tensor.get_element_type() == ov::element::f16
                       ? static_cast<float>(tensor.data<const ov::float16>()[i])
                       : tensor.data<const float>()[i];
        };
        // the references are finite: an inf or a NaN is an overflow of an f16 intermediate
        for (const auto& tensor : actual) {
            for (size_t i = 0; i < tensor.get_size(); ++i) {
                const float value = valueAt(tensor, i);
                ASSERT_TRUE(std::isfinite(value)) << "output " << i << " is " << value;
            }
        }
        if (testCase.exact) {
            ASSERT_EQ(expected.size(), actual.size());
            for (size_t t = 0; t < actual.size(); ++t) {
                ASSERT_EQ(expected[t].get_size(), actual[t].get_size());
                for (size_t i = 0; i < actual[t].get_size(); ++i) {
                    EXPECT_EQ(valueAt(actual[t], i), valueAt(expected[t], i)) << "output " << i;
                }
            }
        }
        SubgraphBaseTest::compare(expected, actual);
    }

    void validate() override {
        SubgraphBaseTest::validate();
        if (testCase.check == GraphCheck::None) {
            return;
        }
        const auto info = [](const std::shared_ptr<ov::Node>& node, const std::string& key) {
            return node->get_rt_info().at(key).as<std::string>();
        };
        // whether the input of `node` comes from the Parameter through Reorder and Convert nodes only
        const auto readsParameter = [&](const std::shared_ptr<ov::Node>& node) {
            auto producer = node->input_value(0).get_node_shared_ptr();
            while (!ov::is_type<ov::op::v0::Parameter>(producer)) {
                const auto type = info(producer, ov::exec_model_info::LAYER_TYPE);
                if ((type != "Reorder" && type != "Convert") || producer->get_input_size() == 0) {
                    return false;
                }
                producer = producer->input_value(0).get_node_shared_ptr();
            }
            return true;
        };
        size_t reduces = 0;
        size_t f16Reduces = 0;
        size_t f32Reduces = 0;
        size_t directReduces = 0;  // reading the Parameter directly
        for (const auto& node : compiledModel.get_runtime_model()->get_ordered_ops()) {
            if (ov::is_type<ov::op::v0::Parameter>(node) || info(node, ov::exec_model_info::LAYER_TYPE) != "Reduce") {
                continue;
            }
            ++reduces;
            directReduces += readsParameter(node) ? 1 : 0;
            const auto precision = info(node, ov::exec_model_info::OUTPUT_PRECISIONS);
            if (info(node, ov::exec_model_info::IMPL_TYPE) == "asimd_f16" && precision == "f16") {
                ++f16Reduces;
            }
            if (precision == "f32") {
                ++f32Reduces;
            }
        }
        if (testCase.check == GraphCheck::F16Reduces || testCase.check == GraphCheck::F16ReducesOnly) {
            // a decomposed ReduceL2 or a split reduction would add Reduce nodes, the decomposition on f32 tensors
            EXPECT_EQ(reduces, testCase.reduces);
            EXPECT_EQ(f16Reduces, testCase.reduces);
            // a decomposed ReduceL1 adds an Abs (an Eltwise or Math node) before one f16 ReduceSum; Snippets fuse the
            // precision Convert of the input into a Subgraph, which hides that path: the decomposition does not depend
            // on the Snippets mode, so the runs without Snippets check it
            if (testCase.check == GraphCheck::F16ReducesOnly && snippetsMode == ov::intel_cpu::SnippetsMode::DISABLE) {
                EXPECT_EQ(directReduces, reduces);
            }
        } else if (testCase.check == GraphCheck::L1Decomposed) {
            EXPECT_GT(reduces, 0U);
            if (snippetsMode == ov::intel_cpu::SnippetsMode::DISABLE) {
                EXPECT_LT(directReduces, reduces);
            }
        } else {  // F32Reduce
            EXPECT_GT(reduces, 0U);
            EXPECT_EQ(f32Reduces, reduces);
            EXPECT_EQ(f16Reduces, 0U);
        }
    }

private:
    ReduceF16AccuracyCase testCase;
    ov::intel_cpu::SnippetsMode snippetsMode = ov::intel_cpu::SnippetsMode::ENABLE;
};

TEST_P(ReduceF16AccuracyCPUTest, CompareWithRefs) {
    if (std::get<0>(GetParam()).inferencePrecision == ov::element::f16 &&
        !ov::intel_cpu::hasHardwareSupport(ov::element::f16)) {
        GTEST_SKIP() << "f16 inference precision is not supported on this platform";
    }
    run();
}

const float tiny = std::ldexp(1.0F, -13);  // its square, 2^-26, is below the smallest f16 subnormal (2^-24)

// An L2 near the f16 limit: sqrt(3 * 128^2 + 127.875^2 + 3^2) = 255.955; its sum of squares (65513) rounds to the
// largest f16 (65504), so it stays finite even when the squares are summed in f16
const auto nearF16LimitRows = concat({{128.0F, 128.0F, 128.0F, 127.875F, 3.0F}, repeat(0.0F, 5)});

// sqrt(4 * 128^2) = 256: the sum of squares (65536) is inf in f16 (65520 and above round to inf)
const auto sumOfSquaresOutOfF16Rows = concat({{128.0F, 128.0F, 128.0F, 128.0F, 0.0F}, repeat(0.0F, 5)});

// row norms sqrt(4 * 150^2) = 300 and sqrt(4 * 200^2) = 400 (finite in f16), norm sqrt(300^2 + 400^2) = 500; the
// squares (22500, 40000) are finite in f16, the row sums of squares (90000, 160000), the squares of the row norms
// (90000, 160000) and the sum of squares (250000) are inf
const std::vector<float> rowNormSquaresOutOfF16Rows =
    {150.0F, 150.0F, 150.0F, 150.0F, 0.0F, 200.0F, 200.0F, 200.0F, 200.0F, 0.0F};

// 2 x 8 matrices whose row and column partials leave the f16 range whichever axis is reduced first,
// while the total does not:
// - Prod: rows {2^14, 2^-14, 256 x 6} and {2^14, 2^-14, 2^-8 x 6}; row products 2^48 (inf) and 2^-48 (0), column
//   products 2^28 (inf), 2^-28 (0) and 1; inf * 0 is NaN in both orders, the product is 1
// - Sum: rows {40000, -40000, 30000 x 6} and {40000, -40000, -30000 x 5, -29984}; row sums 180000 and -179984 (inf,
//   -inf), column sums 80000, -80000 (inf, -inf), 0 and 16; inf - inf is NaN in both orders, the sum is 16
const auto prodRow0 = concat({{16384.0F, 1.0F / 16384}, repeat(256.0F, 6)});
const auto prodRow1 = concat({{16384.0F, 1.0F / 16384}, repeat(1.0F / 256, 6)});
const auto sumRow0 = concat({{40000.0F, -40000.0F}, repeat(30000.0F, 6)});
const auto sumRow1 = concat({{40000.0F, -40000.0F}, repeat(-30000.0F, 5), {-29984.0F}});

const std::vector<ReduceF16AccuracyCase> cases = {
    // L2(L2(x, [1]), [0]) is merged into L2(x, [0, 1]) (ReduceMerge), which the f16 executor takes whole
    {"L2OfL2_NearF16Limit",
     GraphKind::ReduceOfReduce,
     ReduceKind::L2,
     {2, 5},
     {1},
     {0},
     true,
     nearF16LimitRows,
     GraphCheck::F16Reduces},
    {"L2OfL2_KeepDims",
     GraphKind::ReduceOfReduce,
     ReduceKind::L2,
     {2, 5},
     {1},
     {0},
     true,
     sumOfSquaresOutOfF16Rows,
     GraphCheck::F16Reduces},
    {"L2OfL2_DropDims",
     GraphKind::ReduceOfReduce,
     ReduceKind::L2,
     {2, 5},
     {1},
     {0},
     false,
     sumOfSquaresOutOfF16Rows,
     GraphCheck::F16Reduces},
    {"L2OfL2_RowNormSquaresOutOfF16",
     GraphKind::ReduceOfReduce,
     ReduceKind::L2,
     {2, 5},
     {1},
     {0},
     true,
     rowNormSquaresOutOfF16Rows,
     GraphCheck::F16Reduces},
    // not merged: the inner L2 rounds 255.955 to 256 in f16, the outer one squares it in f32
    {"L2ReluL2",
     GraphKind::ReduceReluReduce,
     ReduceKind::L2,
     {2, 5},
     {1},
     {0},
     true,
     nearF16LimitRows,
     GraphCheck::F16Reduces,
     2},
    // not merged: the inner L2s store 300 and 400 in f16, the outer one squares them in f32
    {"L2ReluL2_RowNormSquaresOutOfF16",
     GraphKind::ReduceReluReduce,
     ReduceKind::L2,
     {2, 5},
     {1},
     {0},
     true,
     rowNormSquaresOutOfF16Rows,
     GraphCheck::F16Reduces,
     2},
    // 256^2 is above the largest f16, (2^-13)^2 below the smallest one: 256 and 2^-12
    {"L2_SquaresOutOfF16",
     GraphKind::Reduce,
     ReduceKind::L2,
     {2, 4},
     {1},
     {},
     true,
     concat({{256.0F, 0.0F, 0.0F, 0.0F}, repeat(tiny, 4)}),
     GraphCheck::F16Reduces,
     1,
     ov::element::f32,
     ov::element::f16,
     true},
    // the row and the column products leave the f16 range, the product (1) does not; in any order of the axes
    {"Prod_Rank2_01",
     GraphKind::Reduce,
     ReduceKind::Prod,
     {2, 8},
     {0, 1},
     {},
     true,
     concat({prodRow0, prodRow1}),
     GraphCheck::F16Reduces,
     1,
     ov::element::f32,
     ov::element::f16,
     true},
    {"Prod_Rank2_10",
     GraphKind::Reduce,
     ReduceKind::Prod,
     {2, 8},
     {1, 0},
     {},
     true,
     concat({prodRow0, prodRow1}),
     GraphCheck::F16Reduces,
     1,
     ov::element::f32,
     ov::element::f16,
     true},
    {"Prod_Rank4_23",
     GraphKind::Reduce,
     ReduceKind::Prod,
     {2, 1, 2, 8},
     {2, 3},
     {},
     true,
     concat({prodRow0, prodRow1, prodRow1, prodRow0}),
     GraphCheck::F16Reduces,
     1,
     ov::element::f32,
     ov::element::f16,
     true},
    // split into single-axis reductions, it gives NaN (column products 2^32, inf, and 2^-32, 0); the product is
    // exactly 1
    {"Prod_Rank2_Columns",
     GraphKind::Reduce,
     ReduceKind::Prod,
     {4, 2},
     {0, 1},
     {},
     true,
     concat({{256.0F, 1.0F / 256}, {256.0F, 1.0F / 256}, {256.0F, 1.0F / 256}, {256.0F, 1.0F / 256}}),
     GraphCheck::F16Reduces,
     1,
     ov::element::f32,
     ov::element::f16,
     true},
    // the row and the column sums leave the f16 range, the sum (16) does not; in any order of the axes
    {"Sum_Rank2_01",
     GraphKind::Reduce,
     ReduceKind::Sum,
     {2, 8},
     {0, 1},
     {},
     true,
     concat({sumRow0, sumRow1}),
     GraphCheck::F16Reduces,
     1,
     ov::element::f32,
     ov::element::f16,
     true},
    {"Sum_Rank2_10",
     GraphKind::Reduce,
     ReduceKind::Sum,
     {2, 8},
     {1, 0},
     {},
     true,
     concat({sumRow0, sumRow1}),
     GraphCheck::F16Reduces,
     1,
     ov::element::f32,
     ov::element::f16,
     true},
    {"Sum_Rank4_23",
     GraphKind::Reduce,
     ReduceKind::Sum,
     {2, 1, 2, 8},
     {2, 3},
     {},
     true,
     concat({sumRow0, sumRow1, sumRow1, sumRow0}),
     GraphCheck::F16Reduces,
     1,
     ov::element::f32,
     ov::element::f16,
     true},
    // a channels-last producer: H, W adjacent in both layouts (whole); C, H adjacent in the planar layout only (L2
    // decomposed, Sum split into single-axis reductions)
    {"Convolution_L2_23",
     GraphKind::ConvolutionReduce,
     ReduceKind::L2,
     {1, 8, 4, 4},
     {2, 3},
     {},
     true,
     smallValues(128),
     GraphCheck::F16Reduces},
    {"Convolution_Sum_23",
     GraphKind::ConvolutionReduce,
     ReduceKind::Sum,
     {1, 8, 4, 4},
     {2, 3},
     {},
     true,
     smallValues(128),
     GraphCheck::F16Reduces},
    {"Convolution_L2_12",
     GraphKind::ConvolutionReduce,
     ReduceKind::L2,
     {1, 8, 4, 4},
     {1, 2},
     {},
     true,
     smallValues(128),
     GraphCheck::F32Reduce},
    {"Convolution_Sum_12",
     GraphKind::ConvolutionReduce,
     ReduceKind::Sum,
     {1, 8, 4, 4},
     {1, 2},
     {},
     true,
     smallValues(128),
     GraphCheck::F16Reduces,
     2},
    // ReduceL1 over axes the f16 executor takes in both layouts: one Reduce node, no Abs
    {"L1_Whole",
     GraphKind::Reduce,
     ReduceKind::L1,
     {2, 8},
     {1},
     {},
     true,
     smallValues(16),
     GraphCheck::F16ReducesOnly,
     1,
     ov::element::f32,
     ov::element::f16,
     true},
    {"L1_Rank4_23",
     GraphKind::Reduce,
     ReduceKind::L1,
     {2, 2, 1, 5},
     {2, 3},
     {},
     true,
     smallValues(20),
     GraphCheck::F16ReducesOnly,
     1,
     ov::element::f32,
     ov::element::f16,
     true},
    // L1(L1(x, [1]), [0]) is merged into L1(x, [0, 1]) (ReduceMerge), kept whole
    {"L1OfL1_KeepDims",
     GraphKind::ReduceOfReduce,
     ReduceKind::L1,
     {2, 5},
     {1},
     {0},
     true,
     smallValues(10),
     GraphCheck::F16ReducesOnly},
    {"L1OfL1_DropDims",
     GraphKind::ReduceOfReduce,
     ReduceKind::L1,
     {2, 5},
     {1},
     {0},
     false,
     smallValues(10),
     GraphCheck::F16ReducesOnly},
    // N and W are not adjacent in the planar layout (C between): decomposed into Abs and a ReduceSum
    {"L1_NotAdjacent",
     GraphKind::Reduce,
     ReduceKind::L1,
     {2, 2, 1, 5},
     {0, 3},
     {},
     true,
     smallValues(20),
     GraphCheck::L1Decomposed,
     1,
     ov::element::f32,
     ov::element::f16,
     true},
    // an f16 model under an f32 inference precision: its f16 ReduceL2 becomes f32 and is decomposed as usual
    {"F16Model_F32Precision_L2_03",
     GraphKind::Reduce,
     ReduceKind::L2,
     {2, 2, 1, 5},
     {0, 3},
     {},
     true,
     smallValues(20),
     GraphCheck::F32Reduce,
     1,
     ov::element::f16,
     ov::element::f32},
    {"F16Model_F32Precision_L2_23",
     GraphKind::Reduce,
     ReduceKind::L2,
     {2, 2, 1, 5},
     {2, 3},
     {},
     true,
     smallValues(20),
     GraphCheck::F32Reduce,
     1,
     ov::element::f16,
     ov::element::f32},
    // the same for ReduceL1: decomposed into Abs and a ReduceSum (the f16 executor does not take f32)
    {"F16Model_F32Precision_L1_23",
     GraphKind::Reduce,
     ReduceKind::L1,
     {2, 2, 1, 5},
     {2, 3},
     {},
     true,
     smallValues(20),
     GraphCheck::L1Decomposed,
     1,
     ov::element::f16,
     ov::element::f32},
};

INSTANTIATE_TEST_SUITE_P(smoke_ReduceF16Accuracy,
                         ReduceF16AccuracyCPUTest,
                         testing::Combine(testing::ValuesIn(cases),
                                          testing::Bool(),
                                          testing::Values(ov::intel_cpu::SnippetsMode::ENABLE,
                                                          ov::intel_cpu::SnippetsMode::DISABLE)),
                         ReduceF16AccuracyCPUTest::getTestCaseName);

// ReduceL2 over N and W, not adjacent in the planar layout (C between): decomposed. An f16 store of the squares only
// exists when Snippets keep the Power apart from the Convert to f32 (static shapes, Snippets enabled): with Snippets
// disabled or a dynamic batch, the Power and the Convert fuse into one node computing in f32, so only the static
// Snippets-enabled variant can fail with the square in f16.
const std::vector<ReduceF16AccuracyCase> notAdjacentCases = {
    // merged into L2(x, [0, 3])
    {"L2OfL2_NotAdjacent",
     GraphKind::ReduceOfReduce,
     ReduceKind::L2,
     {2, 2, 1, 5},
     {3},
     {0},
     true,
     concat({nearF16LimitRows, repeat(0.0F, 10)}),
     GraphCheck::F32Reduce},
    // the values of L2_SquaresOutOfF16 over N and W of [2, 2, 1, 2] (channel 0: 256, 0, 0, 0; channel 1: four 2^-13)
    {"L2_SquaresOutOfF16_NotAdjacent",
     GraphKind::Reduce,
     ReduceKind::L2,
     {2, 2, 1, 2},
     {0, 3},
     {},
     true,
     {256.0F, 0.0F, tiny, tiny, 0.0F, 0.0F, tiny, tiny},
     GraphCheck::F32Reduce},
};

INSTANTIATE_TEST_SUITE_P(smoke_ReduceF16Accuracy_NotAdjacent,
                         ReduceF16AccuracyCPUTest,
                         testing::Combine(testing::ValuesIn(notAdjacentCases),
                                          testing::Values(false),
                                          testing::Values(ov::intel_cpu::SnippetsMode::ENABLE)),
                         ReduceF16AccuracyCPUTest::getTestCaseName);

}  // namespace
}  // namespace ov::test
