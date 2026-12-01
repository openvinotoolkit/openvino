// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "shared_test_classes/base/ov_subgraph.hpp"
#include "utils/cpu_test_utils.hpp"
#include "common_test_utils/ov_tensor_utils.hpp"
#include "utils/fusing_test_utils.hpp"

using namespace CPUTestUtils;
using namespace ov::test;

namespace ov {
namespace test {

typedef std::tuple<std::vector<int>,         // Axis to reduce order
                   ov::test::utils::OpType,  // Scalar or vector type axis
                   bool,                     // Keep dims
                   utils::ReductionType,     // Reduce operation type
                   ElementType,              // Net precision
                   ElementType,              // Input precision
                   ElementType,              // Output precision
                   std::vector<InputShape>   // Input shapes
                   >
    basicReduceParams;

typedef std::tuple<
        basicReduceParams,
        CPUSpecificParams,
        fusingSpecificParams,
        std::map<std::string, ov::element::Type>> ReduceLayerCPUTestParamSet;

class ReduceCPULayerTest : public testing::WithParamInterface<ReduceLayerCPUTestParamSet>,
                           virtual public SubgraphBaseTest, public CpuTestWithFusing {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<ReduceLayerCPUTestParamSet>& obj);
protected:
    void SetUp() override;
    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override;

    utils::ReductionType reductionType;

private:
    ElementType netPrecision;
};

namespace Reduce {

class ReduceNaNLayerTest : public ReduceCPULayerTest {
protected:
    void runAndCheck();
    void generate_inputs(const std::vector<ov::Shape>& shapes) override;
    void compare(const std::vector<ov::Tensor>& expected, const std::vector<ov::Tensor>& actual) override;
};

class ReduceNonFiniteLayerTest : public ReduceNaNLayerTest {
protected:
    void generate_inputs(const std::vector<ov::Shape>& shapes) override;

private:
    bool isMin() const;
};

// f32 Reduce case with keep_dims=true, used by the NaN / non-finite tests.
ReduceLayerCPUTestParamSet reduceNaNParams(utils::ReductionType type,
                                           const ov::Shape& shape,
                                           const std::vector<int>& axes,
                                           const std::vector<cpu_memory_format_t>& formats,
                                           const std::string& impl);

const std::vector<bool>& keepDims();
const std::vector<std::vector<int>>& axes();
const std::vector<std::vector<int>>& axesND();
const std::vector<ov::test::utils::OpType>& opTypes();
const std::vector<utils::ReductionType>& reductionTypes();
const std::vector<utils::ReductionType>& reductionTypesArithmetic();
const std::vector<utils::ReductionType>& reductionTypesCompare();
const std::vector<ElementType>& inpOutPrc();
const std::vector<std::map<std::string, ov::element::Type>> additionalConfig();
const std::vector<std::map<std::string, ov::element::Type>> additionalConfigFP32();
const std::vector<utils::ReductionType>& reductionTypesInt32();
const std::vector<utils::ReductionType>& reductionTypesNativeInt32();

}  // namespace Reduce
}  // namespace test
}  // namespace ov
