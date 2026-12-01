// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <string>
#include <tuple>
#include <vector>

#include "shared_test_classes/base/ov_subgraph.hpp"

namespace ov::test {

class ActivationsScalingTestBase : virtual public SubgraphBaseTest {
protected:
    // f16 inference with the given scale factor
    void init_config(const std::string& device, float scale_factor);
    // compiles the model into a cache directory, then runs the model imported from it
    void run_cached();

    float m_scale_factor = 0.F;
};

// scale factor, whether the RMS norms have gamma, device
using ActivationsScalingResidualRMSParams = std::tuple<float, bool, std::string>;

class ActivationsScalingResidualRMS : public testing::WithParamInterface<ActivationsScalingResidualRMSParams>,
                                      public ActivationsScalingTestBase {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<ActivationsScalingResidualRMSParams>& obj);

protected:
    void SetUp() override;
    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override;
};

// input shape, weights shapes, device
using ActivationsScalingQKVParams = std::tuple<InputShape, std::vector<ov::Shape>, std::string>;

class ActivationsScalingQKV : public testing::WithParamInterface<ActivationsScalingQKVParams>,
                              public ActivationsScalingTestBase {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<ActivationsScalingQKVParams>& obj);

protected:
    void SetUp() override;
    void validate() override;
};

class ActivationsScalingFeatureAxisRMS : public testing::WithParamInterface<std::string>,
                                         public ActivationsScalingTestBase {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<std::string>& obj);

protected:
    void SetUp() override;
    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override;
};

class ActivationsScalingF32Norm : public testing::WithParamInterface<std::string>, public ActivationsScalingTestBase {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<std::string>& obj);

protected:
    void SetUp() override;
    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override;
};

class ActivationsScalingFakeQuantizeSDPA : public testing::WithParamInterface<std::string>,
                                           public ActivationsScalingTestBase {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<std::string>& obj);

protected:
    void SetUp() override;
    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override;
};

}  // namespace ov::test
