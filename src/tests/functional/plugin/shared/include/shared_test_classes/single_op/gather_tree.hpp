// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <tuple>
#include <string>
#include <vector>

#include "common_test_utils/test_enums.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"

namespace ov {
namespace test {
using GatherTreeParamsTuple = typename std::tuple<
        ov::Shape,                         // Input tensors shape
        ov::test::utils::InputLayerType,   // Secondary input type
        ov::element::Type,                 // Model type
        std::string>;                      // Device name

class GatherTreeLayerTest : public testing::WithParamInterface<GatherTreeParamsTuple>,
                        virtual public ov::test::SubgraphBaseTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<GatherTreeParamsTuple> &obj);

protected:
    void SetUp() override;
};

// Infers once with every max_seq_len set to MAX_TIME, then sets max_seq_len of every other batch to 0 and infers again
// with the same request. Beams of those batches have no decoded steps and must be end_token at all time steps.
// Requires InputLayerType::PARAMETER.
class GatherTreeZeroSeqLenLayerTest : public GatherTreeLayerTest {
protected:
    void SetUp() override;
    void run_with_reused_request();

private:
    void infer_and_compare();
};
} // namespace test
} // namespace ov
