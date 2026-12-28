// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <functional>
#include <memory>
#include <ostream>
#include <string>
#include <tuple>
#include <vector>

#include "gtest/gtest.h"
#include "openvino/core/shape.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/op/collective_all_reduce.hpp"
#include "openvino/runtime/core.hpp"

namespace ov {
namespace mp {
struct IExchange;
}  // namespace mp

namespace test {
namespace behavior {

/// Device type (e.g. "GPU") and number of ranks.
using MPCollectiveContractParams = std::tuple<std::string, uint32_t>;
/// Device type, number of ranks and the inference precision of the rank models.
using MPCollectivePrecisionParams = std::tuple<std::string, uint32_t, ov::element::Type>;
/// Device type, number of ranks and the shape of each rank's input.
using MPCollectiveShapeParams = std::tuple<std::string, uint32_t, ov::Shape>;

/// Conformance tests of the collective contract: what a device plugin taking part in tensor parallelism
/// guarantees, the op contract included, checked through the contract only -- MP contexts from the internal
/// MP properties, hand-sharded rank models, no MP plugin. A device plugin instantiates the suites below with its
/// device type.
class MPCollectiveContractBase : public ::testing::Test {
public:
    /// Prepares the Core of every test before the device is looked up, e.g. registers a test device; a test
    /// binary sets it before the tests run.
    static std::function<void(ov::Core&)>& core_setup();

protected:
    using Group = std::vector<std::shared_ptr<ov::mp::IExchange>>;
    using Contexts = std::vector<ov::RemoteContext>;
    using Requests = std::vector<ov::InferRequest>;

    void SetUp() override;
    /// The device type and the number of ranks of the running test.
    virtual MPCollectiveContractParams device_and_ranks() const = 0;

    static constexpr int64_t default_timeout_ms = 5000;

    /// x -> CollectiveAllReduce -> result, for `rank` of `world_size`.
    static std::shared_ptr<ov::Model> make_allreduce_model(uint32_t rank, uint32_t world_size, uint32_t group_id = 0);

    uint32_t ranks() const;
    Group make_group(int64_t timeout_ms = default_timeout_ms) const;
    /// The MP parameters of rank `rank` of the group.
    ov::AnyMap rank_params(const Group& group,
                           uint32_t rank,
                           const std::string& backend = "AUTO",
                           int64_t timeout_ms = default_timeout_ms) const;
    /// One context per rank, created one after another on this thread.
    Contexts create_contexts(const std::function<void(ov::AnyMap&)>& adjust = {},
                             int64_t timeout_ms = default_timeout_ms);
    /// Compiles `make_model(rank)` on every rank's context.
    Requests compile(Contexts& contexts,
                     const std::function<std::shared_ptr<ov::Model>(uint32_t)>& make_model,
                     const ov::AnyMap& config = {});
    Requests compile_allreduce(Contexts& contexts, const ov::AnyMap& config = {});
    /// The blobs of `make_model(rank)` compiled on every rank's context; the contexts are gone when it returns.
    std::vector<std::string> export_ranks(const std::function<std::shared_ptr<ov::Model>(uint32_t)>& make_model);
    /// Runs every rank on its exact input and checks the exact sum on every rank.
    void expect_exact_sum(Requests& requests);
    /// The same with inputs of `shape`.
    void expect_exact_sum(Requests& requests, const ov::Shape& shape);
    /// Whether query_model reports every collective of `model` supported, which compilation then has to agree with.
    bool supports_collectives(const std::shared_ptr<ov::Model>& model);
    std::vector<ov::element::Type> supported_precisions();
    std::vector<std::string> backends(const std::vector<std::string>& devices);
    std::string support(const std::vector<std::string>& devices, const std::string& backend);

    ov::Core m_core;
    std::string m_device_type;
    uint32_t m_world_size = 0;
    /// One device per rank, "<type>.<id>" in the order the device plugin lists them.
    std::vector<std::string> m_devices;
};

/// The contract on `world_size` ranks of the device.
class MPCollectiveContractTest : public MPCollectiveContractBase,
                                 public ::testing::WithParamInterface<MPCollectiveContractParams> {
public:
    static std::string get_test_case_name(const ::testing::TestParamInfo<MPCollectiveContractParams>& info);

protected:
    MPCollectiveContractParams device_and_ranks() const override;
};

/// The AllReduce in one precision; a precision the device does not list in its capabilities is skipped.
class MPCollectiveContractPrecisionTest : public MPCollectiveContractBase,
                                          public ::testing::WithParamInterface<MPCollectivePrecisionParams> {
public:
    static std::string get_test_case_name(const ::testing::TestParamInfo<MPCollectivePrecisionParams>& info);

protected:
    MPCollectiveContractParams device_and_ranks() const override;
};

/// The Gather of rank inputs of one shape.
class MPCollectiveContractShapeTest : public MPCollectiveContractBase,
                                      public ::testing::WithParamInterface<MPCollectiveShapeParams> {
public:
    static std::string get_test_case_name(const ::testing::TestParamInfo<MPCollectiveShapeParams>& info);

protected:
    MPCollectiveContractParams device_and_ranks() const override;
};

class MPCollectiveContractRejectionTest;

/// A context or a compilation the device refuses, and its twin that differs only in what is refused and is accepted,
/// each on fresh contexts: no other failure passes for the refusal.
struct MPCollectiveRejection {
    std::string name;
    std::function<void(MPCollectiveContractRejectionTest& test, bool twin)> make;
    /// What the message names; the message is otherwise the device's own.
    std::string names;
};

void PrintTo(const MPCollectiveRejection& rejection, std::ostream* os);

/// Device type, number of ranks and a refusal.
using MPCollectiveRejectionParams = std::tuple<std::string, uint32_t, MPCollectiveRejection>;

class MPCollectiveContractRejectionTest : public MPCollectiveContractBase,
                                          public ::testing::WithParamInterface<MPCollectiveRejectionParams> {
public:
    static std::string get_test_case_name(const ::testing::TestParamInfo<MPCollectiveRejectionParams>& info);
    static std::vector<MPCollectiveRejection> cases();

protected:
    MPCollectiveContractParams device_and_ranks() const override;
};

}  // namespace behavior
}  // namespace test
}  // namespace ov
