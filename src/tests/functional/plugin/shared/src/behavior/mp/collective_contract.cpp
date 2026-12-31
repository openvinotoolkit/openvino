// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "behavior/mp/collective_contract.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <functional>
#include <future>
#include <limits>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>

#include "common_test_utils/test_assertions.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/assign.hpp"
#include "openvino/op/collective_all_reduce.hpp"
#include "openvino/op/collective_gather.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/paged_attention.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/read_value.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/split.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/util/mp_collective_base.hpp"
#include "openvino/op/util/variable.hpp"
#include "openvino/runtime/attention_cache.hpp"
#include "openvino/runtime/internal_properties.hpp"
#include "openvino/runtime/iremote_tensor.hpp"
#include "openvino/runtime/make_tensor.hpp"
#include "openvino/runtime/mp/collective_contract.hpp"
#include "openvino/runtime/properties.hpp"

namespace ov {
namespace test {
namespace behavior {
namespace {

using ov::mp::CollectiveGroup;
using ov::mp::InProcessExchange;
using ov::op::internal::CollectiveAllReduce;
using ov::op::internal::CollectiveGather;
using ov::op::internal::ReduceOp;

constexpr size_t elements = 4096;

using Contexts = std::vector<ov::RemoteContext>;
using Requests = std::vector<ov::InferRequest>;

std::shared_ptr<ov::op::v0::Parameter> make_input(const ov::Shape& shape = {1, elements}) {
    return std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);
}

/// Rank r's input: (r + 1) * (i % 7) -- small integers, so every sum is exact in f32, f16 and bf16.
ov::Tensor exact_input(size_t rank, const ov::Shape& shape = {1, elements}) {
    ov::Tensor tensor(ov::element::f32, shape);
    auto* data = tensor.data<float>();
    for (size_t i = 0; i < tensor.get_size(); ++i)
        data[i] = static_cast<float>(rank + 1) * static_cast<float>(i % 7);
    return tensor;
}

ov::Tensor random_input(uint32_t seed, const ov::Shape& shape = {1, elements}) {
    ov::Tensor tensor(ov::element::f32, shape);
    std::mt19937 generator(seed);
    std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
    auto* data = tensor.data<float>();
    for (size_t i = 0; i < tensor.get_size(); ++i)
        data[i] = distribution(generator);
    return tensor;
}

/// Every rank has to be in its collective at the same time.
void run_ranks(Requests& requests) {
    std::vector<std::future<void>> ranks;
    for (auto& request : requests)
        ranks.push_back(std::async(std::launch::async, [&request] {
            request.infer();
        }));
    for (auto& rank : ranks)
        rank.get();
}

void expect_values(const ov::Tensor& actual, const std::vector<float>& expected, float tolerance, size_t rank) {
    ASSERT_EQ(actual.get_size(), expected.size()) << "rank " << rank;
    const auto* data = actual.data<const float>();
    for (size_t i = 0; i < expected.size(); ++i)
        ASSERT_NEAR(data[i], expected[i], tolerance) << "rank " << rank << ", element " << i;
}

void expect_same_bits(Requests& requests) {
    const auto first = requests.front().get_output_tensor();
    for (size_t rank = 1; rank < requests.size(); ++rank) {
        const auto other = requests[rank].get_output_tensor();
        ASSERT_EQ(other.get_byte_size(), first.get_byte_size());
        EXPECT_EQ(std::memcmp(other.data(), first.data(), first.get_byte_size()), 0)
            << "rank " << rank << " differs from rank 0";
    }
}

/// x -> CollectiveGather along the last axis -> result, for `rank` of `world_size`.
std::shared_ptr<ov::Model> make_gather_model(uint32_t rank, uint32_t world_size, const ov::Shape& shape) {
    auto x = make_input(shape);
    auto gather = std::make_shared<CollectiveGather>(x, rank, world_size, 0, 0, -1);
    return std::make_shared<ov::Model>(ov::OutputVector{gather}, ov::ParameterVector{x});
}

/// x [?, `columns`] -> CollectiveAllReduce -> result: a payload of as many rows as a call brings.
std::shared_ptr<ov::Model> make_rows_allreduce_model(uint32_t rank, uint32_t world_size, size_t columns) {
    auto x =
        std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, static_cast<int64_t>(columns)});
    auto reduce = std::make_shared<CollectiveAllReduce>(x, rank, world_size, 0, 0, ReduceOp::SUM);
    return std::make_shared<ov::Model>(ov::OutputVector{reduce}, ov::ParameterVector{x});
}

/// The root's output of a Gather along the last axis: row by row, the slices of the ranks side by side.
std::vector<float> gathered(const std::vector<ov::Tensor>& inputs) {
    const auto& shape = inputs.front().get_shape();
    const size_t slice = shape.back();
    const size_t rows = ov::shape_size(shape) / slice;
    std::vector<float> root;
    for (size_t row = 0; row < rows; ++row)
        for (const auto& input : inputs)
            root.insert(root.end(),
                        input.data<const float>() + row * slice,
                        input.data<const float>() + (row + 1) * slice);
    return root;
}

/// Columns [first, first + count) of a [rows, columns] tensor.
ov::Tensor columns(const ov::Tensor& tensor, size_t first, size_t count) {
    const auto& shape = tensor.get_shape();
    ov::Tensor part(ov::element::f32, {shape[0], count});
    for (size_t row = 0; row < shape[0]; ++row)
        std::copy_n(tensor.data<const float>() + row * shape[1] + first, count, part.data<float>() + row * count);
    return part;
}

bool lists(const std::vector<ov::PropertyName>& properties, const std::string& name) {
    return std::find(properties.begin(), properties.end(), name) != properties.end();
}

}  // namespace

std::shared_ptr<ov::Model> MPCollectiveContractBase::make_allreduce_model(uint32_t rank,
                                                                          uint32_t world_size,
                                                                          uint32_t group_id) {
    auto x = make_input();
    auto reduce = std::make_shared<CollectiveAllReduce>(x, rank, world_size, group_id, 0, ReduceOp::SUM);
    return std::make_shared<ov::Model>(ov::OutputVector{reduce}, ov::ParameterVector{x});
}

std::string MPCollectiveContractTest::get_test_case_name(
    const ::testing::TestParamInfo<MPCollectiveContractParams>& info) {
    std::ostringstream name;
    name << "device=" << std::get<0>(info.param) << "_ranks=" << std::get<1>(info.param);
    return name.str();
}

MPCollectiveContractParams MPCollectiveContractTest::device_and_ranks() const {
    return GetParam();
}

std::string MPCollectiveContractPrecisionTest::get_test_case_name(
    const ::testing::TestParamInfo<MPCollectivePrecisionParams>& info) {
    const auto& [device, world_size, precision] = info.param;
    std::ostringstream name;
    name << "device=" << device << "_ranks=" << world_size << "_precision=" << precision;
    return name.str();
}

MPCollectiveContractParams MPCollectiveContractPrecisionTest::device_and_ranks() const {
    return {std::get<0>(GetParam()), std::get<1>(GetParam())};
}

std::string MPCollectiveContractShapeTest::get_test_case_name(
    const ::testing::TestParamInfo<MPCollectiveShapeParams>& info) {
    const auto& [device, world_size, shape] = info.param;
    std::ostringstream name;
    name << "device=" << device << "_ranks=" << world_size << "_shape=" << shape;
    return name.str();
}

MPCollectiveContractParams MPCollectiveContractShapeTest::device_and_ranks() const {
    return {std::get<0>(GetParam()), std::get<1>(GetParam())};
}

void PrintTo(const MPCollectiveRejection& rejection, std::ostream* os) {
    *os << rejection.name;
}

std::string MPCollectiveContractRejectionTest::get_test_case_name(
    const ::testing::TestParamInfo<MPCollectiveRejectionParams>& info) {
    const auto& [device, world_size, rejection] = info.param;
    std::ostringstream name;
    name << "device=" << device << "_ranks=" << world_size << "_" << rejection.name;
    return name.str();
}

MPCollectiveContractParams MPCollectiveContractRejectionTest::device_and_ranks() const {
    return {std::get<0>(GetParam()), std::get<1>(GetParam())};
}

std::vector<MPCollectiveRejection> MPCollectiveContractRejectionTest::cases() {
    using Test = MPCollectiveContractRejectionTest;
    return {
        {"AContextOnAnotherDeviceThanItsRank",
         [](Test& test, bool twin) {
             test.m_core.create_context(test.m_devices[twin ? 0 : 1], test.rank_params(test.make_group(), 0));
         }},
        {"AnUnknownParameter",
         [](Test& test, bool twin) {
             auto params = test.rank_params(test.make_group(), 0);
             if (!twin)
                 params["NO_SUCH_TP_PARAMETER"] = 1;
             test.m_core.create_context(test.m_devices[0], params);
         },
         "NO_SUCH_TP_PARAMETER"},
        {"AContextWithoutItsGroup",
         [](Test& test, bool twin) {
             auto params = test.rank_params(test.make_group(), 0);
             if (!twin)
                 params.erase(ov::mp::internal::groups.name());
             test.m_core.create_context(test.m_devices[0], params);
         }},
        {"ACollectiveWithoutATPContext",
         [](Test& test, bool twin) {
             const auto model = make_allreduce_model(0, test.ranks());
             if (twin) {
                 auto contexts = test.create_contexts();
                 test.m_core.compile_model(model, contexts[0]);
             } else {
                 test.m_core.compile_model(model, test.m_devices[0]);
             }
         }},
        // A context is the only way to bind a rank to its group.
        {"TheContextParametersAsACompileConfig",
         [](Test& test, bool twin) {
             const auto model = make_allreduce_model(0, test.ranks());
             if (twin) {
                 auto contexts = test.create_contexts();
                 test.m_core.compile_model(model, contexts[0]);
             } else {
                 test.m_core.compile_model(model, test.m_devices[0], test.rank_params(test.make_group(), 0));
             }
         }},
        {"ACollectiveOfAnotherRank",
         [](Test& test, bool twin) {
             auto contexts = test.create_contexts();
             test.m_core.compile_model(make_allreduce_model(1, test.ranks()), contexts[twin ? 1 : 0]);
         }},
        {"ACollectiveOfAnotherWorldSize",
         [](Test& test, bool twin) {
             auto contexts = test.create_contexts();
             test.m_core.compile_model(make_allreduce_model(0, test.ranks() + (twin ? 0 : 1)), contexts[0]);
         }},
        {"ACollectiveOfAGroupTheContextDoesNotHave",
         [](Test& test, bool twin) {
             auto contexts = test.create_contexts();
             test.m_core.compile_model(make_allreduce_model(0, test.ranks(), twin ? 0 : 1), contexts[0]);
         }},
        {"TwoCollectivesWithOneId",
         [](Test& test, bool twin) {
             auto x = make_input();
             auto first = std::make_shared<CollectiveAllReduce>(x, 0, test.ranks(), 0, 5, ReduceOp::SUM);
             auto second =
                 std::make_shared<CollectiveAllReduce>(first, 0, test.ranks(), 0, twin ? 6 : 5, ReduceOp::SUM);
             auto contexts = test.create_contexts();
             test.m_core.compile_model(std::make_shared<ov::Model>(ov::OutputVector{second}, ov::ParameterVector{x}),
                                       contexts[0]);
         }},
    };
}

std::function<void(ov::Core&)>& MPCollectiveContractBase::core_setup() {
    static std::function<void(ov::Core&)> setup;
    return setup;
}

void MPCollectiveContractBase::SetUp() {
    std::tie(m_device_type, m_world_size) = device_and_ranks();
    if (const auto& setup = core_setup())
        setup(m_core);
    std::vector<std::string> ids;
    try {
        ids = m_core.get_property(m_device_type, ov::available_devices);
    } catch (const std::exception& e) {
        GTEST_SKIP() << "no " << m_device_type << " devices: " << e.what();
    }
    if (ids.size() < m_world_size)
        GTEST_SKIP() << "need " << m_world_size << " " << m_device_type << " devices, found " << ids.size();
    for (uint32_t rank = 0; rank < m_world_size; ++rank)
        m_devices.push_back(m_device_type + "." + ids[rank]);
    // The contract is for a plugin with collectives; one without says why.
    if (const auto reason = support(m_devices, ov::mp::auto_backend); !reason.empty())
        GTEST_SKIP() << reason;
}

uint32_t MPCollectiveContractBase::ranks() const {
    return m_world_size;
}

MPCollectiveContractBase::Group MPCollectiveContractBase::make_group(int64_t timeout_ms) const {
    return InProcessExchange::create_group(ranks(), std::chrono::milliseconds{timeout_ms});
}

ov::AnyMap MPCollectiveContractBase::rank_params(const Group& group,
                                                 uint32_t rank,
                                                 const std::string& backend,
                                                 int64_t timeout_ms) const {
    return {{ov::mp::internal::device_group.name(), m_devices},
            {ov::mp::internal::groups.name(),
             std::map<uint32_t, CollectiveGroup>{{0, CollectiveGroup{group[rank], backend}}}},
            {ov::mp::internal::communication_timeout_ms.name(), timeout_ms}};
}

MPCollectiveContractBase::Contexts MPCollectiveContractBase::create_contexts(
    const std::function<void(ov::AnyMap&)>& adjust,
    int64_t timeout_ms) {
    const auto group = make_group(timeout_ms);
    Contexts contexts;
    for (uint32_t rank = 0; rank < ranks(); ++rank) {
        auto params = rank_params(group, rank, ov::mp::auto_backend, timeout_ms);
        if (adjust)
            adjust(params);
        contexts.push_back(m_core.create_context(m_devices[rank], params));
    }
    return contexts;
}

MPCollectiveContractBase::Requests MPCollectiveContractBase::compile(
    Contexts& contexts,
    const std::function<std::shared_ptr<ov::Model>(uint32_t)>& make_model,
    const ov::AnyMap& config) {
    std::vector<ov::CompiledModel> compiled;
    for (uint32_t rank = 0; rank < ranks(); ++rank)
        compiled.push_back(m_core.compile_model(make_model(rank), contexts[rank], config));
    Requests requests;
    for (auto& model : compiled)
        requests.push_back(model.create_infer_request());
    return requests;
}

MPCollectiveContractBase::Requests MPCollectiveContractBase::compile_allreduce(Contexts& contexts,
                                                                               const ov::AnyMap& config) {
    return compile(
        contexts,
        [this](uint32_t rank) {
            return make_allreduce_model(rank, ranks());
        },
        config);
}

std::vector<std::string> MPCollectiveContractBase::export_ranks(
    const std::function<std::shared_ptr<ov::Model>(uint32_t)>& make_model) {
    auto contexts = create_contexts();
    std::vector<std::string> blobs;
    for (uint32_t rank = 0; rank < ranks(); ++rank) {
        std::stringstream blob;
        m_core.compile_model(make_model(rank), contexts[rank]).export_model(blob);
        blobs.push_back(blob.str());
    }
    return blobs;
}

void MPCollectiveContractBase::expect_exact_sum(Requests& requests) {
    expect_exact_sum(requests, {1, elements});
}

void MPCollectiveContractBase::expect_exact_sum(Requests& requests, const ov::Shape& shape) {
    for (size_t rank = 0; rank < requests.size(); ++rank)
        requests[rank].set_input_tensor(exact_input(rank, shape));
    run_ranks(requests);
    const auto factor = static_cast<float>(m_world_size * (m_world_size + 1) / 2);
    std::vector<float> expected(ov::shape_size(shape));
    for (size_t i = 0; i < expected.size(); ++i)
        expected[i] = factor * static_cast<float>(i % 7);
    for (size_t rank = 0; rank < requests.size(); ++rank)
        expect_values(requests[rank].get_output_tensor(), expected, 0.0f, rank);
}

bool MPCollectiveContractBase::supports_collectives(const std::shared_ptr<ov::Model>& model) {
    const auto supported = m_core.query_model(model, m_devices.front());
    for (const auto& op : model->get_ops()) {
        if (ov::is_type<ov::op::util::MPCollectiveBase>(op) && supported.count(op->get_friendly_name()) == 0)
            return false;
    }
    return true;
}

std::vector<ov::element::Type> MPCollectiveContractBase::supported_precisions() {
    const auto capabilities = m_core.get_property(m_devices.front(), ov::device::capabilities);
    std::vector<ov::element::Type> precisions;
    const std::pair<const char*, ov::element::Type> known[] = {{ov::device::capability::FP32, ov::element::f32},
                                                               {ov::device::capability::FP16, ov::element::f16},
                                                               {ov::device::capability::BF16, ov::element::bf16}};
    for (const auto& [capability, type] : known)
        if (std::find(capabilities.begin(), capabilities.end(), capability) != capabilities.end())
            precisions.push_back(type);
    return precisions;
}

std::vector<std::string> MPCollectiveContractBase::backends(const std::vector<std::string>& devices) {
    return m_core
        .get_property(m_device_type,
                      ov::mp::internal::communication_backends.name(),
                      {{ov::mp::internal::device_group.name(), devices}})
        .as<std::vector<std::string>>();
}

std::string MPCollectiveContractBase::support(const std::vector<std::string>& devices, const std::string& backend) {
    return m_core
        .get_property(m_device_type,
                      ov::mp::internal::communication_support.name(),
                      {{ov::mp::internal::device_group.name(), devices},
                       {ov::mp::internal::communication_backend.name(), backend}})
        .as<std::string>();
}

namespace {

ov::mp::internal::DeviceMemory device_memory(ov::Core& core, const std::string& device) {
    return core.get_property(device, ov::mp::internal::device_memory.name(), {}).as<ov::mp::internal::DeviceMemory>();
}

// ---- MP context creation ----

TEST_P(MPCollectiveContractTest, ContextsAreCreatedOneAfterAnotherWithoutWaiting) {
    const auto started = std::chrono::steady_clock::now();
    {
        auto contexts = create_contexts();
        EXPECT_EQ(contexts.size(), m_world_size);
    }
    // Publishing does not wait for the peers, so nothing here waits for the timeout.
    EXPECT_LT(std::chrono::steady_clock::now() - started, std::chrono::milliseconds{default_timeout_ms});
}

TEST_P(MPCollectiveContractRejectionTest, Rejects) {
    const auto& rejection = std::get<2>(GetParam());
    // The twin first, so that a failure of the device's first use cannot pass for the refusal.
    EXPECT_NO_THROW(rejection.make(*this, true));
    OV_EXPECT_THROW_HAS_SUBSTRING(rejection.make(*this, false), ov::Exception, rejection.names);
}

TEST_P(MPCollectiveContractTest, RejectsAnUnknownBackendListingTheValidOnes) {
    const auto valid = backends(m_devices);
    ASSERT_FALSE(valid.empty());
    const auto group = make_group();
    try {
        m_core.create_context(m_devices[0], rank_params(group, 0, "NO_SUCH_BACKEND"));
        FAIL() << "an unknown backend was accepted";
    } catch (const ov::Exception& e) {
        const std::string message = e.what();
        EXPECT_NE(message.find("NO_SUCH_BACKEND"), std::string::npos) << message;
        for (const auto& name : valid)
            EXPECT_NE(message.find(name), std::string::npos) << "the error does not list " << name << ": " << message;
    }
}

// ---- Compile and import with the context ----

TEST_P(MPCollectiveContractTest, RanksReduceThroughTheirContexts) {
    auto contexts = create_contexts();
    auto requests = compile_allreduce(contexts);
    expect_exact_sum(requests);
}

TEST_P(MPCollectiveContractTest, ImportedRanksReduceThroughFreshContexts) {
    const auto blobs = export_ranks([this](uint32_t rank) {
        return make_allreduce_model(rank, ranks());
    });
    auto contexts = create_contexts();
    Requests requests;
    for (uint32_t rank = 0; rank < ranks(); ++rank) {
        std::stringstream blob(blobs[rank]);
        requests.push_back(m_core.import_model(blob, contexts[rank]).create_infer_request());
    }
    expect_exact_sum(requests);
}

TEST_P(MPCollectiveContractTest, ImportedRanksGatherThroughFreshContexts) {
    const ov::Shape shape{4, 128};
    const auto make_model = [&](uint32_t rank) {
        return make_gather_model(rank, ranks(), shape);
    };
    if (!supports_collectives(make_model(0)))
        GTEST_SKIP() << "the device does not implement CollectiveGather";
    const auto blobs = export_ranks(make_model);
    auto contexts = create_contexts();
    Requests requests;
    std::vector<ov::Tensor> inputs;
    for (uint32_t rank = 0; rank < ranks(); ++rank) {
        std::stringstream blob(blobs[rank]);
        requests.push_back(m_core.import_model(blob, contexts[rank]).create_infer_request());
        inputs.push_back(exact_input(rank, shape));
        requests.back().set_input_tensor(inputs.back());
    }
    run_ranks(requests);
    expect_values(requests[0].get_output_tensor(), gathered(inputs), 0.0f, 0);
}

// A device that imports from tensors reads a rank's blob as a view into a bigger buffer: the section of the MP
// blob that holds it.
TEST_P(MPCollectiveContractTest, ImportedRanksFromViewsOfALargerBufferReduce) {
    if (!lists(m_core.get_property(m_device_type, ov::internal::supported_properties),
               ov::internal::caching_with_mmap.name()))
        GTEST_SKIP() << "the device imports from streams only";
    const auto blobs = export_ranks([this](uint32_t rank) {
        return make_allreduce_model(rank, ranks());
    });
    constexpr size_t padding = 64;
    std::vector<ov::Tensor> buffers;
    auto contexts = create_contexts();
    Requests requests;
    for (uint32_t rank = 0; rank < ranks(); ++rank) {
        const auto& blob = blobs[rank];
        buffers.emplace_back(ov::element::u8, ov::Shape{padding + blob.size() + padding});
        std::memcpy(buffers.back().data<uint8_t>() + padding, blob.data(), blob.size());
        const ov::Tensor section(buffers.back(), {padding}, {padding + blob.size()});
        requests.push_back(m_core.import_model(section, contexts[rank]).create_infer_request());
    }
    expect_exact_sum(requests);
}

// ---- Collective ops and the op contract ----

TEST_P(MPCollectiveContractPrecisionTest, AllReduceIsWithinTheToleranceAndBitwiseEqualOnAllRanks) {
    const auto precision = std::get<2>(GetParam());
    const auto supported = supported_precisions();
    if (std::find(supported.begin(), supported.end(), precision) == supported.end())
        GTEST_SKIP() << "the device does not list " << precision << " in its capabilities";
    auto contexts = create_contexts();
    auto requests = compile_allreduce(contexts, {ov::hint::inference_precision(precision)});
    std::vector<float> expected(elements, 0.0f);
    for (size_t rank = 0; rank < m_world_size; ++rank) {
        auto input = random_input(static_cast<uint32_t>(rank + 1));
        const auto* data = input.data<const float>();
        for (size_t i = 0; i < elements; ++i)
            expected[i] += data[i];
        requests[rank].set_input_tensor(input);
    }
    run_ranks(requests);
    // Each input is rounded once to the precision and the sum about once per rank.
    const float epsilon = precision == ov::element::f32   ? std::numeric_limits<float>::epsilon()
                          : precision == ov::element::f16 ? 9.77e-4f
                                                          : 7.82e-3f;
    const float tolerance = epsilon * static_cast<float>(m_world_size * (m_world_size + 1));
    for (size_t rank = 0; rank < m_world_size; ++rank)
        expect_values(requests[rank].get_output_tensor(), expected, tolerance, rank);
    expect_same_bits(requests);
}

// One graph, but rank 0 numbers its two collectives the other way round: the ranks reach different
// collectives at the first call, which fails instead of reducing one with the other.
TEST_P(MPCollectiveContractTest, RanksAtDifferentCollectivesFailTheCall) {
    const auto run = [&](bool swapped_on_rank0) {
        auto contexts = create_contexts();
        auto requests = compile(contexts, [&](uint32_t rank) {
            const uint64_t first_id = swapped_on_rank0 && rank == 0 ? 2 : 1;
            auto x = make_input();
            auto first = std::make_shared<CollectiveAllReduce>(x, rank, ranks(), 0, first_id, ReduceOp::SUM);
            auto second = std::make_shared<CollectiveAllReduce>(first, rank, ranks(), 0, 3 - first_id, ReduceOp::SUM);
            return std::make_shared<ov::Model>(ov::OutputVector{second}, ov::ParameterVector{x});
        });
        for (size_t rank = 0; rank < m_world_size; ++rank)
            requests[rank].set_input_tensor(exact_input(rank));
        run_ranks(requests);
    };
    OV_EXPECT_THROW_HAS_SUBSTRING(run(true), ov::Exception, "");
    EXPECT_NO_THROW(run(false));
}

// The root gets the slices of all ranks in rank order, row by row; the others' outputs have the shape of
// their slice and unspecified contents. A device that does not implement the Gather rejects it.
TEST_P(MPCollectiveContractShapeTest, GatherConcatenatesOnTheRootOrIsRejected) {
    const auto shape = std::get<2>(GetParam());
    const auto make_model = [&](uint32_t rank) {
        return make_gather_model(rank, ranks(), shape);
    };
    auto contexts = create_contexts();
    if (!supports_collectives(make_model(0))) {
        EXPECT_THROW(compile(contexts, make_model), ov::Exception);
        GTEST_SKIP() << "the device does not implement CollectiveGather";
    }
    auto requests = compile(contexts, make_model);
    std::vector<ov::Tensor> inputs;
    for (size_t rank = 0; rank < m_world_size; ++rank) {
        inputs.push_back(exact_input(rank, shape));
        requests[rank].set_input_tensor(inputs.back());
    }
    run_ranks(requests);
    expect_values(requests[0].get_output_tensor(), gathered(inputs), 0.0f, 0);
    for (size_t rank = 1; rank < m_world_size; ++rank)
        EXPECT_EQ(requests[rank].get_output_tensor().get_shape(), shape) << "rank " << rank;
}

// Two chained collectives with rank-local work between them and a third on a parallel branch, over many
// inferences: every call pairs with the same call on the other ranks. The ids are sparse and against the
// graph order: they only identify a collective.
TEST_P(MPCollectiveContractTest, CollectivesRunInGraphOrderAcrossManyInferences) {
    // Rank r scales by r + 2: the rank models differ in constants only, never by a multiplication by one.
    auto scale_of = [](size_t rank) {
        return static_cast<float>(rank + 2);
    };
    auto contexts = create_contexts();
    auto requests = compile(contexts, [&](uint32_t rank) {
        auto x = make_input();
        auto first = std::make_shared<CollectiveAllReduce>(x, rank, ranks(), 0, 300, ReduceOp::SUM);
        auto scale = ov::op::v0::Constant::create(ov::element::f32, {}, {scale_of(rank)});
        auto scaled = std::make_shared<ov::op::v1::Multiply>(first, scale);
        auto second = std::make_shared<CollectiveAllReduce>(scaled, rank, ranks(), 0, 200, ReduceOp::SUM);
        auto branch = std::make_shared<CollectiveAllReduce>(std::make_shared<ov::op::v1::Multiply>(x, scale),
                                                            rank,
                                                            ranks(),
                                                            0,
                                                            100,
                                                            ReduceOp::SUM);
        auto sum = std::make_shared<ov::op::v1::Add>(second, branch);
        return std::make_shared<ov::Model>(ov::OutputVector{sum}, ov::ParameterVector{x});
    });
    // x_r = (r + 1) * v: first = sum(r + 1) * v, second = first * sum(s_r), branch = sum((r + 1) * s_r) * v.
    float ranks_sum = 0, scales_sum = 0, products_sum = 0;
    for (size_t rank = 0; rank < m_world_size; ++rank) {
        ranks_sum += static_cast<float>(rank + 1);
        scales_sum += scale_of(rank);
        products_sum += static_cast<float>(rank + 1) * scale_of(rank);
    }
    for (int iteration = 0; iteration < 32; ++iteration) {
        // v = (i + iteration) % 5: small integers, exact in every precision.
        for (size_t rank = 0; rank < m_world_size; ++rank) {
            ov::Tensor input(ov::element::f32, {1, elements});
            auto* data = input.data<float>();
            for (size_t i = 0; i < elements; ++i)
                data[i] = static_cast<float>(rank + 1) * static_cast<float>((i + iteration) % 5);
            requests[rank].set_input_tensor(input);
        }
        run_ranks(requests);
        std::vector<float> expected(elements);
        for (size_t i = 0; i < elements; ++i)
            expected[i] = (ranks_sum * scales_sum + products_sum) * static_cast<float>((i + iteration) % 5);
        for (size_t rank = 0; rank < m_world_size; ++rank)
            expect_values(requests[rank].get_output_tensor(), expected, 0.0f, rank);
    }
}

// Decode and prefill alternate on one collective, a row and 1 MiB a rank: a device may take another schedule for
// each size, and switches back and forth exactly.
TEST_P(MPCollectiveContractTest, AnAllReduceSwitchesBetweenSmallAndLargePayloads) {
    auto contexts = create_contexts();
    auto requests = compile(contexts, [this](uint32_t rank) {
        return make_rows_allreduce_model(rank, ranks(), elements);
    });
    for (const size_t rows : {1, 64, 1, 64, 3}) {
        SCOPED_TRACE(std::to_string(rows) + " rows");
        expect_exact_sum(requests, {rows, elements});
    }
}

// A payload growing from call to call up to 16 MiB a rank, as a longer and longer prompt makes it: what the
// collective keeps for it grows along, and a small call after the largest is still exact.
TEST_P(MPCollectiveContractTest, AnAllReduceFollowsAGrowingPayload) {
    auto contexts = create_contexts();
    auto requests = compile(contexts, [this](uint32_t rank) {
        return make_rows_allreduce_model(rank, ranks(), elements);
    });
    for (const size_t rows : {1, 16, 256, 1024, 1}) {
        SCOPED_TRACE(std::to_string(rows) + " rows");
        expect_exact_sum(requests, {rows, elements});
    }
}

// Collectives reading tensors that a device may lay out as views of others: a part of a Split, a strided Slice,
// and an input of a Concat. Every output, the Concat's as well, is exact.
TEST_P(MPCollectiveContractTest, CollectivesReadPartsOfOtherTensors) {
    constexpr size_t rows = 2;
    constexpr size_t half = 256;
    const ov::Shape shape{rows, 2 * half};
    const auto i64 = [](const std::vector<int64_t>& values) {
        return ov::op::v0::Constant::create(ov::element::i64, {values.size()}, values);
    };
    auto contexts = create_contexts();
    auto requests = compile(contexts, [&](uint32_t rank) {
        auto x = make_input(shape);
        auto parts = std::make_shared<ov::op::v1::Split>(x, ov::op::v0::Constant::create(ov::element::i64, {}, {1}), 2);
        auto odd =
            std::make_shared<ov::op::v8::Slice>(x, i64({1}), i64({static_cast<int64_t>(2 * half)}), i64({2}), i64({1}));
        auto shifted = std::make_shared<ov::op::v1::Add>(parts->output(1),
                                                         ov::op::v0::Constant::create(ov::element::f32, {}, {1.0f}));
        auto concat = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{shifted, parts->output(0)}, 1);
        auto first = std::make_shared<CollectiveAllReduce>(parts->output(0), rank, ranks(), 0, 0, ReduceOp::SUM);
        auto second = std::make_shared<CollectiveAllReduce>(odd, rank, ranks(), 0, 1, ReduceOp::SUM);
        auto third = std::make_shared<CollectiveAllReduce>(shifted, rank, ranks(), 0, 2, ReduceOp::SUM);
        return std::make_shared<ov::Model>(ov::OutputVector{first, second, third, concat}, ov::ParameterVector{x});
    });
    for (size_t rank = 0; rank < m_world_size; ++rank)
        requests[rank].set_input_tensor(exact_input(rank, shape));
    run_ranks(requests);

    // x_r = (r + 1) * v, v = i % 7 over the flat index.
    const auto v = [&](size_t row, size_t column) {
        return static_cast<float>((row * 2 * half + column) % 7);
    };
    const auto factor = static_cast<float>(m_world_size * (m_world_size + 1) / 2);
    std::vector<float> first, second, third;
    for (size_t row = 0; row < rows; ++row) {
        for (size_t column = 0; column < half; ++column) {
            first.push_back(factor * v(row, column));
            second.push_back(factor * v(row, 2 * column + 1));
            third.push_back(factor * v(row, half + column) + static_cast<float>(m_world_size));
        }
    }
    for (size_t rank = 0; rank < m_world_size; ++rank) {
        const auto scale = static_cast<float>(rank + 1);
        std::vector<float> concat;
        for (size_t row = 0; row < rows; ++row) {
            for (size_t column = 0; column < half; ++column)
                concat.push_back(scale * v(row, half + column) + 1.0f);
            for (size_t column = 0; column < half; ++column)
                concat.push_back(scale * v(row, column));
        }
        expect_values(requests[rank].get_output_tensor(0), first, 0.0f, rank);
        expect_values(requests[rank].get_output_tensor(1), second, 0.0f, rank);
        expect_values(requests[rank].get_output_tensor(2), third, 0.0f, rank);
        expect_values(requests[rank].get_output_tensor(3), concat, 0.0f, rank);
    }
}

// Two MP models over the same devices, the second with the ranks in the opposite order: both groups live at once,
// and their inferences take turns from two threads, as MP runs them, without either seeing the other's data.
TEST_P(MPCollectiveContractTest, TwoGroupsOverTheSameDevicesTakeTurns) {
    const std::vector<std::string> reversed(m_devices.rbegin(), m_devices.rend());
    auto forward_contexts = create_contexts();
    const auto group = make_group();
    Contexts backward_contexts;
    for (uint32_t rank = 0; rank < ranks(); ++rank) {
        auto params = rank_params(group, rank);
        params[ov::mp::internal::device_group.name()] = reversed;
        backward_contexts.push_back(m_core.create_context(reversed[rank], params));
    }
    auto forward = compile_allreduce(forward_contexts);
    auto backward = compile_allreduce(backward_contexts);

    // MP never runs two models on one device at the same time.
    std::mutex devices;
    // Each model reduces its own multiple of the exact inputs, so reading the other's data shows.
    const auto take_turns = [&](Requests& requests, float multiple) {
        for (int turn = 0; turn < 10; ++turn) {
            std::lock_guard<std::mutex> lock(devices);
            for (size_t rank = 0; rank < requests.size(); ++rank) {
                auto input = exact_input(rank);
                for (size_t i = 0; i < input.get_size(); ++i)
                    input.data<float>()[i] *= multiple;
                requests[rank].set_input_tensor(input);
            }
            run_ranks(requests);
            const auto factor = multiple * static_cast<float>(m_world_size * (m_world_size + 1) / 2);
            std::vector<float> expected(elements);
            for (size_t i = 0; i < elements; ++i)
                expected[i] = factor * static_cast<float>(i % 7);
            for (size_t rank = 0; rank < requests.size(); ++rank)
                expect_values(requests[rank].get_output_tensor(), expected, 0.0f, rank);
        }
    };
    auto forward_done = std::async(std::launch::async, [&] {
        take_turns(forward, 1.0f);
    });
    auto backward_done = std::async(std::launch::async, [&] {
        take_turns(backward, 2.0f);
    });
    forward_done.get();
    backward_done.get();
}

// ---- Queries and backend names ----

// MP takes a device plugin that does not list these for one without collectives.
TEST_P(MPCollectiveContractTest, ListsTheQueriesOfTheContractInItsInternalProperties) {
    const auto internal = m_core.get_property(m_device_type, ov::internal::supported_properties);
    for (const auto* name : {ov::mp::internal::communication_support.name(),
                             ov::mp::internal::communication_backends.name(),
                             ov::mp::internal::device_memory.name()})
        EXPECT_TRUE(lists(internal, name)) << name;
}

// A device named without an id is the default device, the first one listed: in a group the same as its full
// name, and next to its full name the same device twice.
TEST_P(MPCollectiveContractTest, ADeviceWithoutAnIdIsTheDefaultDevice) {
    auto aliased = m_devices;
    aliased[0] = m_device_type;
    EXPECT_EQ(backends(aliased), backends(m_devices));
    EXPECT_EQ(support(aliased, ov::mp::auto_backend), support(m_devices, ov::mp::auto_backend));
    const std::vector<std::string> twice{m_device_type, m_devices[0]};
    const std::vector<std::string> repeated{m_devices[0], m_devices[0]};
    EXPECT_EQ(backends(twice), backends(repeated));
    EXPECT_EQ(support(twice, ov::mp::auto_backend).empty(), support(repeated, ov::mp::auto_backend).empty());
}

// MP locks a device by its uuid: one for all the names of a device, another for every other device.
TEST_P(MPCollectiveContractTest, EveryDeviceHasItsOwnUuid) {
    const auto uuid = [&](const std::string& device) {
        return ov::Any(m_core.get_property(device, ov::device::uuid)).as<std::string>();
    };
    std::vector<std::string> uuids;
    for (const auto& device : m_devices) {
        ASSERT_NO_THROW(uuids.push_back(uuid(device))) << device;
        for (size_t other = 0; other + 1 < uuids.size(); ++other)
            EXPECT_NE(uuids.back(), uuids[other]) << device << " and " << m_devices[other];
    }
    EXPECT_EQ(uuid(m_device_type), uuids.front());
}

TEST_P(MPCollectiveContractTest, AnswersTheQueriesWithoutThrowing) {
    const auto valid = backends(m_devices);
    ASSERT_FALSE(valid.empty());
    EXPECT_EQ(support(m_devices, ov::mp::auto_backend), "");
    for (const auto& name : valid)
        EXPECT_EQ(support(m_devices, name), "") << name;

    // The reason names what was asked for; the backends there are come from MP_COMMUNICATION_BACKENDS.
    const auto unknown = support(m_devices, "NO_SUCH_BACKEND");
    EXPECT_NE(unknown.find("NO_SUCH_BACKEND"), std::string::npos) << unknown;

    auto missing = m_devices;
    missing.back() = m_device_type + ".99";
    EXPECT_TRUE(backends(missing).empty());
    EXPECT_NE(support(missing, ov::mp::auto_backend), "");
}

// Several ranks on one device are the plugin's decision; the queries and the contexts agree on it.
TEST_P(MPCollectiveContractTest, TheQueriesAndTheContextsAgreeOnARepeatedDevice) {
    std::vector<std::string> repeated(m_world_size, m_devices[0]);
    const bool supported = !backends(repeated).empty();
    EXPECT_EQ(support(repeated, ov::mp::auto_backend).empty(), supported);
    if (supported)
        GTEST_SKIP() << "several ranks on one device are supported; covered by the other tests";
    const auto group = make_group();
    auto params = rank_params(group, 0);
    params[ov::mp::internal::device_group.name()] = repeated;
    OV_EXPECT_THROW_HAS_SUBSTRING(m_core.create_context(m_devices[0], params), ov::Exception, "");
    EXPECT_NO_THROW(m_core.create_context(m_devices[0], rank_params(make_group(), 0)));
}

// ---- Channels ----

TEST_P(MPCollectiveContractTest, RejectsAModelWhoseStreamsDoNotFitTheChannels) {
    auto contexts = create_contexts();
    const auto model = make_allreduce_model(0, ranks());
    OV_EXPECT_THROW_HAS_SUBSTRING(m_core.compile_model(model, contexts[0], {ov::num_streams(2)}), ov::Exception, "");
    OV_EXPECT_THROW_HAS_SUBSTRING(
        m_core.compile_model(model, contexts[0], {{ov::mp::internal::channel_base.name(), uint32_t{1}}}),
        ov::Exception,
        "");
    auto fresh = create_contexts();
    EXPECT_NO_THROW(m_core.compile_model(model, fresh[0], {ov::num_streams(1)}));
}

// ---- Timeout ----

TEST_P(MPCollectiveContractTest, TheSetupTimesOutWithoutThePeers) {
    constexpr int64_t short_timeout = 500;
    const auto group = make_group(short_timeout);
    auto context = m_core.create_context(m_devices[0], rank_params(group, 0, ov::mp::auto_backend, short_timeout));
    const auto started = std::chrono::steady_clock::now();
    OV_EXPECT_THROW_HAS_SUBSTRING(m_core.compile_model(make_allreduce_model(0, ranks()), context), ov::Exception, "");
    EXPECT_LT(std::chrono::steady_clock::now() - started, std::chrono::milliseconds{30 * short_timeout});
}

// A call that the peers never join fails after the timeout, and the communicator stays failed.
TEST_P(MPCollectiveContractTest, ACallTimesOutWithoutThePeersAndTheGroupStaysFailed) {
    constexpr int64_t short_timeout = 500;
    auto contexts = create_contexts({}, short_timeout);
    auto requests = compile_allreduce(contexts);
    requests[0].set_input_tensor(exact_input(0));
    const auto started = std::chrono::steady_clock::now();
    OV_EXPECT_THROW_HAS_SUBSTRING(requests[0].infer(), ov::Exception, "");
    EXPECT_LT(std::chrono::steady_clock::now() - started, std::chrono::milliseconds{30 * short_timeout});

    for (size_t rank = 0; rank < m_world_size; ++rank)
        requests[rank].set_input_tensor(exact_input(rank));
    OV_EXPECT_THROW_HAS_SUBSTRING(run_ranks(requests), ov::Exception, "");
}

// A rank whose inference fails before a collective fails its peers' call at once, not after the timeout.
// Folding [1, n] into [2, n / 2] runs for an even n and fails for an odd one, which only the last rank gets.
TEST_P(MPCollectiveContractTest, ARankThatFailsBeforeACollectiveFailsItsPeersAtOnce) {
    constexpr int64_t long_timeout = 60000;
    auto contexts = create_contexts({}, long_timeout);
    auto requests = compile(contexts, [&](uint32_t rank) {
        auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1});
        auto pairs = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, {2, -1});
        auto fold = std::make_shared<ov::op::v1::Reshape>(x, pairs, false);
        auto reduce = std::make_shared<CollectiveAllReduce>(fold, rank, ranks(), 0, 0, ReduceOp::SUM);
        return std::make_shared<ov::Model>(ov::OutputVector{reduce}, ov::ParameterVector{x});
    });
    auto run_with_last_rank_folding = [&](size_t last_elements) {
        for (size_t rank = 0; rank < m_world_size; ++rank)
            requests[rank].set_input_tensor(
                exact_input(rank, {1, rank + 1 == m_world_size ? last_elements : elements}));
        run_ranks(requests);
    };
    run_with_last_rank_folding(elements);
    const auto started = std::chrono::steady_clock::now();
    OV_EXPECT_THROW_HAS_SUBSTRING(run_with_last_rank_folding(elements - 1), ov::Exception, "");
    EXPECT_LT(std::chrono::steady_clock::now() - started, std::chrono::milliseconds{long_timeout / 4});
}

// A rank whose tensors fail the request's check before its inference starts fails its peers' call at once too.
TEST_P(MPCollectiveContractTest, ARankWhoseTensorsFailTheCheckFailsItsPeersAtOnce) {
    constexpr int64_t long_timeout = 60000;
    auto contexts = create_contexts({}, long_timeout);
    auto requests = compile_allreduce(contexts);
    std::vector<ov::Tensor> inputs;
    for (size_t rank = 0; rank < m_world_size; ++rank) {
        inputs.push_back(exact_input(rank));
        requests[rank].set_input_tensor(inputs.back());
    }
    run_ranks(requests);
    inputs.back().set_shape({1, elements - 1});
    const auto started = std::chrono::steady_clock::now();
    OV_EXPECT_THROW_HAS_SUBSTRING(run_ranks(requests), ov::Exception, "");
    EXPECT_LT(std::chrono::steady_clock::now() - started, std::chrono::milliseconds{long_timeout / 4});
}

// ---- Memory ----

TEST_P(MPCollectiveContractTest, HostTensorsOfAnyRankAreReadByEveryRank) {
    auto contexts = create_contexts();
    auto requests = compile_allreduce(contexts);
    for (size_t rank = 0; rank < m_world_size; ++rank) {
        auto host = contexts[(rank + 1) % m_world_size].create_host_tensor(ov::element::f32, {1, elements});
        exact_input(rank).copy_to(host);
        requests[rank].set_input_tensor(host);
    }
    run_ranks(requests);
    const auto factor = static_cast<float>(m_world_size * (m_world_size + 1) / 2);
    std::vector<float> expected(elements);
    for (size_t i = 0; i < elements; ++i)
        expected[i] = factor * static_cast<float>(i % 7);
    for (size_t rank = 0; rank < m_world_size; ++rank)
        expect_values(requests[rank].get_output_tensor(), expected, 0.0f, rank);
}

// The rank models' constants are views into one host buffer; what the plugin reads after compilation is
// its own copy, never the buffer in place.
TEST_P(MPCollectiveContractTest, ConstantsAreViewsAndAreNotReadInPlace) {
    ov::Tensor weights(ov::element::f32, {m_world_size, elements});
    for (size_t rank = 0; rank < m_world_size; ++rank) {
        auto* row = weights.data<float>() + rank * elements;
        for (size_t i = 0; i < elements; ++i)
            row[i] = static_cast<float>(rank + 1);
    }
    auto contexts = create_contexts();
    auto requests = compile(contexts, [&](uint32_t rank) {
        const size_t r = rank;
        ov::Tensor view(weights, {r, 0}, {r + 1, elements});
        auto x = make_input();
        auto add = std::make_shared<ov::op::v1::Add>(x, std::make_shared<ov::op::v0::Constant>(view));
        auto reduce = std::make_shared<CollectiveAllReduce>(add, rank, ranks(), 0, 0, ReduceOp::SUM);
        return std::make_shared<ov::Model>(ov::OutputVector{reduce}, ov::ParameterVector{x});
    });
    std::fill_n(weights.data<float>(), weights.get_size(), 1000.0f);

    const auto factor = static_cast<float>(m_world_size * (m_world_size + 1) / 2);
    for (size_t rank = 0; rank < m_world_size; ++rank)
        requests[rank].set_input_tensor(exact_input(rank));
    run_ranks(requests);
    std::vector<float> expected(elements);
    for (size_t i = 0; i < elements; ++i)
        expected[i] = factor * static_cast<float>(i % 7) + factor;
    for (size_t rank = 0; rank < m_world_size; ++rank)
        expect_values(requests[rank].get_output_tensor(), expected, 0.0f, rank);
}

TEST_P(MPCollectiveContractTest, RankLocalTensorsAreReadAndWrittenInPlace) {
    auto contexts = create_contexts();
    auto requests = compile_allreduce(contexts);
    std::vector<ov::RemoteTensor> outputs;
    for (size_t rank = 0; rank < m_world_size; ++rank) {
        auto input = contexts[rank].create_tensor(ov::element::f32, {1, elements}, {});
        auto output = contexts[rank].create_tensor(ov::element::f32, {1, elements}, {});
        EXPECT_EQ(input.get_device_name(), m_devices[rank]);
        input.copy_from(exact_input(rank));
        requests[rank].set_input_tensor(input);
        requests[rank].set_output_tensor(output);
        outputs.push_back(output);
    }
    run_ranks(requests);
    const auto factor = static_cast<float>(m_world_size * (m_world_size + 1) / 2);
    std::vector<float> expected(elements);
    for (size_t i = 0; i < elements; ++i)
        expected[i] = factor * static_cast<float>(i % 7);
    for (size_t rank = 0; rank < m_world_size; ++rank) {
        ov::Tensor host(ov::element::f32, {1, elements});
        outputs[rank].copy_to(host);
        expect_values(host, expected, 0.0f, rank);
    }
}

// ---- Memory accounting, bounded collective memory ----

// A fixed staging is allocated before the first inference and counted as used device memory while the
// contexts live.
TEST_P(MPCollectiveContractTest, DeviceMemoryCountsTheCollectiveMemoryBeforeTheFirstInference) {
    constexpr uint64_t staging = uint64_t{8} << 20;
    for (const auto& device : m_devices)
        m_core.get_default_context(device);
    const auto before = device_memory(m_core, m_devices[0]);
    EXPECT_GT(before.total, 0u);
    EXPECT_GT(before.max_allocation, 0u);
    EXPECT_LE(before.used, before.total);
    {
        auto contexts = create_contexts([&](ov::AnyMap& params) {
            params[ov::mp::internal::communication_buffer_size.name()] = staging;
        });
        auto requests = compile_allreduce(contexts);
        EXPECT_GE(device_memory(m_core, m_devices[0]).used, before.used + staging);
        expect_exact_sum(requests);
    }
    EXPECT_EQ(device_memory(m_core, m_devices[0]).used, before.used);
}

// 8 KiB of staging is smaller than the 16 KiB payload, which therefore goes in chunks.
TEST_P(MPCollectiveContractTest, APayloadLargerThanTheStagingIsReducedExactly) {
    auto contexts = create_contexts([](ov::AnyMap& params) {
        params[ov::mp::internal::communication_buffer_size.name()] = uint64_t{8192};
    });
    auto requests = compile_allreduce(contexts);
    expect_exact_sum(requests);
}

// MP reports the memory left for the caches it allocates on the contexts from the used device memory.
TEST_P(MPCollectiveContractTest, DeviceMemoryCountsTheTensorsOfTheContext) {
    constexpr size_t floats = size_t{4} << 20;
    auto contexts = create_contexts();
    const auto before = device_memory(m_core, m_devices[0]).used;
    {
        auto tensor = contexts[0].create_tensor(ov::element::f32, {floats}, {});
        EXPECT_GE(device_memory(m_core, m_devices[0]).used, before + floats * sizeof(float));
    }
    EXPECT_EQ(device_memory(m_core, m_devices[0]).used, before);
}

// The caches MP allocates on the contexts are copied in blocks at byte offsets, the way MP zeroes, grows and
// copies them: host blocks in, one block onto another in place, a prefix into a bigger tensor.
TEST_P(MPCollectiveContractTest, TensorsOfTheContextAreCopiedInBlocks) {
    const ov::Shape cache{4, 2, 16, 8};
    const ov::Shape block{1, 2, 16, 8};
    auto contexts = create_contexts();
    const auto tensor = ov::get_tensor_impl(contexts[0].create_tensor(ov::element::f32, cache, {}));
    auto& remote = dynamic_cast<ov::IRemoteTensor&>(*tensor._ptr);
    const size_t block_bytes = remote.get_strides().front();
    for (size_t index = 0; index < cache[0]; ++index) {
        const auto host = ov::make_tensor(ov::element::f32, block);
        std::fill_n(static_cast<float*>(host->data()), host->get_size(), static_cast<float>(index + 1));
        remote.copy_from(host, 0, index * block_bytes, block);
    }
    remote.copy_to(tensor._ptr, 2 * block_bytes, 3 * block_bytes, block);
    const auto grown = ov::get_tensor_impl(contexts[0].create_tensor(ov::element::f32, {6, 2, 16, 8}, {}));
    remote.copy_to(grown._ptr, 0, 0, cache);

    for (const auto& [name, copy] : {std::make_pair("the cache", tensor), std::make_pair("the grown cache", grown)}) {
        const auto host = ov::make_tensor(ov::element::f32, copy->get_shape());
        dynamic_cast<ov::IRemoteTensor&>(*copy._ptr).copy_to(host);
        const auto* data = static_cast<const float*>(host->data());
        const std::vector<float> expected{1, 2, 3, 3};
        for (size_t index = 0; index < expected.size(); ++index)
            for (size_t i = 0; i < ov::shape_size(block); ++i)
                ASSERT_EQ(data[index * ov::shape_size(block) + i], expected[index]) << name << ", block " << index;
    }
}

// ---- Caches the orchestrator allocates ----

TEST_P(MPCollectiveContractTest, ReportsNoCacheGroupsForAModelWithoutCaches) {
    auto contexts = create_contexts();
    const auto compiled = m_core.compile_model(make_allreduce_model(0, ranks()), contexts[0]);
    const auto groups =
        compiled.get_property(ov::mp::internal::cache_groups.name()).as<std::vector<ov::AttentionCache::GroupInfo>>();
    EXPECT_TRUE(groups.empty()) << groups.size() << " cache groups";
}

constexpr size_t pa_head_size = 16;
constexpr size_t pa_group = 2;  // query heads per KV head
constexpr size_t pa_out_features = 32;

/// Paged attention over `kv_heads` KV heads, then the projection [pa_out_features, query features] -- reduced
/// over the group when `world_size` is more than one. Its inputs are named; the cache inputs are left open.
std::shared_ptr<ov::Model> make_paged_attention_model(size_t kv_heads,
                                                      const std::vector<float>& o_proj,
                                                      uint32_t rank,
                                                      uint32_t world_size) {
    const auto q_features = static_cast<int64_t>(kv_heads * pa_group * pa_head_size);
    const auto kv_features = static_cast<int64_t>(kv_heads * pa_head_size);
    ov::ParameterVector parameters;
    const auto parameter = [&](const std::string& name, const ov::element::Type& type, const ov::PartialShape& shape) {
        parameters.push_back(std::make_shared<ov::op::v0::Parameter>(type, shape));
        parameters.back()->set_friendly_name(name);
        parameters.back()->output(0).set_names({name});
        return parameters.back();
    };
    const auto tokens = ov::Dimension::dynamic();
    const auto i32_scalar = [](int32_t value) {
        return ov::op::v0::Constant::create(ov::element::i32, ov::Shape{}, {value});
    };
    const auto empty = [](const ov::element::Type& type) {
        return ov::op::v0::Constant::create(type, ov::Shape{0}, std::vector<int32_t>{});
    };
    const ov::OutputVector arguments{
        parameter("query", ov::element::f32, {tokens, q_features}),
        parameter("key", ov::element::f32, {tokens, kv_features}),
        parameter("value", ov::element::f32, {tokens, kv_features}),
        parameter("key_cache.0", ov::element::dynamic, ov::PartialShape::dynamic(4)),
        parameter("value_cache.0", ov::element::dynamic, ov::PartialShape::dynamic(4)),
        parameter("past_lens", ov::element::i32, {-1}),
        parameter("subsequence_begins", ov::element::i32, {-1}),
        parameter("block_indices", ov::element::i32, {-1}),
        parameter("block_indices_begins", ov::element::i32, {-1}),
        ov::op::v0::Constant::create(ov::element::f32, {}, {1.0f / std::sqrt(static_cast<float>(pa_head_size))}),
        i32_scalar(0),  // sliding window
        empty(ov::element::f32),
        parameter("max_context_len", ov::element::i32, {}),
        empty(ov::element::i32),
        empty(ov::element::i32),
        empty(ov::element::i32),
        empty(ov::element::f32),
        empty(ov::element::f32),
        i32_scalar(0),
        i32_scalar(0),
        empty(ov::element::f32),  // sinks
        i32_scalar(0),
        empty(ov::element::i32),
        empty(ov::element::i32),
        empty(ov::element::i32),
        empty(ov::element::i32),  // token type ids
        empty(ov::element::u8),
        empty(ov::element::i32)};
    auto attention = std::make_shared<ov::op::PagedAttentionExtension>(arguments);
    attention->get_rt_info()["num_k_heads"] = kv_heads;
    attention->get_rt_info()["num_v_heads"] = kv_heads;
    attention->get_rt_info()["k_head_size"] = pa_head_size;
    attention->get_rt_info()["v_head_size"] = pa_head_size;
    std::shared_ptr<ov::Node> output = std::make_shared<ov::op::v0::MatMul>(
        attention->output(0),
        ov::op::v0::Constant::create(ov::element::f32, {pa_out_features, static_cast<size_t>(q_features)}, o_proj),
        false,
        true);
    if (world_size > 1)
        output = std::make_shared<CollectiveAllReduce>(output, rank, world_size, 0, 0, ReduceOp::SUM);
    return std::make_shared<ov::Model>(ov::OutputVector{output}, parameters);
}

// A state next to a collective is each rank's own: read, written from host memory (as MP slices it) and reset.
TEST_P(MPCollectiveContractTest, StatesOfARankModelAreReadWrittenAndReset) {
    auto contexts = create_contexts();
    auto requests = compile(contexts, [&](uint32_t rank) {
        auto x = make_input();
        auto reduce = std::make_shared<CollectiveAllReduce>(x, rank, ranks(), 0, 0, ReduceOp::SUM);
        auto variable = std::make_shared<ov::op::util::Variable>(
            ov::op::util::VariableInfo{ov::PartialShape{1, elements}, ov::element::f32, "total"});
        auto past = std::make_shared<ov::op::v6::ReadValue>(
            ov::op::v0::Constant::create(ov::element::f32, {1, elements}, {0.0f}),
            variable);
        auto total = std::make_shared<ov::op::v1::Add>(past, reduce);
        auto assign = std::make_shared<ov::op::v6::Assign>(total, variable);
        return std::make_shared<ov::Model>(ov::OutputVector{total}, ov::SinkVector{assign}, ov::ParameterVector{x});
    });
    const auto factor = static_cast<float>(m_world_size * (m_world_size + 1) / 2);
    const auto sum = [&](size_t i) {
        return factor * static_cast<float>(i % 7);
    };
    const auto infer_after = [&](const std::function<float(size_t)>& past) {
        for (size_t rank = 0; rank < m_world_size; ++rank)
            requests[rank].set_input_tensor(exact_input(rank));
        run_ranks(requests);
        std::vector<float> expected(elements);
        for (size_t i = 0; i < elements; ++i)
            expected[i] = past(i) + sum(i);
        for (size_t rank = 0; rank < m_world_size; ++rank)
            expect_values(requests[rank].get_output_tensor(), expected, 0.0f, rank);
    };
    const auto fill = [](float value) {
        ov::Tensor tensor(ov::element::f32, {1, elements});
        std::fill_n(tensor.data<float>(), tensor.get_size(), value);
        return tensor;
    };

    infer_after([](size_t) {
        return 0.0f;
    });
    infer_after(sum);
    std::vector<float> twice(elements);
    for (size_t i = 0; i < elements; ++i)
        twice[i] = 2 * sum(i);
    for (size_t rank = 0; rank < m_world_size; ++rank) {
        auto states = requests[rank].query_state();
        ASSERT_EQ(states.size(), 1u) << "rank " << rank;
        expect_values(states[0].get_state(), twice, 0.0f, rank);
        states[0].set_state(fill(10.0f));
    }
    infer_after([](size_t) {
        return 10.0f;
    });
    for (auto& request : requests)
        request.reset_state();
    infer_after([](size_t) {
        return 0.0f;
    });
}

// A row-parallel projection the way MP cuts one: each rank holds its input features of an int4 weight and
// reduces its partial sum, a residual is added after, and the sequence length changes from call to call.
TEST_P(MPCollectiveContractTest, ARowParallelInt4ProjectionFollowsTheSequenceLength) {
    const size_t shard = 24;  // even: a rank's int4 weight is whole bytes
    const size_t in_features = shard * m_world_size;
    constexpr size_t out_features = 64;
    const auto weight = [](size_t o, size_t i) {
        return static_cast<uint8_t>((o * 7 + i * 3) % 16);
    };
    const auto scale = [](size_t o) {
        return 0.01f * static_cast<float>(1 + o % 3);
    };
    const auto activation = [](size_t token, size_t i) {
        return 0.25f * static_cast<float>((token * 3 + i) % 5) - 0.5f;
    };
    const auto residual_of = [](size_t token, size_t o) {
        return 0.5f * static_cast<float>((token + o) % 3);
    };

    auto contexts = create_contexts();
    auto requests = compile(contexts, [&](uint32_t rank) {
        auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32,
                                                         ov::PartialShape{1, -1, static_cast<int64_t>(shard)});
        auto residual =
            std::make_shared<ov::op::v0::Parameter>(ov::element::f32,
                                                    ov::PartialShape{1, -1, static_cast<int64_t>(out_features)});
        std::vector<uint8_t> weights;
        std::vector<float> scales;
        for (size_t o = 0; o < out_features; ++o) {
            for (size_t i = 0; i < shard; ++i)
                weights.push_back(weight(o, rank * shard + i));
            scales.push_back(scale(o));
        }
        auto decompressed = std::make_shared<ov::op::v1::Multiply>(
            std::make_shared<ov::op::v1::Subtract>(
                std::make_shared<ov::op::v0::Convert>(
                    ov::op::v0::Constant::create(ov::element::u4, {out_features, shard}, weights),
                    ov::element::f32),
                std::make_shared<ov::op::v0::Convert>(
                    ov::op::v0::Constant::create(ov::element::u4, {}, std::vector<uint8_t>{8}),
                    ov::element::f32)),
            ov::op::v0::Constant::create(ov::element::f32, {out_features, 1}, scales));
        auto partial = std::make_shared<ov::op::v0::MatMul>(x, decompressed, false, true);
        auto reduce = std::make_shared<CollectiveAllReduce>(partial, rank, ranks(), 0, 0, ReduceOp::SUM);
        auto output = std::make_shared<ov::op::v1::Add>(reduce, residual);
        return std::make_shared<ov::Model>(ov::OutputVector{output}, ov::ParameterVector{x, residual});
    });

    for (const size_t tokens : {16, 1, 5}) {
        SCOPED_TRACE(std::to_string(tokens) + " tokens");
        ov::Tensor residual(ov::element::f32, {1, tokens, out_features});
        std::vector<float> expected(tokens * out_features);
        for (size_t token = 0; token < tokens; ++token) {
            for (size_t o = 0; o < out_features; ++o) {
                float value = residual_of(token, o);
                for (size_t i = 0; i < in_features; ++i)
                    value += activation(token, i) * (static_cast<float>(weight(o, i)) - 8.0f) * scale(o);
                residual.data<float>()[token * out_features + o] = residual_of(token, o);
                expected[token * out_features + o] = value;
            }
        }
        for (size_t rank = 0; rank < m_world_size; ++rank) {
            ov::Tensor x(ov::element::f32, {1, tokens, shard});
            for (size_t token = 0; token < tokens; ++token)
                for (size_t i = 0; i < shard; ++i)
                    x.data<float>()[token * shard + i] = activation(token, rank * shard + i);
            requests[rank].set_input_tensor(0, x);
            requests[rank].set_input_tensor(1, residual);
        }
        run_ranks(requests);
        // A device may compute in f16 and quantize the activations of an int4 projection (GPU does it dynamically),
        // so the result is near, not exact: 1% of the largest output.
        float largest = 0.0f;
        for (const auto value : expected)
            largest = std::max(largest, std::abs(value));
        for (size_t rank = 0; rank < m_world_size; ++rank)
            expect_values(requests[rank].get_output_tensor(), expected, 0.01f * largest, rank);
        expect_same_bits(requests);
    }
}

// A rank's paged attention: the device reports the cache of the rank model, the cache is allocated on the rank's
// context, and a prefill, then a decode step over the rank's heads, projected and reduced, give what the whole
// model gives on one device.
TEST_P(MPCollectiveContractTest, PagedAttentionOfARankRunsOnTheCacheOfItsContext) {
    const size_t kv_heads = m_world_size;
    const size_t q_features = kv_heads * pa_group * pa_head_size;
    const size_t rank_q_features = pa_group * pa_head_size;
    std::vector<float> o_proj(pa_out_features * q_features);
    for (size_t o = 0; o < pa_out_features; ++o)
        for (size_t i = 0; i < q_features; ++i)
            o_proj[o * q_features + i] = 0.05f * static_cast<float>((o * 13 + i * 7) % 11) - 0.25f;
    // Pinned, so that neither side compresses the cache: a quantized cache rounds the two runs differently.
    const ov::AnyMap config{ov::hint::kv_cache_precision(ov::element::f16)};

    auto whole = m_core.compile_model(make_paged_attention_model(kv_heads, o_proj, 0, 1), m_devices[0], config);
    auto contexts = create_contexts();
    auto requests = compile(
        contexts,
        [&](uint32_t rank) {
            std::vector<float> part(pa_out_features * rank_q_features);
            for (size_t o = 0; o < pa_out_features; ++o)
                std::copy_n(o_proj.begin() + o * q_features + rank * rank_q_features,
                            rank_q_features,
                            part.begin() + o * rank_q_features);
            return make_paged_attention_model(1, part, rank, ranks());
        },
        config);

    // The cache of each model, as MP reads and allocates it: one group of the two cache inputs.
    constexpr size_t steps_tokens = 6;
    auto whole_request = whole.create_infer_request();
    std::vector<int32_t> table;
    const auto allocate = [&](const ov::CompiledModel& compiled, ov::InferRequest& request, ov::RemoteContext context) {
        const auto groups = compiled.get_property(ov::mp::internal::cache_groups.name())
                                .as<std::vector<ov::AttentionCache::GroupInfo>>();
        ASSERT_EQ(groups.size(), 1u);
        const auto& group = groups[0];
        EXPECT_EQ(group.kind, ov::AttentionCache::GroupInfo::Kind::KEY_VALUE);
        ASSERT_GT(group.block_size, 0u);
        ASSERT_EQ(group.tensors.size(), 2u);
        const size_t needed = (steps_tokens + group.block_size - 1) / group.block_size;
        size_t block_bytes = 0;
        for (const auto& tensor : group.tensors) {
            EXPECT_TRUE(tensor.name == "key_cache.0" || tensor.name == "value_cache.0") << tensor.name;
            EXPECT_EQ(tensor.layer, 0u) << tensor.name;
            auto shape = tensor.shape;
            shape[0] = static_cast<int64_t>(needed + 2);
            block_bytes += ov::shape_size(shape.to_shape()) / (needed + 2) * tensor.element_type.size();
            request.set_tensor(tensor.name, context.create_tensor(tensor.element_type, shape.to_shape(), {}));
        }
        EXPECT_EQ(group.block_size_in_bytes, block_bytes);
        // Blocks 2.. hold the sequence, so that a block index is not its position.
        table.resize(needed);
        std::iota(table.begin(), table.end(), 2);
    };
    ASSERT_NO_FATAL_FAILURE(allocate(whole, whole_request, m_core.get_default_context(m_devices[0])));
    for (size_t rank = 0; rank < m_world_size; ++rank)
        ASSERT_NO_FATAL_FAILURE(allocate(requests[rank].get_compiled_model(), requests[rank], contexts[rank]));

    int32_t past = 0;
    for (const size_t tokens : {size_t{5}, size_t{1}}) {
        SCOPED_TRACE(std::to_string(past) + " cached tokens");
        const auto query = random_input(static_cast<uint32_t>(past + 1), {tokens, q_features});
        const auto key = random_input(static_cast<uint32_t>(past + 2), {tokens, kv_heads * pa_head_size});
        const auto value = random_input(static_cast<uint32_t>(past + 3), {tokens, kv_heads * pa_head_size});
        const auto i32 = [](const std::vector<int32_t>& values) {
            ov::Tensor tensor(ov::element::i32, {values.size()});
            std::copy(values.begin(), values.end(), tensor.data<int32_t>());
            return tensor;
        };
        const auto set_step = [&](ov::InferRequest& request) {
            request.set_tensor("past_lens", i32({past}));
            request.set_tensor("subsequence_begins", i32({0, static_cast<int32_t>(tokens)}));
            request.set_tensor("block_indices", i32(table));
            request.set_tensor("block_indices_begins", i32({0, static_cast<int32_t>(table.size())}));
            ov::Tensor context_len(ov::element::i32, {});
            *context_len.data<int32_t>() = past + static_cast<int32_t>(tokens);
            request.set_tensor("max_context_len", context_len);
        };
        set_step(whole_request);
        whole_request.set_tensor("query", query);
        whole_request.set_tensor("key", key);
        whole_request.set_tensor("value", value);
        whole_request.infer();
        for (size_t rank = 0; rank < m_world_size; ++rank) {
            set_step(requests[rank]);
            requests[rank].set_tensor("query", columns(query, rank * rank_q_features, rank_q_features));
            requests[rank].set_tensor("key", columns(key, rank * pa_head_size, pa_head_size));
            requests[rank].set_tensor("value", columns(value, rank * pa_head_size, pa_head_size));
        }
        run_ranks(requests);

        const auto reference = whole_request.get_output_tensor();
        const std::vector<float> expected(reference.data<const float>(),
                                          reference.data<const float>() + reference.get_size());
        // The cache is f16 and the ranks round their partial projections before the sum.
        for (size_t rank = 0; rank < m_world_size; ++rank)
            expect_values(requests[rank].get_output_tensor(), expected, 2e-2f, rank);
        expect_same_bits(requests);
        past += static_cast<int32_t>(tokens);
    }
}

}  // namespace

}  // namespace behavior
}  // namespace test
}  // namespace ov
