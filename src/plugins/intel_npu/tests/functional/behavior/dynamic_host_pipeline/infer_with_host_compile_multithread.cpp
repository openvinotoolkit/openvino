// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <atomic>
#include <chrono>
#include <common_test_utils/ov_tensor_utils.hpp>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <future>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include "common_test_utils/ov_plugin_cache.hpp"
#include "common/utils.hpp"
#include "espcn_x2_model.hpp"
#include "intel_npu/npu_private_properties.hpp"
#include "openvino/openvino.hpp"
#include "openvino/runtime/intel_npu/properties.hpp"
#include "shared_test_classes/base/ov_behavior_test_utils.hpp"

namespace ov {
namespace test {
namespace behavior {

using InferWithHostCompileMTParams = std::tuple<std::string, ov::AnyMap, std::string>;

class InferWithHostCompileMultithreadTests : public testing::WithParamInterface<InferWithHostCompileMTParams>,
                                             public OVInferRequestTestBase {
public:
    static std::string getTestCaseName(testing::TestParamInfo<InferWithHostCompileMTParams> obj) {
        std::string targetDevice;
        ov::AnyMap cfg;
        std::string modelName;
        std::tie(targetDevice, cfg, modelName) = obj.param;
        std::replace(targetDevice.begin(), targetDevice.end(), ':', '.');
        std::ostringstream result;
        result << "targetDevice=" << targetDevice << "_";
        if (!cfg.empty()) {
            for (auto& configItem : cfg) {
                result << "configItem=" << configItem.first << "_";
                configItem.second.print(result);
                result << "_";
            }
        }
        result << "model=" << modelName;
        return result.str();
    }

    void SetUp() override {
        SKIP_IF_CURRENT_TEST_IS_DISABLED();

        std::tie(target_device, configuration, selectedModelName) = this->GetParam();
        configuration[ov::intel_npu::compile_log_level.name()] = ov::log::Level::ERR;
        #if !defined(OPENVINO_STATIC_LIBRARY) && !defined(USE_STATIC_IE)
            ov::test::utils::register_template_plugin(core);
        #endif  // !OPENVINO_STATIC_LIBRARY && !USE_STATIC_IE

        APIBaseTest::SetUp();
    }

    static std::shared_ptr<ov::Model> createModelByName(const std::string& modelName) {
        return createESPCNX2ModelByName(modelName);
    }

    void runZeroInputOutputTensorInfer(bool compilePerThread);

    static void runConcurrently(size_t threadCount,
                                const std::function<void(size_t)>& worker,
                                const std::function<void(const std::shared_future<void>&)>& beforeStart) {
        std::promise<void> startSignal;
        auto start = startSignal.get_future().share();
        std::vector<std::future<void>> futures;
        futures.reserve(threadCount);

        for (size_t i = 0; i < threadCount; ++i) {
            futures.emplace_back(std::async(std::launch::async, [i, &worker, start]() {
                start.wait();
                worker(i);
            }));
        }

        beforeStart(start);
        startSignal.set_value();

        std::vector<std::string> failures;
        for (size_t i = 0; i < futures.size(); ++i) {
            try {
                futures[i].get();
            } catch (const std::exception& e) {
                failures.push_back("thread " + std::to_string(i) + ": " + e.what());
            }
        }

        if (!failures.empty()) {
            std::ostringstream os;
            os << "Parallel execution failures (" << failures.size() << "):";
            for (const auto& message : failures) {
                os << "\n" << message;
            }
            FAIL() << os.str();
        }
    }

    static void runConcurrently(size_t threadCount, const std::function<void(size_t)>& worker) {
        runConcurrently(threadCount, worker, [](const std::shared_future<void>&) {});
    }

    static void runConcurrentlyAsync(size_t threadCount,
                                     const std::function<void(size_t)>& prepareInference,
                                     const std::function<void(size_t)>& startInference,
                                     const std::function<void(size_t)>& waitInference) {
        std::mutex mutex;
        std::condition_variable condition;
        size_t readyCount = 0;
        bool start = false;
        bool aborted = false;
        std::vector<std::future<void>> futures;
        futures.reserve(threadCount);

        for (size_t i = 0; i < threadCount; ++i) {
            futures.emplace_back(std::async(std::launch::async,
                                            [i,
                                             &prepareInference,
                                             &startInference,
                                             &waitInference,
                                             &mutex,
                                             &condition,
                                             &readyCount,
                                             &start,
                                             &aborted]() {
                                                try {
                                                    prepareInference(i);
                                                } catch (...) {
                                                    std::lock_guard<std::mutex> lock(mutex);
                                                    aborted = true;
                                                    condition.notify_all();
                                                    throw;
                                                }
                                                {
                                                    std::unique_lock<std::mutex> lock(mutex);
                                                    ++readyCount;
                                                    condition.notify_all();
                                                    condition.wait(lock, [&start, &aborted]() {
                                                        return start || aborted;
                                                    });
                                                    if (aborted) {
                                                        return;
                                                    }
                                                }
                                                startInference(i);
                                                waitInference(i);
                                            }));
        }

        {
            std::unique_lock<std::mutex> lock(mutex);
            condition.wait(lock, [&readyCount, threadCount, &aborted]() {
                return readyCount == threadCount || aborted;
            });
            start = true;
        }
        condition.notify_all();

        std::vector<std::string> failures;
        for (size_t i = 0; i < futures.size(); ++i) {
            try {
                futures[i].get();
            } catch (const std::exception& e) {
                failures.push_back("thread " + std::to_string(i) + ": " + e.what());
            }
        }

        if (!failures.empty()) {
            std::ostringstream os;
            os << "Parallel async execution failures (" << failures.size() << "):";
            for (const auto& message : failures) {
                os << "\n" << message;
            }
            FAIL() << os.str();
        }
    }

    static void runConcurrentlyAsync(size_t threadCount,
                                     const std::function<void(size_t)>& startInference,
                                     const std::function<void(size_t)>& waitInference) {
        runConcurrentlyAsync(threadCount, [](size_t) {}, startInference, waitInference);
    }

    // Requests differ by independent random patterns (distinct seeds) at a fixed small amplitude. DC offsets do
    // not work: after the 1/128 input scale, Tanh compresses large offsets below the comparison tolerance.
    static constexpr uint32_t kInputFillRange = 100;

    static ov::Tensor makeInputTensor(const std::shared_ptr<ov::Model>& model,
                                      const ov::Shape& shape,
                                      const int seed) {
        return ov::test::utils::create_and_fill_tensor(model->input().get_element_type(),
                                                       shape,
                                                       kInputFillRange,
                                                       0,
                                                       1,
                                                       seed);
    }

    static void inferAndCompare(ov::InferRequest& reqDynamic, ov::InferRequest& reqReference) {
        reqDynamic.infer();
        reqReference.infer();

        const auto npuOutputTensor = reqDynamic.get_output_tensor(0);
        const auto referenceOutputTensor = reqReference.get_output_tensor(0);
        // NPU HostCompile runs in reduced (f16-class) precision while the TEMPLATE reference is f32.
        ov::test::utils::compare(referenceOutputTensor, npuOutputTensor, npuOutputTensor.get_element_type(), 0.02, 0.02);
    }

    static void waitAndCompare(ov::InferRequest& reqDynamic, ov::InferRequest& reqReference) {
        reqDynamic.wait();
        compareWithReference(reqDynamic, reqReference);
    }

    static void compareWithReference(ov::InferRequest& reqDynamic, ov::InferRequest& reqReference) {
        reqReference.infer();

        const auto npuOutputTensor = reqDynamic.get_output_tensor(0);
        const auto referenceOutputTensor = reqReference.get_output_tensor(0);
        // NPU HostCompile runs in reduced (f16-class) precision while the TEMPLATE reference is f32.
        ov::test::utils::compare(referenceOutputTensor, npuOutputTensor, npuOutputTensor.get_element_type(), 0.02, 0.02);
    }

    static void setInputInferAndCompare(ov::InferRequest& reqDynamic,
                                        ov::InferRequest& reqReference,
                                        const ov::Tensor& inputTensor) {
        reqDynamic.set_input_tensor(0, inputTensor);
        reqReference.set_input_tensor(0, inputTensor);
        inferAndCompare(reqDynamic, reqReference);
    }

    static ov::Tensor makeZeroInputTensor(ov::RemoteContext& zeroContext,
                                          const std::shared_ptr<ov::Model>& model,
                                          const ov::Shape& shape,
                                          const int seed) {
        auto zeroInput = zeroContext.create_host_tensor(model->input().get_element_type(), shape);
        auto inputSource = makeInputTensor(model, shape, seed);
        if (inputSource.get_byte_size() != zeroInput.get_byte_size()) {
            OPENVINO_THROW("Source and zero input tensors have different byte sizes");
        }
        std::memcpy(zeroInput.data(), inputSource.data(), inputSource.get_byte_size());
        return zeroInput;
    }

protected:
    ov::AnyMap makeConfig(bool sharedQueue) const {
        auto cfg = configuration;
        cfg[ov::intel_npu::shared_common_queue.name()] = sharedQueue;
        return cfg;
    }

    ov::Core core;
    ov::AnyMap configuration;
    std::string selectedModelName;
    std::string target_device;
};

TEST_P(InferWithHostCompileMultithreadTests, MT_PerThreadCompileCreateInfer) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()

    constexpr size_t kThreadCount = 4;
    auto referenceModel = createModelByName(selectedModelName);
    const ov::Shape shape = makeInputShape(referenceModel, 1, false);
    ov::CompiledModel referenceCompiledModel;
    try {
        referenceCompiledModel = core.compile_model(referenceModel, ov::test::utils::DEVICE_TEMPLATE);
    } catch (const ov::Exception& e) {
        GTEST_SKIP() << "TEMPLATE plugin unavailable" << e.what();;
    }

    for (bool sharedQueue : {true, false}) {
        const auto cfg = makeConfig(sharedQueue);
        std::vector<std::shared_ptr<ov::InferRequest>> requests(kThreadCount);
        std::vector<std::shared_ptr<ov::InferRequest>> referenceRequests(kThreadCount);
        std::vector<ov::Tensor> inputs(kThreadCount);
        runConcurrentlyAsync(
            kThreadCount,
            [this, &cfg, &shape, &referenceCompiledModel, &requests, &referenceRequests, &inputs](size_t threadIdx) {
                auto model = createModelByName(selectedModelName);
                auto compiledModel = core.compile_model(model, target_device, cfg);
                requests[threadIdx] = std::make_shared<ov::InferRequest>(compiledModel.create_infer_request());
                referenceRequests[threadIdx] =
                    std::make_shared<ov::InferRequest>(referenceCompiledModel.create_infer_request());
                inputs[threadIdx] = makeInputTensor(model, shape, static_cast<int>(1 + threadIdx));
                requests[threadIdx]->set_input_tensor(0, inputs[threadIdx]);
                referenceRequests[threadIdx]->set_input_tensor(0, inputs[threadIdx]);
            },
            [&requests](size_t threadIdx) {
                requests[threadIdx]->start_async();
            },
            [&requests, &referenceRequests](size_t threadIdx) {
                waitAndCompare(*requests[threadIdx], *referenceRequests[threadIdx]);
            });
    }
}

// Negative control for the per-request seed spacing: distinct requests must produce outputs that differ by
// more than the comparison tolerance, so comparing one request's NPU output against another request's
// reference is rejected. This guards the concurrency checks against silently accepting cross-request swaps.
TEST_P(InferWithHostCompileMultithreadTests, MT_CrossRequestOutputMismatchIsRejected) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()

    auto referenceModel = createModelByName(selectedModelName);
    const ov::Shape shape = makeInputShape(referenceModel, 1, false);
    ov::CompiledModel referenceCompiledModel;
    try {
        referenceCompiledModel = core.compile_model(referenceModel, ov::test::utils::DEVICE_TEMPLATE);
    } catch (const ov::Exception& e) {
        GTEST_SKIP() << "TEMPLATE plugin unavailable" << e.what();
    }

    const auto cfg = makeConfig(/*sharedQueue=*/true);
    auto model = createModelByName(selectedModelName);
    ov::CompiledModel compiledModel;
    OV_ASSERT_NO_THROW(compiledModel = core.compile_model(model, target_device, cfg));

    auto npuRequestA = compiledModel.create_infer_request();
    auto referenceRequestA = referenceCompiledModel.create_infer_request();
    auto referenceRequestB = referenceCompiledModel.create_infer_request();

    // Adjacent seed pairs from the low and high end of the seeds used by the concurrent tests, at both shapes.
    const ov::Shape shapeLarge = makeInputShape(referenceModel, 1, true);
    const std::vector<std::tuple<ov::Shape, int, int>> cases = {
        {shape, 1, 2},
        {shape, 1023, 1024},
        {shapeLarge, 23, 24},
    };
    for (const auto& [caseShape, seedA, seedB] : cases) {
        const auto inputA = makeInputTensor(model, caseShape, seedA);
        const auto inputB = makeInputTensor(model, caseShape, seedB);
        npuRequestA.set_input_tensor(0, inputA);
        referenceRequestA.set_input_tensor(0, inputA);
        referenceRequestB.set_input_tensor(0, inputB);

        OV_ASSERT_NO_THROW(npuRequestA.infer());
        OV_ASSERT_NO_THROW(referenceRequestA.infer());
        OV_ASSERT_NO_THROW(referenceRequestB.infer());

        const auto npuOutputA = npuRequestA.get_output_tensor(0);
        const auto referenceOutputA = referenceRequestA.get_output_tensor(0);
        const auto referenceOutputB = referenceRequestB.get_output_tensor(0);
        const auto outputType = npuOutputA.get_element_type();

        // Matching request pair stays within the NPU-calibrated tolerance.
        OV_ASSERT_NO_THROW(ov::test::utils::compare(referenceOutputA, npuOutputA, outputType, 0.02, 0.02));

        // The other request's reference must be rejected, proving swapped outputs are detectable.
        ASSERT_THROW(ov::test::utils::compare(referenceOutputB, npuOutputA, outputType, 0.02, 0.02),
                     std::runtime_error);
    }
}

TEST_P(InferWithHostCompileMultithreadTests, MT_SingleCompileParallelCreateRequestAndInfer) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()

    constexpr size_t kThreadCount = 8;
    auto referenceModel = createModelByName(selectedModelName);
    const auto small = makeInputShape(referenceModel, 1, false);
    const auto large = makeInputShape(referenceModel, 1, true);
    ASSERT_NE(small, large);
    ov::CompiledModel referenceCompiledModel;
    try {
        referenceCompiledModel = core.compile_model(referenceModel, ov::test::utils::DEVICE_TEMPLATE);
    } catch (const ov::Exception& e) {
        GTEST_SKIP() << "TEMPLATE plugin unavailable" << e.what();;
    }

    for (bool sharedQueue : {true, false}) {
        const auto cfg = makeConfig(sharedQueue);
        auto model = createModelByName(selectedModelName);
        ov::CompiledModel compiledModel;
        OV_ASSERT_NO_THROW(compiledModel = core.compile_model(model, target_device, cfg));

        std::vector<std::shared_ptr<ov::InferRequest>> requests(kThreadCount);
        std::vector<std::shared_ptr<ov::InferRequest>> referenceRequests(kThreadCount);
        std::vector<ov::Tensor> inputs(kThreadCount);
        for (size_t round = 0; round < 2; ++round) {
            runConcurrentlyAsync(
                kThreadCount,
                [&](size_t threadIdx) {
                    const auto& shape = threadIdx % 2 == round ? small : large;
                    if (round == 0) {
                        requests[threadIdx] = std::make_shared<ov::InferRequest>(compiledModel.create_infer_request());
                        referenceRequests[threadIdx] =
                            std::make_shared<ov::InferRequest>(referenceCompiledModel.create_infer_request());
                    }
                    inputs[threadIdx] = makeInputTensor(model, shape, static_cast<int>(1 + threadIdx + round * kThreadCount));
                    requests[threadIdx]->set_input_tensor(0, inputs[threadIdx]);
                    referenceRequests[threadIdx]->set_input_tensor(0, inputs[threadIdx]);
                },
                [&requests](size_t threadIdx) { requests[threadIdx]->start_async(); },
                [&requests, &referenceRequests](size_t threadIdx) {
                    waitAndCompare(*requests[threadIdx], *referenceRequests[threadIdx]);
                });
        }
    }
}

TEST_P(InferWithHostCompileMultithreadTests, MT_PredictionFailureIsolatedFromSiblingRequests) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()
    auto model = createModelByName(selectedModelName);
    const auto large = makeInputShape(model, 1, true);
    const auto small = makeInputShape(model, 1, false);
    ov::CompiledModel reference;
    try {
        reference = core.compile_model(model, ov::test::utils::DEVICE_TEMPLATE);
    } catch (const ov::Exception& error) {
        GTEST_SKIP() << error.what();
    }
    for (bool shared : {true, false}) {
        SCOPED_TRACE(shared);
        auto compiled = core.compile_model(model, target_device, makeConfig(shared));
        auto first = compiled.create_infer_request();
        auto second = compiled.create_infer_request();
        auto third = compiled.create_infer_request();
        auto expected = reference.create_infer_request();
        ov::Tensor undersized(model->output().get_element_type(), makeOutputShape(selectedModelName, small));
        for (int round = 0; round < 2; ++round) {
            auto input = makeInputTensor(model, large, 1 + round);
            auto left = makeInputTensor(model, small, 3 + round);
            auto right = makeInputTensor(model, large, 5 + round);
            first.set_input_tensor(input);
            if (round == 0) {
                first.set_output_tensor(undersized);
            }
            second.set_input_tensor(left);
            third.set_input_tensor(right);
            second.start_async();
            third.start_async();
            first.start_async();
            if (round == 0) {
                try {
                    first.wait();
                    ADD_FAILURE() << "Undersized output accepted";
                } catch (const ov::Exception& error) {
                    EXPECT_NE(std::string(error.what()).find("User output tensor shape is smaller than predicted shape"),
                              std::string::npos) << error.what();
                }
                first = compiled.create_infer_request();
            } else {
                expected.set_input_tensor(input);
                waitAndCompare(first, expected);
            }
            expected.set_input_tensor(left);
            waitAndCompare(second, expected);
            expected.set_input_tensor(right);
            waitAndCompare(third, expected);
        }
    }
}

TEST_P(InferWithHostCompileMultithreadTests, MT_RequestChurnDuringIndependentInference) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()
    auto model = createModelByName(selectedModelName);
    ov::CompiledModel reference;
    try {
        reference = core.compile_model(model, ov::test::utils::DEVICE_TEMPLATE);
    } catch (const ov::Exception& error) {
        GTEST_SKIP() << error.what();
    }
    auto expected = reference.create_infer_request();
    bool observedBoth = true;
    for (bool shared : {true, false}) {
        auto compiled = core.compile_model(model, target_device, makeConfig(shared));
        auto persistent = compiled.create_infer_request();
        auto large = makeInputTensor(model, makeInputShape(model, 1, true), 17);
        persistent.set_input_tensor(large);
        int overlaps = 0;
        for (int round = 0; round < 4; ++round) {
            auto small = makeInputTensor(model, makeInputShape(model, 1, false), round + 1);
            ov::Tensor result;
            {
                auto transient = compiled.create_infer_request();
                transient.set_input_tensor(small);
                transient.start_async();
                persistent.start_async();
                auto next = compiled.create_infer_request();
                next.set_input_tensor(small);
                transient.wait();
                result = transient.get_output_tensor();
            }
            if (!persistent.wait_for(std::chrono::milliseconds{0})) {
                ++overlaps;
            }
            expected.set_input_tensor(large);
            waitAndCompare(persistent, expected);
            expected.set_input_tensor(small);
            expected.infer();
            ov::test::utils::compare(expected.get_output_tensor(), result, result.get_element_type(), 0.02, 0.02);
        }
        RecordProperty(shared ? "shared_in_flight" : "private_in_flight", overlaps);
        observedBoth = observedBoth && overlaps > 0;
    }
    if (!observedBoth && !HasFailure()) {
        GTEST_SKIP() << "Did not observe an outstanding request after destruction in both queue modes";
    }
}

TEST_P(InferWithHostCompileMultithreadTests, MT_ConcurrentInferThenSetPriorityAndInfer) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()

    constexpr size_t kThreadCount = 8;
    auto referenceModel = createModelByName(selectedModelName);
    const ov::Shape shape = makeInputShape(referenceModel, 1, false);
    ov::CompiledModel referenceCompiledModel;
    try {
        referenceCompiledModel = core.compile_model(referenceModel, ov::test::utils::DEVICE_TEMPLATE);
    } catch (const ov::Exception& e) {
        GTEST_SKIP() << "TEMPLATE plugin unavailable" << e.what();;
    }

    for (bool sharedQueue : {true, false}) {
        auto cfg = makeConfig(sharedQueue);
        cfg[ov::hint::model_priority.name()] = ov::hint::Priority::LOW;

        auto model = createModelByName(selectedModelName);
        ov::CompiledModel compiledModel;
        try {
            compiledModel = core.compile_model(model, target_device, cfg);
        } catch (const ov::Exception& e) {
            GTEST_SKIP() << "model priority is not supported: " << e.what();
        }

        std::vector<ov::InferRequest> requests;
        std::vector<ov::InferRequest> referenceRequests;
        requests.reserve(kThreadCount);
        referenceRequests.reserve(kThreadCount);
        for (size_t i = 0; i < kThreadCount; ++i) {
            requests.emplace_back(compiledModel.create_infer_request());
            referenceRequests.emplace_back(referenceCompiledModel.create_infer_request());
        }

        // Each phase uses fresh seeds so a request's data changes after every priority switch.
        std::vector<ov::Tensor> firstInputs;
        firstInputs.reserve(kThreadCount);
        for (size_t i = 0; i < kThreadCount; ++i) {
            firstInputs.emplace_back(makeInputTensor(model, shape, static_cast<int>(1 + i)));
            requests[i].set_input_tensor(0, firstInputs.back());
            referenceRequests[i].set_input_tensor(0, firstInputs.back());
        }
        runConcurrentlyAsync(
            kThreadCount,
            [&requests](size_t threadIdx) {
                requests[threadIdx].start_async();
            },
            [&requests, &referenceRequests](size_t threadIdx) {
                waitAndCompare(requests[threadIdx], referenceRequests[threadIdx]);
            });

        OV_ASSERT_NO_THROW(compiledModel.set_property({{ov::hint::model_priority.name(), ov::hint::Priority::HIGH}}));

        std::vector<ov::Tensor> secondInputs;
        secondInputs.reserve(kThreadCount);
        for (size_t i = 0; i < kThreadCount; ++i) {
            secondInputs.emplace_back(makeInputTensor(model, shape, static_cast<int>(1 + kThreadCount + i)));
            requests[i].set_input_tensor(0, secondInputs.back());
            referenceRequests[i].set_input_tensor(0, secondInputs.back());
        }
        runConcurrentlyAsync(
            kThreadCount,
            [&requests](size_t threadIdx) {
                requests[threadIdx].start_async();
            },
            [&requests, &referenceRequests](size_t threadIdx) {
                waitAndCompare(requests[threadIdx], referenceRequests[threadIdx]);
            });

        OV_ASSERT_NO_THROW(compiledModel.set_property({{ov::hint::model_priority.name(), ov::hint::Priority::LOW}}));

        std::vector<ov::Tensor> thirdInputs;
        thirdInputs.reserve(kThreadCount);
        for (size_t i = 0; i < kThreadCount; ++i) {
            thirdInputs.emplace_back(makeInputTensor(model, shape, static_cast<int>(1 + 2 * kThreadCount + i)));
            requests[i].set_input_tensor(0, thirdInputs.back());
            referenceRequests[i].set_input_tensor(0, thirdInputs.back());
        }
        runConcurrentlyAsync(
            kThreadCount,
            [&requests](size_t threadIdx) {
                requests[threadIdx].start_async();
            },
            [&requests, &referenceRequests](size_t threadIdx) {
                waitAndCompare(requests[threadIdx], referenceRequests[threadIdx]);
            });
    }
}

TEST_P(InferWithHostCompileMultithreadTests, MT_MultiCompiledModelsMultiRequestsMultiInfer) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()

    constexpr size_t kThreadCount = 4;
    constexpr size_t kModelCount = 3;
    constexpr size_t kRequestsPerModel = 2;
    constexpr size_t kInferLoops = 5;
    auto referenceModel = createModelByName(selectedModelName);
    const ov::Shape shapeLarge = makeInputShape(referenceModel, 1, true);
    const ov::Shape shapeSmall = makeInputShape(referenceModel, 1, false);
    ov::CompiledModel referenceCompiledModel;
    try {
        referenceCompiledModel = core.compile_model(referenceModel, ov::test::utils::DEVICE_TEMPLATE);
    } catch (const ov::Exception& e) {
        GTEST_SKIP() << "TEMPLATE plugin unavailable" << e.what();;
    }

    for (bool sharedQueue : {true, false}) {
        const auto cfg = makeConfig(sharedQueue);
        auto model = createModelByName(selectedModelName);

        std::vector<ov::CompiledModel> compiledModels;
        compiledModels.reserve(kModelCount);
        // Non-const on purpose: a const copy is still constant-folded and flagged as a redundant capture.
        size_t modelCount = kModelCount;
        auto producer = std::async(std::launch::async, [this, &compiledModels, &model, &cfg, modelCount]() {
            for (size_t i = 0; i < modelCount; ++i) {
                compiledModels.emplace_back(core.compile_model(model, target_device, cfg));
            }
        });
        producer.get();

        ASSERT_EQ(compiledModels.size(), kModelCount);

        std::atomic<size_t> successInferCount{0};
        std::vector<std::vector<ov::InferRequest>> requests(kThreadCount);
        std::vector<std::vector<ov::InferRequest>> referenceRequests(kThreadCount);
        std::vector<std::vector<ov::Tensor>> inputs(kThreadCount);
        for (size_t inferIdx = 0; inferIdx < kInferLoops; ++inferIdx) {
            const bool useAltShape = inferIdx == 1 || inferIdx >= 3;
            const auto& shape = useAltShape ? shapeSmall : shapeLarge;
            // Non-const on purpose - see the modelCount comment above.
            size_t requestsPerModel = kRequestsPerModel;
            runConcurrentlyAsync(
                kThreadCount,
                [model,
                 &compiledModels,
                 &referenceCompiledModel,
                 &requests,
                 &referenceRequests,
                 &inputs,
                 &shape,
                 inferIdx,
                 requestsPerModel](size_t threadIdx) {
                    const bool reuseBindings = inferIdx >= 3 && (threadIdx % 2 != inferIdx % 2);
                    if (reuseBindings) {
                        return;
                    }
                    if (requests[threadIdx].empty()) {
                        requests[threadIdx].reserve(compiledModels.size() * requestsPerModel);
                        referenceRequests[threadIdx].reserve(compiledModels.size() * requestsPerModel);
                    }
                    inputs[threadIdx].clear();
                    inputs[threadIdx].reserve(compiledModels.size() * requestsPerModel);
                    for (size_t modelIdx = 0; modelIdx < compiledModels.size(); ++modelIdx) {
                        for (size_t reqIdx = 0; reqIdx < requestsPerModel; ++reqIdx) {
                            if (inferIdx == 0) {
                                requests[threadIdx].emplace_back(compiledModels[modelIdx].create_infer_request());
                                referenceRequests[threadIdx].emplace_back(
                                    referenceCompiledModel.create_infer_request());
                            }
                            const int requestSeedIndex = static_cast<int>(
                                threadIdx * (compiledModels.size() * requestsPerModel) +
                                modelIdx * requestsPerModel + reqIdx);
                            const int seed = 1 + requestSeedIndex + static_cast<int>(inferIdx) * 1000;
                            inputs[threadIdx].emplace_back(makeInputTensor(model, shape, seed));
                            const size_t requestIdx = modelIdx * requestsPerModel + reqIdx;
                            requests[threadIdx][requestIdx].set_input_tensor(0, inputs[threadIdx].back());
                            referenceRequests[threadIdx][requestIdx].set_input_tensor(0, inputs[threadIdx].back());
                        }
                    }
                },
                [&requests](size_t threadIdx) {
                    for (auto& request : requests[threadIdx]) {
                        request.start_async();
                    }
                },
                [&requests, &referenceRequests, &successInferCount](size_t threadIdx) {
                    for (size_t requestIdx = 0; requestIdx < requests[threadIdx].size(); ++requestIdx) {
                        waitAndCompare(requests[threadIdx][requestIdx], referenceRequests[threadIdx][requestIdx]);
                        successInferCount.fetch_add(1, std::memory_order_relaxed);
                    }
                });
        }

        const size_t expectedInferCount = kThreadCount * kModelCount * kRequestsPerModel * kInferLoops;
        ASSERT_EQ(successInferCount.load(std::memory_order_relaxed), expectedInferCount)
            << "Unexpected total successful infer count";
    }
}

TEST_P(InferWithHostCompileMultithreadTests, MT_SingleCompileParallelZeroInputOutputTensorInfer) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()
    runZeroInputOutputTensorInfer(false);
}

void InferWithHostCompileMultithreadTests::runZeroInputOutputTensorInfer(bool compilePerThread) {
    constexpr size_t kThreadCount = 4;
    constexpr size_t kInferLoops = 3;
    auto referenceModel = createModelByName(selectedModelName);
    const ov::Shape shapeLarge = makeInputShape(referenceModel, 1, true);
    const ov::Shape shapeSmall = makeInputShape(referenceModel, 1, false);
    ov::CompiledModel referenceCompiledModel;
    try {
        referenceCompiledModel = core.compile_model(referenceModel, ov::test::utils::DEVICE_TEMPLATE);
    } catch (const ov::Exception& e) {
        GTEST_SKIP() << "TEMPLATE plugin unavailable" << e.what();;
    }

    for (bool sharedQueue : {true, false}) {
        const auto cfg = makeConfig(sharedQueue);
        std::vector<std::shared_ptr<ov::Model>> models(compilePerThread ? kThreadCount : 1);
        std::vector<ov::CompiledModel> compiledModels(models.size());
        if (!compilePerThread) {
            models.front() = createModelByName(selectedModelName);
            compiledModels.front() = core.compile_model(models.front(), target_device, cfg);
        }
        std::atomic<size_t> successInferCount{0};
        std::vector<std::shared_ptr<ov::InferRequest>> requests(kThreadCount);
        std::vector<std::shared_ptr<ov::InferRequest>> referenceRequests(kThreadCount);
        std::vector<ov::Tensor> inputs(kThreadCount);
        std::vector<ov::Tensor> outputs(kThreadCount);
        for (size_t inferIdx = 0; inferIdx < kInferLoops; ++inferIdx) {
            const bool useAltShape = (inferIdx % 2U) == 1U;
            const auto& shape = useAltShape ? shapeSmall : shapeLarge;
            runConcurrentlyAsync(
                kThreadCount,
                [this,
                      compilePerThread,
                      &models,
                      &compiledModels,
                      &cfg,
                 &referenceCompiledModel,
                 &requests,
                 &referenceRequests,
                 &inputs,
                 &outputs,
                 &shape,
                 inferIdx](size_t threadIdx) {
                          const auto index = compilePerThread ? threadIdx : 0;
                          auto& model = models[index];
                          auto& compiledModel = compiledModels[index];
                          if (compilePerThread && !model) {
                                model = createModelByName(selectedModelName);
                                compiledModel = core.compile_model(model, target_device, cfg);
                          }
                    if (!requests[threadIdx]) {
                        requests[threadIdx] = std::make_shared<ov::InferRequest>(compiledModel.create_infer_request());
                        referenceRequests[threadIdx] =
                            std::make_shared<ov::InferRequest>(referenceCompiledModel.create_infer_request());
                    }
                    auto zeroContext = core.get_default_context(target_device);
                    const int seed = static_cast<int>(100 + threadIdx * 11 + inferIdx);
                    inputs[threadIdx] = makeZeroInputTensor(zeroContext, model, shape, seed);
                    outputs[threadIdx] = zeroContext.create_host_tensor(model->output().get_element_type(),
                                                                        makeOutputShape(selectedModelName, shape));
                    requests[threadIdx]->set_tensor(model->input(), inputs[threadIdx]);
                    requests[threadIdx]->set_tensor(model->output(), outputs[threadIdx]);
                    referenceRequests[threadIdx]->set_input_tensor(0, inputs[threadIdx]);
                },
                [&requests](size_t threadIdx) {
                    requests[threadIdx]->start_async();
                },
                [&requests, &referenceRequests, &successInferCount](size_t threadIdx) {
                    waitAndCompare(*requests[threadIdx], *referenceRequests[threadIdx]);
                    successInferCount.fetch_add(1, std::memory_order_relaxed);
                });
            if (!compilePerThread && inferIdx == 0) {
                requests.front().reset();
            }
        }

        ASSERT_EQ(successInferCount.load(std::memory_order_relaxed), kThreadCount * kInferLoops)
            << "Unexpected successful zero tensor infer count";
    }
}

TEST_P(InferWithHostCompileMultithreadTests, MT_PerThreadCompileZeroInputOutputTensorInfer) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()
    runZeroInputOutputTensorInfer(true);
}

TEST_P(InferWithHostCompileMultithreadTests, MT_CompileAndInferOverlap) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()

    constexpr size_t kModelCount = 4;
    constexpr size_t kThreadCount = 4;
    auto referenceModel = createModelByName(selectedModelName);
    const ov::Shape shape = makeInputShape(referenceModel, 1, false);
    ov::CompiledModel referenceCompiledModel;
    try {
        referenceCompiledModel = core.compile_model(referenceModel, ov::test::utils::DEVICE_TEMPLATE);
    } catch (const ov::Exception& e) {
        GTEST_SKIP() << "TEMPLATE plugin unavailable" << e.what();;
    }

    for (bool sharedQueue : {true, false}) {
        const auto cfg = makeConfig(sharedQueue);
        auto model = createModelByName(selectedModelName);

        std::vector<ov::CompiledModel> compiledModels;
        compiledModels.reserve(kModelCount);
        // Non-const on purpose - see the modelCount comment in MT_MultiCompiledModelsMultiRequestsMultiInfer.
        size_t modelCount = kModelCount;
        std::mutex mutex;
        std::condition_variable cv;
        bool producerDone = false;
        std::exception_ptr producerException;
        using Clock = std::chrono::steady_clock;
        std::promise<void> requestReady;
        auto ready = requestReady.get_future();
        Clock::time_point compileStart, compileEnd, inferStart, inferEnd;

        std::atomic<size_t> nextModelIdx{0};
        std::atomic<size_t> successInferCount{0};
        std::future<void> producer;
        runConcurrently(
            kThreadCount,
            [model,
             &referenceCompiledModel,
             &shape,
             &compiledModels,
             &mutex,
             &cv,
             &producerDone,
             &producerException,
             &requestReady,
             &inferStart,
             &inferEnd,
             &nextModelIdx,
             &successInferCount](size_t threadIdx) {
                while (true) {
                    ov::CompiledModel compiledModel;
                    bool firstModel = false;
                    {
                        std::unique_lock<std::mutex> lock(mutex);
                        cv.wait(lock, [&compiledModels, &producerDone, &nextModelIdx]() {
                            return nextModelIdx.load(std::memory_order_relaxed) < compiledModels.size() || producerDone;
                        });
                        if (producerException) {
                            std::rethrow_exception(producerException);
                        }
                        const size_t idx = nextModelIdx.fetch_add(1, std::memory_order_relaxed);
                        if (idx >= compiledModels.size()) {
                            break;
                        }
                        compiledModel = compiledModels[idx];
                        firstModel = idx == 0;
                    }

                    auto reqDynamic = compiledModel.create_infer_request();
                    auto reqReference = referenceCompiledModel.create_infer_request();
                    auto input = makeInputTensor(model, shape, static_cast<int>(1 + threadIdx));
                    reqDynamic.set_input_tensor(0, input);
                    reqReference.set_input_tensor(0, input);
                    if (firstModel) {
                        requestReady.set_value();
                        inferStart = Clock::now();
                    }
                    reqDynamic.start_async();
                    reqDynamic.wait();
                    if (firstModel) {
                        inferEnd = Clock::now();
                    }
                    compareWithReference(reqDynamic, reqReference);
                    successInferCount.fetch_add(1, std::memory_order_relaxed);
                }
            },
            [this,
             &cfg,
             &model,
             &compiledModels,
             &mutex,
             &cv,
             &producerDone,
             &producerException,
             &ready,
             &compileStart,
             &compileEnd,
             &producer,
             modelCount](const std::shared_future<void>& start) {
                producer = std::async(std::launch::async,
                                      [this,
                                       &cfg,
                                       &model,
                                       &compiledModels,
                                       &mutex,
                                       &cv,
                                       &producerDone,
                                       &producerException,
                                       &ready,
                                       &compileStart,
                                       &compileEnd,
                                       start,
                                       modelCount]() {
                                          start.wait();
                                          try {
                                              for (size_t i = 0; i < modelCount; ++i) {
                                                  if (i == 1) {
                                                      if (ready.wait_for(std::chrono::seconds(30)) !=
                                                          std::future_status::ready) {
                                                          throw std::runtime_error("First request not ready");
                                                      }
                                                      compileStart = Clock::now();
                                                  }
                                                  auto compiledModel = core.compile_model(model, target_device, cfg);
                                                  if (i == 1) {
                                                      compileEnd = Clock::now();
                                                  }
                                                  {
                                                      std::lock_guard<std::mutex> lock(mutex);
                                                      compiledModels.push_back(compiledModel);
                                                  }
                                                  cv.notify_all();
                                              }
                                          } catch (...) {
                                              std::lock_guard<std::mutex> lock(mutex);
                                              producerException = std::current_exception();
                                              producerDone = true;
                                              cv.notify_all();
                                              return;
                                          }
                                          {
                                              std::lock_guard<std::mutex> lock(mutex);
                                              producerDone = true;
                                          }
                                          cv.notify_all();
                                      });
            });
        producer.get();

        EXPECT_LT(std::max(inferStart, compileStart), std::min(inferEnd, compileEnd))
            << "First NPU inference and second compilation did not overlap; shared queue=" << sharedQueue;
        ASSERT_EQ(successInferCount.load(std::memory_order_relaxed), kModelCount)
            << "Each compiled model should be consumed by one overlapping infer worker";
    }
}

const std::vector<ov::AnyMap> mtConfigs = {
    {
        {"NPU_COMPILER_TYPE", "PLUGIN"},
        {"NPU_COMPILATION_MODE", "HostCompile_Interpreter"},
        {"NPU_CREATE_EXECUTOR", "0"},
    },
    {
        {"NPU_COMPILER_TYPE", "PLUGIN"},
        {"NPU_COMPILATION_MODE", "HostCompile_Interpreter"},
    },
};

const std::vector<std::string> mtModelNames = {"ESPCN_x2_DynHW_H504xW672"};

INSTANTIATE_TEST_SUITE_P(smoke_BehaviorTests,
                         InferWithHostCompileMultithreadTests,
                         ::testing::Combine(::testing::Values(ov::test::utils::DEVICE_NPU),
                                            ::testing::ValuesIn(mtConfigs),
                                            ::testing::ValuesIn(mtModelNames)),
                         ov::test::utils::appendPlatformTypeTestName<InferWithHostCompileMultithreadTests>);

}  // namespace behavior
}  // namespace test
}  // namespace ov
