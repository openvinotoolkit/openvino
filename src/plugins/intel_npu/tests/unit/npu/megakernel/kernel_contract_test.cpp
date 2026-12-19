// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// A Session on a kernel contract that is not the layer-table one: the session and the step planner depend only on
// KernelContract. These tests run on the host with no NPU.

#include <gtest/gtest.h>

#include <string>

#include "megakernel_test_utils.hpp"

namespace intel_npu::megakernel::test {
namespace {

// Wires every kernel with the buffers the mock device reads and records what the session asks of it.
class RecordingContract final : public KernelContract {
public:
    struct Prepared {
        std::size_t kernel;
        std::size_t n;
        std::size_t pos;
        bool wantLogits;
    };

    RecordingContract(Package& package, const Allocate& allocate, std::vector<std::string>& calls) : m_calls(calls) {
        const std::vector<std::shared_ptr<GraphKernel>> kernels{package.decodeKernel(), package.prefillKernel()};
        for (const auto& kernel : kernels) {
            m_kernels.push_back(kernel);
            m_params.push_back({allocate(kConfigWords * 4),
                                allocate(kTableWords * 4),
                                allocate(16),
                                allocate(16),
                                allocate(kPrefillTokens * 4),
                                allocate(kVocab * 4),
                                allocate(kWorkers * kSlotWords * 4)});
        }
    }

    std::vector<Prepared> prepared;

    std::size_t kernelCount() const override {
        return m_kernels.size();
    }
    const std::shared_ptr<GraphKernel>& compiled(std::size_t kernel) const override {
        return m_kernels[kernel];
    }
    const std::vector<void*>& params(std::size_t kernel) const override {
        return m_params[kernel];
    }
    bool stateHolds(std::size_t, std::size_t) const override {
        return true;
    }
    void reset() override {
        m_calls.push_back("reset");
    }
    void useLongRope(bool) override {}
    void validate(std::size_t, std::size_t) const override {}
    std::size_t maxStepTokens() const override {
        return kPrefillTokens;
    }
    void prepare(std::size_t kernel, const StepInput&, std::size_t n, std::size_t pos, bool wantLogits) override {
        prepared.push_back({kernel, n, pos, wantLogits});
        m_calls.push_back("prepare");
    }
    void armStatus(std::size_t) override {
        m_calls.push_back("arm");
    }
    void verifyStatus(std::size_t) const override {
        m_calls.push_back("verify");
    }
    void readLogits(std::size_t, float* logits, std::size_t count) const override {
        m_calls.push_back("read");
        for (std::size_t i = 0; i < std::min<std::size_t>(count, kVocab); ++i) {
            logits[i] = static_cast<float>(i) + 100.0f;
        }
    }

private:
    std::vector<std::string>& m_calls;
    std::vector<std::shared_ptr<GraphKernel>> m_kernels;
    std::vector<std::vector<void*>> m_params;
};

class MegakernelKernelContract : public ::testing::Test {
protected:
    void SetUp() override {
        loaded = load(dir);
        baseline = loaded.device->liveAllocations();
        session = std::make_unique<Session>(loaded.package,
                                            ContractFactory([this](Package& package, const Allocate& allocate) {
                                                auto contract =
                                                    std::make_unique<RecordingContract>(package, allocate, calls);
                                                recording = contract.get();
                                                return contract;
                                            }));
    }

    // The one-table fixture with pipeline.prefill_kv_only.
    TempPackage dir{replaceFirst(fixtureJson(),
                                 R"("kernels":{)",
                                 R"("pipeline":{"type":"llm","prefill_kv_only":true},"kernels":{)")};
    Loaded loaded;
    std::size_t baseline = 0;
    std::vector<std::string> calls;
    RecordingContract* recording = nullptr;
    std::unique_ptr<Session> session;  // last: it goes before the package
};

TEST_F(MegakernelKernelContract, TheSessionLaunchesWhatTheContractPreparedWithTheContractsParameters) {
    const auto tokens = ids(0, 1);
    std::vector<float> logits(kVocab);
    session->eval(tokens.data(), 1, 0, logits.data());

    EXPECT_EQ(calls, (std::vector<std::string>{"prepare", "arm", "verify", "read"}));
    ASSERT_EQ(loaded.device->launches.size(), 1u);
    EXPECT_EQ(loaded.device->launches[0].kernel, "decode");
    EXPECT_EQ(loaded.device->launches[0].params, recording->params(0));
    EXPECT_EQ(logits[3], 103.0f) << "the contract's logits reach the caller's buffer";
    EXPECT_EQ(session->position(), 1u);
}

TEST_F(MegakernelKernelContract, APrefillWithoutLogitsIsCutByThePlannerWhateverTheContract) {
    const auto tokens = ids(0, 4);
    std::vector<float> logits(kVocab);
    session->eval(tokens.data(), 4, 0, logits.data());

    ASSERT_EQ(recording->prepared.size(), 2u);
    EXPECT_EQ(recording->prepared[0].kernel, kPrefillKernel);
    EXPECT_EQ(recording->prepared[0].n, 3u);
    EXPECT_EQ(recording->prepared[0].pos, 0u);
    EXPECT_FALSE(recording->prepared[0].wantLogits);
    EXPECT_EQ(recording->prepared[1].kernel, kDecodeKernel);
    EXPECT_EQ(recording->prepared[1].n, 1u);
    EXPECT_EQ(recording->prepared[1].pos, 3u);
    EXPECT_TRUE(recording->prepared[1].wantLogits);
    ASSERT_EQ(loaded.device->launches.size(), 2u);
    EXPECT_EQ(loaded.device->launches[0].kernel, "prefill");
    EXPECT_EQ(loaded.device->launches[1].kernel, "decode");
}

TEST_F(MegakernelKernelContract, ResetAndSeekGoThroughTheContract) {
    const auto tokens = ids(0, 3);
    session->fill(tokens.data(), 3, 0);
    session->seek(1);
    EXPECT_EQ(session->position(), 1u);
    session->reset();
    EXPECT_EQ(calls.back(), "reset");
    EXPECT_EQ(session->position(), 0u);
}

TEST_F(MegakernelKernelContract, TheContractsMemoryGoesWithTheSession) {
    EXPECT_GT(loaded.device->liveAllocations(), baseline);
    session.reset();
    EXPECT_EQ(loaded.device->liveAllocations(), baseline);
}

}  // namespace
}  // namespace intel_npu::megakernel::test
