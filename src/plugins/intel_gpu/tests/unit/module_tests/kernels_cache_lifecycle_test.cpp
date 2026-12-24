// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "impls/ocl/kernels_cache.hpp"
#include "intel_gpu/runtime/engine.hpp"
#include "intel_gpu/runtime/stream.hpp"

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <future>
#include <sstream>

using namespace cldnn;
using namespace testing;

namespace {

class CacheTestDevice : public device {
public:
    const device_info& get_info() const override { return _info; }
    memory_capabilities get_mem_caps() const override { return memory_capabilities({}); }
    bool is_same(device::ptr other) override { return other.get() == this; }
    void initialize() override {}
    bool is_initialized() const override { return true; }
    void set_mem_caps(const memory_capabilities&) override {}

private:
    device_info _info{};
};

class CacheTestEngine : public engine {
public:
    CacheTestEngine() : engine(std::make_shared<CacheTestDevice>()) {}
    MOCK_METHOD(engine_types, type, (), (const, override));
    MOCK_METHOD(runtime_types, runtime_type, (), (const, override));
    MOCK_METHOD(backend_types, backend_type, (), (const, override));
    MOCK_METHOD(memory_ptr, allocate_memory, (const layout&, allocation_type, bool), (override));
    MOCK_METHOD(memory_ptr, reinterpret_handle, (const layout&, shared_mem_params), (override));
    MOCK_METHOD(memory_ptr, create_subbuffer, (const memory&, const layout&, size_t), (override));
    MOCK_METHOD(memory_ptr, create_hostbuffer, (void*, size_t, allocation_type, layout), (override));
    MOCK_METHOD(memory_ptr, create_hostbuffer, (const void*, size_t, allocation_type, layout, bool), (override));
    MOCK_METHOD(memory_ptr, reinterpret_buffer, (const memory&, const layout&), (override));
    MOCK_METHOD(memory_ptr, import_buffer, (const layout&, ov::intel_gpu::os_handle_param), (override));
    MOCK_METHOD(bool, is_the_same_buffer, (const memory&, const memory&), (const, override));
    MOCK_METHOD(allocation_type, get_default_allocation_type, (), (const, override));
    MOCK_METHOD(void*, get_user_context, (runtime_types), (const, override));
    MOCK_METHOD(stream_ptr, create_stream, (const ExecutionConfig&), (const, override));
    MOCK_METHOD(stream_ptr, create_stream, (const ExecutionConfig&, void*), (const, override));
    MOCK_METHOD(std::shared_ptr<kernel_builder>, create_kernel_builder, (), (const, override));
    MOCK_METHOD(allocation_type, detect_usm_allocation_type, (const void*), (const, override));
#ifdef ENABLE_ONEDNN_FOR_GPU
    MOCK_METHOD(void, create_onednn_engine, (const ExecutionConfig&), (override));
#endif
};

class CacheTestBuilder : public kernel_builder {
public:
    MOCK_METHOD(void, build_kernels,
                (const void*, size_t, KernelFormat, const std::string&, std::vector<kernel::ptr>&),
                (const, override));
};

class CacheTestKernel : public kernel {
public:
    explicit CacheTestKernel(std::string id) : _id(std::move(id)) {}
    kernel::ptr clone(bool) const override { return std::make_shared<CacheTestKernel>(_id); }
    bool is_same(const kernel& other) const override { return other.get_id() == _id; }
    std::string get_id() const override { return _id; }
    std::vector<uint8_t> get_binary() const override { return {_id.begin(), _id.end()}; }
    std::string get_build_log() const override { return {}; }

private:
    std::string _id;
};

// Start all batch workers together, and wait for every task before returning.
class ConcurrentCacheExecutor : public ov::threading::ITaskExecutor {
public:
    void run(ov::threading::Task task) override { task(); }
    void run_and_wait(const std::vector<ov::threading::Task>& tasks) override {
        std::promise<void> start;
        auto ready = start.get_future().share();
        std::vector<std::future<void>> futures;
        for (const auto& task : tasks) {
            futures.push_back(std::async(std::launch::async, [task, ready] {
                ready.wait();
                task();
            }));
        }
        start.set_value();
        for (auto& future : futures) {
            future.get();
        }
    }
};

class CacheTestExecutor : public ov::threading::ITaskExecutor {
public:
    MOCK_METHOD(void, run, (ov::threading::Task), (override));
    MOCK_METHOD(void, run_and_wait, (const std::vector<ov::threading::Task>&), (override));
};

std::vector<std::shared_ptr<kernel_string>> make_sources(size_t count) {
    std::vector<std::shared_ptr<kernel_string>> sources;
    for (size_t i = 0; i < count; ++i) {
        auto source = std::make_shared<kernel_string>();
        source->entry_point = "kernel_" + std::to_string(i);
        source->str = source->entry_point;
        source->batch_compilation = false;
        sources.push_back(source);
    }
    return sources;
}

std::string read_kernel_id(const void* src, size_t size) {
    std::istringstream stream(std::string(static_cast<const char*>(src), size));
    std::string id;
    stream >> id;
    return id;
}

void build_test_kernel(const void* src, size_t size, KernelFormat, const std::string&, std::vector<kernel::ptr>& out) {
    out.push_back(std::make_shared<CacheTestKernel>(read_kernel_id(src, size)));
}

}  // namespace

TEST(kernels_cache_lifecycle, empty_operations_do_not_create_builder) {
    StrictMock<CacheTestEngine> engine;
    EXPECT_CALL(engine, create_kernel_builder()).Times(0);
    kernels_cache cache(engine, ExecutionConfig{}, 0);
    kernel_impl_params params;
    EXPECT_TRUE(cache.compile(params, {}).empty());
    cache.add_kernels_source(params, {});
    EXPECT_NO_THROW(cache.build_all());

    std::stringstream serialized;
    BinaryOutputBuffer ob(serialized);
    cache.save(ob);
    BinaryInputBuffer ib(serialized, engine);
    EXPECT_NO_THROW(cache.load(ib));
    cache.reset();
    EXPECT_NO_THROW(cache.build_all());
}

TEST(kernels_cache_lifecycle, concurrent_batches_share_one_builder_and_preserve_kernel_order) {
    StrictMock<CacheTestEngine> engine;
    auto builder = std::make_shared<StrictMock<CacheTestBuilder>>();
    EXPECT_CALL(engine, create_kernel_builder()).Times(1).WillOnce(Return(builder));
    constexpr size_t count = 8;
    EXPECT_CALL(*builder, build_kernels(_, _, KernelFormat::SOURCE, _, _))
        .Times(count).WillRepeatedly(Invoke(build_test_kernel));

    kernels_cache cache(engine, ExecutionConfig{}, 0, std::make_shared<ConcurrentCacheExecutor>());
    kernel_impl_params params;
    cache.add_kernels_source(params, make_sources(count));
    cache.build_all();
    auto kernels = cache.get_kernels(params);
    ASSERT_EQ(kernels.size(), count);
    for (size_t i = 0; i < count; ++i) {
        EXPECT_EQ(kernels[i]->get_id(), "kernel_" + std::to_string(i));
    }
}

TEST(kernels_cache_lifecycle, failed_initialization_is_retried_and_reset_reuses_builder) {
    StrictMock<CacheTestEngine> engine;
    auto builder = std::make_shared<StrictMock<CacheTestBuilder>>();
    EXPECT_CALL(engine, create_kernel_builder())
        .WillOnce(Throw(std::runtime_error("builder creation failed"))).WillOnce(Return(builder));
    EXPECT_CALL(*builder, build_kernels(_, _, KernelFormat::SOURCE, _, _))
        .Times(2).WillRepeatedly(Invoke(build_test_kernel));
    kernels_cache cache(engine, ExecutionConfig{}, 0);
    kernel_impl_params params;
    EXPECT_THROW(cache.compile(params, make_sources(1)), std::runtime_error);
    EXPECT_EQ(cache.compile(params, make_sources(1)).at(params).size(), 1u);
    cache.reset();
    EXPECT_EQ(cache.compile(params, make_sources(1)).at(params).size(), 1u);
}

TEST(kernels_cache_lifecycle, builder_initialization_failure_prevents_batch_dispatch) {
    StrictMock<CacheTestEngine> engine;
    auto executor = std::make_shared<StrictMock<CacheTestExecutor>>();
    EXPECT_CALL(engine, create_kernel_builder())
        .Times(1).WillOnce(Throw(std::runtime_error("builder creation failed")));
    EXPECT_CALL(*executor, run(_)).Times(0);
    EXPECT_CALL(*executor, run_and_wait(_)).Times(0);

    kernels_cache cache(engine, ExecutionConfig{}, 0, executor);
    kernel_impl_params params;
    cache.add_kernels_source(params, make_sources(8));
    try {
        cache.build_all();
        FAIL() << "Expected builder initialization to fail";
    } catch (const std::runtime_error& error) {
        EXPECT_STREQ(error.what(), "builder creation failed");
    }
    EXPECT_THROW(cache.get_kernels(params), ov::Exception);
}

TEST(kernels_cache_lifecycle, parallel_failures_rethrow_first_batch) {
    StrictMock<CacheTestEngine> engine;
    auto builder = std::make_shared<StrictMock<CacheTestBuilder>>();
    EXPECT_CALL(engine, create_kernel_builder()).Times(1).WillOnce(Return(builder));
    constexpr size_t count = 8;
    EXPECT_CALL(*builder, build_kernels(_, _, KernelFormat::SOURCE, _, _))
        .Times(count).WillRepeatedly([](const void* src, size_t size, KernelFormat, const std::string&, std::vector<kernel::ptr>&) {
            throw std::runtime_error(read_kernel_id(src, size));
        });
    kernels_cache cache(engine, ExecutionConfig{}, 0, std::make_shared<ConcurrentCacheExecutor>());
    kernel_impl_params params;
    cache.add_kernels_source(params, make_sources(count));
    try {
        cache.build_all();
        FAIL() << "Expected a batch compilation error";
    } catch (const std::runtime_error& error) {
        EXPECT_STREQ(error.what(), "kernel_0");
    }
    EXPECT_THROW(cache.get_kernels(params), ov::Exception);
}

TEST(kernels_cache_lifecycle, fresh_cache_creates_builder_only_for_nonempty_binary_import) {
    StrictMock<CacheTestEngine> engine;
    EXPECT_CALL(engine, create_kernel_builder()).Times(0);
    kernels_cache source(engine, ExecutionConfig{}, 0);
    std::vector<kernel::ptr> kernels{std::make_shared<CacheTestKernel>("kernel_0")};
    source.add_to_cached_kernels(kernels);
    auto ids = source.get_cached_kernel_ids(kernels);
    std::stringstream serialized;
    BinaryOutputBuffer ob(serialized);
    source.save(ob);
    kernels_cache imported(engine, ExecutionConfig{}, 1);
    ASSERT_TRUE(Mock::VerifyAndClearExpectations(&engine));

    auto builder = std::make_shared<StrictMock<CacheTestBuilder>>();
    EXPECT_CALL(engine, create_kernel_builder()).Times(1).WillOnce(Return(builder));
    EXPECT_CALL(*builder, build_kernels(_, _, KernelFormat::NATIVE_BIN, _, _))
        .WillOnce(Invoke(build_test_kernel));
    BinaryInputBuffer ib(serialized, engine);
    imported.load(ib);
    ASSERT_EQ(ids.size(), 1u);
    EXPECT_EQ(imported.get_kernel_from_cached_kernels(ids[0])->get_id(), "kernel_0");
}
