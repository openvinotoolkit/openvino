// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "llm_rope_filler.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>

#include "openvino/op/parameter.hpp"
#include "openvino/runtime/make_tensor.hpp"
#include "util_xarch.hpp"

namespace {
namespace rope = ov::npuw::rope;

rope::CosSinSpec make_spec(float base = 10000.0f, size_t n_freq = 64, bool rotate_half = true) {
    rope::CosSinSpec spec{"npuw_rope_cos_0", "npuw_rope_sin_0", "position_ids", {}, {}, rotate_half};
    for (size_t k = 0; k < n_freq; ++k) {
        spec.inv_freq.push_back(1.0f / std::pow(base, static_cast<float>(k) / n_freq));
    }
    return spec;
}

// Independent copy of the old table arithmetic, with explicit positions.
void old_rows(const std::vector<float>& inv_freq,
              bool duplicate,
              const std::vector<int64_t>& positions,
              ov::float16* cos,
              ov::float16* sin) {
    const size_t width = inv_freq.size() * (duplicate ? 2 : 1);
    for (size_t k = 0; k < inv_freq.size(); ++k) {
        for (size_t row = 0; row < positions.size(); ++row) {
            const float x = inv_freq[k] * static_cast<float>(positions[row]);
            cos[row * width + k] = ov::float16(std::cos(x));
            sin[row * width + k] = ov::float16(std::sin(x));
            if (duplicate) {
                cos[row * width + k + inv_freq.size()] = cos[row * width + k];
                sin[row * width + k + inv_freq.size()] = sin[row * width + k];
            }
        }
    }
}

void expect_rows(const rope::CosSinSpec& spec,
                 const std::vector<int64_t>& positions,
                 rope::RopeMode mode,
                 const ov::float16* cos,
                 const ov::float16* sin) {
    const auto size = positions.size() * spec.row_width();
    std::vector<ov::float16> expected_cos(size), expected_sin(size);
    const auto& freq = mode == rope::RopeMode::Long && !spec.inv_freq_long.empty() ? spec.inv_freq_long : spec.inv_freq;
    old_rows(freq, spec.rotate_half, positions, expected_cos.data(), expected_sin.data());
    for (size_t i = 0; i < size; ++i) {
        ASSERT_NEAR(static_cast<float>(cos[i]), static_cast<float>(expected_cos[i]), 1e-3f) << i;
        ASSERT_NEAR(static_cast<float>(sin[i]), static_cast<float>(expected_sin[i]), 1e-3f) << i;
        auto ordered = [](ov::float16 value) {
            const auto bits = value.to_bits();
            return bits & 0x8000 ? 0x8000 - (bits & 0x7fff) : 0x8000 + bits;
        };
        ASSERT_LE(std::abs(ordered(cos[i]) - ordered(expected_cos[i])), 1) << "cos ULP at " << i;
        ASSERT_LE(std::abs(ordered(sin[i]) - ordered(expected_sin[i])), 1) << "sin ULP at " << i;
    }
}

TEST(RopeRows, KernelAndSpecMatchOldTableForPrefillChunks) {
    std::vector<std::vector<int64_t>> chunks{{0, 2047, 2048, 4096, 32768, 131071, -3}};
    for (int64_t start : {0, 2040, 4096 - 8, 32768 - 8, 1048576 - 15, -1048576}) {
        std::vector<int64_t> positions(16);
        std::iota(positions.begin(), positions.end(), start);
        chunks.push_back(positions);
    }
    for (float base : {10000.0f, 1000000.0f}) {
        for (size_t n_freq : {64u, 20u, 7u, 1u}) {
            for (bool duplicate : {true, false}) {
                const auto spec = make_spec(base, n_freq, duplicate);
                for (const auto& positions : chunks) {
                    SCOPED_TRACE(::testing::Message()
                                 << base << "/" << n_freq << "/" << duplicate << "/" << positions.front());
                    std::vector<ov::float16> cos(positions.size() * spec.row_width()), sin(cos.size());
                    ov::npuw::util::XARCH::rope_cos_sin_f16_rows(positions.data(),
                                                                 positions.size(),
                                                                 spec.inv_freq.data(),
                                                                 n_freq,
                                                                 duplicate,
                                                                 reinterpret_cast<uint16_t*>(cos.data()),
                                                                 reinterpret_cast<uint16_t*>(sin.data()));
                    expect_rows(spec, positions, rope::RopeMode::Short, cos.data(), sin.data());
                    spec.compute_rows(positions.data(),
                                      positions.size(),
                                      rope::RopeMode::Short,
                                      cos.data(),
                                      sin.data());
                    expect_rows(spec, positions, rope::RopeMode::Short, cos.data(), sin.data());
                }
            }
        }
    }
}

struct FakeRequest {
    rope::PortsMap ports;
    std::unordered_map<std::string, ov::Tensor> tensors;

    FakeRequest(const rope::CosSinSpec& spec, size_t rows, ov::element::Type pos_type = ov::element::i64) {
        add(spec.position_ids_input, pos_type, {1, rows});
        add(spec.cos_input, ov::element::f16, {1, rows, spec.row_width()});
        add(spec.sin_input, ov::element::f16, {1, rows, spec.row_width()});
    }

    void add(const std::string& name, ov::element::Type type, const ov::Shape& shape) {
        auto param = std::make_shared<ov::op::v0::Parameter>(type, shape);
        param->output(0).set_names({name});
        ports.emplace(name, param->output(0));
        tensors.emplace(name, ov::Tensor(type, shape));
    }

    rope::TensorGetter getter() {
        return [&](const auto& port) {
            return ov::get_tensor_impl(tensors.at(port.get_any_name()));
        };
    }

    void positions(const std::vector<int64_t>& positions) {
        auto& tensor = tensors.at("position_ids");
        ASSERT_EQ(tensor.get_size(), positions.size());
        if (tensor.get_element_type() == ov::element::i64) {
            std::copy(positions.begin(), positions.end(), tensor.data<int64_t>());
        } else {
            std::copy(positions.begin(), positions.end(), tensor.data<int32_t>());
        }
    }

    void expect(const rope::CosSinSpec& spec,
                const std::vector<int64_t>& pos,
                rope::RopeMode mode = rope::RopeMode::Short) {
        expect_rows(spec,
                    pos,
                    mode,
                    tensors.at(spec.cos_input).data<ov::float16>(),
                    tensors.at(spec.sin_input).data<ov::float16>());
    }
};

TEST(RopeRows, GenerateMatchesOldRowsAtLargePositions) {
    rope::ModelRope model;
    model.find_or_add(make_spec());
    rope::RowFiller filler(model);
    FakeRequest request(model.specs()[0], 1);
    for (int64_t p : {0, 2047, 2048, 4096, 32768, -3}) {
        request.positions({p});
        filler.fill_cached(request.getter(), request.ports, rope::RopeMode::Short);
        request.expect(model.specs()[0], {p});
    }
}

TEST(RopeRows, GenerateRowsMatchFreshRowsAcrossWindowBoundariesAndUseLastPosition) {
    rope::ModelRope model;
    model.find_or_add(make_spec());
    rope::RowFiller filler(model);
    FakeRequest request(model.specs()[0], 1);
    for (int64_t p : {14, 15, 16, 17, 31, 32}) {
        request.positions({p});
        filler.fill_cached(request.getter(), request.ports, rope::RopeMode::Short);
        request.expect(model.specs()[0], {p});
        std::vector<ov::float16> cos(model.specs()[0].row_width()), sin(cos.size());
        model.specs()[0].compute_rows(&p, 1, rope::RopeMode::Short, cos.data(), sin.data());
        EXPECT_EQ(std::memcmp(cos.data(),
                              request.tensors.at(model.specs()[0].cos_input).data(),
                              cos.size() * sizeof(ov::float16)),
                  0);
        EXPECT_EQ(std::memcmp(sin.data(),
                              request.tensors.at(model.specs()[0].sin_input).data(),
                              sin.size() * sizeof(ov::float16)),
                  0);
    }
    FakeRequest padded(model.specs()[0], 2);
    padded.positions({0, 40});
    filler.fill_cached(padded.getter(), padded.ports, rope::RopeMode::Short);
    padded.expect(model.specs()[0], {0, 40});
}

TEST(RopeRows, PrefillReadsFinalOwnPositionsInBothIntegerTypes) {
    rope::ModelRope model;
    model.find_or_add(make_spec());
    for (auto type : {ov::element::i32, ov::element::i64}) {
        rope::RowFiller filler(model);
        FakeRequest request(model.specs()[0], 4, type);
        for (const auto& positions :
             {std::vector<int64_t>{-3, 0, 2048, 32768}, std::vector<int64_t>{4096, 4097, 4098, 4099}}) {
            request.positions(positions);
            filler.fill(request.getter(), request.ports, rope::RopeMode::Short);
            request.expect(model.specs()[0], positions);
        }
    }
}

TEST(RopeRows, PrefillCopiesRowsOfRepeatedPositions) {
    rope::ModelRope model;
    model.find_or_add(make_spec());
    const auto& spec = model.specs()[0];
    for (auto type : {ov::element::i32, ov::element::i64}) {
        rope::RowFiller filler(model);
        FakeRequest request(spec, 8, type);
        for (const auto& positions : {std::vector<int64_t>{0, 0, 0, 0, 5, 6, 7, 7},
                                      std::vector<int64_t>{0, 0, 0, 0, 0, 0, 0, 0},
                                      std::vector<int64_t>{3, 3, 9, 9, 9, 10, 11, 11}}) {
            SCOPED_TRACE(::testing::Message() << type << "/" << positions.front() << "/" << positions.back());
            for (const auto& name : {spec.cos_input, spec.sin_input}) {
                auto& tensor = request.tensors.at(name);
                std::fill_n(tensor.data<ov::float16>(),
                            tensor.get_size(),
                            ov::float16(std::numeric_limits<float>::quiet_NaN()));
            }
            request.positions(positions);
            filler.fill(request.getter(), request.ports, rope::RopeMode::Short);
            request.expect(spec, positions);
        }
    }
}

TEST(RopeRows, LongModeSwitchInvalidatesTheGenerateWindow) {
    auto spec = make_spec();
    spec.inv_freq_long = make_spec(1000000.0f).inv_freq;
    rope::ModelRope model;
    model.find_or_add(spec);
    rope::RowFiller filler(model);
    FakeRequest request(spec, 1);
    for (const auto& [p, mode] : {std::pair<int64_t, rope::RopeMode>{15, rope::RopeMode::Short},
                                  {16, rope::RopeMode::Long},
                                  {16, rope::RopeMode::Short},
                                  {16, rope::RopeMode::Long}}) {
        request.positions({p});
        filler.fill_cached(request.getter(), request.ports, mode);
        request.expect(spec, {p}, mode);
    }
}

TEST(RopeRows, RegistryIdentityUsesContentNotGeneratedNames) {
    rope::ModelRope model;
    auto spec = make_spec();
    EXPECT_EQ(model.find_or_add(spec), 0u);
    spec.cos_input = "other_cos";
    spec.sin_input = "other_sin";
    EXPECT_EQ(model.find_or_add(spec), 0u);
    auto other = spec;
    other.inv_freq[0] = 0.5f;
    EXPECT_EQ(model.find_or_add(other), 1u);
    EXPECT_EQ(model.specs().size(), 2u);
}

TEST(RopeRows, RegistryRejectsSecondDistinctLongSpec) {
    auto spec = make_spec();
    spec.inv_freq_long = make_spec(1000000.0f).inv_freq;
    rope::ModelRope model;
    EXPECT_EQ(model.find_or_add(spec), 0u);
    EXPECT_TRUE(model.has_longrope());
    EXPECT_EQ(model.longrope().inv_freq_long, spec.inv_freq_long);
    EXPECT_EQ(model.find_or_add(spec), 0u);
    spec.inv_freq[0] = 0.5f;
    EXPECT_THROW(model.find_or_add(spec), ov::Exception);
}

TEST(RopeRows, MissingInputsFailLoudlyButUnknownPortsAreOrdinaryInputs) {
    auto spec = make_spec();
    rope::ModelRope empty, model;
    model.find_or_add(spec);
    rope::RowFiller empty_filler(empty), filler(model);
    FakeRequest request(spec, 1);
    EXPECT_NO_THROW(empty_filler.validate_ports(request.ports));
    EXPECT_NO_THROW(filler.validate_ports(request.ports));
    request.ports.erase(spec.position_ids_input);
    EXPECT_THROW(filler.validate_ports(request.ports), ov::Exception);
    EXPECT_THROW(filler.fill_cached(request.getter(), request.ports, rope::RopeMode::Short), ov::Exception);
    request.ports.erase(spec.sin_input);
    EXPECT_THROW(filler.validate_ports(request.ports), ov::Exception);
    EXPECT_THROW(filler.fill(request.getter(), request.ports, rope::RopeMode::Short), ov::Exception);
}

TEST(RopeRows, ShapeMismatchFailsLoudly) {
    auto spec = make_spec();
    rope::ModelRope model;
    model.find_or_add(spec);
    rope::RowFiller filler(model);
    FakeRequest request(spec, 2);
    request.tensors.at(spec.cos_input).set_shape({1, 1, spec.row_width()});
    EXPECT_THROW(filler.fill(request.getter(), request.ports, rope::RopeMode::Short), ov::Exception);
}

TEST(RopeRows, ModeRuleUsesMaximumNonNegativePositionInBothIntegerTypes) {
    rope::ModelRope ordinary, longrope;
    ordinary.find_or_add(make_spec());
    auto spec = make_spec();
    spec.inv_freq_long = make_spec(1000000.0f).inv_freq;
    longrope.find_or_add(spec);
    for (const auto& [positions, expected] :
         {std::pair<std::vector<int64_t>, rope::RopeMode>{{-7, -1}, rope::RopeMode::Short},
          {{-1, 15}, rope::RopeMode::Short},
          {{16, -1, 0}, rope::RopeMode::Long}}) {
        const auto max = *std::max_element(positions.begin(), positions.end());
        EXPECT_EQ(ordinary.mode(max, 16), rope::RopeMode::Short);
        EXPECT_EQ(longrope.mode(max, 16), expected);
        for (auto type : {ov::element::i32, ov::element::i64}) {
            FakeRequest request(spec, positions.size(), type);
            request.positions(positions);
            const auto tensor = ov::get_tensor_impl(request.tensors.at("position_ids"));
            EXPECT_EQ(ordinary.mode(tensor, 16), rope::RopeMode::Short);
            EXPECT_EQ(longrope.mode(tensor, 16), expected);
        }
    }
    EXPECT_EQ(longrope.mode(-1, 0), rope::RopeMode::Short);
    EXPECT_EQ(longrope.mode(0, 0), rope::RopeMode::Long);
    EXPECT_EQ(ordinary.mode(std::numeric_limits<int64_t>::max(), 0), rope::RopeMode::Short);
    EXPECT_EQ(longrope.mode(std::numeric_limits<int64_t>::max(), std::numeric_limits<uint64_t>::max()),
              rope::RopeMode::Short);
}

TEST(RopeRows, PortValidationChecksOnlyRegisteredPairsAndAllowsStageSubsets) {
    rope::ModelRope model;
    auto spec = make_spec();
    model.find_or_add(spec);
    rope::RowFiller filler(model);
    EXPECT_NO_THROW(filler.validate_ports({}));
    FakeRequest request(spec, 2);
    request.add("npuw_rope_position", ov::element::i64, {1, 2});
    EXPECT_NO_THROW(filler.validate_ports(request.ports));
    for (const auto& shape :
         {ov::PartialShape{1, 2, 1}, ov::PartialShape{2, 2, 128}, ov::PartialShape{1, ov::Dimension::dynamic(), 128}}) {
        auto param = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, shape);
        auto ports = request.ports;
        ports.at(spec.cos_input) = param->output(0);
        EXPECT_THROW(filler.validate_ports(ports), ov::Exception);
    }
    auto wrong_type = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 2, 128});
    request.ports.at(spec.sin_input) = wrong_type->output(0);
    EXPECT_THROW(filler.validate_ports(request.ports), ov::Exception);
}

TEST(RopeRows, GenerateAcceptsFullSignedPositionRange) {
    rope::ModelRope model;
    model.find_or_add(make_spec());
    rope::RowFiller filler(model);
    FakeRequest request(model.specs()[0], 1);
    for (int64_t p : {std::numeric_limits<int64_t>::min(),
                      std::numeric_limits<int64_t>::max(),
                      int64_t{1} << 40,
                      -(int64_t{1} << 40)}) {
        request.positions({p});
        EXPECT_NO_THROW(filler.fill_cached(request.getter(), request.ports, rope::RopeMode::Short));
        request.expect(model.specs()[0], {p});
    }
}

TEST(RopeRows, LargeAnglesUseAccurateReductionInVectorAndScalarLanes) {
    auto spec = make_spec(10000.0f, 20);
    spec.inv_freq[0] = 10000000000.0f;
    spec.inv_freq.back() = std::numeric_limits<float>::max() / 4;
    const std::vector<int64_t> positions{1, -3};
    std::vector<ov::float16> cos(positions.size() * spec.row_width()), sin(cos.size());
    spec.compute_rows(positions.data(), positions.size(), rope::RopeMode::Short, cos.data(), sin.data());
    expect_rows(spec, positions, rope::RopeMode::Short, cos.data(), sin.data());
}

template <typename F>
double median_us(F&& body) {
    std::vector<double> times;
    for (size_t rep = 0; rep < 25; ++rep) {
        const auto start = std::chrono::steady_clock::now();
        body();
        const auto stop = std::chrono::steady_clock::now();
        times.push_back(std::chrono::duration<double, std::micro>(stop - start).count());
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

TEST(DISABLED_RopeRowsBench, KernelOldBuildAndLookup) {
    for (size_t n_freq : {64u, 128u}) {
        auto spec = make_spec(10000.0f, n_freq);
        const size_t width = spec.row_width();
        std::vector<int64_t> table_positions(32768);
        std::iota(table_positions.begin(), table_positions.end(), 0);
        std::vector<ov::float16> table_cos(table_positions.size() * width), table_sin(table_cos.size());
        old_rows(spec.inv_freq, true, table_positions, table_cos.data(), table_sin.data());
        std::vector<ov::float16> cos(table_cos.size()), sin(cos.size());
        for (size_t rows : {1024u, 16u}) {
            std::vector<int64_t> positions(rows);
            std::iota(positions.begin(), positions.end(), 2040);
            const auto kernel = median_us([&] {
                spec.compute_rows(positions.data(), rows, rope::RopeMode::Short, cos.data(), sin.data());
            });
            const auto old = median_us([&] {
                old_rows(spec.inv_freq, true, positions, cos.data(), sin.data());
            });
            std::cout << "ROPE_BENCH D=" << width << " rows=" << rows << " kernel_us=" << kernel
                      << " old_scalar_us=" << old << "\n";
        }
        for (size_t rows : {1024u, 1u}) {
            const auto lookup = median_us([&] {
                std::memcpy(cos.data(), table_cos.data() + 2040 * width, rows * width * sizeof(ov::float16));
                std::memcpy(sin.data(), table_sin.data() + 2040 * width, rows * width * sizeof(ov::float16));
            });
            std::cout << "ROPE_BENCH D=" << width << " rows=" << rows << " lookup_us=" << lookup << "\n";
        }
        for (size_t rows : {4096u, 32768u}) {
            std::vector<int64_t> positions(rows);
            std::iota(positions.begin(), positions.end(), 0);
            const auto build = median_us([&] {
                ov::Tensor built_cos(ov::element::f16, {1, rows, width});
                ov::Tensor built_sin(ov::element::f16, {1, rows, width});
                std::fill_n(built_cos.data<ov::float16>(), built_cos.get_size(), ov::float16(0.0f));
                std::fill_n(built_sin.data<ov::float16>(), built_sin.get_size(), ov::float16(0.0f));
                old_rows(spec.inv_freq, true, positions, built_cos.data<ov::float16>(), built_sin.data<ov::float16>());
            });
            std::cout << "ROPE_BENCH D=" << width << " rows=" << rows << " old_table_build_us=" << build << "\n";
        }
        EXPECT_EQ(cos[0], table_cos[2040 * width]);
        rope::ModelRope model;
        model.find_or_add(spec);
        rope::RowFiller filler(model);
        for (size_t rows : {4096u, 32768u}) {
            std::vector<int64_t> positions(rows, 0);
            std::iota(positions.end() - 16, positions.end(), 0);
            FakeRequest request(spec, rows);
            request.positions(positions);
            const auto get = request.getter();
            auto* padded_cos = request.tensors.at(spec.cos_input).data<ov::float16>();
            auto* padded_sin = request.tensors.at(spec.sin_input).data<ov::float16>();
            const auto all_rows = median_us([&] {
                spec.compute_rows(positions.data(), rows, rope::RopeMode::Short, padded_cos, padded_sin);
            });
            const auto padded_fill = median_us([&] {
                filler.fill(get, request.ports, rope::RopeMode::Short);
            });
            request.expect(spec, positions);
            std::cout << "ROPE_BENCH D=" << width << " rows=" << rows << " live_rows=16 padded_fill_us=" << padded_fill
                      << " all_rows_us=" << all_rows << "\n";
        }
    }
}
}  // namespace
