// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "npuw_transformations/canonicalize_kv_cache_layout.hpp"

#include <gtest/gtest.h>

#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <ostream>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "../llm_test_helpers.hpp"
#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/assign.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/read_value.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/pass/stateful_to_stateless.hpp"

namespace {

using ov::npuw::CanonicalizeKVCacheLayout;
using ov::npuw::KVAxesPosition;

constexpr int64_t HIDDEN = 32;
constexpr int64_t VOCAB = 32;
constexpr int64_t HEADS = 4;
constexpr int64_t HEAD_DIM = 8;

enum class CacheLayout { SEQ_HEADS, HEADS_SEQ };  // [B, S, H, D] appended on axis 1, or [B, H, S, D] on axis 2

// The shapes the head repetition of a [B, S, H, D] cache is written with.
enum class Repeat {
    SHAPE_OF,           // both targets gathered from the shape of the cache
    SPECIAL_ZERO,       // constant targets [1, 1, 1, R, 1] and [0, 0, H * R, D], as the GGUF frontend does
    INFERRED_BATCH,     // the Reshape target is [-1, seq, H * R, D]
    GATHERED,           // the Reshape target is Concat(Gather(shape, [0, 1]), [H * R, D])
    FLATTENED,          // the Reshape target [1, 4, H * R, D] mixes the batch and sequence axes
    SWAPPED,            // the Reshape target [seq, batch, H * R, D] exchanges them
    BATCH_REPEATED,     // the Broadcast repeats the batch as well as the heads
    WIDENED_BATCH,      // the Reshape target takes the batch from an i32 shape, converted to i64
    BOOLEAN_RESHAPE,    // the Reshape target is [i64(boolean(batch)), -1, H * R, D]
    BOOLEAN_BROADCAST,  // the Broadcast target takes i64(boolean(batch)) as the batch
    VECTOR_GATHER,      // R is element 1 of a vector; the Reshape target is [0, 0, -1, D]
    MATRIX_GATHER,      // R is element 0 of row 1 of a matrix, which read as a flat list would give 2
};

struct LayerSpec {
    CacheLayout layout = CacheLayout::SEQ_HEADS;
    int64_t kv_heads = 2;
    bool scaled_key = false;        // an op the pass does not know between the cache and attention
    bool reshaped_present = false;  // an identity Reshape between the append and the present state
};

struct DecoderSpec {
    std::vector<LayerSpec> layers{LayerSpec{}, LayerSpec{}};
    bool stateful = true;   // ReadValue/Assign, otherwise past/present ports with a beam_idx Gather
    bool history = false;   // one more state appended on axis 1 that attention does not read
    bool past_len = false;  // an output computed from the shape of the first past key
    Repeat repeat = Repeat::SHAPE_OF;
    bool side_output = false;  // an f32 cache: each Transpose is also an output, and attention reads it as f16
    int64_t query_heads = HEADS;
};

std::shared_ptr<ov::op::v0::Constant> i64(const std::vector<int64_t>& values) {
    return ov::op::v0::Constant::create(ov::element::i64, ov::Shape{values.size()}, values);
}

std::shared_ptr<ov::op::v0::Constant> i64_scalar(int64_t value) {
    return ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {value});
}

std::shared_ptr<ov::op::v0::Constant> weights(const ov::Shape& shape, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-0.3f, 0.3f);
    std::vector<float> values(ov::shape_size(shape));
    for (auto& value : values) {
        value = dist(rng);
    }
    return ov::op::v0::Constant::create(ov::element::f32, shape, values);
}

std::shared_ptr<ov::op::v1::Transpose> transpose(const ov::Output<ov::Node>& data, const std::vector<int64_t>& order) {
    return std::make_shared<ov::op::v1::Transpose>(data, i64(order));
}

ov::Output<ov::Node> dim_of(const ov::Output<ov::Node>& data, int64_t axis) {
    return std::make_shared<ov::op::v8::Gather>(std::make_shared<ov::op::v3::ShapeOf>(data),
                                                i64({axis}),
                                                i64_scalar(0));
}

// A small decoder shaped like the GGUF frontend's: per layer q, k and v projections, a cache kept as f16, head
// repetition with Unsqueeze/Broadcast/Reshape, and ScaledDotProductAttention.
std::shared_ptr<ov::Model> build_decoder(const DecoderSpec& spec) {
    auto input_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{-1, -1});
    input_ids->output(0).set_names({"input_ids"});
    auto attention_mask = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{-1, -1});
    attention_mask->output(0).set_names({"attention_mask"});
    auto position_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{-1, -1});
    position_ids->output(0).set_names({"position_ids"});
    auto beam_idx = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{-1});
    beam_idx->output(0).set_names({"beam_idx"});

    ov::ParameterVector parameters{input_ids, attention_mask, position_ids, beam_idx};
    ov::ResultVector results, extra_results;
    ov::SinkVector sinks;

    // One state: the past value and the closing op that takes the new cache.
    const auto make_state = [&](const std::string& name,
                                const std::string& past_name,
                                const std::string& present_name,
                                ov::element::Type type,
                                const ov::PartialShape& shape) {
        ov::Output<ov::Node> past;
        std::shared_ptr<ov::op::util::Variable> variable;
        if (spec.stateful) {
            variable = std::make_shared<ov::op::util::Variable>(ov::op::util::VariableInfo{shape, type, name});
            ov::Shape empty;
            for (const auto& dim : shape) {
                empty.push_back(dim.is_static() ? dim.get_length() : 0);
            }
            empty[0] = 1;
            auto init = ov::op::v0::Constant::create(type, empty, std::vector<float>{});
            auto read = std::make_shared<ov::op::v6::ReadValue>(init, variable);
            past = std::make_shared<ov::op::v8::Gather>(read, beam_idx, i64_scalar(0));
        } else {
            auto parameter = std::make_shared<ov::op::v0::Parameter>(type, shape);
            parameter->output(0).set_names({past_name});
            parameters.push_back(parameter);
            past = std::make_shared<ov::op::v8::Gather>(parameter, beam_idx, i64_scalar(0));
        }
        const auto close = [&spec, &sinks, &extra_results, variable, present_name](const ov::Output<ov::Node>& value) {
            if (spec.stateful) {
                sinks.push_back(std::make_shared<ov::op::v6::Assign>(value, variable));
            } else {
                auto result = std::make_shared<ov::op::v0::Result>(value);
                result->output(0).set_names({present_name});
                extra_results.push_back(result);
            }
        };
        return std::make_pair(past, close);
    };

    ov::Output<ov::Node> hidden =
        std::make_shared<ov::op::v8::Gather>(weights({VOCAB, HIDDEN}, 1), input_ids, i64_scalar(0));
    ov::Output<ov::Node> past_len;
    unsigned seed = 2;
    const int64_t query_heads = spec.query_heads;

    for (size_t i = 0; i < spec.layers.size(); ++i) {
        const auto& layer = spec.layers[i];
        const bool seq_heads = layer.layout == CacheLayout::SEQ_HEADS;
        const int64_t repeats = query_heads / layer.kv_heads;
        const auto project = [&](int64_t heads) {
            auto product =
                std::make_shared<ov::op::v0::MatMul>(hidden,
                                                     weights({static_cast<size_t>(heads * HEAD_DIM), HIDDEN}, seed++),
                                                     false,
                                                     true);
            return std::make_shared<ov::op::v1::Reshape>(product, i64({0, 0, heads, HEAD_DIM}), true)->output(0);
        };
        const auto cache_type = spec.side_output ? ov::element::f32 : ov::element::f16;
        ov::Output<ov::Node> query = transpose(project(query_heads), {0, 2, 1, 3});
        if (spec.side_output) {
            query = std::make_shared<ov::op::v0::Convert>(query, ov::element::f16);
        }

        std::vector<ov::Output<ov::Node>> attention_inputs;
        for (const auto* kind : {"k", "v"}) {
            ov::Output<ov::Node> current = std::make_shared<ov::op::v0::Convert>(project(layer.kv_heads), cache_type);
            if (!seq_heads) {
                current = transpose(current, {0, 2, 1, 3});
            }
            const std::string index = std::to_string(i);
            const std::string suffix = index + (std::string(kind) == "k" ? ".key" : ".value");
            const ov::PartialShape shape = seq_heads ? ov::PartialShape{-1, -1, layer.kv_heads, HEAD_DIM}
                                                     : ov::PartialShape{-1, layer.kv_heads, -1, HEAD_DIM};
            auto [past, close] = make_state(std::string("cache_") + kind + "_l" + index,
                                            "past_key_values." + suffix,
                                            "present." + suffix,
                                            cache_type,
                                            shape);
            if (spec.past_len && i == 0 && std::string(kind) == "k") {
                past_len = dim_of(past, seq_heads ? 1 : 2);
            }
            auto cache = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{past, current}, seq_heads ? 1 : 2);
            if (layer.reshaped_present) {
                close(std::make_shared<ov::op::v1::Reshape>(cache, i64({0, 0, 0, 0}), true));
            } else {
                close(cache);
            }

            const auto batch = dim_of(cache, 0);
            const auto seq = dim_of(cache, seq_heads ? 1 : 2);
            const int64_t heads_axis = seq_heads ? 3 : 2;
            auto unsqueezed = std::make_shared<ov::op::v0::Unsqueeze>(cache, i64({heads_axis}));
            const ov::OutputVector target =
                seq_heads ? ov::OutputVector{batch, seq, i64({layer.kv_heads, repeats}), i64({HEAD_DIM})}
                          : ov::OutputVector{batch, i64({layer.kv_heads, repeats}), seq, i64({HEAD_DIM})};
            // 1 for every batch size.
            const ov::Output<ov::Node> boolean_batch = std::make_shared<ov::op::v0::Convert>(
                std::make_shared<ov::op::v0::Convert>(batch, ov::element::boolean),
                ov::element::i64);
            ov::Output<ov::Node> broadcast_shape = std::make_shared<ov::op::v0::Concat>(target, 0);
            if (spec.repeat == Repeat::BOOLEAN_BROADCAST) {
                auto converted = target;
                converted[0] = boolean_batch;
                broadcast_shape = std::make_shared<ov::op::v0::Concat>(converted, 0);
            } else if (spec.repeat == Repeat::SPECIAL_ZERO) {
                broadcast_shape = i64({1, 1, 1, repeats, 1});
            } else if (spec.repeat == Repeat::BATCH_REPEATED) {
                broadcast_shape = i64({2, 1, 1, repeats, 1});
            } else if (spec.repeat == Repeat::VECTOR_GATHER || spec.repeat == Repeat::MATRIX_GATHER) {
                ov::Output<ov::Node> values = i64({2, repeats});
                ov::Output<ov::Node> index = i64({1});
                if (spec.repeat == Repeat::MATRIX_GATHER) {
                    const auto matrix = ov::op::v0::Constant::create(ov::element::i64,
                                                                     ov::Shape{2, 2},
                                                                     std::vector<int64_t>{1, 2, repeats, 4});
                    values = std::make_shared<ov::op::v8::Gather>(matrix, i64_scalar(1), i64_scalar(0));
                    index = i64({0});
                }
                const auto count = std::make_shared<ov::op::v8::Gather>(values, index, i64_scalar(0));
                broadcast_shape =
                    std::make_shared<ov::op::v0::Concat>(ov::OutputVector{i64({1, 1, 1}), count, i64({1})}, 0);
            }
            auto broadcast = std::make_shared<ov::op::v3::Broadcast>(unsqueezed,
                                                                     broadcast_shape,
                                                                     ov::op::BroadcastType::BIDIRECTIONAL);
            const ov::OutputVector merged = seq_heads
                                                ? ov::OutputVector{batch, seq, i64({query_heads}), i64({HEAD_DIM})}
                                                : ov::OutputVector{batch, i64({query_heads}), seq, i64({HEAD_DIM})};
            ov::Output<ov::Node> merged_shape = std::make_shared<ov::op::v0::Concat>(merged, 0);
            if (spec.repeat == Repeat::SPECIAL_ZERO || spec.repeat == Repeat::BATCH_REPEATED) {
                merged_shape = i64({0, 0, query_heads, HEAD_DIM});
            } else if (spec.repeat == Repeat::VECTOR_GATHER || spec.repeat == Repeat::MATRIX_GATHER) {
                merged_shape = i64({0, 0, -1, HEAD_DIM});
            } else if (spec.repeat == Repeat::INFERRED_BATCH) {
                merged_shape = std::make_shared<ov::op::v0::Concat>(
                    ov::OutputVector{i64({-1}), seq, i64({query_heads}), i64({HEAD_DIM})},
                    0);
            } else if (spec.repeat == Repeat::GATHERED) {
                auto leading = std::make_shared<ov::op::v8::Gather>(std::make_shared<ov::op::v3::ShapeOf>(cache),
                                                                    i64({0, 1}),
                                                                    i64_scalar(0));
                merged_shape =
                    std::make_shared<ov::op::v0::Concat>(ov::OutputVector{leading, i64({query_heads}), i64({HEAD_DIM})},
                                                         0);
            } else if (spec.repeat == Repeat::WIDENED_BATCH) {
                auto narrow =
                    std::make_shared<ov::op::v8::Gather>(std::make_shared<ov::op::v3::ShapeOf>(cache, ov::element::i32),
                                                         i64({0}),
                                                         i64_scalar(0));
                auto widened = std::make_shared<ov::op::v0::Convert>(narrow, ov::element::i64);
                merged_shape = std::make_shared<ov::op::v0::Concat>(
                    ov::OutputVector{widened, seq, i64({query_heads}), i64({HEAD_DIM})},
                    0);
            } else if (spec.repeat == Repeat::BOOLEAN_RESHAPE) {
                merged_shape = std::make_shared<ov::op::v0::Concat>(
                    ov::OutputVector{boolean_batch, i64({-1}), i64({query_heads}), i64({HEAD_DIM})},
                    0);
            } else if (spec.repeat == Repeat::FLATTENED) {
                merged_shape = i64({1, 4, query_heads, HEAD_DIM});
            } else if (spec.repeat == Repeat::SWAPPED) {
                merged_shape = std::make_shared<ov::op::v0::Concat>(
                    ov::OutputVector{seq, batch, i64({query_heads}), i64({HEAD_DIM})},
                    0);
            }
            ov::Output<ov::Node> expanded = std::make_shared<ov::op::v1::Reshape>(broadcast, merged_shape, true);
            if (seq_heads) {
                expanded = transpose(expanded, {0, 2, 1, 3});
                expanded.set_names({"transposed_" + suffix});
            }
            if (spec.side_output) {
                auto side = std::make_shared<ov::op::v0::Result>(expanded);
                side->output(0).add_names({"side_" + suffix});
                extra_results.push_back(side);
            }
            expanded =
                std::make_shared<ov::op::v0::Convert>(expanded, spec.side_output ? ov::element::f16 : ov::element::f32);
            if (layer.scaled_key && std::string(kind) == "k") {
                expanded = std::make_shared<ov::op::v1::Multiply>(
                    expanded,
                    ov::op::v0::Constant::create(expanded.get_element_type(), ov::Shape{}, {2.f}));
            }
            attention_inputs.push_back(expanded);
        }
        auto attention = std::make_shared<ov::op::v13::ScaledDotProductAttention>(query,
                                                                                  attention_inputs[0],
                                                                                  attention_inputs[1],
                                                                                  true);
        ov::Output<ov::Node> attended = attention;
        if (spec.side_output) {
            attended = std::make_shared<ov::op::v0::Convert>(attention, ov::element::f32);
        }
        auto merged = std::make_shared<ov::op::v1::Reshape>(transpose(attended, {0, 2, 1, 3}),
                                                            i64({0, 0, query_heads * HEAD_DIM}),
                                                            true);
        auto out =
            std::make_shared<ov::op::v0::MatMul>(merged,
                                                 weights({HIDDEN, static_cast<size_t>(query_heads * HEAD_DIM)}, seed++),
                                                 false,
                                                 true);
        hidden = std::make_shared<ov::op::v1::Add>(hidden, out);
    }

    if (spec.history) {
        auto current = std::make_shared<ov::op::v1::Reshape>(hidden, i64({0, 0, 4, 8}), true);
        auto [past, close] =
            make_state("history", "past_history", "present_history", ov::element::f32, ov::PartialShape{-1, -1, 4, 8});
        auto grown = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{past, current}, 1);
        close(grown);
        auto total = std::make_shared<ov::op::v1::ReduceSum>(grown, i64({1}), false);
        hidden =
            std::make_shared<ov::op::v1::Add>(hidden,
                                              std::make_shared<ov::op::v1::Reshape>(total, i64({0, 1, HIDDEN}), true));
    }

    auto logits = std::make_shared<ov::op::v0::MatMul>(hidden, weights({VOCAB, HIDDEN}, seed++), false, true);
    auto result = std::make_shared<ov::op::v0::Result>(logits);
    result->output(0).set_names({"logits"});
    results.push_back(result);
    if (spec.past_len) {
        auto length = std::make_shared<ov::op::v0::Result>(past_len);
        length->output(0).set_names({"past_len"});
        results.push_back(length);
    }
    results.insert(results.end(), extra_results.begin(), extra_results.end());
    return std::make_shared<ov::Model>(results, sinks, parameters, "decoder");
}

std::shared_ptr<ov::Model> to_stateless(const std::shared_ptr<ov::Model>& model) {
    auto clone = model->clone();
    ov::pass::StatefulToStateless().run_on_model(clone);
    return clone;
}

bool canonicalize(const std::shared_ptr<ov::Model>& model, KVAxesPosition axes = {0, 2}) {
    return CanonicalizeKVCacheLayout(axes).run_on_model(model);
}

ov::PartialShape shape_of_port(const std::shared_ptr<ov::Model>& model, const std::string& name) {
    for (const auto& port : model->inputs()) {
        if (port.get_names().count(name)) {
            return port.get_partial_shape();
        }
    }
    for (const auto& port : model->outputs()) {
        if (port.get_names().count(name)) {
            return port.get_partial_shape();
        }
    }
    OPENVINO_THROW("no port ", name);
}

ov::Tensor swap_seq_heads(const ov::Tensor& source) {
    const auto shape = source.get_shape();
    ov::Tensor result(source.get_element_type(), ov::Shape{shape[0], shape[2], shape[1], shape[3]});
    const size_t row = shape[3] * source.get_element_type().size();
    const auto* from = static_cast<const char*>(source.data());
    auto* to = static_cast<char*>(result.data());
    for (size_t b = 0; b < shape[0]; ++b) {
        for (size_t i = 0; i < shape[1]; ++i) {
            for (size_t j = 0; j < shape[2]; ++j) {
                std::memcpy(to + ((b * shape[2] + j) * shape[1] + i) * row,
                            from + ((b * shape[1] + i) * shape[2] + j) * row,
                            row);
            }
        }
    }
    return result;
}

ov::Tensor tokens(size_t batch, size_t length, int64_t first) {
    ov::Tensor tensor(ov::element::i64, ov::Shape{batch, length});
    for (size_t i = 0; i < tensor.get_size(); ++i) {
        tensor.data<int64_t>()[i] = (first + 7 * static_cast<int64_t>(i)) % VOCAB;
    }
    return tensor;
}

void expect_close(const ov::Tensor& actual, const ov::Tensor& expected, const std::string& what) {
    ASSERT_EQ(actual.get_shape(), expected.get_shape()) << what;
    ASSERT_EQ(actual.get_element_type(), expected.get_element_type()) << what;
    ov::Tensor a(ov::element::f32, actual.get_shape()), e(ov::element::f32, expected.get_shape());
    const auto convert = [](const ov::Tensor& source, ov::Tensor& target) {
        for (size_t i = 0; i < source.get_size(); ++i) {
            float value = 0.f;
            if (source.get_element_type() == ov::element::f16) {
                value = static_cast<float>(source.data<const ov::float16>()[i]);
            } else if (source.get_element_type() == ov::element::i64) {
                value = static_cast<float>(source.data<const int64_t>()[i]);
            } else {
                value = source.data<const float>()[i];
            }
            target.data<float>()[i] = value;
        }
    };
    convert(actual, a);
    convert(expected, e);
    for (size_t i = 0; i < a.get_size(); ++i) {
        ASSERT_NEAR(a.data<float>()[i], e.data<float>()[i], 1e-4f) << what << " at " << i;
    }
}

// Runs a stateless model step by step, feeding every present state back as the past one.
class Stateless {
public:
    Stateless(const std::shared_ptr<ov::Model>& model, ov::Core& core) {
        m_compiled = core.compile_model(model, "CPU", ov::hint::inference_precision(ov::element::f32));
        m_request = m_compiled.create_infer_request();
        for (const auto& input : m_compiled.inputs()) {
            const auto name = input.get_any_name();
            if (name.rfind("past", 0) != 0 && name.rfind("input_restored", 0) != 0) {
                continue;
            }
            auto shape = input.get_partial_shape();
            ov::Shape empty;
            for (const auto& dim : shape) {
                empty.push_back(dim.is_static() ? dim.get_length() : 0);
            }
            m_past_names.push_back(name);
            m_empty[name] = empty;
        }
    }

    void reset(size_t batch) {
        for (const auto& name : m_past_names) {
            auto shape = m_empty.at(name);
            shape[0] = batch;
            m_state[name] = ov::Tensor(m_compiled.input(name).get_element_type(), shape);
        }
    }

    void step(const ov::Tensor& ids, size_t total_length, const std::vector<int32_t>& beams = {}) {
        const size_t batch = ids.get_shape()[0];
        set_if_present("input_ids", ids);
        set_if_present("attention_mask", tokens(batch, total_length, 1));
        set_if_present("position_ids", tokens(batch, ids.get_shape()[1], 0));
        ov::Tensor beam_idx(ov::element::i32, ov::Shape{batch});
        for (size_t i = 0; i < batch; ++i) {
            beam_idx.data<int32_t>()[i] = beams.empty() ? static_cast<int32_t>(i) : beams[i];
        }
        set_if_present("beam_idx", beam_idx);
        for (const auto& name : m_past_names) {
            m_request.set_tensor(name, m_state.at(name));
        }
        m_request.infer();
        for (const auto& name : m_past_names) {
            const auto produced = m_request.get_tensor(present_name(name));
            ov::Tensor copy(produced.get_element_type(), produced.get_shape());
            produced.copy_to(copy);
            m_state[name] = copy;
        }
    }

    ov::Tensor output(const std::string& name) {
        return m_request.get_tensor(name);
    }

    const std::map<std::string, ov::Tensor>& state() const {
        return m_state;
    }

private:
    static std::string present_name(const std::string& past) {
        if (past.rfind("past_key_values.", 0) == 0) {
            return "present." + past.substr(std::string("past_key_values.").size());
        }
        if (past.rfind("input_restored.", 0) == 0) {
            return "output_restored." + past.substr(std::string("input_restored.").size());
        }
        return "present_" + past.substr(std::string("past_").size());
    }

    void set_if_present(const std::string& name, const ov::Tensor& tensor) {
        for (const auto& input : m_compiled.inputs()) {
            if (input.get_names().count(name)) {
                m_request.set_tensor(input, tensor);
                return;
            }
        }
    }

    ov::CompiledModel m_compiled;
    ov::InferRequest m_request;
    std::vector<std::string> m_past_names;
    std::map<std::string, ov::Shape> m_empty;
    std::map<std::string, ov::Tensor> m_state;
};

bool is_kv(const std::string& name) {
    return name.rfind("past_key_values.", 0) == 0;
}

// Prefill and three decode steps from an empty cache: the same logits, and the same cache up to the axis order.
void expect_equivalent(const std::shared_ptr<ov::Model>& original,
                       const std::shared_ptr<ov::Model>& moved,
                       const std::vector<std::string>& outputs = {"logits"},
                       size_t batch = 1) {
    ov::Core core;
    Stateless reference(original, core), actual(moved, core);
    reference.reset(batch);
    actual.reset(batch);
    size_t length = 0;
    for (const size_t step_length : {5, 1, 1, 1}) {
        const auto ids = tokens(batch, step_length, static_cast<int64_t>(length) + 3);
        length += step_length;
        reference.step(ids, length);
        actual.step(ids, length);
        for (const auto& name : outputs) {
            expect_close(actual.output(name), reference.output(name), name);
        }
        for (const auto& [name, tensor] : reference.state()) {
            const auto& other = actual.state().at(name);
            expect_close(is_kv(name) ? swap_seq_heads(other) : other, tensor, name);
        }
    }
}

// The Result named `name`. Never null: a missing one throws, which fails the calling test.
std::shared_ptr<ov::op::v0::Result> result_of(const std::shared_ptr<ov::Model>& model, const std::string& name) {
    for (const auto& result : model->get_results()) {
        if (result->output(0).get_names().count(name)) {
            return result;
        }
    }
    OPENVINO_THROW("no output ", name);
}

// One attention over a key and a value cache, in the form the pass reads or the form it writes.
struct AttentionSpec {
    const char* name = "";
    int64_t repeats = 1;          // 1: the cache feeds the Transpose without a head repetition
    bool converted = false;       // a Convert to f32 before the Transpose rather than after it
    bool beam_reorder = false;    // a Gather by beam_idx between each past and its append
    bool side_consumers = false;  // outputs computed from the shapes of a past and of a cache
};

void PrintTo(const AttentionSpec& spec, std::ostream* os) {
    *os << spec.name;
}

// Puts a runtime info entry on the node of `value`. In a reference model it is one the pass is expected to copy.
void mark(const ov::Output<ov::Node>& value, const std::string& key) {
    value.get_node()->get_rt_info()[key] = key;
}

std::shared_ptr<ov::Model> build_attention(const AttentionSpec& spec, CacheLayout layout) {
    const bool rewritten = layout == CacheLayout::HEADS_SEQ;
    constexpr int64_t kv_heads = 2;
    const auto parameter = [](ov::element::Type type, const ov::PartialShape& shape, const std::string& name) {
        auto result = std::make_shared<ov::op::v0::Parameter>(type, shape);
        result->output(0).set_names({name});
        return result;
    };
    const auto named_result = [](const ov::Output<ov::Node>& value, const std::string& name) {
        auto result = std::make_shared<ov::op::v0::Result>(value);
        result->output(0).add_names({name});
        return result;
    };
    // The Transpose the pass adds, which takes the runtime info of the node `key` marks.
    const auto swapped = [](const ov::Output<ov::Node>& data, const std::string& key) {
        const auto result = transpose(data, {0, 2, 1, 3});
        mark(result, key);
        mark(result->input_value(1), key);
        return result->output(0);
    };

    const auto query =
        parameter(ov::element::f32, ov::PartialShape{-1, kv_heads * spec.repeats, -1, HEAD_DIM}, "query");
    const auto beam_idx = parameter(ov::element::i32, ov::PartialShape{-1}, "beam_idx");
    ov::ParameterVector parameters{query};
    if (spec.beam_reorder) {
        parameters.push_back(beam_idx);
    }
    ov::ResultVector presents, side_outputs;
    std::vector<ov::Output<ov::Node>> attention_inputs;

    for (const std::string kind : {"key", "value"}) {
        const auto past_shape =
            rewritten ? ov::PartialShape{-1, kv_heads, -1, HEAD_DIM} : ov::PartialShape{-1, -1, kv_heads, HEAD_DIM};
        const auto past_parameter = parameter(ov::element::f16, past_shape, "past_key_values.0." + kind);
        const auto new_token =
            parameter(ov::element::f32, ov::PartialShape{-1, -1, kv_heads, HEAD_DIM}, "current_" + kind);
        parameters.push_back(past_parameter);
        parameters.push_back(new_token);

        ov::Output<ov::Node> past = past_parameter;
        if (spec.beam_reorder) {
            past = std::make_shared<ov::op::v8::Gather>(past, beam_idx, i64_scalar(0));
        }
        mark(past, "past");
        ov::Output<ov::Node> current = std::make_shared<ov::op::v0::Convert>(new_token, ov::element::f16);
        mark(current, "append");
        if (rewritten) {
            current = swapped(current, "append");
        }
        const ov::Output<ov::Node> cache =
            std::make_shared<ov::op::v0::Concat>(ov::OutputVector{past, current}, rewritten ? 2 : 1);
        mark(cache, "cache");
        presents.push_back(named_result(cache, "present.0." + kind));

        if (spec.side_consumers && kind == "key") {
            // Both outputs keep [batch, seq, heads, head_size].
            const auto kept_past = rewritten ? swapped(past, "past") : past;
            const auto kept_cache = rewritten ? swapped(cache, "cache") : cache;
            side_outputs.push_back(named_result(std::make_shared<ov::op::v3::ShapeOf>(kept_past), "past_len"));
            side_outputs.push_back(named_result(std::make_shared<ov::op::v3::ShapeOf>(kept_cache), "cache_len"));
        }

        ov::Output<ov::Node> read = cache;
        // In the reference, every op of the rebuilt read holds the entries of all the ops it stands for.
        const auto rebuilt = [&](const ov::Output<ov::Node>& value) {
            if (rewritten) {
                mark(value, "read");
                if (spec.repeats > 1) {
                    mark(value, "expand");
                }
            }
            return value;
        };
        if (spec.repeats > 1) {
            const int64_t seq_axis = rewritten ? 2 : 1;
            const auto batch = dim_of(cache, 0);
            const auto seq = dim_of(cache, seq_axis);
            ov::Output<ov::Node> batch_size = batch, seq_size = seq;
            if (rewritten) {
                const auto shape = rebuilt(std::make_shared<ov::op::v3::ShapeOf>(cache));
                batch_size = rebuilt(std::make_shared<ov::op::v8::Gather>(shape, i64({0}), i64({0})));
                seq_size = rebuilt(std::make_shared<ov::op::v8::Gather>(shape, i64({seq_axis}), i64({0})));
            }
            const auto head_size = rebuilt(i64({HEAD_DIM}));
            const auto unsqueezed = rebuilt(std::make_shared<ov::op::v0::Unsqueeze>(cache, i64({rewritten ? 2 : 3})));
            const auto expanded_heads = rebuilt(i64({kv_heads, spec.repeats}));
            const auto merged_heads = rebuilt(i64({kv_heads * spec.repeats}));
            const ov::OutputVector expanded = rewritten
                                                  ? ov::OutputVector{batch_size, expanded_heads, seq_size, head_size}
                                                  : ov::OutputVector{batch_size, seq_size, expanded_heads, head_size};
            const ov::OutputVector merged = rewritten ? ov::OutputVector{batch_size, merged_heads, seq_size, head_size}
                                                      : ov::OutputVector{batch_size, seq_size, merged_heads, head_size};
            const auto expanded_shape = rebuilt(std::make_shared<ov::op::v0::Concat>(expanded, 0));
            const auto broadcast = rebuilt(std::make_shared<ov::op::v3::Broadcast>(
                unsqueezed,
                expanded_shape,
                rewritten ? ov::op::BroadcastType::NUMPY : ov::op::BroadcastType::BIDIRECTIONAL));
            const auto merged_shape = rebuilt(std::make_shared<ov::op::v0::Concat>(merged, 0));
            read = rebuilt(std::make_shared<ov::op::v1::Reshape>(broadcast, merged_shape, !rewritten));
            if (!rewritten) {
                mark(read, "expand");
            }
        }
        if (spec.converted) {
            read = rebuilt(std::make_shared<ov::op::v0::Convert>(read, ov::element::f32));
        }
        if (!rewritten) {
            read = transpose(read, {0, 2, 1, 3});
            mark(read, "read");
        } else if (read == cache) {
            mark(read, "read");  // nothing is rebuilt: the cache takes over
        }
        read.add_names({"transposed_" + kind});
        if (!spec.converted) {
            read = std::make_shared<ov::op::v0::Convert>(read, ov::element::f32);
        }
        attention_inputs.push_back(read);
    }

    const auto attention =
        std::make_shared<ov::op::v13::ScaledDotProductAttention>(query, attention_inputs[0], attention_inputs[1], true);
    ov::ResultVector results{named_result(attention, "logits")};
    results.insert(results.end(), presents.begin(), presents.end());
    results.insert(results.end(), side_outputs.begin(), side_outputs.end());
    return std::make_shared<ov::Model>(results, parameters, "attention");
}

class CanonicalizeKVCacheLayoutRewriteTest : public ::testing::WithParamInterface<AttentionSpec>,
                                             public TransformationTestsF {
public:
    CanonicalizeKVCacheLayoutRewriteTest() {
        comparator.enable(FunctionsComparator::CONST_VALUES);
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }

protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        // Twice: a second run must leave the new layout as it is.
        manager.register_pass<CanonicalizeKVCacheLayout>(KVAxesPosition{0, 2});
        manager.register_pass<CanonicalizeKVCacheLayout>(KVAxesPosition{0, 2});
    }
};

TEST_P(CanonicalizeKVCacheLayoutRewriteTest, MovesCacheToHeadsBeforeSequence) {
    model = build_attention(GetParam(), CacheLayout::SEQ_HEADS);
    model_ref = build_attention(GetParam(), CacheLayout::HEADS_SEQ);
}

INSTANTIATE_TEST_SUITE_P(CanonicalizeKVCacheLayout,
                         CanonicalizeKVCacheLayoutRewriteTest,
                         ::testing::Values(AttentionSpec{"Direct"},
                                           AttentionSpec{"DirectSideConsumers", 1, false, false, true},
                                           AttentionSpec{"Converted", 1, true},
                                           AttentionSpec{"Repeated", 3},
                                           AttentionSpec{"RepeatedConvertedSideConsumers", 3, true, false, true},
                                           AttentionSpec{"BeamReorderSideConsumers", 3, false, true, true}),
                         [](const auto& info) {
                             return std::string(info.param.name);
                         });

// A model the pass must leave as it is.
struct LeftAloneCase {
    std::string name;
    std::function<std::shared_ptr<ov::Model>()> build;
    KVAxesPosition axes{0, 2};
};

void PrintTo(const LeftAloneCase& test_case, std::ostream* os) {
    *os << test_case.name;
}

std::shared_ptr<ov::Model> stateless_decoder(const DecoderSpec& spec) {
    return to_stateless(build_decoder(spec));
}

std::shared_ptr<ov::Model> decoder_with_layers(const std::vector<LayerSpec>& layers) {
    DecoderSpec spec;
    spec.layers = layers;
    return stateless_decoder(spec);
}

std::shared_ptr<ov::Model> decoder_with_repetition(Repeat repeat, int64_t query_heads = HEADS) {
    DecoderSpec spec;
    spec.repeat = repeat;
    spec.query_heads = query_heads;
    return stateless_decoder(spec);
}

// Ports for the states, past and present, rather than ReadValue and Assign.
std::shared_ptr<ov::Model> decoder_with_ports(const std::vector<LayerSpec>& layers = {LayerSpec{}, LayerSpec{}}) {
    DecoderSpec spec;
    spec.stateful = false;
    spec.layers = layers;
    return build_decoder(spec);
}

// Attention reads no state: the only one is a history appended on axis 1.
std::shared_ptr<ov::Model> history_without_attention() {
    DecoderSpec spec;
    spec.layers = {};
    spec.history = true;
    return stateless_decoder(spec);
}

// [2, 2, H, D] -> [2, 2, H, R, D] -> [1, 4, H * R, D], with every size known.
std::shared_ptr<ov::Model> static_flattened_repetition() {
    const auto model = decoder_with_repetition(Repeat::FLATTENED);
    std::map<std::string, ov::PartialShape> shapes{{"input_ids", {2, 1}},
                                                   {"attention_mask", {2, 2}},
                                                   {"position_ids", {2, 1}}};
    for (const auto* state : {"0.key", "0.value", "1.key", "1.value"}) {
        shapes[std::string("past_key_values.") + state] = {2, 1, 2, HEAD_DIM};
    }
    model->reshape(shapes);
    OPENVINO_ASSERT(shape_of_port(model, "present.0.key") == ov::PartialShape({2, 2, 2, HEAD_DIM}));
    return model;
}

std::shared_ptr<ov::Model> cache_state_attention_does_not_read() {
    DecoderSpec spec;
    spec.stateful = false;
    spec.history = true;
    const auto model = build_decoder(spec);
    for (const auto& parameter : model->get_parameters()) {
        if (parameter->output(0).get_names().count("past_history")) {
            parameter->output(0).set_names({"past_key_values.2.key"});
        }
    }
    result_of(model, "present_history")->output(0).set_names({"present.2.key"});
    return model;
}

// The key caches of both layers append to the past of the first one.
std::shared_ptr<ov::Model> past_shared_by_two_appends() {
    const auto model = decoder_with_ports();
    const auto first = result_of(model, "present.0.key")->input_value(0).get_node_shared_ptr();
    const auto second = result_of(model, "present.1.key")->input_value(0).get_node_shared_ptr();
    second->input(0).replace_source_output(first->input_value(0));
    for (const auto& parameter : model->get_parameters()) {
        if (parameter->output(0).get_names().count("past_key_values.1.key")) {
            model->remove_parameter(parameter);
            break;
        }
    }
    model->validate_nodes_and_infer_types();
    return model;
}

// A second append to the same past that is not a cache at all.
std::shared_ptr<ov::Model> past_read_by_another_concat() {
    const auto model = decoder_with_ports();
    const auto cache = result_of(model, "present.0.key")->input_value(0).get_node_shared_ptr();
    const auto other =
        std::make_shared<ov::op::v0::Concat>(ov::OutputVector{cache->input_value(0), cache->input_value(1)}, 1);
    const auto total = std::make_shared<ov::op::v1::ReduceSum>(other, i64({1}), false);
    model->add_results({std::make_shared<ov::op::v0::Result>(total)});
    model->validate_nodes_and_infer_types();
    return model;
}

// The second operand of an append must not be the past itself: moving the past would then change both halves.
enum class Twice { BEAM_GATHER, PARAMETER, GATHER_AND_PARAMETER };

std::shared_ptr<ov::Model> past_appended_to_itself(Twice twice) {
    const auto model = decoder_with_ports();
    const auto append = result_of(model, "present.0.key")->input_value(0).get_node_shared_ptr();
    const auto gathered = append->input_value(0);
    const auto parameter = gathered.get_node()->input_value(0);
    if (twice == Twice::PARAMETER) {
        append->input(0).replace_source_output(parameter);
    }
    append->input(1).replace_source_output(twice == Twice::BEAM_GATHER ? gathered : parameter);
    model->validate_nodes_and_infer_types();
    return model;
}

// Each Gather is on axis 0, but the first removes the batch dimension, so the second reorders the sequence.
std::shared_ptr<ov::Model> past_reordered_by_rank_changing_gathers() {
    const auto model = decoder_with_ports();
    std::map<std::string, ov::PartialShape> shapes{{"input_ids", {1, 1}},
                                                   {"attention_mask", {1, 3}},
                                                   {"position_ids", {1, 1}},
                                                   {"beam_idx", {1}}};
    for (const auto* state : {"0.key", "0.value", "1.key", "1.value"}) {
        shapes[std::string("past_key_values.") + state] = {1, 2, 2, HEAD_DIM};
    }
    model->reshape(shapes);

    const auto append = result_of(model, "present.0.key")->input_value(0).get_node_shared_ptr();
    const auto parameter = append->input_value(0).get_node()->input_value(0);
    const auto first = std::make_shared<ov::op::v8::Gather>(parameter, i64_scalar(0), i64_scalar(0));
    const auto reversed = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1, 2}, {1, 0});
    const auto second = std::make_shared<ov::op::v8::Gather>(first, reversed, i64_scalar(0));
    append->input(0).replace_source_output(second->output(0));
    model->validate_nodes_and_infer_types();
    OPENVINO_ASSERT(second->get_output_partial_shape(0) == ov::PartialShape({1, 2, 2, HEAD_DIM}));
    return model;
}

// Names the cache ports of `layer` as ordinary inputs and outputs of the model.
void rename_to_ordinary_ports(const std::shared_ptr<ov::Model>& model, int layer) {
    for (const std::string kind : {"key", "value"}) {
        const auto state = std::to_string(layer) + "." + kind;
        const std::string suffix = kind.substr(0, 1) + "_" + std::to_string(layer);
        result_of(model, "present." + state)->output(0).set_names({"combined_" + suffix});
        for (const auto& parameter : model->get_parameters()) {
            if (parameter->output(0).get_names().count("past_key_values." + state)) {
                parameter->output(0).set_names({"prefix_" + suffix});
            }
        }
    }
}

// Attention over a prefix given by the caller has the same graph as a cache, but its layout is the caller's.
std::shared_ptr<ov::Model> ordinary_attention_ports() {
    const auto model = decoder_with_ports({LayerSpec{}});
    rename_to_ordinary_ports(model, 0);
    return model;
}

// Beside a KV cache with the same head counts, the cache stays too: every state attention reads moves, or none.
std::shared_ptr<ov::Model> ordinary_attention_ports_beside_a_cache() {
    const auto model = decoder_with_ports();
    rename_to_ordinary_ports(model, 1);
    return model;
}

std::vector<LeftAloneCase> left_alone_cases() {
    const auto repetition = [](const std::string& name, Repeat repeat) {
        return LeftAloneCase{name, [repeat] {
                                 return decoder_with_repetition(repeat);
                             }};
    };
    const auto appended = [](const std::string& name, Twice twice) {
        return LeftAloneCase{name, [twice] {
                                 return past_appended_to_itself(twice);
                             }};
    };
    const auto axes = [](const std::string& name, KVAxesPosition position) {
        return LeftAloneCase{name,
                             [] {
                                 return stateless_decoder({});
                             },
                             position};
    };
    return {
        {"HeadsSeqCache",
         [] {
             return decoder_with_layers({LayerSpec{CacheLayout::HEADS_SEQ}, LayerSpec{CacheLayout::HEADS_SEQ}});
         }},
        {"HistoryWithoutAttention", history_without_attention},
        {"UnknownOpBeforeAttention",
         [] {
             return decoder_with_layers({LayerSpec{}, LayerSpec{CacheLayout::SEQ_HEADS, 2, true}});
         }},
        {"MixedLayouts",
         [] {
             return decoder_with_layers({LayerSpec{}, LayerSpec{CacheLayout::HEADS_SEQ}});
         }},
        {"MixedHeadCounts",
         [] {
             return decoder_with_layers({LayerSpec{}, LayerSpec{CacheLayout::SEQ_HEADS, HEADS}});
         }},
        {"PresentStateNotProven",
         [] {
             return decoder_with_layers({LayerSpec{}, LayerSpec{CacheLayout::SEQ_HEADS, 2, false, true}});
         }},
        repetition("RepetitionFlattensBatchAndSequence", Repeat::FLATTENED),
        repetition("RepetitionSwapsBatchAndSequence", Repeat::SWAPPED),
        repetition("RepetitionRepeatsBatch", Repeat::BATCH_REPEATED),
        {"StaticRepetitionFlattensBatchAndSequence", static_flattened_repetition},
        // A batch of 2 turns into 1, so the Reshape would merge the batch into the sequence axis.
        repetition("BooleanReshapeTarget", Repeat::BOOLEAN_RESHAPE),
        repetition("BooleanBroadcastTarget", Repeat::BOOLEAN_BROADCAST),
        // R is element 0 of row 1 of [[1, 2], [3, 4]], that is 3 for 6 query heads over 2 KV heads.
        {"RepeatCountFromMatrix",
         [] {
             return decoder_with_repetition(Repeat::MATRIX_GATHER, 6);
         }},
        {"CacheStateAttentionDoesNotRead", cache_state_attention_does_not_read},
        {"PastSharedByTwoAppends", past_shared_by_two_appends},
        {"PastReadByAnotherConcat", past_read_by_another_concat},
        appended("PastAppendedToItselfAfterGather", Twice::BEAM_GATHER),
        appended("ParameterAppendedToItself", Twice::PARAMETER),
        appended("ParameterAppendedToItsGather", Twice::GATHER_AND_PARAMETER),
        {"PastReorderedByRankChangingGathers", past_reordered_by_rank_changing_gathers},
        {"OrdinaryAttentionPorts", ordinary_attention_ports},
        {"OrdinaryAttentionPortsBesideCache", ordinary_attention_ports_beside_a_cache},
        axes("BatchAxisNotZero", KVAxesPosition{1, 2}),
        axes("SequenceAxisZero", KVAxesPosition{0, 0}),
        axes("SequenceAxisThree", KVAxesPosition{0, 3}),
    };
}

// Friendly and tensor names in graph order. The fixture cannot compare them: it names what is unnamed in the tested
// model only.
std::vector<std::string> names_of(const std::shared_ptr<ov::Model>& model) {
    std::vector<std::string> names;
    for (const auto& node : model->get_ordered_ops()) {
        names.push_back(node->get_friendly_name());
        for (const auto& output : node->outputs()) {
            const std::set<std::string> tensor_names(output.get_names().begin(), output.get_names().end());
            names.insert(names.end(), tensor_names.begin(), tensor_names.end());
        }
    }
    return names;
}

class CanonicalizeKVCacheLayoutLeftAloneTest : public ::testing::WithParamInterface<LeftAloneCase>,
                                               public TransformationTestsF {
public:
    CanonicalizeKVCacheLayoutLeftAloneTest() {
        comparator.enable(FunctionsComparator::CONST_VALUES);
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }
};

// Without model_ref the fixture compares the model with its copy from before the pass.
TEST_P(CanonicalizeKVCacheLayoutLeftAloneTest, ModelIsUnchanged) {
    model = GetParam().build();
    // LLMCompiledModel takes the new sequence axis from the return value, so it matters as well as the graph.
    const auto copy = model->clone();
    const auto names = names_of(copy);
    EXPECT_FALSE(canonicalize(copy, GetParam().axes));
    EXPECT_EQ(names_of(copy), names);
    manager.register_pass<CanonicalizeKVCacheLayout>(GetParam().axes);
}

INSTANTIATE_TEST_SUITE_P(CanonicalizeKVCacheLayout,
                         CanonicalizeKVCacheLayoutLeftAloneTest,
                         ::testing::ValuesIn(left_alone_cases()),
                         [](const auto& info) {
                             return info.param.name;
                         });

TEST(CanonicalizeKVCacheLayoutTest, MovesSeqHeadsCacheToHeadsSeq) {
    DecoderSpec spec;
    spec.past_len = true;
    const auto original = to_stateless(build_decoder(spec));
    const auto moved = original->clone();
    ASSERT_TRUE(canonicalize(moved));

    for (const auto* name : {"past_key_values.0.key", "past_key_values.1.value", "present.0.key", "present.1.value"}) {
        const auto shape = shape_of_port(moved, name);
        ASSERT_EQ(shape.size(), 4u) << name;
        EXPECT_EQ(shape[1], ov::Dimension(2)) << name;
        EXPECT_EQ(shape[3], ov::Dimension(HEAD_DIM)) << name;
    }
    EXPECT_EQ(moved->input("past_key_values.0.key").get_element_type(), ov::element::f16);
    EXPECT_EQ(moved->output("present.0.key").get_element_type(), ov::element::f16);

    // The rebuilt attention inputs keep the Transposes' tensor names.
    std::set<std::string> names;
    for (const auto& node : moved->get_ordered_ops()) {
        const auto& value_names = node->output(0).get_names();
        names.insert(value_names.begin(), value_names.end());
    }
    for (const auto* name : {"transposed_0.key", "transposed_0.value", "transposed_1.key", "transposed_1.value"}) {
        EXPECT_EQ(names.count(name), 1u) << name;
    }
    expect_equivalent(original, moved, {"logits", "past_len"});
}

TEST(CanonicalizeKVCacheLayoutTest, MovesCacheWithoutHeadRepetition) {
    DecoderSpec spec;
    spec.layers = {LayerSpec{CacheLayout::SEQ_HEADS, HEADS}, LayerSpec{CacheLayout::SEQ_HEADS, HEADS}};
    auto original = to_stateless(build_decoder(spec));
    // Drop the no-op repetition so that the cache feeds the Transpose directly.
    for (const auto& node : original->get_ordered_ops()) {
        if (ov::is_type<ov::op::v1::Transpose>(node)) {
            const auto reshape = node->input_value(0).get_node_shared_ptr();
            if (ov::is_type<ov::op::v1::Reshape>(reshape) &&
                ov::is_type<ov::op::v3::Broadcast>(reshape->input_value(0).get_node_shared_ptr())) {
                const auto unsqueeze = reshape->input_value(0).get_node()->input_value(0).get_node_shared_ptr();
                node->input(0).replace_source_output(unsqueeze->input_value(0));
            }
        }
    }
    original->validate_nodes_and_infer_types();
    const auto moved = original->clone();
    ASSERT_TRUE(canonicalize(moved));
    EXPECT_EQ(shape_of_port(moved, "past_key_values.0.key")[1], ov::Dimension(HEADS));
    expect_equivalent(original, moved);
}

TEST(CanonicalizeKVCacheLayoutTest, MovesCacheBesideStateAttentionDoesNotRead) {
    DecoderSpec spec;
    spec.history = true;
    const auto original = to_stateless(build_decoder(spec));
    const auto moved = original->clone();
    ASSERT_TRUE(canonicalize(moved));
    EXPECT_EQ(shape_of_port(moved, "input_restored.history"), shape_of_port(original, "input_restored.history"));
    EXPECT_EQ(shape_of_port(moved, "output_restored.history"), shape_of_port(original, "output_restored.history"));
    expect_equivalent(original, moved);
}

// The shapes a head repetition that keeps batch and sequence may be written with.
struct RepetitionCase {
    const char* name;
    Repeat repeat;
    int64_t query_heads = HEADS;
};

void PrintTo(const RepetitionCase& test_case, std::ostream* os) {
    *os << test_case.name;
}

class CanonicalizeKVCacheLayoutRepetitionTest : public ::testing::TestWithParam<RepetitionCase> {};

TEST_P(CanonicalizeKVCacheLayoutRepetitionTest, MovedCacheGivesTheSameResults) {
    const auto original = decoder_with_repetition(GetParam().repeat, GetParam().query_heads);
    const auto moved = original->clone();
    ASSERT_TRUE(canonicalize(moved));
    EXPECT_EQ(shape_of_port(moved, "past_key_values.0.key")[1], ov::Dimension(2));
    expect_equivalent(original, moved, {"logits"}, 2);
}

INSTANTIATE_TEST_SUITE_P(CanonicalizeKVCacheLayout,
                         CanonicalizeKVCacheLayoutRepetitionTest,
                         ::testing::Values(RepetitionCase{"SpecialZero", Repeat::SPECIAL_ZERO},
                                           RepetitionCase{"InferredBatch", Repeat::INFERRED_BATCH},
                                           RepetitionCase{"GatheredShape", Repeat::GATHERED},
                                           RepetitionCase{"WidenedBatch", Repeat::WIDENED_BATCH},
                                           RepetitionCase{"CountFromVector", Repeat::VECTOR_GATHER, 6}),
                         [](const auto& info) {
                             return std::string(info.param.name);
                         });

// past = 4, current = 1, 2 KV heads repeated twice, head size 8, all static.
class CanonicalizeKVCacheLayoutStaticTest : public ::testing::TestWithParam<Repeat> {};

TEST_P(CanonicalizeKVCacheLayoutStaticTest, MovedCacheGivesTheSameResults) {
    DecoderSpec spec;
    spec.stateful = false;
    spec.repeat = GetParam();
    spec.past_len = true;  // another consumer of a past, which keeps the old layout
    const auto original = build_decoder(spec);
    const std::vector<std::string> states{"0.key", "0.value", "1.key", "1.value"};
    std::map<std::string, ov::PartialShape> shapes{{"input_ids", {1, 1}},
                                                   {"attention_mask", {1, 5}},
                                                   {"position_ids", {1, 1}},
                                                   {"beam_idx", {1}}};
    for (const auto& state : states) {
        shapes["past_key_values." + state] = {1, 4, 2, HEAD_DIM};
    }
    original->reshape(shapes);
    const auto moved = original->clone();
    bool changed = false;
    ASSERT_NO_THROW(changed = canonicalize(moved));
    ASSERT_TRUE(changed);
    for (const auto& state : states) {
        EXPECT_EQ(shape_of_port(moved, "past_key_values." + state), (ov::PartialShape{1, 2, 4, HEAD_DIM}));
        EXPECT_EQ(shape_of_port(moved, "present." + state), (ov::PartialShape{1, 2, 5, HEAD_DIM}));
    }

    ov::Core core;
    const auto run = [&](const std::shared_ptr<ov::Model>& model, bool heads_first) {
        auto request =
            core.compile_model(model, "CPU", ov::hint::inference_precision(ov::element::f32)).create_infer_request();
        request.set_tensor("input_ids", tokens(1, 1, 3));
        ov::Tensor beam_idx(ov::element::i32, ov::Shape{1});
        beam_idx.data<int32_t>()[0] = 0;
        request.set_tensor("beam_idx", beam_idx);
        std::mt19937 rng(7);
        std::uniform_real_distribution<float> dist(-1.f, 1.f);
        for (const auto& state : states) {
            ov::Tensor past(ov::element::f16, ov::Shape{1, 4, 2, HEAD_DIM});
            for (size_t i = 0; i < past.get_size(); ++i) {
                past.data<ov::float16>()[i] = ov::float16(dist(rng));
            }
            request.set_tensor("past_key_values." + state, heads_first ? swap_seq_heads(past) : past);
        }
        request.infer();
        std::map<std::string, ov::Tensor> outputs;
        const auto copy = [&](const std::string& name) {
            const auto produced = request.get_tensor(name);
            ov::Tensor tensor(produced.get_element_type(), produced.get_shape());
            produced.copy_to(tensor);
            outputs[name] = tensor;
        };
        copy("logits");
        copy("past_len");
        for (const auto& state : states) {
            copy("present." + state);
        }
        return outputs;
    };
    const auto expected = run(original, false);
    const auto actual = run(moved, true);
    expect_close(actual.at("logits"), expected.at("logits"), "logits");
    expect_close(actual.at("past_len"), expected.at("past_len"), "past_len");
    for (const auto& state : states) {
        const auto name = "present." + state;
        const auto present = swap_seq_heads(actual.at(name));
        ASSERT_EQ(present.get_shape(), expected.at(name).get_shape()) << name;
        EXPECT_EQ(std::memcmp(present.data(), expected.at(name).data(), present.get_byte_size()), 0) << name;
    }
}

INSTANTIATE_TEST_SUITE_P(CanonicalizeKVCacheLayout,
                         CanonicalizeKVCacheLayoutStaticTest,
                         ::testing::Values(Repeat::SHAPE_OF, Repeat::SPECIAL_ZERO),
                         [](const auto& info) {
                             return std::string(info.param == Repeat::SHAPE_OF ? "ShapeOf" : "SpecialZero");
                         });

TEST(CanonicalizeKVCacheLayoutTest, KeepsTypeAndValueForOtherConsumersOfTheTranspose) {
    DecoderSpec spec;
    spec.side_output = true;
    const auto original = to_stateless(build_decoder(spec));
    const auto moved = original->clone();
    ASSERT_TRUE(canonicalize(moved));

    const auto side = result_of(moved, "side_0.key")->input_value(0);
    EXPECT_EQ(side.get_element_type(), ov::element::f32);

    // Past values that f16 cannot hold reach the side output bit for bit.
    constexpr size_t past_len = 3;
    const std::vector<float> precise{1.0001234f, 1e-6f};
    ov::Core core;
    const auto run = [&](const std::shared_ptr<ov::Model>& model, bool heads_first) {
        auto request =
            core.compile_model(model, "CPU", ov::hint::inference_precision(ov::element::f32)).create_infer_request();
        request.set_tensor("input_ids", tokens(1, 1, 3));
        request.set_tensor("attention_mask", tokens(1, past_len + 1, 1));
        request.set_tensor("position_ids", tokens(1, 1, 0));
        ov::Tensor beam_idx(ov::element::i32, ov::Shape{1});
        beam_idx.data<int32_t>()[0] = 0;
        for (const auto& input : model->inputs()) {
            if (input.get_names().count("beam_idx")) {
                request.set_tensor("beam_idx", beam_idx);
            }
        }
        for (const auto* state : {"0.key", "0.value", "1.key", "1.value"}) {
            ov::Tensor past(ov::element::f32, ov::Shape{1, past_len, 2, HEAD_DIM});
            for (size_t i = 0; i < past.get_size(); ++i) {
                past.data<float>()[i] = precise[i % precise.size()];
            }
            request.set_tensor(std::string("past_key_values.") + state, heads_first ? swap_seq_heads(past) : past);
        }
        request.infer();
        const auto produced = request.get_tensor("side_0.key");
        ov::Tensor copy(produced.get_element_type(), produced.get_shape());
        produced.copy_to(copy);
        return copy;
    };
    const auto expected = run(original, false);
    const auto actual = run(moved, true);
    ASSERT_EQ(actual.get_element_type(), ov::element::f32);
    ASSERT_EQ(actual.get_shape(), expected.get_shape());
    EXPECT_EQ(actual.data<float>()[0], precise[0]);
    EXPECT_EQ(actual.data<float>()[1], precise[1]);
    EXPECT_EQ(std::memcmp(actual.data(), expected.data(), expected.get_byte_size()), 0);
}

TEST(CanonicalizeKVCacheLayoutTest, KeepsBeamReorderOnBatchAxisOnce) {
    DecoderSpec spec;
    spec.stateful = false;
    const auto original = build_decoder(spec);
    const auto moved = original->clone();
    ASSERT_TRUE(canonicalize(moved));

    ov::Core core;
    Stateless reference(original, core), actual(moved, core);
    reference.reset(2);
    actual.reset(2);
    size_t length = 0;
    for (const auto& beams : std::vector<std::vector<int32_t>>{{0, 1}, {1, 0}, {1, 1}, {0, 1}}) {
        const size_t step_length = length ? 1 : 4;
        const auto ids = tokens(2, step_length, static_cast<int64_t>(length) + 2);
        length += step_length;
        reference.step(ids, length, beams);
        actual.step(ids, length, beams);
        expect_close(actual.output("logits"), reference.output("logits"), "logits");
    }
    // A reset cache starts over.
    reference.reset(2);
    actual.reset(2);
    reference.step(tokens(2, 3, 5), 3);
    actual.step(tokens(2, 3, 5), 3);
    expect_close(actual.output("logits"), reference.output("logits"), "logits after reset");
}

class CanonicalizeKVCacheLayoutAxesTest : public ::testing::TestWithParam<uint32_t> {};

TEST_P(CanonicalizeKVCacheLayoutAxesTest, AcceptsAxesThatDescribeTheModelOrTheDefault) {
    const auto model = to_stateless(build_decoder({}));
    EXPECT_TRUE(canonicalize(model, {0, GetParam()}));
    EXPECT_EQ(shape_of_port(model, "past_key_values.0.key")[1], ov::Dimension(2));
}

INSTANTIATE_TEST_SUITE_P(CanonicalizeKVCacheLayout,
                         CanonicalizeKVCacheLayoutAxesTest,
                         ::testing::Values(1u, 2u),
                         [](const auto& info) {
                             return "SequenceAxis" + std::to_string(info.param);
                         });

// The pass as LLMCompiledModel applies it: what the prefill and generate submodels are compiled from.
class CanonicalizeKVCacheLayoutInLLMTest : public ::testing::Test {
protected:
    ov::PartialShape compiled_key_shape(const ov::AnyMap& extra) {
        ov::AnyMap props{{"NPUW_LLM", "YES"},
                         {"NPUW_DEVICES", "CPU"},
                         {"NPUW_LLM_MAX_PROMPT_LEN", "64"},
                         {"NPUW_LLM_MIN_RESPONSE_LEN", "64"},
                         {"NPUW_LLM_PREFILL_HINT", "STATIC"},
                         {"NPUW_LLM_SHARED_HEAD", "NO"}};
        for (const auto& [key, value] : extra) {
            props[key] = value;
        }
        ov::test::npuw::RecordingFactory factory;
        auto plugin = std::make_shared<ov::test::npuw::NullPlugin>();
        ov::npuw::LLMCompiledModel compiled(build_decoder({}), plugin, props, factory.make_factory());

        ov::PartialShape shape;
        size_t checked = 0;
        for (const auto& call : factory.calls()) {
            for (const auto& input : call.model->inputs()) {
                if (input.get_names().count("past_key_values.0.key")) {
                    if (checked++) {
                        EXPECT_EQ(input.get_partial_shape()[1].is_static(), shape[1].is_static());
                    }
                    shape = input.get_partial_shape();
                }
            }
        }
        EXPECT_GE(checked, 1u);
        return shape;
    }
};

// Submodel caches are static: [1, kv_heads, MAX_PROMPT_LEN + MIN_RESPONSE_LEN or one token less, head_size].
TEST_F(CanonicalizeKVCacheLayoutInLLMTest, CompilesSubmodelsWithHeadsBeforeSequence) {
    ov::PartialShape shape;
    ASSERT_NO_THROW(shape = compiled_key_shape({}));
    ASSERT_EQ(shape.size(), 4);
    EXPECT_EQ(shape[1], ov::Dimension(2));
    EXPECT_GE(shape[2].get_length(), 64);
    EXPECT_EQ(shape[3], ov::Dimension(HEAD_DIM));
}

// GenAI passes the sequence axis it reads from the states, which is 1 for a [B, S, H, D] model.
TEST_F(CanonicalizeKVCacheLayoutInLLMTest, TakesConfiguredSequenceAxisAsTheModelsLayout) {
    ov::PartialShape shape;
    ASSERT_NO_THROW(shape = compiled_key_shape({{"NPUW_LLM_SEQ_LEN_DIM", "1"}}));
    ASSERT_EQ(shape.size(), 4);
    EXPECT_EQ(shape[1], ov::Dimension(2));
    EXPECT_GE(shape[2].get_length(), 64);
    EXPECT_EQ(shape[3], ov::Dimension(HEAD_DIM));
}

}  // namespace
