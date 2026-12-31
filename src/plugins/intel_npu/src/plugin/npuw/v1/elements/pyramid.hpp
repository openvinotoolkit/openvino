// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "openvino/core/model.hpp"
#include "openvino/core/partial_shape.hpp"
#include "openvino/runtime/iasync_infer_request.hpp"
#include "openvino/runtime/icompiled_model.hpp"
#include "openvino/runtime/isync_infer_request.hpp"
#include "openvino/runtime/so_ptr.hpp"

namespace ov::npuw::pyramid {

// An input axis the pyramid scales over. A level of size S has this axis set
// to S + offset, so ports tied to the same length with a constant shift (e.g.
// a past KV of S and an attention mask of S + 1) scale together.
struct Axis {
    std::size_t input = 0;
    std::size_t dim = 0;
    std::int64_t offset = 0;
};

// Level sizes step, 2 * step, ... capped by (and always including) maximum.
std::vector<std::size_t> uniform_sizes(std::size_t step, std::size_t maximum);

// Reshapes the model in place so every axis gets the level size (size + offset).
void reshape_to_level(const std::shared_ptr<ov::Model>& model, const std::vector<Axis>& axes, std::size_t size);

struct InputContext {
    std::size_t index;                  // input port index
    std::size_t level;                  // selected level index
    std::size_t level_size;             // selected level size
    std::size_t requested_size;         // size the current inputs need
    std::vector<std::size_t> axes;      // pyramid dims of this input
    ov::SoPtr<ov::ITensor> tensor;      // public input tensor
    ov::SoPtr<ov::ITensor> buffer;      // level-owned tensor of the level input shape, free to fill
};

struct OutputContext {
    std::size_t index;                  // output port index
    std::size_t level;                  // selected level index
    std::size_t level_size;             // selected level size
    std::size_t requested_size;         // size the current inputs need
    ov::SoPtr<ov::ITensor> tensor;      // level output tensor
    ov::PartialShape expected;          // derived public shape, dynamic where it can't be derived
    const std::vector<ov::SoPtr<ov::ITensor>>& inputs;  // public input tensors
};

// Binds the public tensor as is when it matches the level shape, else copies
// it into ctx.buffer: zero-padded at the end of every dim, cropped along the
// pyramid axes only.
ov::SoPtr<ov::ITensor> default_input(const InputContext& ctx);

// Returns the level output as is when it matches ctx.expected, else a view of
// its leading ctx.expected region.
ov::SoPtr<ov::ITensor> default_output(const OutputContext& ctx);

// Customization points. Every callback is optional; the defaults implement
// the plain "pad inputs, run the smallest fitting level, crop outputs" scheme.
struct Callbacks {
    // Compile time: builds the level model of the given size from a template
    // clone. Must keep port counts and element types and set every axis to
    // size + offset. Default: reshape_to_level().
    std::function<std::shared_ptr<ov::Model>(const std::shared_ptr<ov::Model>& model, std::size_t size)> make_level;

    // Runtime: the size the current inputs need, e.g. derived from data rather
    // than from shapes. Default: the largest (dim - offset) over the axes.
    std::function<std::size_t(const std::vector<ov::SoPtr<ov::ITensor>>& inputs)> requested_size;

    // Runtime: the level to run for the requested size; the level must not be
    // smaller than the requested size. Default: the smallest fitting level.
    std::function<std::size_t(std::size_t requested, const std::vector<std::size_t>& sizes)> select_level;

    // Runtime: the tensor to bind to a level input. Default: default_input().
    std::function<ov::SoPtr<ov::ITensor>(const InputContext&)> prepare_input;

    // Runtime: the public output produced from a level output; copied into the
    // public tensor afterwards, so a view is fine. Default: default_output().
    std::function<ov::SoPtr<ov::ITensor>(const OutputContext&)> prepare_output;
};

class InferRequest;

// Generic pyramid element. At compile time it builds one statically shaped
// level of the template model per size and compiles it through the caller's
// callback. At runtime it acts as a model dynamic along the pyramid axes and
// dispatches every inference to a level that fits the inputs.
//
// Public outputs follow the levels: an output dim that is dynamic in the
// public model and differs from the level size by a constant across the
// levels is derived as requested_size + that constant. Any other relation
// requires a prepare_output callback.
class CompiledModel final : public ov::ICompiledModel {
public:
    using Compile =
        std::function<ov::SoPtr<ov::ICompiledModel>(const std::shared_ptr<ov::Model>& level, std::size_t index)>;

    CompiledModel(const std::shared_ptr<ov::Model>& model,
                  const std::shared_ptr<const ov::IPlugin>& plugin,
                  std::vector<Axis> axes,
                  std::vector<std::size_t> sizes,
                  const Compile& compile,
                  Callbacks callbacks = {});

    const std::vector<Axis>& axes() const;
    const std::vector<std::size_t>& sizes() const;
    const ov::SoPtr<ov::ICompiledModel>& level(std::size_t index) const;

    std::size_t requested_size(const std::vector<ov::SoPtr<ov::ITensor>>& inputs) const;
    std::size_t select_level(std::size_t requested) const;

    void export_model(std::ostream& stream) const override;
    std::shared_ptr<const ov::Model> get_runtime_model() const override;
    void set_property(const ov::AnyMap& properties) override;
    // Answered by the largest level.
    ov::Any get_property(const std::string& name) const override;
    void release_memory() override;
    std::shared_ptr<ov::ISyncInferRequest> create_sync_infer_request() const override;

private:
    friend class InferRequest;

    // How a public output dim is derived from the selected level.
    struct OutputDim {
        enum class Kind { Fixed, Scaled, Passthrough, Unknown } kind = Kind::Unknown;
        std::int64_t value = 0;  // the dim for Fixed, the offset from the size for Scaled
    };

    CompiledModel(const std::shared_ptr<ov::Model>& dynamic_model,
                  const std::shared_ptr<ov::Model>& model,
                  const std::shared_ptr<const ov::IPlugin>& plugin,
                  std::vector<Axis> axes,
                  std::vector<std::size_t> sizes,
                  const Compile& compile,
                  Callbacks callbacks);

    static std::shared_ptr<ov::Model> make_dynamic_model(const std::shared_ptr<ov::Model>& model,
                                                         const std::vector<Axis>& axes);
    void build_levels(const std::shared_ptr<ov::Model>& model, const Compile& compile);
    void analyze_outputs();
    std::vector<std::size_t> input_axes(std::size_t input) const;
    ov::PartialShape expected_output_shape(std::size_t index,
                                           std::size_t requested,
                                           const ov::Shape& level_shape) const;

    std::shared_ptr<ov::Model> m_model;
    std::vector<Axis> m_axes;
    std::vector<std::size_t> m_sizes;
    Callbacks m_callbacks;
    std::vector<ov::SoPtr<ov::ICompiledModel>> m_levels;
    std::vector<std::vector<OutputDim>> m_output_dims;
};

// Public tensors are owned by this request; level requests are created lazily
// on the first inference that selects them and reused afterwards. Outputs are
// copied into the caller-bound tensor when there is one, else into a tensor of
// this request.
class InferRequest final : public ov::ISyncInferRequest {
public:
    explicit InferRequest(std::shared_ptr<const CompiledModel> compiled_model);

    void infer() override;
    ov::SoPtr<ov::ITensor> get_tensor(const ov::Output<const ov::Node>& port) const override;
    void check_tensors() const override;

    std::vector<ov::SoPtr<ov::IVariableState>> query_state() const override;
    // Profiling of the level run last, empty before the first inference.
    std::vector<ov::ProfilingInfo> get_profiling_info() const override;

    // The level run last, if any.
    std::optional<std::size_t> selected_level() const;

private:
    struct Level {
        std::shared_ptr<ov::IAsyncInferRequest> request;
        std::vector<ov::SoPtr<ov::ITensor>> buffers;  // the level's own input tensors
    };

    Level& level(std::size_t index);

    std::shared_ptr<const CompiledModel> m_compiled_model;
    std::vector<Level> m_levels;
    std::vector<ov::SoPtr<ov::ITensor>> m_own_outputs;
    std::optional<std::size_t> m_selected;
};

}  // namespace ov::npuw::pyramid
