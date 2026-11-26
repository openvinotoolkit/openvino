// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <future>
#include <optional>
#include <ostream>
#include <random>
#include <string>
#include <unordered_set>

#include "llm_compiled_model_utils.hpp"
#include "logging.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/runtime/icompiled_model.hpp"
#include "openvino/runtime/iplugin.hpp"
#include "openvino/runtime/itensor.hpp"
#include "openvino/runtime/so_ptr.hpp"

namespace ov {
namespace npuw {
namespace util {

bool is_set(const std::size_t sub_idx,
            const std::string& opt,
            const std::size_t real_idx = SIZE_MAX,
            const std::size_t end_idx = SIZE_MAX);

// Every great project has its own string class...
// NB: Newer C++ standards would allow to use string views or smt
ov::Tensor tensor_from_const(const std::shared_ptr<ov::Node>& node);

// In case of working with memory which will be detached later (Constant will be freed),
// we need to explicitly create a tensor which owns the memory during the execution.
ov::Tensor copy_tensor_from_const(const std::shared_ptr<ov::Node>& node);

bool starts_with(const std::string& str, const std::string& prefix);

// Case-insensitive substring search.
bool contains_ignore_case(const std::string& str, const std::string& substr);

// PROTOTYPE (OPENVINO_NPUW_SUBMIT_ALL=YES): run NPUW models through UnfoldInferRequest with all
// NPU submodels on one shared in-order command queue, so infer() submits every subgraph up front
// and waits once at the end instead of at every function boundary. Read once per process.
bool submit_all_enabled();
// PROTOTYPE (OPENVINO_NPUW_SUBMIT_ALL_DEPTH=N): with submit-all active, keep at most N subgraph
// requests in flight (wait for the oldest before submitting more). 0 / unset = no limit.
std::size_t submit_all_depth();
// PROTOTYPE (OPENVINO_NPUW_SHARED_QUEUE=YES): only put NPU submodels on the shared common command
// queue (NPU_SHARED_COMMON_QUEUE), without changing request types or submission. Implied by submit-all.
bool shared_queue_enabled();
// PROTOTYPE (OPENVINO_NPUW_IN_ORDER=YES): only enable in-order execution (NPU_RUN_INFERENCES_SEQUENTIALLY)
// on NPU submodels, keeping NPUW's submission pattern. Sync infer() calls become start_async()+wait(),
// as the NPU plugin only accepts start_async() in that mode. Implied by submit-all.
bool in_order_enabled();
// PROTOTYPE: run all subgraphs of an infer() as NPU execution lists (one command list per list, on a
// queue owned by the infer request), selected per stage by model name:
//   - OPENVINO_NPUW_EXEC_LIST for the prefill models: GQA "<name>_gqa_prefill<N>", LLM "<name>_prefill";
//   - OPENVINO_NPUW_EXEC_LIST_GENERATE for the generate models: GQA "<name>_gqa_generate<N>", LLM generate
//     variants "<name>_kv<N>".
// On by default for both stages; set the variable to NO to turn a stage off. Other models (e.g. the LLM head
// "<name>_lm_head") are not affected.
bool exec_list_enabled_for(const std::string& model_name);
// PROTOTYPE: at most N graph executes per execution list, the rest go to further lists submitted one
// after another. Unset or 0 = one list for the whole infer(). Per stage, as for exec_list_enabled_for():
// OPENVINO_NPUW_EXEC_LIST_MAX for prefill, OPENVINO_NPUW_EXEC_LIST_GENERATE_MAX for generate.
std::size_t exec_list_max(const std::string& model_name);

// Strictly parses `str` as a positive base-10 integer (std::from_chars; whole string
// consumed, no sign accepted, unlike std::stoull). Returns nullopt for anything else,
// including an empty string or 0.
std::optional<int64_t> parse_positive_int_env_var(const std::string& str);

// Walks back from `node`'s single input along pass-through ops (e.g. Convert) until it
// reaches a Parameter, or gives up (nullptr) if the chain branches or dead-ends.
std::shared_ptr<ov::op::v0::Parameter> trace_back_to_parameter(std::shared_ptr<ov::Node> node);

// Forward analog of trace_back_to_parameter(): walks from `output` along pass-through ops
// until it reaches a Result, or gives up (nullptr) on a branch/dead-end. Used to map a
// GroupQueryAttention op's present_key/
// present_value output directly to its model-level Result, independent of naming.
std::shared_ptr<ov::op::v0::Result> trace_forward_to_result(const ov::Output<ov::Node>& output);

// Forward data-flow reachability: true if `target` can be reached from `start` by following
// output->target_input edges.
bool reaches(const ov::Node* start, const ov::Node* target);

// Parses a bracketed, comma-separated integer list (ONNX metadata_props stored as a
// string rt_info value, e.g. "[0, 1, 5, 6]"). Returns an empty set if missing/malformed.
std::unordered_set<int64_t> parse_layer_index_list(const std::string& text);

// Returns the single dynamic axis of `shape`, or nullopt if rank is dynamic, no axis is
// dynamic, or more than one is (ambiguous).
std::optional<size_t> find_single_dynamic_axis(const ov::PartialShape& shape);

// True if `axis` is a plausible GQA KV-cache capacity axis for a rank-4 past_key/
// past_value parameter: axis 2 ([N,H,S,E]) or axis 3 (--transpose_v's [N,H,E,S]).
bool is_supported_kv_cache_capacity_axis(size_t axis, size_t rank);

// Names of all RW entries of an ov::supported_properties list (of a compiled model or a plugin)
std::unordered_set<std::string> mutable_properties(const std::vector<ov::PropertyName>& supported_properties);

// Shared by the attention/pyramid_attention/host_flash_attention runtime selectors:
// matches a "position_ids" input of a supported shape - flat [seq_len], regular
// [1, seq_len], or 3D mrope [num_sections, 1, seq_len] (e.g. Qwen2.5-VL uses 3
// sections, Qwen3.5-VL uses 4).
bool is_supported_position_ids_input(const ov::Output<const ov::Node>& p);

std::string fmt(std::size_t number, std::size_t total);

// Merges space-separated `key=value` lists; `overrides` replaces tokens with the same key, new keys are appended.
// For compute-layers-with-higher-precision, override layers are appended to the existing comma-separated list.
std::string merge_compilation_mode_params(const std::string& defaults, const std::string& overrides);

// Matches the three DynamicQuantize decomposition implementations declared in
// kv_cache_compressed.hpp.
enum class DynamicQuantDecomposeMode {
    // V1: handcrafted symmetric-style path, i8 range [-127, 127].
    HandcraftedSymmetricI8 = 1,

    // V2: ONNX DynamicQuantizeLinear-style path, u8 range [0, 255].
    OnnxDynamicQuantizeLinear = 2,

    // V3: compiler pattern-style path. i8 requests are materialized as u8
    // storage for the asymmetric decomposition branch.
    CompilerPatternI8 = 3,
};

struct DynamicQuantStorageTypes {
    ov::element::Type quantized_data_type = ov::element::dynamic;
    ov::element::Type zero_point_type = ov::element::dynamic;
    ov::element::Type scale_type = ov::element::f32;
};

DynamicQuantStorageTypes resolve_dynamic_quant_storage_types(DynamicQuantDecomposeMode decompose_mode,
                                                             bool is_symmetric,
                                                             const ov::element::Type& quant_dt,
                                                             const ov::element::Type& scale_dt = ov::element::f32);

struct UnpackOptions {
    bool bUseOvParallelFor;
    size_t nPartitions;  // if 0 we use 64 elements step in parallel for, otherwise  target workload is dynamically
                         // calculated
    bool bStrictPartitioning;  // cannot reduce partitions in favor of speed
    explicit UnpackOptions(bool useParallelFor, size_t nPartitions, bool bStrictPartitioning)
        : bUseOvParallelFor(useParallelFor),
          nPartitions(nPartitions),
          bStrictPartitioning(bStrictPartitioning) {}
};

void unpack(const ov::SoPtr<ov::ITensor>& from,
            const ov::SoPtr<ov::ITensor>& to,
            const UnpackOptions& unpack_options = UnpackOptions{true, 16, false});

void unpack(const ov::SoPtr<ov::ITensor>& from,
            const ov::SoPtr<ov::ITensor>& scale,
            const ov::SoPtr<ov::ITensor>& to,
            const UnpackOptions& unpack_options = UnpackOptions{true, 16, false});

void unpack(const ov::SoPtr<ov::ITensor>& from,
            const ov::SoPtr<ov::ITensor>& zerop,
            const ov::SoPtr<ov::ITensor>& scale,
            const ov::SoPtr<ov::ITensor>& to,
            const UnpackOptions& unpack_options = UnpackOptions{true, 16, false});

void subtract_128(const ov::SoPtr<ov::ITensor>& from, const ov::SoPtr<ov::ITensor>& to);

void gather(const ov::SoPtr<ov::ITensor>& src, const ov::SoPtr<ov::ITensor>& idx, const ov::SoPtr<ov::ITensor>& dst);
void gather_cb4(const ov::SoPtr<ov::ITensor>& src,
                const ov::SoPtr<ov::ITensor>& idx,
                const ov::SoPtr<ov::ITensor>& dst);

using View = std::vector<std::size_t>;
ov::SoPtr<ov::ITensor> view(const ov::SoPtr<ov::ITensor>& src, const View& from, const View& to);

ov::SoPtr<ov::ITensor> view(const ov::SoPtr<ov::ITensor>& src, std::size_t dim, std::size_t offset, std::size_t len);

void to_f32(const ov::Tensor& in, ov::Tensor& out);
ov::Tensor to_f16(const ov::Tensor& t);
ov::Tensor transpose(const ov::Tensor& t);
ov::Tensor permute(const ov::Tensor& t, const std::vector<std::size_t>& axes);
ov::Tensor concat(const std::vector<ov::Tensor>& tt, std::size_t axis);

void permute_i4d(const ov::SoPtr<ov::ITensor>& src, ov::SoPtr<ov::ITensor>& dst, const std::array<int, 4> order);

// Start is inclusive, end is exclusive
using range_1d = std::pair<std::size_t, std::size_t>;
range_1d validMaskRange(const ov::SoPtr<ov::ITensor>& t);

namespace at {
template <class M_>
struct Impl {
    using M = typename std::decay<M_>::type;
    using V = typename M::mapped_type;

    M* m = nullptr;
    explicit Impl(M* pM) : m(pM) {}

    template <typename K>
    V& at(const K& k) {
        const auto iter = m->find(k);
        if (iter == m->end()) {
            std::stringstream ss;
            ss << "Key " << k << " is not found in a map of type " << typeid(m).name();
            const auto msg = ss.str();
            LOG_ERROR(msg);
            throw std::out_of_range(msg);
        }
        return iter->second;
    }

    template <typename K>
    V& at_or_at(const K& k1, const K& k2) {
        const auto iter = m->find(k1);
        if (iter == m->end()) {
            return at(k2);
        }
        return iter->second;
    }

    template <typename K>
    V& at_or_at_or_at(const K& k1, const K& k2, const K& k3) {
        const auto iter = m->find(k1);
        if (iter == m->end()) {
            return at_or_at(k2, k3);
        }
        return iter->second;
    }

    template <typename K>
    const V& at(const K& k) const {
        return const_cast<Impl*>(this)->at(k);
    }

    template <typename K>
    const V& at_or_at(const K& k1, const K& k2) const {
        return const_cast<Impl*>(this)->at_or_at(k1, k2);
    }

    template <typename K>
    const V& at_or_at_or_at(const K& k1, const K& k2, const K& k3) const {
        return const_cast<Impl*>(this)->at_or_at_or_at(k1, k2, k3);
    }

    template <typename K>
    V at_or(const K& k, const V& default_val) const {
        const auto iter = m->find(k);
        return iter != m->end() ? iter->second : default_val;
    }
};

template <typename M>
Impl<M> _(M* pM) {
    return Impl<M>(pM);
}

template <typename M>
Impl<M> _(M&& m) {
    return Impl<M>(&m);
}

template <typename M>
Impl<M> _(std::shared_ptr<M> pM) {
    return Impl<M>(pM.get());
}

}  // namespace at

// Written here to be a drop-in replacement for ov::parallel_for for the debug purposes
template <typename F>
void non_parallel_for(std::size_t count, F&& f) {
    for (std::size_t idx = 0u; idx < count; idx++) {
        f(idx);
    }
}

template <class CountedType>
struct Unique {
    static std::string name() {
        static std::size_t counter = 0u;
        return std::string(CountedType::name) + "_" + std::to_string(counter++);
    }
};

std::string generate_random_string(std::size_t size = 32);

using TensorPtr = ov::SoPtr<ov::ITensor>;
TensorPtr allocMem(const ov::element::Type type,
                   const ov::Shape& shape,
                   const std::string& device,
                   const std::shared_ptr<const ov::IPlugin>& plugin);

bool matchStringWithLoRAPattern(const std::string& input, const std::string& pattern_suffix);

bool matchLoRAMatMulAString(const std::string& input);

bool matchLoRAMatMulBString(const std::string& input);

bool matchLoRAMatMulAlphaString(const std::string& input);

// State kinds of the sparse attention (QSA) layers. ConvertSparseAttentionToDense renames their
// states to cache_params.{past|present}.<kind>.<layer>. They are not linear-attention states; they
// only share the carrying contract of the conv/ssm ones: static shapes and a full-tensor
// present -> past copy. The single kind list here is shared by the pass and by the QSA matchers below.
const std::vector<std::string>& get_qsa_state_kinds();

// get_qsa_state_kinds() as a regex alternation: "block_index_key|incomplete_index_key|incomplete_index_rope".
const std::string& qsa_state_kinds_alternation();

// The linear-attention states of hybrid models (conv/ssm).
bool matchLinCacheString(const std::string& input, const std::string& past_or_present = "past");

bool starts_with_past_lincache(const std::string& input_name);

// The QSA states renamed by ConvertSparseAttentionToDense (see get_qsa_state_kinds above).
bool matchQSAStateString(const std::string& input, const std::string& past_or_present = "past");

bool starts_with_past_qsa_state(const std::string& input_name);

// Matches past_key_values.N.key/value Parameter (and present.N.key/value output) names of
// layers managed by sliding window attention.
bool is_swa_kv_cache_name(const std::string& input_name);

// Matches the paged KV cache inputs of the PagedAttention model deployed by
// the GenAI continuous-batching pipeline (key_cache.N / value_cache.N, named
// by the SDPAToPagedAttention transformation).
bool is_pa_kv_cache_name(const std::string& input_name);

// One-line tensor digest for log traces: LOG_VERB("x: " << TensorBrief{t}).
// Tensors past kMaxStats elements, such as KV cache pools, print their shape only.
struct TensorBrief {
    static constexpr std::size_t kMaxInline = 16u;
    static constexpr std::size_t kMaxStats = 1u << 20;
    ov::SoPtr<ov::ITensor> tensor;
};
std::ostream& operator<<(std::ostream& os, const TensorBrief& brief);

// Structure to hold SDPA pattern nodes.
// After SplitKVCacheIntoBlocks the single past_key / past_value parameter is
// replaced by N block parameters, so both param-node fields are vectors.
// For the unmodified (non-block) case each vector contains exactly one element.
struct SDPAPatternNodes {
    std::shared_ptr<ov::Node> matmul1_node = nullptr;
    std::shared_ptr<ov::Node> matmul2_node = nullptr;
    std::shared_ptr<ov::Node> softmax_node = nullptr;
    std::shared_ptr<ov::Node> add_node = nullptr;
    // 1 (contiguous) or N (block-split) Parameter nodes feeding the KV Concat.
    std::vector<std::shared_ptr<ov::Node>> past_key_param_nodes;
    std::vector<std::shared_ptr<ov::Node>> past_value_param_nodes;
    std::shared_ptr<ov::Node> past_key_concat_node = nullptr;
    std::shared_ptr<ov::Node> past_value_concat_node = nullptr;

    bool is_valid() const {
        return matmul1_node && matmul2_node && softmax_node && add_node && past_key_concat_node &&
               past_value_concat_node;
    }

    // Log pattern information for debugging. prefix is optional.
    void log_pattern(const std::string& prefix = "") const {
        LOG_DEBUG("SDPA Pattern " << prefix << " nodes:");
        LOG_DEBUG("  MatMul1: " << (matmul1_node ? matmul1_node->get_friendly_name() : "null"));
        LOG_DEBUG("  Add: " << (add_node ? add_node->get_friendly_name() : "null"));
        LOG_DEBUG("  Softmax: " << (softmax_node ? softmax_node->get_friendly_name() : "null"));
        LOG_DEBUG("  MatMul2: " << (matmul2_node ? matmul2_node->get_friendly_name() : "null"));
        LOG_DEBUG("  Key Concat: " << (past_key_concat_node ? past_key_concat_node->get_friendly_name() : "null"));
        LOG_DEBUG(
            "  Value Concat: " << (past_value_concat_node ? past_value_concat_node->get_friendly_name() : "null"));
        LOG_DEBUG("  Past key params: " << past_key_param_nodes.size());
        LOG_DEBUG("  Past value params: " << past_value_param_nodes.size());
    }
};

// Find the decomposed SDPA sub-graph pattern (MatMul->Add->Softmax->MatMul) in a
// model and return all relevant nodes.  Returns an invalid result if not found.
SDPAPatternNodes find_sdpa_pattern_nodes(const std::shared_ptr<ov::Model>& model);
std::vector<SDPAPatternNodes> find_all_sdpa_pattern_nodes(const std::shared_ptr<ov::Model>& model);

// Traverse upward from an Add node's mask input to find the attention-mask
// Parameter.  Only unary ops are traversed; returns nullptr on failure.
std::shared_ptr<ov::op::v0::Parameter> find_mask_parameter(const std::shared_ptr<ov::Node>& add_node);

template <typename T>
void fill_tensor(ov::SoPtr<ov::ITensor> tensor, T fill_val, size_t offset = 0u) {
    T* tensor_data = tensor->data<T>();
    std::fill(tensor_data + offset, tensor_data + tensor->get_size(), fill_val);
}

void fill_tensor_bytes(ov::SoPtr<ov::ITensor> tensor, uint8_t fill_val);

template <class T>
typename std::underlying_type<T>::type _v(T&& t) {
    return static_cast<typename std::underlying_type<T>::type>(t);
}

template <class T>
class Delayed {
public:
    T& get() {
        return const_cast<T&>(get_impl());
    }
    // FIXME: since main purpose of this is to guard closure,
    // even const get should wait for the future to finish,
    // otherwise it's not ready yet (e.g. .size() method).
    const T& get() const {
        return get_impl();
    }
    T& unsafe_get() {
        return data;
    }
    void set_future(std::shared_future<void>& f) {
        future = f;
    }
    void wait() const {
        if (!done && future.valid()) {
            future.wait();
            done = true;
        }
    }

private:
    const T& get_impl() const {
        if (done)
            return data;
        if (future.valid()) {
            // Previously used `future.wait()`, which waits for completion but does not
            // propagate exceptions. `get()` retrieves the result and rethrows any
            // stored exception, but makes the future invalid afterward.
            future.get();
            done = true;
        }
        return data;
    }

    T data;
    std::shared_future<void> future;
    mutable bool done = false;
};

// Matches only the contiguous (non-block-split) past key param. Returns the layer index if matched.
std::optional<int> isPastKeyValuesKeyContiguous(const std::string& str);
// Matches only the contiguous (non-block-split) past value param. Returns the layer index if matched.
std::optional<int> isPastKeyValuesValueContiguous(const std::string& str);

// Backward compatibility: Alias for isPastKeyValuesKeyContiguous
inline std::optional<int> isPastKeyValuesKey(const std::string& str) {
    return isPastKeyValuesKeyContiguous(str);
}
// Backward compatibility: Alias for isPastKeyValuesValueContiguous
inline std::optional<int> isPastKeyValuesValue(const std::string& str) {
    return isPastKeyValuesValueContiguous(str);
}

std::optional<int> isPresentKeyValuesKey(const std::string& str);
std::optional<int> isPresentKeyValuesValue(const std::string& str);
bool isKVCacheName(const std::string& str);

namespace constants {
inline constexpr const char* past_key_values = "past_key_values";
inline constexpr const char* present = "present";
}  // namespace constants

std::string present_to_past_key_values_name(const std::string& output_name);
std::string past_key_values_to_present_name(const std::string& input_name);
std::optional<std::string> resolveKVInputName(const std::string& output_name,
                                              const std::function<bool(const std::string&)>& has_input_name);

// Matches any past key param: contiguous (past_key_values.N.key) or block-split (key_block_M).
bool isPastKeyParam(const std::string& str);
// Matches any past value param: contiguous or block-split.
bool isPastValueParam(const std::string& str);

// Detects DynamicQuantize scale/zp parameters for past KV cache.
// Returns true if the parameter name matches the DQ naming pattern.
bool isDQScaleOrZPKey(const std::string& str);
bool isDQScaleOrZPValue(const std::string& str);

// To remove input KV params that got badly matched in StatefulToStateless pass
// in Whisper model.
bool isRestoredPastKeyValueParam(const std::string& str);

}  // namespace util
}  // namespace npuw
}  // namespace ov
