// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "runtime_requirements.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "config.h"
#include "cpu_types.h"
#include "nodes/fullyconnected.h"
#include "nodes/gathermatmul.h"
#include "nodes/grouped_matmul.hpp"
#include "nodes/llm_mlp.h"
#include "nodes/paged_attn.h"
#include "nodes/qkv_proj.h"
#include "nodes/rms_norm.h"
#include "nodes/subgraph.h"
#include "openvino/core/any.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/extension.hpp"
#include "openvino/core/model.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/op_extension.hpp"
#include "openvino/core/type.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/core/version.hpp"
#include "openvino/op/util/multi_subgraph_base.hpp"
#include "openvino/opsets/opset.hpp"
#include "ov_ops/fully_connected_compressed.hpp"
#include "ov_ops/gather_matmul_compressed.hpp"
#include "ov_ops/grouped_matmul_compressed.hpp"
#include "snippets/op/subgraph.hpp"
#include "utils/cpu_capabilities.hpp"
#include "utils/precision_support.h"

#if defined(OPENVINO_ARCH_X86_64)
#    include "nodes/gated_residual.h"
#endif

namespace ov::intel_cpu {

namespace {

constexpr std::string_view meta_version = "2.0";

constexpr std::string_view cpu_architecture() {
#if defined(OPENVINO_ARCH_X86_64)
    return "x86_64";
#elif defined(OPENVINO_ARCH_X86)
    return "x86";
#elif defined(OPENVINO_ARCH_ARM)
    return "arm";
#elif defined(OPENVINO_ARCH_ARM64)
    return "arm64";
#elif defined(OPENVINO_ARCH_RISCV64)
    return "riscv64";
#else
#    error "Undefined system processor"
#endif
}

std::string runtime_version() {
    return std::to_string(OPENVINO_VERSION_MAJOR) + "." + std::to_string(OPENVINO_VERSION_MINOR) + "." +
           std::to_string(OPENVINO_VERSION_PATCH);
}

bool is_known_op(const ov::Node& node) {
    static const std::set<ov::DiscreteTypeInfo> plugin_ops = [] {
        std::set<ov::DiscreteTypeInfo> types;
        std::vector<ov::Extension::Ptr> extensions;
        OV_CREATE_EXTENSION(extensions);
        for (const auto& extension : extensions) {
            if (const auto op_extension = std::dynamic_pointer_cast<ov::BaseOpExtension>(extension)) {
                types.insert(op_extension->get_type_info());
            }
        }
        return types;
    }();
    static const std::vector<ov::OpSet> opsets = [] {
        std::vector<ov::OpSet> result;
        for (const auto& [name, make_opset] : ov::get_available_opsets()) {
            result.push_back(make_opset());
        }
        return result;
    }();
    const auto& type_info = node.get_type_info();
    return plugin_ops.count(type_info) != 0 || std::any_of(opsets.begin(), opsets.end(), [&](const ov::OpSet& opset) {
               return opset.contains_type(type_info);
           });
}

Capabilities low_precision_capabilities(Type type, const ov::element::Type& precision) {
    Capabilities hardware{precision == ov::element::bf16 ? capability::bf16 : capability::f16};
#if defined(OPENVINO_ARCH_X86_64)
    switch (type) {
    case Type::Input:
    case Type::Output:
    case Type::Convert:
    case Type::Reshape:
    case Type::Transpose:
    case Type::Concatenation:
    case Type::Split:
    case Type::StridedSlice:
    case Type::Gather:
    case Type::GatherElements:
    case Type::GatherND:
    case Type::Broadcast:
    case Type::Tile:
    case Type::Pad:
    case Type::Roll:
    case Type::DepthToSpace:
    case Type::SpaceToDepth:
    case Type::ShuffleChannels:
    case Type::BatchToSpace:
    case Type::SpaceToBatch:
    case Type::ReverseSequence:
    case Type::ExtractImagePatches:
    case Type::ScatterUpdate:
    case Type::ScatterNDUpdate:
    case Type::ScatterElementsUpdate:
    case Type::TopK:
    case Type::CumSum:
    case Type::Reduce:
    case Type::NormalizeL2:
    case Type::GRN:
    case Type::Interpolate:
    case Type::GridSample:
    case Type::FakeQuantize:
    case Type::Subgraph:
        return {};
    case Type::MVN:
        return precision == ov::element::f16 ? Capabilities{capability::dnnl_avx2} : Capabilities{};
    case Type::Eltwise:
    case Type::Lrn:
        return precision == ov::element::f16 ? Capabilities{} : hardware;
    default:
        return hardware;
    }
#elif defined(OPENVINO_ARCH_ARM64)
    switch (type) {
    case Type::Input:
    case Type::Output:
    case Type::Convert:
    case Type::Reshape:
    case Type::Transpose:
    case Type::Concatenation:
    case Type::Split:
    case Type::StridedSlice:
    case Type::Gather:
    case Type::GatherElements:
    case Type::GatherND:
    case Type::Broadcast:
    case Type::Tile:
    case Type::Pad:
    case Type::Roll:
    case Type::DepthToSpace:
    case Type::SpaceToDepth:
    case Type::ShuffleChannels:
    case Type::BatchToSpace:
    case Type::SpaceToBatch:
    case Type::ReverseSequence:
    case Type::ExtractImagePatches:
    case Type::ScatterUpdate:
    case Type::ScatterNDUpdate:
    case Type::ScatterElementsUpdate:
    case Type::TopK:
    case Type::CumSum:
    case Type::NormalizeL2:
    case Type::GRN:
    case Type::Interpolate:
    case Type::FakeQuantize:
    case Type::Eltwise:
    case Type::Lrn:
    case Type::RNNSeq:
    case Type::Subgraph:
        return {};
    default:
        return hardware;
    }
#else
    switch (type) {
    case Type::Input:
    case Type::Output:
    case Type::Convert:
        return {};
    default:
        return hardware;
    }
#endif
}

class RequirementsCollector {
public:
    explicit RequirementsCollector(const Config& config) : m_config(config) {}

    void collect(const std::shared_ptr<const ov::Model>& model) {
        collect_model(model, false);
    }

    [[nodiscard]] std::string caps() const {
        std::ostringstream ss;
        for (auto cap = m_caps.begin(); cap != m_caps.end(); ++cap) {
            ss << (cap == m_caps.begin() ? "" : ",") << *cap;
        }
        return ss.str();
    }

private:
    void collect_model(const std::shared_ptr<const ov::Model>& model, bool in_snippets) {
        for (const auto& node : model->get_ordered_ops()) {
            if (!in_snippets) {
                collect_node_caps(node);
            }
            if (const auto multi_subgraph = ov::as_type_ptr<const ov::op::util::MultiSubGraphOp>(node)) {
                const bool is_snippets = in_snippets || ov::is_type<const ov::snippets::op::Subgraph>(node);
                for (const auto& body : multi_subgraph->get_functions()) {
                    collect_model(body, is_snippets);
                }
            }
        }
    }

    void collect_precision_caps(const ov::Node& node, Type type) {
        for (const auto& precision : {ov::element::bf16, ov::element::f16}) {
            if (precision == ov::element::bf16 && !has_capability(capability::bf16).value_or(false)) {
                continue;
            }
            const auto is_precision = [&](const ov::element::Type& port_precision) {
                return port_precision == precision;
            };
            bool uses_precision = false;
            for (size_t i = 0; i < node.get_input_size() && !uses_precision; ++i) {
                uses_precision = is_precision(node.get_input_element_type(i));
            }
            for (size_t i = 0; i < node.get_output_size() && !uses_precision; ++i) {
                uses_precision = is_precision(node.get_output_element_type(i));
            }
            if (uses_precision) {
                add(low_precision_capabilities(type, precision));
            }
        }
    }

    void collect_node_caps(const std::shared_ptr<const ov::Node>& node) {
        if (!is_known_op(*node)) {
            m_caps.insert(exact_isa_capability());
            return;
        }
        const auto type = TypeFromName(node->get_type_name());
        collect_precision_caps(*node, type);
        switch (type) {
        case Type::Subgraph:
            add(node::Subgraph::requiredCapabilities(node));
            break;
        case Type::RMS:
            add(node::RMSNorm::requiredCapabilities(node));
            break;
        case Type::LLMMLP:
            add(node::LLMMLP::requiredCapabilities(node));
            break;
        case Type::QKVProjection:
            add(node::QKVProjection::requiredCapabilities(node));
            break;
        case Type::FullyConnected:
            if (ov::is_type<ov::op::internal::FullyConnectedCompressed>(node)) {
                add(node::FullyConnected::requiredCompressedCapabilities(node, m_config));
            }
            break;
        case Type::GatherMatmul:
            if (ov::is_type<ov::op::internal::GatherMatmulCompressed>(node)) {
                add(node::GatherMatmul::requiredCompressedCapabilities(node, m_config));
            }
            break;
        case Type::GroupedMatMul:
            if (ov::is_type<ov::op::internal::GroupedMatMulCompressed>(node)) {
                add(node::GroupedMatMul::requiredCompressedCapabilities(node, m_config));
            }
            break;
        case Type::PagedAttention:
            add(node::PagedAttention::requiredCapabilities());
            break;
#if defined(OPENVINO_ARCH_X86_64)
        case Type::GatedResidual:
            add(node::GatedResidual::requiredCapabilities(node));
            break;
#else
        case Type::GatedResidual:
#endif
        case Type::Unknown:
        case Type::If:
        case Type::Reorder:
        case Type::Input:
        case Type::Output:
        case Type::Eye:
        case Type::Convolution:
        case Type::Deconvolution:
        case Type::Lrn:
        case Type::Pooling:
        case Type::AdaptivePooling:
        case Type::Softmax:
        case Type::Split:
        case Type::Concatenation:
        case Type::Eltwise:
        case Type::MatMul:
        case Type::Reshape:
        case Type::ShapeOf:
        case Type::NonZero:
        case Type::Tile:
        case Type::ROIAlign:
        case Type::ROIAlignRotated:
        case Type::ROIPooling:
        case Type::PSROIPooling:
        case Type::BatchToSpace:
        case Type::DepthToSpace:
        case Type::Pad:
        case Type::Transpose:
        case Type::SpaceToBatch:
        case Type::SpaceToDepth:
        case Type::SparseFillEmptyRows:
        case Type::StridedSlice:
        case Type::MemoryOutput:
        case Type::MemoryInput:
        case Type::RNNCell:
        case Type::RNNSeq:
        case Type::FakeQuantize:
        case Type::BinaryConvolution:
        case Type::DeformableConvolution:
        case Type::TensorIterator:
        case Type::Convert:
        case Type::ColorConvert:
        case Type::Col2Im:
        case Type::MVN:
        case Type::NormalizeL2:
        case Type::ScatterUpdate:
        case Type::ScatterElementsUpdate:
        case Type::ScatterNDUpdate:
        case Type::StringTensorPack:
        case Type::StringTensorUnpack:
        case Type::Interpolate:
        case Type::Reduce:
        case Type::Broadcast:
        case Type::EmbeddingBagPacked:
        case Type::EmbeddingBagOffsets:
        case Type::EmbeddingSegmentsSum:
        case Type::EmbeddingBagPackedSum:
        case Type::EmbeddingBagOffsetsSum:
        case Type::Gather:
        case Type::GatherElements:
        case Type::GatherND:
        case Type::GridSample:
        case Type::OneHot:
        case Type::RegionYolo:
        case Type::Roll:
        case Type::Reference:
        case Type::ShuffleChannels:
        case Type::DFT:
        case Type::RDFT:
        case Type::STFT:
        case Type::ISTFT:
        case Type::Math:
        case Type::CTCLoss:
        case Type::Bucketize:
        case Type::CTCGreedyDecoder:
        case Type::CTCGreedyDecoderSeqLen:
        case Type::CumSum:
        case Type::DetectionOutput:
        case Type::ExperimentalDetectronDetectionOutput:
        case Type::LogSoftmax:
        case Type::TopK:
        case Type::GatherTree:
        case Type::GRN:
        case Type::Range:
        case Type::Proposal:
        case Type::ReorgYolo:
        case Type::ReverseSequence:
        case Type::ExperimentalDetectronTopKROIs:
        case Type::ExperimentalDetectronROIFeatureExtractor:
        case Type::ExperimentalDetectronPriorGridGenerator:
        case Type::ExperimentalDetectronGenerateProposalsSingleImage:
        case Type::ExtractImagePatches:
        case Type::GenerateProposals:
        case Type::Identity:
        case Type::Inverse:
        case Type::NonMaxSuppression:
        case Type::MatrixNms:
        case Type::MulticlassNms:
        case Type::Multinomial:
        case Type::SubModel:
        case Type::PriorBox:
        case Type::PriorBoxClustered:
        case Type::Interaction:
        case Type::RandomUniform:
        case Type::Unique:
        case Type::Ngram:
        case Type::NgramHash:
        case Type::ScaledDotProductAttention:
        case Type::PaKVReorder:
        case Type::RoPE:
        case Type::CausalMaskPreprocess:
        case Type::SearchSorted:
        case Type::SegmentMax:
        case Type::Histc:
        case Type::LoRA:
        case Type::GatedDeltaNet:
        case Type::PagedGatedDeltaNet:
        case Type::SelectiveSSM:
        case Type::PagedSelectiveSSM:
        case Type::PagedCausalConv1D:
        case Type::QSAIndexer:
        case Type::SparseSDPA:
        case Type::PagedQSAIndexer:
        case Type::SparsePA:
            break;
        }
    }

    void add(const Capabilities& caps) {
        for (const auto& cap : caps) {
            m_caps.emplace(cap);
        }
    }

    const Config& m_config;
    std::set<std::string> m_caps;
};

std::vector<std::string> split(const std::string& str, char delim) {
    std::vector<std::string> result;
    if (str.empty()) {
        return result;
    }
    std::string item;
    std::istringstream ss(str);
    while (std::getline(ss, item, delim)) {
        result.push_back(item);
    }
    if (str.back() == delim) {
        result.emplace_back();
    }
    return result;
}

std::string check_caps(const std::string& caps) {
    for (const auto& cap : split(caps, ',')) {
        const auto present = has_capability(cap);
        if (!present.has_value()) {
            return "unknown capability '" + cap + "'";
        }
        if (!present.value()) {
            return "host lacks required capability '" + cap + "'";
        }
    }
    return {};
}

}  // namespace

bool is_openvino_version_compatible(std::string_view version) {
    const auto build_info = version.find('-');
    const auto numbers = version.substr(0, build_info);
    const auto is_number = [](std::string_view str) {
        return !str.empty() && std::all_of(str.begin(), str.end(), [](char c) {
            return c >= '0' && c <= '9';
        });
    };
    std::string_view major;
    std::string_view minor;
    size_t count = 0;
    for (size_t begin = 0;; ++count) {
        const auto end = numbers.find('.', begin);
        const auto number = numbers.substr(begin, end == std::string_view::npos ? end : end - begin);
        if (!is_number(number)) {
            return false;
        }
        if (count == 0) {
            major = number;
        } else if (count == 1) {
            minor = number;
        }
        if (end == std::string_view::npos) {
            break;
        }
        begin = end + 1;
    }
    // A build number (CI_BUILD_NUMBER) may have a fourth, tweak version number: <major>.<minor>.<patch>.<tweak>-<build>
    const size_t max_count = build_info == std::string_view::npos ? 2 : 3;
    if (count < 2 || count > max_count) {
        return false;
    }
    // Internal operations stay compatible across patch versions of the same major and minor version. Developers must
    // not break the compatibility of internal operations within a minor version: any incompatible change, including
    // adding new internal operations, may only be introduced together with a minor or major version change.
    return major == std::to_string(OPENVINO_VERSION_MAJOR) && minor == std::to_string(OPENVINO_VERSION_MINOR);
}

std::string build_runtime_requirements(const std::shared_ptr<const ov::Model>& model, const Config& config) {
    RequirementsCollector collector(config);
    collector.collect(model);

    std::ostringstream ss;
    ss << "meta=" << meta_version << ";ov=" << runtime_version() << ";arch=" << cpu_architecture()
       << ";caps=" << collector.caps();
    return ss.str();
}

namespace {

constexpr const char* producer_info_key = "intel_cpu_producer_info";
constexpr const char* producer_precision_key = "INFERENCE_PRECISION_HINT";
constexpr const char* producer_dynamic_quantization_key = "DYNAMIC_QUANTIZATION_GROUP_SIZE";
constexpr const char* producer_capabilities_key = "HOST_CAPABILITIES";

std::optional<std::string> producer_info(const ov::Model& model, const char* key) {
    if (!model.has_rt_info(producer_info_key)) {
        return std::nullopt;
    }
    const auto& info = model.get_rt_info<ov::AnyMap>(producer_info_key);
    const auto it = info.find(key);
    if (it == info.end()) {
        return std::nullopt;
    }
    return it->second.as<std::string>();
}

}  // namespace

void store_producer_info(ov::Model& model, const Config& config) {
    std::ostringstream caps;
    for (const auto& cap : host_capabilities()) {
        caps << (caps.tellp() == 0 ? "" : ",") << cap;
    }
    model.set_rt_info(
        ov::AnyMap{{producer_precision_key, config.inferencePrecision.to_string()},
                   {producer_dynamic_quantization_key, std::to_string(config.fcDynamicQuantizationGroupSize)},
                   {producer_capabilities_key, caps.str()}},
        producer_info_key);
}

std::optional<uint64_t> apply_producer_dynamic_quantization(const ov::Model& model, Config& config) {
    const auto stored = producer_info(model, producer_dynamic_quantization_key);
    if (!stored.has_value()) {
        return std::nullopt;
    }
    uint64_t group_size = 0;
    try {
        size_t pos = 0;
        group_size = std::stoull(stored.value(), &pos);
        OPENVINO_ASSERT(pos == stored->size());
    } catch (...) {
        OPENVINO_THROW("[CPU] Cannot import compiled blob: invalid stored dynamic quantization group size ",
                       stored.value());
    }
    const auto requested = config.fcDynamicQuantizationGroupSize;
    config.fcDynamicQuantizationGroupSize = group_size;
    if (config.fcDynamicQuantizationGroupSizeSetExplicitly && requested != group_size) {
        return requested;
    }
    return std::nullopt;
}

std::optional<ov::element::Type> apply_producer_precision(const ov::Model& model, Config& config) {
    const auto stored = producer_info(model, producer_precision_key);
    if (!stored.has_value()) {
        return std::nullopt;  // blob of an older producer: the host default applies
    }
    const ov::element::Type precision(stored.value());
    ov::element::Type effective;
    if (precision == ov::element::bf16 || precision == ov::element::f16) {
        effective = hasHardwareSupport(precision) ? precision : ov::element::f32;
    } else if (precision == ov::element::f32 || precision == ov::element::dynamic) {
        effective = precision;
    } else {
        OPENVINO_THROW("[CPU] Cannot import compiled blob: invalid stored inference precision ", stored.value());
    }
    const auto requested = config.inferencePrecision;
    config.inferencePrecision = effective;
    if (config.inferencePrecisionSetExplicitly && requested != effective) {
        return requested;
    }
    return std::nullopt;
}

std::vector<std::string> capabilities_missing_on_producer(const ov::Model& model) {
    const auto stored = producer_info(model, producer_capabilities_key);
    if (!stored.has_value()) {
        return {};
    }
    const auto producer_caps = split(stored.value(), ',');
    std::vector<std::string> missing;
    for (const auto& cap : host_capabilities()) {
        if (std::find(producer_caps.begin(), producer_caps.end(), cap) == producer_caps.end()) {
            missing.push_back(cap);
        }
    }
    return missing;
}

std::string check_runtime_requirements(const std::string& requirements) {
    std::map<std::string, std::string> fields;
    for (const auto& field : split(requirements, ';')) {
        const auto pos = field.find('=');
        if (pos == std::string::npos || !fields.emplace(field.substr(0, pos), field.substr(pos + 1)).second) {
            return "malformed requirements field '" + field + "'";
        }
    }

    const auto meta = fields.find("meta");
    if (meta == fields.end() || meta->second != meta_version) {
        return "unsupported requirements format (expected meta=" + std::string(meta_version) + ")";
    }
    for (const auto& [key, value] : fields) {
        if (key != "meta" && key != "ov" && key != "arch" && key != "caps") {
            return "unknown requirements field '" + key + "'";
        }
    }
    for (const auto* key : {"ov", "arch", "caps"}) {
        if (fields.count(key) == 0) {
            return std::string("missing requirements field '") + key + "'";
        }
    }

    if (!is_openvino_version_compatible(fields["ov"])) {
        return "blob was produced by OpenVINO " + fields["ov"] + ", which is not compatible with the current version " +
               runtime_version();
    }

    if (fields["arch"] != cpu_architecture()) {
        return "blob was produced for " + fields["arch"] + " architecture";
    }

    return check_caps(fields["caps"]);
}

bool is_runtime_requirements_compatible(const std::string& requirements) {
    return check_runtime_requirements(requirements).empty();
}

}  // namespace ov::intel_cpu
