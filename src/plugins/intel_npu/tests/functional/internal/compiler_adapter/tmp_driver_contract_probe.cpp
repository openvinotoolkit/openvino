// TEMPORARY: prints what the driver answers to the graph argument queries. Do not merge.
//
// Run (the output goes to stdout, every line starts with TMPDEBUG):
//   ov_npu_func_tests --gtest_filter=TmpDriverContractProbe.* > probe.txt 2>&1

#include <gtest/gtest.h>

#include <algorithm>
#include <iostream>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "common/utils.hpp"
#include "intel_npu/utils/zero/zero_result.hpp"
#include "model_serializer.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/assign.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/read_value.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/result.hpp"
#include "openvino/runtime/intel_npu/properties.hpp"
#include "ze_graph_ext_wrappers.hpp"

namespace {

std::string hexResult(const ze_result_t result) {
    std::ostringstream out;
    out << "0x" << std::hex << static_cast<uint32_t>(result) << std::dec << " " << ::intel_npu::ze_result_to_string(result);
    return out.str();
}

// NUL is shown as \0, a run of NULs as \0xN, and 0x01 (the marker of bytes the driver left untouched) as \x1
std::string escaped(const std::vector<char>& bytes) {
    std::ostringstream out;
    size_t i = 0;
    while (i < bytes.size()) {
        const auto c = static_cast<unsigned char>(bytes[i]);
        if (c == 0) {
            size_t run = 0;
            while (i < bytes.size() && bytes[i] == 0) {
                ++run;
                ++i;
            }
            out << "\\0";
            if (run > 1) {
                out << "x" << run;
            }
            continue;
        }
        if (c >= 32 && c < 127) {
            out << static_cast<char>(c);
        } else {
            out << "\\x" << std::hex << static_cast<int>(c) << std::dec;
        }
        ++i;
    }
    return out.str();
}

std::string oneLine(std::string text, const size_t limit = 300) {
    std::replace(text.begin(), text.end(), '\n', ' ');
    std::replace(text.begin(), text.end(), '\r', ' ');
    return text.substr(0, limit);
}

struct NamesAnswer {
    ze_result_t sizeResult = ZE_RESULT_SUCCESS;
    ze_result_t dataResult = ZE_RESULT_SUCCESS;
    std::vector<char> bytes;
};

class Probe {
public:
    Probe()
        : _init(::intel_npu::ZeroInitStructsHolder::getInstance()),
          _wrappers(_init) {}

    void printEnvironment() {
        const auto version = _init->getGraphDdiTable().version();
        const auto compiler = _init->getCompilerProperties().compilerVersion;
        std::cout << "TMPDEBUG environment: graph ext " << ZE_MAJOR_VERSION(version) << "." << ZE_MINOR_VERSION(version)
                  << ", driver compiler " << compiler.major << "." << compiler.minor << std::endl;
    }

    // Returns false (and prints why) when the driver could not compile the model
    bool compile(const std::shared_ptr<ov::Model>& model, const std::string& flags, ::intel_npu::GraphDescriptor& desc) {
        try {
            const auto properties = _init->getCompilerProperties();
            auto serializedIR =
                ::intel_npu::compiler_utils::serializeIR(model,
                                                         properties.compilerVersion,
                                                         properties.maxOVOpsetVersionSupported,
                                                         ov::intel_npu::ModelSerializerVersion::ALL_WEIGHTS_COPY,
                                                         [](const std::string&, const std::optional<std::string>&) {
                                                             return true;
                                                         });
            desc = _wrappers.getGraphDescriptor(std::move(serializedIR), flags, true);
            return true;
        } catch (const std::exception& e) {
            std::cout << "TMPDEBUG   compile threw: " << oneLine(e.what()) << std::endl;
            return false;
        }
    }

    void destroy(::intel_npu::GraphDescriptor& desc) {
        _wrappers.destroyGraph(desc);
    }

    NamesAnswer queryNames(const ze_graph_handle_t handle, const uint32_t index, const ze_graph_argument_name_type_t type) {
        auto& ddi = _init->getGraphDdiTable();
        NamesAnswer answer;
        size_t size = 0;
        answer.sizeResult = ddi.pfnGetArgumentNames(handle, index, type, &size, nullptr);
        answer.bytes.assign(size, '\1');
        size_t available = size;
        answer.dataResult = ddi.pfnGetArgumentNames(handle, index, type, &available, answer.bytes.data());
        return answer;
    }

    // What the driver does with a buffer one byte too small
    std::string undersizedResult(const ze_graph_handle_t handle,
                                 const uint32_t index,
                                 const ze_graph_argument_name_type_t type,
                                 const size_t fullSize) {
        if (fullSize < 2) {
            return "n/a";
        }
        auto& ddi = _init->getGraphDdiTable();
        size_t available = fullSize - 1;
        std::vector<char> buffer(available, '\1');
        const auto result = ddi.pfnGetArgumentNames(handle, index, type, &available, buffer.data());
        return hexResult(result) + ", size after the call " + std::to_string(available);
    }

    uint32_t argumentCount(const ::intel_npu::GraphDescriptor& desc) {
        ze_graph_properties_t props = {};
        props.stype = ZE_STRUCTURE_TYPE_GRAPH_PROPERTIES;
        _init->getGraphDdiTable().pfnGetProperties(desc._handle, &props);
        return props.numGraphArgs;
    }

    // Raw answers of properties_3, properties_4 and the IR metadata for every argument
    void dumpArguments(const ::intel_npu::GraphDescriptor& desc) {
        auto& ddi = _init->getGraphDdiTable();
        for (uint32_t i = 0; i < argumentCount(desc); ++i) {
            const auto name = queryNames(desc._handle, i, ZE_GRAPH_ARGUMENT_NAME);
            std::ostringstream line;
            line << "TMPDEBUG   arg " << i << " '" << escaped(name.bytes) << "'";

            ze_graph_argument_properties_3_t p3 = {};
            p3.stype = ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_PROPERTIES_3;
            const auto r3 = ddi.pfnGetArgumentProperties3(desc._handle, i, &p3);
            line << " | p3 " << hexResult(r3);
            if (r3 == ZE_RESULT_SUCCESS) {
                line << " dims_count=" << p3.dims_count << " dims=";
                for (uint32_t d = 0; d < ZE_MAX_GRAPH_ARGUMENT_DIMENSIONS_SIZE; ++d) {
                    line << p3.dims[d] << ' ';
                }
                line << "network=" << p3.networkPrecision << " device=" << p3.devicePrecision;
            }

            ze_graph_argument_properties_4_t p4 = {};
            p4.stype = ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_PROPERTIES_4;
            const auto r4 = ddi.pfnGetArgumentProperties4(desc._handle, i, &p4);
            line << " | p4 " << hexResult(r4);
            if (r4 == ZE_RESULT_SUCCESS) {
                line << " dims=";
                for (uint32_t d = 0; d < ZE_MAX_GRAPH_ARGUMENT_DIMENSIONS_SIZE_8; ++d) {
                    line << p4.dims[d] << ' ';
                }
                line << "precision=" << p4.precision;
            }

            ze_graph_argument_metadata_t metadata = {};
            metadata.stype = ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_METADATA;
            const auto rm = ddi.pfnGraphGetArgumentMetadata(desc._handle, i, &metadata);
            line << " | md " << hexResult(rm);
            if (rm == ZE_RESULT_SUCCESS) {
                line << " shape_size=" << metadata.shape_size;
            }
            std::cout << line.str() << std::endl;
        }
    }

    // What the plugin builds from those answers (the real code path)
    void dumpPluginMetadata(::intel_npu::GraphDescriptor& desc) {
        try {
            const auto meta = _wrappers.getNetworkMeta(desc);
            for (const auto* list : {&meta.inputs, &meta.outputs}) {
                for (const auto& d : *list) {
                    std::cout << "TMPDEBUG   plugin " << (list == &meta.inputs ? "in " : "out") << " '"
                              << d.nameFromCompiler << "' shape=" << d.shapeFromCompiler << " precision=" << d.precision
                              << " state=" << d.isStateInput << d.isStateOutput << " strided=" << d.supportsStridedLayout
                              << std::endl;
                }
            }
        } catch (const std::exception& e) {
            std::cout << "TMPDEBUG   plugin getNetworkMeta threw: " << oneLine(e.what()) << std::endl;
        }
    }

private:
    std::shared_ptr<::intel_npu::ZeroInitStructsHolder> _init;
    ::intel_npu::ZeGraphExtWrappers _wrappers;
};

std::shared_ptr<ov::Model> makePlainModel(const ov::Shape& shape) {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);
    auto one = std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{1}, std::vector<float>{1.f});
    auto add = std::make_shared<ov::op::v1::Add>(input, one);
    return std::make_shared<ov::Model>(ov::OutputVector{add}, ov::ParameterVector{input}, "plain");
}

// The state arguments are added by the compiler and have no IR metadata
std::shared_ptr<ov::Model> makeStateModel(const ov::Shape& shape) {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);
    auto init = std::make_shared<ov::op::v0::Constant>(ov::element::f32, shape, 0);
    auto read = std::make_shared<ov::op::v3::ReadValue>(init, "state_hr");
    auto add = std::make_shared<ov::op::v1::Add>(read, input);
    auto assign = std::make_shared<ov::op::v3::Assign>(add, "state_hr");
    auto result = std::make_shared<ov::op::v0::Result>(add);
    return std::make_shared<ov::Model>(ov::ResultVector{result},
                                       ov::SinkVector{assign},
                                       ov::ParameterVector{input},
                                       "state");
}

}  // namespace

TEST(TmpDriverContractProbe, Environment) {
    Probe probe;
    probe.printEnvironment();
}

// Rank 3 to 7, with and without a trailing dimension of 1, for arguments of the model and added by the compiler
TEST(TmpDriverContractProbe, DimensionsAndPadding) {
    NPU_SKIP_IF_GRAPH_EXT_LOWER_THAN(1, 20);
    Probe probe;
    probe.printEnvironment();
    const std::vector<size_t> dimPool = {2, 3, 2, 3, 2, 3, 2};

    for (const bool withState : {false, true}) {
        for (size_t rank = 3; rank <= dimPool.size(); ++rank) {
            for (const bool trailingOne : {false, true}) {
                ov::Shape shape(dimPool.begin(), dimPool.begin() + rank);
                if (trailingOne) {
                    shape.back() = 1;
                }
                std::cout << "TMPDEBUG === " << (withState ? "state" : "plain") << " model, rank " << rank
                          << ", shape " << shape << std::endl;

                ::intel_npu::GraphDescriptor desc;
                if (!probe.compile(withState ? makeStateModel(shape) : makePlainModel(shape), "", desc)) {
                    continue;
                }
                probe.dumpArguments(desc);
                probe.dumpPluginMetadata(desc);
                probe.destroy(desc);
            }
        }
    }
}

// The bytes of the associated tensor names, and what the driver does with a buffer that is too small
TEST(TmpDriverContractProbe, TensorNames) {
    NPU_SKIP_IF_GRAPH_EXT_LOWER_THAN(1, 20);
    Probe probe;
    probe.printEnvironment();

    for (const bool named : {false, true}) {
        std::cout << "TMPDEBUG === " << (named ? "model with tensor names a, bc (input) and \"x,y\" (output)"
                                               : "model without tensor names")
                  << std::endl;
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 3, 8, 8});
        auto one = std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{1}, std::vector<float>{1.f});
        auto add = std::make_shared<ov::op::v1::Add>(input, one);
        if (named) {
            input->get_output_tensor(0).set_names({"a", "bc"});
            add->get_output_tensor(0).set_names({"x,y"});
        }
        auto model = std::make_shared<ov::Model>(ov::OutputVector{add}, ov::ParameterVector{input}, "names");

        ::intel_npu::GraphDescriptor desc;
        if (!probe.compile(model, "", desc)) {
            continue;
        }
        for (uint32_t i = 0; i < probe.argumentCount(desc); ++i) {
            for (const auto type : {ZE_GRAPH_ARGUMENT_NAME,
                                    ZE_GRAPH_ARGUMENT_DEBUG_FRIENDLY_NAME,
                                    ZE_GRAPH_ARGUMENT_ASSOCIATED_TENSOR_NAMES}) {
                const auto answer = probe.queryNames(desc._handle, i, type);
                const char* label = type == ZE_GRAPH_ARGUMENT_NAME
                                        ? "NAME"
                                        : (type == ZE_GRAPH_ARGUMENT_DEBUG_FRIENDLY_NAME ? "DEBUG" : "TENSOR_NAMES");
                std::cout << "TMPDEBUG   arg " << i << " " << label << ": size call " << hexResult(answer.sizeResult)
                          << ", data call " << hexResult(answer.dataResult) << ", size " << answer.bytes.size()
                          << ", bytes [" << escaped(answer.bytes) << "]";
                if (type == ZE_GRAPH_ARGUMENT_ASSOCIATED_TENSOR_NAMES) {
                    const auto parsed =
                        ::intel_npu::parseTensorNames({answer.bytes.data(), answer.bytes.size()});
                    std::cout << ", parseTensorNames:";
                    for (const auto& name : std::set<std::string>(parsed.begin(), parsed.end())) {
                        std::cout << " '" << name << "'";
                    }
                    std::cout << ", buffer one byte too small: "
                              << probe.undersizedResult(desc._handle, i, type, answer.bytes.size());
                }
                std::cout << std::endl;
            }
        }
        probe.destroy(desc);
    }
}

// Network and device precision of properties_3 against the precision of properties_4, as the plugin compiles it
TEST(TmpDriverContractProbe, Precision) {
    NPU_SKIP_IF_GRAPH_EXT_LOWER_THAN(1, 20);
    Probe probe;
    probe.printEnvironment();

    for (const auto& type : {ov::element::f32,
                             ov::element::f16,
                             ov::element::bf16,
                             ov::element::i32,
                             ov::element::i64,
                             ov::element::u8,
                             ov::element::i8,
                             ov::element::boolean}) {
        std::cout << "TMPDEBUG === input type " << type << std::endl;
        auto input = std::make_shared<ov::op::v0::Parameter>(type, ov::Shape{1, 3, 8, 8});
        auto convert = std::make_shared<ov::op::v0::Convert>(input, ov::element::f32);
        auto relu = std::make_shared<ov::op::v0::Relu>(convert);
        auto model = std::make_shared<ov::Model>(ov::OutputVector{relu}, ov::ParameterVector{input}, "precision");

        ::intel_npu::GraphDescriptor desc;
        if (!probe.compile(model, ::intel_npu::compiler_utils::serializeIOInfo(model, true), desc)) {
            continue;
        }
        probe.dumpArguments(desc);
        probe.dumpPluginMetadata(desc);
        probe.destroy(desc);
    }
}
