// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Compiler Interface

#pragma once

#include <memory>
#include <optional>

#include "intel_npu/common/icompiler_adapter.hpp"
#include "intel_npu/common/iprofiling_decoder.hpp"
#include "intel_npu/common/npu.hpp"
#include "intel_npu/utils/logger/logger.hpp"
#include "intel_npu/utils/zero/zero_graph_ext_wrappers.hpp"
#include "intel_npu/utils/zero/zero_init.hpp"
#include "ivcl_compiler.hpp"

namespace intel_npu {

class PluginCompilerAdapter final : public ICompilerAdapter {
public:
    /**
     * @brief Adapts an already-constructed compiler.
     *
     * The adapter never loads or constructs a compiler itself; composition is the caller's job.
     *
     * @param zeroInitStruct Pass null to construct without a Level Zero driver; the adapter then
     *        produces export-only graphs with no runtime metadata.
     * @param compiler The compiler-in-plugin to adapt; must be non-null.
     * @param profilingDecoder The profiling decoder to hand to every compiled graph; may be empty.
     */
    PluginCompilerAdapter(const std::shared_ptr<ZeroInitStructsHolder>& zeroInitStruct,
                          const std::shared_ptr<IVCLCompiler>& compiler,
                          const std::shared_ptr<IProfilingDecoder>& profilingDecoder = nullptr);

    std::shared_ptr<IGraph> compile(const std::shared_ptr<const ov::Model>& model,
                                    const Config& config,
                                    const AdapterDescriptor& adapterDesc) const override;

    std::shared_ptr<IGraph> compileWS(const std::shared_ptr<ov::Model>& model,
                                      const Config& config,
                                      const AdapterDescriptor& adapterDesc) const override;

    ov::SupportedOpsMap query(const std::shared_ptr<const ov::Model>& model, const Config& config) const override;

    std::vector<std::string> get_supported_options() const override;

    bool is_option_supported(const std::string& optName,
                             const std::optional<std::string>& optValue = std::nullopt) const override;

    uint32_t get_version() const override;

    std::vector<std::string> resolve_compilation_target_bundles(const Config& config) const override;

    std::vector<std::string> get_offline_compilation_targets() const override;

private:
    std::shared_ptr<ZeroInitStructsHolder> _zeroInitStruct;
    std::shared_ptr<ZeroGraphExtWrappers> _zeGraphExt;
    std::shared_ptr<IVCLCompiler> _compiler;
    std::shared_ptr<IProfilingDecoder> _profilingDecoder;

    Logger _logger;
};

}  // namespace intel_npu
