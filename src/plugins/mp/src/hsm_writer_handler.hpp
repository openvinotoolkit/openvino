// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <ostream>
#include <string>
#include <vector>

#include "openvino/runtime/hsm_writer.hpp"
#include "openvino/runtime/icompiled_model.hpp"
#include "openvino/runtime/so_ptr.hpp"

namespace ov::mp {

/// Writes the sections of an MP blob, see hsm_common.hpp.
class HsmWriterHandler final : public runtime::hsm::ISectionWriterHandler {
public:
    /// @p destination is the stream the IWriter writes into; it must be seekable.
    HsmWriterHandler(std::ostream& destination, std::string metadata, std::vector<ov::SoPtr<ov::ICompiledModel>> ranks);

    /// The handler must outlive IWriter::finalize(): the sections borrow its buffers and run the rank exports.
    void handle_section(runtime::hsm::IWriter& writer) const override;

private:
    std::ostream& m_destination;
    std::string m_runtime_requirements;
    std::string m_metadata;
    std::vector<ov::SoPtr<ov::ICompiledModel>> m_ranks;
};

}  // namespace ov::mp
