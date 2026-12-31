// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <functional>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "openvino/core/type/float16.hpp"
#include "openvino/runtime/iasync_infer_request.hpp"
#include "openvino/runtime/itensor.hpp"

namespace ov::npuw::orc {
class Stream;
}

namespace ov::npuw::rope {

enum class RopeMode { Short, Long };

struct CosSinSpec {
    std::string cos_input, sin_input, position_ids_input;
    std::vector<float> inv_freq;
    std::vector<float> inv_freq_long;
    // true: HF rotate_half layout. The row is [freqs, freqs] (width 2*n),
    //       and dim i is paired with dim i + n.
    // false: the row is [freqs] (width n), without duplication.
    bool rotate_half = false;

    size_t row_width() const;
    void validate() const;
    bool operator==(const CosSinSpec& other) const;
    void compute_rows(const int64_t* positions, size_t n, RopeMode mode, ov::float16* cos, ov::float16* sin) const;
    void serialize(orc::Stream& stream);
};

class ModelRope {
public:
    size_t find_or_add(CosSinSpec spec);
    bool has_longrope() const {
        return m_longrope_idx.has_value();
    }
    const CosSinSpec& longrope() const;
    const std::vector<CosSinSpec>& specs() const {
        return m_specs;
    }
    RopeMode mode(int64_t max_position, uint64_t context_limit) const;
    RopeMode mode(const ov::SoPtr<ov::ITensor>& positions, uint64_t context_limit) const;
    void serialize(orc::Stream& stream);

private:
    std::vector<CosSinSpec> m_specs;
    std::optional<size_t> m_longrope_idx;
};

using PortsMap = std::unordered_map<std::string, ov::Output<const ov::Node>>;
using TensorGetter = std::function<ov::SoPtr<ov::ITensor>(const ov::Output<const ov::Node>&)>;

class RowFiller {
public:
    explicit RowFiller(const ModelRope& rope) : m_rope(rope) {}

    void fill(const TensorGetter& get, const PortsMap& ports, RopeMode mode);
    void fill_cached(const TensorGetter& get, const PortsMap& ports, RopeMode mode);
    void fill(const std::shared_ptr<ov::IAsyncInferRequest>& request, const PortsMap& ports, RopeMode mode);
    void fill_cached(const std::shared_ptr<ov::IAsyncInferRequest>& request, const PortsMap& ports, RopeMode mode);
    // Checks the generated input pairs in a stage. The port maps do not change
    // after the request is created, so call it once per stage there, not for each infer.
    void validate_ports(const PortsMap& ports) const;

private:
    struct CachedWindow {
        bool valid = false;
        int64_t base = 0;
        RopeMode mode = RopeMode::Short;
        std::vector<ov::float16> cos, sin;
    };
    void fill_rows(const TensorGetter& get, const PortsMap& ports, RopeMode mode, bool cached);
    // The owning request keeps the compiled model, and thus ModelRope, alive.
    const ModelRope& m_rope;
    std::vector<CachedWindow> m_cache;
};

}  // namespace ov::npuw::rope
