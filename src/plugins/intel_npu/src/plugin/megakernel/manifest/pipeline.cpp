// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "megakernel/manifest/parse.hpp"

namespace intel_npu::megakernel::manifest_detail {

void parsePipeline(Context& ctx) {
    const value& root = ctx.root;
    Manifest& m = ctx.m;
    auto& unusedStages = ctx.unusedStages;
    auto& altStage = ctx.altStage;
    auto& altFrom = ctx.altFrom;
    if (root.contains("pipeline")) {
        const auto& pipeline = root.at("pipeline");
        for (const auto& item : object(pipeline, "pipeline").items()) {
            const auto& name = item.key();
            const std::string pf = "pipeline." + name;
            if (name == "type") {
                if (text(item.value(), pf) != "llm") {
                    bad(pf, "only llm is supported");
                }
            } else if (name == "prefill_full") {
                // another way in for a long prompt, run by stage kernels of its own: the plugin does not use it, and
                // does not read the stages
                for (const auto& stage : array(key(item.value(), "stages", pf), pf + ".stages")) {
                    unusedStages.insert(text(stage, pf + ".stages"));
                }
            } else if (name == "long_rope") {
                Manifest::LongRope lr;
                lr.from = u32(key(item.value(), "from", pf), pf + ".from");
                lr.table = text(key(item.value(), "table", pf), pf + ".table");
                lr.file = text(key(item.value(), "file", pf), pf + ".file");
                if (lr.from == 0 || lr.from >= m.maxSeq) {
                    bad(pf + ".from", "must be 1..max_seq - 1");
                }
                if (!safeFileName(lr.file)) {
                    bad(pf + ".file", "is not a plain file name");
                }
                m.longRope = std::move(lr);
            } else if (name == "decode_alt") {
                altStage = text(key(item.value(), "stage", pf), pf + ".stage");
                altFrom = u32(key(item.value(), "from", pf), pf + ".from");
                if (altStage == "decode" || altStage == "prefill") {
                    bad(pf + ".stage", "must be a kernel of its own");
                }
                if (altFrom == 0 || altFrom >= m.maxSeq) {
                    bad(pf + ".from", "must be 1..max_seq - 1");
                }
            } else if (name == "prefill_kv_only") {
                if (!item.value().is_boolean()) {
                    bad(pf, "must be a boolean");
                }
                m.prefillKvOnly = item.value().get<bool>();
            } else if (name == "logit_softcap") {
                if (!item.value().is_number()) {
                    bad(pf, "must be a positive number");
                }
                const double cap = item.value().get<double>();
                if (!(cap > 0) || cap > 1e6) {
                    bad(pf, "must be a positive number");
                }
                m.logitSoftcap = static_cast<float>(cap);
            } else if (name == "kv_ring") {
                for (const auto& ring : object(item.value(), pf).items()) {
                    const std::string rf = pf + "." + ring.key();
                    const bool flatState =
                        std::any_of(m.table.perLayer.begin(), m.table.perLayer.end(), [&](const auto& c) {
                            return c.name == ring.key() && c.kind == PerLayerKind::State && !c.paged;
                        });
                    if (!flatState) {
                        bad(rf, ring.key() + " is not a state column that is not paged");
                    }
                    KvRing r;
                    r.length = u64(key(ring.value(), "length", rf), rf + ".length");
                    r.window = u64(key(ring.value(), "window", rf), rf + ".window");
                    if (r.window == 0 || r.window > r.length) {
                        bad(rf, "window must be 1..length");
                    }
                    m.table.kvRing[ring.key()] = r;
                }
            } else {
                bad(pf,
                    "is not supported (a plain llm pipeline, prefill_kv_only, logit_softcap, kv_ring, decode_alt, "
                    "long_rope and prefill_full are)");
            }
        }
    }
}

}  // namespace intel_npu::megakernel::manifest_detail
