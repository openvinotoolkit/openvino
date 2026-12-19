// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "megakernel/manifest/manifest.hpp"

#include <algorithm>
#include <nlohmann/json.hpp>
#include <set>

#include "openvino/core/except.hpp"

namespace intel_npu::megakernel {

namespace {

using value = nlohmann::json;

[[noreturn]] void bad(const std::string& field, const std::string& what) {
    OPENVINO_THROW("Megakernel: model.json: ", field, ": ", what);
}

const value& key(const value& v, const char* name, const std::string& field) {
    if (!v.is_object() || !v.contains(name)) {
        bad(field, std::string("missing \"") + name + "\"");
    }
    return v.at(name);
}

const value& array(const value& v, const std::string& field) {
    if (!v.is_array()) {
        bad(field, "must be an array");
    }
    return v;
}

const value& object(const value& v, const std::string& field) {
    if (!v.is_object()) {
        bad(field, "must be an object");
    }
    return v;
}

std::string text(const value& v, const std::string& field) {
    if (!v.is_string()) {
        bad(field, "must be a string");
    }
    return v.get<std::string>();
}

// An exact unsigned integer: a fraction, an exponent, a negative number or an overflow is not one.
std::uint64_t u64(const value& v, const std::string& field) {
    if (!v.is_number_unsigned()) {
        bad(field, "must be an unsigned integer");
    }
    return v.get<std::uint64_t>();
}

std::uint32_t u32(const value& v, const std::string& field) {
    const auto n = u64(v, field);
    if (n > UINT32_MAX) {
        bad(field, "exceeds 32 bits");
    }
    return static_cast<std::uint32_t>(n);
}

bool safeFileName(const std::string& name) {
    return !name.empty() && name != "." && name != ".." && name.find_first_of("/\\:") == std::string::npos;
}

std::uint32_t dtypeBytes(const std::string& dtype) {
    if (dtype == "f16") {
        return 2;
    }
    if (dtype == "f32" || dtype == "u32" || dtype == "i32") {
        return 4;
    }
    return 0;
}

KernelDesc parseKernel(const value& v, const std::string& field, const Manifest& m) {
    KernelDesc k;
    k.name = text(key(v, "name", field), field + ".name");
    k.configBytes = u32(key(v, "config_bytes", field), field + ".config_bytes");
    if (k.configBytes == 0 || k.configBytes % 4 != 0 || k.configBytes > 4096) {
        bad(field + ".config_bytes", "must be a multiple of 4 in 4..4096");
    }

    std::set<std::string> names;
    std::set<std::string> binds;
    std::uint32_t end = 0;
    for (const auto& f : array(key(v, "config", field), field + ".config")) {
        ConfigField c;
        c.name = text(key(f, "name", field + ".config"), field + ".config.name");
        const std::string cf = field + ".config." + c.name;
        c.offset = u32(key(f, "offset", cf), cf + ".offset");
        if (u32(key(f, "bytes", cf), cf + ".bytes") != 4) {
            bad(cf, "only 32-bit config fields are supported");
        }
        if (f.contains("bind")) {
            c.bind = text(f.at("bind"), cf + ".bind");
        }
        if (f.contains("value")) {
            c.hasValue = true;
            c.value = u32(f.at("value"), cf + ".value");
            if (!c.bind.empty()) {
                bad(cf, "a field is bound or a constant, not both");
            }
        }
        if (!names.insert(c.name).second) {
            bad(cf, "duplicate field");
        }
        if (c.offset % 4 != 0 || c.offset < end || c.offset + 4 > k.configBytes) {
            bad(cf, "offset out of order, unaligned or past config_bytes");
        }
        end = c.offset + 4;
        if (!c.bind.empty()) {
            static const std::set<std::string> known{"n_layers", "position", "token", "n_tokens", "want_logits"};
            if (known.count(c.bind) == 0) {
                bad(cf, "unknown bind \"" + c.bind + "\"");
            }
            if (!binds.insert(c.bind).second) {
                bad(cf, "bind \"" + c.bind + "\" used twice");
            }
        }
        k.config.push_back(std::move(c));
    }

    names.clear();
    std::set<std::string> ioBinds;
    std::size_t tables = 0;
    for (const auto& p : array(key(v, "params", field), field + ".params")) {
        ParamDesc d;
        d.name = text(key(p, "name", field + ".params"), field + ".params.name");
        const std::string pf = field + ".params." + d.name;
        const auto role = text(key(p, "role", pf), pf + ".role");
        d.bytes = u64(key(p, "bytes", pf), pf + ".bytes");
        if (p.contains("dtype")) {
            d.dtype = text(p.at("dtype"), pf + ".dtype");
        }
        if (p.contains("external")) {
            bad(pf, "external parameters are not supported");
        }
        if (!names.insert(d.name).second) {
            bad(pf, "duplicate parameter");
        }
        if (d.bytes == 0) {
            bad(pf + ".bytes", "must be nonzero");
        }
        if (role == "table") {
            d.role = ParamRole::Table;
            ++tables;
            if (m.kindTables()) {
                // one table per kind: this parameter is the table of the kind that names it, with room for its layers
                std::size_t kind = m.layerKinds.size();
                for (std::size_t i = 0; i < m.layerKinds.size(); ++i) {
                    if (m.layerKinds[i].table == d.name) {
                        kind = i;
                    }
                }
                if (kind == m.layerKinds.size()) {
                    bad(pf, "is not the table of any layer kind");
                }
                const auto count = std::count(m.layers.begin(), m.layers.end(), kind);
                const std::uint64_t rowBytes = std::uint64_t(m.rowWords(kind)) * 4;
                if (d.bytes % rowBytes != 0 || d.bytes < std::uint64_t(count) * rowBytes) {
                    bad(pf + ".bytes",
                        "is not a whole number of rows of the kind, or has no room for its " + std::to_string(count) +
                            " layers");
                }
            } else if (d.bytes != std::uint64_t(m.layers.size()) * m.rowWords() * 4) {
                bad(pf + ".bytes", "is not rows x row_words x 4");
            }
        } else if (role == "ones") {
            d.role = ParamRole::Ones;
            if (d.bytes % 2 != 0) {
                bad(pf + ".bytes", "must be whole f16 values");
            }
        } else if (role == "global") {
            d.role = ParamRole::Global;
        } else if (role == "scratch") {
            d.role = ParamRole::Scratch;
        } else if (role == "io") {
            d.role = ParamRole::Io;
            d.bind = text(key(p, "bind", pf), pf + ".bind");
            if (!ioBinds.insert(d.bind).second) {
                bad(pf + ".bind", "bind \"" + d.bind + "\" used twice");
            }
            if (d.bind == "logits") {
                if ((d.dtype != "f16" && d.dtype != "f32") ||
                    d.bytes != std::uint64_t(m.logitsRows) * dtypeBytes(d.dtype)) {
                    bad(pf, "logits must be limits.logits_rows (default vocab) x f16 or f32");
                }
            } else if (d.bind == "tokens") {
                if (d.dtype != "u32" || d.bytes % 4 != 0) {
                    bad(pf, "tokens must be u32");
                }
            } else if (d.bind == "embeds") {
                if (d.dtype != "f16" || d.bytes % 2 != 0) {
                    bad(pf, "embeds must be f16");
                }
            } else if (d.bind == "token_out") {
                if (d.dtype != "u32" || d.bytes < 4) {
                    bad(pf, "token_out must be u32");
                }
            } else {
                bad(pf + ".bind", "io bind \"" + d.bind + "\" is not supported");
            }
        } else {
            bad(pf + ".role", "must be table, global, scratch, ones or io (got \"" + role + "\")");
        }
        k.params.push_back(std::move(d));
    }
    const std::size_t wantTables = m.kindTables() ? m.layerKinds.size() : 1;
    if (tables != wantTables) {
        bad(field + ".params", "a whole-model kernel has exactly one layer table (one per kind with kind tables)");
    }
    if (k.configBind("position") == nullptr) {
        bad(field + ".config", "needs a position bind");
    }
    if (k.ioBind("logits") == nullptr) {
        bad(field + ".params", "needs a logits io");
    }
    return k;
}

}  // namespace

const ConfigField* KernelDesc::configBind(const std::string& bind) const {
    for (const auto& f : config) {
        if (f.bind == bind) {
            return &f;
        }
    }
    return nullptr;
}

const ParamDesc* KernelDesc::ioBind(const std::string& bind) const {
    for (const auto& p : params) {
        if (p.role == ParamRole::Io && p.bind == bind) {
            return &p;
        }
    }
    return nullptr;
}

Manifest parseManifest(const std::string& source) {
    value root;
    try {
        root = value::parse(source);
    } catch (const value::exception& e) {
        bad("document", e.what());
    }
    object(root, "document");
    if (text(key(root, "format", "format"), "format") != "npudsl-model") {
        bad("format", "is not npudsl-model");
    }
    if (u32(key(root, "version", "version"), "version") != 1) {
        bad("version", "unsupported (this plugin reads version 1)");
    }

    Manifest m;
    m.name = text(key(root, "name", "name"), "name");

    const auto& target = key(root, "target", "target");
    m.deviceKey = text(key(target, "device_key", "target"), "target.device_key");
    m.tiles = u32(key(target, "tiles", "target"), "target.tiles");
    m.shavesPerTile = u32(key(target, "shaves_per_tile", "target"), "target.shaves_per_tile");
    m.workers = u32(key(target, "workers", "target"), "target.workers");
    if (target.contains("cmx_budget_bytes")) {
        m.cmxBudgetBytes = u32(target.at("cmx_budget_bytes"), "target.cmx_budget_bytes");
    }
    // Required: a package without it would hand the compiler every barrier and the kernels' own barrier writes would be
    // dropped (DEVICE_LOST), so a package exported before the field existed is refused here instead of on the device.
    m.firstKernelBarrier = u32(key(target, "first_kernel_barrier", "target"), "target.first_kernel_barrier");
    if (m.firstKernelBarrier > 64) {
        bad("target.first_kernel_barrier", "must be at most 64");
    }
    if (m.tiles == 0 || m.shavesPerTile == 0 || m.tiles > 64 || m.shavesPerTile > 64 ||
        m.workers != m.tiles * m.shavesPerTile) {
        bad("target", "tiles/shaves_per_tile must be 1..64 and workers = tiles x shaves_per_tile");
    }
    if (m.cmxBudgetBytes == 0) {
        bad("target.cmx_budget_bytes", "is not set: the kernels are compiled with the CMX they were planned with");
    }

    const auto& status = key(root, "status", "status");
    m.statusSlotBytes = u32(key(status, "slot_bytes", "status"), "status.slot_bytes");
    m.statusProfileBytes = u32(key(status, "profile_bytes", "status"), "status.profile_bytes");
    if (status.contains("trace_bytes")) {
        m.statusTraceBytes = u32(status.at("trace_bytes"), "status.trace_bytes");
    }
    m.statusOk = u32(key(status, "ok", "status"), "status.ok");
    if (status.contains("cmx_error")) {
        m.statusCmx = u32(status.at("cmx_error"), "status.cmx_error");
    }
    if (m.statusSlotBytes < 16 || m.statusSlotBytes % 4 != 0 || m.statusProfileBytes % 4 != 0 ||
        m.statusTraceBytes % 4 != 0 || m.statusProfileBytes > (64u << 20) || m.statusTraceBytes > (64u << 20)) {
        bad("status",
            "slot_bytes must be >= 16, slot/profile/trace bytes multiples of 4, profile/trace at most 64 MiB");
    }

    const auto& limits = key(root, "limits", "limits");
    m.vocab = u32(key(limits, "vocab", "limits"), "limits.vocab");
    m.maxSeq = u32(key(limits, "max_seq", "limits"), "limits.max_seq");
    m.maxTokens = u32(key(limits, "max_tokens", "limits"), "limits.max_tokens");
    if (m.vocab == 0 || m.maxSeq == 0 || m.maxTokens == 0 || m.vocab > INT32_MAX || m.maxSeq > INT32_MAX) {
        bad("limits", "vocab, max_seq and max_tokens must be 1..2^31-1");
    }
    m.logitsRows = limits.contains("logits_rows") ? u32(limits.at("logits_rows"), "limits.logits_rows") : m.vocab;
    if (m.logitsRows == 0 || m.logitsRows > m.vocab) {
        bad("limits.logits_rows", "must be 1..vocab");
    }

    // the layer table, its kinds and layers
    const auto& table = key(root, "table", "table");
    m.headerWords = u32(key(table, "header_words", "table"), "table.header_words");
    const auto rows = u32(key(table, "rows", "table"), "table.rows");
    if (m.headerWords == 0 || m.headerWords > 64) {
        bad("table.header_words", "must be 1..64");
    }
    std::set<std::string> columnNames;
    std::set<std::pair<std::string, std::string>> columnKeys;  // (scope, name)
    for (const auto& c : array(key(table, "columns", "table"), "table.columns")) {
        PerLayerDesc d;
        d.name = text(key(c, "name", "table.columns"), "table.columns.name");
        const std::string cf = "table.columns." + d.name;
        if (c.contains("kind")) {
            d.scope = text(c.at("kind"), cf + ".kind");
        }
        if (c.contains("positions")) {
            bad(cf, "a positional state is not supported");
        }
        const auto kind = text(key(c, "role", cf), cf + ".role");
        d.bytes = u64(key(c, "bytes", cf), cf + ".bytes");
        if (kind == "weight") {
            d.kind = PerLayerKind::Weight;
        } else if (kind == "state") {
            d.kind = PerLayerKind::State;
        } else {
            bad(cf + ".role", "must be weight or state");
        }
        if (d.bytes == 0) {
            bad(cf + ".bytes", "must be nonzero");
        }
        if (c.contains("pages")) {
            const std::string pf = cf + ".pages";
            if (d.kind != PerLayerKind::State) {
                bad(pf, "only a state column has pages");
            }
            const auto& p = c.at("pages");
            d.paged = true;
            d.pages.page = u32(key(p, "page", pf), pf + ".page");
            d.pages.maxPages = u32(key(p, "max_pages", pf), pf + ".max_pages");
            d.pages.kBytes = u64(key(p, "k_bytes", pf), pf + ".k_bytes");
            d.pages.vBytes = u64(key(p, "v_bytes", pf), pf + ".v_bytes");
            if (d.pages.page == 0 || d.pages.maxPages == 0 || d.pages.kBytes == 0 || d.pages.vBytes == 0) {
                bad(pf, "every field must be nonzero");
            }
            if (d.bytes != std::uint64_t(d.pages.maxPages) * 8) {
                bad(pf, "the directory is max_pages x 8 bytes");
            }
        }
        if (!columnKeys.insert({d.scope, d.name}).second) {
            bad(cf, "duplicate column");
        }
        columnNames.insert(d.name);
        m.perLayer.push_back(std::move(d));
    }
    if (m.perLayer.empty()) {
        bad("table.columns", "must not be empty");
    }
    for (const auto& c : m.perLayer) {  // a name is one column of every kind, or one column per kind, never both
        for (const auto& o : m.perLayer) {
            if (&o != &c && o.name == c.name && (c.scope.empty() || o.scope.empty())) {
                bad("table.columns." + c.name, "a column of every kind and a column of one kind share the name");
            }
        }
    }
    const PerLayerDesc* firstPaged = nullptr;  // one KvPool serves every paged column, so their pages must be alike
    for (const auto& c : m.perLayer) {
        if (!c.paged) {
            continue;
        }
        if (!firstPaged) {
            firstPaged = &c;
        } else if (c.pages.page != firstPaged->pages.page || c.pages.maxPages != firstPaged->pages.maxPages ||
                   c.pages.kBytes != firstPaged->pages.kBytes || c.pages.vBytes != firstPaged->pages.vBytes) {
            bad("table.columns." + c.name, "paged columns must have the same pages as " + firstPaged->name);
        }
    }

    std::map<std::string, std::size_t> kindIndex;
    std::set<std::uint32_t> kindIds;
    std::set<std::size_t> owned;
    for (const auto& k : array(key(root, "kinds", "kinds"), "kinds")) {
        LayerKindDesc d;
        d.name = text(key(k, "name", "kinds"), "kinds.name");
        const std::string kf = "kinds." + d.name;
        d.id = u32(key(k, "id", kf), kf + ".id");
        if (k.contains("header")) {
            for (const auto& w : array(k.at("header"), kf + ".header")) {
                d.header.push_back(u32(w, kf + ".header"));
            }
            if (d.header.size() != m.headerWords) {
                bad(kf + ".header", "must have table.header_words (" + std::to_string(m.headerWords) + ") words");
            }
        }
        if (k.contains("file_tag")) {
            d.fileTag = text(k.at("file_tag"), kf + ".file_tag");
            if (d.fileTag.empty()) {
                bad(kf + ".file_tag", "must not be empty");
            }
        }
        if (k.contains("table")) {
            d.table = text(k.at("table"), kf + ".table");
            if (d.table.empty()) {
                bad(kf + ".table", "must not be empty");
            }
        }
        if (!kindIndex.emplace(d.name, m.layerKinds.size()).second) {
            bad(kf, "duplicate kind");
        }
        if (d.header.empty() && !kindIds.insert(d.id).second) {  // kinds with a header may share an id
            bad(kf + ".id", "duplicate kind id");
        }
        std::set<std::size_t> seen;
        for (const auto& c : array(key(k, "columns", kf), kf + ".columns")) {
            const auto name = text(c, kf + ".columns");
            std::size_t found = m.perLayer.size();  // the column of this kind, else the one every kind shares
            for (std::size_t i = 0; i < m.perLayer.size(); ++i) {
                if (m.perLayer[i].name == name && (m.perLayer[i].scope == d.name || m.perLayer[i].scope.empty())) {
                    found = i;
                }
            }
            if (found == m.perLayer.size()) {
                bad(kf + ".columns", "unknown column \"" + name + "\"");
            }
            const auto index = found;
            if (!seen.insert(index).second) {
                bad(kf + ".columns", "duplicate column \"" + name + "\"");
            }
            d.perLayer.push_back(index);
            owned.insert(index);
        }
        m.layerKinds.push_back(std::move(d));
    }
    if (m.layerKinds.empty()) {
        bad("kinds", "must not be empty");
    }
    std::set<std::string> kindTableNames;
    for (const auto& k : m.layerKinds) {
        if (k.table.empty() != m.layerKinds.front().table.empty()) {
            bad("kinds." + k.name + ".table", "every kind has its own table, or none does");
        }
        if (!k.table.empty() && !kindTableNames.insert(k.table).second) {
            bad("kinds." + k.name + ".table", "two kinds name one table");
        }
        if (!k.table.empty() && !k.header.empty()) {
            bad("kinds." + k.name + ".header", "a kind with a table of its own has no header words to set");
        }
    }
    for (std::size_t c = 0; c < m.perLayer.size(); ++c) {
        if (owned.count(c) == 0) {
            bad("table.columns." + m.perLayer[c].name, "no layer kind owns it");
        }
    }
    for (const auto& layer : array(key(root, "layers", "layers"), "layers")) {
        const auto name = text(layer, "layers");
        const auto it = kindIndex.find(name);
        if (it == kindIndex.end()) {
            bad("layers", "unknown layer kind \"" + name + "\"");
        }
        m.layers.push_back(it->second);
    }
    if (m.layers.empty() || m.layers.size() != rows) {
        bad("layers", "must have one entry per table row");
    }

    // A layer may use the state of an earlier layer of the same columns (a shared KV cache).
    for (std::size_t i = 0; i < m.layers.size(); ++i) {
        m.kvSource.push_back(i);
    }
    if (root.contains("kv_source")) {
        const auto& source = array(root.at("kv_source"), "kv_source");
        if (source.size() != m.layers.size()) {
            bad("kv_source", "must have one entry per layer");
        }
        for (std::size_t i = 0; i < source.size(); ++i) {
            const auto s = u32(source[i], "kv_source");
            if (s > i) {
                bad("kv_source",
                    "layer " + std::to_string(i) + " shares the state of layer " + std::to_string(s) +
                        ", which comes later");
            }
            m.kvSource[i] = s;
        }
    }
    for (std::size_t i = 0; i < m.layers.size(); ++i) {
        const auto s = m.kvSource[i];
        if (s == i) {
            continue;
        }
        for (const auto c : m.layerKinds[m.layers[i]].perLayer) {
            if (m.perLayer[c].kind != PerLayerKind::State) {
                continue;
            }
            const auto& own = m.layerKinds[m.layers[s]].perLayer;
            const auto twin = std::find_if(own.begin(), own.end(), [&](std::size_t o) {
                return m.perLayer[o].kind == PerLayerKind::State && m.perLayer[o].name == m.perLayer[c].name &&
                       m.perLayer[o].bytes == m.perLayer[c].bytes;
            });
            if (twin == own.end()) {
                bad("kv_source",
                    "layer " + std::to_string(i) + " shares the state of layer " + std::to_string(s) +
                        ", which has no state " + m.perLayer[c].name + " of the same size");
            }
        }
    }

    std::set<std::string> unusedStages;  // kernels of pipeline.prefill_full: in the package, not run by the plugin
    std::string altStage;                // pipeline.decode_alt
    std::uint32_t altFrom = 0;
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
                    const bool flatState = std::any_of(m.perLayer.begin(), m.perLayer.end(), [&](const auto& c) {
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
                    m.kvRing[ring.key()] = r;
                }
            } else {
                bad(pf,
                    "is not supported (a plain llm pipeline, prefill_kv_only, logit_softcap, kv_ring, decode_alt, "
                    "long_rope and prefill_full are)");
            }
        }
    }

    const auto& kernels = key(root, "kernels", "kernels");
    for (const auto& item : object(kernels, "kernels").items()) {
        if (item.key() != "decode" && item.key() != "prefill" && item.key() != altStage &&
            unusedStages.count(item.key()) == 0) {
            bad("kernels." + item.key(), "only decode, prefill and the decode_alt kernels are supported");
        }
    }
    m.decode = parseKernel(key(kernels, "decode", "kernels"), "kernels.decode", m);
    m.prefill = parseKernel(key(kernels, "prefill", "kernels"), "kernels.prefill", m);
    if (!altStage.empty()) {
        Manifest::DecodeAlt alt;
        alt.kernel = parseKernel(key(kernels, altStage.c_str(), "kernels"), "kernels." + altStage, m);
        alt.from = altFrom;
        if (alt.kernel.configBind("token") == nullptr || alt.kernel.configBind("position") == nullptr ||
            alt.kernel.ioBind("logits") == nullptr) {
            bad("kernels." + altStage, "the decode_alt kernel needs token and position binds and a logits io");
        }
        if (alt.kernel.name == m.decode.name || alt.kernel.name == m.prefill.name) {
            bad("kernels." + altStage, "decode_alt must be a kernel of its own");
        }
        m.decodeAlt = std::move(alt);
    }
    const auto* decodeEmbeds = m.decode.ioBind("embeds");
    const auto* prefillEmbeds = m.prefill.ioBind("embeds");
    if ((decodeEmbeds != nullptr) != (prefillEmbeds != nullptr)) {
        bad("kernels", "the decode and the prefill kernel must both take embeddings, or both take token ids");
    }
    if (decodeEmbeds != nullptr) {
        if (m.decode.ioBind("tokens") != nullptr || m.prefill.ioBind("tokens") != nullptr ||
            m.decode.configBind("token") != nullptr) {
            bad("kernels", "a kernel takes embeddings or token ids, not both");
        }
        // the decode buffer is one row; the prefill buffer is the most rows one launch takes
        if (decodeEmbeds->bytes > (1u << 20) || prefillEmbeds->bytes % decodeEmbeds->bytes != 0) {
            bad("kernels.prefill.params", "the embeds buffer must be a whole number of rows of the decode kernel's");
        }
        m.embedWidth = static_cast<std::uint32_t>(decodeEmbeds->bytes / 2);
    } else {
        if (m.decode.configBind("token") == nullptr) {
            bad("kernels.decode.config", "needs a token bind");
        }
        if (m.prefill.ioBind("tokens") == nullptr) {
            bad("kernels.prefill.params", "needs a tokens io");
        }
    }
    if (m.prefill.configBind("n_tokens") == nullptr) {
        bad("kernels.prefill.config", "needs an n_tokens bind");
    }
    if (m.decode.name == m.prefill.name) {
        bad("kernels", "decode and prefill must be distinct kernels");
    }

    if (m.decodeAlt && m.embedWidth != 0) {
        bad("pipeline.decode_alt", "is not supported with embeddings");
    }
    if (m.longRope && m.embedWidth != 0) {
        bad("pipeline.long_rope", "is not supported with embeddings (the session replays the token ids)");
    }

    // One buffer per name across the kernels: a name keeps one role and one size.
    const auto allKernels = m.kernels();
    for (const auto* k : allKernels) {
        for (const auto& p : k->params) {
            if (columnNames.count(p.name) != 0) {
                bad("kernels." + k->name + "." + p.name, "collides with a layer-table column name");
            }
            if (p.role == ParamRole::Global) {
                const auto g = m.globals.emplace(p.name, p.bytes);
                if (!g.second && g.first->second != p.bytes) {
                    bad("kernels." + k->name + "." + p.name, "global size differs between kernels");
                }
            }
            for (const auto* other : allKernels) {
                if (other == k) {
                    continue;
                }
                const auto twin = std::find_if(other->params.begin(), other->params.end(), [&](const ParamDesc& o) {
                    return o.name == p.name;
                });
                if (twin != other->params.end() && twin->role != p.role) {
                    bad("kernels." + k->name + "." + p.name, "has different roles in the two kernels");
                }
                if (p.role == ParamRole::Io && p.bind != "embeds") {  // the embeds buffer of decode is one row of prefill's
                    const auto* same = other->ioBind(p.bind);
                    if (same != nullptr && same->bytes != p.bytes) {
                        bad("kernels." + k->name + "." + p.name, "io size differs between kernels");
                    }
                }
            }
        }
    }

    for (const auto& g : m.globals) {
        m.weights.push_back({g.first, -1, g.second});
    }
    for (std::size_t i = 0; i < m.layers.size(); ++i) {
        for (const auto c : m.layerKinds[m.layers[i]].perLayer) {
            if (m.perLayer[c].kind == PerLayerKind::Weight) {
                m.weights.push_back({m.perLayer[c].name, static_cast<int>(i), m.perLayer[c].bytes});
            }
        }
    }

    const auto& package = key(root, "package", "package");
    for (const char* unsupported : {"global_files", "generated", "shared_index", "prefix"}) {
        if (package.contains(unsupported)) {
            bad(std::string("package.") + unsupported, "is not supported");
        }
    }
    auto& p = m.package;
    p.index = text(key(package, "index", "package"), "package.index");
    p.globals = text(key(package, "globals", "package"), "package.globals");
    if (package.contains("kinds")) {
        p.kinds = text(package.at("kinds"), "package.kinds");
    }
    p.alignment = u64(key(package, "alignment", "package"), "package.alignment");
    for (const auto& f : array(key(package, "layers", "package"), "package.layers")) {
        p.layers.push_back(text(f, "package.layers"));
    }
    if (p.layers.size() != m.layers.size()) {
        bad("package.layers", "must name one file per layer");
    }
    if (p.alignment == 0 || (p.alignment & (p.alignment - 1)) != 0) {
        bad("package.alignment", "must be a power of two");
    }
    std::set<std::string> files;
    std::vector<std::string> names{p.index, p.globals};
    if (!p.kinds.empty()) {
        names.push_back(p.kinds);
    }
    names.insert(names.end(), p.layers.begin(), p.layers.end());
    for (const auto& f : names) {
        if (!safeFileName(f) || !files.insert(f).second) {
            bad("package", "unsafe or duplicate file name \"" + f + "\"");
        }
    }
    if (m.longRope) {
        const auto& lr = *m.longRope;
        if (files.count(lr.file) != 0) {
            bad("pipeline.long_rope.file", "is a file of the package's own");
        }
        if (m.globals.count(lr.table) == 0) {
            bad("pipeline.long_rope.table", "is not a global of the kernels");
        }
        for (const auto* k : m.kernels()) {
            const auto slot = std::find_if(k->params.begin(), k->params.end(), [&](const ParamDesc& d) {
                return d.name == lr.table;
            });
            if (slot == k->params.end() || slot->role != ParamRole::Global) {
                bad("pipeline.long_rope.table", "kernel " + k->name + " has no global " + lr.table);
            }
        }
    }
    return m;
}

}  // namespace intel_npu::megakernel
