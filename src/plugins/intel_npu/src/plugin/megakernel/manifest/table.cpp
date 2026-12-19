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

void parseTable(Context& ctx) {
    const value& root = ctx.root;
    Manifest& m = ctx.m;
    // the layer table, its kinds and layers
    const auto& table = key(root, "table", "table");
    m.table.headerWords = u32(key(table, "header_words", "table"), "table.header_words");
    const auto rows = u32(key(table, "rows", "table"), "table.rows");
    if (m.table.headerWords == 0 || m.table.headerWords > 64) {
        bad("table.header_words", "must be 1..64");
    }
    auto& columnNames = ctx.columnNames;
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
        m.table.perLayer.push_back(std::move(d));
    }
    if (m.table.perLayer.empty()) {
        bad("table.columns", "must not be empty");
    }
    for (const auto& c : m.table.perLayer) {  // a name is one column of every kind, or one column per kind, never both
        for (const auto& o : m.table.perLayer) {
            if (&o != &c && o.name == c.name && (c.scope.empty() || o.scope.empty())) {
                bad("table.columns." + c.name, "a column of every kind and a column of one kind share the name");
            }
        }
    }
    const PerLayerDesc* firstPaged = nullptr;  // one KvPool serves every paged column, so their pages must be alike
    for (const auto& c : m.table.perLayer) {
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
            if (d.header.size() != m.table.headerWords) {
                bad(kf + ".header", "must have table.header_words (" + std::to_string(m.table.headerWords) + ") words");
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
        if (!kindIndex.emplace(d.name, m.table.layerKinds.size()).second) {
            bad(kf, "duplicate kind");
        }
        if (d.header.empty() && !kindIds.insert(d.id).second) {  // kinds with a header may share an id
            bad(kf + ".id", "duplicate kind id");
        }
        std::set<std::size_t> seen;
        for (const auto& c : array(key(k, "columns", kf), kf + ".columns")) {
            const auto name = text(c, kf + ".columns");
            std::size_t found = m.table.perLayer.size();  // the column of this kind, else the one every kind shares
            for (std::size_t i = 0; i < m.table.perLayer.size(); ++i) {
                if (m.table.perLayer[i].name == name &&
                    (m.table.perLayer[i].scope == d.name || m.table.perLayer[i].scope.empty())) {
                    found = i;
                }
            }
            if (found == m.table.perLayer.size()) {
                bad(kf + ".columns", "unknown column \"" + name + "\"");
            }
            const auto index = found;
            if (!seen.insert(index).second) {
                bad(kf + ".columns", "duplicate column \"" + name + "\"");
            }
            d.perLayer.push_back(index);
            owned.insert(index);
        }
        m.table.layerKinds.push_back(std::move(d));
    }
    if (m.table.layerKinds.empty()) {
        bad("kinds", "must not be empty");
    }
    std::set<std::string> kindTableNames;
    for (const auto& k : m.table.layerKinds) {
        if (k.table.empty() != m.table.layerKinds.front().table.empty()) {
            bad("kinds." + k.name + ".table", "every kind has its own table, or none does");
        }
        if (!k.table.empty() && !kindTableNames.insert(k.table).second) {
            bad("kinds." + k.name + ".table", "two kinds name one table");
        }
        if (!k.table.empty() && !k.header.empty()) {
            bad("kinds." + k.name + ".header", "a kind with a table of its own has no header words to set");
        }
    }
    for (std::size_t c = 0; c < m.table.perLayer.size(); ++c) {
        if (owned.count(c) == 0) {
            bad("table.columns." + m.table.perLayer[c].name, "no layer kind owns it");
        }
    }
    for (const auto& layer : array(key(root, "layers", "layers"), "layers")) {
        const auto name = text(layer, "layers");
        const auto it = kindIndex.find(name);
        if (it == kindIndex.end()) {
            bad("layers", "unknown layer kind \"" + name + "\"");
        }
        m.table.layers.push_back(it->second);
    }
    if (m.table.layers.empty() || m.table.layers.size() != rows) {
        bad("layers", "must have one entry per table row");
    }
}

void parseKvSource(Context& ctx) {
    const value& root = ctx.root;
    Manifest& m = ctx.m;
    // A layer may use the state of an earlier layer of the same columns (a shared KV cache).
    for (std::size_t i = 0; i < m.table.layers.size(); ++i) {
        m.table.kvSource.push_back(i);
    }
    if (root.contains("kv_source")) {
        const auto& source = array(root.at("kv_source"), "kv_source");
        if (source.size() != m.table.layers.size()) {
            bad("kv_source", "must have one entry per layer");
        }
        for (std::size_t i = 0; i < source.size(); ++i) {
            const auto s = u32(source[i], "kv_source");
            if (s > i) {
                bad("kv_source",
                    "layer " + std::to_string(i) + " shares the state of layer " + std::to_string(s) +
                        ", which comes later");
            }
            m.table.kvSource[i] = s;
        }
    }
    for (std::size_t i = 0; i < m.table.layers.size(); ++i) {
        const auto s = m.table.kvSource[i];
        if (s == i) {
            continue;
        }
        for (const auto c : m.table.layerKinds[m.table.layers[i]].perLayer) {
            if (m.table.perLayer[c].kind != PerLayerKind::State) {
                continue;
            }
            const auto& own = m.table.layerKinds[m.table.layers[s]].perLayer;
            const auto twin = std::find_if(own.begin(), own.end(), [&](std::size_t o) {
                return m.table.perLayer[o].kind == PerLayerKind::State &&
                       m.table.perLayer[o].name == m.table.perLayer[c].name &&
                       m.table.perLayer[o].bytes == m.table.perLayer[c].bytes;
            });
            if (twin == own.end()) {
                bad("kv_source",
                    "layer " + std::to_string(i) + " shares the state of layer " + std::to_string(s) +
                        ", which has no state " + m.table.perLayer[c].name + " of the same size");
            }
        }
    }
}

}  // namespace intel_npu::megakernel::manifest_detail
