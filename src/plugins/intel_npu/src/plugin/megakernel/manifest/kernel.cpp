// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "megakernel/manifest/parse.hpp"

namespace intel_npu::megakernel {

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

}  // namespace intel_npu::megakernel

namespace intel_npu::megakernel::manifest_detail {

namespace {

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
            if (m.table.kindTables()) {
                // one table per kind: this parameter is the table of the kind that names it, with room for its layers
                std::size_t kind = m.table.layerKinds.size();
                for (std::size_t i = 0; i < m.table.layerKinds.size(); ++i) {
                    if (m.table.layerKinds[i].table == d.name) {
                        kind = i;
                    }
                }
                if (kind == m.table.layerKinds.size()) {
                    bad(pf, "is not the table of any layer kind");
                }
                const auto count = std::count(m.table.layers.begin(), m.table.layers.end(), kind);
                const std::uint64_t rowBytes = std::uint64_t(m.table.rowWords(kind)) * 4;
                if (d.bytes % rowBytes != 0 || d.bytes < std::uint64_t(count) * rowBytes) {
                    bad(pf + ".bytes",
                        "is not a whole number of rows of the kind, or has no room for its " + std::to_string(count) +
                            " layers");
                }
            } else if (d.bytes != std::uint64_t(m.table.layers.size()) * m.table.rowWords() * 4) {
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
    const std::size_t wantTables = m.table.kindTables() ? m.table.layerKinds.size() : 1;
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

void parseKernels(Context& ctx) {
    const value& root = ctx.root;
    Manifest& m = ctx.m;
    const auto& columnNames = ctx.columnNames;
    const auto& unusedStages = ctx.unusedStages;
    const auto& altStage = ctx.altStage;
    const auto& altFrom = ctx.altFrom;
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
                if (p.role == ParamRole::Io &&
                    p.bind != "embeds") {  // the embeds buffer of decode is one row of prefill's
                    const auto* same = other->ioBind(p.bind);
                    if (same != nullptr && same->bytes != p.bytes) {
                        bad("kernels." + k->name + "." + p.name, "io size differs between kernels");
                    }
                }
            }
        }
    }
}

}  // namespace intel_npu::megakernel::manifest_detail
