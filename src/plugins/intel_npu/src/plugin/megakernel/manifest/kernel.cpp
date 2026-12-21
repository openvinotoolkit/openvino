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

constexpr const char* kInputPrefix = "input:";

bool isInput(const ParamDesc& p) {
    return p.role == ParamRole::Io && p.bind.rfind(kInputPrefix, 0) == 0;
}

KernelDesc parsePerBufferKernel(const value& v, const std::string& field, const Manifest& m) {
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
            static const std::set<std::string> known{"position", "token", "n_tokens", "want_logits"};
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
            const auto table = m.tables.find(d.name);
            if (table == m.tables.end()) {
                bad(pf, "is no table of the manifest");
            }
            if (std::uint64_t(table->second.words) * 4 > d.bytes) {
                bad(pf + ".bytes", "is smaller than the table's words");
            }
        } else if (role == "const") {
            d.role = ParamRole::Const;
            const auto fill = u32(key(p, "fill_u16", pf), pf + ".fill_u16");
            if (fill > 0xFFFF || d.bytes % 2 != 0) {
                bad(pf, "a const is 16-bit values: fill_u16 at most 0xFFFF, an even number of bytes");
            }
            d.fill = static_cast<std::uint16_t>(fill);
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
                if (d.dtype != "f32" || d.bytes != std::uint64_t(m.logitsRows) * dtypeBytes(d.dtype)) {
                    bad(pf,
                        "logits must be limits.logits_rows (default vocab) x f32: the kernel writes the final logits");
                }
            } else if (d.bind == "tokens" || d.bind == "embeds") {
                bad(pf + ".bind",
                    "io bind \"" + d.bind +
                        "\" is gone: a model input is \"input:<port>\" (\"input:input_ids\", "
                        "\"input:inputs_embeds\")");
            } else if (d.bind == "token_out") {
                if (d.dtype != "u32" || d.bytes < 4) {
                    bad(pf, "token_out must be u32");
                }
            } else if (d.bind.rfind(kInputPrefix, 0) == 0) {
                if (d.bind.size() == std::string(kInputPrefix).size()) {
                    bad(pf + ".bind", "names no model port after \"input:\"");
                }
                if (dtypeBytes(d.dtype) == 0 || d.bytes % dtypeBytes(d.dtype) != 0) {
                    bad(pf, "an input row is f16, f32, i32 or u32 values: dtype and a whole number of elements");
                }
                if (d.bind == kIdsBind && d.dtype != "u32") {
                    bad(pf, "input_ids must be u32");
                }
            } else {
                bad(pf + ".bind", "io bind \"" + d.bind + "\" is not supported");
            }
        } else {
            bad(pf + ".role", "must be table, global, scratch, const or io (got \"" + role + "\")");
        }
        k.params.push_back(std::move(d));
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

void parsePerBufferKernels(Context& ctx) {
    const value& root = ctx.root;
    Manifest& m = ctx.m;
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
    m.decode = parsePerBufferKernel(key(kernels, "decode", "kernels"), "kernels.decode", m);
    m.prefill = parsePerBufferKernel(key(kernels, "prefill", "kernels"), "kernels.prefill", m);
    if (!altStage.empty()) {
        Manifest::DecodeAlt alt;
        alt.kernel = parsePerBufferKernel(key(kernels, altStage.c_str(), "kernels"), "kernels." + altStage, m);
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
    // The token ids reach the prefill kernel as the io input:input_ids (the most ids one launch takes) and the decode
    // kernel as its token config word.
    const auto* prefillIds = m.prefill.ioBind(kIdsBind);
    m.hasIds = prefillIds != nullptr;
    if (m.decode.ioBind(kIdsBind) != nullptr) {
        bad("kernels.decode.params", "input_ids reaches the decode kernel as its token config word, not as a buffer");
    }
    if (m.hasIds && m.decode.configBind("token") == nullptr) {
        bad("kernels.decode.config", "needs a token bind");
    }
    if (!m.hasIds && m.decode.configBind("token") != nullptr) {
        bad("kernels.decode.config", "has a token bind, but the prefill kernel takes no input_ids");
    }
    if (m.prefill.configBind("n_tokens") == nullptr) {
        bad("kernels.prefill.config", "needs an n_tokens bind");
    }
    if (m.hasIds && prefillIds->bytes / 4 < m.maxSeq) {
        bad("kernels.prefill.params",
            "the prefill kernel takes " + std::to_string(prefillIds->bytes / 4) +
                " tokens, fewer than limits.max_seq (" + std::to_string(m.maxSeq) + "): a request is one launch");
    }
    if (m.decode.name == m.prefill.name) {
        bad("kernels", "decode and prefill must be distinct kernels");
    }

    // The other model inputs the kernels take per token: the decode kernel's buffer is one row, the prefill kernel's
    // the most rows one launch takes.
    for (const auto& p : m.decode.params) {
        if (!isInput(p)) {
            continue;
        }
        const auto* wide = m.prefill.ioBind(p.bind);
        if (wide == nullptr) {
            bad("kernels.prefill.params", "needs the io " + p.bind + " of the decode kernel");
        }
        if (wide->dtype != p.dtype || wide->bytes % p.bytes != 0) {
            bad("kernels.prefill.params." + wide->name,
                "must be the dtype of the decode kernel's and a whole number of its rows");
        }
        if (wide->bytes / p.bytes < m.maxSeq) {
            bad("kernels.prefill.params." + wide->name,
                "takes " + std::to_string(wide->bytes / p.bytes) + " rows, fewer than limits.max_seq (" +
                    std::to_string(m.maxSeq) + "): a request is one launch");
        }
        m.inputs.push_back({p.bind.substr(std::string(kInputPrefix).size()),
                            p.bind,
                            p.dtype,
                            static_cast<std::uint32_t>(p.bytes / dtypeBytes(p.dtype)),
                            static_cast<std::uint32_t>(p.bytes)});
    }
    for (const auto& p : m.prefill.params) {
        if (isInput(p) && p.bind != kIdsBind && m.decode.ioBind(p.bind) == nullptr) {
            bad("kernels.decode.params", "needs the io " + p.bind + " of the prefill kernel");
        }
    }
    if (!m.hasIds && m.inputs.empty()) {
        bad("kernels.prefill.params", "takes no tokens: needs the io input:input_ids or an input:<port> of the model");
    }
    if (m.decodeAlt) {  // the decode_alt kernel reads the same buffers as decode: one row of each input
        const auto& alt = m.decodeAlt->kernel;
        for (const auto& in : m.inputs) {
            const auto* same = alt.ioBind(in.bind);
            if (same == nullptr || same->dtype != in.dtype || same->bytes != in.rowBytes) {
                bad("kernels." + altStage, "needs the io " + in.bind + " of the decode kernel, with the same row");
            }
        }
        for (const auto& p : alt.params) {
            if (isInput(p) && m.decode.ioBind(p.bind) == nullptr) {
                bad("kernels." + altStage, "takes the model input " + p.bind + ", which the decode kernel does not");
            }
        }
    }
    if (!m.inputs.empty() && m.longRope) {
        bad("pipeline.long_rope",
            "is not supported with model inputs beside input_ids (the session replays the token ids)");
    }
    if (!m.hasIds && m.longRope) {
        bad("pipeline.long_rope", "needs input_ids (the session replays the token ids)");
    }

    // One buffer per name across the kernels: a name keeps one role and one size.
    std::set<std::string> tablesTaken;
    const auto allKernels = m.kernels();
    for (const auto* k : allKernels) {
        for (const auto& p : k->params) {
            if (p.role == ParamRole::Table) {
                tablesTaken.insert(p.name);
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
                if (p.role == ParamRole::Io && !isInput(p)) {  // the input buffers of decode are one row of prefill's
                    const auto* same = other->ioBind(p.bind);
                    if (same != nullptr && same->bytes != p.bytes) {
                        bad("kernels." + k->name + "." + p.name, "io size differs between kernels");
                    }
                }
            }
        }
    }
    for (const auto& t : m.tables) {
        if (tablesTaken.count(t.first) == 0) {
            bad("tables." + t.first, "no kernel takes it");
        }
    }
}

namespace {

constexpr std::size_t kMaxArgsWords = 4096;

std::uint64_t layoutWord(const value& v, const std::string& field) {
    const auto hex = text(v, field);
    if (hex.size() != 16 || hex.find_first_not_of("0123456789abcdef") != std::string::npos) {
        bad(field, "must be 16 lowercase hex digits (the kernel's layout signature)");
    }
    return std::stoull(hex, nullptr, 16);
}

// A version-3 kernel: its Args entries, checked against the arenas and the resources (manifest.hpp ArgEntry).
KernelDesc parseArenaKernel(const value& v, const std::string& field, Manifest& m) {
    const auto& a = *m.arenas;
    KernelDesc k;
    k.name = text(key(v, "name", field), field + ".name");
    for (const char* old : {"config", "config_bytes", "params"}) {
        if (v.contains(old)) {
            bad(field + "." + old, "belongs to version 2 (version 3 gives the args)");
        }
    }
    k.layout = layoutWord(key(v, "layout", field), field + ".layout");
    k.scratchBytes = u64(key(v, "scratch_bytes", field), field + ".scratch_bytes");
    if (k.scratchBytes > a.scratchBytes) {
        bad(field + ".scratch_bytes", "passes arenas.scratch.bytes");
    }
    std::map<std::uint64_t, std::string> stepAt;
    for (const auto& f : a.step) {
        stepAt[f.second] = f.first;
    }
    std::map<std::uint64_t, std::string> regionAt;
    for (const auto& r : a.io) {
        regionAt[r.second.offset] = r.first;
    }
    std::map<std::uint64_t, std::string> slotOf;
    for (const auto& s : a.inputs) {
        slotOf[s.slot] = s.port;
    }
    for (const auto& s : a.pointers) {
        slotOf[s.slot] = "pointer:" + s.global;
    }
    const auto& args = array(key(v, "args", field), field + ".args");
    if (args.size() + 1 > kMaxArgsWords) {
        bad(field + ".args", "has more than 4095 entries");
    }
    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string bf = field + ".args[" + std::to_string(i) + "]";
        const auto& e = object(args[i], bf);
        const auto tag = text(key(e, "tag", bf), bf + ".tag");
        ArgEntry b;
        const auto offset = [&]() {
            const auto o = u64(key(e, "offset", bf), bf + ".offset");
            if (o % 8 != 0) {
                bad(bf + ".offset", "must be 8-byte aligned");
            }
            return o;
        };
        if (tag == "abs") {
            const int named = int(e.contains("table")) + int(e.contains("global")) + int(e.contains("resource"));
            if (named != 1) {
                bad(bf, "an abs entry names one table, global or resource");
            }
            if (e.contains("table")) {
                b.table = text(e.at("table"), bf + ".table");
                if (m.tables.count(b.table) == 0) {
                    bad(bf, "is no table of the manifest");
                }
            } else if (e.contains("global")) {
                b.global = text(e.at("global"), bf + ".global");
                const auto bytes = u64(key(e, "bytes", bf), bf + ".bytes");
                const auto g = m.globals.emplace(b.global, bytes);
                if (bytes == 0 || (!g.second && g.first->second != bytes)) {
                    bad(bf, "the global " + b.global + " has no size or two");
                }
                if (m.longRope && m.longRope->table == b.global) {
                    bad(bf, "the global of pipeline.long_rope is bound through a slot of the region pointers");
                }
            } else {
                b.resource = static_cast<std::size_t>(u64(e.at("resource"), bf + ".resource"));
                if (b.resource >= m.resources.size() || m.resources[b.resource].type != ResourceType::Const) {
                    bad(bf, "is no const resource");
                }
            }
        } else if (tag == "scratch") {
            b.tag = ArgTag::Scratch;
            b.offset = offset();
            if (b.offset >= std::max<std::uint64_t>(k.scratchBytes, 1)) {
                bad(bf, "is past the kernel's scratch_bytes");
            }
        } else if (tag == "state") {
            b.tag = ArgTag::State;
            b.offset = offset();
            if (b.offset >= a.stateBytes) {
                bad(bf, "is past arenas.state.bytes");
            }
        } else if (tag == "io") {
            b.tag = ArgTag::Io;
            b.offset = offset();
            const auto r = regionAt.find(b.offset);
            if (r == regionAt.end() || r->second == "inputs" || r->second == "pointers" || r->second == "step") {
                bad(bf, "is the start of no logits, token_out or status region");
            }
        } else if (tag == "io_u32") {
            b.tag = ArgTag::IoU32;
            b.offset = u64(key(e, "offset", bf), bf + ".offset");
            if (stepAt.count(b.offset) == 0) {
                bad(bf, "is no field of the region step");
            }
        } else if (tag == "io_ptr" || tag == "input_u32") {
            b.tag = tag == "io_ptr" ? ArgTag::IoPtr : ArgTag::InputU32;
            b.offset = offset();
            const auto s = slotOf.find(b.offset);
            if (s == slotOf.end() || (b.tag == ArgTag::InputU32 && s->second != kIdsPort)) {
                bad(bf,
                    tag == "io_ptr" ? "is no slot of the regions inputs or pointers" : "is not the slot of input_ids");
            }
        } else if (tag == "const") {
            b.tag = ArgTag::Const;
            b.value = u32(key(e, "value", bf), bf + ".value");
            if (b.value >= (1u << 29)) {
                bad(bf + ".value", "a const field is at most 2^29 - 1 (the word's 3 tag bits)");
            }
        } else {
            bad(bf + ".tag", "unknown tag \"" + tag + "\"");
        }
        k.args.push_back(std::move(b));
    }
    const auto count = [&](ArgTag tag, std::uint64_t offset) {
        return std::count_if(k.args.begin(), k.args.end(), [&](const ArgEntry& b) {
            return b.tag == tag && b.offset == offset;
        });
    };
    const auto position = a.step.find("position");
    if (position == a.step.end() || count(ArgTag::IoU32, position->second) != 1) {
        bad(field + ".args", "needs the step's position once");
    }
    if (count(ArgTag::Io, a.io.at("logits").offset) == 0) {
        bad(field + ".args", "needs the logits io");
    }
    if (count(ArgTag::Io, a.io.at("status").offset) != 1) {
        bad(field + ".args", "needs the status io once");
    }
    if (k.args.empty()) {
        bad(field + ".args", "is empty");
    }
    return k;
}

}  // namespace

void parseArenaKernels(Context& ctx) {
    Manifest& m = ctx.m;
    const auto& kernels = object(key(ctx.root, "kernels", "kernels"), "kernels");
    for (const auto& item : kernels.items()) {
        if (item.key() != "decode" && item.key() != "prefill" && item.key() != ctx.altStage &&
            ctx.unusedStages.count(item.key()) == 0) {
            bad("kernels." + item.key(), "only decode, prefill and the decode_alt kernels are supported");
        }
    }
    m.decode = parseArenaKernel(key(kernels, "decode", "kernels"), "kernels.decode", m);
    m.prefill = parseArenaKernel(key(kernels, "prefill", "kernels"), "kernels.prefill", m);
    if (!ctx.altStage.empty()) {
        Manifest::DecodeAlt alt;
        alt.kernel = parseArenaKernel(key(kernels, ctx.altStage.c_str(), "kernels"), "kernels." + ctx.altStage, m);
        alt.from = ctx.altFrom;
        if (alt.kernel.name == m.decode.name || alt.kernel.name == m.prefill.name) {
            bad("kernels." + ctx.altStage, "decode_alt must be a kernel of its own");
        }
        m.decodeAlt = std::move(alt);
    }
    if (m.decode.name == m.prefill.name) {
        bad("kernels", "decode and prefill must be distinct kernels");
    }
    const auto takes = [](const KernelDesc& k, ArgTag tag, std::uint64_t slot) {
        return std::any_of(k.args.begin(), k.args.end(), [&](const ArgEntry& b) {
            return b.tag == tag && b.offset == slot;
        });
    };
    const auto& a = *m.arenas;
    std::vector<const KernelDesc*> decodes{&m.decode};
    if (m.decodeAlt) {
        decodes.push_back(&m.decodeAlt->kernel);
    }
    // The ids reach a decode kernel as its token field (input_u32), the prefill kernel as a buffer (io_ptr); every
    // other input is a buffer of every kernel.
    for (const auto& in : a.inputs) {
        const bool ids = in.port == kIdsPort;
        for (const auto* k : decodes) {
            if (!takes(*k, ids ? ArgTag::InputU32 : ArgTag::IoPtr, in.slot)) {
                bad("kernels." + k->name, "does not take the model input " + in.port);
            }
        }
        if (!takes(m.prefill, ArgTag::IoPtr, in.slot)) {
            bad("kernels.prefill", "does not take the model input " + in.port);
        }
    }
    const auto nTokens = a.step.find("n_tokens");
    if (nTokens == a.step.end() || !takes(m.prefill, ArgTag::IoU32, nTokens->second)) {
        bad("kernels.prefill.args", "needs the step's n_tokens");
    }
    if (!m.inputs.empty() && m.longRope) {
        bad("pipeline.long_rope",
            "is not supported with model inputs beside input_ids (the session replays the token ids)");
    }
    if (!m.hasIds && m.longRope) {
        bad("pipeline.long_rope", "needs input_ids (the session replays the token ids)");
    }
    if (m.longRope) {
        const auto slot = std::find_if(a.pointers.begin(), a.pointers.end(), [&](const Arenas::PointerSlot& p) {
            return p.global == m.longRope->table;
        });
        if (slot == a.pointers.end()) {
            bad("pipeline.long_rope.table", "has no slot in arenas.io.pointers");
        }
        for (const auto* k : m.kernels()) {
            if (!takes(*k, ArgTag::IoPtr, slot->slot)) {
                bad("pipeline.long_rope.table", "kernel " + k->name + " does not take it");
            }
        }
    }
    std::set<std::string> tablesTaken;
    for (const auto* k : m.kernels()) {
        for (const auto& b : k->args) {
            if (!b.table.empty()) {
                tablesTaken.insert(b.table);
            }
        }
    }
    for (const auto& t : m.tables) {
        if (tablesTaken.count(t.first) == 0) {
            bad("tables." + t.first, "no kernel takes it");
        }
    }
}

}  // namespace intel_npu::megakernel::manifest_detail
