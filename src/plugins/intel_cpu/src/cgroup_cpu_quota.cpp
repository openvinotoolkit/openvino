// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "cgroup_cpu_quota.hpp"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ov::intel_cpu {
namespace {

std::string_view trim_sv(std::string_view sv) {
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n')) {
        sv.remove_prefix(1);
    }
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n')) {
        sv.remove_suffix(1);
    }
    return sv;
}

bool parse_int64_token(std::string_view sv, int64_t& value) {
    sv = trim_sv(sv);
    if (sv.empty()) {
        return false;
    }
    const char* begin = sv.data();
    const char* end = sv.data() + sv.size();
    auto res = std::from_chars(begin, end, value);
    return res.ec == std::errc() && res.ptr == end;
}

bool has_comma_token(std::string_view csv, std::string_view target) {
    while (!csv.empty()) {
        const size_t comma = csv.find(',');
        const std::string_view token = csv.substr(0, comma);
        if (token == target) {
            return true;
        }
        if (comma == std::string_view::npos) {
            break;
        }
        csv.remove_prefix(comma + 1);
    }
    return false;
}

std::string join_cgroup_subpath(std::string_view base, std::string_view rel) {
    std::string result(base);
    if (rel.empty() || rel == "/") {
        return result;
    }
    if (!result.empty() && result.back() == '/' && rel.front() == '/') {
        rel.remove_prefix(1);
    } else if (!result.empty() && result.back() != '/' && rel.front() != '/') {
        result.push_back('/');
    }
    result.append(rel.data(), rel.size());
    return result;
}

std::string decode_mountinfo_path(std::string_view path) {
    std::string decoded;
    decoded.reserve(path.size());
    while (!path.empty()) {
        const auto escape = path.substr(0, 4);
        if (escape == "\\040") {
            decoded += ' ';
        } else if (escape == "\\011") {
            decoded += '\t';
        } else if (escape == "\\012") {
            decoded += '\n';
        } else if (escape == "\\134") {
            decoded += '\\';
        } else {
            decoded += path.front();
            path.remove_prefix(1);
            continue;
        }
        path.remove_prefix(4);
    }
    return decoded;
}

std::vector<std::string> build_cgroup_hierarchy_dirs(const std::string& mount_point,
                                                     std::string_view rel,
                                                     std::string_view root) {
    if (root != "/") {
        if (!rel.starts_with(root) || (rel.size() > root.size() && rel[root.size()] != '/')) {
            return {};
        }
        rel.remove_prefix(root.size());
    }
    std::vector<std::string> dirs{mount_point};
    if (rel.empty() || rel == "/") {
        return dirs;
    }

    std::string current = mount_point;
    while (!rel.empty()) {
        if (rel.front() == '/') {
            rel.remove_prefix(1);
            continue;
        }
        const size_t slash = rel.find('/');
        const std::string_view seg = rel.substr(0, slash);
        if (seg == ".." || seg == ".") {
            return {};
        }
        current = join_cgroup_subpath(current, seg);
        dirs.push_back(current);
        if (slash == std::string_view::npos) {
            break;
        }
        rel.remove_prefix(slash + 1);
    }
    return dirs;
}

int read_cpu_limit(const std::string& dir, bool v2, const CgroupFileReader& read_file) {
    std::string quota_content;
    std::string period_content;
    if (v2) {
        std::string content;
        if (!read_file(join_cgroup_subpath(dir, "cpu.max"), content)) {
            return -1;
        }
        std::istringstream fields(content);
        if (!(fields >> quota_content >> period_content) || quota_content == "max") {
            return -1;
        }
    } else if (!read_file(join_cgroup_subpath(dir, "cpu.cfs_quota_us"), quota_content) ||
               !read_file(join_cgroup_subpath(dir, "cpu.cfs_period_us"), period_content)) {
        return -1;
    }
    int64_t quota_us = 0;
    int64_t period_us = 0;
    if (!parse_int64_token(quota_content, quota_us) || !parse_int64_token(period_content, period_us) || quota_us <= 0 ||
        period_us <= 0) {
        return -1;
    }
    const auto threads = 1 + (quota_us - 1) / period_us;
    return threads > std::numeric_limits<int>::max() ? -1 : static_cast<int>(threads);
}

}  // namespace

int parse_cgroup_cpu_quota_linux(const CgroupFileReader& read_file) {
    if (!read_file) {
        return -1;
    }

    std::string cgroup_content;
    if (!read_file("/proc/self/cgroup", cgroup_content)) {
        return -1;
    }

    std::string v2_relpath;
    std::string v1_relpath;

    std::istringstream cgroup_stream(cgroup_content);
    std::string line;
    while (std::getline(cgroup_stream, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        const size_t c1 = line.find(':');
        if (c1 == std::string::npos) {
            continue;
        }
        const size_t c2 = line.find(':', c1 + 1);
        if (c2 == std::string::npos || c2 + 1 == line.size() || line[c2 + 1] != '/') {
            continue;
        }
        const std::string_view hid(line.data(), c1);
        const std::string_view controllers(line.data() + c1 + 1, c2 - c1 - 1);
        if (hid == "0" && controllers.empty()) {
            v2_relpath = line.substr(c2 + 1);
        } else if (has_comma_token(controllers, "cpu")) {
            v1_relpath = line.substr(c2 + 1);
        }
    }

    const bool has_v1 = !v1_relpath.empty();
    const bool has_v2 = !v2_relpath.empty();
    if (!has_v1 && !has_v2) {
        return -1;
    }
    struct CgroupMount {
        std::string point;
        std::string root;
        bool v2;
        std::string id;
    };
    struct MountInfo {
        std::string parent;
        std::string point;
        std::vector<std::string> children;
    };
    std::vector<CgroupMount> candidates;
    std::unordered_map<std::string, MountInfo> mounts_by_id;
    std::string mountinfo;
    if (read_file("/proc/self/mountinfo", mountinfo) && !trim_sv(mountinfo).empty()) {
        // A bind mount can expose just the leaf while another mount exposes a stricter parent.
        std::istringstream mounts(mountinfo);
        while (std::getline(mounts, line)) {
            const size_t sep = line.find(" - ");
            if (sep == std::string::npos) {
                continue;
            }
            std::istringstream pre(line.substr(0, sep));
            std::string mid, pid, majmin, root, mount_point;
            if (!(pre >> mid >> pid >> majmin >> root >> mount_point)) {
                continue;
            }
            auto point = decode_mountinfo_path(mount_point);
            mounts_by_id[pid].children.push_back(point);
            auto& info = mounts_by_id[mid];
            info.parent = pid;
            info.point = point;
            std::istringstream post(line.substr(sep + 3));
            std::string fstype, source, super_opts;
            if (!(post >> fstype >> source >> super_opts)) {
                continue;
            }
            const bool v2 = has_v2 && fstype == "cgroup2";
            const bool v1 = has_v1 && fstype == "cgroup" && has_comma_token(super_opts, "cpu");
            if (v1 || v2) {
                candidates.push_back({std::move(point), decode_mountinfo_path(root), v2, mid});
            }
        }
    } else {
        if (has_v2) {
            candidates.push_back({"/sys/fs/cgroup", "/", true, {}});
        }
        if (has_v1) {
            candidates.push_back({"/sys/fs/cgroup/cpu,cpuacct", "/", false, {}});
            candidates.push_back({"/sys/fs/cgroup/cpu", "/", false, {}});
        }
    }

    // Walk the mount chain: a sibling mounted over an ancestor directory hides the whole subtree.
    const auto has_visible_ancestors = [&](auto layer) {
        for (size_t depth = 0; layer != mounts_by_id.end() && depth < mounts_by_id.size(); ++depth) {
            const auto& point = layer->second.point;
            layer = mounts_by_id.find(layer->second.parent);
            if (layer == mounts_by_id.end()) {
                return true;
            }
            for (const auto& sibling : layer->second.children) {
                if (point.size() > sibling.size() && point.starts_with(sibling) &&
                    (sibling == "/" || point[sibling.size()] == '/')) {
                    return false;
                }
            }
        }
        return layer == mounts_by_id.end();
    };

    int limit = -1;
    for (const auto& mount : candidates) {
        const auto layer = mounts_by_id.find(mount.id);
        if (!has_visible_ancestors(layer)) {
            continue;
        }
        const auto& path = mount.v2 ? v2_relpath : v1_relpath;
        for (const auto& dir : build_cgroup_hierarchy_dirs(mount.point, path, mount.root)) {
            // Only direct children of this layer can cover its root or a nested cgroup.
            if (layer != mounts_by_id.end()) {
                const auto& children = layer->second.children;
                if (std::find(children.begin(), children.end(), dir) != children.end()) {
                    break;
                }
            }
            const int threads = read_cpu_limit(dir, mount.v2, read_file);
            if (threads > 0 && (limit < 0 || threads < limit)) {
                limit = threads;
            }
        }
    }
    return limit;
}

int get_cgroup_cpu_quota() {
#ifdef __linux__
    return parse_cgroup_cpu_quota_linux([](const std::string& path, std::string& out) {
        std::ifstream file(path);
        if (!file.is_open()) {
            return false;
        }
        std::ostringstream ss;
        ss << file.rdbuf();
        out = ss.str();
        return !file.bad();
    });
#else
    return -1;
#endif
}

}  // namespace ov::intel_cpu
