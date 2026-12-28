// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "device_telemetry.hpp"

#ifdef OV_AUTO_ENABLE_IPF

#    include <algorithm>
#    include <atomic>
#    include <chrono>
#    include <cmath>
#    include <condition_variable>
#    include <cstdint>
#    include <deque>
#    include <memory>
#    include <mutex>
#    include <optional>
#    include <set>
#    include <thread>
#    include <vector>

#    include "ClientApiC.h"
#    include "log_util.hpp"
#    include "nlohmann/json.hpp"
#    include "openvino/util/env_util.hpp"

namespace ov {
namespace auto_plugin {
namespace device_monitor {

inline std::string get_log_tag() {
    return "[IPF]";
}

// The registered event path ends in "OnEpoGearChanged", not "OnGearChanged"; the event's
// own eventPath argument is delivered as the parent node ("...Policy.EPO"), with the real
// event name/value inside the JSON payload instead.
constexpr const char* k_dtt_root_path = "Platform.Features.DTT";
constexpr const char* k_dtt_status_path = "Platform.Features.DTT.Software.Status";
constexpr const char* k_dtt_version_path = "Platform.Features.DTT.Software.Version";
constexpr const char* k_dtt_epo_status_path = "Platform.Features.DTT.Policy.EPO.Status";
constexpr const char* k_dtt_current_gear_path = "Platform.Features.DTT.Policy.EPO.CurrentGear";
constexpr const char* k_dtt_gear_changed_path = "Platform.Features.DTT.Policy.EPO.OnEpoGearChanged";
constexpr const char* k_ipf_aiselector_path = "Platform.Features.AISelector";

// The IPF C wrapper runs the full provider query before it reports the required buffer size, so
// probing the length with a null buffer costs a complete round trip and throws the value away.
// Start with a buffer that already covers every node
// AUTO reads here (the AISelector snapshot is ~136 B, the DTT root node ~1 kB) to fetch the data in
// one round trip, and keep the size-reported retry as the fallback path.
constexpr size_t k_ipf_initial_buffer_size = 4096;
// A retried query re-samples the node, so the payload may come back slightly longer; grow with a
// margin instead of the exact reported size to avoid one more round trip.
constexpr size_t k_ipf_retry_buffer_margin = 256;
// The reported size comes from an external service, so bound it instead of allocating it blindly.
constexpr size_t k_ipf_max_buffer_size = 1024 * 1024;
constexpr int k_ipf_max_query_attempts = 3;

// In-process hosting (disable_provider_isolation) is opt-in via OV_AUTO_IPF_IN_PROCESS_PROVIDERS=1;
// isolated hosting (the default) keeps a provider crash or hang out of the AUTO host process.
// initial_framework_retries is capped at one attempt so the isolated fallback keeps the full framework budget.
constexpr const char k_ipf_provider_config[] =
    R"({"schema_type": "provider_config", "schema_revision": 3, "body": {"disable_provider_isolation": true, )"
    R"("framework_load_options": {"initial_framework_retries": 1}}})";

constexpr const char k_ipf_in_process_env_name[] = "OV_AUTO_IPF_IN_PROCESS_PROVIDERS";

// Isolated hosting is the default; in-process hosting is opt-in via OV_AUTO_IPF_IN_PROCESS_PROVIDERS=1.
static bool in_process_hosting_requested() {
    try {
        return ov::util::getenv_bool(k_ipf_in_process_env_name);
    } catch (const std::exception& e) {
        LOG_WARNING_TAG("TelemetryClient: invalid %s value: %s; assuming isolated hosting",
                        k_ipf_in_process_env_name,
                        e.what());
        return false;
    }
}

// Utilization snapshot sampling interval for the background thread. Device selection is served
// from the cached snapshot, so this only bounds how stale the utilization input may get and how
// often the AISelector provider is queried.
constexpr uint64_t k_ipf_sampling_interval_ms = 100;
// A cached snapshot older than this many sampling intervals counts as telemetry unavailable
// instead of ranking devices on frozen values.
constexpr uint64_t k_snapshot_staleness_intervals = 10;
// Stop polling while selection consumes no snapshot; the next fetch resumes the sampler.
constexpr uint64_t k_sampler_quiescence_ms = 30000;
// Longest a selection waits for a read on cold start or after idle.
constexpr uint64_t k_snapshot_wait_ms = 50;

void gear_changed_callback(const char* path, const char* event, void* context);

namespace {

// Logs lasting parse problems above DEBUG only on transitions.
class ParseHealth {
public:
    void note_failure(const std::string& key, const std::string& message) {
        bool first_failure = false;
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            first_failure = m_failing.insert(key).second;
        }
        if (first_failure) {
            LOG_WARNING_TAG("TelemetryClient: %s", message.c_str());
        } else {
            LOG_DEBUG_TAG("TelemetryClient: %s", message.c_str());
        }
    }

    void note_success(const std::string& key) {
        bool recovered = false;
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            recovered = m_failing.erase(key) != 0;
        }
        if (recovered) {
            LOG_INFO_TAG("TelemetryClient: %s is reported again", key.c_str());
        }
    }

private:
    std::mutex m_mutex;
    std::set<std::string> m_failing;
};

// Parses the raw IPF response once; returns the "Performance" section, or nullopt if
// malformed/missing so callers can look up multiple devices' metrics without reparsing.
std::optional<nlohmann::json> parse_performance_section(const std::string& json_str, ParseHealth& health) {
    try {
        LOG_DEBUG_TAG("TelemetryClient: raw IPF response: %s", json_str.c_str());
        const auto parsed = nlohmann::json::parse(json_str);
        if (!parsed.contains("Performance")) {
            health.note_failure("Performance", "JSON missing 'Performance' section");
            return std::nullopt;
        }
        health.note_success("Performance");
        return parsed["Performance"];
    } catch (const nlohmann::json::exception& e) {
        LOG_DEBUG_TAG("TelemetryClient: JSON parsing exception: %s", e.what());
        return std::nullopt;
    }
}

std::optional<float> extract_utilization(const nlohmann::json& performance,
                                         const std::string& metric_key,
                                         std::string_view metric_key_view,
                                         const std::string& device_name,
                                         ParseHealth& health) {
    auto metric_it = performance.find(metric_key);
    // IGPU may be reported under either IGPUUtilization or GPUUtilization; fall back to the latter.
    const bool igpu_fallback_attempted = metric_it == performance.end() && metric_key_view == k_igpu_utilization_metric;
    if (igpu_fallback_attempted) {
        static const std::string igpu_fallback_key{k_igpu_utilization_fallback_metric};
        metric_it = performance.find(igpu_fallback_key);
    }
    if (metric_it == performance.end()) {
        std::string message = "Performance section missing key: " + metric_key;
        if (igpu_fallback_attempted) {
            message += " and fallback " + std::string{k_igpu_utilization_fallback_metric};
        }
        health.note_failure(metric_key, message);
        return std::nullopt;
    }
    // Lead with the requested key, as in the recovery message.
    const std::string key_name =
        metric_it.key() == metric_key ? metric_key : metric_key + " (read from " + metric_it.key() + ")";
    if (!metric_it->is_number()) {
        health.note_failure(metric_key, "Performance value for key " + key_name + " is not a number");
        return std::nullopt;
    }
    float value = metric_it->get<float>();
    const std::string value_as_string = std::to_string(value);
    if (!std::isfinite(value) || value < 0.0f || value > 100.0f) {
        health.note_failure(metric_key,
                            "utilization value out of supported range [0,100] for key " + key_name +
                                ", value=" + value_as_string + " for device=" + device_name);
        return std::nullopt;
    }

    health.note_success(metric_key);
    return value;
}

std::unordered_map<std::string, float> parse_utilizations(
    const std::string& snapshot,
    const std::vector<std::pair<std::string, std::string>>& devices,
    ParseHealth& health) {
    std::unordered_map<std::string, float> result;
    if (snapshot.empty() || devices.empty()) {
        return result;
    }
    const auto performance = parse_performance_section(snapshot, health);
    if (!performance.has_value()) {
        return result;
    }
    for (const auto& [device_name, device_type] : devices) {
        const auto metric_key_view = device_to_metric_key(device_name, device_type);
        if (metric_key_view.empty()) {
            continue;
        }
        const auto utilization =
            extract_utilization(*performance, std::string{metric_key_view}, metric_key_view, device_name, health);
        if (utilization.has_value()) {
            result.emplace(device_name, *utilization);
        }
    }
    return result;
}

}  // namespace

// Default IPF entry points; unit tests replace these via IpfApiOverrides (see Impl's constructors).
// int32_t wrappers match the seam types; call sites cast back to ipf_err_t.
static int32_t real_ipf_create(const char* config, void** handle) {
    return static_cast<int32_t>(IpfCreate(config, handle));
}

static void real_ipf_destroy(void* handle) {
    IpfDestroy(handle);
}

static int32_t real_ipf_get_node(void* handle, const char* path, char* buffer, size_t* len) {
    return static_cast<int32_t>(IpfGetNode(handle, path, buffer, len));
}

static int32_t real_ipf_get_value(void* handle, const char* path, char* buffer, size_t* len) {
    return static_cast<int32_t>(IpfGetValue(handle, path, buffer, len));
}

static int32_t real_ipf_register_event(void* handle, const char* path, IpfApiOverrides::EventFn cb, void* context) {
    return static_cast<int32_t>(IpfRegisterEvent(handle, path, cb, context));
}

static int32_t real_ipf_unregister_event(void* handle, const char* path, IpfApiOverrides::EventFn cb) {
    return static_cast<int32_t>(IpfUnregisterEvent(handle, path, cb));
}

// Calls into the statically linked IPF ClientApi through the plain-C ABI (ClientApiC.h).
class TelemetryClient::Impl {
public:
    // Rejects anything outside the EPO-defined range so untrusted telemetry cannot force a mode.
    static std::optional<int> parse_gear(const std::string& gear_str) {
        int gear = 0;
        std::size_t parsed_chars = 0;
        try {
            gear = std::stoi(gear_str, &parsed_chars);
        } catch (const std::exception&) {
            LOG_WARNING_TAG("TelemetryClient: EPO gear value is not an integer: %s", gear_str.c_str());
            return std::nullopt;
        }
        // std::stoi accepts a numeric prefix (e.g. "4garbage"); require the whole string to be consumed.
        if (parsed_chars != gear_str.size()) {
            LOG_WARNING_TAG("TelemetryClient: EPO gear value is not an integer: %s", gear_str.c_str());
            return std::nullopt;
        }
        if (!is_valid_gear(gear)) {
            LOG_WARNING_TAG("TelemetryClient: EPO gear %d is out of the supported range [%d, %d]",
                            gear,
                            k_min_gear,
                            k_max_gear);
            return std::nullopt;
        }
        return gear;
    }

    static void handle_gear_changed_event(void* context, const std::string& gear_str) {
        auto* sp = static_cast<std::shared_ptr<std::atomic<int>>*>(context);
        if (sp == nullptr || !*sp) {
            return;
        }
        const auto gear = parse_gear(gear_str);
        if (!gear.has_value()) {
            return;
        }
        const int previous_gear = (*sp)->exchange(*gear);
        // Suppress repeated same-gear notifications so a spurious event storm can't flood the log.
        if (*gear != previous_gear) {
            LOG_INFO_TAG("TelemetryClient: EPO gear changed to %d", *gear);
        }
    }

    Impl(uint64_t sampling_interval_ms = k_ipf_sampling_interval_ms,
         uint64_t quiescence_ms = k_sampler_quiescence_ms,
         const IpfApiOverrides& overrides = {})
        : m_sampling_interval_ms(sampling_interval_ms),
          m_quiescence_ms(quiescence_ms) {
        // Install test overrides before the first IPF call.
        if (overrides.create) {
            m_create = overrides.create;
        }
        if (overrides.destroy) {
            m_destroy = overrides.destroy;
        }
        if (overrides.query_node) {
            m_query_node = overrides.query_node;
        }
        if (overrides.query_value) {
            m_query_value = overrides.query_value;
        }
        if (overrides.register_event) {
            m_register_event = overrides.register_event;
        }
        if (overrides.unregister_event) {
            m_unregister_event = overrides.unregister_event;
        }
        if (overrides.snapshot_wait_ms != 0) {
            m_snapshot_wait_ms = overrides.snapshot_wait_ms;
        }
        if (in_process_hosting_requested()) {
            if (init_in_process_client()) {
                LOG_INFO_TAG("TelemetryClient: initialized with providers hosted in-process (opt-in)");
            } else {
                LOG_WARNING_TAG("TelemetryClient: in-process hosting unavailable, falling back to isolation");
                init_isolated_client();
            }
        } else {
            LOG_INFO_TAG("TelemetryClient: initialized with providers hosted in isolated processes (default)");
            init_isolated_client();
        }
        // The sampler starts lazily from fetch_utilization_snapshot(); availability-only clients
        // pay no background polling.
    }

    ~Impl() {
        // Join the sampler before touching the handle it reads through.
        stop_snapshot_sampler();
        if (m_handle != nullptr) {
            if (m_gear_event_registered) {
                const ipf_err_t unreg_status = static_cast<ipf_err_t>(
                    m_unregister_event(m_handle, k_dtt_gear_changed_path, gear_changed_callback));
                if (unreg_status == IpfError::IPF_ERR_OK) {
                    m_callback_context.reset();
                } else {
                    // Unregister failed: intentionally leak context to prevent use-after-free.
                    LOG_WARNING_TAG("TelemetryClient: IpfUnregisterEvent failed: %s: %s, leaking callback context",
                                    ipf_ef_error_str(unreg_status),
                                    IpfGetLastErrorMessage());
                    (void)m_callback_context.release();
                }
            }
            m_destroy(m_handle);
            m_handle = nullptr;
        }
    }

    bool is_available() const {
        return m_handle != nullptr;
    }

    // Only the sampler reads the provider, so selection waits at most m_snapshot_wait_ms.
    // A stale cache is reported as unavailable.
    std::string fetch_utilization_snapshot() {
        if (m_handle == nullptr) {
            LOG_DEBUG_TAG("TelemetryClient::fetch_utilization_snapshot: client not initialized");
            return {};
        }
        std::unique_lock<std::mutex> lock(m_snapshot_mutex);
        // Selection consumes the snapshot now; keep the sampler alive and resume it if it
        // quiesced (see touch_sampler_activity for the lock-order note).
        const bool was_quiesced = touch_sampler_activity();
        if (has_fresh_snapshot()) {
            m_snapshot_stale_reported = false;
            return m_snapshot_cached;
        }
        bool read_requested = was_quiesced;
        if (!m_sampler_thread.joinable() && !m_sampler_start_failed) {
            read_requested = start_snapshot_sampler();
        }
        if (m_sampler_start_failed) {
            // No thread to delegate to: read on the calling thread.
            const std::string snapshot = get_node(k_ipf_aiselector_path);
            if (!snapshot.empty()) {
                store_snapshot(snapshot);
            }
        } else {
            if (read_requested) {
                m_refresh_pending = true;
                m_refresh_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(m_snapshot_wait_ms);
            }
            // Callers share one deadline; none waits after it.
            m_snapshot_ready.wait_until(lock, m_refresh_deadline, [this] {
                return !m_refresh_pending;
            });
        }
        if (has_fresh_snapshot()) {
            m_snapshot_stale_reported = false;
            return m_snapshot_cached;
        }
        if (!m_snapshot_stale_reported && (m_refresh_pending || !m_snapshot_cached.empty())) {
            m_snapshot_stale_reported = true;
            LOG_WARNING_TAG("TelemetryClient: no utilization snapshot newer than %s ms; reporting telemetry "
                            "unavailable until the provider answers again",
                            std::to_string(k_snapshot_staleness_intervals * m_sampling_interval_ms).c_str());
        }
        return {};
    }

    // Both helpers require m_snapshot_mutex.
    bool has_fresh_snapshot() const {
        return !m_snapshot_cached.empty() &&
               std::chrono::steady_clock::now() - m_snapshot_timestamp <=
                   std::chrono::milliseconds(k_snapshot_staleness_intervals * m_sampling_interval_ms);
    }

    void store_snapshot(const std::string& snapshot) {
        m_snapshot_cached = snapshot;
        m_snapshot_timestamp = std::chrono::steady_clock::now();
    }

    // Fetches one snapshot and resolves utilization for every requested device from it.
    std::unordered_map<std::string, float> utilizations(
        const std::vector<std::pair<std::string, std::string>>& devices) {
        const bool any_supported = std::any_of(devices.begin(), devices.end(), [](const auto& device) {
            return !device_to_metric_key(device.first, device.second).empty();
        });
        if (!any_supported) {
            return {};
        }
        const std::string snapshot = fetch_utilization_snapshot();
        if (snapshot.empty()) {
            return {};
        }
        return parse_utilizations(snapshot, devices, m_parse_health);
    }

    std::optional<bool> is_low_power_mode() {
        if (m_handle == nullptr) {
            return std::nullopt;
        }
        ensure_gear_tracking_registered();
        if (!m_shared_gear) {
            return std::nullopt;
        }
        const int gear = m_shared_gear->load();
        if (gear < 0) {
            LOG_DEBUG_TAG("TelemetryClient: EPO gear unknown, low power mode unavailable");
            return std::nullopt;
        }
        const bool low_power = is_low_power_gear(gear);
        // called for every device selection, so only a change is worth a log line
        if (m_last_logged_gear.exchange(gear) != gear) {
            LOG_DEBUG_TAG("TelemetryClient: EPO gear=%d, low_power_mode=%s", gear, low_power ? "true" : "false");
        }
        return low_power;
    }

    void on_gear_changed(const std::string& gear_str) {
        if (const auto gear = parse_gear(gear_str)) {
            m_shared_gear->store(*gear);
        }
    }

private:
    // DTT is probed once per client
    void ensure_gear_tracking_registered() {
        if (m_gear_tracking_initialized.load(std::memory_order_acquire)) {
            return;
        }
        std::lock_guard<std::mutex> lock(m_low_power_init_mutex);
        if (m_gear_tracking_initialized.load(std::memory_order_relaxed)) {
            return;
        }
        initialize_gear_tracking();
        m_gear_tracking_initialized.store(true, std::memory_order_release);
    }

    // Must be called while holding m_low_power_init_mutex.
    void initialize_gear_tracking() {
        m_shared_gear = std::make_shared<std::atomic<int>>(-1);
        refresh_dtt_nodes();
        if (!is_dtt_available()) {
            LOG_WARNING_TAG("TelemetryClient: DTT unavailable, EPO gear tracking is disabled");
            return;
        }
        log_dtt_version();
        // Seed the gear only while EPO is enabled; otherwise CurrentGear may be stale.
        if (is_epo_enabled()) {
            log_current_gear();
        }
        // Context is kept alive here; raw pointer passed to IPF and freed only after confirmed unregister.
        m_callback_context = std::make_unique<std::shared_ptr<std::atomic<int>>>(m_shared_gear);
        ipf_err_t reg_status = IpfError::IPF_ERR_OK;
        {
            std::lock_guard<std::mutex> lock(m_ipf_api_mutex);
            reg_status = static_cast<ipf_err_t>(
                m_register_event(m_handle, k_dtt_gear_changed_path, gear_changed_callback, m_callback_context.get()));
        }
        if (reg_status != IpfError::IPF_ERR_OK) {
            LOG_WARNING_TAG("TelemetryClient: failed to register for %s: %s: %s",
                            k_dtt_gear_changed_path,
                            ipf_ef_error_str(reg_status),
                            IpfGetLastErrorMessage());
            m_callback_context.reset();
            return;
        }
        m_gear_event_registered = true;
        LOG_INFO_TAG("TelemetryClient: registered for %s", k_dtt_gear_changed_path);
    }

    using IpfQueryFn = IpfApiOverrides::QueryFn;

    // Return true only on a state transition; guarded by m_ipf_api_mutex.
    bool note_read_failure() {
        const bool first_failure = !m_ipf_reads_failing;
        m_ipf_reads_failing = true;
        return first_failure;
    }

    bool note_read_success() {
        const bool recovered = m_ipf_reads_failing;
        m_ipf_reads_failing = false;
        return recovered;
    }

    // Query IPF node/value data. The first attempt already passes a buffer that is large enough in
    // practice (k_ipf_initial_buffer_size), so the payload is returned by a single query. Probing
    // with a null buffer is not a cheap length lookup: IpfGetNode()/IpfGetValue() execute the whole
    // query and only afterwards report the required size in len (including the terminating NUL),
    // discarding what they just fetched. Growing on demand therefore stays the fallback.
    std::string query_ipf_string(IpfQueryFn query_fn, const char* path) {
        // The sampler thread and caller threads share this handle; the IPF client's behavior for
        // concurrent calls on one instance is not documented, so serialize the queries. The
        // critical section is a provider round trip in the sub-millisecond range in-process.
        std::lock_guard<std::mutex> lock(m_ipf_api_mutex);
        size_t capacity = k_ipf_initial_buffer_size;
        for (int attempt = 1; attempt <= k_ipf_max_query_attempts; ++attempt) {
            std::vector<char> buf(capacity);
            size_t len = capacity;
            const ipf_err_t status = static_cast<ipf_err_t>(query_fn(m_handle, path, buf.data(), &len));
            if (status == IpfError::IPF_ERR_OK) {
                if (note_read_success()) {
                    LOG_INFO_TAG("TelemetryClient: IPF query(%s) is answered again", path);
                }
                std::string result(buf.data(), len);
                if (!result.empty() && result.back() == '\0') {
                    // len counts the terminating NUL the wrapper appends to the value
                    result.pop_back();
                }
                return result;
            }
            if (status != IpfError::IPF_ERR_BUFFERTOOSMALL) {
                // IpfGetLastErrorMessage() is only meaningful for a real failure; do not report it otherwise.
                // Warn once per failure streak; repeats stay at DEBUG.
                if (note_read_failure()) {
                    LOG_WARNING_TAG("TelemetryClient: IPF query(%s) failed: %s: %s",
                                    path,
                                    ipf_ef_error_str(status),
                                    IpfGetLastErrorMessage());
                } else {
                    LOG_DEBUG_TAG("TelemetryClient: IPF query(%s) failed: %s: %s",
                                  path,
                                  ipf_ef_error_str(status),
                                  IpfGetLastErrorMessage());
                }
                return {};
            }
            if (len == 0 || len > k_ipf_max_buffer_size) {
                LOG_WARNING_TAG("TelemetryClient: IPF query(%s) reported an implausible buffer size (%s)",
                                path,
                                std::to_string(len).c_str());
                return {};
            }
            LOG_DEBUG_TAG("TelemetryClient: IPF query(%s) attempt %d: buffer of %s is too small, retrying with %s",
                          path,
                          attempt,
                          std::to_string(capacity).c_str(),
                          std::to_string(len + k_ipf_retry_buffer_margin).c_str());
            capacity = len + k_ipf_retry_buffer_margin;
        }
        LOG_WARNING_TAG("TelemetryClient: IPF query(%s) did not fit into a buffer after %d attempts",
                        path,
                        k_ipf_max_query_attempts);
        return {};
    }

    std::string get_node(const char* path) {
        return query_ipf_string(m_query_node, path);
    }

    std::string get_value(const char* path) {
        return query_ipf_string(m_query_value, path);
    }

    // Opt-in in-process creation; false (client released) if the config is rejected or reads fail.
    bool init_in_process_client() {
        const ipf_err_t status = static_cast<ipf_err_t>(m_create(k_ipf_provider_config, &m_handle));
        if (status != IpfError::IPF_ERR_OK) {
            LOG_DEBUG_TAG("TelemetryClient: IpfCreate(provider_config) failed: %s: %s",
                          ipf_ef_error_str(status),
                          IpfGetLastErrorMessage());
            m_handle = nullptr;
            return false;
        }
        if (in_process_reads_work()) {
            return true;
        }
        // A successful create does not prove the in-process providers serve node reads.
        m_destroy(m_handle);
        m_handle = nullptr;
        return false;
    }

    // Default creation: providers in separate processes, full framework discovery budget.
    void init_isolated_client() {
        const ipf_err_t status = static_cast<ipf_err_t>(m_create(nullptr, &m_handle));
        if (status != IpfError::IPF_ERR_OK) {
            m_handle = nullptr;
            LOG_WARNING_TAG("TelemetryClient: IPF ClientApi initialization failed: %s: %s",
                            ipf_ef_error_str(status),
                            IpfGetLastErrorMessage());
            return;
        }
        LOG_INFO_TAG("TelemetryClient: IPF ClientApi initialized successfully");
    }

    // Starts the sampler once, from the first utilization fetch; it reads immediately.
    bool start_snapshot_sampler() {
        {
            std::lock_guard<std::mutex> lock(m_sampler_mutex);
            m_last_fetch_time = std::chrono::steady_clock::now();
            m_read_requested = true;
        }
        try {
            m_sampler_thread = std::thread([this] { snapshot_sampler_loop(); });
        } catch (const std::system_error& e) {
            // Without the sampler, fetch_utilization_snapshot() reads synchronously.
            m_sampler_start_failed = true;
            LOG_WARNING_TAG("TelemetryClient: failed to start the snapshot sampler thread: %s", e.what());
        }
        return !m_sampler_start_failed;
    }

    // Records that selection consumed a snapshot; resumes a quiesced sampler. Called with
    // m_snapshot_mutex held; the sampler never takes it while holding m_sampler_mutex.
    // Returns true when this touch resumed a parked sampler, which then reads immediately.
    bool touch_sampler_activity() {
        std::lock_guard<std::mutex> lock(m_sampler_mutex);
        m_last_fetch_time = std::chrono::steady_clock::now();
        if (m_sampler_quiesced) {
            m_sampler_quiesced = false;
            m_read_requested = true;
            m_sampler_wake.notify_all();
            return true;
        }
        return false;
    }

    void stop_snapshot_sampler() {
        if (!m_sampler_thread.joinable()) {
            return;
        }
        {
            std::lock_guard<std::mutex> lock(m_sampler_mutex);
            m_stop_sampling = true;
        }
        m_sampler_wake.notify_all();
        m_sampler_thread.join();
    }

    // Refreshes on each interval or request and parks when idle.
    // Exceptions must not escape the thread.
    void snapshot_sampler_loop() {
        while (true) {
            {
                std::unique_lock<std::mutex> lock(m_sampler_mutex);
                if (!m_sampler_quiesced && std::chrono::steady_clock::now() - m_last_fetch_time >=
                                               std::chrono::milliseconds(m_quiescence_ms)) {
                    m_sampler_quiesced = true;
                    LOG_DEBUG_TAG("TelemetryClient: quiescing snapshot sampler, no fetch for %s ms",
                                  std::to_string(m_quiescence_ms).c_str());
                }
                while (!m_stop_sampling && m_sampler_quiesced) {
                    m_sampler_wake.wait(lock);
                }
                if (m_stop_sampling) {
                    return;
                }
                m_sampler_wake.wait_for(lock, std::chrono::milliseconds(m_sampling_interval_ms), [this] {
                    return m_stop_sampling || m_read_requested;
                });
                if (m_stop_sampling) {
                    return;
                }
                m_read_requested = false;
            }
            std::string snapshot;
            try {
                snapshot = get_node(k_ipf_aiselector_path);
            } catch (const std::exception& e) {
                LOG_WARNING_TAG("TelemetryClient: snapshot sampler exception: %s, keeping previous snapshot", e.what());
            } catch (...) {
                LOG_WARNING_TAG("TelemetryClient: unknown snapshot sampler exception, keeping previous snapshot");
            }
            {
                std::lock_guard<std::mutex> lock(m_snapshot_mutex);
                if (!snapshot.empty()) {
                    store_snapshot(snapshot);
                }
                m_refresh_pending = false;
            }
            m_snapshot_ready.notify_all();
        }
    }

    // Probe the nodes AUTO actually reads: one successful read means the in-process plumbing
    // works; none means the hosting mode itself is suspect and the caller retreats to isolation.
    // Reads bypass fetch_utilization_snapshot() so the probe cannot start the sampler before
    // the hosting mode is settled.
    bool in_process_reads_work() {
        return !get_node(k_ipf_aiselector_path).empty() || !get_node(k_dtt_root_path).empty();
    }

    // DTT requires reading its root node once to refresh the subtree before individual value queries.
    void refresh_dtt_nodes() {
        const std::string json_str = get_node(k_dtt_root_path);
        LOG_DEBUG_TAG("TelemetryClient: DTT root node refresh %s", json_str.empty() ? "failed" : "succeeded");
    }

    // DTT values arrive as JSON; non-string nodes are dumped verbatim so they stay loggable.
    std::optional<std::string> get_value_as_string(const char* path) {
        const std::string json_str = get_value(path);
        if (json_str.empty()) {
            return std::nullopt;
        }
        LOG_DEBUG_TAG("TelemetryClient: raw IPF value at %s: %s", path, json_str.c_str());
        try {
            const auto parsed = nlohmann::json::parse(json_str);
            if (parsed.is_null()) {
                LOG_WARNING_TAG("TelemetryClient: IPF value at %s is null", path);
                return std::nullopt;
            }
            return parsed.is_string() ? parsed.get<std::string>() : parsed.dump();
        } catch (const nlohmann::json::exception& e) {
            LOG_WARNING_TAG("TelemetryClient: failed to parse value at %s: %s", path, e.what());
            return std::nullopt;
        }
    }

    // DTT publishes its own health here; an unreadable status means the driver is missing or stopped.
    bool is_dtt_available() {
        const auto status = get_value_as_string(k_dtt_status_path);
        if (!status.has_value()) {
            LOG_WARNING_TAG("TelemetryClient: DTT status unavailable, DTT driver may not be installed or running");
            return false;
        }
        LOG_INFO_TAG("TelemetryClient: DTT status = %s", status->c_str());
        return true;
    }

    // CurrentGear only reflects the live platform state while EPO is enabled.
    bool is_epo_enabled() {
        const auto status = get_value_as_string(k_dtt_epo_status_path);
        if (!status.has_value()) {
            LOG_WARNING_TAG("TelemetryClient: EPO status unavailable, treating low power mode as unknown");
            return false;
        }
        LOG_INFO_TAG("TelemetryClient: EPO status = %s", status->c_str());
        if (*status != "Enabled") {
            LOG_WARNING_TAG("TelemetryClient: EPO is not enabled, ignoring current EPO gear");
            return false;
        }
        return true;
    }

    // Best-effort one-shot reads; failures are already logged by query_ipf_string/get_value_as_string.
    void log_dtt_version() {
        const auto version = get_value_as_string(k_dtt_version_path);
        if (version.has_value()) {
            LOG_INFO_TAG("TelemetryClient: DTT version = %s", version->c_str());
        }
    }

    void log_current_gear() {
        const auto gear_str = get_value_as_string(k_dtt_current_gear_path);
        if (!gear_str.has_value()) {
            LOG_WARNING_TAG("TelemetryClient: current EPO gear unavailable");
            return;
        }
        LOG_INFO_TAG("TelemetryClient: current EPO gear = %s", gear_str->c_str());
        on_gear_changed(*gear_str);
    }

    void* m_handle = nullptr;
    // Snapshot cache served to device selection; the timestamp bounds how stale it may get.
    std::mutex m_snapshot_mutex;
    std::string m_snapshot_cached;
    std::chrono::steady_clock::time_point m_snapshot_timestamp{};
    bool m_snapshot_stale_reported = false;  // rate-limits the staleness warning
    // Pending requested read and its wait deadline.
    std::condition_variable m_snapshot_ready;
    bool m_refresh_pending = false;
    std::chrono::steady_clock::time_point m_refresh_deadline{};
    uint64_t m_snapshot_wait_ms = k_snapshot_wait_ms;
    // IPF entry points, replaceable via IpfApiOverrides.
    IpfApiOverrides::CreateFn m_create = &real_ipf_create;
    IpfApiOverrides::DestroyFn m_destroy = &real_ipf_destroy;
    IpfApiOverrides::QueryFn m_query_node = &real_ipf_get_node;
    IpfApiOverrides::QueryFn m_query_value = &real_ipf_get_value;
    IpfApiOverrides::RegisterFn m_register_event = &real_ipf_register_event;
    IpfApiOverrides::UnregisterFn m_unregister_event = &real_ipf_unregister_event;
    uint64_t m_sampling_interval_ms = k_ipf_sampling_interval_ms;
    uint64_t m_quiescence_ms = k_sampler_quiescence_ms;
    // Serializes IPF node/value and event-registration calls across the sampler and callers;
    // concurrent use of one client handle is not documented by the IPF C ABI.
    std::mutex m_ipf_api_mutex;
    bool m_ipf_reads_failing = false;  // last query_ipf_string failed (guarded by m_ipf_api_mutex)
    ParseHealth m_parse_health;
    std::thread m_sampler_thread;
    std::mutex m_sampler_mutex;
    std::condition_variable m_sampler_wake;
    bool m_stop_sampling = false;
    // Sampler bookkeeping under m_sampler_mutex (see touch_sampler_activity).
    std::chrono::steady_clock::time_point m_last_fetch_time{};
    bool m_sampler_quiesced = false;
    bool m_read_requested = false;
    bool m_sampler_start_failed = false;  // thread creation failed: stay with synchronous reads
    std::atomic<bool> m_gear_tracking_initialized{false};
    std::atomic<int> m_last_logged_gear{-1};
    bool m_gear_event_registered = false;
    std::mutex m_low_power_init_mutex;
    std::shared_ptr<std::atomic<int>> m_shared_gear;
    // Owns the heap-allocated shared_ptr passed to IpfRegisterEvent; freed only after confirmed unregister.
    std::unique_ptr<std::shared_ptr<std::atomic<int>>> m_callback_context;
};

void gear_changed_callback(const char* path, const char* event, void* context) {
    if (event == nullptr) {
        LOG_WARNING_TAG("TelemetryClient: received null event payload from %s", path != nullptr ? path : "<null>");
        return;
    }
    LOG_DEBUG_TAG("TelemetryClient: received event from %s. Event data: %s",
                  path != nullptr ? path : "<null>",
                  event);
    try {
        const auto data = nlohmann::json::parse(event);
        if (!data.is_object() || data.empty()) {
            LOG_WARNING_TAG("TelemetryClient: gear-changed payload must be a non-empty JSON object");
            return;
        }
        const auto event_name = data.begin().key();
        const auto& event_value = data.begin().value();
        const std::string gear_str = event_value.is_string() ? event_value.get<std::string>() : event_value.dump();
        LOG_DEBUG_TAG("TelemetryClient: event name=%s, EPO gear=%s", event_name.c_str(), gear_str.c_str());
        TelemetryClient::Impl::handle_gear_changed_event(context, gear_str);
    } catch (const nlohmann::json::exception& e) {
        LOG_WARNING_TAG("TelemetryClient: failed to parse gear-changed event data: %s", e.what());
    }
}

TelemetryClient::TelemetryClient() : m_impl(std::make_unique<Impl>()) {}

#if defined(MULTIUNITTEST) && defined(OV_AUTO_ENABLE_IPF)
TelemetryClient::TelemetryClient(const IpfApiOverrides& overrides)
    : m_impl(std::make_unique<Impl>(
          overrides.sampling_interval_ms != 0 ? overrides.sampling_interval_ms : k_ipf_sampling_interval_ms,
          overrides.quiescence_ms != 0 ? overrides.quiescence_ms : k_sampler_quiescence_ms,
          overrides)) {}
#    endif

TelemetryClient::~TelemetryClient() = default;

bool TelemetryClient::is_available() const {
    return m_impl->is_available();
}

std::unordered_map<std::string, float> TelemetryClient::utilizations(
    const std::vector<std::pair<std::string, std::string>>& devices) {
    return m_impl->utilizations(devices);
}

std::optional<bool> TelemetryClient::is_low_power_mode() {
    return m_impl->is_low_power_mode();
}

std::unordered_map<std::string, float> utilization_from_snapshot(
    const std::string& snapshot,
    const std::vector<std::pair<std::string, std::string>>& devices) {
    ParseHealth health;
    return parse_utilizations(snapshot, devices, health);
}

std::optional<float> utilization_from_snapshot(const std::string& snapshot,
                                                const std::string& device_name,
                                                const std::string& device_type) {
    const auto result = utilization_from_snapshot(snapshot, std::vector<std::pair<std::string, std::string>>{{device_name, device_type}});
    const auto it = result.find(device_name);
    return it != result.end() ? std::optional<float>(it->second) : std::nullopt;
}

#ifdef MULTIUNITTEST
std::optional<float> parse_utilization_from_aiselector_json_for_test(const std::string& json_str,
                                                                     const std::string& device_name,
                                                                     const std::string& device_type) {
    return utilization_from_snapshot(json_str, device_name, device_type);
}

#endif

}  // namespace device_monitor
}  // namespace auto_plugin
}  // namespace ov

#else  // OV_AUTO_ENABLE_IPF

namespace ov {
namespace auto_plugin {
namespace device_monitor {

class TelemetryClient::Impl {};

TelemetryClient::TelemetryClient() : m_impl(nullptr) {}

TelemetryClient::~TelemetryClient() = default;

bool TelemetryClient::is_available() const {
    return false;
}

std::unordered_map<std::string, float> TelemetryClient::utilizations(const std::vector<std::pair<std::string, std::string>>&) {
    return {};
}

std::optional<bool> TelemetryClient::is_low_power_mode() {
    return std::nullopt;
}

std::unordered_map<std::string, float> utilization_from_snapshot(
    const std::string&,
    const std::vector<std::pair<std::string, std::string>>&) {
    return {};
}

std::optional<float> utilization_from_snapshot(const std::string&, const std::string&, const std::string&) {
    return std::nullopt;
}

}  // namespace device_monitor
}  // namespace auto_plugin
}  // namespace ov

#endif  // OV_AUTO_ENABLE_IPF
