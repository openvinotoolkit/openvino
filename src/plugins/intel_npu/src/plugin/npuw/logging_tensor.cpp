#include "logging_tensor.hpp"

#include <cstdint>
#include <mutex>
#include <sstream>
#include <utility>

#include "logging.hpp"

#ifdef _WIN32
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#    include <dbghelp.h>
#endif

namespace {
void log_call_stack() {
#ifdef _WIN32
    void* frames[16];
    const auto count = CaptureStackBackTrace(1, 16, frames, nullptr);
    static std::mutex symbol_mutex;
    const std::lock_guard<std::mutex> lock(symbol_mutex);
    HANDLE process = nullptr;
    const bool duplicated = DuplicateHandle(GetCurrentProcess(),
                                            GetCurrentProcess(),
                                            GetCurrentProcess(),
                                            &process,
                                            0,
                                            FALSE,
                                            DUPLICATE_SAME_ACCESS) != 0;
    if (duplicated) {
        SymSetOptions(SymGetOptions() | SYMOPT_LOAD_LINES | SYMOPT_UNDNAME);
    }
    const bool symbols_available = duplicated && SymInitialize(process, nullptr, TRUE) != 0;
    if (!symbols_available) {
        LOG_ERROR("  symbol initialization failed: " << GetLastError());
    }
    for (unsigned short index = 0; index < count; ++index) {
        const auto address = reinterpret_cast<std::uintptr_t>(frames[index]);
        std::ostringstream details;
        details << "  caller: " << frames[index];
        HMODULE module = nullptr;
        if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                               reinterpret_cast<LPCSTR>(frames[index]),
                               &module)) {
            char path[32768] = {};
            if (GetModuleFileNameA(module, path, sizeof(path)) != 0) {
                details << " module=" << path;
            }
            details << " base=" << static_cast<const void*>(module) << " offset=0x" << std::hex
                    << (address - reinterpret_cast<std::uintptr_t>(module)) << std::dec;
        }
        if (symbols_available) {
            alignas(SYMBOL_INFO) char symbol_storage[sizeof(SYMBOL_INFO) + MAX_SYM_NAME] = {};
            auto* symbol = reinterpret_cast<SYMBOL_INFO*>(symbol_storage);
            symbol->SizeOfStruct = sizeof(SYMBOL_INFO);
            symbol->MaxNameLen = MAX_SYM_NAME;
            DWORD64 displacement = 0;
            if (SymFromAddr(process, static_cast<DWORD64>(address), &displacement, symbol)) {
                details << " function=" << symbol->Name << "+0x" << std::hex << displacement << std::dec;
            }
            IMAGEHLP_LINE64 line = {};
            line.SizeOfStruct = sizeof(line);
            DWORD line_displacement = 0;
            if (SymGetLineFromAddr64(process, static_cast<DWORD64>(address), &line_displacement, &line)) {
                details << " source=" << line.FileName << ':' << line.LineNumber;
            }
        }
        LOG_ERROR(details.str());
    }
    if (symbols_available) {
        SymCleanup(process);
    }
    if (duplicated) {
        CloseHandle(process);
    }
#endif
}
}  // namespace

namespace ov::npuw::weights {

LoggingTensor::LoggingTensor(ov::SoPtr<ov::ITensor> tensor, std::string device, std::optional<size_t> source_id)
        : m_tensor(std::move(tensor)),
            m_device(std::move(device)),
            m_source_id(source_id) {}

void LoggingTensor::set_shape(ov::Shape shape) {
    m_tensor->set_shape(std::move(shape));
}

const ov::element::Type& LoggingTensor::get_element_type() const {
    return m_tensor->get_element_type();
}

const ov::Shape& LoggingTensor::get_shape() const {
    return m_tensor->get_shape();
}

size_t LoggingTensor::get_size() const {
    return m_tensor->get_size();
}

size_t LoggingTensor::get_byte_size() const {
    return m_tensor->get_byte_size();
}

const ov::Strides& LoggingTensor::get_strides() const {
    return m_tensor->get_strides();
}

void* LoggingTensor::data() {
    LOG_ERROR("LoggingTensor " << this << " device=" << m_device << " source_id="
                               << (m_source_id ? std::to_string(*m_source_id) : "unavailable") << " data()");
    log_call_stack();
    return m_tensor->data();
}

const void* LoggingTensor::data() const {
    LOG_ERROR("LoggingTensor " << this << " device=" << m_device << " source_id="
                               << (m_source_id ? std::to_string(*m_source_id) : "unavailable") << " data() const");
    log_call_stack();
    return std::as_const(*m_tensor._ptr).data();
}

void* LoggingTensor::data_rw() {
    LOG_ERROR("LoggingTensor " << this << " device=" << m_device << " source_id="
                               << (m_source_id ? std::to_string(*m_source_id) : "unavailable") << " data_rw()");
    log_call_stack();
    return m_tensor->data_rw();
}

void* LoggingTensor::data(const ov::element::Type& type) {
    LOG_ERROR("LoggingTensor " << this << " device=" << m_device << " source_id="
                               << (m_source_id ? std::to_string(*m_source_id) : "unavailable") << " data(type)");
    log_call_stack();
    return m_tensor->data(type);
}

const void* LoggingTensor::data(const ov::element::Type& type) const {
    LOG_ERROR("LoggingTensor " << this << " device=" << m_device << " source_id="
                               << (m_source_id ? std::to_string(*m_source_id) : "unavailable")
                               << " data(type) const");
    log_call_stack();
    return std::as_const(*m_tensor._ptr).data(type);
}

void* LoggingTensor::data_rw(const ov::element::Type& type) {
    LOG_ERROR("LoggingTensor " << this << " device=" << m_device << " source_id="
                               << (m_source_id ? std::to_string(*m_source_id) : "unavailable") << " data_rw(type)");
    log_call_stack();
    return m_tensor->data_rw(type);
}

void LoggingTensor::copy_to(const std::shared_ptr<ov::ITensor>& dst) const {
    LOG_ERROR("LoggingTensor " << this << " device=" << m_device << " source_id="
                               << (m_source_id ? std::to_string(*m_source_id) : "unavailable") << " copy_to("
                               << dst.get() << ")");
    log_call_stack();
    m_tensor->copy_to(dst);
}

}  // namespace ov::npuw::weights