// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "debug_helper.hpp"

#include <regex>
#include <mutex>
#include <unordered_map>
#include <unordered_set>

#include "intel_gpu/runtime/execution_config.hpp"
#include "intel_gpu/runtime/internal_properties.hpp"
#include "openvino/util/file_util.hpp"

#ifdef GPU_DEBUG_CONFIG

#    include <sys/stat.h>

#    include <atomic>
#    include <fstream>
#    include <iomanip>

#    include "activation_inst.h"
#    include "condition_inst.h"
#    include "impls/ocl/kernels_cache.hpp"
#    include "loop_inst.h"
#    include "program_dump_graph.h"
#    include "to_string_utils.h"

namespace cldnn {

namespace {

float convert_element(int64_t i) {
    return static_cast<float>(i);
}
float convert_element(int32_t i) {
    return static_cast<float>(i);
}

float convert_element(float f) {
    return f;
}

float convert_element(ov::float16 h) {
    return static_cast<float>(h);
}

float convert_element(ov::bfloat16 h) {
    return static_cast<float>(h);
}

size_t get_x_pitch(const layout& layout) {
    try {
        auto tensor_x0 = tensor(batch(0), feature(0), spatial(0, 0, 0, 0));
        auto tensor_x1 = tensor(batch(0), feature(0), spatial(1, 0, 0, 0));
        auto x0 = layout.get_linear_offset(tensor_x0);
        auto x1 = layout.get_linear_offset(tensor_x1);
        return (x1 - x0);
    } catch (...) {
        // When spatial size of x=0, x_pitch is meaningless
        return 0;
    }
}

template <class T>
std::pair<float, float> __validate_data_range(memory::ptr mem, stream& stream, const layout& data_layout, std::string& info, bool throw_for_inf_nan) {
    if (!mem || mem->size() == 0 || data_layout.bytes_count() == 0) {
        GPU_DEBUG_INFO << "empty tensor : " << info << " (n=0)" << std::endl;
        return {0.0F, 0.0F};
    }

    // Reinterpret buffer to represent actual data layout (same as log_memory_to_file)
    auto actual_mem = mem->get_engine()->reinterpret_buffer(*mem, data_layout);

    auto&& size = actual_mem->get_layout().get_tensor();
    mem_lock<T, mem_lock_type::read> lock(actual_mem, stream);
    auto mem_ptr = lock.data();
    auto x_pitch = get_x_pitch(actual_mem->get_layout());
    float val_min = std::numeric_limits<float>::max();
    float val_max = std::numeric_limits<float>::lowest();
    size_t count = 0;
    const bool is_memory_packed = !actual_mem->is_memory_reset_needed(actual_mem->get_layout());

    if (is_memory_packed) {
        for (size_t i = 0; i < actual_mem->count(); ++i) {
            auto val = convert_element(mem_ptr[i]);
            if (std::isinf(val) || std::isnan(val)) {
                std::string err_str = std::isinf(val) ? "inf" : "nan";
                GPU_DEBUG_COUT << "[VALIDATE_OUTPUT_BUFFER: ERROR] " << err_str << " WAS FOUND: " << info << "  *********************" << std::endl;
                if (throw_for_inf_nan) {
                    OPENVINO_THROW("Invalid value found in output buffer: " + info);
                }
                return {0.0F, 0.0F};
            }
            if (val > val_max) {
                val_max = val;
            }
            if (val < val_min) {
                val_min = val;
            }
        }
        count = actual_mem->count();
    } else {
        for (ov::Dimension::value_type g = 0; g < size.group[0]; ++g) {
            for (ov::Dimension::value_type b = 0; b < size.batch[0]; ++b) {
                for (ov::Dimension::value_type f = 0; f < size.feature[0]; ++f) {
                    for (ov::Dimension::value_type w = 0; w < size.spatial[3]; ++w) {
                        for (ov::Dimension::value_type z = 0; z < size.spatial[2]; ++z) {
                            for (ov::Dimension::value_type y = 0; y < size.spatial[1]; ++y) {
                                cldnn::tensor t(cldnn::group(g), cldnn::batch(b), cldnn::feature(f), cldnn::spatial(0, y, z, w));
                                size_t input_it = actual_mem->get_layout().get_linear_offset(t);

                                for (ov::Dimension::value_type x = 0; x < size.spatial[0]; ++x, input_it += x_pitch) {
                                    auto val = convert_element(mem_ptr[input_it]);
                                    if (std::isinf(val) || std::isnan(val)) {
                                        std::string err_str = std::isinf(val) ? "inf" : "nan";
                                        GPU_DEBUG_COUT << "[VALIDATE_OUTPUT_BUFFER: ERROR] " << err_str << " WAS FOUND: " << info << "  *********************" << std::endl;
                                        if (throw_for_inf_nan) {
                                            OPENVINO_THROW("Invalid value found in output buffer: " + info);
                                        }
                                        return {0.0F, 0.0F};
                                    }
                                    if (val > val_max) {
                                        val_max = val;
                                    }
                                    if (val < val_min) {
                                        val_min = val;
                                    }
                                    count++;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    if (count == 0) {
        GPU_DEBUG_INFO << "empty tensor : " << info << " (n=0)" << std::endl;
        return {0.0F, 0.0F};
    }

    GPU_DEBUG_INFO << "min, max = " << val_min << ", " << val_max << "  : " << info << "  is_packed " << is_memory_packed << std::endl;
    return {val_min, val_max};
}

std::pair<float, float> validate_data_range(memory::ptr mem, stream& stream, const layout& data_layout, std::string& info, bool throw_for_inf_nan) {
    auto data_type = data_layout.data_type;
    if (data_type == cldnn::data_types::f32) {
        return __validate_data_range<float>(mem, stream, data_layout, info, throw_for_inf_nan);
    }
    if (data_type == cldnn::data_types::f16) {
        return __validate_data_range<ov::float16>(mem, stream, data_layout, info, throw_for_inf_nan);
    }
    if (data_type == cldnn::data_types::bf16) {
        return __validate_data_range<ov::bfloat16>(mem, stream, data_layout, info, throw_for_inf_nan);
    }
    if (data_type == cldnn::data_types::i8) {
        return __validate_data_range<int8_t>(mem, stream, data_layout, info, throw_for_inf_nan);
    }
    if (data_type == cldnn::data_types::u8) {
        return __validate_data_range<uint8_t>(mem, stream, data_layout, info, throw_for_inf_nan);
    }
    GPU_DEBUG_INFO << "Unsupport data type for validating data range " << data_type << std::endl;
    return {0.0F, 0.0F};
}

template <class T>
void dump(memory::ptr mem, stream& stream, std::ofstream& file_stream, bool dump_raw) {
    auto&& size = mem->get_layout().get_tensor();

    auto batch_size = std::max<ov::Dimension::value_type>(std::min<ov::Dimension::value_type>(ExecutionConfig::get_dump_batch_limit(), size.batch[0]), 1);
    tensor tmp_size(size);
    tmp_size.batch[0] = batch_size;
    if (tmp_size == size) {
        file_stream << "shape: " << size.to_string() << " ";
        file_stream << "(count: " << size.count() << ", addr: " << mem->buffer_ptr() << ", original format: " << cldnn::fmt_to_str(mem->get_layout().format)
                    << ")" << (dump_raw ? " raw data" : "") << std::endl;
    } else {
        file_stream << "shape: " << tmp_size.to_string() << " ";
        file_stream << "(count: " << tmp_size.count() << ", addr: " << mem->buffer_ptr() << ", original format: " << cldnn::fmt_to_str(mem->get_layout().format)
                    << ", original shape: " << size.to_string() << ")" << (dump_raw ? " raw data" : "") << std::endl;
    }

    if (size.count() == 0) {
        file_stream << "Empty buffer" << std::endl;
        return;
    }

    mem_lock<T, mem_lock_type::read> lock(mem, stream);
    auto mem_ptr = lock.data();
    auto x_pitch = get_x_pitch(mem->get_layout());
    std::stringstream buffer;

    if (!dump_raw) {
        for (ov::Dimension::value_type g = 0; g < size.group[0]; ++g) {
            for (ov::Dimension::value_type b = 0; b < batch_size; ++b) {
                for (ov::Dimension::value_type f = 0; f < size.feature[0]; ++f) {
                    for (ov::Dimension::value_type w = 0; w < size.spatial[3]; ++w) {
                        for (ov::Dimension::value_type z = 0; z < size.spatial[2]; ++z) {
                            for (ov::Dimension::value_type y = 0; y < size.spatial[1]; ++y) {
                                cldnn::tensor t(cldnn::group(g), cldnn::batch(b), cldnn::feature(f), cldnn::spatial(0, y, z, w));
                                size_t input_it = mem->get_layout().get_linear_offset(t);

                                for (ov::Dimension::value_type x = 0; x < size.spatial[0]; ++x, input_it += x_pitch) {
                                    buffer << std::fixed << std::setprecision(6) << convert_element(mem_ptr[input_it]) << std::endl;
                                }
                            }
                        }
                    }
                }
            }
        }
    } else {
        for (size_t i = 0; i < lock.size(); ++i) {
            buffer << std::fixed << std::setprecision(6) << convert_element(mem_ptr[i]) << std::endl;
        }
    }
    file_stream << buffer.str();
}

void unpack(cldnn::data_types type, uint8_t input, int8_t& v0, int8_t& v1) {
    if (type == cldnn::data_types::i4) {
        char s_bit = (input & 0x08);
        char mask = s_bit > 0 ? 0xF0 : 0x00;
        v0 = (input & 0x0F) | mask;

        input >>= 4;
        s_bit = (input & 0x08);
        mask = s_bit > 0 ? 0xF0 : 0x00;
        v1 = (input & 0x0F) | mask;
    } else if (type == cldnn::data_types::u4) {
        v0 = input & 0x0F;
        v1 = input >> 4;
    } else {
        OPENVINO_ASSERT(false, "not supported unpacking");
    }
}

void dump_i4u4(cldnn::data_types type, memory::ptr mem, stream& stream, std::ofstream& file_stream, bool dump_raw) {
    auto&& size = mem->get_layout().get_tensor();

    auto batch_size = std::max<ov::Dimension::value_type>(std::min<ov::Dimension::value_type>(ExecutionConfig::get_dump_batch_limit(), size.batch[0]), 1);
    tensor tmp_size(size);
    tmp_size.batch[0] = batch_size;
    if (tmp_size == size) {
        file_stream << "shape: " << size.to_string() << " ";
        file_stream << "(count: " << size.count() << ", original format: " << cldnn::fmt_to_str(mem->get_layout().format) << ")"
                    << (dump_raw ? " raw data" : "") << std::endl;
    } else {
        file_stream << "shape: " << tmp_size.to_string() << " ";
        file_stream << "(count: " << tmp_size.count() << ", original format: " << cldnn::fmt_to_str(mem->get_layout().format)
                    << ", original shape: " << size.to_string() << ")" << (dump_raw ? " raw data" : "") << std::endl;
    }

    if (size.count() == 0) {
        file_stream << "Empty buffer" << std::endl;
        return;
    }

    mem_lock<uint8_t, mem_lock_type::read> lock(mem, stream);
    auto* mem_ptr = lock.data();
    std::stringstream buffer;

    if (dump_raw) {
        for (size_t i = 0; i < lock.size(); ++i) {
            int8_t v0, v1;
            unpack(type, mem_ptr[i], v0, v1);
            buffer << std::fixed << std::setprecision(6) << static_cast<int>(v0) << std::endl;
            buffer << std::fixed << std::setprecision(6) << static_cast<int>(v1) << std::endl;
        }
    } else {
        GPU_DEBUG_COUT << " supports raw dump only" << std::endl;
    }
    file_stream << buffer.str();
}

std::string get_name_for_dump(const std::string& file_name) {
    std::string filename = file_name;
    std::replace(filename.begin(), filename.end(), '\\', '_');
    std::replace(filename.begin(), filename.end(), '/', '_');
    std::replace(filename.begin(), filename.end(), ' ', '_');
    std::replace(filename.begin(), filename.end(), ':', '_');
    return filename;
}

void log_memory_to_file(memory::ptr mem, layout data_layout, stream& stream, std::string filename, bool dump_raw) {
    std::ofstream file_stream(filename);
    if (!mem) {
        file_stream << "Empty" << std::endl;
        return;
    }

    // Reinterpret buffer to represent actual data layout
    auto actual_mem = mem->get_engine()->reinterpret_buffer(*mem, data_layout);

    auto mem_dt = actual_mem->get_layout().data_type;
    if (mem_dt == cldnn::data_types::f32) {
        dump<float>(actual_mem, stream, file_stream, dump_raw);
    } else if (mem_dt == cldnn::data_types::f16) {
        dump<ov::float16>(actual_mem, stream, file_stream, dump_raw);
    } else if (mem_dt == cldnn::data_types::bf16) {
        dump<ov::bfloat16>(actual_mem, stream, file_stream, dump_raw);
    } else if (mem_dt == cldnn::data_types::i64) {
        dump<int64_t>(actual_mem, stream, file_stream, dump_raw);
    } else if (mem_dt == cldnn::data_types::i32) {
        dump<int32_t>(actual_mem, stream, file_stream, dump_raw);
    } else if (mem_dt == cldnn::data_types::i8) {
        dump<int8_t>(actual_mem, stream, file_stream, dump_raw);
    } else if (mem_dt == cldnn::data_types::u8) {
        dump<uint8_t>(actual_mem, stream, file_stream, dump_raw);
    } else if (mem_dt == cldnn::data_types::f8e5m2) {
        dump<ov::float8_e5m2>(actual_mem, stream, file_stream, dump_raw);
    } else if (mem_dt == cldnn::data_types::f8e4m3) {
        dump<ov::float8_e4m3>(actual_mem, stream, file_stream, dump_raw);
    } else if (mem_dt == cldnn::data_types::f4e2m1) {
        dump<ov::float4_e2m1>(actual_mem, stream, file_stream, dump_raw);
    } else if (mem_dt == cldnn::data_types::f8e8m0) {
        dump<ov::float8_e8m0>(actual_mem, stream, file_stream, dump_raw);
    } else if (mem_dt == cldnn::data_types::boolean) {
        dump<uint8_t>(actual_mem, stream, file_stream, dump_raw);
    } else if (mem_dt == cldnn::data_types::i4 || mem_dt == cldnn::data_types::u4) {
        dump_i4u4(mem_dt, actual_mem, stream, file_stream, dump_raw);
    } else if (mem_dt == cldnn::data_types::u2) {
        // u2: 4 elements per byte, dump each 2-bit value
        auto&& size = actual_mem->get_layout().get_tensor();
        file_stream << "shape: " << size.to_string() << " ";
        file_stream << "(count: " << size.count()
                    << ", original format: " << cldnn::fmt_to_str(actual_mem->get_layout().format) << ")"
                    << (dump_raw ? " raw data" : "") << std::endl;
        if (size.count() == 0) {
            file_stream << "Empty buffer" << std::endl;
        } else if (!dump_raw) {
            // Non-raw mode would need layout/padding-aware indexing; not supported yet, same as dump_i4u4.
            GPU_DEBUG_COUT << " supports raw dump only" << std::endl;
        } else {
            mem_lock<uint8_t, mem_lock_type::read> lock(actual_mem, stream);
            auto* mem_ptr = lock.data();
            std::stringstream buffer;
            for (size_t i = 0; i < lock.size(); ++i) {
                uint8_t byte = mem_ptr[i];
                buffer << ((byte >> 0) & 0x3) << std::endl;
                buffer << ((byte >> 2) & 0x3) << std::endl;
                buffer << ((byte >> 4) & 0x3) << std::endl;
                buffer << ((byte >> 6) & 0x3) << std::endl;
            }
            file_stream << buffer.str();
        }
    } else
        GPU_DEBUG_COUT << "Dump for this data type is not supported: " << dt_to_str(mem_dt) << std::endl;
}

std::string get_file_path_for_binary_dump(cldnn::layout layout, const std::string& name, const std::string& dump_layers_path) {
    std::string filename;
    std::string data_type = ov::element::Type(layout.data_type).get_type_name();
    std::string format = layout.format.to_string();
    std::string tensor;
    auto dims = layout.get_dims();
    for (size_t r = 0; r < layout.get_rank(); r++) {
        tensor += ("_" + to_string(dims[r]));
    }

    std::string layer_name = get_name_for_dump(name);
    filename = dump_layers_path + layer_name + "__" + data_type + "_" + tensor + "__" + format + ".bin";
    return filename;
}

void dump_sincos_tensor(memory::ptr mem, const layout& data_layout, stream& stream, const std::string& head, const std::string& tail) {
    if (mem == nullptr) {
        GPU_DEBUG_COUT << " Sin/Cos dump: memory is nullptr for " << head << std::endl;
        return;
    }
    if (data_layout.data_padding) {
        GPU_DEBUG_COUT << " Sin/Cos dump: padded layout is not supported for " << head << std::endl;
        return;
    }
    std::string shape;
    for (const auto dim : data_layout.get_shape()) {
        shape += (shape.empty() ? "" : "x") + std::to_string(dim);
    }
    const std::string data_type = ov::element::Type(data_layout.data_type).get_type_name();
    const std::string filename = head + data_type + "__" + shape + tail;
    const size_t bytes = std::min(mem->size(), data_layout.bytes_count());
    mem_lock<char, mem_lock_type::read> lock(mem, stream);
    std::ofstream file(filename, std::ios::binary);
    if (!file) {
        GPU_DEBUG_COUT << "Sin/Cos dump: failed to open " << filename << std::endl;
        return;
    }
    file.write(lock.data(), static_cast<std::streamsize>(bytes));
}

// Saves input/output of each Sin/Cos activation execution as
// SINCOS__<seq>__p<program>_n<network>_i<iteration>__<sin|cos>__<src0|dst0>__<dtype>__<AxBxC>__<layer>.bin
void dump_sincos(const primitive_inst& inst, stream& stream, const std::string& dump_path, uint32_t prog_id, uint32_t net_id, int64_t iter) {
    if (inst.desc()->type != activation::type_id()) {
        return;
    }
    const auto func = std::static_pointer_cast<const activation>(inst.desc())->activation_function;
    if (func != activation_func::sin && func != activation_func::cos) {
        return;
    }

    static std::atomic<uint64_t> sincos_seq{0};
    std::ostringstream seq;
    seq << std::setw(8) << std::setfill('0') << sincos_seq++;
    const std::string prefix = dump_path + "SINCOS__" + seq.str() + "__p" + std::to_string(prog_id) + "_n" + std::to_string(net_id) + "_i" + std::to_string(iter) + "__" +
                               (func == activation_func::sin ? "sin" : "cos") + "__";
    const std::string suffix = "__" + get_name_for_dump(inst.id()) + ".bin";

    stream.finish();  // Wait for stream completion before reading Sin/Cos buffers
    auto dep = inst.dependencies().at(0);
    dump_sincos_tensor(inst.dep_memory_ptr(0), dep.first->get_output_layout(dep.second), stream, prefix + "src0__", suffix);
    dump_sincos_tensor(inst.output_memory_ptr(0), inst.get_output_layout(0), stream, prefix + "dst0__", suffix);
}

bool is_target_iteration(int64_t iteration, const std::set<int64_t> dump_iteration) {
    if (iteration < 0) {
        return true;
    }

    if (dump_iteration.empty()) {
        return true;
    }

    return dump_iteration.find(iteration) != std::end(dump_iteration);
}

std::string get_matched_from_filelist(const std::vector<std::string>& file_names, std::string pattern) {
    for (const auto& file : file_names) {
        auto found = file.find(pattern);
        if (found != std::string::npos) {
            return file;
        }
    }

    return std::string();
}

bool is_layer_name_matched(const std::string& layer_name, const std::string& pattern) {
    auto upper_layer_name = std::string(layer_name.length(), '\0');
    std::transform(layer_name.begin(), layer_name.end(), upper_layer_name.begin(), ::toupper);
    auto upper_pattern = std::string(pattern.length(), '\0');
    std::transform(pattern.begin(), pattern.end(), upper_pattern.begin(), ::toupper);

    // Check pattern from exec_graph
    size_t pos = upper_layer_name.find(':');
    auto upper_exec_graph_name = upper_layer_name.substr(pos + 1, upper_layer_name.size());
    if (upper_exec_graph_name == upper_pattern) {
        return true;
    }

    // Check pattern with regular expression
    std::regex re(upper_pattern);
    return std::regex_match(upper_layer_name, re);
}

bool is_layer_for_dumping(const ExecutionConfig& config, const std::string& layer_name) {
    const auto& dump_layers = config.get_dump_layer_names();
    if (dump_layers.empty()) {
        return true;
    }

    auto iter = std::find_if(dump_layers.begin(), dump_layers.end(), [&](const std::string& dl) {
        return is_layer_name_matched(layer_name, dl);
    });
    return (iter != dump_layers.end());
}

std::vector<std::string> get_filenames_for_matched_layer_loading_binaries(const ExecutionConfig& config, const std::string& id) {
    std::vector<std::string> file_names;
    if (config.get_load_dump_raw_binary().empty()) {
        return file_names;
    }

    for (const auto& load_layer : config.get_load_dump_raw_binary()) {
        size_t file = load_layer.rfind(":");
        if (file != std::string::npos) {
            if (id == load_layer.substr(0, file)) {
                auto file_name_str = load_layer.substr(file + 1);
                size_t head = 0;
                size_t found = 0;
                do {
                    found = file_name_str.find(",", head);
                    if (found != std::string::npos) {
                        file_names.push_back(file_name_str.substr(head, (found - head)));
                    } else {
                        file_names.push_back(file_name_str.substr(head));
                    }

                    head = found + 1;
                    GPU_DEBUG_LOG << " Layer name loading raw dump : " << load_layer.substr(0, file) << " / the dump file : " << file_names.back() << std::endl;
                } while (found != std::string::npos);

                return file_names;
            }
        }
    }

    return file_names;
}

}  // namespace

NodeDebugHelper::NodeDebugHelper(const primitive_inst& inst)
    : m_inst(inst),
      m_stream(inst.get_network().get_stream()),
      m_network(inst.get_network()),
      m_program(inst.get_network().get_program().get()),
      m_iter(m_network.iteration) {
    const auto& config = m_network.get_config();
    // Load binary dump for input layers
    if (!config.get_load_dump_raw_binary().empty()) {
        const std::string layer_name = m_inst.id();
        auto files = get_filenames_for_matched_layer_loading_binaries(config, layer_name);
        if (!files.empty()) {
            m_stream.finish();  // Wait for stream completion before buffer assignment
            if (m_inst.is_input()) {
                // Loading binary dumps for output tensors of input-layers : only one output exists or index(dstN) exists
                auto dump_file = get_matched_from_filelist(files, "_dst0__");
                OPENVINO_ASSERT((files.size() == 1 || !dump_file.empty()), "Unexpected binary dump for input layer");

                OPENVINO_ASSERT(files.size() == m_inst.outputs_memory_count(), "Mismatch dump file count");

                for (size_t i = 0; i < m_inst.outputs_memory_count(); i++) {
                    auto dump_file = files[0];
                    if (files.size() > 1 || m_inst.outputs_memory_count() != 1) {
                        std::string pattern = "_dst" + std::to_string(i) + "__";
                        dump_file = get_matched_from_filelist(files, pattern);
                    }
                    OPENVINO_ASSERT((!dump_file.empty()), "Could not find expected pattern '_dst[N]__' for binary dump");
                    GPU_DEBUG_COUT << " Load binary dump : " << dump_file << " for " << layer_name << std::endl;

                    std::vector<uint8_t> bin = ov::util::load_binary(dump_file);
                    OPENVINO_ASSERT(!bin.empty(), "Failure loading binary from OV_LOAD_DUMP_RAW_BINARY : " + dump_file);

                    auto output_mem = m_inst.output_memory_ptr(i);
                    OPENVINO_ASSERT(output_mem->size() == bin.size(),
                                    "memory size mis-match for OV_LOAD_DUMP_RAW_BINARY : " + layer_name +
                                        "\n Expected size : " + to_string(output_mem->size()) + ", Binary : " + to_string(bin.size()));

                    output_mem->copy_from(m_stream, static_cast<void*>(bin.data()), true);
                }
            } else {
                auto check_dst = get_matched_from_filelist(files, "_dst0__");
                OPENVINO_ASSERT(check_dst.empty(), "Expected to load binaries for inputs of " + layer_name);

                // Loading input tensors for any layer
                auto dump_file = get_matched_from_filelist(files, "_src0__");
                OPENVINO_ASSERT(!dump_file.empty(), "Could not find expected pattern '_src[N]__' for binary dump input : " + layer_name);

                for (size_t i = 0; i < m_inst.dependencies().size(); i++) {
                    auto dump_file = files[0];
                    if (files.size() > 1 || m_inst.dependencies().size() != 1) {
                        std::string pattern = "_src" + std::to_string(i) + "__";
                        dump_file = get_matched_from_filelist(files, pattern);
                    }
                    if (dump_file.empty()) {
                        GPU_DEBUG_COUT << " Skip loading for  input(" << i << ") of " << layer_name << std::endl;
                        continue;
                    }
                    OPENVINO_ASSERT((!dump_file.empty()), "Could not find expected pattern '_src[N]__' for binary dump input");
                    GPU_DEBUG_COUT << " Load binary dump : " << dump_file << " for input(" << i << ") of " << layer_name << std::endl;

                    std::vector<uint8_t> bin = ov::util::load_binary(dump_file);
                    OPENVINO_ASSERT(!bin.empty(), "Failure loading binary from OV_LOAD_DUMP_RAW_BINARY : " + dump_file);

                    auto input_mem = m_inst.dep_memory_ptr(i);
                    if (input_mem->size() != bin.size()) {
                        std::cout << "WARNING: memory size mis-match for OV_LOAD_DUMP_RAW_BINARY : " + layer_name << "  " << input_mem->size() << " / "
                                  << bin.size() << std::endl;
                        bin.resize(input_mem->size());
                    }

                    input_mem->copy_from(m_stream, static_cast<void*>(bin.data()), true);
                }
            }
        }
    }

    // Dump input buffers of 'inst'
    if (!config.get_dump_tensors_path().empty()) {
        const std::string& layer_name = inst.id();

        if (is_target_iteration(m_iter, config.get_dump_iterations()) && config.get_dump_tensors() != ov::intel_gpu::DumpTensors::out &&
            is_layer_for_dumping(config, layer_name)) {
            m_stream.finish();  // Wait for stream completion before dumping input buffers
            std::string debug_str_for_bin_load = " Command for loading : OV_LOAD_DUMP_RAW_BINARY=\"" + layer_name + ":";
            for (size_t i = 0; i < m_inst.dependencies().size(); i++) {
                std::string name = get_file_prefix() + "_src" + std::to_string(i);
                auto input_mem = m_inst.dep_memory_ptr(i);
                if (input_mem == nullptr) {
                    GPU_DEBUG_COUT << " input_mem_" << i << " is nullptr. Nothing to dump." << std::endl;
                    continue;
                }

                auto dep = m_inst.dependencies().at(i);
                auto input_layout = dep.first->get_output_layout(dep.second);
                if (config.get_dump_tensors_format() == ov::intel_gpu::DumpFormat::binary) {
                    // Binary dump : raw
                    auto filename = get_file_path_for_binary_dump(input_layout, name, config.get_dump_tensors_path());

                    mem_lock<char, mem_lock_type::read> lock(input_mem, m_stream);
                    ov::util::save_binary(ov::util::make_path(filename), lock.data(), input_mem->size());
                    GPU_DEBUG_COUT << " Dump layer src : " << layer_name << " to " << filename << std::endl;
                    debug_str_for_bin_load += (filename + ",");
                } else {
                    const bool dump_raw = config.get_dump_tensors_format() == ov::intel_gpu::DumpFormat::text_raw;
                    GPU_DEBUG_COUT << " Dump " << (dump_raw ? "raw " : "") << name << std::endl;
                    auto filename = config.get_dump_tensors_path() + get_name_for_dump(name) + ".txt";
                    log_memory_to_file(input_mem, input_layout, m_stream, filename, dump_raw);
                }
            }

            if (config.get_dump_tensors_format() == ov::intel_gpu::DumpFormat::binary && !inst.is_input()) {
                debug_str_for_bin_load[debug_str_for_bin_load.size() - 1] = '\"';
                GPU_DEBUG_COUT << debug_str_for_bin_load << std::endl;
            }
        }
    }
}

NodeDebugHelper::~NodeDebugHelper() {
    const auto& config = m_network.get_config();

    // Dump before output validation, which may throw on detection
    if (!config.get_dump_sincos_path().empty()) {
        dump_sincos(m_inst, m_stream, config.get_dump_sincos_path(), (m_program != nullptr) ? m_program->get_id() : 0, m_network.get_id(), m_iter);
    }

    if (config.get_validate_output_buffer() && !m_network.is_internal()) {
        const bool throw_for_error = config.get_validate_output_buffer() >= 2;
        m_stream.finish();  // Wait for stream completion before checking output buffers
        for (size_t i = 0; i < m_inst.outputs_memory_count(); i++) {
            auto output_mem = m_inst.output_memory_ptr(i);
            std::string info = m_inst.id() + "(" + std::to_string(i) + ") at iteration " + std::to_string(m_network.get_current_iteration_num());
            validate_data_range(output_mem, m_stream, m_inst.get_output_layout(i), info, throw_for_error);
        }

        // FP16 mantissa loss early warning for Sin/Cos activation inputs
        if (m_inst.desc()->type == activation::type_id()) {
            auto act_desc = std::static_pointer_cast<const activation>(m_inst.desc());
            if (act_desc->activation_function == activation_func::sin || act_desc->activation_function == activation_func::cos) {
                auto input_mem = m_inst.dep_memory_ptr(0);
                auto dep = m_inst.dependencies().at(0);
                auto input_layout = dep.first->get_output_layout(dep.second);
                if (input_layout.data_type == cldnn::data_types::f16) {
                    std::string input_info = m_inst.id() + " (sincos_input) at iteration " + std::to_string(m_network.get_current_iteration_num());
                    auto [val_min, val_max] = validate_data_range(input_mem, m_stream, input_layout, input_info, throw_for_error);
                    float abs_max = std::max(std::abs(val_min), std::abs(val_max));
                    constexpr float threshold = 1024.0F;
                    if (abs_max >= threshold) {
                        GPU_DEBUG_COUT << "[VALIDATE_OUTPUT_BUFFER: WARNING] *** FP16 MANTISSA LOSS WARNING *** : " << m_inst.id() << " input max(abs)=" << abs_max << " (threshold=" << threshold
                                       << ")" << " — Sin/Cos output will lose fractional precision" << std::endl;
                        if (throw_for_error) {
                            OPENVINO_THROW("FP16 mantissa loss warning: " + m_inst.id() + " input max(abs)=" + std::to_string(abs_max) + " (threshold=" + std::to_string(threshold) + ") — Sin/Cos output will lose fractional precision");
                        }
                    }
                }
            }
        }
    }

    // Dump output buffers of 'inst'
    if (!config.get_dump_tensors_path().empty()) {
        const std::string layer_name = m_inst.id();

        if (is_target_iteration(m_iter, config.get_dump_iterations()) && config.get_dump_tensors() != ov::intel_gpu::DumpTensors::in &&
            is_layer_for_dumping(config, layer_name)) {
            m_stream.finish();  // Wait for stream completion before dumping output buffers
            std::string debug_str_for_bin_load = " Command for loading : OV_LOAD_DUMP_RAW_BINARY=\"" + layer_name + ":";
            for (size_t i = 0; i < m_inst.outputs_memory_count(); i++) {
                std::string name = get_file_prefix() + "_dst" + std::to_string(i);
                auto output_mem = m_inst.output_memory_ptr(i);
                if (output_mem == nullptr) {
                    GPU_DEBUG_COUT << " output_mem is nullptr. Nothing to dump." << std::endl;
                    continue;
                }

                if (config.get_dump_tensors_format() == ov::intel_gpu::DumpFormat::binary) {
                    // Binary dump : raw
                    auto output_layout = m_inst.get_output_layout(i);
                    auto filename = get_file_path_for_binary_dump(output_layout, name, config.get_dump_tensors_path());

                    mem_lock<char, mem_lock_type::read> lock(output_mem, m_stream);
                    ov::util::save_binary(ov::util::make_path(filename), lock.data(), output_mem->size());
                    GPU_DEBUG_COUT << " Dump layer dst : " << layer_name << " to " << filename << std::endl;
                    debug_str_for_bin_load += (filename + ",");
                } else {
                    const bool dump_raw = config.get_dump_tensors_format() == ov::intel_gpu::DumpFormat::text_raw;
                    GPU_DEBUG_COUT << " Dump " << (dump_raw ? "raw " : "") << name << std::endl;
                    auto filename = config.get_dump_tensors_path() + get_name_for_dump(name) + ".txt";
                    // Text dump
                    log_memory_to_file(output_mem, m_inst.get_output_layout(i), m_stream, filename, dump_raw);
                }
            }
            for (size_t i = 0; i < m_inst.get_intermediates_memories().size(); i++) {
                std::string name = get_file_prefix() + "_intermediates_" + std::to_string(i);
                auto output_mem = m_inst.get_intermediates_memories()[i];
                if (output_mem == nullptr || output_mem->size() == 0) {
                    GPU_DEBUG_COUT << " intermediates_mem is nullptr. Nothing to dump." << std::endl;
                    continue;
                }

                const auto& output_layout = output_mem->get_layout();
                if (config.get_dump_tensors_format() == ov::intel_gpu::DumpFormat::binary) {
                    // Binary dump : raw
                    auto filename = get_file_path_for_binary_dump(output_layout, name, config.get_dump_tensors_path());

                    mem_lock<char, mem_lock_type::read> lock(output_mem, m_stream);
                    ov::util::save_binary(ov::util::make_path(filename), lock.data(), output_mem->size());
                    GPU_DEBUG_COUT << " Dump layer dst : " << layer_name << " to " << filename << std::endl;
                    debug_str_for_bin_load += (filename + ",");
                } else {
                    const bool dump_raw = config.get_dump_tensors_format() == ov::intel_gpu::DumpFormat::text_raw;
                    GPU_DEBUG_COUT << " Dump " << (dump_raw ? "raw " : "") << name << std::endl;
                    auto filename = config.get_dump_tensors_path() + get_name_for_dump(name) + ".txt";
                    // Text dump
                    log_memory_to_file(output_mem, output_layout, m_stream, filename, dump_raw);
                }
            }

            if (config.get_dump_src_after_exec()) {
                for (size_t i = 0; i < m_inst.inputs_memory_count(); i++) {
                    std::string name = get_file_prefix() + "_updated_src_" + std::to_string(i);
                    auto output_mem = m_inst.input_memory_ptr(i);
                    if (output_mem == nullptr) {
                        GPU_DEBUG_COUT << " updated_input_mem is nullptr. Nothing to dump." << std::endl;
                        continue;
                    }

                    const auto& output_layout = m_inst.get_input_layout(i);
                    if (config.get_dump_tensors_format() == ov::intel_gpu::DumpFormat::binary) {
                        // Binary dump : raw
                        auto filename = get_file_path_for_binary_dump(output_layout, name, config.get_dump_tensors_path());

                        mem_lock<char, mem_lock_type::read> lock(output_mem, m_stream);
                        ov::util::save_binary(ov::util::make_path(filename), lock.data(), output_mem->size());
                        GPU_DEBUG_COUT << " Dump layer dst : " << layer_name << " to " << filename << std::endl;
                        debug_str_for_bin_load += (filename + ",");
                    } else {
                        const bool dump_raw = config.get_dump_tensors_format() == ov::intel_gpu::DumpFormat::text_raw;
                        GPU_DEBUG_COUT << " Dump " << (dump_raw ? "raw " : "") << name << std::endl;
                        auto filename = config.get_dump_tensors_path() + get_name_for_dump(name) + ".txt";
                        // Text dump
                        log_memory_to_file(output_mem, output_layout, m_stream, filename, dump_raw);
                    }
                }
            }

            if (config.get_dump_tensors_format() == ov::intel_gpu::DumpFormat::binary && m_inst.is_input()) {
                debug_str_for_bin_load[debug_str_for_bin_load.size() - 1] = '\"';
                GPU_DEBUG_COUT << debug_str_for_bin_load << std::endl;
                ;
            }
        }
    }
}

NetworkDebugHelper::NetworkDebugHelper(network& net) : m_network(net), m_iter(net.iteration) {
    if (m_network.get_config().get_network_marker()) {
        NetworkMarkerHelper::enqueue_start_marker(m_network);
    }

    auto net_id = m_network.get_id();
    const auto& config = m_network.get_config();
    if (config.get_dump_memory_pool()) {
        const auto& iters = config.get_dump_iterations();
        if (iters.empty() || iters.find(m_iter) != iters.end()) {
            GPU_DEBUG_COUT << "============================================================================" << std::endl;
            GPU_DEBUG_COUT << "Start network execution (net_id : " << net_id << ", iter :" << m_iter << ")" << std::endl;
            if (m_iter == 0 && net_id > 0) {
                dump_memory_pool(config.get_dump_memory_pool_path(), m_iter);
                GPU_DEBUG_COUT << "============================================================================" << std::endl;
            }
        }
    } else {
        GPU_DEBUG_TRACE << "============================================================================" << std::endl;
        GPU_DEBUG_TRACE << "Start network execution (net_id : " << net_id << ", iter :" << m_iter << ")" << std::endl;
    }

    if (config.get_list_layers()) {
        for (auto& inst : m_network._exec_order) {
            GPU_DEBUG_COUT << inst->id() << std::endl;
            if (inst->get_node().is_type<loop>()) {
                const auto& loop_node = inst->get_node().as<loop>();
                for (const auto& prim : loop_node.get_body_program()->get_processing_order()) {
                    GPU_DEBUG_COUT << "\t" << prim->id() << std::endl;
                }
            } else if (inst->get_node().is_type<condition>()) {
                const auto& cond_node = inst->get_node().as<condition>();
                GPU_DEBUG_COUT << "* Branch_True" << std::endl;
                for (const auto& prim : cond_node.get_branch_true().inner_program->get_processing_order()) {
                    GPU_DEBUG_COUT << "\t" << prim->id() << std::endl;
                }
                GPU_DEBUG_COUT << "* Branch_False" << std::endl;
                for (const auto& prim : cond_node.get_branch_false().inner_program->get_processing_order()) {
                    GPU_DEBUG_COUT << "\t" << prim->id() << std::endl;
                }
            }
        }
        if (!m_network.is_internal()) {
            exit(0);
        }
    }
}

static void print_alloc_trace_summary(network& net, const std::unordered_set<size_t>& live_uids) {
    auto& pool = net.get_memory_pool();
    const auto net_id = net.get_id();
    if (!pool.consume_alloc_trace_changes(net_id)) {
        return;
    }
    const auto sum = pool.get_alloc_trace_summary(net_id);
    auto mb = [](uint64_t b) {
        return std::to_string(static_cast<double>(b) / (1024 * 1024)) + " MB";
    };
    GPU_DEBUG_COUT << "------------------------------------------------------------------------" << std::endl;
    GPU_DEBUG_COUT << "Allocation trace: off-pool by category (net_id:" << net_id << ")" << std::endl;
    for (size_t i = 0; i < static_cast<size_t>(alloc_category::count_); ++i) {
        const auto c = static_cast<alloc_category>(i);
        const auto& e = sum.at(c);
        if (e.count == 0) {
            continue;
        }
        GPU_DEBUG_COUT << " * " << std::left << std::setw(22) << to_string(c) << ": count=" << std::setw(6) << e.count << " bytes=" << e.bytes << " ("
                       << mb(e.bytes) << ")" << std::right << std::endl;
    }
    if (sum.dropped_records) {
        GPU_DEBUG_COUT << " Dropped per-allocation records (cap reached): " << sum.dropped_records << std::endl;
    }
    // Caveats: (1) the network output share is relative to cumulative allocated bytes, not to the peak; (2) "foreign user records" below
    // is not the F18 same-block probe; (3) `pooled` is over-counted when the pool itself falls back to direct allocation (image formats,
    // disable_memory_reuse); (4) dynamic kv dependencies (can_share_buffer(false) in prepare_buffer_fusing) may show up as sum_root.
    GPU_DEBUG_COUT << " Total allocations       : count=" << sum.total_count << " bytes=" << sum.total_bytes << " (" << mb(sum.total_bytes) << ")" << std::endl;
    GPU_DEBUG_COUT << " Off-pool total          : bytes=" << sum.off_pool_bytes() << " (" << mb(sum.off_pool_bytes()) << ")" << std::endl;
    GPU_DEBUG_COUT << " Multi-output nodes      : " << sum.multi_output_node_uids.size() << ", idx>0 outputs: count=" << sum.non_first_port_count
                   << " bytes=" << sum.non_first_port_bytes << std::endl;
    // Scope: only buffers allocated through primitive_inst::allocate_output / allocate_internal_buffer are traced. Output buffers provided by the
    // plugin (set_output_memory / OutputMemoryBlock, e.g. logits) are not allocations of the network, so they are 0 here by design; see the
    // "external" bucket and "network output (held)" of the held-bytes snapshot. Same for variable memory and beam tables that kv_cache impls or
    // the plugin allocate themselves: the snapshot "variable" bucket can exceed the kv_variable trace bytes.
    GPU_DEBUG_COUT << " Network output bytes    : " << sum.network_output_bytes << " ("
                   << (sum.total_bytes ? 100.0 * static_cast<double>(sum.network_output_bytes) / static_cast<double>(sum.total_bytes) : 0.0)
                   << "% of allocated bytes; network-allocated outputs only, plugin-provided outputs are in the held snapshot)" << std::endl;
    // Pool consistency probes: same uid on several records (F18 probe) and foreign users (user uid that is not a primitive of this network).
    // This does NOT detect P1-L1/L2 style leaks: their stale users are still live nodes; those are guarded by concat_holder_pool_leak tests B0-T1/T2.
    std::unordered_map<size_t, size_t> per_uid;
    size_t foreign = 0;
    for (auto uid : pool.get_all_user_uids(net_id)) {
        per_uid[uid]++;
        if (live_uids.find(uid) == live_uids.end()) {
            foreign++;
        }
    }
    size_t multi_record_uids = 0;
    for (const auto& kv : per_uid) {
        multi_record_uids += kv.second > 1 ? 1 : 0;
    }
    GPU_DEBUG_COUT << " Pool: users on >1 records: " << multi_record_uids << ", foreign user records (uid not a primitive of this network): " << foreign << std::endl;
    GPU_DEBUG_COUT << "------------------------------------------------------------------------" << std::endl;
}

// Digest of the last printed snapshot per network (print only on changes); kept here, not in network.
static std::unordered_map<const network*, uint64_t> g_last_held_digest;
static std::mutex g_last_held_digest_mutex;

static void print_held_bytes_snapshot(network& net) {
    const auto snap = net.get_held_bytes_snapshot();
    const uint64_t digest = snap.total_bytes * 1000003u + snap.total_blocks * 31u + snap.pooled.bytes * 7u + snap.ghost.bytes * 13u;
    {
        std::lock_guard<std::mutex> lock(g_last_held_digest_mutex);
        auto& last = g_last_held_digest[&net];
        if (digest == last) {
            return;
        }
        last = digest;
    }
    auto mb = [](uint64_t b) {
        return std::to_string(static_cast<double>(b) / (1024 * 1024)) + " MB";
    };
    auto line = [&](const char* name, const held_bytes_snapshot::entry& e) {
        if (e.blocks) {
            GPU_DEBUG_COUT << " * " << std::left << std::setw(22) << name << ": blocks=" << std::setw(6) << e.blocks << " bytes=" << e.bytes << " ("
                           << mb(e.bytes) << ")" << std::right << std::endl;
        }
    };
    GPU_DEBUG_COUT << "------------------------------------------------------------------------" << std::endl;
    GPU_DEBUG_COUT << "Held bytes snapshot (net_id:" << net.get_id() << ", unique buffers by handle)" << std::endl;
    line("pooled (per block)", snap.pooled);
    // ghost detection limit: a leaked pool block is visible here only if no live node references it; if a live node shares the block it is
    // shown as pooled, so P1-L1/L2 style leaks (stale user record on a block still held by another node) are NOT detected by this line;
    // those are guarded by the concat_holder_pool_leak tests B0-T1/B0-T2.
    // always printed (also when 0) so that the manual gate "ghost == 0" is checkable from the log
    GPU_DEBUG_COUT << " * " << std::left << std::setw(22) << "ghost (unreferenced)" << ": blocks=" << std::setw(6) << snap.ghost.blocks << " bytes=" << snap.ghost.bytes
                   << " (" << mb(snap.ghost.bytes) << ")" << std::right << std::endl;
    line("constant", snap.constant);
    line("external", snap.external);
    line("variable", snap.variable);
    for (size_t i = 0; i < static_cast<size_t>(alloc_category::count_); ++i) {
        line((std::string("off-pool:") + to_string(static_cast<alloc_category>(i))).c_str(), snap.off_pool[i]);
    }
    GPU_DEBUG_COUT << " total_held               : blocks=" << snap.total_blocks << " bytes=" << snap.total_bytes << " (" << mb(snap.total_bytes) << ")" << std::endl;
    GPU_DEBUG_COUT << " network output (held)    : bytes=" << snap.network_output_bytes << " ("
                   << (snap.total_bytes ? 100.0 * static_cast<double>(snap.network_output_bytes) / static_cast<double>(snap.total_bytes) : 0.0)
                   << "% of held bytes)" << std::endl;
    // Reconciliation with the engine counters, same allocation type on both sides. The engine counters are process-wide, so not_in_snapshot may
    // include: other networks, the weights reorder cache, shape_info sub-buffers, plugin-owned variable memory, user-side buffers and any
    // buffer that is not referenced by outputs/intermediates (e.g. pool blocks without a live referencing node are in the snapshot as ghost).
    for (const auto t : {allocation_type::usm_device, allocation_type::cl_mem}) {
        uint64_t snap_t = 0;
        for (const auto& b : snap.buffers) {
            snap_t += b.type == t ? b.bytes : 0;
        }
        const int64_t engine_t = static_cast<int64_t>(net.get_engine().get_used_device_memory(t));
        GPU_DEBUG_COUT << " reconciliation " << std::left << std::setw(10) << (t == allocation_type::usm_device ? "usm_device" : "cl_mem") << std::right
                       << ": engine=" << engine_t << " snapshot=" << snap_t << " not_in_snapshot(process-wide)=" << (engine_t - static_cast<int64_t>(snap_t))
                       << std::endl;
    }
    GPU_DEBUG_COUT << "------------------------------------------------------------------------" << std::endl;
    if (net.get_program()->get_config().get_dump_alloc_trace() > 1) {
        // Joinable with "[alloc_trace] ... uid=<uid> port=<idx>|ibuf=<idx> bytes=" records by (uid, port|ibuf).
        for (const auto& b : snap.buffers) {
            GPU_DEBUG_COUT << "[held_buf] net=" << net.get_id() << " bucket=" << b.bucket << " owner=" << (b.owner.empty() ? "n/a" : b.owner)
                           << " uid=" << b.owner_uid << (b.owner_intermediate ? " ibuf=" : " port=") << b.owner_port
                           << " type=" << (b.owner_type.empty() ? "n/a" : b.owner_type) << " bytes=" << b.bytes << " layout_bytes="
                           << (b.layout_bytes < 0 ? std::string("n/a") : std::to_string(b.layout_bytes)) << " handle=" << b.handle << std::endl;
        }
    }
    GPU_DEBUG_COUT << "------------------------------------------------------------------------" << std::endl;
}

NetworkDebugHelper::~NetworkDebugHelper() {
    auto* prog = m_network.get_program().get();
    auto net_id = m_network.get_id();
    const auto& config = prog->get_config();
    // print '-data_shape' option for benchmark_app
    if (config.get_print_input_data_shapes() || ov::intel_gpu::ExecutionConfig::get_verbose() >= 4) {
        std::stringstream data_shape_str;
        auto add_string = [&data_shape_str](std::string str) {
            data_shape_str << ((data_shape_str.rdbuf()->in_avail() == 0) ? " -data_shape " : ",") << str;
        };

        for (auto& inst : m_network._exec_order) {
            auto name = inst->id();
            auto pos = name.find(':');
            auto type = name.substr(0, pos);
            name.erase(0, pos + 1);
            if (inst->is_input() && type == "parameter") {
                add_string(name + inst->get_output_layout().get_partial_shape().to_string());
            }
        }

        GPU_DEBUG_COUT << "[program:" << std::setw(2) << ((prog != nullptr) ? prog->get_id() : 0) << "|network:" << std::setw(2) << net_id
                       << "|iter:" << std::setw(4) << m_iter << "] benchmark_app cmd: " << data_shape_str.str() << std::endl;
    }

    if (!config.get_dump_graphs_path().empty() && is_target_iteration(m_iter, config.get_dump_iterations())) {
        auto get_fixed_str = [](int64_t value, int length = 2) -> std::string {
            std::ostringstream ss;
            ss << std::setw(length) << std::setfill('0') << std::to_string(value);
            return ss.str();
        };
        std::string path = get_dir_path(m_network.get_config());
        if (!path.empty()) {
            std::ofstream ofs(path + "cldnn_program_exec_p" + get_fixed_str(prog->get_id()) + "_n" + get_fixed_str(net_id) + "_" + get_fixed_str(m_iter, 5) +
                              ".graph");
            dump_graph_init(ofs, *prog, [this](const primitive_id& id) -> std::shared_ptr<const primitive_inst> {
                return m_network.get_primitive(id);
            });
        }
    }

    if (config.get_dump_memory_pool()) {
        const auto& iters = config.get_dump_iterations();
        if (iters.empty() || iters.find(m_iter) != iters.end()) {
            dump_memory_pool(config.get_dump_memory_pool_path(), m_iter);
            GPU_DEBUG_COUT << "============================================================================" << std::endl;
        }
    }

    if (config.get_dump_alloc_trace()) {
        std::unordered_set<size_t> live_uids;
        for (const auto& prim : m_network._primitives) {
            live_uids.insert(prim.second->get_node().get_unique_id());
        }
        print_alloc_trace_summary(m_network, live_uids);
        try {
            print_held_bytes_snapshot(m_network);
        } catch (const std::exception& e) {
            // statistics must never break execution (and a destructor must not throw)
            GPU_DEBUG_COUT << "[held snapshot] failed: " << e.what() << std::endl;
        } catch (...) {
        }
    }

    if (m_network.get_config().get_network_marker()) {
        NetworkMarkerHelper::enqueue_finish_marker(m_network);
    }

    m_network.iteration++;
}

void NetworkDebugHelper::dump_memory_pool(std::string dump_path, int64_t curr_iter) const {
    auto* prog = m_network.get_program().get();
    const auto& config = prog->get_config();

    // Dump detailed entries in memory pool
    if (config.get_dump_memory_pool() > 1) {
        m_network.get_memory_pool().dump(m_network.get_id(), curr_iter, dump_path);
    }

    auto get_constants_mem_size = [&](allocation_type type) -> size_t {
        size_t mem_size = 0;
        for (auto& prim : m_network._primitives) {
            if (prim.second->get_node().is_constant()) {
                for (size_t i = 0; i < prim.second->outputs_memory_count(); i++) {
                    if (prim.second->output_memory_ptr(i)->get_allocation_type() == type) {
                        mem_size += prim.second->output_memory_ptr(i)->size();
                    }
                }
            }
        }
        return mem_size;
    };
    auto get_variables_mem_size = [&](allocation_type type) -> size_t {
        size_t mem_size = 0;
        for (const auto& var : m_network.get_variables()) {
            if (var.second->get_memory() && var.second->get_memory()->get_allocation_type() == type) {
                mem_size += var.second->get_actual_mem_size();
            }
        }
        return mem_size;
    };
    auto get_parameters_mem_size = [&]() -> size_t {
        size_t mem_size = 0;
        for (auto& prim : m_network._inputs) {
            for (size_t i = 0; i < prim->outputs_memory_count(); i++) {
                auto mem = prim->output_memory_ptr(i);
                if (mem) {
                    mem_size += mem->size();
                }
            }
        }
        return mem_size;
    };
    auto get_mb_size = [&](int64_t size) -> std::string {
        if (size == 0) {
            return "0 MB";
        }
        return std::to_string(static_cast<float>(size) / (1024 * 1024)) + " MB";
    };
    int64_t usm_host_const_mem_size = get_constants_mem_size(allocation_type::usm_host);
    int64_t usm_device_const_mem_size = get_constants_mem_size(allocation_type::usm_device);
    int64_t usm_host_var_mem_size = get_variables_mem_size(allocation_type::usm_host);
    int64_t usm_device_var_mem_size = get_variables_mem_size(allocation_type::usm_device);
    int64_t param_mem_size = get_parameters_mem_size();
    int64_t host_mem_size = m_network.get_engine().get_used_device_memory(allocation_type::usm_host);
    int64_t device_mem_size = m_network.get_engine().get_used_device_memory(allocation_type::usm_device);
    int64_t usm_host_mem_pool_size = m_network.get_memory_pool().get_total_mem_pool_size(allocation_type::usm_host);
    int64_t usm_host_etc_size = host_mem_size - usm_host_mem_pool_size - usm_host_const_mem_size - usm_host_var_mem_size;
    int64_t usm_device_mem_pool_size = m_network.get_memory_pool().get_total_mem_pool_size(allocation_type::usm_device);
    int64_t usm_device_etc_size = device_mem_size - usm_device_mem_pool_size - usm_device_const_mem_size - usm_device_var_mem_size;
    GPU_DEBUG_COUT << "------------------------------------------------------------------------" << std::endl;
    GPU_DEBUG_COUT << "Memory statistics for (net_id:" << m_network.get_id() << ", iter:" << curr_iter << ")" << std::endl;
    GPU_DEBUG_COUT << " * Parameter             : " << get_mb_size(param_mem_size) << std::endl;
    GPU_DEBUG_COUT << " Total host mem size     : " << get_mb_size(host_mem_size) << std::endl;
    GPU_DEBUG_COUT << " * Memory pool @ host    : " << get_mb_size(usm_host_mem_pool_size) << std::endl;
    GPU_DEBUG_COUT << " * Constant @ host       : " << get_mb_size(usm_host_const_mem_size) << std::endl;
    GPU_DEBUG_COUT << " * Variable @ host       : " << get_mb_size(usm_host_var_mem_size) << std::endl;
    GPU_DEBUG_COUT << " * ETC @ host            : " << get_mb_size(usm_host_etc_size) << std::endl;
    GPU_DEBUG_COUT << " Total device mem size   : " << get_mb_size(device_mem_size) << std::endl;
    GPU_DEBUG_COUT << " * Memory pool @ device  : " << get_mb_size(usm_device_mem_pool_size) << std::endl;
    GPU_DEBUG_COUT << " * Constant @ device     : " << get_mb_size(usm_device_const_mem_size) << std::endl;
    GPU_DEBUG_COUT << " * Variable @ device     : " << get_mb_size(usm_device_var_mem_size) << std::endl;
    GPU_DEBUG_COUT << " * ETC @ device          : " << get_mb_size(usm_device_etc_size) << std::endl;
    GPU_DEBUG_COUT << "------------------------------------------------------------------------" << std::endl;
}

// --- NetworkMarkerHelper ---

std::mutex NetworkMarkerHelper::_mutex;
std::unordered_map<std::string, kernel::ptr> NetworkMarkerHelper::_compiled_kernels;

kernel::ptr NetworkMarkerHelper::get_or_compile_marker(network& net, const std::string& kernel_name) {
    std::lock_guard<std::mutex> lock(_mutex);
    auto it = _compiled_kernels.find(kernel_name);
    if (it != _compiled_kernels.end()) {
        return it->second;
    }

    auto kernel_src = std::make_shared<kernel_string>();
    kernel_src->str = "__kernel void " + kernel_name + "() {}";
    kernel_src->entry_point = kernel_name;

    kernel_impl_params dummy_params;
    auto& cache = net.get_program()->get_kernels_cache();
    auto compiled = cache.compile(dummy_params, {kernel_src});
    auto kptr = compiled[dummy_params][0].first;
    _compiled_kernels[kernel_name] = kptr;
    return kptr;
}

void NetworkMarkerHelper::enqueue_start_marker(network& net) {
    auto name = "network_marker_start_p" + std::to_string(net.get_program()->get_id()) + "_n" + std::to_string(net.get_id());
    auto kptr = get_or_compile_marker(net, name);

    auto iter = static_cast<size_t>(net.get_current_iteration_num()) + 1;
    kernel_arguments_desc args_desc;
    args_desc.workGroups.global = {iter, 1, 1};
    args_desc.workGroups.local = {iter, 1, 1};
    kernel_arguments_data args_data;
    net.get_stream().enqueue_kernel(*kptr, args_desc, args_data, {});
}

void NetworkMarkerHelper::enqueue_finish_marker(network& net) {
    auto name = "network_marker_finish_p" + std::to_string(net.get_program()->get_id()) + "_n" + std::to_string(net.get_id());
    auto kptr = get_or_compile_marker(net, name);

    auto iter = static_cast<size_t>(net.get_current_iteration_num()) + 1;
    kernel_arguments_desc args_desc;
    args_desc.workGroups.global = {iter, 1, 1};
    args_desc.workGroups.local = {iter, 1, 1};
    kernel_arguments_data args_data;
    net.get_stream().enqueue_kernel(*kptr, args_desc, args_data, {});
}

}  // namespace cldnn

#endif  // GPU_DEBUG_CONFIG
