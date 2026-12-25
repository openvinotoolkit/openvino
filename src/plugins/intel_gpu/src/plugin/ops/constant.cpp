// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/constant.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <string>

#include "intel_gpu/op/convolution.hpp"
#include "intel_gpu/plugin/common_utils.hpp"
#include "intel_gpu/plugin/program_builder.hpp"
#include "intel_gpu/primitives/data.hpp"
#include "intel_gpu/runtime/debug_configuration.hpp"
#include "moe_offload_constant.hpp"
#include "openvino/core/weight_sharing_util.hpp"
#include "openvino/runtime/shared_buffer.hpp"
#include "openvino/util/common_util.hpp"
#include "openvino/op/bucketize.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convolution.hpp"
#include "openvino/op/deformable_convolution.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/gather_elements.hpp"
#include "openvino/op/gather_nd.hpp"
#include "openvino/op/group_conv.hpp"
#include "openvino/op/loop.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/moe.hpp"
#include "openvino/op/prelu.hpp"
#include "openvino/op/roi_align.hpp"
#include "openvino/op/roi_align_rotated.hpp"
#include "openvino/op/util/scatter_base.hpp"
#include "openvino/op/util/scatter_elements_update_base.hpp"
#include "openvino/op/util/scatter_nd_base.hpp"
#include "openvino/op/split.hpp"
#include "openvino/op/squared_difference.hpp"
#include "openvino/op/tensor_iterator.hpp"
#include "openvino/op/util/binary_elementwise_bitwise.hpp"
#include "openvino/op/util/op_types.hpp"
#include "openvino/op/variadic_split.hpp"
#include "openvino/util/memory.hpp"
#include "openvino/util/mmap_object.hpp"
#include "ov_ops/moe_compressed.hpp"

namespace ov::intel_gpu {

static cldnn::tensor getConstTensor(const ov::Shape constDims) {
    std::vector<ov::Dimension::value_type> shuffled_dims(constDims.size());

    // cldnn tensor c-tor expects constants be in a reversed order (x, y, z, w, u, v)
    for (size_t i = 0; i < constDims.size(); i++) {
        shuffled_dims[i] = TensorValue(constDims[i < 2 ? i : (constDims.size() - 1 - i)]);
    }
    cldnn::tensor constTensor;
    switch (constDims.size()) {
    case 8:
    case 7:
        constTensor = cldnn::tensor(shuffled_dims);
        break;
    case 6:
        constTensor = cldnn::tensor(TensorValue(constDims[0]),
                                    TensorValue(constDims[1]),
                                    TensorValue(constDims[5]),
                                    TensorValue(constDims[4]),
                                    TensorValue(constDims[3]),
                                    TensorValue(constDims[2]));
        break;
    case 5:
        constTensor = cldnn::tensor(TensorValue(constDims[0]),
                                    TensorValue(constDims[1]),
                                    TensorValue(constDims[4]),
                                    TensorValue(constDims[3]),
                                    TensorValue(constDims[2]));
        break;
    case 4:
        constTensor = cldnn::tensor(TensorValue(constDims[0]), TensorValue(constDims[1]), TensorValue(constDims[3]), TensorValue(constDims[2]));
        break;
    case 3:
        constTensor = cldnn::tensor(TensorValue(constDims[0]), TensorValue(constDims[1]), 1, TensorValue(constDims[2]));
        break;
    case 2:
        constTensor = cldnn::tensor(TensorValue(constDims[0]), TensorValue(constDims[1]), 1, 1);
        break;
    case 1:
        constTensor = cldnn::tensor(1, TensorValue(constDims[0]), 1, 1);
        break;
    case 0:
        constTensor = cldnn::tensor(1, 1, 1, 1);
        break;
    default:
        OPENVINO_THROW("Invalid constant blob dimensions");
    }
    return constTensor;
}

struct ConstProperties {
    bool needsBatchInterpretation;
};

// Copies host data to usm_device memory through the builder's usm_host staging buffer, in pieces of at most 64 MiB.
// The data may be a memory-mapped model file, which some drivers cannot copy to usm_device directly (DG2 on Windows:
// clEnqueueMemcpyINTEL returns CL_OUT_OF_RESOURCES).
static void upload_to_device(ProgramBuilder& p, cldnn::memory& dst, const char* src, size_t size) {
    constexpr size_t max_staging_bytes = 64 * 1024 * 1024;
    auto& stream = p.get_engine().get_service_stream();
    auto staging = p.get_constant_staging_buffer(std::min(size, max_staging_bytes));
    for (size_t offset = 0; offset < size;) {
        const size_t n = std::min(staging->size(), size - offset);
        std::memcpy(staging->buffer_ptr(), src + offset, n);
        dst.copy_from(stream, *staging, 0, offset, n, true);
        offset += n;
    }
}

// On an integrated GPU the device reads host memory directly, so a large constant that owns page-aligned data of the
// type the plugin uses can be wrapped as a read-only host buffer instead of being copied into a new allocation: the
// build then does not hold every weight twice. Ownership cannot be read from a Constant (one built over a caller's
// buffer looks the same, and the caller may free it after compilation), so only constants whose producer marks them
// with the "owned_host_memory" rt_info key are wrapped (the GGUF frontend marks the weights it allocates itself).
// Not wrapped (copied as before):
//  - views of a mapped model file (a weight-sharing source buffer): their pages are file-backed and can be evicted,
//    which the device cannot fault back in;
//  - constants that need a type conversion, feed a Convert (constant propagation folds those into new memory) or use
//    an image layout;
//  - unaligned data or sizes, and constants below 1 MiB (copying those costs little);
//  - constants of If/Loop/TensorIterator bodies, whose programs do not keep the source buffers alive;
//  - runtimes other than OpenCL (SYCL has no host-buffer import, Level Zero needs page-sized buffers), and models
//    compiled for weightless caching, which re-create the constants on import.
static bool can_wrap_host_constant(ProgramBuilder& p,
                                   const ov::op::v0::Constant& op,
                                   const cldnn::layout& layout,
                                   cldnn::data_types out_dtype,
                                   const char* data) {
    if (p.get_engine().get_device_info().dev_type != cldnn::device_type::integrated_gpu ||
        p.get_engine().runtime_type() != cldnn::runtime_types::ocl || p.is_inner_program() ||
        p.get_config().get_enable_weightless()) {
        return false;
    }
    const size_t bytes = layout.bytes_count();
    if (bytes < (size_t{1} << 20) || bytes % 64 != 0 || bytes != op.get_byte_size() || layout.format.is_image_2d()) {
        return false;
    }
    if (op.get_output_element_type(0) != ov::element::Type(out_dtype) ||
        reinterpret_cast<uintptr_t>(data) % static_cast<uintptr_t>(ov::util::get_system_page_size()) != 0) {
        return false;
    }
    if (op.get_rt_info().count("owned_host_memory") == 0 || weight_sharing::Extension::get_constant_source_buffer(op)) {
        return false;
    }
    const auto targets = op.output(0).get_target_inputs();
    return std::ranges::none_of(targets, [](const ov::Input<ov::Node>& t) {
        return ov::is_type<ov::op::v0::Convert>(t.get_node());
    });
}

static void create_data(ProgramBuilder& p, const ov::Shape& const_shape, const std::shared_ptr<ov::op::v0::Constant>& op, const ConstProperties& props) {
    cldnn::tensor constTensor = getConstTensor(const_shape);
    auto constFormat = cldnn::format::get_default_format(const_shape.size());

    if (props.needsBatchInterpretation) {
        constTensor.batch[0] = static_cast<ov::Dimension::value_type>(constTensor.count());
        constTensor.feature[0] = 1;
    }

    cldnn::data_types out_dtype = cldnn::element_type_to_data_type(op->get_output_element_type(0));
    cldnn::layout constLayout =
        p.use_new_shape_infer() ? cldnn::layout(const_shape, out_dtype, constFormat) : cldnn::layout(out_dtype, constFormat, constTensor);

    cldnn::primitive_id initialconstPrimID = layer_type_name_ID(op);
    cldnn::primitive_id constPrimID;
    const auto* data = op->get_data_ptr<char>();

    // Check whether this constant comes from a shared source buffer that may be used across devices.
    // The imported view may not own the underlying storage; though the actual backing buffer is not kept alive by the
    // weight-sharing context, the source buffer track held on the plugin side. That means each consumer must retain
    // a strong reference to the source buffer for as long as the imported constant may still be used.
    // ProgramBuilder registers each source buffer as a strong reference in its internal storage,
    // ensuring the buffer remains valid for the lifetime of the graph. Once the graph was created,
    // the instance of CompiledModel takes on the ownership of the buffer.
    // This ensures the validity of the buffer during the lifetime of the compiled model.
    std::shared_ptr<ov::AlignedBuffer> weight_sharing_constant_buffer_view;
    if (p.get_weight_sharing_ctx()) {
        // It's assumed that the constant is a shared constant with cross-device visibility if the model has
        // a weight sharing context and a valid source buffer and a constant id is registered in the weight sharing context.
        auto constant_source_id = weight_sharing::Extension::get_constant_source_id(*op);
        auto source_buffer = weight_sharing::Extension::get_constant_source_buffer(*op);
        if (source_buffer) {
            p.register_weight_sharing_source_buffer(source_buffer);
            auto constant_id = weight_sharing::Extension::get_constant_id(*op);
            weight_sharing_constant_buffer_view =
                weight_sharing::get_buffer(*p.get_weight_sharing_ctx(), constant_source_id, constant_id);
        }
    }
    const auto cache_key =
        std::make_tuple(data, const_shape, op->get_output_element_type(0), weight_sharing_constant_buffer_view != nullptr);

    auto bufIter = p.blobMemCache.find(cache_key);

    if (bufIter != p.blobMemCache.end()) {
        constPrimID = bufIter->second;
        p.primitive_ids[initialconstPrimID] = constPrimID;
        p.profiling_ids.push_back(initialconstPrimID);
    } else {
        cldnn::memory::ptr mem = nullptr;
        if (weight_sharing_constant_buffer_view) {
            mem = p.get_engine().create_hostbuffer(
                weight_sharing_constant_buffer_view->data(),
                ov::util::align_size_up(weight_sharing_constant_buffer_view->size(), ov::util::get_system_page_size()),
                cldnn::allocation_type::cl_mem,
                constLayout);
            p.add_primitive(*op, cldnn::data(initialconstPrimID, mem));
            p.blobMemCache[cache_key] = initialconstPrimID;
            constPrimID = initialconstPrimID;
            GPU_DEBUG_LOG << "[" << initialconstPrimID << ": import shared constant] imported shared constant: source ID: "
                          << weight_sharing::Extension::get_constant_source_id(*op)
                          << ", constant ID: " << weight_sharing::Extension::get_constant_id(*op)
                          << ", ptr: " << weight_sharing_constant_buffer_view->data()
                          << ", size: " << weight_sharing_constant_buffer_view->size()
                          << ", layout: " << constLayout.to_short_string() << std::endl;
            return;
        }
        if (can_wrap_host_constant(p, *op, constLayout, out_dtype, data)) {
            // The compiled model keeps the constant (and so the wrapped memory) alive.
            const size_t bytes = constLayout.bytes_count();
            auto holder = std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::op::v0::Constant>>>(const_cast<char*>(data), bytes, op);
            p.register_weight_sharing_source_buffer(holder);
            mem = p.get_engine().create_hostbuffer(const_cast<char*>(data), bytes, cldnn::allocation_type::cl_mem, constLayout);
            p.add_primitive(*op, cldnn::data(initialconstPrimID, mem));
            p.blobMemCache[cache_key] = initialconstPrimID;
            GPU_DEBUG_LOG << "[" << initialconstPrimID << ": constant] wrapped host memory (zero copy), " << bytes << " bytes" << std::endl;
            return;
        }
        auto partial_upload = try_prepare_partial_upload(p.get_engine(), p.get_config(), op, const_shape, out_dtype, constFormat, constLayout);

        if (partial_upload.enabled) {
            mem = partial_upload.memory;
        } else if (constLayout.bytes_count() > 0) {
            // Allocating in usm_device right away avoids holding a host copy of every constant until
            // program::transfer_memory_to_device() runs at the end of the build. Integrated GPUs keep the host
            // allocation: there the per-constant uploads and the host reads cost more compile time than they save.
            auto& engine = p.get_engine();
            const bool is_image = constLayout.format.is_image_2d();
            const bool is_dgpu = engine.get_device_info().dev_type == cldnn::device_type::discrete_gpu;
            const auto alloc_type = engine.keeps_constants_in_device_memory() && is_dgpu && !is_image
                                        ? cldnn::allocation_type::usm_device
                                        : engine.get_lockable_preferred_memory_allocation_type(is_image);
            mem = engine.allocate_memory(constLayout, alloc_type, false);
        } else {
            // In the case of empty const data with {0} shape, it has zero byte.
            // To avoid zero byte memory allocation issue, reinterpret one dimension memory to zero dimension memory.
            auto one_dim_layout = cldnn::layout(ov::PartialShape({1}), constLayout.data_type, constLayout.format);
            auto one_dim_mem = p.get_engine().allocate_memory(one_dim_layout, false);
            mem = p.get_engine().reinterpret_buffer(*one_dim_mem, constLayout);
        }

        GPU_DEBUG_LOG << "[" << initialconstPrimID << ": constant] layout: " << constLayout.to_short_string() << ", mem_ptr(" << mem << ", " << mem->size()
                      << " bytes)" << std::endl;

        if (!partial_upload.enabled) {
            auto& stream = p.get_engine().get_service_stream();
            auto bufSize = constLayout.bytes_count();
            auto upload_count = ov::shape_size(const_shape);

            // When the constant type is not supported by GPU plugin, the layout gets a supported type
            // instead. Convert the data in that case, otherwise just copy it.
            const auto src_et = op->get_output_element_type(0);
            const auto dst_et = ov::element::Type(out_dtype);
            if (mem->get_allocation_type() == cldnn::allocation_type::usm_device) {
                // A lock of usm_device memory would copy it to the host first, so upload it instead
                if (src_et == dst_et) {
                    upload_to_device(p, *mem, data, bufSize);
                } else {
                    std::vector<char> converted(bufSize);
                    convert_and_copy(data, src_et, converted.data(), dst_et, upload_count, constLayout);
                    upload_to_device(p, *mem, converted.data(), bufSize);
                }
            } else {
                cldnn::mem_lock<char> lock{mem, stream};
                auto* buf = lock.data();
                if (src_et == dst_et) {
                    std::memcpy(&buf[0], &data[0], bufSize);
                } else {
                    convert_and_copy(data, src_et, buf, dst_et, upload_count, constLayout);
                }
            }
        }
        ov::wsh::Extension::hint_evict(*op);
        auto data_prim = cldnn::data(initialconstPrimID, mem, partial_upload.enabled);
        p.add_primitive(*op, data_prim);
        p.blobMemCache[cache_key] = initialconstPrimID;
        constPrimID = initialconstPrimID;
    }
}

static bool is_btiwise(Node* node) {
    return ov::as_type<const ov::op::util::BinaryElementwiseBitwise>(node) != nullptr;
}

static void CreateConstantOp(ProgramBuilder& p, const std::shared_ptr<ov::op::v0::Constant>& op) {
    ov::Shape constDims = op->get_shape();
    auto constUsers = op->get_output_target_inputs(0);
    std::unordered_map<std::shared_ptr<ov::op::v0::Constant>, ConstProperties> consts = {{op, {false}}};

    auto is_binary_eltwise = [&](ov::Node* op) -> bool {
        return ov::op::util::is_binary_elementwise_arithmetic(op) || ov::op::util::is_binary_elementwise_logical(op) ||
               ov::op::util::is_binary_elementwise_comparison(op) || is_btiwise(op);
    };

    auto is_all_inputs_1d = [&](ov::Node* op) -> bool {
        for (size_t i = 0; i < op->get_input_size(); i++) {
            const auto& in_shape = op->get_input_partial_shape(i);
            if (in_shape.size() > 1) {
                return false;
            }
        }
        return true;
    };

    auto is_convert_into_binary_eltwise = [&](ov::Node* op) -> bool {
        if (ov::is_type<ov::op::v0::Convert>(op)) {
            for (size_t i = 0; i < op->get_output_size(); ++i) {
                auto convertUsers = op->get_output_target_inputs(i);
                for (auto user : convertUsers) {
                    if (is_binary_eltwise(user.get_node()) && is_all_inputs_1d(user.get_node())) {
                        return true;
                    }
                }
            }
        }
        return false;
    };

    auto is_grouped_conv = [](ov::Node* op) -> bool {
        if (ov::is_type<ov::op::v1::GroupConvolution>(op)) {
            return true;
        }

        if (ov::is_type<op::Convolution>(op)) {
            return ov::as_type<op::Convolution>(op)->get_groups() > 0;
        }

        return false;
    };
    // WA to inconsistency between input and const 1d tensors
    // For Concat along batch we go with batch interpretation
    // For Gather input we go with batch interpretation
    // Also check if constant users is a backprop convolution - in that case O and I need to be swapped.
    for (const auto& node : constUsers) {
        auto* outOp = node.get_node();
        bool apply_rank2_matmul_wa = false;
        size_t user_index = node.get_index();
        auto is_convert_matmul_pattern = [&](ov::Node* convert_node, size_t& matmul_input_index_ref) -> bool {
            if (ov::is_type<ov::op::v0::Convert>(convert_node) && !p.use_new_shape_infer()) {
                auto convert_consumers = convert_node->get_output_target_inputs(0);
                for (const auto& consumer_input : convert_consumers) {
                    if (ov::is_type<ov::op::v0::MatMul>(consumer_input.get_node()) && consumer_input.get_index() < 2) {
                        matmul_input_index_ref = consumer_input.get_index();
                        auto* matmul = consumer_input.get_node();
                        const size_t opposite_input_idx = (matmul_input_index_ref == 0) ? 1 : 0;
                        const auto opposite_rank = matmul->get_input_partial_shape(opposite_input_idx).rank();
                        apply_rank2_matmul_wa = opposite_rank.is_static() && opposite_rank.get_length() > 2;
                        return true;
                    }
                }
            }
            return false;
        };
        if (auto* castedOp = ov::as_type<ov::op::v0::Concat>(outOp)) {
            if (castedOp->get_axis() == 0) {
                consts[op].needsBatchInterpretation = constDims.size() == 1;
            }
        } else if (((is_binary_eltwise(outOp) || ov::is_type<ov::op::v0::SquaredDifference>(outOp)) && is_all_inputs_1d(outOp)) ||
                   is_convert_into_binary_eltwise(outOp)) {
            consts[op].needsBatchInterpretation = constDims.size() == 1;
        } else if (ov::is_type<ov::op::v1::Gather>(outOp) || ov::is_type<ov::op::v7::Gather>(outOp) ||
                   ov::is_type<ov::op::v8::Gather>(outOp) || ov::is_type<ov::op::v5::GatherND>(outOp) ||
                   ov::is_type<ov::op::v8::GatherND>(outOp) || ov::is_type<ov::op::v6::GatherElements>(outOp) ||
                   ov::is_type<ov::op::v1::Split>(outOp) || ov::is_type<ov::op::v1::VariadicSplit>(outOp) ||
                   ov::is_type<ov::op::util::ScatterBase>(outOp) ||
                   ov::is_type<ov::op::util::ScatterElementsUpdateBase>(outOp) ||
                   ov::is_type<ov::op::util::ScatterNDBase>(outOp)) {
            consts[op].needsBatchInterpretation = constDims.size() == 1;
        } else if (ov::is_type<ov::op::v0::PRelu>(outOp) && node.get_index() == 1) {
            // PReLU slope tensor reshape policy
            //
            // 1. 1-dim slope is handled by 'getConstTensor' (if slope dimension is equal to the feature dimension of input).
            //   ex) [1] --> [1, 1, 1, 1]
            //       [N] --> [1, N, 1, 1]
            //
            // 2. Multi-dims slope tensor is handled by the numpy broadcasting rule that is defined at
            //    'https://docs.openvino.ai/2023.0/openvino_docs_ops_broadcast_rules.html'.
            //   ex) [N, 1, 1] --> [1, N, 1, 1]
            //       [N, M, 1] --> [1, N, M, 1]
            auto input_shape = outOp->get_input_partial_shape(0);
            if ((constDims.size() != 1 && constDims.size() < input_shape.size()) ||
                (constDims.size() == 1 && input_shape.is_static() && input_shape.size() > 1 &&
                 static_cast<int64_t>(constDims[0]) != input_shape[1].get_length())) {
                // Reshape 'constDims' according to the numpy broadcasting rule.
                ov::Shape slope_shape(input_shape.size(), 1);
                for (size_t j = 1; j <= constDims.size(); j++) {
                    slope_shape[slope_shape.size() - j] = constDims[constDims.size() - j];
                }
                constDims = slope_shape;
            }
        } else if (is_grouped_conv(outOp) && node.get_index() == 1 && !p.use_new_shape_infer()) {
            auto input_shape = outOp->get_input_partial_shape(0);
            if (constDims.size() == 4 && input_shape.size() == 3) {  // In case of weight dim 4 and input dim 3,
                constDims.push_back(1);                              // The weight cldnn tensor adds 1d to the end as the input cldnn tensor does
            }
        } else if (ov::is_type<ov::op::v3::ROIAlign>(outOp) || ov::is_type<ov::op::v9::ROIAlign>(outOp) ||
                   ov::is_type<ov::op::v15::ROIAlignRotated>(outOp)) {  //< Hacks...
            consts[op].needsBatchInterpretation = constDims.size() == 1;
        } else if ((ov::is_type<ov::op::v5::Loop>(outOp) || ov::is_type<ov::op::v0::TensorIterator>(outOp))) {
            // when inner network has 1d parameter which is connected to outer loop's constant 1d data,
            // outer constant 1d data and inner 1d parameter has same bytes_count but layout is different
            // (outer constant is [1, N, 1, 1] but inner parameter is [N, 1, 1, 1]).
            // To pass check_memory_to_set in input_layout::set_data for this case, Set constDims to [N, 1, 1, 1]
            // when constDims is one dim and user op is Loop or TensorIterator.
            consts[op].needsBatchInterpretation = constDims.size() == 1;
        } else if (ov::is_type<ov::op::v0::Result>(outOp) && !p.use_new_shape_infer() && p.is_inner_program()) {
            // When IF-operation generates branch-true and branch-false,
            // simple nodes for both can be created such as Parameter->Result, Constant->Result
            // And each layout will be like Parameter->Result [N, 1, 1, 1], Constant->Result [1, N, 1, 1], that produces layout mismatch error.
            // For that case, Constant->Result needs to be [N, 1, 1, 1]
            consts[op].needsBatchInterpretation = constDims.size() == 1;
        } else if (is_convert_matmul_pattern(outOp, user_index)) {
            const size_t const_static_max_dims = 4;
            // MatMul constant reshape WA (legacy shape infer path):
            // Only reshape 1D and 2D constants to fix getConstTensor batch/feature
            // mis-mapping. For rank >= 3, getConstTensor already produces layouts
            // compatible with gemm_inst::transform_input_layouts (trailing 1s align
            // with weight_rank extraction). Reshaping rank >= 3 would prepend 1s,
            // breaking the first-N-dims extraction in transform_input_layouts.
            if (constDims.size() == 1) {
                ov::Shape reshaped_const_dims(const_static_max_dims, 1);
                const size_t const_idx = (user_index == 0) ? (const_static_max_dims - 1) : (const_static_max_dims - 2);
                reshaped_const_dims[const_idx] = constDims[0];
                constDims = std::move(reshaped_const_dims);
            } else if (constDims.size() == 2 && user_index == 0 && apply_rank2_matmul_wa) {
                ov::Shape reshaped_const_dims(const_static_max_dims, 1);
                // For MatMul input0, gemm::transform_input_layouts takes the first input_rank dims.
                // Keep [M, K] in leading positions and append trailing 1s.
                const size_t offset = 0;
                for (size_t i = 0; i < constDims.size(); ++i) {
                    reshaped_const_dims[offset + i] = constDims[i];
                }
                constDims = std::move(reshaped_const_dims);
            }
        }
    }

    for (auto& it : consts) {
        create_data(p, constDims, it.first, it.second);
    }
}

REGISTER_FACTORY_IMPL(v0, Constant);

}  // namespace ov::intel_gpu
