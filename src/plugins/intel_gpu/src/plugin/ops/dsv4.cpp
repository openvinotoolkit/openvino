// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_gpu/primitives/dsv4.hpp"

#include "intel_gpu/plugin/common_utils.hpp"
#include "intel_gpu/plugin/program_builder.hpp"
#include "openvino/op/dsv4_attention.hpp"
#include "openvino/op/dsv4_compressor.hpp"
#include "openvino/op/dsv4_indexer.hpp"

namespace ov::intel_gpu {

namespace {

cldnn::dsv4 make_dsv4(ProgramBuilder& p, const std::shared_ptr<ov::Node>& op, cldnn::dsv4::Kind kind) {
    std::vector<cldnn::optional_data_type> types;
    for (size_t i = 0; i < op->get_output_size(); ++i)
        types.emplace_back(op->get_output_element_type(i));
    return cldnn::dsv4(layer_type_name_ID(op), p.GetInputInfo(op), kind, op->get_output_size(), types);
}

void add(ProgramBuilder& p, const std::shared_ptr<ov::Node>& op, const cldnn::dsv4& prim) {
    p.add_primitive(*op, prim);
}

}  // namespace

static void CreateDSV4CompressorOp(ProgramBuilder& p, const std::shared_ptr<ov::op::internal::DSV4Compressor>& op) {
    auto prim = make_dsv4(p, op, cldnn::dsv4::Kind::compress);
    prim.ratio = op->get_ratio();
    add(p, op, prim);
}

static void CreatePagedDSV4CompressorOp(ProgramBuilder& p, const std::shared_ptr<ov::op::internal::PagedDSV4Compressor>& op) {
    auto prim = make_dsv4(p, op, cldnn::dsv4::Kind::paged_compress);
    prim.ratio = op->get_ratio();
    add(p, op, prim);
}

static void CreateDSV4IndexerOp(ProgramBuilder& p, const std::shared_ptr<ov::op::internal::DSV4Indexer>& op) {
    auto prim = make_dsv4(p, op, cldnn::dsv4::Kind::index);
    prim.set_indexer(op->get_config());
    add(p, op, prim);
}

static void CreatePagedDSV4IndexerOp(ProgramBuilder& p, const std::shared_ptr<ov::op::internal::PagedDSV4Indexer>& op) {
    auto prim = make_dsv4(p, op, cldnn::dsv4::Kind::paged_index);
    prim.set_indexer(op->get_config());
    add(p, op, prim);
}

static void CreateDSV4AttentionOp(ProgramBuilder& p, const std::shared_ptr<ov::op::internal::DSV4Attention>& op) {
    auto prim = make_dsv4(p, op, cldnn::dsv4::Kind::attend);
    prim.set_attention(op->get_config());
    add(p, op, prim);
}

static void CreatePagedDSV4AttentionOp(ProgramBuilder& p, const std::shared_ptr<ov::op::internal::PagedDSV4Attention>& op) {
    auto prim = make_dsv4(p, op, cldnn::dsv4::Kind::paged_attend);
    prim.set_attention(op->get_config());
    add(p, op, prim);
}

REGISTER_FACTORY_IMPL(internal, DSV4Compressor);
REGISTER_FACTORY_IMPL(internal, PagedDSV4Compressor);
REGISTER_FACTORY_IMPL(internal, DSV4Indexer);
REGISTER_FACTORY_IMPL(internal, PagedDSV4Indexer);
REGISTER_FACTORY_IMPL(internal, DSV4Attention);
REGISTER_FACTORY_IMPL(internal, PagedDSV4Attention);

}  // namespace ov::intel_gpu
