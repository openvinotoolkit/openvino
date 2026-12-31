// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "snippets/lowered/pass/solve_buffer_memory.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <utility>
#include <vector>

#include "lir_test_utils.hpp"
#include "openvino/core/shape.hpp"
#include "openvino/core/type.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/exp.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/relu.hpp"
#include "snippets/lowered/expression.hpp"
#include "snippets/lowered/expression_port.hpp"
#include "snippets/lowered/expressions/buffer_expression.hpp"
#include "snippets/lowered/linear_ir.hpp"
#include "snippets/lowered/loop_info.hpp"
#include "snippets/lowered/loop_port.hpp"
#include "snippets/lowered/port_connector.hpp"
#include "snippets/op/buffer.hpp"
#include "snippets/op/loop.hpp"
#include "snippets/op/result.hpp"

namespace ov::test::snippets {

using namespace ov::snippets::lowered;
using PortType = LoopPort::Type;
using LoopPortDesc = UnifiedLoopInfo::LoopPortDesc;

namespace {

constexpr size_t rows = 4;
constexpr size_t block = 2;
constexpr size_t columns = 64;
constexpr int64_t data_size = 4;

struct Loop {
    size_t id;
    LinearIR::constExprIt begin;
    LinearIR::constExprIt end;
};

LoopPortDesc incremented(size_t work_amount) {
    return LoopPortDesc(1, -static_cast<int64_t>(work_amount), data_size);
}

// Puts a Loop around the expressions [first, last], through the given ports.
Loop make_loop(const std::shared_ptr<LinearIR>& lir,
               const LinearIR::constExprIt& first,
               const LinearIR::constExprIt& last,
               size_t work_amount,
               size_t increment,
               size_t dim_idx,
               const std::vector<ExpressionPort>& entries,
               const std::vector<ExpressionPort>& exits) {
    std::vector<LoopPort> entry_ports;
    entry_ports.reserve(entries.size());
    for (const auto& port : entries) {
        entry_ports.push_back(LoopPort::create<PortType::Incremented>(port, dim_idx));
    }
    std::vector<LoopPort> exit_ports;
    exit_ports.reserve(exits.size());
    for (const auto& port : exits) {
        exit_ports.push_back(LoopPort::create<PortType::Incremented>(port, dim_idx));
    }
    const auto info =
        std::make_shared<UnifiedLoopInfo>(work_amount,
                                          increment,
                                          entry_ports,
                                          exit_ports,
                                          std::vector<LoopPortDesc>(entries.size(), incremented(work_amount)),
                                          std::vector<LoopPortDesc>(exits.size(), incremented(work_amount)),
                                          false);
    const auto id = lir->get_loop_manager()->add_loop_info(info);
    const auto begin = lir->insert_node(std::make_shared<ov::snippets::op::LoopBegin>(false),
                                        std::vector<PortConnectorPtr>{},
                                        {},
                                        false,
                                        first);
    const auto end = insert_loop_end(lir, begin, id, std::next(last));
    return {id, begin, end};
}

// A column Loop around a single eltwise expression.
Loop wrap_columns(const std::shared_ptr<LinearIR>& lir, const LinearIR::constExprIt& expr) {
    std::vector<ExpressionPort> entries;
    entries.reserve((*expr)->get_input_count());
    for (size_t i = 0; i < (*expr)->get_input_count(); ++i) {
        entries.push_back((*expr)->get_input_port(i));
    }
    return make_loop(lir, expr, expr, columns, 1, 0, entries, {(*expr)->get_output_port(0)});
}

bool share_memory(const BufferExpressionPtr& lhs, const BufferExpressionPtr& rhs) {
    return lhs->get_offset() < rhs->get_offset() + rhs->get_byte_size() &&
           rhs->get_offset() < lhs->get_offset() + lhs->get_byte_size();
}

}  // namespace

/*
 * The shape of a decomposed Softmax whose row sums are read after the Loop over the rows of a block:
 *
 * LoopBegin (blocks of rows)
 * |  LoopBegin (rows of the block)
 * |  |  LoopBegin (columns)  Relu(param0)       LoopEnd  ->  Buffer `row`, refilled on every row
 * |  |  LoopBegin (columns)  Exp(row)           LoopEnd  ->  Buffer `mid`, refilled on every row
 * |  |  LoopBegin (columns)  Add(mid, param1)   LoopEnd  ->  Buffer `sums`, one more row on every row
 * |  LoopEnd (rows of the block)
 * |  Multiply(sums, param1)
 * LoopEnd (blocks of rows)
 * Result
 *
 * `sums` is written after the last read of `row` in the body of the row Loop, but it holds the rows of the earlier
 * iterations while the later ones refill `row`, so the two Buffers can't share memory.
 */
TEST(SolveBufferMemoryTest, BufferFilledInsideLoopIsLiveFromItsFirstIteration) {
    Config config;
    config.m_manual_build_support = true;
    const auto lir = std::make_shared<LinearIR>(config);
    lir->set_loop_depth(2);
    const ov::Shape shape{1, 1, rows, columns};

    const auto param0 = lir->push_node<ov::op::v0::Parameter>(element::f32, shape);
    const auto param1 = lir->push_node<ov::op::v0::Parameter>(element::f32, shape);
    const auto relu = lir->push_node<ov::op::v0::Relu>(param0.second);
    const auto relu_loop = wrap_columns(lir, relu.first);
    const auto row = lir->push_node<ov::snippets::op::Buffer>(relu.second);
    const auto exp = lir->push_node<ov::op::v0::Exp>(row.second);
    const auto exp_loop = wrap_columns(lir, exp.first);
    const auto mid = lir->push_node<ov::snippets::op::Buffer>(exp.second);
    const auto add = lir->push_node<ov::op::v1::Add>(mid.second, param1.second);
    const auto add_loop = wrap_columns(lir, add.first);
    const auto row_loop = make_loop(lir,
                                    relu_loop.begin,
                                    add_loop.end,
                                    block,
                                    1,
                                    1,
                                    {(*relu.first)->get_input_port(0), (*add.first)->get_input_port(1)},
                                    {(*add.first)->get_output_port(0)});
    const auto sums = lir->push_node<ov::snippets::op::Buffer>(add.second);
    const auto multiply = lir->push_node<ov::op::v1::Multiply>(sums.second, param1.second);
    const auto block_loop = make_loop(
        lir,
        row_loop.begin,
        multiply.first,
        rows,
        block,
        1,
        {(*relu.first)->get_input_port(0), (*add.first)->get_input_port(1), (*multiply.first)->get_input_port(1)},
        {(*multiply.first)->get_output_port(0)});
    lir->push_node<ov::snippets::op::Result>(multiply.second);

    // As InsertLoops sets them: a LoopBegin and its LoopEnd have the ids of the Loops around them, not their own.
    for (const auto& [loop, expr] : {std::make_pair(relu_loop, relu.first),
                                     std::make_pair(exp_loop, exp.first),
                                     std::make_pair(add_loop, add.first)}) {
        (*expr)->set_loop_ids({block_loop.id, row_loop.id, loop.id});
        (*loop.begin)->set_loop_ids({block_loop.id, row_loop.id});
        (*loop.end)->set_loop_ids({block_loop.id, row_loop.id});
    }
    for (const auto& expr : {row.first, mid.first}) {
        (*expr)->set_loop_ids({block_loop.id, row_loop.id});
    }
    for (const auto& expr : {row_loop.begin, row_loop.end, sums.first, multiply.first}) {
        (*expr)->set_loop_ids({block_loop.id});
    }

    const auto row_buffer = ov::as_type_ptr<BufferExpression>(*row.first);
    const auto mid_buffer = ov::as_type_ptr<BufferExpression>(*mid.first);
    const auto sums_buffer = ov::as_type_ptr<BufferExpression>(*sums.first);
    const std::vector<std::pair<BufferExpressionPtr, size_t>> sizes{{row_buffer, columns},
                                                                    {mid_buffer, columns},
                                                                    {sums_buffer, block * columns}};
    for (size_t i = 0; i < sizes.size(); ++i) {
        sizes[i].first->set_allocation_size(sizes[i].second);
        sizes[i].first->set_cluster_id(i);
        sizes[i].first->set_reg_group(i);
    }

    lir->enumerate_expressions();
    size_t scratchpad_size = 0;
    ov::snippets::lowered::pass::SolveBufferMemory(scratchpad_size).run(*lir);

    EXPECT_FALSE(share_memory(sums_buffer, row_buffer));
}

}  // namespace ov::test::snippets
