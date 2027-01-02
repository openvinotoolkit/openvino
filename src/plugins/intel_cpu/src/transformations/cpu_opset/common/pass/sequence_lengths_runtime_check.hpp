// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>

#include "openvino/core/node.hpp"
#include "openvino/pass/matcher_pass.hpp"

namespace ov::intel_cpu {

/**
 * @brief Checks whether an LSTM/GRU/RNNSequence with a dynamic data shape may get sequence lengths shorter than the
 *        sequence axis (T). The native RNN node always runs T steps, so such a sequence can't be executed by it directly.
 */
bool may_have_short_sequences(const std::shared_ptr<const ov::Node>& sequence);

/**
 * @brief Selects the implementation of a dynamic LSTM/GRU/RNNSequence at runtime, when the lengths become known:
 *
 *      If (all(sequence_lengths == T))
 *          then: Sequence(sequence_lengths = Broadcast(T))  -> executed by the native RNN node
 *          else: Sequence(original sequence_lengths)        -> decomposed by ConvertSequenceToTensorIterator
 *
 *  Must be registered before ConvertSequenceToTensorIterator. Sequences rejected by the transformation callback are
 *  left as is.
 */
class SequenceLengthsRuntimeCheck : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("SequenceLengthsRuntimeCheck");
    SequenceLengthsRuntimeCheck();
};

}  // namespace ov::intel_cpu
