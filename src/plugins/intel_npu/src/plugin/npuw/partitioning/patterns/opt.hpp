// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <functional>
#include <memory>
#include <optional>
#include <set>
#include <string>

#include "openvino/openvino.hpp"
#include "openvino/pass/graph_rewrite.hpp"

namespace ov {
namespace npuw {

// Model optimization patterns. Triggered by the plugin at the very top
namespace patterns {
namespace opt {

// Embeddings narrower than this are not worth moving to the host gather
constexpr std::size_t MIN_HOST_GATHER_HIDDEN_SIZE = 2048;

struct Context {
    std::string pmm_dims;
    bool is_spatial = false;
    bool mm_dq_full = true;
    bool mm_gate = false;

    using PPtr = std::shared_ptr<ov::op::v0::Parameter>;
    using NPtr = std::shared_ptr<ov::Node>;
    using CPtr = std::shared_ptr<ov::op::v0::Constant>;

    // Parameters [0, param_base_idx) of model are function inputs, not closures.
    // Passes must not change them.
    const std::shared_ptr<const ov::Model> model;
    const std::size_t param_base_idx;
    Context(std::shared_ptr<const ov::Model> model, std::size_t param_base_idx);
    bool is_closure(const PPtr& param) const;

    using Axes = std::vector<std::size_t>;
    std::map<PPtr, Axes> closures_to_permute;
    void permute(const PPtr& orig_param, const Axes& order);

    std::set<PPtr> closures_to_f16;
    void to_f16(const PPtr& orig_param);

    std::set<PPtr> closures_to_f32;
    void to_f32(const PPtr& orig_param);

    std::map<PPtr, PPtr> closures_to_subtract_128;
    PPtr subtract_128(const PPtr& orig_param);

    using O = ov::Output<ov::Node>;
    struct DQParMM {
        PPtr w, s;
        NPtr mm;
    };
    using DQParMMs = std::vector<DQParMM>;
    std::map<std::pair<O, std::size_t>, DQParMMs> par_dq_mms;
    void register_parallel_matmul(const O& multiply, std::size_t axis, DQParMM&& mm);

    std::map<PPtr, std::pair<ov::ParameterVector, std::size_t>> params_to_concat;
    PPtr concat(ov::ParameterVector&& v, std::size_t dim);

    struct DQUnpack {
        PPtr w, z, s;
    };
    std::map<PPtr, DQUnpack> params_to_unpack;
    PPtr unpack(const PPtr& w, const PPtr& z, const PPtr& s, ov::element::Type type);
    PPtr unpack(const PPtr& w, const PPtr& s, ov::element::Type type);

    struct DQNF4Gather {
        PPtr w;
        ov::Tensor t;
    };
    std::map<PPtr, DQNF4Gather> params_to_nf4_gather;
    PPtr gather_cb4(const PPtr& w, const ov::Tensor& t, ov::element::Type type);

    struct Gather {
        PPtr pnew, pold, pids;
    };
    std::optional<Gather> params_to_gather;
    PPtr host_gather(const PPtr& w, const PPtr& ids);

    struct QuantizedGather {
        // New param -> orig params
        std::map<PPtr, DQUnpack> params_to_runtime_unpack_gather;
        PPtr pids;
    };
    std::optional<QuantizedGather> params_to_quant_gather_unpack;
    bool found_host_gather_quant() const;
    PPtr host_gather_unpack_quant(const PPtr& ids, const PPtr& w, const PPtr& z, const PPtr& s, ov::element::Type type);

    using Ref = std::reference_wrapper<Context>;
};

class DQMatMulCWi : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("npuw::patterns::opt::DQMatMulCWi");
    explicit DQMatMulCWi(Context::Ref ctx);
};

class DQMatMulCWi_Transpose : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("npuw::patterns::opt::DQMatMulCWi_Transpose");
    explicit DQMatMulCWi_Transpose(Context::Ref ctx);
};

class DQMatMulGQi : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("npuw::patterns::opt::DQMatMulGQi");
    explicit DQMatMulGQi(Context::Ref ctx);
};

class DQMatMulGQ2i : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("npuw::patterns::opt::DQMatMulGQ2i");
    explicit DQMatMulGQ2i(Context::Ref ctx);
};

class DQMatMulGQiP : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("npuw::patterns::opt::DQMatMulGQiP");
    explicit DQMatMulGQiP(Context::Ref ctx);
};

class DQMatMulGQ2iP : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("npuw::patterns::opt::DQMatMulGQ2iP");
    explicit DQMatMulGQ2iP(Context::Ref ctx);
};

class DQParMMGQ : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("npuw::patterns::opt::DQParMMGQ");
    explicit DQParMMGQ(Context::Ref ctx);
};

void mergeParallelMatMuls(const std::shared_ptr<ov::Model>& m, Context& ctx);

// Gather-related passes

class DQLiftGatherAsymCW : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("npuw::patterns::opt::DQLiftGatherAsymCW");
    DQLiftGatherAsymCW();
};

class DQLiftGatherSymCW : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("npuw::patterns::opt::DQLiftGatherSymCW");
    DQLiftGatherSymCW();
};

class DQLiftGatherSymGQ : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("npuw::patterns::opt::DQLiftGatherSymGQ");
    DQLiftGatherSymGQ();
};

class DQLiftGatherCW : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("npuw::patterns::opt::DQLiftGatherCW");
    DQLiftGatherCW();
};

// Head vocab unpacks

class DQUnpackDictGatheru : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("npuw::patterns::opt::DQUnpackDictGatheru");
    DQUnpackDictGatheru(Context::Ref ctx);
};

class DQUnpackDictGatherGQi : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("npuw::patterns::opt::DQUnpackDictGatherGQi");
    DQUnpackDictGatherGQi(Context::Ref ctx);
};

template <typename WType = ov::op::v0::Parameter>
class HostGatherQuantAsymm : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("npuw::patterns::opt::HostGatherQuantAsymm");
    HostGatherQuantAsymm(Context::Ref ctx, bool verify_only = false);
};

template <typename WType = ov::op::v0::Parameter>
class HostGatherQuantSymm : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("npuw::patterns::opt::HostGatherQuantSymm");
    HostGatherQuantSymm(Context::Ref ctx, bool verify_only = false);
};

class HostGather : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("npuw::patterns::opt::HostGather");
    HostGather(Context::Ref ctx);
};

class HostGatherDQ : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("npuw::patterns::opt::HostGatherDQ");
    HostGatherDQ(Context::Ref ctx);
};

class HostGatherCB4 : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("npuw::patterns::opt::HostGatherCB4");
    HostGatherCB4(Context::Ref ctx);
};

// Tail vocab unpacks

class ConvertDQVocab : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("npuw::patterns::opt::ConvertDQVocab");
    explicit ConvertDQVocab(Context::Ref ctx);
};

class DQUnpackDictMatMulCWu : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("npuw::patterns::opt::DQUnpackDictMatMulCWu");
    DQUnpackDictMatMulCWu(Context::Ref ctx);
};

class DQUnpackDictMatMulCWf8 : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("npuw::patterns::opt::DQUnpackDictMatMulCWf8");
    DQUnpackDictMatMulCWf8(Context::Ref ctx);
};

class DQUnpackDictMatMulGQi : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("npuw::patterns::opt::DQUnpackDictMatMulGQi");
    DQUnpackDictMatMulGQi(Context::Ref ctx);
};

class CompressDictMatMulf32 : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("npuw::patterns::opt::CompressDictMatMulf32");
    CompressDictMatMulf32(Context::Ref ctx);
};

class PreserveConstDictMatMulAsymm : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("npuw::patterns::opt::PreserveConstDictMatMulAsymm");

    using CPtr = std::shared_ptr<ov::op::v0::Constant>;
    using Results = std::reference_wrapper<std::vector<CPtr>>;

    PreserveConstDictMatMulAsymm(Context::Ref ctx, Results to_keep);
};

class PreserveConstDictMatMulFP8 : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("npuw::patterns::opt::PreserveConstDictMatMulFP8");

    using CPtr = std::shared_ptr<ov::op::v0::Constant>;
    using Results = std::reference_wrapper<std::vector<CPtr>>;

    PreserveConstDictMatMulFP8(Context::Ref ctx, Results to_keep);
};

// Slice last Matmul
class SliceLastMatmul : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("npuw::patterns::opt::SliceLastMatmul");
    SliceLastMatmul();
};

class SliceLastMatmulAdd : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("npuw::patterns::opt::SliceLastMatmulAdd");
    SliceLastMatmulAdd();
};

class SliceLastMatmulTranspose : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("npuw::patterns::opt::SliceLastMatmulTranspose");
    SliceLastMatmulTranspose();
};

class SliceLastMatmulMultiply : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("npuw::patterns::opt::SliceLastMatmulMultiply");
    SliceLastMatmulMultiply();
};

// Convolution to MatMul
class ConvToMatmul : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("npuw::patterns::opt::ConvToMatmul");
    ConvToMatmul(Context::Ref ctx);
};

// Relayout MOECompressed expert scales on the host so a compatible backend can read each group's scales contiguously.
//
// Before: Parameter [E,N,G] ---------------------> MOECompressed scale input
// After:  Parameter [E,G,N] -> Transpose{0,2,1} -> MOECompressed scale input [E,N,G]
//
// Applies only to symmetric GEMM3 with 12 inputs when all three scales are static rank-3 f16/f32 closure Parameters
// with G > 1 and one consumer each. If any scale is ineligible, none are changed. Rank-4 scales are skipped because
// the lazy permutation supports rank 3. The transpose preserves the MOECompressed input semantics and exposes the
// layout to a compatible backend; it does not itself select a group-major kernel. If to_f32 is true, f16 closures
// are converted to f32 after permutation.
class MoECompressedScaleGroupMajor : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("npuw::patterns::opt::MoECompressedScaleGroupMajor");
    explicit MoECompressedScaleGroupMajor(Context::Ref ctx, bool to_f32 = false);
};

// UntangleConst
void untangleConst(std::shared_ptr<ov::Model> model);
void untangleWeightConverts(const std::shared_ptr<ov::Model>& model);

}  // namespace opt
}  // namespace patterns
}  // namespace npuw
}  // namespace ov
