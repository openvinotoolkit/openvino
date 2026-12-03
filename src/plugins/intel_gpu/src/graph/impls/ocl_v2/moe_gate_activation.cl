// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Gate activation of the MoE expert MLPs, MOE_GATE_ACT(x) on a float: SwiGLU (Swish, default), GeGLU-Tanh,
// GeGLU-ERF or SiTU. GATE_ACT_GELU_ERF takes precedence over GATE_ACT_GELU_TANH when both are set.
// MOE_UP_ACT(x) is applied to the up projection: identity except for SiTU.
#ifdef GATE_ACT_GELU_ERF
// ERF Gelu: 0.5 * x * (1 + erf(x / sqrt(2))); A&S 7.1.26 fast erf approximation
inline float FUNC(moe_mlp_fast_erf)(float x) {
    const float p  = 0.3275911f;
    const float a1 = 0.254829592f;
    const float a2 = -0.284496736f;
    const float a3 = 1.421413741f;
    const float a4 = -1.453152027f;
    const float a5 = 1.061405429f;
    float z = fabs(x);
    float t = 1.0f / (1.0f + p * z);
    float y = 1.0f - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * exp(-(z * z));
    return (x >= 0.0f) ? y : -y;
}
#    define MOE_GATE_ACT(x) (0.5f * (x) * (1.0f + FUNC_CALL(moe_mlp_fast_erf)((x) * 0.7071067811865475f)))
#elif defined(GATE_ACT_GELU_TANH)
#    define MOE_GATE_ACT(x) (0.5f * (x) * (1.0f + (tanh(0.79788458347320556640625f * (x) * (1.0f + 0.044715f * (x) * (x))))))
#elif defined(GATE_ACT_SITU)
#    define MOE_GATE_ACT(x) (MOE_GATE_CAP * tanh((x) / MOE_GATE_CAP) / (1.0f + exp(-(x))))
#    define MOE_UP_ACT(x)   (MOE_UP_CAP * tanh((float)(x) / MOE_UP_CAP))
#elif defined(MOE_GATE_ACT_NATIVE)
// For f16 outputs: native_exp / native_recip stay within one f16 ulp of exp
#    define MOE_GATE_ACT(x) ((x) * native_recip(1.0f + native_exp(-(x))))
#else
#    define MOE_GATE_ACT(x) ((x) / (1.0f + exp(-(x))))
#endif
#ifndef MOE_UP_ACT
#    define MOE_UP_ACT(x) (x)
#endif
