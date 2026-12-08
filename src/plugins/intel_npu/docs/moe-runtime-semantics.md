# Host-routed MoE runtime semantics

## Design overview

A mixture-of-experts (MoE) layer combines expert outputs using mixing scores
produced by the model's router. There are E available experts and K selected
slots per token. In NPUW's `HOST_ROUTED` path, the host consumes those scores and
dispatches the required expert work to compiled submodels:

1. The model computes routing scores and hidden-state inputs. The router itself
   need not execute on the host.
2. The host identifies nonzero expert contributions and binds the corresponding
   weights, scores and inputs to prepared expert requests.
3. The compiled expert submodels execute on the configured device, such as the NPU.
4. Their score-weighted outputs are combined into the MoE layer's result.

Host routing describes the dispatch mechanism, not the device executing the
expert arithmetic. In particular, **batched expert execution on the NPU is still
host-routed**. In the separate `DEVICE_ROUTED` path, expert selection is performed
inside the compiled graph rather than by this host executor.

### Single-token decode

The host uses `EXPERT_BATCH`: one prepared fixed-K executable contains K expert
slots. It binds the selected experts' weights and mixing scores, then executes
all slots in one inference request. Requests can be cached by their bound expert
selection; changing scores and input/output tensors must still be rebound.
This batching is part of `HOST_ROUTED`, not `DEVICE_ROUTED`.

### Multi-token prefill

The host uses `EXPERT_ITERATIVE`: tokens are grouped by expert and split into
chunks supported by the prepared executables. Double-buffered asynchronous
requests overlap host preparation with device execution. Score-weighted chunk
outputs are placed in an accumulator and combined by the downstream reduction.

The guarantees below apply after expert submodels have been prepared. They do
not expand graph matching, change expert unrolling, or alter LLM configuration
defaults.

## Runtime guarantees

- Mixing scores are coefficients, not a second routing decision. Every finite
  nonzero score is retained, including negative and very small values. An epsilon
  cutoff can change the result when an expert output is large.
- **Any NaN or infinity is an error**, including an entirely NaN routing tensor.
  Both modes validate scores before treating them as zero or nonzero. Invalid
  scores are not converted to zeros, so backend routing failures remain visible.
- If fewer than K coefficients are nonzero during decode, unused slots reuse an
  active expert's weights with a zero score. The request cache is keyed by that
  padded weight selection; scores and input/output tensors are rebound each time.
- An entirely finite, exactly-zero mixture produces zero expert contribution
  without expert inference. Prefill leaves its accumulator cleared. Both modes
  emit an NPUW warning for the affected subgraph when warning logging is enabled,
  so an unexpected all-zero router result can be investigated. This is a
  coefficient-handling guarantee, not a claim that all-zero routing is typical
  of trained models. It does not apply to nonfinite scores.
- If prefill validation or inference fails, both request slots for every chunk
  size are drained before reuse. Cleanup does not replace the original exception
  or scatter partial results.
- Expert weight slices require a valid leading expert dimension and in-range
  expert index. Four-bit expert boundaries must be byte-aligned.

## LLM stage configuration

LLM compilation detects compatible batched-MoE graphs structurally and retains
router/expert name hints for legacy exports. Host-routed stages preserve the
`expert` partition tag even for small models, without replacing existing tags.
The existing shape-compute folding runs after stage shapes are prepared.

Without an explicit `NPUW_LLM_GENERATE_MOE_HINT`, automatic device routing requires
NPU architecture `4000`, `5010` or `6010`, compiler version 7.29 or later,
single-token generation, and a supported batched-MoE boundary in every prepared
generate variant. Every candidate boundary must pass the shared matcher and
device-eligibility checks;
an unsupported expert body prevents automatic device routing. A name hint alone
is insufficient. Other cases retain the host-routed default.

Explicit routing hints are preserved. Device routing remains unsupported for
prefill, and explicit device decode must satisfy the core lowering requirements.
`DENSE` remains restricted to CPU execution.

## FUSED stage contract

`NPUW_LLM_PREFILL_MOE_HINT=FUSED` and `NPUW_LLM_GENERATE_MOE_HINT=FUSED` are
independent, explicit opt-ins. They replace supported expert graphs with
`MOECompressed`; they do not supply a device kernel or guarantee that the
selected backend can compile or execute it. FUSED is applied only when the
model contains structural MoE evidence; router or expert names alone are not
sufficient. The transformation can represent
both `GEMM2_BIAS_SWIGLU_CLAMP` and `GEMM3_SWIGLU` experts, with f16/f32
activations and u4/i4/nf4/u8/i8 compressed weights. These are graph-matching
types, not a backend support matrix. The GEMM2 activation must use complementary
interleaved lanes covering the entire feature dimension, without cropping or
striding other dimensions. It also requires symmetric clamp bounds, the same
upper bound for the swish lane, and an up-lane offset of one; otherwise it is
not fused. Clamp bounds and swish beta must be finite and representable by
the fused operation's float attributes.

FUSED preserves routing-score slices. Two-GEMM fusion rejects mixed zero-point
presence between gate/up and down weights. Three-GEMM fusion rejects nonzero
or runtime expert biases, because `MOECompressed` cannot represent them.

The selected backend and compiler determine the supported expert form, stage,
activation, weight type, dimensions and quantization group sizes. NPUW has no
capability property that uniquely identifies the available fused kernels, and
the reported compiler version alone does not distinguish all builds with and
without them. Consequently, a device-independent IC/OC/group predicate or a
version threshold would incorrectly reject supported backends or accept
unsupported ones. The backend must validate the emitted operation. If no
configured device can compile the stage, compilation fails; OpenVINO
backend exceptions include the FUSED stage and preserve the backend
diagnostic. Normal configured device fallback still applies.

After fusion, consecutive reshapes are collapsed only on paths directly
following `MOECompressed` through reshapes or converts. Unrelated model
regions are not changed by this cleanup.

The following observations describe one locally tested compiler build, not a
minimum compiler-version guarantee:

| Expert form and stage | NPU.5010 observation |
|---|---|
| `GEMM3_SWIGLU`, single-token decode | Symmetric i4, hidden size 2048, intermediate size 768 and group size 128 executed successfully. |
| `GEMM3_SWIGLU`, multi-token prefill | The tested compiler lacked the required prefill kernel and rejected compilation. |
| `GEMM2_BIAS_SWIGLU_CLAMP` | NPU kernel support was not established by this validation. |

Other devices, dimensions, quantization groups and precisions require their own
backend validation. Verify the actual target compiler and model before enabling
FUSED. Use `HOST_ROUTED` or `DEVICE_ROUTED` where the required kernel is
unavailable. `NPUW_ACC_CHECK` is not supported with FUSED.