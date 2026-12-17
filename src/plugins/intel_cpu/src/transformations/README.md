# CPU Plugin Transformations

Guidelines for the CPU transformation pipeline (`transformation_pipeline.cpp`), the CPU
opset passes (`cpu_opset/`), the graph optimizer (`graph_optimizer.*`), and common passes
that are registered for the CPU plugin. For writing passes in general, see
[writing_transformations.md](../../../../common/transformations/docs/writing_transformations.md)
and the `ov-write-transformations` and `ov-transformation-tests` skills.

## Pass placement

- Register a fusion at the pipeline stage where its pattern still exists, because earlier
  passes rewrite patterns:
  - `CommonOptimizations` (PreLpt) folds scalar or per-output-channel constant multiplies
    after a MatMul into the weights (`MatMulMultiplyFusion`).
  - `MoveEltwiseUpThroughDataMov` (PostLpt) moves eltwise ops above data-movement ops such
    as the decompression Reshape, so later fusions see the moved form. Its PerChannel
    variant is disabled on CPU, and its Scalar variant has a callback.
  - `ConvertPrecision` changes unmarked constants. `KeepConstPrecision` marks decompression
    constants so that their low-precision type survives.
  - Snippets tokenization (`MainSnippets`) captures eltwise chains, so eltwise-based
    fusions must run before it.

  Verify that the fusion fires in the real pipeline, not only when a test runs the pass by
  hand.
- Don't add a pass that runs symbolic propagation on the whole model, because that costs
  compile time for every model. Register the matchers in the existing PostLpt
  `SymbolicOptimizations` run. The internal `SymbolicOptimizations` in the SDPA, MLP, QKV, and
  causal-mask fusions are not a pattern to copy.
- A common pass that CPU disables or restricts (`CPU_DISABLE_PASS_*`, callbacks such as
  `KeepConstAndDecompression`, callbacks based on `isSupportedOperation`) must still behave
  after your change. A new common fusion may need to be disabled on CPU or get a callback,
  and node support checks go in that callback through the node's `isSupportedOperation`.
- Register a pass for every architecture and precision that needs it, and only for those, with
  the `CPU_REGISTER_PASS_*`, `CPU_DISABLE_PASS_*`, `CPU_ENABLE_PASS_*`, and
  `CPU_SET_CALLBACK_*` macros in `defs.hpp`, plus the AMX- or bf16-gated blocks. Not every
  macro exists for every architecture (RISC-V has only `CPU_SET_CALLBACK_RISCV64`), so check
  `defs.hpp` and each case where the pass runs or is skipped.
- Make fusions that touch FakeQuantize or dequantization subgraphs work with LPT both
  enabled and disabled (`useLpt`), and with the x64 and ARM LPT restrictions.
- A CPU-only transformation that a GPU or paged op also needs probably belongs in a common
  pass. Keep precision preservation in the fusion, or in the paged-fusion
  `enable_keep_const_precision()` marking, and not in a separate "preserve precision" pass.
- An unconditional fusion must not remove an earlier fallback. Check every configuration that
  used to reach the unfused path.

## Compressed weights

- A new compressed-weight op follows the established flow (FC, GatherMatmul, GatedResidual):
  1. Fuse the structure on the decompressed weights.
  2. Add the op to the `benefit_from_decompression` lambda in `transformation_pipeline.cpp`, so
     that `KeepConstPrecision` marks the constants.
  3. Convert in a common `Convert...Compressed` pass in
     `src/common/transformations/.../op_conversions/` (for example
     `ConvertFullyConnectedToFullyConnectedCompressed`), registered in
     `ConvertToCPUSpecificOpset` with the node's support check as the callback. Reuse
     `CompressedWeightsBlock` and
     `ConvertFullyConnectedToFullyConnectedCompressed::process_compressed_weights`.

  The op must fit the existing order in `ConvertToCPUSpecificOpset` (compressed conversions,
  constant folding, `MoveReadValueInputsToSubgraph`). Don't copy the GPU macros, and don't set
  `keep_const_precision` as a side effect in a new callback.
- `KeepConstPrecision` and `MarkDequantization` use the FC supported-types list for every op,
  so types that the new op supports beyond that list are not marked. `copy_runtime_info`
  doesn't carry `KeepConstPrecision` (`is_copyable()` is false), so mark integer constants
  explicitly.
- Handle, or explicitly decline, scalar zero points and scales (per-tensor or legacy symmetric
  u4 `zp = 8`), float zero points, integer scales behind a `Convert`, and per-input-channel
  scales. If the op is built without checking the stored layout, a validation exception can
  escape the callback and abort `compile_model`.

## Matchers and the graph optimizer

- A matcher callback that builds a new op returns false for every match that the op's
  validation would reject. An exception from `validate_and_infer_types` aborts `compile_model`
  on models that compiled before. Add the missing rank, type, or static-dim condition,
  preferably as a pattern predicate.
- Axes of Concat and similar ops are stored as written (`-2` is not normalized to `2`). Match
  both forms, because PyTorch exports often use negative axes, and test both.
- Use the pattern API, not `gen_pattern`, outside tests. A comment on a pattern constraint
  (for example `consumers_count(1)`) gives the real reason, often a rule in a later pass or in
  the graph optimizer.
- `CPU_GRAPH_OPTIMIZER_SCOPE` can't tell template instances apart. Put it in non-template
  wrappers, split the template into match and rewrite helpers, and give file-local helpers
  internal linkage.
- Fusions set the rt_info marks that later passes or the graph optimizer rely on, and the
  transformation test checks those marks in the reference model. For example,
  `DisableInitSubgraphFusing` on the KV `ReadValue` is read by `MoveReadValueInputsToSubgraph`.
- When rewiring state and memory inputs, keep every consumer that the node's state lookup
  accepts. Otherwise the node fails at inference with null input states.
