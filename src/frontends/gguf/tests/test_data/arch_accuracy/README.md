# Native architecture accuracy references

Each decoder NPZ contains a small F32 GGUF (`model`, uint8 bytes) and three complete last-token
logit vectors (`logits`, float32). `gen_arch_accuracy.py` creates the weights;
`architecture_oracle.cpp` evaluates them with the real llama.cpp CPU backend.
Embedding fixtures contain `embeddings` instead of `logits`, and cover causal/bidirectional
per-token output plus mean, first-token and last-token pooling.
OpenVINO does not participate in reference generation.

`eagle3-fc-q4_1` and `dflash-fc-q4_1` use packed Q4_1 FC weights with logical
input width 96. Their integer zero points, binary-exact scales and Q8_0-representable
hidden features isolate packed-weight geometry from requantization and reference
activation rounding. Both use CPU revision `098ce526b546b5a190327c1da82929cee051b9ac`
and the unchanged `1e-5` gate; they do not establish arbitrary quantized-checkpoint parity.

DFlash fixtures cover `dflash`, `dflash-mapped`, `dflash-fc-q4_1`, `dflash-post` and
`dflash-shared`. Convolution, selector, LiLiCorr and Markov variants are deferred.

The decoder and embedding fixtures include Muse Glimmer, Qwen3.8-Flash-Next, Qwen3.5 dense/MoE (separate and fused
expert projections, and F16 Gated-DeltaNet gate/beta projections that disable the frontend's
projection merges as mixed quantization does in real checkpoints), Gemma4 mixed-head MQA/MoE variants and an E2B/E4B-style Gemma4 with
per-layer embeddings and shared KV layers that omit unused K/V weights (`gemma4-ple`). Reference revisions are:

| Fixtures | llama.cpp CPU oracle |
|---|---|
| Decoder/embedding fixtures other than the cases below | Upstream `03fa73cb27f5c251b9528489b18d303b1366aca4` (2026-09-08; includes Muse Glimmer) |
| `lfm2-encoder`, `lfm2-embed-mean`, `lfm2-embed-cls`, `lfm2-embed-last`, `lfm2-colbert`, `lfm3-d1`, `spark2_5` | Upstream `604cc430239c76ff636c443e3400bf552b750421` |
| `flint`, `flint-rescale`, `mellum-yarn`, `mellum-yarn-logmul` | Upstream `e087c6c4e7bf6b773a6d3cf6c5bdd41fa6d9e2c1` (2026-11-26) |
| `mamba2`, `mamba2-tied`, `nemotron_h` | `476c01efe88aad7880a8132d5d3a415f2ca75139`, recorded when these fixtures were added |
| `qwen4exp`, `qwen4exp-tied` | Upstream `0ec4027a2a0183de87c007069adddc06e665f7de` |
| `qwen35-cls`, `qwen35-cls-bias` | Upstream `e087c6c4e7bf6b773a6d3cf6c5bdd41fa6d9e2c1` (2026-11-26; qwen35 `cls.output` since `a4cb4c61f`) |
| `bonsai2-hadamard`, `dspark` | [PrismML-Eng/llama.cpp](https://github.com/PrismML-Eng/llama.cpp/tree/e8fd209c975c80aa7fb36a8423571ff3b1b7e955), `e8fd209c975c80aa7fb36a8423571ff3b1b7e955` |
| `qwen35-mtp` | Upstream `5047748f114564fcf271e6a648f60e2d2eae6264` |
| `qwen4exp-mtp` | Upstream `0ec4027a2a0183de87c007069adddc06e665f7de` |
| `inkling2`, `inkling2-loop`, `inkling2-loop-varying` | Upstream `a6ac41c757c066941766164439f6876f2deaab04` |
| `deepseek41`, `deepseek41-csa` | Upstream `9835ebd03ce75497e8c6ab04397d1ef4a5c47ebe` (2026-12-26) |

The cases use distinct nonzero weights and nonuniform norm scales, four query heads,
grouped-query attention (single KV head for Gemma), and token batches `[1,2,3]`, `[4]`,
`[5,6]`. Decoder requests preserve state across all three batches. Embedding fixtures evaluate `[1,2,3]`
without caches; their tests also change input lengths on the same request.
Gemma2, Muse Glimmer and Spark 2.5 cross a two-token sliding window; SmolLM3 exercises its fourth,
NoPE layer. Spark 2.5 (`spark2_5`) uses a boolean sliding-window pattern, per-head output gates and
partial NEOX RoPE with a separate frequency base on its global layer. ERNIE omits `expert_shared_count`, as the real 21B checkpoint does. Bailing
covers sigmoid routing, biased selection, group filtering, and a shared expert. EXAONE MoE
also covers sigmoid routing with scale 2.5 and trailing NextN tensors; MiniMax and Hunyuan
omit expert-normalization metadata to exercise their mandatory normalization defaults.
Flint lists its sliding and RoPE layers as boolean arrays: NoPE full-attention layers
surround two sliding RoPE layers, with attention sinks, sigmoid routing, biased selection
and a shared expert. Its `rope.freq_base_swa` differs from the global base; llama.cpp
Flint ignores it, and the fixture checks that the frontend does too. `flint-rescale` scales the
routed gate/up expert weights by 300 so that both llama.cpp's F16 range rescaling and the
frontend's routed-activation rescaling engage; both are exact, so the logits must still match.
`mellum-yarn` combines YaRN with Mellum's sliding pattern: llama.cpp rotates the sliding layers
with plain RoPE, while the full-attention layer keeps YaRN.
`mellum-yarn-logmul` adds `rope.scaling.yarn_log_multiplier = 1`, which llama.cpp Mellum does not
read, so neither the full-attention nor the sliding layers may apply it.

Inkling fixtures cover full/sliding NoPE attention, relative bias, learned attention sinks,
norm clipping, depth residual mixing, static/dynamic short convolutions and sigmoid/SITU MoE.
Mini's fixed three-pass loop and varying one-pass loop share weights but retain separate
per-pass cache/state slots. The varying fixture also uses per-layer expert-count metadata
and zero expert scaling (the upstream no-scaling sentinel), plus squeezed single-query
residual weights as exported by the real Mini checkpoint.
All three run state-reset replay. Regenerate only these cases with their pinned oracle:

```sh
PYTHONPATH="$LLAMA_SRC/gguf-py" python3 gen_arch_accuracy.py \
    --oracle ./architecture_oracle --architectures inkling2 inkling2-loop inkling2-loop-varying
```

DeepSeek-V4.1 fixtures cover hyper-connection streams with Sinkhorn mixing, a sliding raw window,
ratio-2 and ratio-1 compressed rows shared by kv-source layers, lightning-indexer top-2 selection
with candidate blocks, Engram n-gram rows with a token map, and sqrt-softplus MoE with clamped SwiGLU.
They store a `schedule` array (`[count, ids...]` per step) instead of the default three batches, so
decode crosses the window, the ratio-2 carry and both selection levels. The generator rejects a
reference with a top-k near tie, because llama.cpp orders tied scores arbitrarily. Both cases keep
every row in llama.cpp: its prompt row pruning after the last kv-source layer is not exact once two
or more layers follow, since kept rows then attend to window rows that were never written.

Devstral adds three configurations under the existing `llama` and `mistral3` families.
Small models use unequal embedding/query widths. Devstral Small 2 crosses reduced original-context
boundaries at positions 2 and 4 to exercise attention temperature; Devstral 2 uses non-default
YaRN correction parameters. Each runs through the native frontend. Devstral 2's real
123B checkpoint and full-context workloads are not verified by these small fixtures.

`GGUFArchitectureAccuracy` compiles the native frontend graph on CPU with F32 inference,
F16 KV state and dynamic activation quantization disabled. It checks every logit using
normalized MSE below `1e-5`. Missing references fail the test. These fixtures run in the
regular frontend suite, including offline CI; llama.cpp is only needed to regenerate them.

To regenerate selected fixtures, check out their revision above and build it with
`GGML_OPENVINO=OFF`. Run from `src/frontends/gguf/tests`, with `LLAMA_SRC` and
`LLAMA_BUILD` pointing to that checkout and its build directory:

```sh
c++ -std=c++17 architecture_oracle.cpp \
    -I "$LLAMA_SRC/include" -I "$LLAMA_SRC/ggml/include" \
    -L "$LLAMA_BUILD/bin" -Wl,-rpath,"$LLAMA_BUILD/bin" \
    -lllama -lggml -lggml-base -o architecture_oracle
c++ -std=c++17 embedding_oracle.cpp \
    -I "$LLAMA_SRC/include" -I "$LLAMA_SRC/ggml/include" \
    -L "$LLAMA_BUILD/bin" -Wl,-rpath,"$LLAMA_BUILD/bin" \
    -lllama -lggml -lggml-base -o embedding_oracle
PYTHONPATH="$LLAMA_SRC/gguf-py" python3 gen_arch_accuracy.py \
    --oracle ./architecture_oracle --embedding-oracle ./embedding_oracle --architectures llama qwen3
```

Choose other names from `CASES` in `gen_arch_accuracy.py`. For the Mamba group, build the oracle
against its recorded revision and use `--architectures mamba2 mamba2-tied nemotron_h`.
Omitting `--architectures` attempts every case with the supplied oracle; use it only for a
deliberate full reference refresh and review the numerical changes and provenance together.

For the Prism fixtures, use the exact fork revision above. From `src/frontends/gguf/tests`,
set `LLAMA_SRC` and `LLAMA_BUILD` to separate source and build directories, then run:

```sh
git clone https://github.com/PrismML-Eng/llama.cpp "$LLAMA_SRC"
git -C "$LLAMA_SRC" checkout e8fd209c975c80aa7fb36a8423571ff3b1b7e955
cmake -S "$LLAMA_SRC" -B "$LLAMA_BUILD" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DGGML_OPENVINO=OFF -DGGML_CUDA=OFF -DGGML_NATIVE=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF \
    -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_TOOLS=OFF
cmake --build "$LLAMA_BUILD" --target llama --parallel
c++ -std=c++17 -O2 architecture_oracle.cpp \
    -I "$LLAMA_SRC/include" -I "$LLAMA_SRC/ggml/include" \
    -L "$LLAMA_BUILD/bin" -Wl,-rpath,"$LLAMA_BUILD/bin" \
    -lllama -lggml -lggml-base -o architecture_oracle_prism
c++ -std=c++17 -O2 dspark_oracle.cpp \
    -I "$LLAMA_SRC/include" -I "$LLAMA_SRC/ggml/include" -I "$LLAMA_SRC/src" \
    -L "$LLAMA_BUILD/bin" -Wl,-rpath,"$LLAMA_BUILD/bin" \
    -lllama -lggml -lggml-base -o dspark_oracle
PYTHONPATH="$LLAMA_SRC/gguf-py" python3 gen_arch_accuracy.py \
    --oracle ./architecture_oracle_prism --architectures bonsai2-hadamard
PYTHONPATH="$LLAMA_SRC/gguf-py" python3 gen_dspark_accuracy.py --oracle ./dspark_oracle
```

`qwen35-cls.npz` replaces the LM head with a two-row `cls.output.weight` and LAST pooling,
as MiniCPM-OCR-Jev does. It stores `scores`, the per-token class scores that
`embedding_oracle --count 6` reads with pooling disabled; the last row is the pooled result.
`qwen35-cls-bias.npz` adds `cls.output.bias`.

`bonsai2-hadamard.npz` uses the architecture oracle with explicit Hadamard signs and
Gated-DeltaNet feature ordering. `dspark.npz` uses the DSpark API oracle for noncausal
draft blocks with log-SNR conditioning; it also stores Markov and confidence projection
weights for the head checks. The upstream oracle revision does not supply these Prism contracts.
The `qwen3next-legacy-hadamard` case rotates the legacy fixture's fused weights and reuses its
original logits; it always uses the committed fixture, even when `OV_GGUF_ACCURACY_DATA` is set.

For an additional real-checkpoint check, create `<arch>.gguf` in a separate directory,
then run `architecture_oracle <arch>.gguf <arch>.bin "The capital of France is"`.
Set `OV_GGUF_ACCURACY_DATA` to that directory and filter the test to that architecture.
This performs prefill plus twelve reference-token decode steps, requires the same first
prediction and at least 90% matching greedy choices, and records per-step normalized MSE.
It does not claim exact logit agreement for the frontend's lossy quantized-weight path.
Use `OV_GGUF_Q4_K_ZP_F16=1` for Q4_K accuracy comparisons. A real checkpoint runs on CPU with
F32 inference by default; `OV_GGUF_ACCURACY_DEVICE=GPU` compiles it on that device with the
device's default inference precision and records the device in the XML report.

The `qwen35-mtp.npz` fixture contains a hybrid target plus one full-attention NextN
block with a distinct draft head. `mtp_oracle.cpp` runs the same three cached token
batches through a target context and an MTP context (nonzero external hidden
states, partial M-RoPE, F32 KV caches). It stores the target's last-token logits
with all post-norm hidden-state rows, and all draft logits and hidden states.
`GGUFQwenMtpAccuracy` checks the last-token logits and all `last_hidden_state`
rows for both components and both token-ID and text-embedding interfaces, with
the graph promoted to F32 and normalized MSE below `1e-5`. The draft is checked
after IR round-trip; the hybrid target contains GatedDeltaNet, which has no IR opset.
To regenerate using its pinned upstream revision:

```sh
c++ -std=c++17 -O2 mtp_oracle.cpp \
    -I "$LLAMA_SRC/include" -I "$LLAMA_SRC/src" -I "$LLAMA_SRC/ggml/include" \
    -L "$LLAMA_BUILD/bin" -Wl,-rpath,"$LLAMA_BUILD/bin" \
    -lllama -lggml -lggml-base -o mtp_oracle
PYTHONPATH="$LLAMA_SRC/gguf-py" python3 gen_mtp_accuracy.py --oracle ./mtp_oracle
```

`qwen4exp-mtp.npz` extends the `qwen4exp` fixture with one block-sparse NextN block
(`nextn_predict_layers=1`). It stores:

- draft outputs for external hc-wide hidden states (`[B,T,hc*n]`);
- target last-token logits and all `last_hidden_state` rows;
- Unsloth-style head files that keep only the NextN block: a self-contained one with
  `token_embd`/`output`, and one with `nextn_shared_target_tensors`.

`GGUFQwen4ExpMtpAccuracy` checks the plain target, the `LoadOptions{true}` target and draft of
the full file, the self-contained head converted to the draft alone, and the rejection of the
shared head and of the head loaded without `LoadOptions{true}`. qwen4exp graphs contain extension operations that
IR does not deserialize, so these tests skip the IR round-trip. Generate the fixture with the
`qwen4exp` pin from the table above:

```sh
PYTHONPATH="$LLAMA_SRC/gguf-py" python3 gen_mtp_accuracy.py --oracle ./mtp_oracle --architectures qwen4exp
```

For the embedding checkpoint, put `llama-embed.gguf` and the output of
`embedding_oracle llama-embed.gguf llama-embed.bin "<prompt>"` in a directory and set
`OV_GGUF_EMBEDDING_DATA` to it; `GGUFEmbeddingAccuracy` then compares per-token embeddings.

LFM2 fixtures (`lfm2`, `lfm2-tied`, `lfm2-swa`, `lfm2-attention-first`, `lfm2moe`,
`lfm2moe-all-experts`) use the decoder oracle revision `03fa73cb27f5c251b9528489b18d303b1366aca4`
and random seed 20261014. They cover four hybrid layers, four query/two KV heads,
three/four-tap convolution caches, a two-token attention window, dense leading layers,
selection bias and normalized softmax/sigmoid expert weights. The sigmoid case includes
expert-scale metadata that llama.cpp's LFM2 MoE loader ignores.

`qwen4exp.npz` (seed 20261031) covers three Gated DeltaNet layers and one block-sparse attention
layer: packed and separate projections, four hyper-connection streams with fused and separate
`down`/`inject` weights, n-gram embeddings with a dilated convolution on layer 1, partial index
RoPE (8 of 12 dimensions) and a shared-expert MoE; `qwen4exp-tied.npz` omits `output.weight`. Two-token blocks with a two-token budget make
the schedule select blocks. Build the oracle against the pinned revision, which includes `qwen4exp`, as
above. `../sparse_ops.npz` holds ggml CPU outputs of the sparse-selection and
hyper-connection operations from [`sparse_ops_oracle.cpp`](../../sparse_ops_oracle.cpp) at the same
revision, packed by `gen_sparse_ops_accuracy.py`.

Noncausal LFM fixtures set `<arch>.attention.causal=false` and use three-tap centered
convolutions. `lfm2-encoder` returns per-token rows; `lfm2-embed-mean`, `-cls` and `-last`
pool them, the mean case through a biased `dense_2` projection, and `lfm2-colbert` projects
every token to `embedding_length_out`. `lfm3-d1` evaluates tokens `1..6` in one batch with
`architecture_oracle <model> <out> --whole-prompt`, which writes the vocabulary size and every
token's logits; its sliding-window layers cross the two-token window while full-attention
layers stay bidirectional.

`afmoe.npz` was extracted from OpenVINO donor `c4a023aeac0302c283295ba241ddee5af5ca4a0b`.
It covers four layers (one dense, three routed/shared MoE), four query/two KV heads,
pre/post RMS norms, QK norm, sigmoid attention gating and biased normalized sigmoid
expert selection. The three cached batches cross a two-token sliding window; every
fourth layer uses global attention without RoPE. The generator uses seed 20260907. Regeneration against the local CPU oracle built
from llama.cpp `4b3951de9c87f66768e0fce4043756cc49efc20b` reproduced the NPZ byte for byte.
