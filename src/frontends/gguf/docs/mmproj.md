# Native GGUF multimodal conversion

A llama.cpp multimodal projector file (`general.architecture = clip`, usually named
`mmproj-*.gguf`) converts to an `ov::Model` with vision/audio encoders and projectors, and
optional speech-generation components. The language model is a separate `.gguf` converted by
the regular decoder path.

## Supported projectors

`clip` selects the mmproj coordinator, and a separate projector registry selects each vision or
audio branch. Built-in entries come from `projector_catalog` in
[`mmproj_builder.cpp`](../src/builder/arch/mmproj_builder.cpp) and from the LFM3 builder.

| Modality | Projector | Graph features |
|---|---|---|
| Vision | `gemma3`, `idefics3`, `janus_pro` | SigLIP; fused QKV and legacy FFN names |
| Vision | `mlp` | CLIP feature layers; normalized variant detected from tensors |
| Vision | `internvl` | InternViT, class token, pixel-shuffle merge |
| Vision | `resampler` | MiniCPM-V resampler, `clip.minicpmv_version` 2-6 and 100045; dimension-gated legacy FFN weight/bias names |
| Vision | `gemma3nv` | MobileNet stem, UIR, attention and multiscale feature branches; vision-only support |
| Vision | `minicpmv4_6` | window attention, two-stage merging |
| Vision | `minicpmv4_7` | window-attention and direct 2x2 merging; packed-patch GenAI layout |
| Vision | `minicpm_ocr_1_0` | MiniCPM-V 4.6 encoder graph; direct 2x2 merging in the published `-4x` projector |
| Vision | `qwen2vl_merger`, `qwen2.5vl_merger`, `qwen3vl_merger` | temporal pairs, M-RoPE, windows (2.5), DeepStack (3) |
| Vision | `pixtral` | 2D RoPE, patch merger, row separators |
| Vision | `phi4` | dynamic resolution, resized positions |
| Vision | `lfm2` | SigLIP, resized positions, pixel unshuffle, optional projector LayerNorm |
| Vision | `lfm3vl` | temporal packed patches and streaming vision |
| Vision | `gemma4v`, `gemma4uv` | two-axis positions, per-tensor clipping, pooling; unified patch normalization |
| Vision | `muse-glimmer` | sparse/global windows, two-axis RoPE, pixel shuffle |
| Vision | `muse-glimmer-1.5` | `muse-glimmer` with a patch embedding per frame of a pair and 2x2 pooled video tokens |
| Vision | `inkling2v` | CLS token, resized learned positions, two-axis pair RoPE, layer scales, spatial merging |
| Vision | `deepseekocr`, `deepseekocr2` | SAM local/global attention, tiles, queries, view separators |
| Audio | `gemma4a` | causal convolution, 12-position relative attention with softcap |
| Audio | `gemma4ua` | raw 640-sample waveform frames |
| Audio | `qwen3a` | Qwen3-ASR audio encoder |
| Audio | `qwen3tts_spkenc` | speaker features |
| Audio | `lfm2a`, `lfm3a` | LFM audio encoders |
| Generated audio | `qwen3tts_gen` | code predictor and streaming codec |
| Generated audio | `lfm3a_gen` | depthformer, feedback and codec components |
| Audio | `qwen2a`, `ultravox`, `voxtral`, `musicflamingo`, `meralion`, `glma` | Whisper-derived encoders |

For `resampler`, legacy FFN names are swapped only when the dimensions distinguish the layout;
square FFNs keep the canonical order.

The built-in `qwen3vl_merger` projector supports BF16 and Q8_0 weights. MiniCPM-OCR-Jev uses it
with a larger image budget (`clip.vision.image_min_pixels` / `image_max_pixels`), which is kept in
the `gguf_mmproj` rt_info like every `clip.*` key.

InternViT-6B (width 3200, 45 layers) uses RMS norms like the reference, but has no fixture.
The LFM2.5 vocoder is a separate `lfm2.audio_vocoder` architecture.

Not implemented: `ldp`, `ldpv2`, `adapter`, `step3vl`, `llama4`,
`kimivl`, `paddleocr`, `lightonocr`, `cogvlm`, `dots_ocr`, `glm4v`, `youtuvl`, `yasa2`,
`kimik25`, `nemotron_v2_vl`, `exaone4_5`, `hunyuanvl`, `granite_speech`, `mimovl`,
`granite4_vision`, `cohere2v`. A file with both encoders still converts when only one of them is
supported; see [files with vision and audio encoders](#files-with-vision-and-audio-encoders).

## Validation coverage

- Every catalog projector has a small numerical fixture checked against the pinned llama.cpp CPU
  encoder, for both raw and GenAI-adapted features. Dynamic fixtures reuse one compiled model
  across several input sizes; see the [fixture README](../tests/test_data/mmproj_accuracy/README.md).
- [Precommit](../../../../tests/model_hub_tests/gguf/gguf_mmproj_precommit) and
  [nightly](../../../../tests/model_hub_tests/gguf/gguf_mmproj_nightly) lists run real
  checkpoints with generated inputs. Per-checkpoint relaxations and skips are recorded in those
  lists.
- `minicpm_ocr_1_0` needs llama.cpp `604cc43` or later. The model-hub oracle is pinned to an
  older revision, so this projector is not in the model-hub lists. MiniCPM-OCR-1.0
  `mmproj-model-f16-4x.gguf` (revision `0133ad8d`) was checked manually against
  `mmproj_oracle` at `604cc43` on CPU with f32 inference precision at 448×448 and 280×420:
  NMSE 8.1e-5 and 1.1e-4 on the BF16 file, 7.7e-7 and 6.7e-7 on its represented-F32 copy.
- `muse-glimmer-1.5` needs llama.cpp `b4db4ebf` or later, so it is not in the model-hub lists
  either. `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` (revision `916bf4e6`) was checked manually
  against `mmproj_oracle` at `b4db4ebf` on CPU with one 448x224 image: NMSE 2.9e-6 on its
  represented-F32 copy; see [Q4_1 projector weights](#q4_1-projector-weights) for the file itself.
- Encoder tests do not validate media preprocessing, media insertion or complete VLM/audio
  generation. A catalog entry is not a claim of coverage for every checkpoint, resolution,
  quantization or device.

See [testing](testing.md) for commands and acceptance criteria.

## Files with vision and audio encoders

A projector file holds at most one vision and one audio encoder; Gemma4 E2B/E4B/12B files carry
both. Conversion builds the file's supported encoders into one model:

1. `clip.has_vision_encoder` and `clip.has_audio_encoder` select the encoders. A file with
   neither fails conversion unless the file declares supported speech-generation components.
2. Each encoder takes its projector from the global `clip.projector_type`, or else from
   `clip.vision.projector_type` / `clip.audio.projector_type`. A combined file therefore uses the
   per-modality keys; only the legacy `qwen2.5o` resolves to a different projector per modality
   (Qwen2.5 VL vision, Qwen2 audio). An encoder whose projector has no matching builder is skipped
   with a notice on stderr; a builder declines an unsupported variant through its `match`
   predicate. An error thrown while building a matched projector, such as a missing tensor, still
   fails conversion. For example, a combined Gemma3n `gemma3nv` / `gemma3na` file builds only
   vision unless an extension handles its audio branch. A file with no convertible encoder or
   supported speech generation fails and lists each skipped encoder.
3. The encoders become disconnected branches of the same graph. Vision reads `v.*` tensors and
   `vision.*` inputs and produces `vision.embeddings`; audio reads `a.*` tensors and `audio.*`
   inputs and produces `audio.embeddings`.
4. `gguf_mmproj` rt_info records each encoder's `<modality>.projector` and `<modality>.merge`.
   A skipped encoder keeps its `<modality>.projector` and adds `<modality>.supported=false`;
   both fields survive serialization, and GenAI adaptation returns only the built encoders.

Running the combined model requires the inputs of both branches. `AdaptMmprojToGenAI` (below)
turns it into one encoder; apply it to a clone per modality to obtain both.
Declared speech-generation components are built into the same model.

## Graph boundary

The converted graph mirrors the llama.cpp encoder graph:

- Preprocessing belongs to the caller: resize/crop, normalization, mel extraction and frame
  padding follow the reference processor of each model.
- Inputs are named `<modality>.<name>`. Besides pixels or audio features, many encoders take
  index inputs that reorder patches the way the reference does (spatial grouping and windows
  before the encoder, the inverse order after it), positions and additive attention masks.
- Activations are F32 and indices I32. Dynamic encoders accept different spatial sizes;
  fixed-resolution encoders keep the size recorded in metadata.
- Outputs are `vision.embeddings` and/or `audio.embeddings` with shape `[1,1,T,D]`. Projectors
  with auxiliary features (for example DeepStack) pack them after the primary features along `D`.
- Streaming encoders and speech components expose their recurrent state as explicit inputs and
  outputs.

The exact inputs of each projector are defined by its builder.
[`checkpoint_inputs`](../tests/mmproj_fixtures.py) shows how tests construct them; it creates
random pixels/features and is not a media preprocessor.

## Inkling 2 vision

`inkling2v` is shared by Inkling 2 Small and Mini. It uses bilinearly resized learned patch
positions, a separate CLS embedding/position, pre-normalization, two-axis pair RoPE,
layer-scaled ViT blocks, CLS removal, spatial patch merging and a GELU projector.

Native inputs are `vision.pixel_values` (`[1,3,H,W]`), `vision.position_x`,
`vision.position_y` and `vision.merge_indices` (I32, `[1,1,1,N]`). Position vectors prepend
zero for CLS, then give one-based raster patch coordinates. Merge indices reorder non-CLS
raster patches into windows, with y then x inside each window. The caller must resize/pad
images to multiples of `patch_size * spatial_merge_size`; preprocessing is not part of the graph.

A nonzero F32 llama.cpp CPU fixture at `a6ac41c757c066941766164439f6876f2deaab04` checks
two rectangular grids, resized position tables, and request reuse through native and
`Layout::EMBEDDINGS` interfaces. The real `ggml-org/Inkling-2-Mini-GGUF` projectors
at revision `e8a2cecf0e78914f07cc27b9be711a9b2c7561d9` also pass NMSE below `1e-5`
against represented-F32 CPU oracles: BF16 at 80x40 and 40x120 pixels, and Q8_0 at 160x120
and 80x80 pixels. Each reuses the request on the first grid after the second, through both
interfaces. `Layout::VISION_ENCODERS` and end-to-end image chat are not implemented for this
projector.

## Muse Glimmer 1.5 vision

`muse-glimmer-1.5` is the `muse-glimmer` encoder with a patch embedding per frame of a pair
(`v.patch_embd.weight` and `v.patch_embd.weight.1`) and pooled video tokens. A file of this
type without `v.patch_embd.weight.1` is rejected. As in llama.cpp, `v.patch_embd.bias` is not
applied to a frame pair, and the second slab must have the shape of the first.

The two types also differ in the learned position table. For `muse-glimmer-1.5` it is resized to
the patch grid in row-major order. For `muse-glimmer`, as in llama.cpp since
ggml-org/llama.cpp#32433, it is resized with height and width exchanged and then read in raster
order; the two forms are equal on a square grid.

It adds two native inputs to those of `muse-glimmer`. `vision.pixel_values_1` (`[1,3,H,W]`) is
the second frame of the pair; a still image is passed as both frames. A `muse-glimmer` file
that carries `v.patch_embd.weight.1` gets this input too. `vision.pool_indices`
(I32, `[1,1,1,4*M]`) lists four raster patch indices for each of the `M` cells that enter the
pixel shuffle, and the cell is their mean: the 2x2 block of the cell for video, the same patch
four times for an image. `vision.merge_indices` then address the grid of cells.
[`muse_glimmer_indices`](../tests/mmproj_fixtures.py) builds both forms.

F32 llama.cpp CPU fixtures at `b4db4ebf88c515e9d525c4065748741e0912e829` check an image on two
rectangular grids and a pair of different frames with 2x2 pooling, and for `muse-glimmer` a wide
and a tall grid, without and with the second slab. See
[Q4_1 projector weights](#q4_1-projector-weights) for the published INT4 file.

## Runtime metadata

Model rt_info `gguf_mmproj` keeps every source `clip.*` key and adds derived values such as
`<modality>.projector`, `<modality>.merge`, `vision.patch_size` and `vision.genai_layout`. A
skipped encoder has no output, keeps its source `clip.has_<modality>_encoder` flag and is marked
with `<modality>.supported=false`. Values
are strings: numeric arrays are comma-separated, and string arrays use `length:value` entries
flagged by a `<key>.encoding` companion. The metadata survives IR serialization and adaptation.

Learned `v.image_newline`, `v.view_seperator` and `model.image_newline` weights, when present, are
also preserved as comma-separated values under their source tensor names in `gguf_mmproj`.
Consumers can use them to assemble image features outside the graph; DeepSeek OCR encoders already
incorporate their separators into the native graph.

## Using the encoders and a language model

[`adapt_to_genai()`](../include/openvino/frontend/gguf/adapt_to_genai.hpp) returns every GenAI
encoder of a converted mmproj model by name:

| Name | Model |
|---|---|
| `vision_embeddings` | Vision encoder in the projector's GenAI layout (below), or native pixel inputs when the projector has none |
| `vision_embeddings_pos`, `vision_embeddings_merger` | Additional models of the `split_merger` layout |
| `audio_embeddings` | Audio encoder; Gemma4 encoders take `input_features [1,frames,width]` (plus `input_features_mask [1,frames]` for `gemma4a`, which also returns an all-true `attention_mask`) |
| `audio_generation_<component>` | Independent speech-generation components |

It uses
[`AdaptMmprojToGenAI`](../include/openvino/frontend/gguf/adapt_mmproj_to_genai.hpp), which keeps one
modality of a converted mmproj model and rewrites it in place. To use it directly, run it on a
separate clone for each modality:

| Mode | Result |
|---|---|
| `Layout::EMBEDDINGS` (default) | Native inputs without the modality prefix; `[1,T,D]` outputs `image_features` (plus `deepstack_features.N`) or `audio_features` |
| `Modality::VISION`, `Layout::VISION_ENCODERS` | optimum-intel export layout, so OpenVINO GenAI can reuse its existing vision encoders; `get_vision_models()` returns the models |
| `Modality::AUDIO_GENERATION` | Independent speech components from `get_audio_generation_models()` |

`VISION_ENCODERS` follows the projector's `vision.genai_layout`:

| Layout | Interface |
|---|---|
| `image` | Native pixel inputs are kept |
| `padded_patches` | Raster patches followed by padding, with per-patch (x, y) positions |
| `windowed_patches` | Flattened patches and `image_grid_thw`; window, merge and position indices are derived in the graph. For `muse-glimmer-1.5` this layout encodes still images only |
| `split_merger` | Separate patch-embedding, position-table and merger models |
| `packed_patches` | One packed pixel strip with positions, a patch grid and merge/window indices |
| `temporal_packed_patches` | `[groups,rows,cols,patch features]` pixels; raster positions are derived in the graph and groups are encoded independently |
| `batched_image` | `pixel_values [B,3,H,W]`; each image is encoded independently into `last_hidden_state [B,T,D]` (`mlp`, `internvl`) |

Layout construction runs on a clone and replaces the model only on success, so an invalid
layout leaves the native model available for the `EMBEDDINGS` fallback. A
[ProjectorExtension](extensions.md#extend-mmproj-with-a-projector-component) can declare a
built-in layout or provide its own adapter callback.

`temporal_packed_patches` requires `vision.temporal_patch_size` to match the number of frame
inputs (one or two). The LFM3 builder declares two only when `v.patch_embd.weight.1` exists;
otherwise it declares one. The graph encodes groups sequentially using `TensorIterator`, so
the target device must support that operation (CPU/GPU; NPU is not supported by this layout).
It does not rely on GenAI looping over groups externally.

[`AdaptToGenAI`](../include/openvino/frontend/gguf/adapt_to_genai.hpp) in `EMBEDS_TO_LOGITS`
mode prepares the language model for media injection. The token lookup moves to
`get_embedding_model()` and the language model takes `inputs_embeds [B,T,D]`. Depending on the
model, it also takes `token_type_ids` for bidirectional attention within an image, `position_ids
[4,B,T]` for interleaved M-RoPE, or per-layer inputs computed by
`get_per_layer_embedding_model()`.

Adapt the language model in that mode, as described in
[runtime.md](runtime.md#stateful-and-genai-conversion). In C++, with a `FrontEndManager manager`:

```cpp
#include <openvino/frontend/gguf/adapt_to_genai.hpp>

using namespace ov::frontend::gguf;
auto frontend = manager.load_by_framework("gguf");
auto encoders = adapt_to_genai(frontend->convert(frontend->load("mmproj.gguf")));
auto decoder = adapt_to_genai(frontend->convert(frontend->load("language.gguf")),
                              {pass::AdaptToGenAI::InputMode::EMBEDS_TO_LOGITS});
auto language = decoder.at("language");
auto token_lookup = decoder.at("text_embeddings");
```

`text_embeddings_per_layer` is present only for models with that branch. The consumer inserts the encoder
features into `inputs_embeds` at the media token positions and supplies masks, positions and any
per-layer inputs. These passes expose graph contracts; they do not construct tokenizers, media
preprocessing or a complete GenAI pipeline. GenAI uses an F16 KV cache for GGUF multimodal models
to match llama.cpp, unless cache precision is set explicitly.

`gemma3nv` exposes `pixel_values`; `qwen3a` and `qwen3tts_spkenc` expose `features` in the
native audio layout. These adapted graphs require consumer support: GenAI's GGUF VLM integration
does not yet accept these projector pairings, and its existing Qwen3 audio encoder uses a different
input interface.

## Speech generation components

Builders declare speech components in `ModelContract::component_groups["audio_generation"]`,
naming the primary model and each component's outputs and recurrent-state prefix. Vision and
audio groups describe their encoders the same way, so adaptation also works after loading an
unadapted IR. The adapter keeps only the selected component's state and prunes other branches.
For LFM3, `lfm3a_gen` provides `depthformer`, `feedback` and `codec` models; sampling and
waveform reconstruction belong to the caller.
Qwen3TTS `qwen3tts_gen` provides `predictor` and `codec` models. The codec keeps its
`gen_audio.state_in.*` and `gen_audio.state_out.*` tensors as explicit streaming inputs and outputs.

### LFM2 audio components

LFM2.5 Audio uses the `lfm2a` encoder for audio input and the standalone `lfm2.audio_vocoder`
GGUF (depthformer, feedback and codec) for speech output; the publisher's architecture string is
normalized on load. The encoder takes `audio.features` `[1,1,mel_bins,frames]` and
`audio.pos_emb` `[1,1,2*ceil(frames/8)-1,encoder_width]`; its adapter exposes
`audio_features` `[1,tokens,hidden]`. The vocoder exposes `audio.depth_logits`, `audio.feedback`,
`audio.codec_features` and `audio.istft_window`.

The Q4_0 encoder matches represented-F32 references with NMSE `3.81e-10` and `2.35e-9`.
The vocoder is checked against pinned publisher PyTorch fixtures; Q4_0 depthformer and
detokenizer represented-F32 comparisons have NMSE `2.62e-12` and `1.32e-9`. GenAI supplies
waveform preprocessing and speech reconstruction in the `gguf-frontend-mmproj` integration.
Older Mimi-based LFM2 speech output is not supported.

## Known limitations

### Gemma4 image-window parity gap

GenAI-adapted Gemma4 masks follow optimum-intel: tokens of one image attend to the whole image
even beyond the sliding window, while llama.cpp clips older image patches at the window boundary.
Outputs can diverge when an image crosses that boundary; text-only requests are unaffected.
Closing the gap needs an explicit serializable image-window policy in the PagedAttention
operation, not a runtime-metadata switch.

### Bidirectional image prefix-cache gap

GenAI PagedAttention prefix caching can reuse attention states across changed image context, so
multi-image and restarted image chats can differ from SDPA. Disable
`SchedulerConfig.enable_prefix_caching` for affected requests until prefix reuse respects
complete image groups.

### Quantized language models

Close greedy choices can diverge between engines because of different quantized arithmetic.
Q4_K_M conversion has a known accuracy loss relative to llama.cpp, so Q4_K_M differences alone
do not indicate an mmproj integration regression.

### Q4_1 projector weights

The Q4_1 tensors of `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` (`meta-models/Muse-Glimmer-1.5-30B-GGUF`,
revision `916bf4e6737f6e99751310a7d4c569f21da516aa`) store grids that are symmetric around zero,
with zero points close to 7.5. The default integer zero point of
[Q4_1 weights](quantization.md#q4_1) moves every weight of a block by half a step. For one
448x224 image on CPU the embeddings then differ from a llama.cpp CPU run on an F32 copy of
the file by NMSE `1.8e-1` (cosine 0.92). With `OV_GGUF_Q4_K_ZP_F16=1` the difference is NMSE
`1.1e-3`, and `1.6e-5` with the strict settings of the
[accuracy controls](quantization.md#accuracy-controls). The file converts either way; set the
variable before the process starts to keep the fractional zero points.

### Muse Glimmer 1.5 with f16 inference precision

The encoder of `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` (same revision) does not fit the f16
range. The feed-forward down projection of the last block (`v.blk.49.ffn_down.weight`)
produces values up to about `2e5` in f32, above the f16 maximum of 65504, so with f16 inference
they become infinite and the following normalization returns NaN. f16 is the default inference
precision of the GPU plugin.

The frontend therefore keeps the activations of a `muse-glimmer-1.5` projector in f32 on every
device: the `gguf_mmproj` config carries `vision.activation_precision` = `f32`, and every
floating-point node that depends on a model input is marked with
`ov::disable_conversion(node, ov::element::f16)`. Weight subgraphs are not marked. The models
returned by `adapt_to_genai()` carry the same marks, and the marks are kept in a saved IR. No
compile property is needed.

Measured on an integrated GPU (UHD 770) with the default properties and
`OV_GGUF_Q4_K_ZP_F16=1`, against a llama.cpp CPU run on the F32 copy of the file: NMSE `1.2e-5`
for a 448x448 noise image, `5.5e-5` for a 448x448 photo and `1.6e-5` for a 448x224 noise image.
The whole execution graph runs in f32, and one 448x448 image takes about 12 s on this device.
The f16 alternatives were measured on the same device and left out: with
`ACTIVATIONS_SCALE_FACTOR=8`, or with only the last block kept in f32, the embeddings are finite
but differ by NMSE `7e-2` to `8e-2`, and by `5e-4` to `2e-3` with
`DYNAMIC_QUANTIZATION_GROUP_SIZE=0` as well, in about 7 s. The `muse-glimmer` 1.0 projector
(`mmproj-Muse-Glimmer-30B-Q4_K_M.gguf`) has no NaN with the default precision and is not marked.

### Legacy export layouts

- Older MiniCPM-V `resampler` and `minicpmv4_6` exports store the FFN up and down weights under
  swapped names. As in llama.cpp, the swap is detected from tensor shapes and undone.
- Published MERaLiON-2 projectors store a per-frame `mm.a.norm_pre` (encoder width). llama.cpp,
  and therefore this frontend, normalizes the stacked frames as one vector and repeats the
  per-frame weight and bias across them. Hugging Face MERaLiON-2 normalizes each frame before
  stacking, so features differ from the original model, not from llama.cpp.

## Projector extensions

Use [ProjectorExtension](extensions.md#extend-mmproj-with-a-projector-component) to add or replace one
vision/audio branch under the `clip` coordinator; the [examples](../examples/architecture_extension/README.md)
build and run one. A different whole-model format needs an `ArchitectureExtension`.
