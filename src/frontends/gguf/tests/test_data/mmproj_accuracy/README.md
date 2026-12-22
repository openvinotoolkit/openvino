# Multimodal projector accuracy references

Each NPZ holds a small random F32 `clip` GGUF (`model`, uint8 bytes), the encoder inputs and
the embeddings that the real llama.cpp CPU encoder produces for them. OpenVINO does not
participate in reference generation. The regular frontend test run consumes these files; no
llama.cpp build or model download is needed unless they are regenerated.

`gen_mmproj_accuracy.py` generates both suites:

| Suite | Layout | Families |
|---|---|---|
| `GGUFMMProjAccuracy` | `inputs`, `embeddings` and family-specific index inputs | `gemma3` (+`_fused`, `_legacy`), `idefics3`, `janus_pro`, `mlp` (+`_norm`, `_feature`), `internvl` (+`_qknorm`), `resampler` (+`_v2`, `_v4`, `_legacy`), `qwen2vl_merger`, `qwen2.5vl_merger` (+`_window_video`), `qwen3vl_merger`, `qwen2a`, `ultravox`, `voxtral` (+`_odd`), `musicflamingo`, `meralion` (+`_frame_norm`), `glma` |
| `GGUFMMProjDynamicAccuracy` | two input sizes as `0.*` and `1.*`; one compiled model must serve both | `muse-glimmer` (+`_pair`), `muse-glimmer-1.5` (+`_video`), `inkling2v`, `pixtral` (+`_merge`), `phi4`, `gemma4v` (+`_one_sided`), `gemma4uv` (+`_low_contrast`), `gemma4ua`, `gemma4a`, `minicpmv4_6`, `minicpm_ocr_1_0_4x`, `deepseekocr` (+`_resize`, `_overview`), `deepseekocr2` (+`_overview`); `qwen2.5vl_merger_grids` and `resampler_grids` rerun single-grid fixture models |

Suffixes select fixture variants, for example fused QKV, legacy FFN names, concatenated CLIP
feature layers, whole-tensor QK norms, an odd frame count, one-sided clipping bounds or OCR
overview separators. Both suites compare the raw encoder and its `AdaptMmprojToGenAI` form
with normalized MSE below `1e-5`.

The three Gemma3nv dynamic fixtures use distinct deterministic 256x256 image inputs
(seeds 42 and 43) and CPU revision `098ce526b546b5a190327c1da82929cee051b9ac`.
`gemma3nv_uir` exercises a MobileNet UIR block with depthwise-start convolution
and no optional pointwise expansion. Each fixture compares native and GenAI-adapted
features across two images and request reuse.

The standalone op tests in `test_ops.cpp` read `../mmproj_*.npy`, `../vision_rope_expected.npy`
and `../multimodal_imrope_expected.npy`: window partition, SAM relative positions,
vision/interleaved RoPE, antialiased bilinear resize and 2D im2col.

## Reference revision

Base fixtures and op expectations come from llama.cpp
[`03fa73cb27f5c251b9528489b18d303b1366aca4`](https://github.com/ggml-org/llama.cpp/commit/03fa73cb27f5c251b9528489b18d303b1366aca4),
which has aligned-corner position interpolation, the Muse Glimmer encoder, and a `ggml_clamp`
that no longer clamps its source in place. The Gemma4 fixtures clip only the Q input, so
clipping that leaks into the shared K/V input fails them.

`muse-glimmer`, `muse-glimmer_pair`, `muse-glimmer-1.5` and `muse-glimmer-1.5_video` use upstream
`b4db4ebf88c515e9d525c4065748741e0912e829`. For projector type `muse-glimmer` this revision resizes
the position table with height and width exchanged (ggml-org/llama.cpp#32433), which the base
revision does not; the two `muse-glimmer` fixtures run at 12x8 and 4x12 pixels, and
`muse-glimmer_pair` is a `muse-glimmer` file with the second patch slab and a patch bias that is
not applied. The 1.5 image fixture feeds one image as both frames
of a pair at 12x8 and 4x12 pixels; the video fixture feeds two different frames with 2x2
pooled tokens at 16x8 and 8x24 pixels. Build `mmproj_oracle.cpp` with `-DGGUF_ORACLE_VIDEO`
against this revision; the generator sets `GGUF_ORACLE_VIDEO` for the video fixture.

`inkling2v` instead uses upstream `a6ac41c757c066941766164439f6876f2deaab04`.
Its two-block, four-head fixture covers CLS insertion/removal, separate CLS positions,
bilinear resizing from a 3x3 learned grid, two-axis pair RoPE, layer scales, spatial
merging and the exact-GELU projector at 16x8 and 8x24 pixels. Both native and
embedding-adapted graphs reuse a request across grids `0,1,0`.
Build `mmproj_oracle.cpp` against this revision's `mtmd` target and pass
`--families inkling2v` to regenerate it. The oracle supports both the older `clip`
API and this revision's `mtmd_subcontext` API.

## Regenerating

Build the oracles against a CPU-only llama.cpp checkout (`GGML_OPENVINO=OFF`), with `LLAMA_SRC`
and `LLAMA_BUILD` pointing to the checkout and its build directory. Run from
`src/frontends/gguf/tests`:

```sh
c++ -std=c++17 mmproj_oracle.cpp -I "$LLAMA_SRC/tools/mtmd" -I "$LLAMA_SRC/include" \
    -I "$LLAMA_SRC/ggml/include" -L "$LLAMA_BUILD/bin" -Wl,-rpath,"$LLAMA_BUILD/bin" \
    -lmtmd -lllama -lggml -lggml-base -o mmproj_oracle
c++ -std=c++17 mmproj_ops_oracle.cpp -I "$LLAMA_SRC/ggml/include" -L "$LLAMA_BUILD/bin" \
    -Wl,-rpath,"$LLAMA_BUILD/bin" -lggml -lggml-base -lggml-cpu -o mmproj_ops_oracle
PYTHONPATH="$LLAMA_SRC/gguf-py" python3 gen_mmproj_accuracy.py --oracle ./mmproj_oracle \
    --ops-oracle ./mmproj_ops_oracle
```

`--families` regenerates a subset. `mmproj_oracle` takes
`model vision|audio width height input.f32 output.f32 [second_frame.f32]`;
`GGUF_ORACLE_DUMP=<directory>` writes its intermediate F32 tensors, and
`GGUF_ORACLE_OVERVIEW=1` adds the OCR view separator. `mmproj_fixtures.py` holds the helpers
shared by the generator and the model hub tests.

## Real checkpoints

`tests/model_hub_tests/gguf/test_gguf_mmproj.py` compares downloaded projector files with
`mmproj_oracle`, which it builds at the revision above, on an F32 copy of the same weights.
See [testing](../../../docs/testing.md#real-checkpoints) for pytest commands, dependencies,
oracle caches, and local-file lists, and [coverage limits](../../../docs/mmproj.md#validation-coverage)
for checkpoint tolerance overrides and skipped cases.

`qwen3tts_gen.npz` contains a tiny F32 predictor with two query heads, one KV head,
16 codebooks, and the full waveform topology. `gen_qwen3tts_accuracy.py` regenerates it
with `qwen3tts_oracle.cpp` against CPU revision `098ce526b546b5a190327c1da82929cee051b9ac`
(`GGML_OPENVINO=OFF`). The regression checks exact sampled codes/feedback, full logits,
two streaming chunks and reset of all 38 states at the existing `1e-5` NMSE gate.

`lfm2` and `lfm2_no_norm` use the same pinned oracle revision above and the two-grid
generator seed 2718. They cover SigLIP, resized positions, spatial unshuffle and the
optional input LayerNorm at 16x8 and 8x24 pixels, through both native and embedding-adapted IO.

`lfm2a` uses the same pinned llama.cpp CPU oracle, with 49 and 101 feature frames.
It exercises depthwise subsampling, relative attention shift and temporal convolution.
The dynamic test returns to the first shape to check request reuse.

`minicpmv4_7` and `minicpmv4_7_4x` are extracted from PR #39000. The pinned
llama.cpp CPU references at `098ce526b546b5a190327c1da82929cee051b9ac`
cover the window-attention and direct 2x2 merger paths,
with unequal image grids and packed-patch GenAI input adaptation.

`minicpm_ocr_1_0_4x` uses llama.cpp CPU
`604cc430239c76ff636c443e3400bf552b750421`, which added the projector. MiniCPM-OCR
shares the MiniCPM-V 4.6 encoder; its fixture covers the direct 2x2 merger used by the published
`-4x` projector at 16x8 and 8x24 pixels.
