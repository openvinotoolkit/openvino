# Bonsai 2 on the OpenVINO GPU plugin with the TernOCL int2 kernels — step by step

From an empty directory to Ternary Bonsai 2 (2B, 4B, 9B, 27B) decoding on an Intel
Xe2 GPU (discrete or integrated) through OpenVINO GenAI, with performance from
`llm_bench` and accuracy from `who_what_bench`. GenAI loads the released GGUF files
directly through the OpenVINO GGUF frontend, so there is no model conversion step.
How the int2 `FullyConnected` path works is described in
[ternocl_int2_architecture.md](ternocl_int2_architecture.md).

---

## 0. What you need

| | |
|---|---|
| GPU | Intel Xe2, discrete (Arc Pro B-series) or integrated (Lunar Lake Arc 140V) |
| GPU runtime | Intel compute runtime with OpenCL — the int2 path runs on the plugin's **OpenCL** runtime |
| Compiler | GCC (tested with 14.3); Intel oneAPI `icx`/`icpx` also works, see the note in step 2 |
| Tools | CMake ≥ 3.26, Ninja, git, Python 3.11+ |
| Disk | ~45 GB: OpenVINO + GenAI build ~35 GB, Bonsai 2 27B GGUF 7.2 GB |

The environment every command needs (put it in a file and `source` it):

```bash
# env.sh
export WORK=$HOME/ov-bonsai2
export OV_ROOT=$WORK/openvino
export ZE_AFFINITY_MASK=0                    # multi-GPU hosts: which GPU to use
```

and, from step 3 on, the OpenVINO + GenAI build of step 2:

```bash
# genai.sh
source $WORK/env.sh
source $OV_ROOT/install/setupvars.sh
source $WORK/bench-venv/bin/activate
```

---

## 1. Download the sources

```bash
mkdir -p $WORK && cd $WORK
git clone https://github.com/openvinotoolkit/openvino.git openvino
cd openvino && git submodule update --init --recursive && cd ..      # includes thirdparty/TernOCL
git clone --recursive https://github.com/openvinotoolkit/openvino.genai.git openvino.genai   # includes openvino_tokenizers
```

The OpenCL kernels come from [TernOCL](https://github.com/libxsmm/TernOCL),
pinned as the submodule `src/plugins/intel_gpu/thirdparty/TernOCL`.

## 2. Build OpenVINO with GenAI, and the benchmark environment

OpenVINO is built with GenAI and OpenVINO Tokenizers as extra modules, so the
`openvino`, `openvino_genai` and tokenizer libraries come from one build. The
TernOCL sources are read from the submodule at configure time; set
`-DTERNOCL_ROOT=<dir>` only to build against another TernOCL checkout.

The Python environment for `llm_bench` and `who_what_bench` comes first, since
the build compiles the Python bindings for it:

```bash
source env.sh && cd $WORK
python3 -m venv bench-venv
for t in llm_bench who_what_benchmark; do
  bench-venv/bin/pip install -r openvino.genai/tools/$t/requirements.txt
done
bench-venv/bin/pip install --no-deps -e openvino.genai/tools/who_what_benchmark
bench-venv/bin/pip install -U huggingface_hub                                  # the hf CLI for step 3
bench-venv/bin/pip uninstall -y openvino openvino-tokenizers openvino-genai   # use this build's packages instead
```

```bash
cd $OV_ROOT
cmake -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX=$OV_ROOT/install \
  -DOPENVINO_EXTRA_MODULES=$WORK/openvino.genai \
  -DENABLE_PYTHON=ON -DPython3_EXECUTABLE=$WORK/bench-venv/bin/python \
  -DGPU_RT_TYPE=OCL -DENABLE_SYSTEM_OPENCL=OFF \
  -DENABLE_INTEL_CPU=ON -DENABLE_INTEL_NPU=OFF \
  -DENABLE_SAMPLES=OFF -DENABLE_TESTS=OFF \
  -DENABLE_OV_ONNX_FRONTEND=OFF -DENABLE_OV_PADDLE_FRONTEND=OFF -DENABLE_OV_PYTORCH_FRONTEND=OFF \
  -DENABLE_OV_TF_FRONTEND=OFF -DENABLE_OV_TF_LITE_FRONTEND=OFF -DENABLE_OV_JAX_FRONTEND=OFF
cmake --build build -j $(nproc) && cmake --install build
```

The CPU plugin runs the tokenizers. `ENABLE_SYSTEM_OPENCL=OFF` keeps GenAI's
OpenCL code on the bundled headers; mixing them with a newer system
`CL/opencl.hpp` fails to compile.

With `icx`/`icpx` instead of GCC, also pass `-DCMAKE_C_FLAGS=-fp-model=precise
-DCMAKE_CXX_FLAGS=-fp-model=precise`: their default fast floating-point model
rewrites the `double` division in `ov::Dimension` shape arithmetic as a
multiplication by the reciprocal, which rounds some exact quotients down (e.g.
49 / 49 → 0). Reshapes with a `-1` then fail at run time for about one prompt
length in five ("Non-'-1' output dimensions do not evenly divide the input dimensions").
Also pass `-DENABLE_XGRAMMAR=OFF` (GenAI's xgrammar dependency does not link with
`icpx`; it only serves structured output), and source the oneAPI environment
before running, for the compiler runtime libraries. On an Arc Pro B70 the icx
build generates the same tokens as GCC, with a ~10% shorter first token and the
same decode speed.

```bash
source $WORK/genai.sh
python -c "import openvino as ov, openvino_genai; print(ov.get_version(), ov.Core().available_devices)"   # ... ['CPU', 'GPU']
```

## 3. Download the models

The checkpoints are released as PQ2_0 GGUF files: the ternary weights as 2-bit
codes with one fp16 scale per 128 weights, the tokenizer and chat template, and
the `prism.hadamard.*` metadata of the rotated basis. Bonsai 2 rotates the input
of every ternary projection with a Hadamard transform whose block size depends on
the model (512 for 2B and 4B, 1024 for 27B, 4096 for 9B), and the 2B and 4B tie
the LM head to the embedding. The GGUF frontend reads all of this from the file:
it emits `u2` compressed `FullyConnected` layers with the rotation in front, which
the GPU plugin folds into the TernOCL kernels (section 7 of the architecture doc).

```bash
source $WORK/genai.sh && cd $WORK
hf download prism-ml/Ternary-Bonsai-2-27B-gguf Ternary-Bonsai-2-27B-PQ2_0.gguf --local-dir bonsai2-gguf   # 7.2 GB
```

For `<size>` = `2B`, `4B` or `9B`:

```bash
hf download prism-ml/Ternary-Bonsai-2-<size>-gguf Ternary-Bonsai-2-<size>-PQ2_0.gguf --local-dir bonsai2-gguf
```

The 4B and 9B are also released as `Ternary-Bonsai-2-<size>-PQ2_0-MTP-Q8_0.gguf`:
the same ternary model plus one Qwen3.5 multi-token-prediction (NextN) block in
Q8_0, the speculative-decoding draft of 4.5. Without speculative decoding they run
like the plain files.

## 4. Run

```bash
source $WORK/genai.sh && cd $WORK
```

Every pipeline below selects the OpenVINO GGUF frontend with
`GGUF_READER="FRONTEND"`: the default legacy GGUF reader does not support the
`qwen35` architecture of Bonsai 2.

### 4.1 Generate

```python
import openvino_genai as og

pipe = og.LLMPipeline("bonsai2-gguf/Ternary-Bonsai-2-27B-PQ2_0.gguf", "GPU", GGUF_READER="FRONTEND")
print(pipe.generate("Explain photosynthesis in two sentences.", max_new_tokens=128))
```

The first run builds the OpenCL programs for the model's shapes.

### 4.2 Performance (`llm_bench`)

```bash
cd $WORK/openvino.genai/tools/llm_bench
python benchmark.py -m $WORK/bonsai2-gguf/Ternary-Bonsai-2-27B-PQ2_0.gguf -d GPU --task text_gen \
    --ov-config '{"GGUF_READER": "FRONTEND"}' \
    -p "Explain photosynthesis in two sentences." --disable_prompt_permutation -ic 256 -n 3
```

The warm-up iteration builds the OpenCL programs for the new shapes; the
average is over the following iterations. Arc Pro B70 (GCC build): 1st token
~100 ms, 2nd token 19.3 ms (52 tokens/s). The same command runs on integrated
Xe2. Batch-1 decode is partly host-bound, so the host CPU moves these numbers;
compare builds on one machine.

### 4.3 Accuracy (`who_what_bench`)

There is no fp16 Bonsai 2, so the reference is the same model on the stock
OpenVINO FC kernels; the score then measures what the TernOCL kernels change.
`--gguf-file` names the file inside the model directory, and `--tokenizer` is
the Hugging Face tokenizer for the similarity metric (Bonsai 2 uses the Qwen3.5
vocabulary):

```bash
cd $WORK/openvino.genai/tools/who_what_benchmark
OV_GPU_ENABLE_TERNOCL_INT2=0 wwb --base-model $WORK/bonsai2-gguf --gguf-file Ternary-Bonsai-2-27B-PQ2_0.gguf \
    --tokenizer Qwen/Qwen3.5-27B --gt-data gt_stock.csv --model-type text --genai --device GPU \
    --ov-config '{"GGUF_READER": "FRONTEND"}'          # reference; the stock kernels run at ~2 tokens/s
wwb --target-model $WORK/bonsai2-gguf --gguf-file Ternary-Bonsai-2-27B-PQ2_0.gguf \
    --tokenizer Qwen/Qwen3.5-27B --gt-data gt_stock.csv --model-type text --genai --device GPU \
    --ov-config '{"GGUF_READER": "FRONTEND"}'
```

### 4.4 Other ternary checkpoints

The same impl serves any ternary GGUF whose architecture the GGUF frontend
supports (see its [supported models](../../../frontends/gguf/docs/supported_models.md)),
for example the first-generation Ternary Bonsai 1.7B to 8B (`qwen3`). Nothing above
is specific to Bonsai 2 except the Hadamard rotation. The ternary tensors must be
PQ2_0, or Q2_0 with 128-weight blocks: the TernOCL kernels take one scale per 128
weights, so other layouts run on the stock FC kernels. Load the file as in 4.1 and
measure it as in 4.2 and 4.3.

### 4.5 Speculative decoding

Prompt lookup works on every size and needs no extra model:

```python
import openvino_genai as og

pipe = og.LLMPipeline("bonsai2-gguf/Ternary-Bonsai-2-4B-PQ2_0.gguf", "GPU",
                      GGUF_READER="FRONTEND", prompt_lookup=True)
config = og.GenerationConfig(max_new_tokens=256, num_assistant_tokens=3, max_ngram_size=3)
print(pipe.generate("Explain photosynthesis in two sentences.", config))
```

The 4B and 9B `-MTP-Q8_0` files embed a NextN draft block. The GGUF frontend
converts the target and its draft from the same file (see
[MTP](../../../frontends/gguf/docs/runtime.md#multi-token-prediction-mtp) in the GGUF
frontend docs), and GenAI runs the draft with
[openvino.genai#4842](https://github.com/openvinotoolkit/openvino.genai/pull/4842)
(not merged yet):

```python
pipe = og.LLMPipeline("bonsai2-gguf/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf", "GPU",
                      GGUF_READER="FRONTEND", speculative_type="mtp")
```

The two modes cannot be combined. The verify steps are cheap for the TernOCL
kernels (2 to 4 rows cost 5 to 15% more than one), so the rest of the cost per
step is the host and the draft, which is why a slower host CPU loses more of the
gain. Prompt lookup depends on how much of the answer repeats the prompt: it
helps most on code rewrites and not at all on free text.

## 5. Knobs that matter

GPU plugin options (`options.inl`); each can be passed as a compile property or
set through the environment as `OV_<NAME>`, e.g. `OV_GPU_TERNOCL_INT2_INT8_PREFILL=1`.
On/off values are `1`/`0`, `true`/`false`, `on`/`off` or `yes`/`no`.

| Option | Default | Effect |
|---|---|---|
| `GPU_TERNOCL_INT2_INT8_PREFILL` | 0 | `1`: prompts and batches (M > 8) on the int2 x int8 DPAS kernel (activations quantized to int8 per 128-group); same weights, GSM8K within the standard error of the default |
| `GPU_ENABLE_TERNOCL_INT2` | 1 | `0`: use the stock OpenVINO FC kernels instead of TernOCL (the Hadamard rotation then runs as graph ops and the gate/up merge follows the stock heuristic) |
| `GPU_ENABLE_HADAMARD_FC_FUSION` | 1 | debug-caps builds only; `0` leaves the Hadamard rotation as separate graph ops (slower) |
| `GPU_ENABLE_RMS_ROPE_FUSION` | 1 | `0` keeps the per-head Q/K RMSNorm as its own kernel instead of folding it into RoPE. No effect on Bonsai 2 27B, whose heads are only partly rotated |

With `-DENABLE_DEBUG_CAPS=ON`, `OV_VERBOSE=3` logs which FCs the TernOCL impl
accepts and how many rotations were fused ("fused N input rotations"), and
`OV_VERBOSE=4` adds every rejection reason and every OpenCL program it builds.

## 6. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `Segmentation fault` when Python exits, after all results are printed | a teardown race outside this path: it also occurs with upstream OpenVINO master and with TernOCL disabled; the results are complete |
| GenAI build: `CL_EXTERNAL_MEMORY_HANDLE_D3D11_TEXTURE_KHR` was not declared | system OpenCL C++ headers mixed with the bundled ones: configure with `-DENABLE_SYSTEM_OPENCL=OFF` |
| loading the `.gguf` fails on the `qwen35` architecture | the default legacy GGUF reader is in use: pass `GGUF_READER="FRONTEND"` |
| `TernOCL kernel ... not found` at configure | the submodule is not checked out: `git submodule update --init src/plugins/intel_gpu/thirdparty/TernOCL` (or pass `-DTERNOCL_ROOT=<dir>`) |
| `ternocl int2: kernel build failed (...)` | the OpenCL compiler rejected the TernOCL source; the build log follows the message |
| `... carries a Hadamard input transform but the TernOCL impl rejected it` | an FC of the rotated model fell outside the impl's rules; the reason is in the message |
