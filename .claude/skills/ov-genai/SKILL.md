---
name: ov-genai
description: >
  Prepare and run generative AI / LLM workloads with OpenVINO GenAI
  (LLMPipeline and related pipelines), Optimum Intel export, Hugging Face
  OpenVINO models, and serving options (OpenVINO Model Server, vLLM-OpenVINO).
  Use when the user asks about openvino-genai, chat/LLM inference, text-to-image
  or Whisper GenAI pipelines, GenAI on NPU, converting HF models with
  optimum-cli export openvino, or deploying LLM serving. Do NOT use for classic
  CNN/ONNX IR conversion (ov-model-conversion), GGUF frontend implementation
  (ov-gguf), or low-level CPU/GPU plugin debugging (ov-debug).
---

# OpenVINO GenAI and LLM serving

Guide generative model preparation, local GenAI pipelines, and serving.

## Read first

- Install GenAI:
  [install-openvino-genai.rst](../../../docs/articles_en/get-started/install-openvino/install-openvino-genai.rst)
- Inference guide:
  [inference-with-genai.rst](../../../docs/articles_en/openvino-workflow-generative/inference-with-genai.rst)
- Model preparation:
  [genai-model-preparation.rst](../../../docs/articles_en/openvino-workflow-generative/genai-model-preparation.rst)
- NPU + GenAI:
  [inference-with-genai-on-npu.rst](../../../docs/articles_en/openvino-workflow-generative/inference-with-genai/inference-with-genai-on-npu.rst)
- External repos (not in this tree):
  [openvino.genai](https://github.com/openvinotoolkit/openvino.genai),
  [model_server](https://github.com/openvinotoolkit/model_server),
  [vllm-openvino](https://github.com/vllm-project/vllm-openvino)
- Public docs:
  [Inference with GenAI](https://docs.openvino.ai/2026/openvino-workflow-generative/inference-with-genai.html)

## Install

GenAI extends the runtime; the plain `openvino` package is not enough for these
APIs.

```sh
python -m pip install openvino-genai
# Node.js: npm install openvino-genai-node  # must match openvino-node version
```

Archive packages bundle Runtime + Tokenizers; follow the GenAI install RST for
platform tarballs.

## Prepare models

Preferred options from the GenAI preparation docs:

1. **Download pre-exported OpenVINO models** from Hugging Face (`OpenVINO` org
   collections for LLM, speech, speculative draft, etc.).
1. **Export with Optimum Intel**:

```sh
pip install "optimum-intel[openvino]"
optimum-cli export openvino --model <model_id> --weight-format fp16 <out_dir>
# or lower weight formats as documented (int8/int4, etc.)
```

1. Model Scope downloads are PyTorch-only and still need IR / Optimum
   conversion.

## Run `LLMPipeline`

```python
import openvino_genai as ov_genai

pipe = ov_genai.LLMPipeline(model_dir, "CPU")  # or GPU / NPU
print(pipe.generate(prompt, max_new_tokens=128))
```

The inference-with-genai guide also covers chat bots, speculative decoding,
GGUF paths into `LLMPipeline`, text-to-image (`Text2ImagePipeline`), Whisper, and
more. Match the device string to available plugins (`ov-runtime-plugins`).

## Serving

| Need | Point the user at |
| --- | --- |
| HTTP/gRPC serving | [OV Model Server](https://github.com/openvinotoolkit/model_server) |
| OpenAI-compatible | [vLLM-OpenVINO](https://github.com/vllm-project/vllm-openvino) |
| In-process GenAI API | `openvino-genai` pipelines in this skill |
| Notebooks | openvino_notebooks LLM chatbot / QA samples |

## Related skills

- `ov-model-conversion` — non-GenAI IR conversion (`convert_model` / `ovc`)
- `ov-runtime-plugins` — CPU/GPU/NPU/AUTO device choice
- `ov-gguf` — implementing/debugging the GGUF frontend (not end-user GenAI chat)
