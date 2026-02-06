# LLaMA Factory Model Inference and Serving

> Deploy fine-tuned language models through CLI chat, web interface, or OpenAI-compatible API endpoints using LLaMA Factory's unified inference system.

## Overview

### What is this?

A complete inference and serving pipeline for deploying large language models that have been fine-tuned with [LLaMA Factory](https://github.com/hiyouga/LLaMA-Factory). It loads your model and makes it available through three interfaces: an interactive command-line chat, a browser-based web UI, or a REST API that works as a drop-in replacement for the OpenAI API.

### Why use this?

After fine-tuning a model, you need a way to actually use it. This workflow handles the boilerplate of model loading (including LoRA adapter merging), chat template formatting, streaming token generation, and API serving. Instead of writing custom inference code for each model, you configure once and deploy through any of the three interfaces.

### When to use this?

Use this workflow when you have a trained model (full fine-tune or LoRA adapter) and need to:
- Test it interactively before deployment
- Demo it to stakeholders through a web interface
- Integrate it into applications via an API

**Example use cases:**
- Quick-test a LoRA adapter immediately after training completes
- Stand up an OpenAI-compatible API so existing client code works with your custom model
- Run a Gradio demo for a fine-tuned chatbot

---

## Quick Start

### Prerequisites

- Python 3.10+
- PyTorch 2.1+
- A GPU with sufficient VRAM for your model (or CPU with enough RAM)
- A HuggingFace model (local path or Hub ID)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-hiyouga-llama-factory-model-inference-and-serving.git
cd workflow-hiyouga-llama-factory-model-inference-and-serving
pip install -r requirements.txt
```

### Basic Usage

**CLI Chat** (interactive terminal):
```bash
python scripts/chat.py --model meta-llama/Llama-2-7b-chat-hf --template llama2
```

**API Server** (OpenAI-compatible):
```bash
python scripts/serve.py --model meta-llama/Llama-2-7b-chat-hf --template llama2
```

**Web Chat** (Gradio UI):
```bash
pip install gradio  # one-time install
python scripts/webchat.py --model meta-llama/Llama-2-7b-chat-hf --template llama2
```

---

## Project Structure

```
workflow-hiyouga-llama-factory-model-inference-and-serving/
├── README.md
├── requirements.txt
├── Dockerfile
├── .gitignore
├── config/
│   └── serving_config.yaml        # Default configuration
├── src/
│   ├── __init__.py
│   ├── models/
│   │   ├── __init__.py
│   │   └── loader.py              # Model & tokenizer loading, LoRA merging
│   ├── inference/
│   │   ├── __init__.py
│   │   ├── base_engine.py         # Abstract engine interface
│   │   ├── hf_engine.py           # HuggingFace Transformers backend
│   │   ├── vllm_engine.py         # vLLM high-throughput backend
│   │   └── chat_model.py          # Unified sync/async ChatModel facade
│   ├── api/
│   │   ├── __init__.py
│   │   ├── protocol.py            # OpenAI-compatible request/response schemas
│   │   └── app.py                 # FastAPI application and endpoints
│   ├── templates/
│   │   ├── __init__.py
│   │   └── formatter.py           # Chat template registry and formatting
│   └── utils/
│       ├── __init__.py
│       └── config.py              # YAML config loading and validation
└── scripts/
    ├── chat.py                    # CLI chat entry point
    ├── serve.py                   # API server entry point
    ├── webchat.py                 # Gradio web UI entry point
    └── test_inference.py          # Inference smoke tests
```

**Why this structure?** This is an inference/serving workflow, so it's organized around the serving pipeline: model loading (`models/`), inference engines (`inference/`), API layer (`api/`), and chat formatting (`templates/`). Each directory handles one concern, and the `scripts/` directory provides clear entry points for the three serving modes.

---

## Configuration

All settings can be defined in `config/serving_config.yaml` and overridden via CLI flags.

### Key Parameters

| Parameter | CLI Flag | Description | Default |
|-----------|----------|-------------|---------|
| `model.model_name_or_path` | `--model` | HuggingFace model ID or local path | `meta-llama/Llama-2-7b-chat-hf` |
| `model.adapter_name_or_path` | `--adapter` | LoRA adapter checkpoint path | `null` |
| `model.template` | `--template` | Chat template name | `llama2` |
| `model.infer_backend` | `--backend` | Engine: `huggingface` or `vllm` | `huggingface` |
| `model.quantization_bit` | `--quantization` | 4-bit or 8-bit quantization | `null` |
| `generation.temperature` | `--temperature` | Sampling temperature | `0.7` |
| `generation.max_new_tokens` | `--max-new-tokens` | Max tokens per response | `512` |
| `api.host` | `--host` | API server bind address | `0.0.0.0` |
| `api.port` | `--port` | API server port | `8000` |
| `api.api_key` | `--api-key` | Authentication key | `null` |

### Available Chat Templates

| Template | Models |
|----------|--------|
| `llama2` | Llama 2 Chat models |
| `llama3` | Llama 3 / Llama 3.1 Instruct models |
| `chatml` | Models using ChatML format (Yi, internlm) |
| `mistral` | Mistral Instruct models |
| `vicuna` | Vicuna models |
| `alpaca` | Alpaca-style models |
| `qwen` | Qwen / Qwen2 models |
| `default` | Generic Human/Assistant format |

---

## Detailed Usage

### CLI Chat

Interactive terminal session with streaming output:

```bash
# Basic usage
python scripts/chat.py --model meta-llama/Llama-2-7b-chat-hf --template llama2

# With LoRA adapter
python scripts/chat.py --model meta-llama/Llama-2-7b-hf --adapter ./my-lora-adapter --template llama2

# With 4-bit quantization (lower memory)
python scripts/chat.py --model meta-llama/Llama-2-7b-chat-hf --template llama2 --quantization 4

# Using a config file
python scripts/chat.py --config config/serving_config.yaml
```

Inside the chat session:
- Type your message and press Enter
- Type `clear` to reset conversation history
- Type `exit` to quit

### API Server

Launch an OpenAI-compatible REST API:

```bash
python scripts/serve.py --model meta-llama/Llama-2-7b-chat-hf --template llama2 --port 8000
```

**Query the API with curl:**

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama-factory-model",
    "messages": [{"role": "user", "content": "Hello!"}],
    "temperature": 0.7,
    "max_tokens": 256
  }'
```

**Streaming responses:**

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama-factory-model",
    "messages": [{"role": "user", "content": "Tell me a story."}],
    "stream": true
  }'
```

**Use with the OpenAI Python client:**

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="none")
response = client.chat.completions.create(
    model="llama-factory-model",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(response.choices[0].message.content)
```

**API Endpoints:**

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/v1/models` | List available models |
| POST | `/v1/chat/completions` | Chat completion (streaming and non-streaming) |
| POST | `/v1/score/evaluation` | Reward model scoring |
| GET | `/health` | Health check |

### Web Chat

Browser-based chat with a Gradio interface:

```bash
pip install gradio  # install if not already present
python scripts/webchat.py --model meta-llama/Llama-2-7b-chat-hf --template llama2

# Create a public share link
python scripts/webchat.py --model meta-llama/Llama-2-7b-chat-hf --template llama2 --share
```

### Docker Deployment

```bash
docker build -t llama-factory-serving .
docker run --gpus all -p 8000:8000 \
  -v /path/to/your/model:/models/my-model \
  llama-factory-serving \
  python scripts/serve.py --model /models/my-model --template llama2
```

### Inference Backends

**HuggingFace (default):** Uses `model.generate()` directly. Best for single-GPU testing and development.

```bash
python scripts/serve.py --model my-model --backend huggingface
```

**vLLM:** High-throughput serving with continuous batching and paged attention. Best for production deployments handling concurrent requests.

```bash
pip install vllm
python scripts/serve.py --model my-model --backend vllm
```

---

## Development

### Running Tests

```bash
python scripts/test_inference.py --model meta-llama/Llama-2-7b-chat-hf --template llama2
```

### Syntax Verification

```bash
python -m py_compile src/utils/config.py
python -m py_compile src/models/loader.py
python -m py_compile src/inference/chat_model.py
python -m py_compile src/api/app.py
```

---

## References

- [LLaMA Factory](https://github.com/hiyouga/LLaMA-Factory) — The upstream framework this workflow is based on
- [LLaMA Factory Documentation](https://llamafactory.readthedocs.io) — Official documentation
- [vLLM](https://docs.vllm.ai) — High-throughput LLM serving engine
- [OpenAI API Reference](https://platform.openai.com/docs/api-reference/chat) — API specification this server implements

---

## License

This project is licensed under the Apache License 2.0, consistent with the upstream LLaMA Factory project.
