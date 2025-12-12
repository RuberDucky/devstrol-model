# Devstral-2 123B Local Deployment

This repository contains setup files to run the Devstral-2 123B Instruct model locally as an API server using vLLM.

## Model Details

- **Model**: mistralai/Devstral-2-123B-Instruct-2512
- **Size**: 123B parameters
- **Format**: FP8 (8-bit floating point) - optimized for memory efficiency
- **Context Window**: 256k tokens
- **Purpose**: Agentic coding, software engineering tasks

## Requirements

### Hardware
- **VRAM**: At least 50GB (FP8 quantization)
- **GPU**: NVIDIA GPU recommended (RTX 4090, A100, H100, etc.)
- **Disk Space**: ~70GB for model files

### Software
- Python 3.10 or higher
- CUDA 12.1+ (if using NVIDIA GPU)
- pip or uv package manager

## Installation & Setup

### 1. Create Virtual Environment

```bash
# Using venv
python -m venv venv
source venv/bin/activate

# Or using uv (faster)
uv venv
source .venv/bin/activate
```

### 2. Install Dependencies

```bash
# Install vLLM with CUDA support
pip install vllm torch transformers

# Or using uv
uv pip install vllm torch transformers
```

### 3. Download Model

The model will be automatically downloaded on first run from HuggingFace. If you want to download it manually first:

```bash
# Using HuggingFace CLI
pip install huggingface-hub
huggingface-cli download mistralai/Devstral-2-123B-Instruct-2512 --repo-type model
```

### 4. Run the API Server

```bash
python server.py
```

The API will be available at `http://localhost:7070`

## Usage

### Using Python

```python
from openai import OpenAI

client = OpenAI(
    api_key="not-needed",
    base_url="http://localhost:7070/v1",
)

response = client.chat.completions.create(
    model="mistralai/Devstral-2-123B-Instruct-2512",
    messages=[
        {"role": "user", "content": "Explain what is Python in one sentence"}
    ],
    temperature=0.7,
    max_tokens=100,
)

print(response.choices[0].message.content)
```

### Using cURL

```bash
curl http://localhost:7070/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mistralai/Devstral-2-123B-Instruct-2512",
    "messages": [
      {"role": "user", "content": "Hello, how are you?"}
    ],
    "temperature": 0.7,
    "max_tokens": 100
  }'
```

## Configuration

Edit `server.py` to customize:

- **`tensor_parallel_size`**: Number of GPUs to use for tensor parallelism
- **`gpu_memory_utilization`**: GPU memory usage (0.0-1.0, default 0.9)
- **`max_model_len`**: Maximum context length
- **`dtype`**: Data type (auto, float16, bfloat16, float32)
- **`quantization`**: Quantization method (awq, gptq, fp8, etc.)

## Performance Tips

1. **Use Tensor Parallelism**: If you have multiple GPUs, increase `tensor_parallel_size`
2. **Batch Requests**: vLLM automatically batches requests for better throughput
3. **Monitor Memory**: Use `nvidia-smi` to monitor GPU usage
4. **Adjust GPU Memory Utilization**: Lower values are safer, higher values squeeze more performance

## Troubleshooting

### Out of Memory (OOM)
- Reduce `gpu_memory_utilization` to 0.8 or lower
- Reduce `max_model_len`
- Use more GPUs with tensor parallelism

### Slow Generation
- Increase `gpu_memory_utilization` (with caution)
- Use more GPUs if available
- Enable vLLM's quantization options

### Model Not Found
- Ensure HuggingFace CLI is configured: `huggingface-cli login`
- Check internet connection
- Verify disk space

## Alternative Deployment Methods

- **Ollama**: Coming soon
- **LM Studio**: User-friendly GUI option (coming soon)
- **llama.cpp**: Lightweight CPU inference (coming soon)

## Official Links

- Model: https://huggingface.co/mistralai/Devstral-2-123B-Instruct-2512
- vLLM: https://github.com/vllm-project/vllm
- Mistral Docs: https://docs.mistral.ai/

## License

This model is licensed under a Modified MIT License. See LICENSE file for details.
