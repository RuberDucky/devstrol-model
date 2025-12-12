#!/usr/bin/env python3
"""
vLLM Server for Devstral-2 123B Instruct Model

This script runs a local OpenAI-compatible API server for the Devstral-2 model.
The server listens on http://localhost:7070 and provides a /v1/chat/completions endpoint.
"""

import argparse
from vllm import AsyncLLMEngine, SamplingParams
from vllm.engine.arg_utils import AsyncEngineArgs
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
import uvicorn
import json
from typing import Optional, List, Dict, Any
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Model configuration
MODEL_NAME = "mistralai/Devstral-2-123B-Instruct-2512"

# Initialize FastAPI app
app = FastAPI()

# Global engine variable
engine: Optional[AsyncLLMEngine] = None


async def initialize_engine(
    tensor_parallel_size: int = 2,
    gpu_memory_utilization: float = 0.8,
    max_model_len: Optional[int] = None,
    dtype: str = "auto",
    quantization: Optional[str] = "fp8",
    trust_remote_code: bool = True,
):
    """Initialize the vLLM async engine with specified parameters."""
    global engine
    
    logger.info(f"Initializing vLLM engine for {MODEL_NAME}...")
    logger.info(f"  Tensor Parallel Size: {tensor_parallel_size}")
    logger.info(f"  GPU Memory Utilization: {gpu_memory_utilization}")
    logger.info(f"  Data Type: {dtype}")
    logger.info(f"  Quantization: {quantization if quantization else 'None'}")
    
    engine_args = AsyncEngineArgs(
        model=MODEL_NAME,
        tensor_parallel_size=tensor_parallel_size,
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=max_model_len,
        dtype=dtype,
        quantization=quantization,
        trust_remote_code=trust_remote_code,
        enforce_eager=False,  # Use PagedAttention for better memory efficiency
    )
    
    engine = AsyncLLMEngine.from_engine_args(engine_args)
    logger.info("Engine initialized successfully!")


@app.on_event("startup")
async def startup_event():
    """Initialize engine on startup."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--tensor-parallel-size", type=int, default=1,
                        help="Number of GPUs for tensor parallelism")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9,
                        help="GPU memory utilization ratio (0.0-1.0)")
    parser.add_argument("--max-model-len", type=int, default=None,
                        help="Maximum context length (default: model's max)")
    parser.add_argument("--dtype", type=str, default="auto",
                        help="Data type: auto, float16, bfloat16, float32")
    parser.add_argument("--quantization", type=str, default=None,
                        help="Quantization method: awq, gptq, fp8, etc.")
    
    args = parser.parse_args([])  # Parse from sys.argv
    
    await initialize_engine(
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        dtype=args.dtype,
        quantization=args.quantization,
    )


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    """
    OpenAI-compatible chat completions endpoint.
    
    Expected JSON format:
    {
        "model": "mistralai/Devstral-2-123B-Instruct-2512",
        "messages": [
            {"role": "user", "content": "Your prompt here"},
            {"role": "assistant", "content": "Previous response (optional)"},
            ...
        ],
        "temperature": 0.7,
        "max_tokens": 512,
        "top_p": 0.95,
        "top_k": 40,
        "frequency_penalty": 0.0,
        "presence_penalty": 0.0,
        "stop": ["<|eom_id|>"]
    }
    """
    data = await request.json()
    
    # Extract parameters
    messages = data.get("messages", [])
    temperature = data.get("temperature", 0.7)
    max_tokens = data.get("max_tokens", 512)
    top_p = data.get("top_p", 0.95)
    top_k = data.get("top_k", 40)
    
    # Convert messages to prompt format
    prompt = _format_messages(messages)
    
    # Create sampling parameters
    sampling_params = SamplingParams(
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        max_tokens=max_tokens,
    )
    
    logger.info(f"Processing request with {len(messages)} messages, max_tokens={max_tokens}")
    
    try:
        # Generate response
        request_id = "devstral-" + str(abs(hash(prompt)) % 1000000)
        
        outputs = await engine.generate(
            prompt,
            sampling_params,
            request_id=request_id,
        )
        
        # Extract generated text
        generated_text = outputs.outputs[0].text.strip()
        
        # Return OpenAI-compatible response
        return JSONResponse({
            "id": request_id,
            "object": "chat.completion",
            "created": 0,
            "model": MODEL_NAME,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": generated_text,
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": len(prompt.split()),
                "completion_tokens": len(generated_text.split()),
                "total_tokens": len(prompt.split()) + len(generated_text.split()),
            }
        })
    
    except Exception as e:
        logger.error(f"Error processing request: {str(e)}")
        return JSONResponse(
            {"error": f"Error processing request: {str(e)}"},
            status_code=500
        )


@app.get("/v1/models")
async def list_models():
    """List available models."""
    return {
        "object": "list",
        "data": [
            {
                "id": MODEL_NAME,
                "object": "model",
                "owned_by": "mistral",
                "permission": [],
            }
        ]
    }


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "ok", "model": MODEL_NAME}


def _format_messages(messages: List[Dict[str, str]]) -> str:
    """
    Convert OpenAI-style messages to Devstral-2 prompt format.
    
    Args:
        messages: List of message dicts with 'role' and 'content'
    
    Returns:
        Formatted prompt string
    """
    prompt = ""
    
    for message in messages:
        role = message.get("role", "user")
        content = message.get("content", "")
        
        if role == "system":
            prompt += f"{content}\n\n"
        elif role == "user":
            prompt += f"[INST] {content} [/INST]"
        elif role == "assistant":
            prompt += f" {content}\n\n"
    
    return prompt


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="vLLM API server for Devstral-2 123B Instruct model"
    )
    parser.add_argument("--host", type=str, default="0.0.0.0",
                        help="Server host address")
    parser.add_argument("--port", type=int, default=7070,
                        help="Server port")
    parser.add_argument("--tensor-parallel-size", type=int, default=2,
                        help="Number of GPUs for tensor parallelism")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.8,
                        help="GPU memory utilization ratio (0.0-1.0)")
    parser.add_argument("--max-model-len", type=int, default=None,
                        help="Maximum context length")
    parser.add_argument("--dtype", type=str, default="auto",
                        help="Data type: auto, float16, bfloat16, float32")
    parser.add_argument("--quantization", type=str, default=None,
                        help="Quantization method: awq, gptq, fp8, etc.")
    
    args = parser.parse_args()
    
    logger.info("=" * 60)
    logger.info("Devstral-2 123B vLLM API Server")
    logger.info("=" * 60)
    logger.info(f"Starting server on {args.host}:{args.port}")
    logger.info(f"Using {args.tensor_parallel_size}x RTX 4090 GPUs")
    logger.info(f"API endpoint: http://{args.host}:{args.port}/v1/chat/completions")
    logger.info(f"Health check: http://{args.host}:{args.port}/health")
    logger.info("=" * 60)
    
    # Run server
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        log_level="info"
    )


if __name__ == "__main__":
    main()
