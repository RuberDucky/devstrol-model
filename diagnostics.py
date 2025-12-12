#!/usr/bin/env python3
"""
Troubleshooting guide and diagnostic script for Devstral-2 setup.
"""

import subprocess
import sys
import json
from pathlib import Path


def print_header(text):
    print("\n" + "=" * 60)
    print(f"  {text}")
    print("=" * 60)


def run_command(cmd, description=""):
    """Run a command and return success status and output."""
    try:
        result = subprocess.run(
            cmd,
            shell=True,
            capture_output=True,
            text=True,
            timeout=10
        )
        return result.returncode == 0, result.stdout + result.stderr
    except subprocess.TimeoutExpired:
        return False, "Command timed out"
    except Exception as e:
        return False, str(e)


def check_python():
    """Check Python installation and version."""
    print_header("Python Version Check")
    success, output = run_command("python3 --version")
    print(output)
    return success


def check_cuda():
    """Check CUDA availability."""
    print_header("CUDA/GPU Check")
    success, output = run_command("nvidia-smi")
    if success:
        print(output[:500])  # Print first 500 chars
        print("\n✅ GPU detected")
        return True
    else:
        print("❌ No NVIDIA GPU detected or nvidia-smi not available")
        print("   The model can run on CPU but will be very slow")
        return False


def check_disk_space():
    """Check available disk space."""
    print_header("Disk Space Check")
    success, output = run_command("df -h /Users/nxtgen/Documents/devstrol-model")
    if success:
        print(output)
        # Check if we have at least 70GB
        lines = output.split('\n')
        if len(lines) > 1:
            parts = lines[1].split()
            if len(parts) > 3:
                available = parts[3]
                print(f"\n⚠️  Estimated need: 70GB for model files")
                print(f"    Available: {available}")
                return True
    return False


def check_vllm():
    """Check vLLM installation."""
    print_header("vLLM Installation Check")
    success, output = run_command("python3 -c 'import vllm; print(vllm.__version__)'")
    if success:
        print(f"✅ vLLM is installed: {output.strip()}")
        return True
    else:
        print("❌ vLLM is not installed")
        print("   Run: pip install vllm")
        return False


def check_torch():
    """Check PyTorch installation."""
    print_header("PyTorch Installation Check")
    success, output = run_command(
        "python3 -c 'import torch; print(f\"PyTorch {torch.__version__}, CUDA available: {torch.cuda.is_available()}\")'")
    if success:
        print(f"✅ {output.strip()}")
        return True
    else:
        print("❌ PyTorch is not installed")
        print("   Run: pip install torch")
        return False


def check_transformers():
    """Check transformers installation."""
    print_header("Transformers Installation Check")
    success, output = run_command(
        "python3 -c 'import transformers; print(f\"Transformers {transformers.__version__}\")'")
    if success:
        print(f"✅ {output.strip()}")
        return True
    else:
        print("❌ Transformers is not installed")
        print("   Run: pip install transformers")
        return False


def check_server_files():
    """Check if required server files exist."""
    print_header("Required Files Check")
    required_files = [
        "server.py",
        "example_client.py",
        "requirements.txt",
        "README.md",
    ]
    
    all_exist = True
    for filename in required_files:
        path = Path(f"/Users/nxtgen/Documents/devstrol-model/{filename}")
        if path.exists():
            size = path.stat().st_size
            print(f"✅ {filename} ({size} bytes)")
        else:
            print(f"❌ {filename} (MISSING)")
            all_exist = False
    
    return all_exist


def check_huggingface():
    """Check HuggingFace CLI and authentication."""
    print_header("HuggingFace Check")
    success, output = run_command("huggingface-cli --version")
    if success:
        print(f"✅ HuggingFace CLI: {output.strip()}")
    else:
        print("⚠️  HuggingFace CLI not installed (optional)")
        print("   Install with: pip install huggingface-hub")


def check_memory():
    """Check system memory."""
    print_header("System Memory Check")
    success, output = run_command("python3 -c 'import psutil; print(f\"Total RAM: {psutil.virtual_memory().total / (1024**3):.1f}GB, Available: {psutil.virtual_memory().available / (1024**3):.1f}GB\")'")
    if success:
        print(output.strip())
        print("\n⚠️  Model requires ~50GB VRAM (GPU memory), not system RAM")
    else:
        print("Could not check system memory")


def print_recommendations():
    """Print setup recommendations."""
    print_header("Setup Recommendations")
    
    print("""
✅ MINIMUM REQUIREMENTS:
   - Python 3.10+
   - 50GB GPU VRAM (for FP8 quantized model)
   - 70GB disk space
   - NVIDIA GPU (RTX 3090, RTX 4090, A100, H100, etc.)

⚠️  NOTES:
   1. This model is too large for most consumer GPUs in full precision
   2. The FP8 quantization reduces memory needs significantly
   3. Multiple GPU support available via --tensor-parallel-size
   4. CPU-only inference is VERY SLOW (hours per token)

📦 QUICK START:
   1. bash setup.sh
   2. python server.py
   3. python example_client.py (in another terminal)

🚀 PERFORMANCE TUNING:
   - If OOM errors: reduce --gpu-memory-utilization to 0.8
   - If too slow: increase --gpu-memory-utilization to 0.95
   - Multiple GPUs: --tensor-parallel-size 2

❓ TROUBLESHOOTING:
   - OOM Error: Reduce max_model_len or gpu_memory_utilization
   - Slow Generation: Check GPU utilization with nvidia-smi
   - Model not found: Run 'huggingface-cli login'
   - Connection refused: Make sure server.py is running

📚 USEFUL LINKS:
   - vLLM: https://github.com/vllm-project/vllm
   - Model: https://huggingface.co/mistralai/Devstral-2-123B-Instruct-2512
   - Mistral Docs: https://docs.mistral.ai/
    """)


def main():
    """Run all checks."""
    print_header("Devstral-2 Setup Diagnostics")
    
    checks = [
        ("Python", check_python),
        ("GPU/CUDA", check_cuda),
        ("Disk Space", check_disk_space),
        ("PyTorch", check_torch),
        ("Transformers", check_transformers),
        ("vLLM", check_vllm),
        ("Server Files", check_server_files),
    ]
    
    results = {}
    for name, check_func in checks:
        try:
            results[name] = check_func()
        except Exception as e:
            print(f"Error running {name} check: {e}")
            results[name] = False
    
    check_huggingface()  # Optional check
    check_memory()
    
    # Summary
    print_header("Summary")
    passed = sum(1 for v in results.values() if v)
    total = len(results)
    print(f"Passed: {passed}/{total}")
    
    for name, result in results.items():
        status = "✅" if result else "❌"
        print(f"  {status} {name}")
    
    print_recommendations()
    
    return all(results.values())


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
