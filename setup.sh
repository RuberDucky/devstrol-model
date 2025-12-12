#!/bin/bash
# Quick start script for Devstral-2 API server

set -e

echo "=================================================="
echo "Devstral-2 123B API Server - Quick Setup"
echo "=================================================="

# Check Python version
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "✓ Python version: $python_version"

# Create virtual environment
if [ ! -d "venv" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv venv
else
    echo "✓ Virtual environment already exists"
fi

# Activate virtual environment
echo "🔧 Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo "📥 Upgrading pip..."
pip install --upgrade pip

# Install requirements
echo "📥 Installing dependencies..."
pip install -r requirements.txt

echo ""
echo "=================================================="
echo "✅ Setup complete!"
echo "=================================================="
echo ""
echo "Next steps:"
echo "1. Activate the environment: source venv/bin/activate"
echo "2. Run the API server: python server.py"
echo "3. In another terminal, test the API: python example_client.py"
echo ""
echo "API endpoint: http://localhost:7070/v1/chat/completions"
echo "Health check: http://localhost:7070/health"
echo ""
echo "Optional server parameters:"
echo "  --tensor-parallel-size N    Number of GPUs to use"
echo "  --gpu-memory-utilization X  GPU memory ratio (0.0-1.0, default 0.9)"
echo "  --max-model-len N          Max context length"
echo "  --dtype TYPE               Data type (auto, float16, bfloat16)"
echo "  --quantization METHOD      Quantization (awq, gptq, fp8)"
echo ""
echo "Example with multiple GPUs:"
echo "  python server.py --tensor-parallel-size 2"
echo ""
echo "=================================================="
