#!/bin/bash
# Run this once after SSHing into the GPU instance
# Sets up everything needed for the translation pipeline

set -e

echo "=== Installing system dependencies ==="
sudo apt-get update -y
sudo apt-get install -y python3-pip python3-dev python3-venv git

echo "=== Creating virtual environment ==="
python3 -m venv ~/venv
source ~/venv/bin/activate

echo "=== Installing Python packages ==="
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install transformers sentencepiece sacremoses boto3 tqdm
pip install git+https://github.com/AI4Bharat/IndicTrans2.git#subdirectory=huggingface_interface/IndicTransToolkit

echo "=== Verifying GPU ==="
python3 -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"

echo "=== Setup complete ==="
echo "IMPORTANT: Run 'source ~/venv/bin/activate' every time you SSH in before running translate.py"
