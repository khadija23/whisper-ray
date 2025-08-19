#!/bin/bash

echo "--------------------- Setting up Python virtual environment ---------------------"
rm -rf venv/
python -m venv venv
source venv/bin/activate

echo "--------------------- Installing/Updating dependencies ---------------------"
pip install --upgrade pip
# Force update typer and its dependencies to fix potential version mismatch
pip install --upgrade "typer[all]" click
pip install piper-tts==1.3.0
pip install onnxruntime-gpu
pip install "ray[serve]"
pip install fastapi uvicorn
pip install torch
pip install pydantic-settings
pip install loguru

echo "--------------------- Starting Ray cluster ---------------------"
# Check if Ray is already running, if not, start it.
if ! ray status > /dev/null 2>&1; then
  echo "Starting new Ray cluster..."
  ray start --head --dashboard-host=0.0.0.0
else
  echo "Ray is already running."
fi

echo "--------------------- Starting FastAPI application ---------------------"
echo "You can now run the application with custom arguments, for example:"
echo "python api.py --workers 10 --cpus 1.3 --gpus 0.1"
echo "Or get help with: python api.py --help"
