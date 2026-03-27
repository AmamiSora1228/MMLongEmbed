#!/bin/bash

MODEL_PATH="/nvme1/hf_models/Qwen3-VL-Embedding-2B"
PORT=8000

echo "🚀 启动 Qwen3-VL-Embedding-2B 服务..."

python -m vllm.entrypoints.openai.api_server \
    --model "$MODEL_PATH" \
    --served-model-name qwen3-vl-embedding-2b \
    --runner pooling \
    --max-model-len 8192 \
    --port "$PORT" \
    --host 0.0.0.0