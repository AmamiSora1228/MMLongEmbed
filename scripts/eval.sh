#!/usr/bin/env bash

# Base Paths
DATA_BASEDIR="" #default "MMLongEmbed/data"
OUTPUT_BASEDIR="" #default "MMLongEmbed/outputs"
DATASET_CONFIG="/storage/lcm_lab/sora/lab/embedding/MMLongEmbed/configs/images/sharepgy-4.yaml/sharegpy-4.yaml" 

# GPU & Inference Config
GPU_IDS="1,2,3,4,5,6,7,8"
DISPATCH_BATCH_SIZE=500
INFER_BATCH_SIZE=1
TENSOR_PARALLEL_SIZE=4
DTYPE="bfloat16"
MAX_LENGTH=32768

#"mllama,qwen3_vl"
declare -a MODELS=(
    "qwen3-2b:/storage/lcm_lab/sora/lab/embedding/model/Qwen3-VL-Embedding-2B:qwen3_vl"
    "qwen3-8b:/storage/lcm_lab/sora/lab/embedding/model/Qwen3-VL-Embedding-8B:qwen3_vl"
    "mllama:/storage/lcm_lab/sora/lab/embedding/model/mmE5-mllama-11b-instruct:mllama"
)

echo "🎯 Will sequentially run ${#MODELS[@]} models"
echo "========================================"

for model_info in "${MODELS[@]}"; do
    IFS=':' read -r model_key model_path model_backbone <<< "$model_info"
    echo ""
    echo "========================================"
    echo "🚀 Starting to run: $model_key"
    echo "📍 Path: $model_path"
    echo "🔧 Backbone: $model_backbone"
    echo "========================================"
    
    # Check if path exists
    if [ ! -d "$model_path" ]; then
        echo "⚠️  Skipping: Model path does not exist $model_path"
        continue
    fi
    
    # 🛠️ 核心修改：使用数组动态构建命令
    cmd=(mmlongembed.eval)
    cmd+=("--model_name_or_path" "$model_path")
    cmd+=("--model_backbone" "$model_backbone")
    cmd+=("--gpu_ids" "$GPU_IDS")
    cmd+=("--dispatch_batch_size" "$DISPATCH_BATCH_SIZE")
    cmd+=("--infer_batch_size" "$INFER_BATCH_SIZE")
    cmd+=("--tensor_parallel_size" "$TENSOR_PARALLEL_SIZE")
    cmd+=("--dtype" "$DTYPE")
    cmd+=("--max_length" "$MAX_LENGTH")
    cmd+=("--dataset_config" "$DATASET_CONFIG")

    # 💡 判空逻辑：只有当变量不为空（-n）时，才添加对应的参数
    if [ -n "$DATA_BASEDIR" ]; then
        cmd+=("--data_basedir" "$DATA_BASEDIR")
    fi

    if [ -n "$OUTPUT_BASEDIR" ]; then
        cmd+=("--output_dir" "$OUTPUT_BASEDIR")
    fi
    
    # Execute (直接执行数组，不再需要容易出错的 eval)
    echo "Executing command..."
    "${cmd[@]}"
    
    if [ $? -eq 0 ]; then
        echo "✅ $model_key completed"
    else
        echo "❌ $model_key failed, continuing to the next one"
    fi
    
    # Optional: Clear GPU cache
    echo "🧹 Clearing GPU cache..."
    python -c "import torch; torch.cuda.empty_cache()" 2>/dev/null || true
    
    echo "⏳ Waiting 5 seconds..."
    sleep 5
done

echo ""
echo "========================================"
echo "🎉 All models have finished running"
echo "========================================"