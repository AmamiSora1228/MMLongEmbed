#!/bin/bash

# --- Paths Configuration ---
DATA_BASEDIR=""   # Default: "MMLongEmbed/data"
OUTPUT_BASEDIR="" # Default: "MMLongEmbed/outputs"
# TODO: Verify this path. Directory and file names appear inconsistent (sharepgy vs sharegpy).
CONFIG_PATH="/storage/lcm_lab/sora/lab/embedding/MMLongEmbed/configs/images/sharepgy-4.yaml/sharegpy-4.yaml"

# --- Inference Hardware & Hyperparameters ---
GPU_IDS="1,2,3,4,5,6,7,8"
DISPATCH_BS=500
INFER_BS=1
TP_SIZE=4
DTYPE="bfloat16"
MAX_LEN=32768

# --- Model Registry (format: "name:path:backbone") ---
MODELS=(
    "qwen3-2b:/storage/lcm_lab/sora/lab/embedding/model/Qwen3-VL-Embedding-2B:qwen3_vl"
    "qwen3-8b:/storage/lcm_lab/sora/lab/embedding/model/Qwen3-VL-Embedding-8B:qwen3_vl"
    "mllama:/storage/lcm_lab/sora/lab/embedding/model/mmE5-mllama-11b-instruct:mllama"
)

echo "🎯 Starting evaluation pipeline for ${#MODELS[@]} models..."

for entry in "${MODELS[@]}"; do
    # CRITICAL FIX: Do not use 'PATH' as a variable name. It overrides the system command lookup path.
    IFS=':' read -r KEY MODEL_PATH BACKBONE <<< "$entry"
    
    echo -e "\n\033[1;34m[Processing: $KEY]\033[0m"
    echo "Check path: $MODEL_PATH"

    if [ ! -d "$MODEL_PATH" ]; then
        echo "⚠️  Skip: Path not found."
        continue
    fi

    # Initialize command array
    cmd=(mmlongembed.eval
        --model_name_or_path "$MODEL_PATH"
        --model_backbone "$BACKBONE"
        --gpu_ids "$GPU_IDS"
        --dispatch_batch_size "$DISPATCH_BS"
        --infer_batch_size "$INFER_BS"
        --tensor_parallel_size "$TP_SIZE"
        --dtype "$DTYPE"
        --max_length "$MAX_LEN"
        --dataset_config "$CONFIG_PATH"
    )

    # Append optional arguments if variables are not empty
    [[ -n "$DATA_BASEDIR" ]] && cmd+=(--data_basedir "$DATA_BASEDIR")
    [[ -n "$OUTPUT_BASEDIR" ]] && cmd+=(--output_dir "$OUTPUT_BASEDIR")

    # Execute command
    echo "🚀 Running: ${cmd[*]}"
    "${cmd[@]}"
    
    if [ $? -eq 0 ]; then
        echo "✅ $KEY: Success"
    else
        echo "❌ $KEY: Failed"
        # Uncomment below to stop the pipeline on first failure
        # exit 1
    fi
done

echo -e "\n========================================\n🎉 Pipeline Finished\n========================================"