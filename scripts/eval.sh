#!/bin/bash

# ================= Configuration =================
DATA_BASEDIR=""        
OUTPUT_BASEDIR=""    
USE_CONDA=1            # Conda environment switch: 1 = activate, 0 = skip


CONFIG_PATHS=(
    "configs/log_summar/mmlongbench.yaml"
    "configs/log_summar/gov_report.yaml"


    "configs/mul_reason/mmdocrag.yaml"
    "configs/mul_reason/hotpotqa.yaml"


    "configs/vis_ground/mmniah.yaml"
    "configs/vis_ground/needlebench.yaml"

    "configs/tem_summar/activitynet.yaml"
    "configs/tem_summar/youkudc.yaml"
)

GPU_IDS="0,1,2,3,4,5,6,7"
DISPATCH_BS=500     
DEFAULT_INFER_BS=1   
DEFAULT_TP_SIZE=1
DTYPE="bfloat16"
MAX_LEN=32768

MODELS=(
    "qwen3-8b:Qwen/Qwen3-VL-Embedding-8B:qwen3_vl:1:2"
    "qwen3-2b:Qwen/Qwen3-VL-Embedding-2B:qwen3_vl:1:1"

    )

echo "🎯 Starting evaluation pipeline..."
echo "   Models: ${#MODELS[@]}"
echo "   Configs: ${#CONFIG_PATHS[@]}"
echo "========================================"

# Initialize Conda environment
if [ "$USE_CONDA" -eq 1 ]; then
    CONDA_BASE=$(conda info --base)
    source "$CONDA_BASE/etc/profile.d/conda.sh"
fi

for model_entry in "${MODELS[@]}"; do
    # Parse model entry fields
    IFS=':' read -r MODEL_KEY MODEL_PATH BACKBONE MODEL_INFER_BS MODEL_TP_SIZE  <<< "$model_entry"


    INFER_BS=${MODEL_INFER_BS:-$DEFAULT_INFER_BS}
    TP_SIZE=${MODEL_TP_SIZE:-$DEFAULT_TP_SIZE}
    
    echo -e "\033[1;34m[Model: $MODEL_KEY]\033[0m"
    echo "   Path: $MODEL_PATH"
    echo "   ⚙️  Runtime: BS=$INFER_BS | TP=$TP_SIZE"
    
    if [ ! -d "$MODEL_PATH" ]; then
        echo "   ⚠️  Skip: Model path not found"
        continue
    fi

    for CONFIG_PATH in "${CONFIG_PATHS[@]}"; do
        CONFIG_NAME=$(basename "$CONFIG_PATH" .yaml)
        echo -e "\n   📋 Config: $CONFIG_NAME"
        
        if [ ! -f "$CONFIG_PATH" ]; then
            echo "   ⚠️  Skip: Config file not found"
            continue
        fi

        if [[ -n "$OUTPUT_BASEDIR" ]]; then
            RUN_OUTPUT_DIR="$OUTPUT_BASEDIR/$MODEL_KEY/$CONFIG_NAME"
            mkdir -p "$RUN_OUTPUT_DIR"
        else
            RUN_OUTPUT_DIR=""
        fi

        cmd=(
            python -m mmlongembed.eval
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

        [[ -n "$DATA_BASEDIR" ]] && cmd+=(--data_basedir "$DATA_BASEDIR")
        [[ -n "$RUN_OUTPUT_DIR" ]] && cmd+=(--output_dir "$RUN_OUTPUT_DIR")

        echo "   🚀 Running: ${cmd[*]}"
        "${cmd[@]}"
        
        if [ $? -eq 0 ]; then
            echo "   ✅ $MODEL_KEY + $CONFIG_NAME: Success"
        else
            echo "   ❌ $MODEL_KEY + $CONFIG_NAME: Failed"
        fi
    done
done

echo -e "\n========================================"
echo "🎉 Pipeline Finished!"
echo "========================================"